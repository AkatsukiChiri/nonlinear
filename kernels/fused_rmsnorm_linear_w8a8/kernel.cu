#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <cuda/atomic>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <mma.h>
#include <cfloat>
#include <type_traits>

#include "launch.h"
#include "../layernorm/quantized_epilogue.cuh"

namespace {

namespace wmma = nvcuda::wmma;
constexpr int kMma = kW8Mma;
constexpr int kWeightWarps = kW8OutputTile / kMma;
constexpr int kWarps = kWeightWarps + 1;
constexpr int kThreads = kWarps * 32;
constexpr int kStages = kW8KTile / kMma;
constexpr int kPartialWidth = kW8OutputTile + 1;
constexpr int kCachedTiles = 32;
constexpr int kOffsetsPerTile = kStages * kWeightWarps;

__device__ float to_float(__half x) { return __half2float(x); }
__device__ float to_float(__nv_bfloat16 x) { return __bfloat162float(x); }

template <typename T>
__device__ T from_float(float x);

template <>
__device__ __half from_float(float x) { return __float2half_rn(x); }

template <>
__device__ __nv_bfloat16 from_float(float x) { return __float2bfloat16_rn(x); }

__device__ float warp_max(float maximum) {
  for (int offset = 16; offset > 0; offset /= 2) {
    maximum = fmaxf(maximum, __shfl_down_sync(0xffffffff, maximum, offset));
  }
  return maximum;
}

__device__ float scale_from_max(float maximum) {
  return maximum > 0.0f ? maximum * (2.0f / 255.0f) : 1.0f;
}

__device__ signed char quantize(float value, float scale) {
  const float scaled = __fdiv_rn(value, scale);
  return static_cast<signed char>(__float2int_rn(fmaxf(-128.0f, fminf(127.0f, scaled))));
}

__device__ signed char quantize_with_reciprocal(float value, float scale, float inverse) {
  if (inverse == 0.0f) return quantize(value, scale);
  const float scaled = fmaxf(-128.0f, fminf(127.0f, value * inverse));
  const int code = __float2int_rn(scaled);
  // Two rounded FP32 operations differ from correctly rounded division by
  // less than 1e-4 in the unclipped INT8 range. Divide near a rounding boundary.
  if (fabsf(scaled - code) >= 0.4999f) return quantize(value, scale);
  return static_cast<signed char>(code);
}

template <typename T, bool kResidual>
__device__ float vector_absmax(const T* input, const T* residual, int hidden, int lane) {
  using Pair = std::conditional_t<std::is_same_v<T, __half>, __half2, __nv_bfloat162>;
  const T zero = from_float<T>(0.0f);
  const Pair zero_pair{zero, zero};
  Pair maxima[4]{zero_pair, zero_pair, zero_pair, zero_pair};
  const auto* vectors = reinterpret_cast<const int4*>(input);
  const auto* skip_vectors = reinterpret_cast<const int4*>(residual);
  for (int index = lane; index < hidden / 8; index += 32) {
    const int4 values = vectors[index];
    const auto* pairs = reinterpret_cast<const Pair*>(&values);
    int4 skip;
    if constexpr (kResidual) skip = skip_vectors[index];
    const auto* skip_pairs = reinterpret_cast<const Pair*>(&skip);
#pragma unroll
    for (int pair = 0; pair < 4; ++pair) {
      Pair value = pairs[pair];
      if constexpr (kResidual) value = __hadd2(value, skip_pairs[pair]);
      maxima[pair] = __hmax2(maxima[pair], __habs2(value));
    }
  }
  const Pair maximum = __hmax2(__hmax2(maxima[0], maxima[1]), __hmax2(maxima[2], maxima[3]));
  return fmaxf(to_float(maximum.x), to_float(maximum.y));
}

template <typename T, bool kDynamic>
__global__ void quantize_w8a8_kernel(
    const T* __restrict__ input, int hidden, bool row_scales,
    signed char* __restrict__ codes, float* __restrict__ scales) {
  const int row = blockIdx.x;
  const T* values = input + row * hidden;
  float scale;
  if constexpr (kDynamic) {
    __shared__ float warp_maxima[kWarps];
    __shared__ float row_scale;
    float maximum = 0.0f;
    for (int k = threadIdx.x; k < hidden; k += kThreads) {
      maximum = fmaxf(maximum, fabsf(to_float(values[k])));
    }
    maximum = warp_max(maximum);
    if (threadIdx.x % 32 == 0) warp_maxima[threadIdx.x / 32] = maximum;
    __syncthreads();
    if (threadIdx.x < 32) {
      maximum = warp_max(threadIdx.x < kWarps ? warp_maxima[threadIdx.x] : 0.0f);
      if (threadIdx.x == 0) scales[row] = row_scale = scale_from_max(maximum);
    }
    __syncthreads();
    scale = row_scale;
  } else {
    scale = scales[row_scales ? row : 0];
  }
  for (int k = threadIdx.x; k < hidden; k += kThreads) {
    codes[row * hidden + k] = quantize(to_float(values[k]), scale);
  }
}

template <bool kPacked, int kStride>
__device__ void copy_weight_tile(
    signed char (&b)[kStages][kPacked ? kWeightWarps : kWarps][kMma][kStride],
    const signed char* weight, int base, int column_start, int hidden,
    int width, bool vector_weights) {
  for (int index = threadIdx.x; index < kStages * kW8OutputTile; index += kThreads) {
    const int stage = index / kW8OutputTile;
    const int column = index % kW8OutputTile;
    const int n = column_start + column;
    const int k = base + stage * kMma;
    auto* destination = b[stage][column / kMma][column % kMma];
    if (vector_weights) {
      if (n < width && (kPacked || k < hidden)) {
        const int offset = kPacked ? ((base / kMma + stage) * width + n) * kMma
                                  : n * hidden + k;
        const unsigned address = __cvta_generic_to_shared(destination);
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16;"
                     :: "r"(address), "l"(weight + offset) : "memory");
      } else {
        *reinterpret_cast<int4*>(destination) = int4{};
      }
    } else {
#pragma unroll
      for (int offset = 0; offset < kMma; ++offset) {
        destination[offset] = n < width && k + offset < hidden
            ? weight[n * hidden + k + offset] : 0;
      }
    }
  }
  if (vector_weights) asm volatile("cp.async.commit_group;" ::: "memory");
}

template <bool kWarpPrivate>
__device__ void copy_compact_tile(
    signed char (&b)[kStages][kWeightWarps][kMma][16],
    bool (&narrow)[kStages][kWeightWarps], const signed char* weight,
    const int* offsets, const int* cached, int tile, int stripe, int width, unsigned weight_size) {
  const int panels = (width + kMma - 1) / kMma;
  const auto copy_column = [&](int stage, int panel, int column) {
    auto* destination = b[stage][panel][column];
    const int n = stripe * kWeightWarps + panel;
    if (n < panels) {
      const int offset = cached == nullptr
          ? offsets[(tile * kStages + stage) * panels + n]
          : cached[stage * kWeightWarps + panel];
      const bool is_narrow = offset >= 0;
      const unsigned start = is_narrow ? offset : ~offset;
      if (start % 128 == 0 && start + (is_narrow ? 128 : 256) <= weight_size) {
        if (is_narrow) {
          if constexpr (kWarpPrivate) {
            // One 16-byte copy brings in two adjacent compressed columns.
            if (column % 2 == 0) {
              const unsigned address = __cvta_generic_to_shared(b[stage][panel][column / 2]);
              asm volatile("cp.async.cg.shared.global [%0], [%1], 16;"
                           :: "r"(address), "l"(weight + start + column * 8) : "memory");
            }
          } else {
            const unsigned address = __cvta_generic_to_shared(destination);
            asm volatile("cp.async.ca.shared.global [%0], [%1], 8;"
                         :: "r"(address), "l"(weight + start + column * 8) : "memory");
          }
        } else {
          const unsigned address = __cvta_generic_to_shared(destination);
          asm volatile("cp.async.cg.shared.global [%0], [%1], 16;"
                       :: "r"(address), "l"(weight + start + column * 16) : "memory");
        }
        if (column == 0) narrow[stage][panel] = is_narrow;
        return;
      }
    }
    *reinterpret_cast<int4*>(destination) = int4{};
    if (column == 0) narrow[stage][panel] = false;
  };
  if constexpr (kWarpPrivate) {
    const int warp = threadIdx.x / 32;
    if (warp == kWeightWarps) return;
    for (int index = threadIdx.x % 32; index < kStages * kMma; index += 32) {
      copy_column(index / kMma, warp, index % kMma);
    }
  } else {
    for (int index = threadIdx.x; index < kStages * kW8OutputTile; index += kThreads) {
      copy_column(index / kW8OutputTile, index / kMma % kWeightWarps, index % kMma);
    }
  }
  asm volatile("cp.async.commit_group;" ::: "memory");
}

__device__ unsigned sign_extend_nibbles(unsigned value) {
  const unsigned nibbles = value & 0x0f0f0f0f;
  return nibbles | ((nibbles & 0x08080808) * 30);
}

__device__ unsigned load_code_word(const signed char* row, int chunk) {
  const auto* words = reinterpret_cast<const unsigned*>(row);
  return words[chunk];
}

template <bool kWarpPrivate>
__device__ unsigned load_b_word(
    const signed char (&panel)[16][16], int column, int chunk, bool narrow) {
  if constexpr (!kWarpPrivate) {
    const unsigned value = load_code_word(panel[column], narrow ? chunk / 2 : chunk);
    return narrow ? sign_extend_nibbles(value >> (4 * (chunk % 2))) : value;
  }
  if (!narrow) return load_code_word(panel[column], chunk);
  const unsigned value = load_code_word(panel[column / 2], (column % 2) * 2 + chunk / 2);
  return sign_extend_nibbles(value >> (4 * (chunk % 2)));
}

__device__ void mma_s8(int (&c)[4], unsigned a0, unsigned a2, unsigned b0, unsigned b1) {
  // Decode supports up to eight rows, so A's second group of eight is zero.
  asm volatile(
      "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
      "{%0, %1, %2, %3}, {%4, %8, %5, %8}, {%6, %7}, {%0, %1, %2, %3};"
      : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
      : "r"(a0), "r"(a2), "r"(b0), "r"(b1), "r"(0u));
}

template <typename T, bool kPrequantized, bool kPacked, int kBatch, bool kCompact,
          bool kWarpPrivate, bool kResidual, bool kLayerNorm>
__global__ void fused_w8a8_kernel(
    const void* __restrict__ input, const signed char* __restrict__ weight,
    const float* __restrict__ weight_scale, const float* __restrict__ activation_scale,
    const float* __restrict__ bias, int runtime_batch, int hidden, int width, int splits,
    bool row_scales, bool column_scales, float eps,
    int* __restrict__ partial, int* __restrict__ counters,
    T* __restrict__ output, int* __restrict__ projection, int* __restrict__ squares,
    const int* __restrict__ weight_offsets, unsigned weight_size,
    const T* __restrict__ residual, T* __restrict__ residual_out,
    const int* __restrict__ weight_sums, int* __restrict__ sums) {
  constexpr int kStatsWidth = kPartialWidth + int(kLayerNorm);
  constexpr int kStride = kPacked ? 16 : 32;
  constexpr int kActivationRows = kCompact ? 8 : kMma;
  const int batch = kBatch == 0 ? runtime_batch : kBatch;
  __shared__ __align__(32) signed char a[kStages][kActivationRows][kStride];
  constexpr int kBWarps = kPacked ? kWeightWarps : kWarps;
  __shared__ __align__(32) signed char b[kPacked ? 2 : 1][kStages][kBWarps][kMma][kStride];
  __shared__ bool narrow[kCompact ? 2 : 1][kStages][kWeightWarps];
  __shared__ int compact_offsets[kCompact ? kCachedTiles * kOffsetsPerTile : 1];
  __shared__ __align__(32) int accumulators[kWarps][kActivationRows * kMma];
  __shared__ float scales[8];
  __shared__ float inverse_scales[kPacked && !kPrequantized ? 8 : 1];
  __shared__ float output_factor[8];
  __shared__ int local_row_sums[kLayerNorm ? 8 : 1];
  __shared__ int output_sums[kLayerNorm ? 8 : 1];
  __shared__ bool last;
  extern __shared__ __align__(16) signed char block_codes[];

  const int stripe = blockIdx.x;
  const int split = blockIdx.y;
  const int lane = threadIdx.x % 32;
  const int warp = threadIdx.x / 32;
  const int tiles = (hidden + kW8KTile - 1) / kW8KTile;
  const int tile_start = tiles * split / splits;
  const int tile_end = tiles * (split + 1) / splits;
  const int split_width = (tile_end - tile_start) * kW8KTile;
  const int column_start = stripe * kW8OutputTile;
  const bool vector_weights = kPacked ||
      (hidden % kMma == 0) && ((reinterpret_cast<uintptr_t>(weight) & 15) == 0);
  const bool vector_codes = kPrequantized && hidden % kMma == 0 &&
      (reinterpret_cast<uintptr_t>(input) & 15) == 0;
  const auto* float_input = static_cast<const T*>(input);
  const auto* integer_input = static_cast<const signed char*>(input);
  const auto load_activation = [&](int index) -> T {
    if constexpr (kResidual) return __hadd(float_input[index], residual[index]);
    return float_input[index];
  };
  const auto stage_activation = [&](int index) -> float {
    const T value = load_activation(index);
    // Only one N stripe writes the sum. Its K splits own disjoint slices.
    if constexpr (kResidual) {
      if (stripe == 0) residual_out[index] = value;
    }
    return to_float(value);
  };

  const bool cache_offsets = kCompact && tile_end - tile_start <= kCachedTiles;
  const auto copy_weights = [&](int buffer, int tile) {
    if constexpr (kCompact) {
      const int* cached = cache_offsets && tile != tile_start
          ? &compact_offsets[(tile - tile_start - 1) * kOffsetsPerTile] : nullptr;
      copy_compact_tile<kWarpPrivate>(
          b[buffer], narrow[buffer], weight, weight_offsets, cached,
          tile, stripe, width, weight_size);
    } else {
      copy_weight_tile<kPacked>(b[buffer], weight, tile * kW8KTile, column_start, hidden,
                                width, vector_weights);
    }
  };
  copy_weights(0, tile_start);
  if constexpr (kCompact) {
    if (cache_offsets) {
      // Fetch the remaining descriptors while the first weight tile is in flight.
      const int panels = (width + kMma - 1) / kMma;
      for (int index = threadIdx.x; index < (tile_end - tile_start - 1) * kOffsetsPerTile;
           index += kThreads) {
        const int n = stripe * kWeightWarps + index % kWeightWarps;
        if (n < panels) {
          const int stage = (tile_start + 1) * kStages + index / kWeightWarps;
          compact_offsets[index] = weight_offsets[stage * panels + n];
        }
      }
    }
  }
  if (!kPrequantized && activation_scale == nullptr) {
    if (warp < batch) {
      float maximum = 0.0f;
      const int offset = warp * hidden;
      const auto* row = float_input + offset;
      const auto* skip = kResidual ? residual + offset : nullptr;
      if (kPacked && hidden % 8 == 0 &&
          ((reinterpret_cast<uintptr_t>(row) | reinterpret_cast<uintptr_t>(skip)) & 15) == 0) {
        maximum = vector_absmax<T, kResidual>(row, skip, hidden, lane);
      } else {
        for (int k = lane; k < hidden; k += 32) {
          maximum = fmaxf(maximum, fabsf(to_float(load_activation(offset + k))));
        }
      }
      if constexpr (kPacked) {
        maximum = __uint_as_float(__reduce_max_sync(0xffffffff, __float_as_uint(maximum)));
      } else {
        maximum = warp_max(maximum);
      }
      if (lane == 0) scales[warp] = scale_from_max(maximum);
    }
  } else if (threadIdx.x < batch) {
    scales[threadIdx.x] = activation_scale[row_scales ? threadIdx.x : 0];
  }
  if constexpr (kPacked && !kPrequantized) {
    if ((activation_scale == nullptr && warp < batch && lane == 0) ||
        (activation_scale != nullptr && threadIdx.x < batch)) {
      const int row = activation_scale == nullptr ? warp : threadIdx.x;
      const float inverse = 1.0f / scales[row];
      inverse_scales[row] = inverse >= FLT_MIN && isfinite(inverse) ? inverse : 0.0f;
    }
    // Inactive activation rows stay zero across all K tiles.
    if (threadIdx.x < kStages * kActivationRows && threadIdx.x % kActivationRows >= batch) {
      const int stage = threadIdx.x / kActivationRows;
      const int row = threadIdx.x % kActivationRows;
      *reinterpret_cast<int4*>(a[stage][row]) = int4{};
    }
  }
  __syncthreads();
  if constexpr (kWarpPrivate) {
    for (int row = 0; row < batch; ++row) {
      const int start = tile_start * kW8KTile;
      for (int k = threadIdx.x; k < split_width; k += kThreads) {
        const int source = start + k;
        block_codes[row * split_width + k] = source < hidden
            ? quantize_with_reciprocal(stage_activation(row * hidden + source),
                                       scales[row], inverse_scales[row])
            : 0;
      }
    }
    __syncthreads();
  }

  wmma::fragment<wmma::accumulator, kMma, kMma, kMma, int> accumulator;
  wmma::fill_fragment(accumulator, 0);
  int compact_acc[2][4]{};
  int local_sum = 0;
  for (int tile = tile_start; tile < tile_end; ++tile) {
    const int base = tile * kW8KTile;
    const int buffer = kPacked ? (tile - tile_start) % 2 : 0;
    if constexpr (kPacked) {
      if (tile + 1 < tile_end) {
        copy_weights(buffer ^ 1, tile + 1);
      }
    } else if (tile != tile_start) {
      copy_weight_tile<false>(b[0], weight, base, column_start, hidden, width, vector_weights);
    }
    if constexpr (kWarpPrivate) {
      // The split's activation codes are already available to every warp.
    } else if constexpr (kPacked && !kPrequantized) {
      const int index = threadIdx.x;
      const int row = index / kW8KTile;
      const int stage = index / kMma % kStages;
      const int offset = index % kMma;
      for (int active_row = row; active_row < batch; active_row += kThreads / kW8KTile) {
        const int k = base + stage * kMma + offset;
        const signed char code = k < hidden
            ? quantize_with_reciprocal(stage_activation(active_row * hidden + k),
                                       scales[active_row], inverse_scales[active_row])
            : 0;
        a[stage][active_row][offset] = code;
      }
    } else if (vector_codes) {
      for (int index = threadIdx.x; index < kStages * kMma; index += kThreads) {
        const int stage = index / kMma;
        const int row = index % kMma;
        const int k = base + stage * kMma;
        int4 values{};
        if (row < batch && k < hidden) {
          values = *reinterpret_cast<const int4*>(integer_input + row * hidden + k);
        }
        *reinterpret_cast<int4*>(a[stage][row]) = values;
        if constexpr (!kPacked) {
          *reinterpret_cast<int4*>(b[buffer][stage][kWeightWarps][row]) = values;
        }
      }
    } else {
      for (int index = threadIdx.x; index < kStages * kMma * kMma; index += kThreads) {
        const int stage = index / (kMma * kMma);
        const int row = index / kMma % kMma;
        const int offset = index % kMma;
        const int k = base + stage * kMma + offset;
        signed char code = 0;
        if (row < batch && k < hidden) {
          const int source = row * hidden + k;
          if constexpr (kPrequantized) code = integer_input[source];
          else code = quantize(stage_activation(source), scales[row]);
        }
        a[stage][row][offset] = code;
        if constexpr (!kPacked) b[buffer][stage][kWeightWarps][row][offset] = code;
      }
    }
    if (kPacked && tile + 1 < tile_end) {
      // Consume the current tile while the next group can remain in flight.
      asm volatile("cp.async.wait_group 1;" ::: "memory");
    } else if (vector_weights) {
      asm volatile("cp.async.wait_group 0;" ::: "memory");
    }
    if constexpr (kWarpPrivate) __syncwarp();
    else __syncthreads();
    if constexpr (kLayerNorm) {
      if (warp == kWeightWarps) {
#pragma unroll
        for (int stage = 0; stage < kStages; ++stage) {
          const int bytes = static_cast<int>(load_code_word(a[stage][lane / 4], lane % 4));
          local_sum = __dp4a(bytes, 0x01010101, local_sum);
        }
      }
    }
    if constexpr (kCompact) {
      const int row = lane / 4;
      const int chunk = lane % 4;
#pragma unroll
      for (int stage = 0; stage < kStages; stage += 2) {
        const int code_index = row * split_width + (tile - tile_start) * kW8KTile + stage * kMma;
        const unsigned a0 = kWarpPrivate
            ? (row < batch ? load_code_word(block_codes + code_index, chunk) : 0u)
            : load_code_word(a[stage][row], chunk);
        const unsigned a2 = kWarpPrivate
            ? (row < batch ? load_code_word(block_codes + code_index + kMma, chunk) : 0u)
            : load_code_word(a[stage + 1][row], chunk);
        if (warp == kWeightWarps) {
          mma_s8(compact_acc[0], a0, a2, a0, a2);
        } else {
#pragma unroll
          for (int half = 0; half < 2; ++half) {
            const int column = row + half * 8;
            mma_s8(compact_acc[half], a0, a2,
                   load_b_word<kWarpPrivate>(b[buffer][stage][warp], column, chunk,
                                             narrow[buffer][stage][warp]),
                   load_b_word<kWarpPrivate>(b[buffer][stage + 1][warp], column, chunk,
                                             narrow[buffer][stage + 1][warp]));
          }
        }
      }
    } else {
#pragma unroll
      for (int stage = 0; stage < kStages; ++stage) {
        wmma::fragment<wmma::matrix_a, kMma, kMma, kMma, signed char, wmma::row_major> a_fragment;
        wmma::fragment<wmma::matrix_b, kMma, kMma, kMma, signed char, wmma::col_major> b_fragment;
        wmma::load_matrix_sync(a_fragment, &a[stage][0][0], kStride);
        // Packed weights leave the statistics warp free to read A as Qx transposed.
        const auto* b_tile = kPacked && warp == kWeightWarps
            ? &a[stage][0][0] : &b[buffer][stage][warp][0][0];
        wmma::load_matrix_sync(b_fragment, b_tile, kStride);
        wmma::mma_sync(accumulator, a_fragment, b_fragment, accumulator);
      }
    }
    if constexpr (kWarpPrivate) __syncwarp();
    else __syncthreads();
  }
  if constexpr (kCompact) {
    const int index = (lane / 4) * kMma + (lane % 4) * 2;
    accumulators[warp][index] = compact_acc[0][0];
    accumulators[warp][index + 1] = compact_acc[0][1];
    if (warp < kWeightWarps) {
      accumulators[warp][index + 8] = compact_acc[1][0];
      accumulators[warp][index + 9] = compact_acc[1][1];
    }
  } else {
    wmma::store_matrix_sync(accumulators[warp], accumulator, kMma, wmma::mem_row_major);
  }
  if constexpr (kLayerNorm) {
    if (warp == kWeightWarps) {
      const int row = lane / 4;
      const int row_sum = __reduce_add_sync(0xfu << (row * 4), local_sum);
      if (lane % 4 == 0 && row < batch) local_row_sums[row] = row_sum;
    }
  }
  __syncthreads();

  const auto local_value = [&](int row, int column) {
    if constexpr (kLayerNorm) {
      if (column == kW8OutputTile + 1) return local_row_sums[row];
    }
    return column == kW8OutputTile
        ? accumulators[kWeightWarps][row * kMma + row]
        : accumulators[column / kMma][row * kMma + column % kMma];
  };
  if (splits > 1) {
    int* destination = partial + (stripe * splits + split) * batch * kStatsWidth;
    for (int index = threadIdx.x; index < batch * kStatsWidth; index += kThreads) {
      destination[index] = local_value(index / kStatsWidth, index % kStatsWidth);
    }
    __syncthreads();
    if (threadIdx.x == 0) {
      // Each CTA publishes its scratch to the final CTA for this output stripe.
      cuda::atomic_ref<int, cuda::thread_scope_device> count(counters[stripe]);
      last = count.fetch_add(1, cuda::memory_order_acq_rel) == splits - 1;
      if (last) count.store(0, cuda::memory_order_relaxed);
    }
    __syncthreads();
    if (!last) return;
  }

  const auto reduced_value = [&](int row, int column) {
    if (splits == 1) return local_value(row, column);
    int value = 0;
    const int* source = partial + (stripe * splits * batch + row) * kStatsWidth + column;
    for (int part = 0; part < splits; ++part) value += source[part * batch * kStatsWidth];
    return value;
  };
  if (threadIdx.x < batch) {
    const int sum = reduced_value(threadIdx.x, kW8OutputTile);
    const float scale = scales[threadIdx.x];
    if constexpr (kLayerNorm) {
      const int row_sum = reduced_value(threadIdx.x, kW8OutputTile + 1);
      output_sums[threadIdx.x] = row_sum;
      output_factor[threadIdx.x] = quantized_layernorm_factor(row_sum, sum, hidden, scale, eps);
      if (sums && stripe == 0) sums[threadIdx.x] = row_sum;
    } else {
      const float integer_rms = sqrtf(static_cast<float>(sum) / hidden);
      output_factor[threadIdx.x] = sum == 0 ? 0.0f
          : 1.0f / hypotf(integer_rms, sqrtf(eps) / scale);
    }
    if (squares && stripe == 0) squares[threadIdx.x] = sum;
  }
  __syncthreads();
  for (int index = threadIdx.x; index < batch * kW8OutputTile; index += kThreads) {
    const int row = index / kW8OutputTile;
    const int column = index % kW8OutputTile;
    const int n = column_start + column;
    if (n < width) {
      const int dot = reduced_value(row, column);
      float centered = static_cast<float>(dot);
      if constexpr (kLayerNorm) {
        centered = centered_integer_dot(dot, output_sums[row], weight_sums[n], hidden);
      }
      const float normalized_dot = centered * output_factor[row];
      output[row * width + n] = from_float<T>(fmaf(
          normalized_dot, weight_scale[column_scales ? n : 0], bias ? bias[n] : 0.0f));
      if (projection) projection[row * width + n] = dot;
    }
  }
}

template <typename T, bool kPrequantized, bool kPacked, bool kCompact, bool kResidual,
          bool kLayerNorm = false>
void launch_typed(
    const at::Tensor& input, const at::Tensor& weight, const at::Tensor& weight_scale,
    const at::Tensor& activation_scale, const at::Tensor& bias, float eps,
    int splits, const at::Tensor& partial, const at::Tensor& counters,
    at::Tensor& output, at::Tensor& projection, at::Tensor& squares,
    const at::Tensor& weight_offsets, const at::Tensor& residual, at::Tensor& residual_out,
    const at::Tensor& weight_sums = {}, at::Tensor* sums = nullptr) {
  const int width = output.size(-1);
  dim3 grid((width + kW8OutputTile - 1) / kW8OutputTile, splits);
  const auto stream = at::cuda::getCurrentCUDAStream();
  const auto launch = [&](auto batch, auto warp_private, int shared_bytes) {
    constexpr int kBatch = decltype(batch)::value;
    constexpr bool kWarpPrivate = decltype(warp_private)::value;
    fused_w8a8_kernel<T, kPrequantized, kPacked, kBatch, kCompact, kWarpPrivate, kResidual,
                      kLayerNorm>
        <<<grid, kThreads, shared_bytes, stream>>>(
            input.const_data_ptr(), weight.const_data_ptr<int8_t>(),
            weight_scale.const_data_ptr<float>(),
            activation_scale.defined() ? activation_scale.const_data_ptr<float>() : nullptr,
            bias.defined() ? bias.const_data_ptr<float>() : nullptr, input.size(0),
            input.size(-1), width, splits,
            activation_scale.defined() && activation_scale.numel() > 1,
            weight_scale.numel() > 1, eps, partial.defined() ? partial.data_ptr<int>() : nullptr,
            counters.defined() ? counters.data_ptr<int>() : nullptr, static_cast<T*>(output.data_ptr()),
            projection.defined() ? projection.data_ptr<int>() : nullptr,
            squares.defined() ? squares.data_ptr<int>() : nullptr,
            kCompact ? weight_offsets.const_data_ptr<int>() : nullptr,
            kCompact ? weight.numel() : 0,
            kResidual ? static_cast<const T*>(residual.const_data_ptr()) : nullptr,
            kResidual ? static_cast<T*>(residual_out.data_ptr()) : nullptr,
            kLayerNorm ? weight_sums.const_data_ptr<int>() : nullptr,
            sums && sums->defined() ? sums->data_ptr<int>() : nullptr);
  };
  const auto select_schedule = [&](auto batch) {
    constexpr int kBatch = decltype(batch)::value;
    if constexpr (kCompact && kBatch > 0) {
      const int tiles = (input.size(-1) + kW8KTile - 1) / kW8KTile;
      const int max_tiles = (tiles + splits - 1) / splits;
      if (width <= 8192 && max_tiles <= kCachedTiles) {
        launch(batch, std::true_type{}, kBatch * max_tiles * kW8KTile);
        return;
      }
    }
    launch(batch, std::false_type{}, 0);
  };
  if constexpr (kPacked && !kPrequantized && !kLayerNorm) {
    switch (input.size(0)) {
      case 1: select_schedule(std::integral_constant<int, 1>{}); break;
      case 2: select_schedule(std::integral_constant<int, 2>{}); break;
      case 3: select_schedule(std::integral_constant<int, 3>{}); break;
      case 4: select_schedule(std::integral_constant<int, 4>{}); break;
      default: select_schedule(std::integral_constant<int, 0>{}); break;
    }
  } else {
    select_schedule(std::integral_constant<int, 0>{});
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

template <typename T>
void launch_quantize_typed(
    const at::Tensor& input, bool dynamic, at::Tensor& codes, const at::Tensor& scales) {
  const auto* values = static_cast<const T*>(input.const_data_ptr());
  const auto stream = at::cuda::getCurrentCUDAStream();
  if (dynamic) {
    quantize_w8a8_kernel<T, true><<<input.size(0), kThreads, 0, stream>>>(
        values, input.size(-1), true, codes.data_ptr<int8_t>(), scales.data_ptr<float>());
  } else {
    quantize_w8a8_kernel<T, false><<<input.size(0), kThreads, 0, stream>>>(
        values, input.size(-1), scales.numel() > 1,
        codes.data_ptr<int8_t>(), scales.data_ptr<float>());
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

}  // namespace

void launch_quantize_w8a8(
    const at::Tensor& input, bool dynamic, at::Tensor& codes, const at::Tensor& scales) {
  if (input.scalar_type() == at::kHalf) {
    launch_quantize_typed<__half>(input, dynamic, codes, scales);
  } else {
    launch_quantize_typed<__nv_bfloat16>(input, dynamic, codes, scales);
  }
}

void launch_fused_w8a8(
    const at::Tensor& input, const at::Tensor& weight, const at::Tensor& weight_scale,
    const at::Tensor& activation_scale, const at::Tensor& bias, float eps,
    int splits, const at::Tensor& partial, const at::Tensor& counters,
    at::Tensor& output, at::Tensor& projection, at::Tensor& squares,
    const at::Tensor& weight_offsets, const at::Tensor& residual, at::Tensor& residual_out,
    const at::Tensor& weight_sums, at::Tensor* sums) {
  const auto dispatch = [&](auto element) {
    using T = decltype(element);
    const auto launch = [&](auto prequantized, auto packed, auto compact, auto add) {
      launch_typed<T, decltype(prequantized)::value, decltype(packed)::value,
                   decltype(compact)::value, decltype(add)::value>(
          input, weight, weight_scale, activation_scale, bias, eps, splits,
          partial, counters, output, projection, squares, weight_offsets, residual, residual_out);
    };
    const auto floating = [&](auto add) {
      if (weight_offsets.defined()) {
        launch(std::false_type{}, std::true_type{}, std::true_type{}, add);
      } else if (weight.dim() == 4) {
        launch(std::false_type{}, std::true_type{}, std::false_type{}, add);
      } else {
        launch(std::false_type{}, std::false_type{}, std::false_type{}, add);
      }
    };
    if (weight_sums.defined()) {
      const auto layernorm = [&](auto add) {
        launch_typed<T, false, true, false, decltype(add)::value, true>(
            input, weight, weight_scale, activation_scale, bias, eps, splits, partial, counters,
            output, projection, squares, weight_offsets, residual, residual_out, weight_sums, sums);
      };
      if (residual.defined()) layernorm(std::true_type{});
      else layernorm(std::false_type{});
    } else if (input.scalar_type() == at::kChar) {
      if (weight.dim() == 4) {
        launch(std::true_type{}, std::true_type{}, std::false_type{}, std::false_type{});
      } else {
        launch(std::true_type{}, std::false_type{}, std::false_type{}, std::false_type{});
      }
    } else if (residual.defined()) {
      floating(std::true_type{});
    } else {
      floating(std::false_type{});
    }
  };
  if (output.scalar_type() == at::kHalf) dispatch(__half{});
  else dispatch(__nv_bfloat16{});
}
