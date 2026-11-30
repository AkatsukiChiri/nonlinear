#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cuda/atomic>
#include <cstdint>
#include <type_traits>

#include "marlin_awq_primitives.cuh"

namespace {

constexpr int kMmaM = 16;
constexpr int kMmaN = 8;
constexpr int kMmaK = 16;
constexpr int kPackedBlockK = 64;
constexpr int kWideSplitK = 4;
constexpr int kNarrowSplitK = 8;
constexpr int kVectorActivationSplitK = 4;

__host__ __device__ inline int choose_split_count(int hidden_dim,
                                                   int stripe_count) {
  // A narrow N grid leaves most SMs without a resident CTA.  Double the K
  // partitioning only in that case; wide projections already have enough
  // independent stripes and avoid the extra global partial reduction.
  const int preferred_splits = stripe_count <= 82 ? kNarrowSplitK : kWideSplitK;
  if (hidden_dim % (preferred_splits * kPackedBlockK) == 0) return preferred_splits;
  return hidden_dim >= 2 * kPackedBlockK ? 2 : 1;
}

struct FragmentA { uint32_t values[4]; };
struct FragmentB { half2 values[2]; };
struct FragmentC { float values[4]; };

template <bool kEvictWeights>
__device__ inline void cp_async_16(void* shared_ptr, const void* global_ptr,
                                  int source_bytes = 16) {
  const uint32_t shared_address =
      static_cast<uint32_t>(__cvta_generic_to_shared(shared_ptr));
  if constexpr (kEvictWeights) {
    uint64_t policy;
    asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;\n" : "=l"(policy));
    asm volatile("cp.async.cg.shared.global.L2::cache_hint [%0], [%1], 16, %2, %3;\n"
                 : : "r"(shared_address), "l"(global_ptr), "r"(source_bytes), "l"(policy));
  } else {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
                 : : "r"(shared_address), "l"(global_ptr), "r"(source_bytes));
  }
}

__device__ inline void cp_async_commit() {
  asm volatile("cp.async.commit_group;\n" ::);
}

__device__ inline void cp_async_wait_all() {
  asm volatile("cp.async.wait_group 0;\n" ::);
}

template <bool kHalfM>
__device__ inline void load_a_fragment(FragmentA& fragment,
                                       const half* shared_a, int lane, int row_xor = 0) {
  if constexpr (kHalfM) {
    const uint32_t address = static_cast<uint32_t>(__cvta_generic_to_shared(
        shared_a + ((lane & 7) + row_xor) * kMmaK + (lane & 8)));
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];\n"
                 : "=r"(fragment.values[0]), "=r"(fragment.values[2])
                 : "r"(address));
    fragment.values[1] = fragment.values[3] = 0;
    return;
  }
  const uint32_t address = static_cast<uint32_t>(
      __cvta_generic_to_shared(shared_a + ((lane & 15) ^ row_xor) * kMmaK +
                               (lane >> 4) * 8));
  asm volatile(
      "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
      : "=r"(fragment.values[0]), "=r"(fragment.values[1]),
        "=r"(fragment.values[2]), "=r"(fragment.values[3])
      : "r"(address));
}

__device__ inline void mma(const FragmentA& a, const FragmentB& b,
                           FragmentC& c) {
  const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&b.values[0]);
  const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&b.values[1]);
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
      "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
      : "=f"(c.values[0]), "=f"(c.values[1]), "=f"(c.values[2]),
        "=f"(c.values[3])
      : "r"(a.values[0]), "r"(a.values[1]), "r"(a.values[2]),
        "r"(a.values[3]), "r"(b0), "r"(b1), "f"(c.values[0]),
        "f"(c.values[1]), "f"(c.values[2]), "f"(c.values[3]));
}

// Directly transplanted from vLLM gptq_marlin's dequant<half, kU4> path.
// q is prearranged as q0 | q2<<4 | q1<<16 | q3<<20, which yields
// half2(q0,q1), half2(q2,q3) in the exact B-register order of mma.sync.
__device__ inline FragmentB marlin_dequant_u4(uint32_t q) {
  const auto fragment = nonlinear::marlin_awq::dequantize_u4(q);
  return {fragment[0], fragment[1]};
}

// m16n8k16 B-fragment mapping used by Marlin. ``lane >> 2`` selects one N
// column; ``lane & 3`` selects two K rows, plus their counterparts eight rows
// later. The W4 values become the two half2 registers consumed by mma.sync,
// never an FP16 shared tile.
__device__ inline FragmentB load_dequantized_b_fragment(
    const uint8_t* packed, half2 zero_pair, half2 scale_pair,
    int mma_n_begin, int lane) {
  // Model-load packing stores q0,q2,q1,q3 in one lossless uint16 record.
  // This replaces the old four byte/nibble shared loads per fragment.
  const int n_tile = mma_n_begin >> 4;
  const int half_tile = (mma_n_begin >> 3) & 1;
  const uint16_t compact = reinterpret_cast<const uint16_t*>(packed)[
      n_tile * 64 + half_tile * 32 + lane];
  // Expand [low, high] to [low, 0, high, 0] for the Marlin LOP3 masks.
  const uint32_t quantized = __byte_perm(compact, 0, 0x4140);
  FragmentB fragment = marlin_dequant_u4(quantized);
  fragment.values[0] = __hmul2(__hsub2(fragment.values[0], zero_pair), scale_pair);
  fragment.values[1] = __hmul2(__hsub2(fragment.values[1], zero_pair), scale_pair);
  return fragment;
}

template <int kStripeN>
__device__ inline void store_accumulator(const FragmentC& accumulator,
                                         float* results, int row0, int column0,
                                         int active_rows) {
  if (row0 < active_rows) {
    results[row0 * kStripeN + column0] = accumulator.values[0];
    results[row0 * kStripeN + column0 + 1] = accumulator.values[1];
  }
  if (row0 + 8 < active_rows) {
    results[(row0 + 8) * kStripeN + column0] = accumulator.values[2];
    results[(row0 + 8) * kStripeN + column0 + 1] = accumulator.values[3];
  }
}

template <bool kResidual, typename Vector>
__device__ inline Vector load_activation(
    const Vector* input, const half* residual, half* updated, int index,
    bool write_residual) {
  Vector value = input[index];
  if constexpr (kResidual) {
    const Vector skip = reinterpret_cast<const Vector*>(residual)[index];
    if constexpr (sizeof(Vector) == sizeof(int4)) {
      auto* pairs = reinterpret_cast<half2*>(&value);
      const auto* skip_pairs = reinterpret_cast<const half2*>(&skip);
#pragma unroll
      for (int i = 0; i < 4; ++i) pairs[i] = __hadd2(pairs[i], skip_pairs[i]);
    } else if constexpr (sizeof(Vector) == sizeof(half2)) {
      value = __hadd2(value, skip);
    } else {
      value = __hadd(value, skip);
    }
    if (write_residual) reinterpret_cast<Vector*>(updated)[index] = value;
  }
  return value;
}

__device__ inline float warp_sum(float value) {
  for (int delta = 16; delta > 0; delta >>= 1) {
    value += __shfl_down_sync(0xffffffff, value, delta);
  }
  return value;
}

template <int kThreads, int kStripeN, bool kDynamicB,
          bool kPrefetchMetadata = false, bool kVectorActivation = false,
          bool kEvictWeights = false, bool kResidual = false,
          bool kVectorStats = false, bool kLayerNorm = false,
          int kQkvSplitK = 0, bool kWideKTile = false, bool kSplitLayerNormStats = false>
__global__ __launch_bounds__(kThreads) void w4a16_marlin_sentinel_direct_kernel(
    const half* __restrict__ input, const half* __restrict__ gamma,
    const uint8_t* __restrict__ qweight, const uint8_t* __restrict__ zeros,
    const half* __restrict__ scales, const half* __restrict__ bias,
    half* __restrict__ output, float* __restrict__ workspace,
    int* __restrict__ locks, int batch, int hidden_dim, int logical_out_dim,
    int physical_out_dim, float eps, const half* __restrict__ residual,
    half* __restrict__ updated, const float* __restrict__ mean_correction,
    const float* __restrict__ affine_offset) {
  constexpr int kBlockK = kWideKTile ? 2 * kPackedBlockK : kPackedBlockK;
  __shared__ __align__(16) half a_tile[kMmaM * kBlockK];
  // Row zero publishes gamma with A, so the mixed B fragment avoids global loads.
  __shared__ __align__(kVectorActivation ? 16 : 4)
      half shared_gamma[kDynamicB ? kBlockK : 1];
  // Keep W4 packed in shared memory. Each stage holds one or two K64
  // records from the model-load layout, depending on the MMA loop tile.
  constexpr int kPackedStageBytes = kBlockK * (kStripeN / 2);
  static_assert(2 * kPackedStageBytes >= kMmaM * kStripeN * sizeof(float));
  __shared__ __align__(16) float weight_staging[2 * kPackedStageBytes / sizeof(float)];
  auto* packed_b = reinterpret_cast<uint8_t (*)[kPackedStageBytes]>(weight_staging);
  __shared__ __align__(16) float sentinel_results[kDynamicB ? 1 : kMmaM * kStripeN];
  // The final main-loop barrier retires all reads from weight_staging.
  float* results = kDynamicB ? weight_staging : sentinel_results;

  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  // A split-first grid places its K slices on the X axis. The specialized
  // launcher can instead put the output stripes there for narrow batches.
  const bool split_first = kQkvSplitK ? gridDim.x == kQkvSplitK
      : (kDynamicB && gridDim.x <= 16 && gridDim.y > 16);
  const int stripe = split_first ? blockIdx.y : blockIdx.x;
  const int split = split_first ? blockIdx.x : blockIdx.y;
  // Use a compile-time split count for the specialized QKV reduction.
  const int split_count = kQkvSplitK ? kQkvSplitK : (split_first ? gridDim.x : gridDim.y);
  if constexpr (kQkvSplitK) hidden_dim = 4096;
  // All stripes consume their local sum; only stripe zero publishes it.
  const bool write_residual = stripe == 0;
  const int stripe_begin = stripe * kStripeN;
  const int active_rows = kDynamicB ? batch : batch * 2;
  const int real_columns = kSplitLayerNormStats ? kStripeN
      : kStripeN - (kDynamicB ? batch + int(kLayerNorm) : 1);
  const int square_column = real_columns + int(kLayerNorm);
  // In the wide layout a warp owns the same N16 position in both panels.
  constexpr int kPanels = 2 * kStripeN / kThreads;
  constexpr int kPanelN = kStripeN / kPanels;
  FragmentC accumulator0[kPanels]{};
  FragmentC accumulator1[kPanels]{};

  // The K/N physical layout is 16-byte aligned: a 32-column stripe starts
  // at 16 packed bytes and every K row has a multiple-of-16 byte stride.
  // Preload the first compact W4 tile; later tiles are fetched into the other
  // stage while this tile's four direct-register MMA operations execute.
  // Fragment-native blocks are contiguous [K64, stripe] records.  A K64,N
  // stripe has 2*N aligned 16-byte vectors, exactly one per thread.
  const int first_copy = threadIdx.x * 16;
  // In a K16 subtile each output column occupies four two-byte lane
  // records. Only elide full vectors at the end of the subtile.
  constexpr int subtile_bytes = kMmaK * (kStripeN / 2);
  const int copy_bytes = kDynamicB && !kSplitLayerNormStats &&
      first_copy % subtile_bytes >= subtile_bytes - ((batch + int(kLayerNorm)) / 2) * 16 ? 0 : 16;
  const int split_k_begin = split * (hidden_dim / split_count);
  const int split_k_end = (split + 1) * (hidden_dim / split_count);
  constexpr int stripe_bytes = kPackedBlockK * (kStripeN / 2);
  const int stripe_count = physical_out_dim / kStripeN;
  const int weight_k_stride = stripe_count * stripe_bytes;
  const uint8_t* weight_tile =
      qweight + (split_k_begin / kPackedBlockK) * weight_k_stride +
      stripe * stripe_bytes + first_copy;
  const auto copy_weights = [&](int destination, const uint8_t* source) {
#pragma unroll
    for (int copy = 0; copy < kPanels * (kBlockK / kPackedBlockK); ++copy) {
      const int offset = copy * kThreads * 16;
      const int source_offset =
          offset % stripe_bytes + (offset / stripe_bytes) * weight_k_stride;
      cp_async_16<kEvictWeights>(
          packed_b[destination] + first_copy + offset, source + source_offset, copy_bytes);
    }
    cp_async_commit();
  };
  copy_weights(0, weight_tile);
  struct WeightMetadata {
    half scale0, scale1;
    uint8_t zero0, zero1;
  };
  const int warp_column = warp * 16;
  const int metadata_column = stripe_begin + warp_column + (lane >> 2);
  const auto load_metadata = [&](int k, int panel) {
    const int column = (k >> 7) * physical_out_dim + metadata_column + panel * kPanelN;
    return WeightMetadata{
        scales[column], scales[column + kMmaN], zeros[column], zeros[column + kMmaN]};
  };
  WeightMetadata next_metadata[kPanels]{};
  if constexpr (kPrefetchMetadata) {
#pragma unroll
    for (int panel = 0; panel < kPanels; ++panel) {
      next_metadata[panel] = load_metadata(split_k_begin, panel);
    }
  }
  constexpr bool kStableLayerNorm = kLayerNorm && kVectorStats;
  __shared__ float row_mean[kLayerNorm ? 8 : 1];
  __shared__ float row_inv_std[kStableLayerNorm ? 8 : 1];
  const bool layernorm_aligned = ((reinterpret_cast<uintptr_t>(input) |
                                   reinterpret_cast<uintptr_t>(gamma)) & 3u) == 0;
  if constexpr (kStableLayerNorm) {
    // All K splits independently read the same row statistics. Center in
    // FP32 before squaring, and before converting the MMA operand to FP16.
    for (int row = warp; row < batch; row += kThreads / 32) {
      const half* row_input = input + row * hidden_dim;
      const float anchor = __half2float(row_input[0]);
      // Well-conditioned rows can form both moments in one vectorized pass.
      // Keep the original two-pass path for unaligned or cancellation-prone rows.
      if (hidden_dim == 4096 && (reinterpret_cast<uintptr_t>(row_input) & 15u) == 0) {
        float local_sum[4]{};
        float local_square_sum[4]{};
        const auto* vectors = reinterpret_cast<const int4*>(row_input);
        for (int k = lane; k < 4096 / 8; k += 32) {
          const int4 values = vectors[k];
          const auto* pairs = reinterpret_cast<const half2*>(&values);
#pragma unroll
          for (int i = 0; i < 4; ++i) {
            const float2 value = __half22float2(pairs[i]);
            const float first = value.x - anchor;
            const float second = value.y - anchor;
            local_sum[i] += first + second;
            local_square_sum[i] += fmaf(first, first, second * second);
          }
        }
        const float total = (local_sum[0] + local_sum[1]) + (local_sum[2] + local_sum[3]);
        const float total_sq = (local_square_sum[0] + local_square_sum[1]) +
            (local_square_sum[2] + local_square_sum[3]);
        const float mean = __shfl_sync(0xffffffff, warp_sum(total), 0) / 4096;
        const float second_moment = __shfl_sync(0xffffffff, warp_sum(total_sq), 0) / 4096;
        const float variance = fmaf(-mean, mean, second_moment);
        // Require the difference to retain at least one eighth of the raw moment.
        if (variance > second_moment * 0.125f) {
          if (lane == 0) {
            row_mean[row] = mean;
            row_inv_std[row] = rsqrtf(variance + eps);
          }
          continue;
        }
      }
      const auto* pairs = reinterpret_cast<const half2*>(row_input);
      float sum = 0.0f;
      if (layernorm_aligned) {
        for (int k = lane; k < hidden_dim / 2; k += 32) {
          const float2 values = __half22float2(pairs[k]);
          sum += (values.x - anchor) + (values.y - anchor);
        }
      } else {
        for (int k = lane; k < hidden_dim; k += 32) {
          sum += __half2float(row_input[k]) - anchor;
        }
      }
      const float mean = __shfl_sync(0xffffffff, warp_sum(sum), 0) / hidden_dim;
      float sum_sq = 0.0f;
      if (layernorm_aligned) {
        for (int k = lane; k < hidden_dim / 2; k += 32) {
          const float2 values = __half22float2(pairs[k]);
          const float first = (values.x - anchor) - mean;
          const float second = (values.y - anchor) - mean;
          sum_sq += fmaf(first, first, second * second);
        }
      } else {
        for (int k = lane; k < hidden_dim; k += 32) {
          const float centered = (__half2float(row_input[k]) - anchor) - mean;
          sum_sq = fmaf(centered, centered, sum_sq);
        }
      }
      sum_sq = warp_sum(sum_sq);
      if (lane == 0) {
        row_mean[row] = mean;
        row_inv_std[row] = rsqrtf(sum_sq / hidden_dim + eps);
      }
    }
    __syncthreads();
  }

  cp_async_wait_all();
  // Dynamic B publishes the initial weight tile at the loop's A-tile barrier.
  if constexpr (!kDynamicB) __syncthreads();

  float vector_sums[kVectorStats ? (8 + kThreads / 32 - 1) / (kThreads / 32) : 1]{};
  float activation_sum = 0.0f;
  float activation_square = 0.0f;
  const half* activation_row = kSplitLayerNormStats && warp < batch ? input + warp * hidden_dim : input;
  const float activation_anchor = kSplitLayerNormStats && warp < batch
      ? __half2float(activation_row[0]) : 0.0f;
  const half2* activation_pairs = reinterpret_cast<const half2*>(activation_row);
  const half2* gamma_pairs = reinterpret_cast<const half2*>(gamma);
  for (int k_base = split_k_begin, stage = 0; k_base < split_k_end;
       k_base += kBlockK, stage ^= 1) {
    // Only rows [0, 2*batch) contribute to valid output.  MMA still pads M
    // to 16, but its remaining rows are discarded, so eagerly constructing
    // their A values only wastes ALU instructions and shared-memory stores.
    if constexpr (kSplitLayerNormStats) {
      if (warp < batch) {
        const int k_pair = k_base / 2 + lane;
        float2 values;
        half2 g;
        if (layernorm_aligned) {
          values = __half22float2(activation_pairs[k_pair]);
          g = gamma_pairs[k_pair];
        } else {
          values = make_float2(__half2float(activation_row[2 * k_pair]),
                               __half2float(activation_row[2 * k_pair + 1]));
          g = __halves2half2(gamma[2 * k_pair], gamma[2 * k_pair + 1]);
        }
        const float first = (values.x - activation_anchor) * 0.5f;
        const float second = (values.y - activation_anchor) * 0.5f;
        activation_sum += first + second;
        activation_square += fmaf(first, first, second * second);
        constexpr int kPairsPerSubtile = kMmaK / 2;
        const int offset = (lane / kPairsPerSubtile * kMmaM + warp) *
            kPairsPerSubtile + lane % kPairsPerSubtile;
        reinterpret_cast<half2*>(a_tile)[offset] = __hmul2(__floats2half2_rn(first, second), g);
      }
    } else if constexpr (kLayerNorm) {
      if (layernorm_aligned) {
        constexpr int kPairsPerRow = kBlockK / 2;
        constexpr int kPairsPerSubtile = kMmaK / 2;
        auto* shared_pairs = reinterpret_cast<half2*>(a_tile);
        for (int index = threadIdx.x; index < batch * kPairsPerRow; index += kThreads) {
          const int row = index / kPairsPerRow;
          const int local = index % kPairsPerRow;
          const int k_pair = k_base / 2 + local;
          const half* row_input = input + row * hidden_dim;
          const float anchor = __half2float(row_input[0]);
          const half2 raw = reinterpret_cast<const half2*>(row_input)[k_pair];
          const half2 gamma_pair = reinterpret_cast<const half2*>(gamma)[k_pair];
          const int offset = (local / kPairsPerSubtile * kMmaM + row) *
              kPairsPerSubtile + local % kPairsPerSubtile;
          if constexpr (kStableLayerNorm) {
            const float2 values = __half22float2(raw);
            const float mean = row_mean[row];
            const float inv_std = row_inv_std[row];
            const float2 g = __half22float2(gamma_pair);
            const float first = ((values.x - anchor) - mean) * inv_std * g.x;
            const float second = ((values.y - anchor) - mean) * inv_std * g.y;
            shared_pairs[offset] = __floats2half2_rn(first, second);
          } else {
            const float offset_fp32 = -0.5f * anchor;
            const half shift = __float2half_rn(offset_fp32);
            half2 z;
            if (__half2float(shift) == offset_fp32) {
              z = __hfma2(raw, __float2half2_rn(0.5f), __half2half2(shift));
            } else {
              // Halving a subnormal anchor can round before the subtraction.
              const float2 values = __half22float2(raw);
              z = __floats2half2_rn(
                  (values.x - anchor) * 0.5f, (values.y - anchor) * 0.5f);
            }
            shared_pairs[offset] = __hmul2(z, gamma_pair);
            shared_pairs[offset + 8 * kPairsPerSubtile] = z;
            if (row == 0) reinterpret_cast<half2*>(shared_gamma)[local] = gamma_pair;
          }
        }
      } else {
        for (int index = threadIdx.x; index < batch * kBlockK; index += kThreads) {
          const int row = index / kBlockK;
          const int local = index % kBlockK;
          const int k = k_base + local;
          const half* row_input = input + row * hidden_dim;
          const float shifted = __half2float(row_input[k]) - __half2float(row_input[0]);
          const int offset = (local / kMmaK * kMmaM + row) * kMmaK + local % kMmaK;
          if constexpr (kStableLayerNorm) {
            const float normalized = (shifted - row_mean[row]) * row_inv_std[row];
            a_tile[offset] = __float2half_rn(normalized * __half2float(gamma[k]));
          } else {
            // A power of two keeps the shifted input in the finite FP16 range.
            const half z = __float2half_rn(shifted * 0.5f);
            a_tile[offset] = __hmul(z, gamma[k]);
            a_tile[offset + 8 * kMmaK] = z;
            if (row == 0) shared_gamma[local] = gamma[k];
          }
        }
      }
    } else if (kDynamicB && ((reinterpret_cast<uintptr_t>(input) |
                      reinterpret_cast<uintptr_t>(gamma) |
                      reinterpret_cast<uintptr_t>(residual)) & 3u) == 0) {
      constexpr int pairs_per_row = kBlockK / 2;
      const auto* input_pairs = reinterpret_cast<const half2*>(input);
      const auto* gamma_pairs = reinterpret_cast<const half2*>(gamma);
      auto* shared_pairs = reinterpret_cast<half2*>(a_tile);
      if constexpr (kThreads == 256) {
        // Contiguous lanes store contiguous half2 values in one K16 subtile.
        constexpr int kPairsPerSubtileRow = kMmaK / 2;
        const int subtile = threadIdx.x / (8 * kPairsPerSubtileRow);
        const int row = (threadIdx.x / kPairsPerSubtileRow) % 8;
        const int pair = threadIdx.x % kPairsPerSubtileRow;
        if (row < batch) {
          const int k_pair = k_base / 2 + subtile * kPairsPerSubtileRow + pair;
          const half2 raw = load_activation<kResidual>(
              input_pairs, residual, updated, row * (hidden_dim / 2) + k_pair,
              write_residual);
          const int offset = (subtile * kMmaM + row) * kPairsPerSubtileRow + pair;
          const half2 g = gamma_pairs[k_pair];
          shared_pairs[offset] = __hmul2(raw, g);
          if (row == 0) reinterpret_cast<half2*>(shared_gamma)[k_pair - k_base / 2] = g;
          shared_pairs[offset + 8 * kPairsPerSubtileRow] = raw;
        }
      } else if constexpr (kVectorActivation) {
        constexpr int kValuesPerVector = 8;
        constexpr int kVectorsPerRow = kBlockK / kValuesPerVector;
        constexpr int kVectorsPerSubtileRow = kMmaK / kValuesPerVector;
        const int row = threadIdx.x / kVectorsPerRow;
        const int local = threadIdx.x % kVectorsPerRow;
        if (row < batch) {
          const int k_vector = k_base / kValuesPerVector + local;
          const int4 raw = load_activation<kResidual>(
              reinterpret_cast<const int4*>(input), residual, updated,
              row * (hidden_dim / kValuesPerVector) + k_vector, write_residual);
          const int4 g = reinterpret_cast<const int4*>(gamma)[k_vector];
          int4 scaled;
          const auto* raw_pairs = reinterpret_cast<const half2*>(&raw);
          const auto* g_pairs = reinterpret_cast<const half2*>(&g);
          auto* scaled_pairs = reinterpret_cast<half2*>(&scaled);
#pragma unroll
          for (int i = 0; i < 4; ++i) {
            scaled_pairs[i] = __hmul2(raw_pairs[i], g_pairs[i]);
          }
          const int offset = (local / kVectorsPerSubtileRow * kMmaM + row) *
              kVectorsPerSubtileRow + local % kVectorsPerSubtileRow;
          auto* vectors = reinterpret_cast<int4*>(a_tile);
          vectors[offset] = scaled;
          vectors[offset + 8 * kVectorsPerSubtileRow] = raw;
          if (row == 0) reinterpret_cast<int4*>(shared_gamma)[local] = g;
        }
      } else {
        for (int index = threadIdx.x; index < batch * pairs_per_row;
             index += kThreads) {
          const int row = index / pairs_per_row;
          const int local = index % pairs_per_row;
          const int k_pair = k_base / 2 + local;
          const half2 raw = load_activation<kResidual>(
              input_pairs, residual, updated, row * (hidden_dim / 2) + k_pair,
              write_residual);
          const int offset = (local / (kMmaK / 2)) * (kMmaM * kMmaK / 2) +
              row * (kMmaK / 2) + local % (kMmaK / 2);
          const half2 g = gamma_pairs[k_pair];
          shared_pairs[offset] = __hmul2(raw, g);
          if (row == 0) reinterpret_cast<half2*>(shared_gamma)[k_pair - k_base / 2] = g;
          shared_pairs[offset + 8 * (kMmaK / 2)] = raw;
        }
      }
    } else {
      for (int index = threadIdx.x; index < active_rows * kBlockK;
           index += kThreads) {
        const int row = index / kBlockK;
        const int k = k_base + index % kBlockK;
        const half raw = load_activation<kResidual>(
            input, residual, updated, (kDynamicB ? row : row >> 1) * hidden_dim + k,
            write_residual);
        const float x = __half2float(raw);
        const half g = (!kDynamicB && (row & 1)) ? half{} : gamma[k];
        const float value = (!kDynamicB && (row & 1)) ? x * x : x * __half2float(g);
        if constexpr (kDynamicB) {
          if (row == 0) shared_gamma[k - k_base] = g;
        }
        const int local = index % kBlockK;
        const int offset = (local / kMmaK) * kMmaM * kMmaK +
            row * kMmaK + local % kMmaK;
        a_tile[offset] = __float2half_rn(value);
        if constexpr (kDynamicB) a_tile[offset + 8 * kMmaK] = raw;
      }
    }
    // Begin the next global-to-shared W4 transfer before consuming this stage.
  // 64 threads x 16 bytes cover the complete K=64,N=32 packed tile.
    const int next_k_base = k_base + kBlockK;
    if (next_k_base < split_k_end) {
      if constexpr (kDynamicB) {
        weight_tile += (kBlockK / kPackedBlockK) * weight_k_stride;
        copy_weights(stage ^ 1, weight_tile);
      } else {
        copy_weights(stage ^ 1,
                     qweight + ((next_k_base / kBlockK) * stripe_count + stripe) *
                         stripe_bytes + first_copy);
      }
    }
    WeightMetadata metadata[kPanels]{};
    if constexpr (kPrefetchMetadata) {
#pragma unroll
      for (int panel = 0; panel < kPanels; ++panel) {
        metadata[panel] = next_metadata[panel];
        if (next_k_base < split_k_end) next_metadata[panel] = load_metadata(next_k_base, panel);
      }
    }
    __syncthreads();
    if constexpr (kVectorStats && !kLayerNorm) {
      for (int row = warp; row < batch; row += kThreads / 32) {
        const int k0 = lane * 2;
        const int offset = (k0 / kMmaK * kMmaM + 8 + row) * kMmaK + k0 % kMmaK;
        const float a = __half2float(a_tile[offset]);
        const float b = __half2float(a_tile[offset + 1]);
        float& sum = vector_sums[row / (kThreads / 32)];
        sum = fmaf(a, a, sum);
        sum = fmaf(b, b, sum);
      }
    }
    if constexpr (!kPrefetchMetadata) {
#pragma unroll
      for (int panel = 0; panel < kPanels; ++panel) {
        metadata[panel] = load_metadata(k_base, panel);
      }
    }
#pragma unroll
    for (int sub_tile = 0; sub_tile < kBlockK / kMmaK; ++sub_tile) {
      FragmentA a_fragment;
      load_a_fragment<kDynamicB>(a_fragment,
                      a_tile + sub_tile * (kMmaM * kMmaK), lane);
      const uint8_t* b_tile = packed_b[stage] +
          sub_tile * kMmaK * (kStripeN / 2);
#pragma unroll
      for (int panel = 0; panel < kPanels; ++panel) {
        const int panel_column = warp_column + panel * kPanelN;
        const half2 scale0 = __half2half2(metadata[panel].scale0);
        const half2 scale1 = __half2half2(metadata[panel].scale1);
        const half2 zero0 = __half2half2(__int2half_rn(metadata[panel].zero0));
        const half2 zero1 = __half2half2(__int2half_rn(metadata[panel].zero1));
        const FragmentB b0 = load_dequantized_b_fragment(
            b_tile, zero0, scale0, panel_column, lane);
        FragmentB b1 = load_dequantized_b_fragment(
            b_tile, zero1, scale1, panel_column + kMmaN, lane);
        mma(a_fragment, b0, accumulator0[panel]);
        if constexpr (kDynamicB && !kStableLayerNorm && !kSplitLayerNormStats) {
          if (panel_column == kStripeN - 16) {
            const int column = panel_column + kMmaN + (lane >> 2);
            const int pair = (lane & 3) * 2;
            const half* subtile = a_tile + sub_tile * kMmaM * kMmaK;
            if (column >= real_columns) {
              if constexpr (kVectorStats) {
                const half2 zero = __float2half2_rn(0.0f);
                b1 = {zero, zero};
              } else if (kLayerNorm && column == real_columns) {
                const half2 one = __float2half2_rn(1.0f);
                b1 = {one, one};
              } else {
                const auto* raw = reinterpret_cast<const half2*>(subtile) +
                    (8 + column - square_column) * (kMmaK / 2) + pair / 2;
                b1 = {raw[0], raw[4]};
              }
            } else {
              const auto* g = reinterpret_cast<const half2*>(shared_gamma) +
                  (sub_tile * kMmaK + pair) / 2;
              b1.values[0] = __hmul2(b1.values[0], g[0]);
              b1.values[1] = __hmul2(b1.values[1], g[4]);
            }
            // The row swap selects raw x for the mixed tail MMA.
            load_a_fragment<true>(a_fragment, subtile, lane, 8);
          }
        }
        mma(a_fragment, b1, accumulator1[panel]);
      }
    }
    if constexpr (kDynamicB) {
      // The in-flight copy targets the other B stage. One barrier after
      // each thread's wait both publishes that stage and retires readers.
      if (next_k_base < split_k_end) {
        cp_async_wait_all();
        __syncthreads();
      } else if constexpr (!kQkvSplitK) {
        __syncthreads();
      }
      // The specialized split path ends by writing disjoint global partials;
      // the barrier that publishes those stores also retires the last readers.
    } else {
      __syncthreads();
      if (next_k_base < split_k_end) {
        cp_async_wait_all();
        __syncthreads();
      }
    }
  }

  const int row0 = lane >> 2;
  const int column0 = warp * 16 + (lane & 3) * 2;
  if constexpr (kVectorStats && !kLayerNorm) {
    __shared__ float reduced[8];
    for (int row = warp; row < batch; row += kThreads / 32) {
      float sum = vector_sums[row / (kThreads / 32)];
      for (int delta = 16; delta > 0; delta >>= 1) {
        sum += __shfl_down_sync(0xffffffff, sum, delta);
      }
      if (lane == 0) reduced[row] = sum;
    }
    __syncthreads();
    const int diagonal = real_columns + row0 - (column0 + (kPanels - 1) * kPanelN + kMmaN);
    if (row0 < batch && diagonal >= 0 && diagonal < 2) {
      accumulator1[kPanels - 1].values[diagonal] = reduced[row0];
    }
  }
  // The vectorized QKV launch always uses four K slices.
  const int output_splits = kVectorActivation ? kVectorActivationSplitK : split_count;
  const bool direct_output = kDynamicB && output_splits == 1;
  if (!kDynamicB || direct_output) {
#pragma unroll
    for (int panel = 0; panel < kPanels; ++panel) {
      const int column = column0 + panel * kPanelN;
      store_accumulator<kStripeN>(accumulator0[panel], results, row0, column, active_rows);
      store_accumulator<kStripeN>(accumulator1[panel], results, row0, column + kMmaN, active_rows);
    }
    __syncthreads();
  }
  // Dynamic B stores [stripe, split, batch, N] in the existing workspace.
  // Each finishing CTA gathers all its splits from one compact range.
  const int split_tile_size = active_rows * kStripeN;
  float* stripe_workspace = direct_output ? nullptr :
      workspace + (kDynamicB ? stripe * split_count * split_tile_size : stripe_begin);
  float* stripe_statistics = nullptr;
  if constexpr (kSplitLayerNormStats) {
    // Keep [stripe, split, batch, 2] after the projection partials. The same
    // CTA barrier and release counter publish both sets of values.
    stripe_statistics = workspace + static_cast<int64_t>(physical_out_dim) * batch * split_count +
        stripe * split_count * batch * 2;
    if (warp < batch) {
      const float sum = warp_sum(activation_sum);
      const float square = warp_sum(activation_square);
      if (lane == 0) {
        auto* statistic = stripe_statistics + (split * batch + warp) * 2;
        statistic[0] = sum;
        statistic[1] = square;
      }
    }
  }
  __shared__ int is_last_split;
  if (!direct_output) {
    // Each split writes a disjoint FP32 partial tile before publishing it.
    float* partial = stripe_workspace + split *
        (kDynamicB ? split_tile_size : kMmaM * physical_out_dim);
    if constexpr (kDynamicB) {
      // Dynamic B uses a compact row-major split tile. Publish the MMA
      // fragments straight to their owning split, including the tail diagonal.
      // The specialized LayerNorm decode only keeps the first four MMA rows.
      // Contiguous scratch views can still have a scalar-aligned base.
      const bool paired_stores = kLayerNorm && kQkvSplitK &&
          (reinterpret_cast<uintptr_t>(partial) % alignof(float2) == 0);
#pragma unroll
      for (int panel = 0; panel < kPanels; ++panel) {
        const int column = column0 + panel * kPanelN;
        if (paired_stores) {
          if (row0 < batch) {
            auto* destination = reinterpret_cast<float2*>(partial + row0 * kStripeN + column);
            destination[0] = make_float2(accumulator0[panel].values[0],
                                         accumulator0[panel].values[1]);
            destination[kMmaN / 2] = make_float2(accumulator1[panel].values[0],
                                                 accumulator1[panel].values[1]);
          }
        } else {
          store_accumulator<kStripeN>(accumulator0[panel], partial, row0, column, batch);
          store_accumulator<kStripeN>(accumulator1[panel], partial, row0, column + kMmaN, batch);
        }
      }
    } else {
      for (int index = threadIdx.x; index < active_rows * kStripeN;
           index += kThreads) {
        const int offset = (index / kStripeN) * physical_out_dim + index % kStripeN;
        partial[offset] = results[index];
      }
    }
    __syncthreads();
    if (threadIdx.x == 0) {
      if constexpr (kDynamicB) {
        // The RMW chain publishes all partials to the last arriving CTA.
        // Its following block barrier makes them visible to its other threads.
        cuda::atomic_ref<int, cuda::thread_scope_device> counter(locks[stripe]);
        is_last_split = counter.fetch_add(1, cuda::memory_order_acq_rel) ==
            split_count - 1;
        // Calls sharing this workspace run in order on one stream.
        if (is_last_split) counter.store(0, cuda::memory_order_relaxed);
      } else {
        __threadfence();
        is_last_split = atomicAdd(locks + stripe, 1) == split_count - 1;
        if (is_last_split) locks[stripe] = 0;
      }
    }
    __syncthreads();
    if (!is_last_split) return;
  }

  __shared__ float inv_rms[kDynamicB ? 8 : 1];
  if constexpr (kQkvSplitK) {
    // A warp covers one row. Lanes 0 and 16 receive the reductions of the
    // sum and squared sum over the published K slices.
    if (warp < batch) {
      const int part = lane & (kQkvSplitK - 1);
      const int column = lane < 16 ? real_columns : square_column + warp;
      float statistic = kSplitLayerNormStats
          ? stripe_statistics[(part * batch + warp) * 2 + int(lane >= 16)]
          : stripe_workspace[part * split_tile_size + warp * kStripeN + column];
#pragma unroll
      for (int delta = kQkvSplitK / 2; delta > 0; delta >>= 1) {
        statistic += __shfl_down_sync(0xffffffff, statistic, delta, kQkvSplitK);
      }
      const float square_sum = __shfl_sync(0xffffffff, statistic, 16);
      if (lane == 0) {
        const float mean = statistic / hidden_dim;
        row_mean[warp] = mean;
        const float variance = fmaf(-mean, mean, square_sum / hidden_dim);
        inv_rms[warp] = rsqrtf(fmaxf(variance, 0.0f) + 0.25f * eps);
      }
    }
    __syncthreads();
  } else if constexpr (kDynamicB && !kStableLayerNorm) {
    if (threadIdx.x < batch) {
      const int row = threadIdx.x;
      const int row_start = row * kStripeN;
      float sum_sq = direct_output ? results[row_start + square_column + row] : 0.0f;
      float sum = 0.0f;
      if constexpr (kLayerNorm) {
        if (direct_output) sum = results[row_start + real_columns];
      }
      for (int part = 0; !direct_output && part < output_splits; ++part) {
        const float* row_tile = stripe_workspace + part * split_tile_size + row_start;
        sum_sq += row_tile[square_column + row];
        if constexpr (kLayerNorm) sum += row_tile[real_columns];
      }
      if constexpr (kLayerNorm) {
        const float mean = sum / hidden_dim;
        row_mean[row] = mean;
        const float variance = fmaf(-mean, mean, sum_sq / hidden_dim);
        // Clamping only protects the rsqrt domain. The stable variant is
        // required for inputs that lose significant digits before this point.
        inv_rms[row] = rsqrtf(fmaxf(variance, 0.0f) + 0.25f * eps);
      } else {
        inv_rms[row] = rsqrtf(sum_sq / hidden_dim + eps);
      }
    }
    __syncthreads();
  }

  for (int index = threadIdx.x; index < active_rows * kStripeN;
       index += kThreads) {
    const int row = index / kStripeN;
    const int local_column = index % kStripeN;
    if ((!kDynamicB && (row & 1)) || local_column >= real_columns) continue;
    const int logical_column = stripe * real_columns + local_column;
    if (logical_column >= logical_out_dim) continue;
    float sum_sq = 0.0f;
    float sum = direct_output ? results[index] : 0.0f;
    if constexpr (kQkvSplitK) {
      float upper_sum = 0.0f;
#pragma unroll
      for (int part = 0; part < kQkvSplitK / 2; ++part) {
        sum += stripe_workspace[part * split_tile_size + index];
        upper_sum += stripe_workspace[(part + kQkvSplitK / 2) * split_tile_size + index];
      }
      sum += upper_sum;
    } else {
      for (int part = 0; !direct_output && part < output_splits; ++part) {
        const float* tile = stripe_workspace + part *
            (kDynamicB ? split_tile_size : kMmaM * physical_out_dim);
        if constexpr (!kDynamicB) {
          sum_sq += tile[(row + 1) * physical_out_dim + kStripeN - 1];
        }
        sum += tile[kDynamicB ? index : row * physical_out_dim + local_column];
      }
    }
    float value;
    if constexpr (kLayerNorm) {
      if constexpr (!kStableLayerNorm) {
        sum = fmaf(-row_mean[row], mean_correction[logical_column], sum) * inv_rms[row];
      }
      value = sum + affine_offset[logical_column];
    } else {
      value = sum * (kDynamicB ? inv_rms[row] : rsqrtf(sum_sq / hidden_dim + eps));
      if (bias != nullptr) value += __half2float(bias[logical_column]);
    }
    output[(kDynamicB ? row : row >> 1) * logical_out_dim + logical_column] =
        __float2half_rn(value);
  }
}

}  // namespace

namespace {

template <int kThreads, int kStripeN>
void launch_specialized_w4a16_marlin_sentinel(
    const void* input, const void* gamma, const uint8_t* qweight,
    const uint8_t* zeros, const void* scales, const void* bias, void* output,
    void* workspace, int* locks, int batch, int hidden_dim,
    int logical_out_dim, int physical_out_dim, float eps, int split_count,
    cudaStream_t stream, bool dynamic_b, const void* residual, void* updated,
    bool vector_stats, const float* mean_correction, const float* affine_offset) {
  // Place the K slices of each dynamic stripe next to each other in the grid.
  const int stripes = physical_out_dim / kStripeN;
  const bool split_first = dynamic_b && stripes > 16 && stripes <= 65535;
  const dim3 grid = split_first ? dim3(split_count, stripes) : dim3(stripes, split_count);
  if (mean_correction != nullptr) {
    const auto launch_layernorm_variant = [&](auto stable, auto prefetch, auto evict) {
      const auto launch_tile = [&](auto wide_k) {
        w4a16_marlin_sentinel_direct_kernel<
            kThreads, kStripeN, true, decltype(prefetch)::value, false,
            decltype(evict)::value, false, decltype(stable)::value, true, 0,
            decltype(wide_k)::value>
            <<<grid, kThreads, 0, stream>>>(
                static_cast<const half*>(input), static_cast<const half*>(gamma),
                qweight, zeros, static_cast<const half*>(scales), nullptr,
                static_cast<half*>(output), static_cast<float*>(workspace), locks,
                batch, hidden_dim, logical_out_dim, physical_out_dim, eps, nullptr,
                nullptr, mean_correction, affine_offset);
      };
      if constexpr (kStripeN == 128 && decltype(stable)::value) {
        const bool llama31_gate = logical_out_dim == 28672 && split_count == 1;
        const bool llama2_gate = logical_out_dim == 22016 && split_count == 4 &&
            (batch == 1 || batch == 3);
        const bool opt_fc1 = logical_out_dim == 16384 && (split_count == 2 || split_count == 4);
        if (hidden_dim == 4096 && (llama31_gate || llama2_gate || opt_fc1)) {
          launch_tile(std::true_type{});
          return;
        }
      }
      launch_tile(std::false_type{});
    };
    const auto launch_layernorm = [&](auto stable) {
      if constexpr (kStripeN == 64) {
        if (hidden_dim == 4096 && logical_out_dim == 6144 && split_count >= 4) {
          launch_layernorm_variant(stable, std::false_type{}, std::true_type{});
          return;
        }
      } else if constexpr (kStripeN >= 128) {
        if (hidden_dim == 4096 && logical_out_dim == 28672) {
          if (split_count == 1 && batch >= 3) {
            launch_layernorm_variant(stable, std::true_type{}, std::false_type{});
            return;
          }
          if (split_count >= 4 && batch <= 2) {
            launch_layernorm_variant(stable, std::false_type{}, std::true_type{});
            return;
          }
        }
      }
      launch_layernorm_variant(stable, std::false_type{}, std::false_type{});
    };
    if constexpr (kStripeN >= 64) {
      const auto launch_qkv = [&](auto splits) {
        // Nearby FC1 CTAs read the same K slice from adjacent weight stripes.
        // Above BS=2 this ordering makes the split-K tail slower.
        const bool stripe_first = kStripeN == 256 && decltype(splits)::value == 16 &&
            logical_out_dim == 16384 && batch <= 2;
        const dim3 split_grid = stripe_first ? dim3(stripes, split_count) : grid;
        const auto launch_statistics = [&](auto split_statistics) {
          w4a16_marlin_sentinel_direct_kernel<
              kThreads, kStripeN, true, false, false, true, false, false, true,
              decltype(splits)::value, false, decltype(split_statistics)::value>
              <<<split_grid, kThreads, 0, stream>>>(
                  static_cast<const half*>(input), static_cast<const half*>(gamma),
                  qweight, zeros, static_cast<const half*>(scales), nullptr,
                  static_cast<half*>(output), static_cast<float*>(workspace), locks,
                  batch, hidden_dim, logical_out_dim, physical_out_dim, eps, nullptr,
                  nullptr, mean_correction, affine_offset);
        };
        if constexpr ((kStripeN == 256 && decltype(splits)::value == 16) ||
                      (kStripeN == 128 && decltype(splits)::value == 4)) {
          if (physical_out_dim == logical_out_dim) {
            launch_statistics(std::true_type{});
            return;
          }
        }
        launch_statistics(std::false_type{});
      };
      if (!vector_stats && hidden_dim == 4096) {
        const bool opt_fc1 = logical_out_dim == 16384 && kStripeN == 256;
        if (split_count == 16 &&
            (opt_fc1 || logical_out_dim == 12288 || (kStripeN == 64 && logical_out_dim == 6144))) {
          launch_qkv(std::integral_constant<int, 16>{});
          return;
        }
        if (split_count == 8 && (opt_fc1 || logical_out_dim == 12288)) {
          launch_qkv(std::integral_constant<int, 8>{});
          return;
        }
        if (split_count == 4 && logical_out_dim == 12288 && kStripeN == 128) {
          launch_qkv(std::integral_constant<int, 4>{});
          return;
        }
      }
    }
    if (vector_stats) {
      launch_layernorm(std::true_type{});
    } else {
      launch_layernorm(std::false_type{});
    }
    return;
  }
  if (dynamic_b) {
    const auto launch_variant = [&](auto prefetch, auto vector_activation,
                                    auto evict_weights, auto add_residual, auto stats) {
      w4a16_marlin_sentinel_direct_kernel<
          kThreads, kStripeN, true, decltype(prefetch)::value,
          decltype(vector_activation)::value, decltype(evict_weights)::value,
          decltype(add_residual)::value, decltype(stats)::value>
          <<<grid, kThreads, 0, stream>>>(
              static_cast<const half*>(input), static_cast<const half*>(gamma),
              qweight, zeros, static_cast<const half*>(scales),
              static_cast<const half*>(bias), static_cast<half*>(output),
              static_cast<float*>(workspace), locks, batch, hidden_dim,
              logical_out_dim, physical_out_dim, eps,
              static_cast<const half*>(residual), static_cast<half*>(updated), nullptr, nullptr);
    };
    const auto launch = [&](auto prefetch, auto vector_activation, auto evict_weights) {
      const auto launch_stats = [&](auto add_residual) {
        if (vector_stats) {
          launch_variant(prefetch, vector_activation, evict_weights, add_residual,
                         std::true_type{});
        } else {
          launch_variant(prefetch, vector_activation, evict_weights, add_residual,
                         std::false_type{});
        }
      };
      if (residual != nullptr) {
        launch_stats(std::true_type{});
      } else {
        launch_stats(std::false_type{});
      }
    };
    if constexpr (kStripeN == 64) {
      if (hidden_dim == 4096 && logical_out_dim == 6144 &&
          split_count == kVectorActivationSplitK && batch <= 4) {
        if (batch >= 3 &&
            ((reinterpret_cast<uintptr_t>(input) |
              reinterpret_cast<uintptr_t>(gamma) |
              reinterpret_cast<uintptr_t>(residual)) & 15u) == 0) {
          launch(std::false_type{}, std::true_type{}, std::true_type{});
        } else {
          launch(std::false_type{}, std::false_type{}, std::true_type{});
        }
        return;
      }
    }
    if constexpr (kStripeN == 128) {
      const bool llama2_projection =
          logical_out_dim == 12288 || logical_out_dim == 22016;
      const bool evict_eight_slices = split_count == 8 &&
          ((llama2_projection && batch <= 4) ||
           (logical_out_dim == 28672 && batch <= 2));
      const bool evict_sixteen_slices = split_count == 16 &&
          ((logical_out_dim == 12288 && batch == 3) ||
           (logical_out_dim == 6144 && batch == 4));
      if (hidden_dim == 4096 && (evict_eight_slices || evict_sixteen_slices)) {
        launch(std::false_type{}, std::false_type{}, std::true_type{});
        return;
      }
      if (split_count == 1 && batch >= 3 && batch <= 4 &&
          (logical_out_dim == 22016 || logical_out_dim == 28672)) {
        launch(std::true_type{}, std::false_type{}, std::false_type{});
        return;
      }
    }
    launch(std::false_type{}, std::false_type{}, std::false_type{});
    return;
  }
  w4a16_marlin_sentinel_direct_kernel<kThreads, kStripeN, false>
      <<<grid, kThreads, 0, stream>>>(
          static_cast<const half*>(input), static_cast<const half*>(gamma),
          qweight, zeros, static_cast<const half*>(scales),
          static_cast<const half*>(bias), static_cast<half*>(output),
          static_cast<float*>(workspace), locks, batch, hidden_dim,
          logical_out_dim, physical_out_dim, eps, nullptr, nullptr, nullptr, nullptr);
}

}  // namespace

int choose_decode_split_count(int hidden_dim, int logical_out_dim,
                                     int physical_out_dim, int stripe_n,
                                     int batch, bool dynamic_b) {
  if (dynamic_b && hidden_dim == 4096 && stripe_n == 128 && batch <= 4) {
    // RTX 3090 decode schedules for both Llama models.
    switch (logical_out_dim) {
      case 6144:   // Llama3-8B QKV
        return 4;
      case 12288:  // Llama2-7B QKV
        return batch == 3 ? 16 : 8;
      case 22016:  // Llama2-7B merged gate-up
        return 8;
      case 28672:  // Llama3-8B merged gate-up
        return batch >= 3 ? 1 : 8;
    }
  }
  return choose_split_count(hidden_dim, physical_out_dim / stripe_n);
}

void launch_w4a16_marlin_sentinel_wmma(
    const void* input, const void* gamma, const uint8_t* qweight,
    const uint8_t* zeros, const void* scales, const void* bias, void* output,
    void* workspace, int* locks, int batch, int hidden_dim,
    int logical_out_dim, int physical_out_dim, int stripe_n, float eps,
    cudaStream_t stream, bool dynamic_b, int split_count,
    const void* residual, void* updated,
    bool vector_stats, const float* mean_correction, const float* affine_offset) {
  if (stripe_n == 32) {
    launch_specialized_w4a16_marlin_sentinel<64, 32>(
        input, gamma, qweight, zeros, scales, bias, output, workspace, locks,
        batch, hidden_dim, logical_out_dim, physical_out_dim, eps, split_count,
        stream, dynamic_b, residual, updated, vector_stats, mean_correction, affine_offset);
  } else if (stripe_n == 64) {
    launch_specialized_w4a16_marlin_sentinel<128, 64>(
        input, gamma, qweight, zeros, scales, bias, output, workspace, locks,
        batch, hidden_dim, logical_out_dim, physical_out_dim, eps, split_count,
        stream, dynamic_b, residual, updated, vector_stats, mean_correction, affine_offset);
  } else if (stripe_n == 128) {
    const auto launch = [&](auto threads) {
      launch_specialized_w4a16_marlin_sentinel<decltype(threads)::value, 128>(
          input, gamma, qweight, zeros, scales, bias, output, workspace, locks,
          batch, hidden_dim, logical_out_dim, physical_out_dim, eps, split_count,
          stream, dynamic_b, residual, updated, vector_stats, mean_correction, affine_offset);
    };
    if (mean_correction != nullptr && !vector_stats && batch <= 3 &&
        hidden_dim == 4096 && logical_out_dim == 12288 && split_count == 4) {
      launch(std::integral_constant<int, 128>{});
    } else {
      launch(std::integral_constant<int, 256>{});
    }
  } else if (stripe_n == 256) {
    launch_specialized_w4a16_marlin_sentinel<256, 256>(
        input, gamma, qweight, zeros, scales, bias, output, workspace, locks,
        batch, hidden_dim, logical_out_dim, physical_out_dim, eps, split_count,
        stream, dynamic_b, residual, updated, vector_stats, mean_correction, affine_offset);
  }
}
