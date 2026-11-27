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
constexpr int kBlockK = 64;
constexpr int kWideSplitK = 4;
constexpr int kNarrowSplitK = 8;
constexpr int kVectorActivationSplitK = 4;

__host__ __device__ inline int choose_split_count(int hidden_dim,
                                                   int stripe_count) {
  // A narrow N grid leaves most SMs without a resident CTA.  Double the K
  // partitioning only in that case; wide projections already have enough
  // independent stripes and avoid the extra global partial reduction.
  const int preferred_splits = stripe_count <= 82 ? kNarrowSplitK : kWideSplitK;
  if (hidden_dim % (preferred_splits * kBlockK) == 0) return preferred_splits;
  return hidden_dim >= 2 * kBlockK ? 2 : 1;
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

template <int kThreads, int kStripeN, bool kDynamicB,
          bool kPrefetchMetadata = false, bool kVectorActivation = false,
          bool kEvictWeights = false, bool kResidual = false>
__global__ __launch_bounds__(kThreads) void w4a16_marlin_sentinel_direct_kernel(
    const half* __restrict__ input, const half* __restrict__ gamma,
    const uint8_t* __restrict__ qweight, const uint8_t* __restrict__ zeros,
    const half* __restrict__ scales, const half* __restrict__ bias,
    half* __restrict__ output, float* __restrict__ workspace,
    int* __restrict__ locks, int batch, int hidden_dim, int logical_out_dim,
    int physical_out_dim, float eps, const half* __restrict__ residual,
    half* __restrict__ updated) {
  __shared__ __align__(16) half a_tile[kMmaM * kBlockK];
  // Row zero publishes gamma with A, so the mixed B fragment avoids global loads.
  __shared__ __align__(kVectorActivation ? 16 : 4)
      half shared_gamma[kDynamicB ? kBlockK : 1];
  // Compact 4-bit staging per K=64,N=32 block. The old WMMA bring-up
  // expanded every K=16 slice to a 4 KiB FP16 B tile and read it back through
  // ldmatrix. Four direct MMA slices now share one CTA synchronization.
  constexpr int kPackedStageBytes = kBlockK * (kStripeN / 2);
  static_assert(2 * kPackedStageBytes >= kMmaM * kStripeN * sizeof(float));
  __shared__ __align__(16) float weight_staging[2 * kPackedStageBytes / sizeof(float)];
  auto* packed_b = reinterpret_cast<uint8_t (*)[kPackedStageBytes]>(weight_staging);
  __shared__ __align__(16) float sentinel_results[kDynamicB ? 1 : kMmaM * kStripeN];
  // The final main-loop barrier retires all reads from weight_staging.
  float* results = kDynamicB ? weight_staging : sentinel_results;

  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  // A split-first grid places its at-most-sixteen K slices on the X axis.
  const bool split_first = kDynamicB && gridDim.x <= 16 && gridDim.y > 16;
  const int stripe = split_first ? blockIdx.y : blockIdx.x;
  const int split = split_first ? blockIdx.x : blockIdx.y;
  // The pre-tuned decode configuration keeps four slices whenever K permits.
  // On this GPU even bs=8 is latency-bound on CTA availability, not workspace
  // traffic; reducing this to two slices was measured to be slower.
  const int split_count = split_first ? gridDim.x : gridDim.y;
  // All stripes consume their local sum; only stripe zero publishes it.
  const bool write_residual = stripe == 0;
  const int stripe_begin = stripe * kStripeN;
  const int active_rows = kDynamicB ? batch : batch * 2;
  const int real_columns = kStripeN - (kDynamicB ? batch : 1);
  FragmentC accumulator0{{0.0f, 0.0f, 0.0f, 0.0f}};
  FragmentC accumulator1{{0.0f, 0.0f, 0.0f, 0.0f}};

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
  const int copy_bytes = kDynamicB &&
      first_copy % subtile_bytes >= subtile_bytes - (batch / 2) * 16 ? 0 : 16;
  const int split_k_begin = split * (hidden_dim / split_count);
  const int split_k_end = (split + 1) * (hidden_dim / split_count);
  const int stripe_bytes = kBlockK * (kStripeN / 2);
  const int stripe_count = physical_out_dim / kStripeN;
  const int weight_k_stride = stripe_count * stripe_bytes;
  const uint8_t* weight_tile =
      qweight + (split_k_begin / kBlockK) * weight_k_stride +
      stripe * stripe_bytes + first_copy;
  cp_async_16<kEvictWeights>(packed_b[0] + first_copy, weight_tile, copy_bytes);
  cp_async_commit();
  struct WeightMetadata {
    half scale0, scale1;
    uint8_t zero0, zero1;
  };
  const int warp_column = warp * 16;
  const int metadata_column = stripe_begin + warp_column + (lane >> 2);
  const auto load_metadata = [&](int k) {
    const int column = (k >> 7) * physical_out_dim + metadata_column;
    return WeightMetadata{
        scales[column], scales[column + kMmaN], zeros[column], zeros[column + kMmaN]};
  };
  WeightMetadata next_metadata{};
  if constexpr (kPrefetchMetadata) next_metadata = load_metadata(split_k_begin);
  cp_async_wait_all();
  // Dynamic B publishes the initial weight tile at the loop's A-tile barrier.
  if constexpr (!kDynamicB) __syncthreads();

  for (int k_base = split_k_begin, stage = 0; k_base < split_k_end;
       k_base += kBlockK, stage ^= 1) {
    // Only rows [0, 2*batch) contribute to valid output.  MMA still pads M
    // to 16, but its remaining rows are discarded, so eagerly constructing
    // their A values only wastes ALU instructions and shared-memory stores.
    if (kDynamicB && ((reinterpret_cast<uintptr_t>(input) |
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
        weight_tile += weight_k_stride;
        cp_async_16<kEvictWeights>(packed_b[stage ^ 1] + first_copy, weight_tile, copy_bytes);
      } else {
        cp_async_16<kEvictWeights>(packed_b[stage ^ 1] + first_copy,
                    qweight + ((next_k_base / kBlockK) * stripe_count + stripe) *
                        stripe_bytes + first_copy, copy_bytes);
      }
      cp_async_commit();
    }
    WeightMetadata metadata{};
    if constexpr (kPrefetchMetadata) {
      metadata = next_metadata;
      if (next_k_base < split_k_end) next_metadata = load_metadata(next_k_base);
    }
    __syncthreads();
    if constexpr (!kPrefetchMetadata) metadata = load_metadata(k_base);

    const half2 scale0 = __half2half2(metadata.scale0);
    const half2 scale1 = __half2half2(metadata.scale1);
    const half2 zero0 = __half2half2(__int2half_rn(metadata.zero0));
    const half2 zero1 = __half2half2(__int2half_rn(metadata.zero1));
#pragma unroll
    for (int sub_tile = 0; sub_tile < kBlockK / kMmaK; ++sub_tile) {
      FragmentA a_fragment;
      load_a_fragment<kDynamicB>(a_fragment,
                      a_tile + sub_tile * (kMmaM * kMmaK), lane);
      const uint8_t* b_tile = packed_b[stage] +
          sub_tile * kMmaK * (kStripeN / 2);
      const FragmentB b0 = load_dequantized_b_fragment(
          b_tile, zero0, scale0, warp_column, lane);
      FragmentB b1 = load_dequantized_b_fragment(
          b_tile, zero1, scale1, warp_column + kMmaN, lane);
      mma(a_fragment, b0, accumulator0);
      if constexpr (kDynamicB) {
        if (warp_column == kStripeN - 16) {
          const int column = warp_column + kMmaN + (lane >> 2);
          const int pair = (lane & 3) * 2;
          const half* subtile = a_tile + sub_tile * kMmaM * kMmaK;
          if (column >= real_columns) {
            const auto* raw = reinterpret_cast<const half2*>(subtile) +
                (8 + column - real_columns) * (kMmaK / 2) + pair / 2;
            b1 = {raw[0], raw[4]};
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
      mma(a_fragment, b1, accumulator1);
    }
    if constexpr (kDynamicB) {
      // The in-flight copy targets the other B stage. One barrier after
      // each thread's wait both publishes that stage and retires readers.
      if (next_k_base < split_k_end) cp_async_wait_all();
      __syncthreads();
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
  // The vectorized QKV launch always uses four K slices.
  const int output_splits = kVectorActivation ? kVectorActivationSplitK : split_count;
  const bool direct_output = kDynamicB && output_splits == 1;
  if (!kDynamicB || direct_output) {
    store_accumulator<kStripeN>(accumulator0, results, row0, column0, active_rows);
    store_accumulator<kStripeN>(accumulator1, results, row0, column0 + kMmaN,
                                active_rows);
    __syncthreads();
  }
  // Dynamic B stores [stripe, split, batch, N] in the existing workspace.
  // Each finishing CTA gathers all its splits from one compact range.
  const int split_tile_size = active_rows * kStripeN;
  float* stripe_workspace = direct_output ? nullptr :
      workspace + (kDynamicB ? stripe * split_count * split_tile_size : stripe_begin);
  __shared__ int is_last_split;
  if (!direct_output) {
    // Each split writes a disjoint FP32 partial tile before publishing it.
    float* partial = stripe_workspace + split *
        (kDynamicB ? split_tile_size : kMmaM * physical_out_dim);
    if constexpr (kDynamicB) {
      // Dynamic B uses a compact row-major split tile. Publish the MMA
      // fragments straight to their owning split, including the tail diagonal.
      store_accumulator<kStripeN>(accumulator0, partial, row0, column0, batch);
      store_accumulator<kStripeN>(accumulator1, partial, row0, column0 + kMmaN, batch);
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
  if constexpr (kDynamicB) {
    if (threadIdx.x < batch) {
      const int row = threadIdx.x;
      float sum_sq = direct_output ? results[row * kStripeN + real_columns + row] : 0.0f;
      for (int part = 0; !direct_output && part < output_splits; ++part) {
        sum_sq += stripe_workspace[part * split_tile_size + row * kStripeN +
                                    real_columns + row];
      }
      inv_rms[row] = rsqrtf(sum_sq / hidden_dim + eps);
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
    for (int part = 0; !direct_output && part < output_splits; ++part) {
      const float* tile = stripe_workspace + part *
          (kDynamicB ? split_tile_size : kMmaM * physical_out_dim);
      if constexpr (!kDynamicB) {
        sum_sq += tile[(row + 1) * physical_out_dim + kStripeN - 1];
      }
      sum += tile[kDynamicB ? index : row * physical_out_dim + local_column];
    }
    float value = sum * (kDynamicB ? inv_rms[row] :
                         rsqrtf(sum_sq / hidden_dim + eps));
    if (bias != nullptr) value += __half2float(bias[logical_column]);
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
    cudaStream_t stream, bool dynamic_b, const void* residual, void* updated) {
  // Place the K slices of each dynamic stripe next to each other in the grid.
  const int stripes = physical_out_dim / kStripeN;
  const bool split_first = dynamic_b && stripes > 16 && stripes <= 65535;
  const dim3 grid = split_first ? dim3(split_count, stripes) : dim3(stripes, split_count);
  if (dynamic_b) {
    const auto launch_variant = [&](auto prefetch, auto vector_activation,
                                    auto evict_weights, auto add_residual) {
      w4a16_marlin_sentinel_direct_kernel<
          kThreads, kStripeN, true, decltype(prefetch)::value,
          decltype(vector_activation)::value, decltype(evict_weights)::value,
          decltype(add_residual)::value>
          <<<grid, kThreads, 0, stream>>>(
              static_cast<const half*>(input), static_cast<const half*>(gamma),
              qweight, zeros, static_cast<const half*>(scales),
              static_cast<const half*>(bias), static_cast<half*>(output),
              static_cast<float*>(workspace), locks, batch, hidden_dim,
              logical_out_dim, physical_out_dim, eps,
              static_cast<const half*>(residual), static_cast<half*>(updated));
    };
    const auto launch = [&](auto prefetch, auto vector_activation, auto evict_weights) {
      if (residual != nullptr) {
        launch_variant(prefetch, vector_activation, evict_weights, std::true_type{});
      } else {
        launch_variant(prefetch, vector_activation, evict_weights, std::false_type{});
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
          logical_out_dim, physical_out_dim, eps, nullptr, nullptr);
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
    const void* residual, void* updated) {
  if (stripe_n == 32) {
    launch_specialized_w4a16_marlin_sentinel<64, 32>(
        input, gamma, qweight, zeros, scales, bias, output, workspace, locks,
        batch, hidden_dim, logical_out_dim, physical_out_dim, eps, split_count,
        stream, dynamic_b, residual, updated);
  } else if (stripe_n == 64) {
    launch_specialized_w4a16_marlin_sentinel<128, 64>(
        input, gamma, qweight, zeros, scales, bias, output, workspace, locks,
        batch, hidden_dim, logical_out_dim, physical_out_dim, eps, split_count,
        stream, dynamic_b, residual, updated);
  } else if (stripe_n == 128) {
    launch_specialized_w4a16_marlin_sentinel<256, 128>(
        input, gamma, qweight, zeros, scales, bias, output, workspace, locks,
        batch, hidden_dim, logical_out_dim, physical_out_dim, eps, split_count,
        stream, dynamic_b, residual, updated);
  }
}
