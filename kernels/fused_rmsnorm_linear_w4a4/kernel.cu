#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <cuda/atomic>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <type_traits>

#include "launch.h"
#include "../layernorm/quantized_epilogue.cuh"

namespace {

constexpr int kTileK = kW4A4InputTile;
constexpr int kTileN = kW4A4OutputTile;
constexpr int kWeightWarps = kTileN / 16;
constexpr int kThreads = (kWeightWarps + 1) * 32;
constexpr int kPartialWidth = kTileN + 1;

__device__ float as_float(__half x) { return __half2float(x); }
__device__ float as_float(__nv_bfloat16 x) { return __bfloat162float(x); }

template <typename T>
__device__ T from_float(float x) {
  if constexpr (std::is_same_v<T, __half>) return __float2half_rn(x);
  else return __float2bfloat16_rn(x);
}

template <typename T, bool kResidual>
__device__ T activation(const T* x, const T* residual, int index) {
  if constexpr (kResidual) return __hadd(x[index], residual[index]);
  else return x[index];
}

template <typename T, bool kResidual>
__device__ float absmax(const T* x, const T* residual, int hidden, int lane) {
  float maximum = 0.0f;
  if (hidden % 8 == 0 &&
      ((reinterpret_cast<uintptr_t>(x) | reinterpret_cast<uintptr_t>(residual)) & 15) == 0) {
    using Pair = std::conditional_t<std::is_same_v<T, __half>, __half2, __nv_bfloat162>;
    const T zero = from_float<T>(0.0f);
    const Pair both_zero{zero, zero};
    Pair maxima[4]{both_zero, both_zero, both_zero, both_zero};
    for (int i = lane; i < hidden / 8; i += 32) {
      const int4 values = reinterpret_cast<const int4*>(x)[i];
      int4 skips;
      if constexpr (kResidual) skips = reinterpret_cast<const int4*>(residual)[i];
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        Pair pair = reinterpret_cast<const Pair*>(&values)[j];
        if constexpr (kResidual) pair = __hadd2(pair, reinterpret_cast<const Pair*>(&skips)[j]);
        maxima[j] = __hmax2(maxima[j], __habs2(pair));
      }
    }
    const Pair result = __hmax2(__hmax2(maxima[0], maxima[1]), __hmax2(maxima[2], maxima[3]));
    maximum = fmaxf(as_float(result.x), as_float(result.y));
  } else {
    for (int i = lane; i < hidden; i += 32) {
      maximum = fmaxf(maximum, fabsf(as_float(activation<T, kResidual>(x, residual, i))));
    }
  }
  return __uint_as_float(__reduce_max_sync(0xffffffff, __float_as_uint(maximum)));
}

__device__ void copy_weights(
    uint2 (&tile)[kTileN][4], const uint2* weight, int pos, int width, int first) {
  if (threadIdx.x < kTileN * 2) {
    const int col = threadIdx.x / 2;
    const int reg = (threadIdx.x % 2) * 2;
    auto* dst = &tile[col][reg];
    if (first + col < width) {
      const uint2* src = weight + (pos * width + first + col) * 4 + reg;
      const unsigned address = __cvta_generic_to_shared(dst);
      asm volatile("cp.async.cg.shared.global [%0], [%1], 16;"
                   :: "r"(address), "l"(src) : "memory");
    } else {
      *reinterpret_cast<uint4*>(dst) = uint4{};
    }
  }
  asm volatile("cp.async.commit_group;" ::: "memory");
}

__device__ void mma_s4(int (&c)[4], uint2 a, uint2 b) {
  // The high eight rows of the m16 fragment are always zero in decode.
  asm volatile(
      "mma.sync.aligned.m16n8k64.row.col.s32.s4.s4.s32 "
      "{%0, %1, %2, %3}, {%4, %8, %5, %8}, {%6, %7}, {%0, %1, %2, %3};"
      : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
      : "r"(a.x), "r"(a.y), "r"(b.x), "r"(b.y), "r"(0u));
}

__device__ unsigned quantize_nibble(float value, float scale, float inverse) {
  const float scaled = fminf(7.0f, fmaxf(-8.0f, value * inverse));
  const int code = __float2int_rn(scaled);
  // Use correctly rounded division when multiplication could cross a tie.
  if (fabsf(scaled - code) >= 0.49999f) {
    const float exact = __fdiv_rn(value, scale);
    return __float2int_rn(fminf(7.0f, fmaxf(-8.0f, exact))) & 15;
  }
  return code & 15;
}

__device__ int sum_nibbles(unsigned word) {
  int result = 0;
#pragma unroll
  for (int shift = 0; shift < 32; shift += 4) {
    const int nibble = (word >> shift) & 15;
    result += (nibble ^ 8) - 8;
  }
  return result;
}

template <typename T, bool kResidual, bool kFastQuant, bool kLayerNorm>
__global__ void fused_int4(
    const T* __restrict__ x, const T* __restrict__ residual,
    const uint2* __restrict__ weight, const float* __restrict__ weight_scale,
    int batch, int hidden, int width, int splits, bool per_channel, float eps,
    int* __restrict__ partial, int* __restrict__ counters, T* __restrict__ out,
    T* __restrict__ summed, int* __restrict__ dots, int* __restrict__ squares,
    const int* __restrict__ weight_sums, const float* __restrict__ bias,
    int* __restrict__ sums) {
  constexpr int kStatsWidth = kPartialWidth + int(kLayerNorm);
  const int stripe = blockIdx.x;
  const int slice = blockIdx.y;
  const int first = stripe * kTileN;
  const int lane = threadIdx.x % 32;
  const int warp = threadIdx.x / 32;
  const int tiles = (hidden + kTileK - 1) / kTileK;
  const int begin = tiles * slice / splits;
  const int end = tiles * (slice + 1) / splits;
  __shared__ __align__(16) uint2 weights[2][kTileN][4];
  __shared__ unsigned codes[8][8];
  __shared__ int tile_result[8][kStatsWidth];
  __shared__ int output_sums[kLayerNorm ? 8 : 1];
  __shared__ float scales[8], inverse_scales[8], output_factor[8];
  __shared__ bool last;

  copy_weights(weights[0], weight, begin, width, first);
  if (warp < batch) {
    const int row = warp * hidden;
    const float maximum = absmax<T, kResidual>(
        x + row, kResidual ? residual + row : nullptr, hidden, lane);
    if (lane == 0) {
      const float scale = fminf(1e4f, fmaxf(1e-4f, maximum * (2.0f / 15.0f)));
      scales[warp] = scale;
      if constexpr (kFastQuant) inverse_scales[warp] = 1.0f / scale;
    }
  }
  __syncthreads();

  int result[2][4]{};
  int local_sum = 0;
  for (int tile = begin; tile < end; ++tile) {
    const int buffer = (tile - begin) % 2;
    if (tile + 1 < end) copy_weights(weights[buffer ^ 1], weight, tile + 1, width, first);
    for (int i = threadIdx.x; i < batch * kTileK; i += kThreads) {
      const int row = i / kTileK;
      const int k = tile * kTileK + i % kTileK;
      unsigned code = 0;
      if (k < hidden) {
        const int index = row * hidden + k;
        const T value = activation<T, kResidual>(x, residual, index);
        if constexpr (kResidual) {
          if (stripe == 0) summed[index] = value;
        }
        if constexpr (kFastQuant) {
          code = quantize_nibble(as_float(value), scales[row], inverse_scales[row]);
        } else {
          const float scaled = __fdiv_rn(as_float(value), scales[row]);
          code = __float2int_rn(fminf(7.0f, fmaxf(-8.0f, scaled))) & 15;
        }
      }
      unsigned word = code << (4 * (lane % 8));
      if constexpr (kFastQuant) {
        word = __reduce_or_sync(0xffu << (lane & ~7), word);
      } else {
        word |= __shfl_xor_sync(0xffffffff, word, 4);
        word |= __shfl_xor_sync(0xffffffff, word, 2);
        word |= __shfl_xor_sync(0xffffffff, word, 1);
      }
      if (lane % 8 == 0) codes[row][i % kTileK / 8] = word;
    }
    if (tile + 1 < end) asm volatile("cp.async.wait_group 1;" ::: "memory");
    else asm volatile("cp.async.wait_group 0;" ::: "memory");
    __syncthreads();

    const int row = lane / 4;
    const int chunk = lane % 4;
    const uint2 a = row < batch ? make_uint2(codes[row][chunk], codes[row][chunk + 4]) : uint2{};
    if (warp == kWeightWarps) {
      mma_s4(result[0], a, a);
      if constexpr (kLayerNorm) local_sum += sum_nibbles(a.x) + sum_nibbles(a.y);
    } else {
      mma_s4(result[0], a, weights[buffer][warp * 16 + row][chunk]);
      mma_s4(result[1], a, weights[buffer][warp * 16 + 8 + row][chunk]);
    }
    __syncthreads();
  }

  const int row = lane / 4;
  const int column = 2 * (lane % 4);
  if constexpr (kLayerNorm) {
    if (warp == kWeightWarps) {
      const int row_sum = __reduce_add_sync(0xfu << (row * 4), local_sum);
      if (column == 0 && row < batch) tile_result[row][kTileN + 1] = row_sum;
    }
  }
  if (row < batch) {
    if (warp == kWeightWarps) {
      if (column == (row & ~1)) tile_result[row][kTileN] = result[0][row % 2];
    } else {
      for (int half = 0; half < 2; ++half) {
        const int n = warp * 16 + half * 8 + column;
        tile_result[row][n] = result[half][0];
        tile_result[row][n + 1] = result[half][1];
      }
    }
  }
  __syncthreads();
  if (splits > 1) {
    int* slice_out = partial + (stripe * splits + slice) * batch * kStatsWidth;
    for (int i = threadIdx.x; i < batch * kStatsWidth; i += kThreads) {
      slice_out[i] = tile_result[i / kStatsWidth][i % kStatsWidth];
    }
    __syncthreads();
    if (threadIdx.x == 0) {
      cuda::atomic_ref<int, cuda::thread_scope_device> count(counters[stripe]);
      last = count.fetch_add(1, cuda::memory_order_acq_rel) == splits - 1;
      if (last) count.store(0, cuda::memory_order_relaxed);
    }
    __syncthreads();
    if (!last) return;
  }

  const auto reduce = [&](int token, int col) {
    if (splits == 1) return tile_result[token][col];
    const int* ptr = partial + ((stripe * splits * batch + token) * kStatsWidth + col);
    int value = 0;
    for (int part = 0; part < splits; ++part) value += ptr[part * batch * kStatsWidth];
    return value;
  };
  if (threadIdx.x < batch) {
    const int token = threadIdx.x;
    const int sum = reduce(token, kTileN);
    if constexpr (kLayerNorm) {
      const int row_sum = reduce(token, kTileN + 1);
      output_factor[token] = quantized_layernorm_factor(row_sum, sum, hidden, scales[token], eps);
      output_sums[token] = row_sum;
      if (sums && stripe == 0) sums[token] = row_sum;
    } else {
      output_factor[token] = sum == 0 ? 0.0f
          : 1.0f / hypotf(sqrtf(static_cast<float>(sum) / hidden), sqrtf(eps) / scales[token]);
    }
    if (squares && stripe == 0) squares[token] = sum;
  }
  __syncthreads();
  for (int i = threadIdx.x; i < batch * kTileN; i += kThreads) {
    const int token = i / kTileN;
    const int col = i % kTileN;
    const int n = first + col;
    if (n < width) {
      const int dot = reduce(token, col);
      const float sw = weight_scale[per_channel ? n : 0];
      if constexpr (kLayerNorm) {
        const float centered = centered_integer_dot(dot, output_sums[token], weight_sums[n], hidden);
        out[token * width + n] = from_float<T>(
            fmaf(centered * output_factor[token], sw, bias ? bias[n] : 0.0f));
      } else {
        out[token * width + n] = from_float<T>((float(dot) * output_factor[token]) * sw);
      }
      if (dots) dots[token * width + n] = dot;
    }
  }
}

}  // namespace

void launch_w4a4(
    const at::Tensor& x, const at::Tensor& weight, const at::Tensor& scale,
    const at::Tensor& residual, float eps, int splits, const at::Tensor& partial,
    const at::Tensor& counters, at::Tensor& out, at::Tensor& summed,
    at::Tensor& dots, at::Tensor& squares, const at::Tensor& weight_sums,
    const at::Tensor& bias, at::Tensor* sums) {
  dim3 grid((weight.size(1) + kTileN - 1) / kTileN, splits);
  const auto stream = at::cuda::getCurrentCUDAStream();
  const auto launch = [&](auto element, auto skip, auto fast, auto center) {
    using T = decltype(element);
    constexpr bool kResidual = decltype(skip)::value;
    fused_int4<T, kResidual, decltype(fast)::value, decltype(center)::value>
        <<<grid, kThreads, 0, stream>>>(
        static_cast<const T*>(x.const_data_ptr()),
        kResidual ? static_cast<const T*>(residual.const_data_ptr()) : nullptr,
        reinterpret_cast<const uint2*>(weight.const_data_ptr<int>()), scale.const_data_ptr<float>(),
        x.size(0), x.size(-1), weight.size(1), splits, scale.numel() > 1, eps,
        partial.defined() ? partial.data_ptr<int>() : nullptr,
        counters.defined() ? counters.data_ptr<int>() : nullptr,
        static_cast<T*>(out.data_ptr()), kResidual ? static_cast<T*>(summed.data_ptr()) : nullptr,
        dots.defined() ? dots.data_ptr<int>() : nullptr,
        squares.defined() ? squares.data_ptr<int>() : nullptr,
        weight_sums.defined() ? weight_sums.const_data_ptr<int>() : nullptr,
        bias.defined() ? bias.const_data_ptr<float>() : nullptr,
        sums && sums->defined() ? sums->data_ptr<int>() : nullptr);
  };
  const auto dispatch = [&](auto element) {
    const auto schedule = [&](auto skip) {
      const auto quant = [&](auto fast) {
        if (weight_sums.defined()) launch(element, skip, fast, std::true_type{});
        else launch(element, skip, fast, std::false_type{});
      };
      if (weight.size(1) >= 8192) quant(std::true_type{});
      else quant(std::false_type{});
    };
    if (residual.defined()) schedule(std::true_type{});
    else schedule(std::false_type{});
  };
  if (x.scalar_type() == at::kHalf) dispatch(__half{});
  else dispatch(__nv_bfloat16{});
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}
