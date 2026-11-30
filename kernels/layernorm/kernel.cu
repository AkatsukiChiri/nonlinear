#include "launch.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace {

using nonlinear::layernorm::kHidden;
using nonlinear::layernorm::kThreads;
constexpr int kWarpSize = 32;

template <typename Scalar>
struct alignas(16) Values {
  Scalar elements[8];
};

__device__ float to_float(half value) {
  return __half2float(value);
}

__device__ float to_float(__nv_bfloat16 value) {
  return __bfloat162float(value);
}

template <typename Scalar>
__device__ Scalar from_float(float value);

template <>
__device__ half from_float(float value) {
  return __float2half_rn(value);
}

template <>
__device__ __nv_bfloat16 from_float(float value) {
  return __float2bfloat16_rn(value);
}

__device__ float block_sum(float value, float* partials) {
  const int lane = threadIdx.x % kWarpSize;
  const int warp = threadIdx.x / kWarpSize;
  for (int offset = kWarpSize / 2; offset; offset >>= 1) {
    value += __shfl_down_sync(0xffffffff, value, offset);
  }
  if (lane == 0) partials[warp] = value;
  __syncthreads();
  value = lane < kThreads / kWarpSize ? partials[lane] : 0.0f;
  for (int offset = kThreads / kWarpSize / 2; offset; offset >>= 1) {
    value += __shfl_down_sync(0xffffffff, value, offset);
  }
  return __shfl_sync(0xffffffff, value, 0);
}

template <typename Scalar, bool kAligned>
__device__ Values<Scalar> load_values(const Scalar* source, int offset) {
  if constexpr (kAligned) {
    return reinterpret_cast<const Values<Scalar>*>(source)[offset / 8];
  }
  Values<Scalar> values;
#pragma unroll
  for (int i = 0; i < 8; ++i) values.elements[i] = source[offset + i];
  return values;
}

template <typename Scalar, bool kAligned>
__global__ void opt_layernorm(const Scalar* __restrict__ input,
                              const Scalar* __restrict__ weight,
                              const Scalar* __restrict__ bias,
                              Scalar* __restrict__ output, float eps) {
  constexpr int kVectors = kHidden / (kThreads * 8);
  __shared__ float mean_partials[kThreads / kWarpSize];
  __shared__ float variance_partials[kThreads / kWarpSize];
  const Scalar* row = input + blockIdx.x * kHidden;
  auto* out = reinterpret_cast<Values<Scalar>*>(output + blockIdx.x * kHidden);
  float values[kVectors][8];
  const float anchor = to_float(row[0]);
  float sum = 0.0f;
#pragma unroll
  for (int vector = 0; vector < kVectors; ++vector) {
    const int offset = (vector * kThreads + threadIdx.x) * 8;
    const auto data = load_values<Scalar, kAligned>(row, offset);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      values[vector][i] = to_float(data.elements[i]) - anchor;
      sum += values[vector][i];
    }
  }
  const float mean = block_sum(sum, mean_partials) / kHidden;
  float squares = 0.0f;
#pragma unroll
  for (int vector = 0; vector < kVectors; ++vector) {
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const float centered = values[vector][i] - mean;
      values[vector][i] = centered;
      squares = fmaf(centered, centered, squares);
    }
  }
  const float inv_std = rsqrtf(block_sum(squares, variance_partials) / kHidden + eps);
#pragma unroll
  for (int vector = 0; vector < kVectors; ++vector) {
    const int index = vector * kThreads + threadIdx.x;
    const auto gamma = load_values<Scalar, kAligned>(weight, index * 8);
    const auto beta = load_values<Scalar, kAligned>(bias, index * 8);
    Values<Scalar> result;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      result.elements[i] = from_float<Scalar>(
          values[vector][i] * inv_std * to_float(gamma.elements[i]) + to_float(beta.elements[i]));
    }
    out[index] = result;
  }
}

}  // namespace

const void* nonlinear::layernorm::select_kernel(bool bf16, bool aligned) {
  if (bf16) {
    return aligned ? reinterpret_cast<const void*>(opt_layernorm<__nv_bfloat16, true>)
                   : reinterpret_cast<const void*>(opt_layernorm<__nv_bfloat16, false>);
  }
  return aligned ? reinterpret_cast<const void*>(opt_layernorm<half, true>)
                 : reinterpret_cast<const void*>(opt_layernorm<half, false>);
}
