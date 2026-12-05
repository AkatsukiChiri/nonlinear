#pragma once

#include <stdint.h>

// Form both centered numerators exactly before converting to FP32. In
// particular a row of identical nonzero codes has exactly zero variance.
__device__ inline float quantized_layernorm_factor(
    int sum, int squares, int hidden, float scale, float eps) {
  const int64_t variance_numerator = int64_t(hidden) * squares - int64_t(sum) * sum;
  if (variance_numerator == 0) return 0.0f;
  const float stddev = sqrtf(static_cast<float>(variance_numerator)) / hidden;
  return 1.0f / hypotf(stddev, sqrtf(eps) / scale);
}

__device__ inline float centered_integer_dot(int dot, int sum, int weight_sum, int hidden) {
  const int64_t numerator = int64_t(hidden) * dot - int64_t(sum) * weight_sum;
  return static_cast<float>(numerator) / hidden;
}
