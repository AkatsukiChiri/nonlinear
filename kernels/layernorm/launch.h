#pragma once

namespace nonlinear::layernorm {

inline constexpr int kHidden = 4096;
inline constexpr int kThreads = 256;

const void* select_kernel(bool bf16, bool aligned);

}  // namespace nonlinear::layernorm
