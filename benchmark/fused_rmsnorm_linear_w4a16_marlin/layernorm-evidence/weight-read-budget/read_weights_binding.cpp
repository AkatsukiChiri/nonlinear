#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <torch/extension.h>

void launch_read_weights(const uint8_t* weights, int32_t* checksum, int stripes,
                         int blocks_k, int splits, bool split_stripe, cudaStream_t stream);

namespace {

constexpr int kThreads = 256;
constexpr int kStripeN = 256;
constexpr int kPackedBlockK = 64;

torch::Tensor read_weights(torch::Tensor weights, torch::Tensor checksum, int splits, bool split_stripe) {
  TORCH_CHECK(weights.is_cuda() && weights.is_contiguous() && weights.dim() == 2 &&
              weights.scalar_type() == torch::kUInt8, "expected contiguous packed CUDA W4");
  TORCH_CHECK(splits > 0 && weights.size(0) % (kPackedBlockK * splits) == 0 &&
              weights.size(1) % (kStripeN / 2) == 0, "expected aligned N256/K64 weight tiles");
  const int blocks_k = weights.size(0) / kPackedBlockK;
  const int stripes = weights.size(1) / (kStripeN / 2);
  TORCH_CHECK(checksum.device() == weights.device() && checksum.scalar_type() == torch::kInt32 &&
              checksum.is_contiguous() && checksum.numel() == stripes * splits * (kThreads / 32),
              "checksum scratch must hold one integer per warp");
  const c10::cuda::CUDAGuard guard(weights.device());
  launch_read_weights(
      weights.const_data_ptr<uint8_t>(), checksum.mutable_data_ptr<int32_t>(),
      stripes, blocks_k, splits, split_stripe, at::cuda::getCurrentCUDAStream(weights.get_device()));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return checksum;
}

}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, module) {
  module.def("read_weights", &read_weights);
}
