#include <ATen/cuda/CUDAContext.h>
#include <ATen/cuda/EmptyTensor.h>
#include <c10/core/InferenceMode.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <torch/extension.h>

#include <optional>

int choose_decode_split_count(int hidden_dim, int logical_out_dim,
                              int physical_out_dim, int stripe_n,
                              int batch, bool dynamic_b);
void launch_w4a16_marlin_sentinel_wmma(
    const void* input, const void* gamma, const uint8_t* qweight,
    const uint8_t* zeros, const void* scales, const void* bias,
    void* output, void* workspace, int* locks, int batch, int hidden_dim,
    int logical_out_dim, int physical_out_dim, int stripe_n, float eps,
    cudaStream_t stream, bool dynamic_b, int split_count,
    const void* residual, void* updated);

pybind11::object w4a16_marlin_sentinel_wmma(
    torch::Tensor input, torch::Tensor gamma, torch::Tensor qweight,
    torch::Tensor zeros, torch::Tensor scales, int64_t logical_out_dim,
    int64_t stripe_n, double eps, std::optional<torch::Tensor> bias,
    std::optional<torch::Tensor> workspace_opt,
    std::optional<torch::Tensor> locks_opt, bool dynamic_b, int split_k,
    std::optional<torch::Tensor> residual) {
  TORCH_CHECK(input.is_cuda() && gamma.is_cuda() && qweight.is_cuda() &&
                  zeros.is_cuda() && scales.is_cuda(),
              "all inputs must be CUDA tensors");
  const bool has_seq_dim = input.dim() == 3 && input.size(1) == 1;
  TORCH_CHECK(input.scalar_type() == torch::kFloat16 &&
                  (input.dim() == 2 || has_seq_dim) &&
                  input.size(0) >= 1 && input.size(0) <= 8,
              "input must be float16 [Batch, HiddenDim] or [Batch, 1, HiddenDim], Batch in [1, 8]");
  const int64_t batch = input.size(0);
  const int64_t hidden_dim = input.size(-1);
  TORCH_CHECK(split_k == 0 ||
                  ((split_k == 1 || split_k == 2 || split_k == 4 || split_k == 8 ||
                    (dynamic_b && split_k == 16)) &&
                   hidden_dim % (64 * split_k) == 0),
              "split_k requires K64-aligned split counts of 1, 2, 4, or 8; dynamic B also accepts 16");
  TORCH_CHECK(hidden_dim > 0 && hidden_dim % 128 == 0,
              "HiddenDim must be positive and divisible by 128");
  TORCH_CHECK(gamma.scalar_type() == torch::kFloat16 && gamma.dim() == 1 &&
                  gamma.numel() == hidden_dim,
              "gamma must be float16 [HiddenDim]");
  TORCH_CHECK(qweight.scalar_type() == torch::kUInt8 && qweight.dim() == 2 &&
                  qweight.size(0) == hidden_dim,
              "qweight must be uint8 [HiddenDim, PhysicalOutDim / 2]");
  const int64_t physical_out_dim = qweight.size(1) * 2;
  TORCH_CHECK((stripe_n == 32 || stripe_n == 64 || stripe_n == 128) &&
                  physical_out_dim % stripe_n == 0,
              "stripe_n must be 32, 64, or 128 and divide PhysicalOutDim");
  TORCH_CHECK(zeros.scalar_type() == torch::kUInt8 && zeros.dim() == 2 &&
                  zeros.size(1) == physical_out_dim &&
                  zeros.size(0) == hidden_dim / 128,
              "zeros must be uint8 [Groups, PhysicalOutDim]");
  TORCH_CHECK(scales.scalar_type() == torch::kFloat16 && scales.sizes() == zeros.sizes(),
              "scales must be float16 [Groups, PhysicalOutDim]");
  TORCH_CHECK(logical_out_dim > 0 && logical_out_dim <= physical_out_dim,
              "invalid logical output width");
  TORCH_CHECK(input.is_contiguous() && gamma.is_contiguous() &&
                  qweight.is_contiguous() && zeros.is_contiguous() &&
                  scales.is_contiguous(),
              "all inputs must be contiguous");
  const void* bias_ptr = nullptr;
  if (bias.has_value()) {
    TORCH_CHECK(bias->is_cuda() && bias->scalar_type() == torch::kFloat16 &&
                    bias->dim() == 1 && bias->numel() == logical_out_dim &&
                    bias->is_contiguous(),
                "bias must be contiguous float16 [LogicalOutDim]");
    bias_ptr = bias->data_ptr<at::Half>();
  }
  TORCH_CHECK(input.device() == gamma.device() && input.device() == qweight.device() &&
                  input.device() == zeros.device() && input.device() == scales.device(),
              "all tensors must share a CUDA device");
  if (residual.has_value()) {
    TORCH_CHECK(dynamic_b && residual->sizes() == input.sizes() &&
                    residual->options().dtype() == input.options().dtype() &&
                    residual->device() == input.device() && residual->is_contiguous(),
                "residual requires dynamic B and the same contiguous FP16 shape and device as input");
  }
  const c10::cuda::CUDAGuard guard(input.device());
  const int64_t flat_shape[] = {batch, logical_out_dim};
  const int64_t sequence_shape[] = {batch, 1, logical_out_dim};
  at::IntArrayRef output_shape = has_seq_dim
      ? at::IntArrayRef(sequence_shape) : at::IntArrayRef(flat_shape);
  auto output = c10::InferenceMode::is_enabled()
      ? at::Tensor(at::detail::empty_cuda(
          output_shape, at::kHalf, input.device(), std::nullopt))
      : torch::empty(output_shape, input.options());
  torch::Tensor updated;
  if (residual.has_value()) {
    updated = c10::InferenceMode::is_enabled()
        ? at::Tensor(at::detail::empty_cuda(
            input.sizes(), at::kHalf, input.device(), std::nullopt))
        : torch::empty(input.sizes(), input.options());
  }
  constexpr int kMaxAugmentedRows = 16;
  constexpr int kSentinelWorkspaceSplits = 8;
  int split_count = split_k ? split_k :
      choose_decode_split_count(hidden_dim, logical_out_dim, physical_out_dim,
                                stripe_n, batch, dynamic_b);
  // Older callers may still provide the eight-slice scratch buffer.
  if (split_k == 0 && split_count == 16 && workspace_opt.has_value() &&
      workspace_opt->numel() >= 8 * batch * physical_out_dim &&
      workspace_opt->numel() < 16 * batch * physical_out_dim) {
    split_count = 8;
  }
  const bool direct_output = dynamic_b && split_count == 1;
  const int64_t entries = direct_output ? 0 : physical_out_dim *
      (dynamic_b ? batch * split_count : kSentinelWorkspaceSplits * kMaxAugmentedRows);
  const int64_t lock_count = direct_output ? 0 : physical_out_dim / stripe_n;
  torch::Tensor workspace, locks;
  if (workspace_opt.has_value() || !direct_output) {
    workspace = workspace_opt.has_value() ? *workspace_opt : torch::empty(
        {entries}, input.options().dtype(torch::kFloat));
    TORCH_CHECK(workspace.is_cuda() && workspace.scalar_type() == torch::kFloat &&
                    workspace.is_contiguous() &&
                    workspace.device() == input.device() && workspace.numel() >= entries,
                "workspace must be contiguous CUDA float with K-split capacity");
  }
  if (locks_opt.has_value() || !direct_output) {
    locks = locks_opt.has_value() ? *locks_opt : torch::zeros(
        {lock_count}, input.options().dtype(torch::kInt));
    TORCH_CHECK(locks.is_cuda() && locks.scalar_type() == torch::kInt &&
                    locks.is_contiguous() && locks.device() == input.device() &&
                    locks.numel() >= lock_count,
                "locks must be contiguous CUDA int [PhysicalOutDim / stripe_n]");
  }
  launch_w4a16_marlin_sentinel_wmma(
      input.data_ptr<at::Half>(), gamma.data_ptr<at::Half>(),
      qweight.data_ptr<uint8_t>(), zeros.data_ptr<uint8_t>(),
      scales.data_ptr<at::Half>(), bias_ptr, output.data_ptr<at::Half>(),
      workspace.defined() ? workspace.data_ptr<float>() : nullptr,
      locks.defined() ? locks.data_ptr<int>() : nullptr,
      static_cast<int>(batch), static_cast<int>(hidden_dim),
      static_cast<int>(logical_out_dim), static_cast<int>(physical_out_dim),
      static_cast<int>(stripe_n), static_cast<float>(eps),
      at::cuda::getCurrentCUDAStream(), dynamic_b, split_count,
      residual.has_value() ? residual->data_ptr<at::Half>() : nullptr,
      updated.defined() ? updated.data_ptr<at::Half>() : nullptr);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  if (updated.defined()) return pybind11::make_tuple(output, updated);
  return pybind11::cast(output);
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, module) {
  module.def("w4a16_marlin_sentinel_wmma", &w4a16_marlin_sentinel_wmma,
             pybind11::arg("input"), pybind11::arg("gamma"),
             pybind11::arg("qweight"), pybind11::arg("zeros"),
             pybind11::arg("scales"), pybind11::arg("logical_out_dim"),
             pybind11::arg("stripe_n") = 32, pybind11::arg("eps") = 1e-5,
             pybind11::arg("bias") = std::nullopt,
             pybind11::arg("workspace") = std::nullopt,
             pybind11::arg("locks") = std::nullopt,
             pybind11::arg("dynamic_b") = false, pybind11::arg("split_k") = 0,
             pybind11::arg("residual") = std::nullopt);
}
