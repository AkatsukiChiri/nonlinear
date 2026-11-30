#include <ATen/cuda/CUDAContext.h>
#include <ATen/cuda/EmptyTensor.h>
#include <c10/core/InferenceMode.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDACachingAllocator.h>
#include <torch/extension.h>
#include <torch/csrc/Exceptions.h>
#include <torch/csrc/autograd/python_variable.h>

#include <memory>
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
    const void* residual, void* updated, bool vector_stats,
    const float* mean_correction, const float* affine_offset);

namespace {

void check_decode_split(int64_t hidden_dim, bool dynamic_b, int split_k) {
  TORCH_CHECK(split_k == 0 ||
                  ((split_k == 1 || split_k == 2 || split_k == 4 || split_k == 8 ||
                    (dynamic_b && split_k == 16)) &&
                   hidden_dim % (64 * split_k) == 0),
              "split_k requires K64-aligned split counts of 1, 2, 4, or 8; dynamic B also accepts 16");
  TORCH_CHECK(hidden_dim > 0 && hidden_dim % 128 == 0,
              "HiddenDim must be positive and divisible by 128");
}

int64_t check_packed_weights(
    const torch::Tensor& gamma, const torch::Tensor& qweight,
    const torch::Tensor& zeros, const torch::Tensor& scales, c10::Device device,
    int64_t hidden_dim, int64_t logical_out_dim, int64_t stripe_n, bool layernorm) {
  TORCH_CHECK(gamma.scalar_type() == torch::kFloat16 && gamma.dim() == 1 &&
                  gamma.numel() == hidden_dim,
              "gamma must be float16 [HiddenDim]");
  TORCH_CHECK(qweight.scalar_type() == torch::kUInt8 && qweight.dim() == 2 &&
                  qweight.size(0) == hidden_dim,
              "qweight must be uint8 [HiddenDim, PhysicalOutDim / 2]");
  const int64_t physical_out_dim = qweight.size(1) * 2;
  TORCH_CHECK((stripe_n == 32 || stripe_n == 64 || stripe_n == 128 ||
                   (stripe_n == 256 && layernorm)) &&
                  physical_out_dim % stripe_n == 0,
              "stripe_n must be 32, 64, 128, or 256 for LayerNorm, and divide PhysicalOutDim");
  TORCH_CHECK(zeros.scalar_type() == torch::kUInt8 && zeros.dim() == 2 &&
                  zeros.size(1) == physical_out_dim &&
                  zeros.size(0) == hidden_dim / 128,
              "zeros must be uint8 [Groups, PhysicalOutDim]");
  TORCH_CHECK(scales.scalar_type() == torch::kFloat16 && scales.sizes() == zeros.sizes(),
              "scales must be float16 [Groups, PhysicalOutDim]");
  TORCH_CHECK(logical_out_dim > 0 && logical_out_dim <= physical_out_dim,
              "invalid logical output width");
  TORCH_CHECK(gamma.is_contiguous() && qweight.is_contiguous() &&
                  zeros.is_contiguous() && scales.is_contiguous(),
              "packed inputs must be contiguous");
  TORCH_CHECK(device == gamma.device() && device == qweight.device() &&
                  device == zeros.device() && device == scales.device(),
              "all tensors must share a CUDA device");
  return physical_out_dim;
}

bool uses_full_width_layernorm(
    int64_t hidden_dim, int64_t logical_out_dim, int64_t physical_out_dim,
    int64_t stripe_n, int split_k, bool vector_stats) {
  const bool wide_tile = stripe_n == 256 && split_k == 16 &&
      (logical_out_dim == 12288 || logical_out_dim == 16384);
  const bool narrow_qkv = stripe_n == 128 && split_k == 4 && logical_out_dim == 12288;
  return !vector_stats && hidden_dim == 4096 && physical_out_dim == logical_out_dim &&
      (wide_tile || narrow_qkv);
}

int64_t partial_width(int64_t physical_out_dim, int64_t stripe_n, bool full_width) {
  return physical_out_dim + (full_width ? 2 * (physical_out_dim / stripe_n) : 0);
}

void check_layernorm_packing(
    const torch::Tensor& mean_correction, const torch::Tensor& affine_offset,
    c10::Device device, int64_t logical_out_dim, int64_t physical_out_dim,
    int64_t stripe_n, int64_t batch, bool full_width) {
  TORCH_CHECK(full_width || physical_out_dim / stripe_n ==
                  (logical_out_dim + stripe_n - batch - 2) / (stripe_n - batch - 1),
              "LayerNorm requires BS + 1 reserved columns per stripe");
  for (const auto* tensor : {&mean_correction, &affine_offset}) {
    TORCH_CHECK(tensor->device() == device && tensor->is_contiguous() &&
                    tensor->dim() == 1 && tensor->numel() == logical_out_dim &&
                    tensor->scalar_type() == torch::kFloat32,
                "LayerNorm affine coefficients must be contiguous CUDA FP32 [OutDim]");
  }
}

void check_workspace(const torch::Tensor& workspace, c10::Device device, int64_t entries) {
  TORCH_CHECK(workspace.is_cuda() && workspace.scalar_type() == torch::kFloat &&
                  workspace.is_contiguous() &&
                  workspace.device() == device && workspace.numel() >= entries,
                "workspace must be contiguous CUDA float with K-split capacity");
}

void check_locks(const torch::Tensor& locks, c10::Device device, int64_t lock_count) {
  TORCH_CHECK(locks.is_cuda() && locks.scalar_type() == torch::kInt &&
                  locks.is_contiguous() && locks.device() == device &&
                  locks.numel() >= lock_count,
                "locks must be contiguous CUDA int [PhysicalOutDim / stripe_n]");
}

int resolve_split_count(
    int split_k, int hidden_dim, int logical_out_dim, int physical_out_dim,
    int stripe_n, int batch, bool dynamic_b, const torch::Tensor& workspace) {
  int split_count = split_k ? split_k :
      choose_decode_split_count(hidden_dim, logical_out_dim, physical_out_dim,
                                stripe_n, batch, dynamic_b);
  // Older callers may still provide the eight-slice scratch buffer.
  if (split_k == 0 && split_count == 16 && workspace.defined() &&
      workspace.numel() >= 8 * batch * physical_out_dim &&
      workspace.numel() < 16 * batch * physical_out_dim) {
    split_count = 8;
  }
  return split_count;
}

torch::Tensor allocate_output(
    const torch::Tensor& input, int64_t batch, int64_t logical_out_dim, bool has_seq_dim) {
  const int64_t flat_shape[] = {batch, logical_out_dim};
  const int64_t sequence_shape[] = {batch, 1, logical_out_dim};
  at::IntArrayRef output_shape = has_seq_dim
      ? at::IntArrayRef(sequence_shape) : at::IntArrayRef(flat_shape);
  return c10::InferenceMode::is_enabled()
      ? at::Tensor(at::detail::empty_cuda(
          output_shape, at::kHalf, input.device(), std::nullopt))
      : torch::empty(output_shape, input.options());
}

}  // namespace

pybind11::object w4a16_marlin_sentinel_wmma(
    torch::Tensor input, torch::Tensor gamma, torch::Tensor qweight,
    torch::Tensor zeros, torch::Tensor scales, int64_t logical_out_dim,
    int64_t stripe_n, double eps, std::optional<torch::Tensor> bias,
    std::optional<torch::Tensor> workspace_opt,
    std::optional<torch::Tensor> locks_opt, bool dynamic_b, int split_k,
    std::optional<torch::Tensor> residual, bool vector_stats,
    std::optional<torch::Tensor> mean_correction,
    std::optional<torch::Tensor> affine_offset) {
  TORCH_CHECK(!vector_stats || dynamic_b, "vector statistics require dynamic B layout");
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
  check_decode_split(hidden_dim, dynamic_b, split_k);
  TORCH_CHECK(input.is_contiguous(), "input must be contiguous");
  const int64_t physical_out_dim = check_packed_weights(
      gamma, qweight, zeros, scales, input.device(), hidden_dim, logical_out_dim,
      stripe_n, mean_correction.has_value());
  const void* bias_ptr = nullptr;
  if (bias.has_value()) {
    TORCH_CHECK(bias->is_cuda() && bias->scalar_type() == torch::kFloat16 &&
                    bias->dim() == 1 && bias->numel() == logical_out_dim &&
                    bias->is_contiguous(),
                "bias must be contiguous float16 [LogicalOutDim]");
    bias_ptr = bias->data_ptr<at::Half>();
  }
  if (residual.has_value()) {
    TORCH_CHECK(dynamic_b && residual->sizes() == input.sizes() &&
                    residual->options().dtype() == input.options().dtype() &&
                    residual->device() == input.device() && residual->is_contiguous(),
                "residual requires dynamic B and the same contiguous FP16 shape and device as input");
  }
  TORCH_CHECK(mean_correction.has_value() == affine_offset.has_value(),
              "LayerNorm requires both correction and affine offset");
  const bool full_width = mean_correction.has_value() && uses_full_width_layernorm(
      hidden_dim, logical_out_dim, physical_out_dim, stripe_n, split_k, vector_stats);
  if (mean_correction.has_value()) {
    TORCH_CHECK(dynamic_b && batch <= 4 && !residual.has_value() && !bias.has_value(),
                "LayerNorm requires dynamic B, BS <= 4, and a precomputed affine offset");
    check_layernorm_packing(*mean_correction, *affine_offset, input.device(),
                            logical_out_dim, physical_out_dim, stripe_n, batch, full_width);
  }
  const c10::cuda::CUDAGuard guard(input.device());
  auto output = allocate_output(input, batch, logical_out_dim, has_seq_dim);
  torch::Tensor updated;
  if (residual.has_value()) {
    updated = c10::InferenceMode::is_enabled()
        ? at::Tensor(at::detail::empty_cuda(
            input.sizes(), at::kHalf, input.device(), std::nullopt))
        : torch::empty(input.sizes(), input.options());
  }
  constexpr int kMaxAugmentedRows = 16;
  constexpr int kSentinelWorkspaceSplits = 8;
  const int split_count = resolve_split_count(
      split_k, hidden_dim, logical_out_dim, physical_out_dim, stripe_n, batch,
      dynamic_b, workspace_opt.value_or(torch::Tensor{}));
  const bool direct_output = dynamic_b && split_count == 1;
  const int64_t entries = direct_output ? 0 : partial_width(physical_out_dim, stripe_n, full_width) *
      (dynamic_b ? batch * split_count : kSentinelWorkspaceSplits * kMaxAugmentedRows);
  const int64_t lock_count = direct_output ? 0 : physical_out_dim / stripe_n;
  torch::Tensor workspace, locks;
  if (workspace_opt.has_value() || !direct_output) {
    workspace = workspace_opt.has_value() ? *workspace_opt : torch::empty(
        {entries}, input.options().dtype(torch::kFloat));
    check_workspace(workspace, input.device(), entries);
  }
  if (locks_opt.has_value() || !direct_output) {
    locks = locks_opt.has_value() ? *locks_opt : torch::zeros(
        {lock_count}, input.options().dtype(torch::kInt));
    check_locks(locks, input.device(), lock_count);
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
      updated.defined() ? updated.data_ptr<at::Half>() : nullptr, vector_stats,
      mean_correction.has_value() ? mean_correction->data_ptr<float>() : nullptr,
      affine_offset.has_value() ? affine_offset->data_ptr<float>() : nullptr);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  if (updated.defined()) return pybind11::make_tuple(output, updated);
  return pybind11::cast(output);
}

namespace {

struct LayerNormDecodePlan {
  at::Tensor gamma, qweight, zeros, scales, workspace, locks, mean_correction, affine_offset;
  c10::Device device;
  int64_t hidden_dim, out_dim, physical_out_dim, stripe_n, batch;
  float eps;
  int split_count;
  bool vector_stats;
};

constexpr char kDecodePlanName[] = "nonlinear.layernorm_marlin_decode";

PyObject* run_layernorm_decode(PyObject* capsule, PyObject* argument) {
  HANDLE_TH_ERRORS
  const auto* plan = static_cast<const LayerNormDecodePlan*>(
      PyCapsule_GetPointer(capsule, kDecodePlanName));
  if (plan == nullptr) return nullptr;
  TORCH_CHECK(THPVariable_Check(argument), "input must be a torch.Tensor");
  const auto& input = THPVariable_Unpack(argument);
  TORCH_CHECK(input.dim() >= 1 && input.size(0) == plan->batch,
              "input batch must match the prepared LayerNorm packing");
  const bool has_seq_dim = input.dim() == 3 && input.size(1) == 1;
  TORCH_CHECK((input.dim() == 2 || has_seq_dim) && input.size(-1) == plan->hidden_dim &&
                  input.scalar_type() == at::kHalf && input.device() == plan->device &&
                  input.is_contiguous(),
              "input must be contiguous CUDA FP16 on the prepared device and shape");
  c10::cuda::OptionalCUDAGuard guard;
  if (c10::cuda::current_device() != plan->device.index()) guard.set_device(plan->device);
  const int64_t flat_shape[] = {plan->batch, plan->out_dim};
  const int64_t sequence_shape[] = {plan->batch, 1, plan->out_dim};
  const at::IntArrayRef shape = has_seq_dim ? at::IntArrayRef(sequence_shape) :
                                             at::IntArrayRef(flat_shape);
  auto output = c10::InferenceMode::is_enabled()
      ? at::Tensor(at::detail::empty_generic(
          shape, c10::cuda::CUDACachingAllocator::get(),
          c10::DispatchKeySet(c10::DispatchKey::CUDA), at::kHalf, std::nullopt))
      : torch::empty(shape, input.options());
  launch_w4a16_marlin_sentinel_wmma(
      input.const_data_ptr(), plan->gamma.const_data_ptr(),
      plan->qweight.const_data_ptr<uint8_t>(), plan->zeros.const_data_ptr<uint8_t>(),
      plan->scales.const_data_ptr(), nullptr, output.mutable_data_ptr(),
      plan->workspace.mutable_data_ptr<float>(), plan->locks.mutable_data_ptr<int>(),
      static_cast<int>(plan->batch), static_cast<int>(plan->hidden_dim),
      static_cast<int>(plan->out_dim), static_cast<int>(plan->physical_out_dim),
      static_cast<int>(plan->stripe_n), plan->eps,
      at::cuda::getCurrentCUDAStream(plan->device.index()), true, plan->split_count,
      nullptr, nullptr, plan->vector_stats, plan->mean_correction.const_data_ptr<float>(),
      plan->affine_offset.const_data_ptr<float>());
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return THPVariable_Wrap(output);
  END_HANDLE_TH_ERRORS
}

}  // namespace

pybind11::object prepare_layernorm_decode(
    torch::Tensor gamma, torch::Tensor qweight, torch::Tensor zeros,
    torch::Tensor scales, int64_t out_dim, int64_t stripe_n, double eps,
    torch::Tensor workspace, torch::Tensor locks, int64_t batch, int split_k,
    bool vector_stats, torch::Tensor mean_correction, torch::Tensor affine_offset) {
  TORCH_CHECK(gamma.is_cuda(), "packed inputs must be CUDA tensors");
  TORCH_CHECK(batch >= 1 && batch <= 4, "LayerNorm requires BS in [1, 4]");
  const auto device = gamma.device();
  const int64_t hidden_dim = gamma.numel();
  check_decode_split(hidden_dim, true, split_k);
  const int64_t physical_out_dim = check_packed_weights(
      gamma, qweight, zeros, scales, device, hidden_dim, out_dim, stripe_n, true);
  const bool full_width = uses_full_width_layernorm(
      hidden_dim, out_dim, physical_out_dim, stripe_n, split_k, vector_stats);
  check_layernorm_packing(mean_correction, affine_offset, device,
                          out_dim, physical_out_dim, stripe_n, batch, full_width);
  const int split_count = resolve_split_count(
      split_k, hidden_dim, out_dim, physical_out_dim, stripe_n, batch, true, workspace);
  const bool direct_output = split_count == 1;
  check_workspace(workspace, device, direct_output ? 0 :
      partial_width(physical_out_dim, stripe_n, full_width) * batch * split_count);
  check_locks(locks, device, direct_output ? 0 : physical_out_dim / stripe_n);

  // Detach to snapshot Tensor metadata while retaining the underlying buffers.
  auto plan = std::make_unique<LayerNormDecodePlan>(LayerNormDecodePlan{
      gamma.detach(), qweight.detach(), zeros.detach(), scales.detach(), workspace.detach(),
      locks.detach(), mean_correction.detach(), affine_offset.detach(),
      device, hidden_dim, out_dim, physical_out_dim, stripe_n, batch,
      static_cast<float>(eps), split_count, vector_stats});
  pybind11::capsule capsule(plan.get(), kDecodePlanName, [](void* pointer) {
    delete static_cast<LayerNormDecodePlan*>(pointer);
  });
  plan.release();
  static PyMethodDef method = {"layernorm_decode", run_layernorm_decode, METH_O, nullptr};
  auto* callable = PyCFunction_NewEx(&method, capsule.ptr(), nullptr);
  if (callable == nullptr) throw pybind11::error_already_set();
  return pybind11::reinterpret_steal<pybind11::object>(callable);
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, module) {
  module.def("prepare_layernorm_decode", &prepare_layernorm_decode);
  module.def("w4a16_marlin_sentinel_wmma", &w4a16_marlin_sentinel_wmma,
             pybind11::arg("input"), pybind11::arg("gamma"),
             pybind11::arg("qweight"), pybind11::arg("zeros"),
             pybind11::arg("scales"), pybind11::arg("logical_out_dim"),
             pybind11::arg("stripe_n") = 32, pybind11::arg("eps") = 1e-5,
             pybind11::arg("bias") = std::nullopt,
             pybind11::arg("workspace") = std::nullopt,
             pybind11::arg("locks") = std::nullopt,
             pybind11::arg("dynamic_b") = false, pybind11::arg("split_k") = 0,
             pybind11::arg("residual") = std::nullopt, pybind11::arg("vector_stats") = false,
             pybind11::arg("mean_correction") = std::nullopt,
             pybind11::arg("affine_offset") = std::nullopt);
}
