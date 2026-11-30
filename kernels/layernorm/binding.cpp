#include "launch.h"

#include <ATen/cuda/CUDAContext.h>
#include <ATen/EmptyTensor.h>
#include <c10/core/GradMode.h>
#include <c10/core/InferenceMode.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDACachingAllocator.h>
#include <c10/cuda/CUDAException.h>
#include <torch/extension.h>
#include <torch/csrc/Exceptions.h>
#include <torch/csrc/autograd/python_variable.h>

#include <cmath>
#include <cstdint>
#include <limits>
#include <memory>

namespace {

using nonlinear::layernorm::kHidden;
using nonlinear::layernorm::kThreads;
using nonlinear::layernorm::select_kernel;

struct LayerNormPlan {
  at::Tensor weight;
  at::Tensor bias;
  float eps;
  at::ScalarType dtype;
  c10::Device device;
  bool affine_requires_grad;
  const void* aligned_function;
  const void* unaligned_function;
};

constexpr char kPlanName[] = "nonlinear.opt_layernorm";

PyObject* run_layernorm(PyObject* plan_capsule, PyObject* argument) {
  HANDLE_TH_ERRORS
  auto* plan = static_cast<const LayerNormPlan*>(PyCapsule_GetPointer(plan_capsule, kPlanName));
  if (plan == nullptr) return nullptr;
  TORCH_CHECK(THPVariable_Check(argument), "input must be a torch.Tensor");
  const auto& input = THPVariable_Unpack(argument);
  const auto device = plan->device;
  const auto dtype = plan->dtype;
  TORCH_CHECK(input.device() == device && input.scalar_type() == dtype &&
                  input.is_contiguous() && input.dim() > 0 && input.size(-1) == kHidden,
              "input must be contiguous [..., 4096] with the prepared dtype and device");
  const int64_t rows = input.numel() / kHidden;
  TORCH_CHECK(rows <= std::numeric_limits<int>::max(), "input has too many rows");
  const bool inference = c10::InferenceMode::is_enabled();
  if (!inference) {
    TORCH_CHECK(!c10::GradMode::is_enabled() ||
                    !(input.requires_grad() || plan->affine_requires_grad),
                "prepared LayerNorm requires no_grad or inference_mode for gradient inputs");
  }
  c10::cuda::OptionalCUDAGuard guard;
  if (c10::cuda::current_device() != device.index()) guard.set_device(device);
  auto output = inference
      ? at::Tensor(at::detail::empty_generic(input.sizes(), c10::cuda::CUDACachingAllocator::get(),
                                       c10::DispatchKeySet(c10::DispatchKey::CUDA),
                                       dtype, std::nullopt))
      : at::empty(input.sizes(), input.options());
  if (rows > 0) {
    const void* x = input.const_data_ptr();
    const void* weight = plan->weight.const_data_ptr();
    const void* bias = plan->bias.const_data_ptr();
    void* y = output.mutable_data_ptr();
    float eps = plan->eps;
    const bool aligned = ((reinterpret_cast<uintptr_t>(x) |
                           reinterpret_cast<uintptr_t>(weight) |
                           reinterpret_cast<uintptr_t>(bias)) & 15u) == 0;
    const void* function = aligned ? plan->aligned_function : plan->unaligned_function;
    void* arguments[] = {&x, &weight, &bias, &y, &eps};
    C10_CUDA_CHECK(cudaLaunchKernel(function, static_cast<int>(rows), kThreads, arguments, 0,
                                   at::cuda::getCurrentCUDAStream(device.index())));
  }
  return THPVariable_Wrap(output);
  END_HANDLE_TH_ERRORS
}

pybind11::object prepare_layernorm(torch::Tensor weight, torch::Tensor bias, float eps) {
  const auto dtype = weight.scalar_type();
  const auto device = weight.device();
  TORCH_CHECK(weight.is_cuda() && (dtype == at::kHalf || dtype == at::kBFloat16),
              "weight must be CUDA FP16 or BF16");
  TORCH_CHECK(weight.dim() == 1 && weight.numel() == kHidden && weight.is_contiguous() &&
                  bias.sizes() == weight.sizes() && bias.device() == device &&
                  bias.scalar_type() == dtype && bias.is_contiguous(),
              "weight and bias must be contiguous [4096] on the same device and dtype");
  TORCH_CHECK(std::isfinite(eps) && eps > 0.0f, "eps must be finite and positive");
  auto plan = std::make_unique<LayerNormPlan>(
      LayerNormPlan{weight.detach(), bias.detach(), eps, dtype, device,
                    weight.requires_grad() || bias.requires_grad(),
                    select_kernel(dtype == at::kBFloat16, true),
                    select_kernel(dtype == at::kBFloat16, false)});
  pybind11::capsule capsule(plan.get(), kPlanName, [](void* pointer) {
    delete static_cast<LayerNormPlan*>(pointer);
  });
  plan.release();
  static PyMethodDef method = {"layernorm", run_layernorm, METH_O, nullptr};
  auto* callable = PyCFunction_NewEx(&method, capsule.ptr(), nullptr);
  if (callable == nullptr) throw pybind11::error_already_set();
  return pybind11::reinterpret_steal<pybind11::object>(callable);
}

}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, module) {
  module.def("prepare_layernorm", &prepare_layernorm);
}
