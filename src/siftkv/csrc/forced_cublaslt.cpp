#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cublasLt.h>
#include <torch/extension.h>

#include <map>
#include <mutex>
#include <stdexcept>
#include <string>
#include <tuple>

namespace {

void check_cublas(cublasStatus_t status, const char* operation) {
  if (status != CUBLAS_STATUS_SUCCESS) {
    throw std::runtime_error(std::string(operation) + " failed with cuBLAS status " +
                             std::to_string(static_cast<int>(status)));
  }
}

torch::Tensor linear_algo6(torch::Tensor input, torch::Tensor weight) {
  TORCH_CHECK(input.is_cuda() && weight.is_cuda(), "tensors must be CUDA tensors");
  TORCH_CHECK(input.scalar_type() == torch::kBFloat16 &&
                  weight.scalar_type() == torch::kBFloat16,
              "algorithm probe requires BF16 tensors");
  TORCH_CHECK(input.dim() == 2 && weight.dim() == 2, "tensors must be matrices");
  TORCH_CHECK(input.is_contiguous() && weight.is_contiguous(),
              "tensors must be contiguous");
  TORCH_CHECK(input.size(1) == weight.size(1), "incompatible linear dimensions");
  TORCH_CHECK(input.device() == weight.device(), "tensors must share a device");

  const c10::cuda::CUDAGuard device_guard(input.device());
  const int64_t m = input.size(0);
  const int64_t k = input.size(1);
  const int64_t n = weight.size(0);
  auto output = torch::empty({m, n}, input.options());

  cublasLtHandle_t handle = nullptr;
  cublasLtMatmulDesc_t operation = nullptr;
  cublasLtMatrixLayout_t a_layout = nullptr;
  cublasLtMatrixLayout_t b_layout = nullptr;
  cublasLtMatrixLayout_t output_layout = nullptr;
  check_cublas(cublasLtCreate(&handle), "cublasLtCreate");
  try {
    check_cublas(
        cublasLtMatmulDescCreate(&operation, CUBLAS_COMPUTE_32F, CUDA_R_32F),
        "cublasLtMatmulDescCreate");
    const cublasOperation_t transpose = CUBLAS_OP_T;
    check_cublas(cublasLtMatmulDescSetAttribute(
                     operation, CUBLASLT_MATMUL_DESC_TRANSA, &transpose,
                     sizeof(transpose)),
                 "set transpose");

    check_cublas(cublasLtMatrixLayoutCreate(
                     &a_layout, CUDA_R_16BF, k, n, k),
                 "create weight layout");
    check_cublas(cublasLtMatrixLayoutCreate(
                     &b_layout, CUDA_R_16BF, k, m, k),
                 "create input layout");
    check_cublas(cublasLtMatrixLayoutCreate(
                     &output_layout, CUDA_R_16BF, n, m, n),
                 "create output layout");

    cublasLtMatmulAlgo_t algorithm;
    check_cublas(cublasLtMatmulAlgoInit(
                     handle, CUBLAS_COMPUTE_32F, CUDA_R_32F, CUDA_R_16BF,
                     CUDA_R_16BF, CUDA_R_16BF, CUDA_R_16BF, 6, &algorithm),
                 "initialize algorithm 6");
    const int tile = CUBLASLT_MATMUL_TILE_128x64;
    const int swizzle = 1;
    check_cublas(cublasLtMatmulAlgoConfigSetAttribute(
                     &algorithm, CUBLASLT_ALGO_CONFIG_TILE_ID, &tile,
                     sizeof(tile)),
                 "set tile");
    check_cublas(cublasLtMatmulAlgoConfigSetAttribute(
                     &algorithm, CUBLASLT_ALGO_CONFIG_CTA_SWIZZLING, &swizzle,
                     sizeof(swizzle)),
                 "set swizzle");

    const float alpha = 1.0F;
    const float beta = 0.0F;
    auto stream = at::cuda::getCurrentCUDAStream(input.get_device());
    check_cublas(
        cublasLtMatmul(
            handle, operation, &alpha, weight.data_ptr(), a_layout,
            input.data_ptr(), b_layout, &beta, output.data_ptr(), output_layout,
            output.data_ptr(), output_layout, &algorithm, nullptr, 0, stream),
        "cublasLtMatmul");
  } catch (...) {
    if (output_layout != nullptr) cublasLtMatrixLayoutDestroy(output_layout);
    if (b_layout != nullptr) cublasLtMatrixLayoutDestroy(b_layout);
    if (a_layout != nullptr) cublasLtMatrixLayoutDestroy(a_layout);
    if (operation != nullptr) cublasLtMatmulDescDestroy(operation);
    if (handle != nullptr) cublasLtDestroy(handle);
    throw;
  }
  cublasLtMatrixLayoutDestroy(output_layout);
  cublasLtMatrixLayoutDestroy(b_layout);
  cublasLtMatrixLayoutDestroy(a_layout);
  cublasLtMatmulDescDestroy(operation);
  cublasLtDestroy(handle);
  return output;
}

struct CachedAlgorithm {
  cublasLtMatmulAlgo_t algorithm;
  size_t workspace_bytes;
};

CachedAlgorithm reference_algorithm(cublasLtHandle_t handle,
                                    cublasLtMatmulDesc_t operation,
                                    int64_t m, int64_t n, int64_t k,
                                    size_t workspace_bytes, bool has_bias) {
  static std::mutex cache_mutex;
  static std::map<std::tuple<int, int64_t, int64_t, int64_t, size_t, bool>,
                  CachedAlgorithm>
      cache;
  int device = 0;
  cudaGetDevice(&device);
  const auto key = std::make_tuple(device, m, n, k, workspace_bytes, has_bias);
  {
    const std::lock_guard<std::mutex> lock(cache_mutex);
    const auto found = cache.find(key);
    if (found != cache.end()) return found->second;
  }

  cublasLtMatrixLayout_t a_layout = nullptr;
  cublasLtMatrixLayout_t b_layout = nullptr;
  cublasLtMatrixLayout_t output_layout = nullptr;
  cublasLtMatmulPreference_t preference = nullptr;
  check_cublas(cublasLtMatrixLayoutCreate(&a_layout, CUDA_R_16BF, k, n, k),
               "create reference weight layout");
  try {
    check_cublas(cublasLtMatrixLayoutCreate(&b_layout, CUDA_R_16BF, k, m, k),
                 "create reference input layout");
    check_cublas(cublasLtMatrixLayoutCreate(
                     &output_layout, CUDA_R_16BF, n, m, n),
                 "create reference output layout");
    check_cublas(cublasLtMatmulPreferenceCreate(&preference),
                 "create matmul preference");
    check_cublas(cublasLtMatmulPreferenceSetAttribute(
                     preference, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
                     &workspace_bytes, sizeof(workspace_bytes)),
                 "set maximum workspace");
    const uint32_t alignment = 16;
    for (const auto attribute : {
             CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_A_BYTES,
             CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_B_BYTES,
             CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_C_BYTES,
             CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_D_BYTES,
         }) {
      check_cublas(cublasLtMatmulPreferenceSetAttribute(
                       preference, attribute, &alignment, sizeof(alignment)),
                   "set minimum alignment");
    }
    cublasLtMatmulHeuristicResult_t result;
    int returned = 0;
    check_cublas(cublasLtMatmulAlgoGetHeuristic(
                     handle, operation, a_layout, b_layout, output_layout,
                     output_layout, preference, 1, &result, &returned),
                 "query reference algorithm");
    TORCH_CHECK(returned == 1 && result.state == CUBLAS_STATUS_SUCCESS,
                "no cuBLASLt algorithm supports the reference row shape");
    const CachedAlgorithm selected{result.algo, result.workspaceSize};
    {
      const std::lock_guard<std::mutex> lock(cache_mutex);
      cache.emplace(key, selected);
    }
    cublasLtMatmulPreferenceDestroy(preference);
    cublasLtMatrixLayoutDestroy(output_layout);
    cublasLtMatrixLayoutDestroy(b_layout);
    cublasLtMatrixLayoutDestroy(a_layout);
    return selected;
  } catch (...) {
    if (preference != nullptr) cublasLtMatmulPreferenceDestroy(preference);
    if (output_layout != nullptr) cublasLtMatrixLayoutDestroy(output_layout);
    if (b_layout != nullptr) cublasLtMatrixLayoutDestroy(b_layout);
    if (a_layout != nullptr) cublasLtMatrixLayoutDestroy(a_layout);
    throw;
  }
}

torch::Tensor linear_reference(torch::Tensor input, torch::Tensor weight,
                               c10::optional<torch::Tensor> bias,
                               int64_t reference_rows,
                               torch::Tensor workspace) {
  TORCH_CHECK(reference_rows > 0, "reference rows must be positive");
  TORCH_CHECK(workspace.is_cuda() && workspace.scalar_type() == torch::kUInt8 &&
                  workspace.is_contiguous(),
              "workspace must be a contiguous CUDA byte tensor");
  TORCH_CHECK(input.is_cuda() && weight.is_cuda(), "tensors must be CUDA tensors");
  TORCH_CHECK(input.scalar_type() == torch::kBFloat16 &&
                  weight.scalar_type() == torch::kBFloat16,
              "reference-shape linear requires BF16 tensors");
  TORCH_CHECK(input.dim() == 2 && weight.dim() == 2, "tensors must be matrices");
  TORCH_CHECK(input.is_contiguous() && weight.is_contiguous(),
              "tensors must be contiguous");
  TORCH_CHECK(input.size(1) == weight.size(1), "incompatible linear dimensions");
  TORCH_CHECK(input.device() == weight.device() &&
                  input.device() == workspace.device(),
              "tensors must share a device");
  if (bias.has_value()) {
    TORCH_CHECK(bias->is_cuda() && bias->is_contiguous(),
                "bias must be a contiguous CUDA tensor");
    TORCH_CHECK(bias->scalar_type() == torch::kBFloat16,
                "reference-shape bias must be BF16");
    TORCH_CHECK(bias->dim() == 1 && bias->size(0) == weight.size(0),
                "bias has incompatible dimensions");
    TORCH_CHECK(bias->device() == input.device(),
                "bias must share the input device");
  }

  const c10::cuda::CUDAGuard device_guard(input.device());
  const int64_t m = input.size(0);
  const int64_t k = input.size(1);
  const int64_t n = weight.size(0);
  // PyTorch's CUDA linear path caps cuBLASLt workspace at 1 MiB when
  // bias is fused into the epilogue. Its unbiased path uses the larger
  // allocator-backed workspace represented by the supplied tensor.
  const size_t algorithm_workspace_bytes =
      bias.has_value() ? (1U << 20) : workspace.numel();
  auto output = torch::empty({m, n}, input.options());
  static cublasLtHandle_t handle = [] {
    cublasLtHandle_t value = nullptr;
    check_cublas(cublasLtCreate(&value), "cublasLtCreate");
    return value;
  }();

  cublasLtMatmulDesc_t operation = nullptr;
  cublasLtMatrixLayout_t a_layout = nullptr;
  cublasLtMatrixLayout_t b_layout = nullptr;
  cublasLtMatrixLayout_t output_layout = nullptr;
  check_cublas(
      cublasLtMatmulDescCreate(&operation, CUBLAS_COMPUTE_32F, CUDA_R_32F),
      "cublasLtMatmulDescCreate");
  try {
    const cublasOperation_t transpose = CUBLAS_OP_T;
    check_cublas(cublasLtMatmulDescSetAttribute(
                     operation, CUBLASLT_MATMUL_DESC_TRANSA, &transpose,
                     sizeof(transpose)),
                 "set transpose");
    int device = 0;
    cudaGetDevice(&device);
    const int sm_count = at::cuda::getDeviceProperties(device)->multiProcessorCount;
    check_cublas(cublasLtMatmulDescSetAttribute(
                     operation, CUBLASLT_MATMUL_DESC_SM_COUNT_TARGET, &sm_count,
                     sizeof(sm_count)),
                 "set SM count target");
    if (bias.has_value()) {
      const cublasLtEpilogue_t epilogue = CUBLASLT_EPILOGUE_BIAS;
      check_cublas(cublasLtMatmulDescSetAttribute(
                       operation, CUBLASLT_MATMUL_DESC_EPILOGUE, &epilogue,
                       sizeof(epilogue)),
                   "set bias epilogue");
      void* bias_pointer = bias->data_ptr();
      check_cublas(cublasLtMatmulDescSetAttribute(
                       operation, CUBLASLT_MATMUL_DESC_BIAS_POINTER,
                       &bias_pointer, sizeof(bias_pointer)),
                   "set bias pointer");
    }
    check_cublas(cublasLtMatrixLayoutCreate(&a_layout, CUDA_R_16BF, k, n, k),
                 "create weight layout");
    check_cublas(cublasLtMatrixLayoutCreate(&b_layout, CUDA_R_16BF, k, m, k),
                 "create input layout");
    check_cublas(cublasLtMatrixLayoutCreate(
                     &output_layout, CUDA_R_16BF, n, m, n),
                 "create output layout");
    const auto selected = reference_algorithm(
        handle, operation, reference_rows, n, k, algorithm_workspace_bytes,
        bias.has_value());
    TORCH_CHECK(selected.workspace_bytes <=
                    static_cast<size_t>(workspace.numel()),
                "selected algorithm exceeds the provided workspace");
    const float alpha = 1.0F;
    const float beta = 0.0F;
    auto stream = at::cuda::getCurrentCUDAStream(input.get_device());
    check_cublas(
        cublasLtMatmul(
            handle, operation, &alpha, weight.data_ptr(), a_layout,
            input.data_ptr(), b_layout, &beta, output.data_ptr(), output_layout,
            output.data_ptr(), output_layout, &selected.algorithm,
            workspace.data_ptr(), algorithm_workspace_bytes, stream),
        "cublasLtMatmul");
  } catch (...) {
    if (output_layout != nullptr) cublasLtMatrixLayoutDestroy(output_layout);
    if (b_layout != nullptr) cublasLtMatrixLayoutDestroy(b_layout);
    if (a_layout != nullptr) cublasLtMatrixLayoutDestroy(a_layout);
    if (operation != nullptr) cublasLtMatmulDescDestroy(operation);
    throw;
  }
  cublasLtMatrixLayoutDestroy(output_layout);
  cublasLtMatrixLayoutDestroy(b_layout);
  cublasLtMatrixLayoutDestroy(a_layout);
  cublasLtMatmulDescDestroy(operation);
  return output;
}

}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, module) {
  module.def("linear_algo6", &linear_algo6, "BF16 linear with cuBLASLt algorithm 6");
  module.def("linear_reference", &linear_reference,
             "BF16 linear using the algorithm selected for a reference row shape");
}
