#pragma once
#include "convert.cuh"

// Use the same FP16 output and accumulation as ggml on SM120.
static void ace_dit_project(ggml_backend_cuda_context &ctx, const ggml_tensor *weight,
                            const void *input, void *output, int tokens) {
    const int in = weight->ne[0], out = weight->ne[1];
    const half one = 1.0f, zero = 0.0f;
    CUBLAS_CHECK(cublasGemmEx(ctx.cublas_handle(), CUBLAS_OP_T, CUBLAS_OP_N,
        out, tokens, in, &one, weight->data, CUDA_R_16F, in, input, CUDA_R_16F, in,
        &zero, output, CUDA_R_16F, out, CUBLAS_COMPUTE_16F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
}
