#pragma once
#include "common.cuh"

static __device__ __forceinline__ float ace_snake(float value, float alpha, float inv_beta) {
    const float wave = sinf(__fmul_rn(value, alpha));
    // Preserve the five original FP32 operations, including the rounding before the add.
    const float offset = __fmul_rn(__fmul_rn(wave, wave), inv_beta);
    return __fadd_rn(value, offset);
}

// A coefficient per element of the innermost axis, repeated across all frames and channels.
static __global__ void ace_snake_f32(const float *x, const float *alpha, const float *inv_beta,
                                     float *dst, uint32_t count, uint3 width) {
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) {
        return;
    }
    const uint32_t k = fastmodulo(i, width);
    dst[i] = ace_snake(x[i], alpha[k], inv_beta[k]);
}

static void ace_launch_snake(ggml_backend_cuda_context &ctx, const ggml_tensor *x,
                             const ggml_tensor *alpha, const ggml_tensor *inv_beta, ggml_tensor *dst) {
    const auto count = static_cast<uint32_t>(ggml_nelements(x));
    constexpr uint32_t threads = 256;
    ace_snake_f32<<<(count + threads - 1) / threads, threads, 0, ctx.stream()>>>(
        static_cast<const float *>(x->data), static_cast<const float *>(alpha->data),
        static_cast<const float *>(inv_beta->data), static_cast<float *>(dst->data),
        count, init_fastdiv_values(x->ne[0]));
}
