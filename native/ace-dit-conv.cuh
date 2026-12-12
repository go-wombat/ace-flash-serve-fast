#pragma once
#include "ace-dit-conv.h"
#include "common.cuh"
#include "ggml-impl.h"
#include "unary.cuh"
#include <cstring>

static bool ace_is_dit_conv(const ggml_tensor *op) {
    ggml_custom_op_params params;
    std::memcpy(&params, op->op_params, sizeof(params));
    return params.fun == ace_dit_conv_cpu;
}

// Each lane follows one channel through eight time positions. Keep the last
// three inputs in registers and round each product before the next addition.
static constexpr int ace_dit_conv_rows = 8;

static __global__ void ace_dit_conv_kernel(const float *input, const float *weights, float *output,
                                           int channels, int tokens) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= channels) return;
    const int first = blockIdx.y * ace_dit_conv_rows;
    const float *x = input + first * channels + c;
    float a = first >= 3 ? x[-3 * channels] : 0.0f;
    float b = first >= 2 ? x[-2 * channels] : 0.0f;
    float d = first >= 1 ? x[-channels] : 0.0f;
    const float w0 = weights[c], w1 = weights[channels + c];
    const float w2 = weights[2 * channels + c], w3 = weights[3 * channels + c];
    for (int i = 0; i < ace_dit_conv_rows && first + i < tokens; ++i) {
        const float e = x[i * channels];
        float v = __fadd_rn(__fmul_rn(a, w0), __fmul_rn(b, w1));
        v = __fadd_rn(v, __fmul_rn(d, w2));
        v = __fadd_rn(v, __fmul_rn(e, w3));
        output[(first + i) * channels + c] = ggml_cuda_op_silu_single(v);
        a = b;
        b = d;
        d = e;
    }
}

static void ace_dispatch_dit_conv(ggml_backend_cuda_context &ctx, ggml_tensor *dst) {
    constexpr int threads = 128;
    const int channels = dst->ne[0], tokens = dst->ne[1];
    const dim3 grid((channels + threads - 1) / threads, (tokens + ace_dit_conv_rows - 1) / ace_dit_conv_rows);
    ace_dit_conv_kernel<<<grid, threads, 0, ctx.stream()>>>(
        static_cast<const float *>(dst->src[0]->data), static_cast<const float *>(dst->src[1]->data),
        static_cast<float *>(dst->data), channels, tokens);
}

extern "C" void ace_dit_conv_cpu(ggml_tensor *dst, int ith, int nth, void *) {
    const auto *input = static_cast<const float *>(dst->src[0]->data);
    const auto *weights = static_cast<const float *>(dst->src[1]->data);
    auto *output = static_cast<float *>(dst->data);
    const int channels = dst->ne[0], tokens = dst->ne[1];
    for (int t = ith; t < tokens; t += nth) {
        for (int c = 0; c < channels; ++c) {
            float sum = 0.0f;
            for (int j = 0; j < 4; ++j) {
                const int row = t + j - 3;
                const float x = row >= 0 ? input[row * channels + c] : 0.0f;
                volatile float product = x * weights[j * channels + c];
                sum = j ? sum + product : product;
            }
            output[t * channels + c] = sum / (1.0f + expf(-sum));
        }
    }
}
