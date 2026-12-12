#pragma once
#include "ace-decoder-residual.h"
#include "common.cuh"
#include "ggml-impl.h"
#include <cstring>

// The convolution stores subpixel phases as channels. The original graph
// interleaves them, crops half a stride, and adds a nearest-neighbor shortcut.
struct AceResidualShape {
    int raw_f, raw_t, skip_f, skip_t, out_f, out_t;
};

static __host__ __device__ inline float ace_residual_value(
        const float *conv, const float *skip, float bias, AceResidualShape s,
        int f, int t, int c, int sf, int st) {
    const int xf = f + sf / 2, yt = t + st / 2;
    const int phase = xf % sf + sf * (yt % st + st * c);
    const int raw_idx = (phase * s.raw_t + yt / st) * s.raw_f + xf / sf;
    const int skip_idx = (c * s.skip_t + t / st) * s.skip_f + f / sf;
#ifdef __CUDA_ARCH__
    return __fadd_rn(__fadd_rn(conv[raw_idx], skip[skip_idx]), bias);
#else
    return (conv[raw_idx] + skip[skip_idx]) + bias;
#endif
}

static AceResidualShape ace_residual_shape(const ggml_tensor *dst) {
    return {int(dst->src[0]->ne[0]), int(dst->src[0]->ne[1]), int(dst->src[1]->ne[0]),
            int(dst->src[1]->ne[1]), int(dst->ne[0]), int(dst->ne[1])};
}

extern "C" void ace_decoder_residual_cpu(ggml_tensor *dst, int ith, int nth, void *) {
    const auto s = ace_residual_shape(dst);
    const auto *conv = static_cast<const float *>(dst->src[0]->data);
    const auto *skip = static_cast<const float *>(dst->src[1]->data);
    const auto *bias = static_cast<const float *>(dst->src[2]->data);
    auto *out = static_cast<float *>(dst->data);
    for (int c = ith; c < dst->ne[2]; c += nth)
        for (int t = 0; t < s.out_t; ++t)
            for (int f = 0; f < s.out_f; ++f)
                out[(c * s.out_t + t) * s.out_f + f] =
                    ace_residual_value(conv, skip, bias[c], s, f, t, c, s.out_f / s.skip_f, s.out_t / s.skip_t);
}

static bool ace_is_decoder_residual(const ggml_tensor *op) {
    ggml_custom_op_params params;
    std::memcpy(&params, op->op_params, sizeof(params));
    return params.fun == ace_decoder_residual_cpu;
}

static bool ace_is_snake_conv(const ggml_tensor *op) {
    ggml_custom_op_params params;
    std::memcpy(&params, op->op_params, sizeof(params));
    return params.fun == ace_snake_conv;
}

template<int SF, int ST>
static __global__ void ace_decoder_residual(const float *conv, const float *skip, const float *bias,
                                           float *out, AceResidualShape s, uint3 freq_divisor) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int plane = s.out_f * s.out_t;
    if (i >= plane) return;
    const int c = blockIdx.y, t = fastdiv(i, freq_divisor), f = i - t * s.out_f;
    out[c * plane + i] = ace_residual_value(conv, skip, bias[c], s, f, t, c, SF, ST);
}

template<int SF, int ST>
static void ace_launch_residual(ggml_backend_cuda_context &ctx, ggml_tensor *dst, AceResidualShape s) {
    constexpr int threads = 256;
    const dim3 grid((s.out_f * s.out_t + threads - 1) / threads, dst->ne[2]);
    ace_decoder_residual<SF, ST><<<grid, threads, 0, ctx.stream()>>>(
        static_cast<const float *>(dst->src[0]->data), static_cast<const float *>(dst->src[1]->data),
        static_cast<const float *>(dst->src[2]->data), static_cast<float *>(dst->data),
        s, init_fastdiv_values(s.out_f));
}

static void ace_dispatch_residual(ggml_backend_cuda_context &ctx, ggml_tensor *dst) {
    const auto s = ace_residual_shape(dst);
    if (s.out_t == 2 * s.skip_t) ace_launch_residual<2, 2>(ctx, dst, s);
    else if (s.out_f == 4 * s.skip_f) ace_launch_residual<4, 1>(ctx, dst, s);
    else ace_launch_residual<2, 1>(ctx, dst, s);
}
