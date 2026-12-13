#pragma once
#include "ace-dit-conv.h"
#include "ace-dit-gemm.cuh"
#include "common.cuh"
#include "ggml-impl.h"
#include "unary.cuh"
#include <cstring>

static bool ace_is_dit_conv(const ggml_tensor *op) {
    ggml_custom_op_params params;
    std::memcpy(&params, op->op_params, sizeof(params));
    return params.fun == ace_dit_conv_cpu || params.fun == ace_dit_qkv || params.fun == ace_dit_gate;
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

static constexpr int ace_dit_qkv_rows = 16;

// The original row reduction sums four strided squares per lane, then
// reduces by XOR butterflies. Keep its FP32 rounding and the separate sqrt.
static __global__ void ace_dit_qkv_kernel(const half *__restrict__ input, const float *__restrict__ weights,
                                           float *__restrict__ output, int tokens, bool capture) {
    constexpr int width = 2048, channels = 3 * width, rows = ace_dit_qkv_rows;
    const int c = blockIdx.x * 128 + threadIdx.x;
    const int first = blockIdx.y * rows;
    const half *x = input + first * channels + c;
    float a[4], b[4], d[4], w[4][4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int col = 32 * j;
        a[j] = first >= 3 ? float(x[col - 3 * channels]) : 0.f;
        b[j] = first >= 2 ? float(x[col - 2 * channels]) : 0.f;
        d[j] = first >= 1 ? float(x[col - channels]) : 0.f;
#pragma unroll
        for (int tap = 0; tap < 4; ++tap) w[tap][j] = weights[tap * channels + c + col];
    }
    for (int i = 0; i < rows && first + i < tokens; ++i) {
        float v[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float e = float(x[i * channels + 32 * j]);
            float s = __fadd_rn(__fmul_rn(a[j], w[0][j]), __fmul_rn(b[j], w[1][j]));
            s = __fadd_rn(s, __fmul_rn(d[j], w[2][j]));
            s = __fadd_rn(s, __fmul_rn(e, w[3][j]));
            v[j] = ggml_cuda_op_silu_single(s);
            a[j] = b[j];
            b[j] = d[j];
            d[j] = e;
        }
        const int t = first + i;
        if (capture && c < width) {
#pragma unroll
            for (int j = 0; j < 4; ++j)
                output[channels * tokens + t * width + c + j * 32] = v[j];
        }
        if (c < 2 * width) {
            float sum = 0.f;
#pragma unroll
            for (int j = 0; j < 4; ++j)
                sum = __fadd_rn(sum, __fmul_rn(v[j], v[j]));
            const float length = sqrtf(warp_reduce_sum<32>(sum) + 1.e-6f);
            const float divisor = __shfl_sync(0xffffffff, length, 0);
#pragma unroll
            for (int j = 0; j < 4; ++j) v[j] /= divisor;
        }
#pragma unroll
        for (int j = 0; j < 4; ++j) output[t * channels + c + j * 32] = v[j];
    }
}

extern "C" void ace_dit_qkv(ggml_tensor *, int, int, void *) {
    GGML_ABORT("Fused DiT projection requires CUDA");
}

static void ace_dispatch_dit_qkv(ggml_backend_cuda_context &ctx, ggml_tensor *dst) {
    const auto *x = dst->src[0];
    const int tokens = x->ne[1];
    ggml_cuda_pool_alloc<half> packed(ctx.pool(), ggml_nelements(x));
    ggml_cuda_pool_alloc<half> projected(ctx.pool(), 6144 * tokens);
    ggml_get_to_fp16_cuda(GGML_TYPE_F32)(x->data, packed.get(), ggml_nelements(x), ctx.stream());
    ace_dit_project(ctx, dst->src[1], packed.get(), projected.get(), tokens);
    // One warp handles a 128-channel head across adjacent tokens.
    const dim3 grid(48, (tokens + ace_dit_qkv_rows - 1) / ace_dit_qkv_rows);
    ace_dit_qkv_kernel<<<grid, 32, 0, ctx.stream()>>>(
        projected.get(), static_cast<const float *>(dst->src[2]->data),
        static_cast<float *>(dst->data), tokens, dst->ne[0] == 8192);
}

// Match ggml RMSNorm's float4 reduction. The Z projection is already FP16.
// Reuse that storage for the input to the output projection, keeping all
// norm, weight and SiLU arithmetic in FP32.
static __global__ void ace_dit_gate_kernel(const float4 *input, const float4 *norm, half2 *gate) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const float4 x = input[i], w = norm[threadIdx.x % 32];
    const float2 a = __half22float2(gate[2 * i]), b = __half22float2(gate[2 * i + 1]);
    const float sum = x.x*x.x + x.y*x.y + x.z*x.z + x.w*x.w;
    const float r = rsqrtf(warp_reduce_sum<32>(sum) / 128.f + 1.e-6f);
    gate[2 * i]     = __floats2half2_rn(r * x.x * w.x * ggml_cuda_op_silu_single(a.x),
                                        r * x.y * w.y * ggml_cuda_op_silu_single(a.y));
    gate[2 * i + 1] = __floats2half2_rn(r * x.z * w.z * ggml_cuda_op_silu_single(b.x),
                                        r * x.w * w.w * ggml_cuda_op_silu_single(b.y));
}

extern "C" void ace_dit_gate(ggml_tensor *, int, int, void *) {
    GGML_ABORT("Fused DiT gate requires CUDA");
}

static void ace_dispatch_dit_gate(ggml_backend_cuda_context &ctx, ggml_tensor *dst) {
    const auto *x = dst->src[1];
    const int tokens = x->ne[1];
    ggml_cuda_pool_alloc<half> packed(ctx.pool(), ggml_nelements(x));
    ggml_get_to_fp16_cuda(GGML_TYPE_F32)(x->data, packed.get(), ggml_nelements(x), ctx.stream());
    auto *gate = static_cast<half2 *>(dst->data);
    ace_dit_project(ctx, dst->src[2], packed.get(), gate, tokens);
    ace_dit_gate_kernel<<<tokens * 4, 128, 0, ctx.stream()>>>(
        static_cast<const float4 *>(dst->src[0]->data), static_cast<const float4 *>(dst->src[3]->data), gate);
    ace_dit_project(ctx, dst->src[4], gate, packed.get(), tokens);
    ggml_get_to_fp32_cuda(GGML_TYPE_F16)(packed.get(), static_cast<float *>(dst->data),
                                        ggml_nelements(dst), ctx.stream());
}

static void ace_dispatch_dit_conv(ggml_backend_cuda_context &ctx, ggml_tensor *dst) {
    if (dst->src[4]) return ace_dispatch_dit_gate(ctx, dst);
    if (dst->src[2]) return ace_dispatch_dit_qkv(ctx, dst);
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
