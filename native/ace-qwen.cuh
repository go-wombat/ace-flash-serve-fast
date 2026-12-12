#pragma once
#include "ace-qwen.h"
#include "common.cuh"
#include "unary.cuh"

namespace ace_qwen {
// Keep the same float4 groups and reduction tree as ggml RMSNorm.
template<int size = width>
static __device__ __forceinline__ float rms(float4 v, float eps) {
    constexpr int threads = size / 4;
    __shared__ float partial[threads / 32];
    float sum = v.x*v.x + v.y*v.y + v.z*v.z + v.w*v.w;
    sum = block_reduce<block_reduce_method::SUM, threads>(sum, partial);
    return rsqrtf(sum / size + eps);
}

// One warp per head, four consecutive channels per lane. The last warp
// computes both per-head controls independently of the convolution.
static __global__ void prepare_token(const float *qkv, const float *ba, const float4 *weights,
                                     const float *bias, const float *decay, const float *prev,
                                     float *out, float unit_scale) {
    const int lane = threadIdx.x;
    if (blockIdx.x == 3 * heads) {
        if (lane < heads) {
            const float a = ba[heads + lane] + bias[lane];
            out[gate + lane] = (a > 20.f ? a : log1pf(expf(a))) * decay[lane];
            out[beta + lane] = 1.f / (1.f + expf(-ba[lane]));
        }
        return;
    }

    const int base = blockIdx.x * width + 4 * lane;
    float x[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int c = base + i;
        const float4 w = weights[c];
        const float a = prev[3*c], b = prev[3*c+1], d = prev[3*c+2], e = qkv[c];
        out[history + 3*c] = b;
        out[history + 3*c+1] = d;
        out[history + 3*c+2] = e;
        float s = a*w.x;
        s = fmaf(b, w.y, s);
        s = fmaf(d, w.z, s);
        s = fmaf(e, w.w, s);
        x[i] = ggml_cuda_op_silu_single(s);
    }
    if (blockIdx.x < 2 * heads) {
        const float scale = rms(make_float4(x[0], x[1], x[2], x[3]), 1.e-6f / width);
#pragma unroll
        for (int i = 0; i < 4; ++i) x[i] = unit_scale * (scale * x[i]);
    }
    *reinterpret_cast<float4 *>(out + base) = make_float4(x[0], x[1], x[2], x[3]);
}

// Eight lanes produce one standard ggml Q8_1 block. Integer sums up to
// 32 * 127 are exact in float, so an 8-lane shuffle preserves the scale.
static __device__ __forceinline__ void pack_q8(float4 v, int i, block_q8_1 *out) {
    static_assert(QK8_1 == 32 && sizeof(block_q8_1) == 36);
    const float max4 = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
    const float peak = warp_reduce_max<8>(max4);
    const float d = peak / 127.f;
    char4 q = make_char4(0, 0, 0, 0);
    if (peak != 0.f) {
        q = make_char4(roundf(v.x / d), roundf(v.y / d), roundf(v.z / d), roundf(v.w / d));
    }
    const float sum = warp_reduce_sum<8>(float(q.x + q.y + q.z + q.w));
    auto &block = out[i / 8];
    reinterpret_cast<char4 *>(block.qs)[i % 8] = q;
    if (i % 8 == 0) block.ds = make_half2(d, d * sum);
}

enum class Norm { plain, gated, residual };

template<Norm mode>
static __global__ void norm_q8(const float4 *input, const float4 *norm, const float4 *extra, float4 *out) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    float4 x = input[i];
    if constexpr (mode == Norm::residual) {
        static_assert(normalized % 4 == 0);
        const float4 y = extra[i];
        x = make_float4(x.x + y.x, x.y + y.y, x.z + y.z, x.w + y.w);
        out[normalized / 4 + i] = x;
    }
    const float4 w = norm[threadIdx.x];
    const float scale = rms<mode == Norm::gated ? width : hidden>(x, 1.e-6f);
    float4 v = make_float4(scale * x.x * w.x, scale * x.y * w.y,
                           scale * x.z * w.z, scale * x.w * w.w);
    if constexpr (mode == Norm::gated) {
        const float4 g = extra[i];
        v.x *= ggml_cuda_op_silu_single(g.x);
        v.y *= ggml_cuda_op_silu_single(g.y);
        v.z *= ggml_cuda_op_silu_single(g.z);
        v.w *= ggml_cuda_op_silu_single(g.w);
    }
    out[i] = v;
    pack_q8(v, i, reinterpret_cast<block_q8_1 *>(out + hidden / 4));
}

static bool supports(const ggml_tensor *op) {
    const auto fun = operation(op);
    return fun == prepare || fun == normalize;
}

static void dispatch(ggml_backend_cuda_context &ctx, ggml_tensor *dst) {
    auto src = [&](int n) { return static_cast<const float *>(dst->src[n]->data); };
    auto vec = [&](int n) { return static_cast<const float4 *>(dst->src[n]->data); };
    if (operation(dst) == prepare) {
        prepare_token<<<3 * heads + 1, 32, 0, ctx.stream()>>>(
            src(0), src(1), vec(2), src(3), src(4), src(5),
            static_cast<float *>(dst->data), 1.f / sqrtf(float(width)));
    } else if (dst->ne[0] == with_residual) {
        norm_q8<Norm::residual><<<1, hidden / 4, 0, ctx.stream()>>>(
            vec(0), vec(1), vec(2), static_cast<float4 *>(dst->data));
    } else if (dst->src[2]) {
        norm_q8<Norm::gated><<<heads, width / 4, 0, ctx.stream()>>>(
            vec(0), vec(1), vec(2), static_cast<float4 *>(dst->data));
    } else {
        norm_q8<Norm::plain><<<1, hidden / 4, 0, ctx.stream()>>>(
            vec(0), vec(1), nullptr, static_cast<float4 *>(dst->data));
    }
}
} // namespace ace_qwen

// Commit all recurrent layers in one launch. KV caches only need a cursor change.
static __global__ void ace_commit_prefix(AceCommit data, int stride) {
    const auto &r = data.rows[blockIdx.y];
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    r.state[i] = r.snapshot[i];
    if (i < 6144 * 3) r.history[i] = r.joined[(i / 3) * stride + i % 3];
}

extern "C" bool ace_commit_cuda(const AceCommit *data, int layers, int stride) {
    const dim3 grid(128 * 128 * 16 / 256, layers);
    ace_commit_prefix<<<grid, 256>>>(*data, stride);
    return cudaGetLastError() == cudaSuccess && cudaStreamSynchronize(nullptr) == cudaSuccess;
}
