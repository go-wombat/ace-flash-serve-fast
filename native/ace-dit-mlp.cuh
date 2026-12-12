#pragma once
#include "convert.cuh"
#include "unary.cuh"
#include <cstdlib>
#include <cstring>

// cuBLAS already returns FP16 here. Widen only for the original FP32 SwiGLU
// arithmetic, rounding once on the way into the down projection.
static __global__ void ace_dit_swiglu(half2 *gate, const half2 *up, int count) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    const float2 g = __half22float2(gate[i]);
    const float2 u = __half22float2(up[i]);
    gate[i] = __floats2half2_rn(ggml_cuda_op_silu_single(g.x) * u.x,
                               ggml_cuda_op_silu_single(g.y) * u.y);
}

static bool ace_dit_mlp(ggml_backend_cuda_context &ctx, ggml_cgraph *graph, int i) {
    if (!ggml_can_fuse_subgraph(graph, i,
            { GGML_OP_MUL_MAT, GGML_OP_MUL_MAT, GGML_OP_GLU, GGML_OP_MUL_MAT }, { i + 3 })) {
        return false;
    }

    auto *gate = graph->nodes[i];
    auto *up = graph->nodes[i + 1];
    const auto *glu = graph->nodes[i + 2];
    auto *down = graph->nodes[i + 3];
    const auto *x = gate->src[1];
    if (ggml_get_glu_op(glu) != GGML_GLU_OP_SWIGLU || glu->src[0] != gate || glu->src[1] != up ||
        down->src[1] != glu || up->src[1] != x || !ggml_are_same_shape(gate, up) ||
        !ggml_are_same_shape(x, down) || x->type != GGML_TYPE_F32 || !ggml_is_contiguous(x) ||
        x->ne[0] != 2048 || gate->ne[0] != 6144 || x->ne[1] < 64 || ggml_nelements(gate) > INT_MAX ||
        std::strncmp(gate->src[0]->name, "backbone.layer.", sizeof("backbone.layer.") - 1) != 0 ||
        ggml_cuda_info().devices[ctx.device].cc != GGML_CUDA_CC_BLACKWELL ||
        std::getenv("GGML_CUDA_CUBLAS_COMPUTE_TYPE")) {
        return false;
    }
    for (const ggml_tensor *op : {gate, up, down}) {
        const auto *w = op->src[0];
        if (w->type != GGML_TYPE_F16 || !ggml_is_matrix(w) || !ggml_is_contiguous(w) ||
            op->type != GGML_TYPE_F32 || !ggml_is_matrix(op) || !ggml_is_contiguous(op) ||
            ggml_prec_get_acc(op) != GGML_PREC_UNDEFINED || ggml_prec_get_src(op, 1) != GGML_PREC_UNDEFINED) {
            return false;
        }
    }

    // Keep the original three GEMM shapes and reduction orders. Both projection
    // buffers are simultaneously live at the GLU, with room for twice as many halves.
    const int tokens = x->ne[1];
    auto project = [&](const ggml_tensor *weight, const void *input, void *output) {
        const int in = weight->ne[0], out = weight->ne[1];
        const half one = 1.0f, zero = 0.0f;
        CUBLAS_CHECK(cublasGemmEx(ctx.cublas_handle(), CUBLAS_OP_T, CUBLAS_OP_N,
            out, tokens, in, &one, weight->data, CUDA_R_16F, in, input, CUDA_R_16F, in,
            &zero, output, CUDA_R_16F, out, CUBLAS_COMPUTE_16F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
    };
    ggml_cuda_pool_alloc<half> packed(ctx.pool(), ggml_nelements(x));
    ggml_get_to_fp16_cuda(GGML_TYPE_F32)(x->data, packed.get(), ggml_nelements(x), ctx.stream());
    project(gate->src[0], packed.get(), gate->data);
    project(up->src[0], packed.get(), up->data);

    const int pairs = ggml_nelements(gate) / 2;
    constexpr int threads = 256;
    ace_dit_swiglu<<<(pairs + threads - 1) / threads, threads, 0, ctx.stream()>>>(
        static_cast<half2 *>(gate->data), static_cast<const half2 *>(up->data), pairs);
    CUDA_CHECK(cudaGetLastError());
    project(down->src[0], gate->data, packed.get());
    ggml_get_to_fp32_cuda(GGML_TYPE_F16)(packed.get(), static_cast<float *>(down->data),
                                        ggml_nelements(down), ctx.stream());
    return true;
}
