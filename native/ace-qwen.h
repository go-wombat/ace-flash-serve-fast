#pragma once
#include "ggml-impl.h"
#include <cstring>

namespace ace_qwen {
constexpr int heads = 16, width = 128, hidden = heads * width;
// Packed single-token output: Q, K, V, log decay, beta, next convolution history.
constexpr int gate = 3 * hidden, beta = gate + heads, history = beta + heads;
constexpr int elements = history + 3 * gate;
// A 32-value Q8_1 block takes 36 bytes. Keep the F32 view for other consumers.
constexpr int normalized = hidden + (hidden / 32) * 9;
// A fused residual follows the Q8 blocks and stays live for the next skip.
constexpr int with_residual = normalized + hidden;

// Only the CUDA graph emits these nodes. CPU and prefill use the original ops.
inline void prepare(ggml_tensor *, int, int, void *) {
    GGML_ABORT("Qwen decode preparation requires CUDA");
}
inline void normalize(ggml_tensor *, int, int, void *) {
    GGML_ABORT("Qwen decode normalization requires CUDA");
}
inline void project(ggml_tensor *, int, int, void *) {
    GGML_ABORT("Qwen grouped projection requires CUDA");
}

inline ggml_custom_op_t operation(const ggml_tensor *op) {
    ggml_custom_op_params params;
    std::memcpy(&params, op->op_params, sizeof(params));
    return params.fun;
}

inline const ggml_tensor *packed_source(const ggml_tensor *x) {
    const auto *src = x->view_src;
    if (!src || src->op != GGML_OP_CUSTOM || operation(src) != normalize ||
        x->view_offs != 0 || x->type != GGML_TYPE_F32 || !ggml_is_vector(x) ||
        x->ne[0] != hidden || (src->ne[0] != normalized && src->ne[0] != with_residual))
        return nullptr;
    return src;
}

inline const void *packed_input(const ggml_tensor *x) {
    const auto *src = packed_source(x);
    return src && x->data == src->data ? static_cast<const float *>(x->data) + hidden : nullptr;
}
} // namespace ace_qwen

// Verification saves all candidate states until the sampler selects a prefix.
struct AceCommit {
    struct Row {
        const float *snapshot, *joined;
        float *state, *history;
    } rows[30]; // 3/4 of at most 40 logical layers
};
extern "C" bool ace_commit_cuda(const AceCommit *data, int layers, int stride);
