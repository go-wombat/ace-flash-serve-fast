#pragma once
#include "ggml-cuda.h"
#include <utility>

// Only immutable weight tensors belong here. Keep their descriptors stable so
// the model's layer pointers survive a move between render stages.
class RamWeights {
  ggml_backend_buffer_t host{};

public:
  RamWeights() = default;
  RamWeights(const RamWeights &) = delete;
  RamWeights &operator=(const RamWeights &) = delete;
  ~RamWeights() { ggml_backend_buffer_free(host); }

  bool stage(WeightCtx &w) {
    if (!wctx_alloc(&w, nullptr, ggml_backend_cuda_host_buffer_type()))
      return false;
    host = std::exchange(w.buffer, nullptr);
    // Source mappings and conversion buffers can now be discarded. The host
    // buffer holds the final, packed bytes for all future uploads.
    for (auto *t = ggml_get_first_tensor(w.ctx); t; t = ggml_get_next_tensor(w.ctx, t)) {
      GGML_ASSERT(!t->view_src);
      w.pending.push_back({t, t->data, ggml_nbytes(t), 0});
      t->buffer = nullptr;
      t->data = nullptr;
    }
    fprintf(stderr, "Staged %.1f MiB in RAM\n", ggml_backend_buffer_get_size(host) / 1048576.);
    return true;
  }

  bool load(WeightCtx &w, ggml_backend_t backend) {
    if (!host || w.buffer)
      return true;
    w.buffer = ggml_backend_alloc_ctx_tensors(w.ctx, backend);
    if (!w.buffer)
      return false;
    ggml_backend_buffer_set_usage(w.buffer, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    for (const auto &c : w.pending)
      ggml_backend_tensor_set_async(backend, c.tensor, c.src, 0, c.nbytes);
    ggml_backend_synchronize(backend);
    return true;
  }

  bool resident(const WeightCtx &w) const { return host && w.buffer; }

  // The graph that referenced the device buffer must already be gone.
  void release(WeightCtx &w) {
    if (!resident(w))
      return;
    for (const auto &c : w.pending) {
      c.tensor->buffer = nullptr;
      c.tensor->data = nullptr;
    }
    ggml_backend_buffer_free(std::exchange(w.buffer, nullptr));
  }
};

// Discard the scheduler's activation buffers as well as the graph.
static void release_render_graph(ggml_context *&ctx, ggml_backend_sched_t &sched,
                                 BackendPair &backends, int nodes) {
  if (ctx) {
    ggml_backend_sched_free(sched);
    ggml_free(ctx);
    ctx = nullptr;
    sched = backend_sched_new(backends, nodes);
  }
}
