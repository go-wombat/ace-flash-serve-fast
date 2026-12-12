// Device storage and fused attention primitives for the Rust-owned Flash LM
// graph.
#include "dit.h"
#ifdef ACE_REQUIRE_CUDA
#include "ram-weights.h"
#endif
#include <array>
#include <cstring>
#include <memory>

using T = ggml_tensor;
struct Bank {
  T *k{}, *v{}, *conv{}, *state{};
};
struct Target {
  GGUFModel file{};
  BackendPair bp{};
  WeightCtx weights{};
#ifdef ACE_REQUIRE_CUDA
  RamWeights ram;
#endif
  WeightCtx vocabulary{};
  WeightCtx::PendingCopy mapped_vocabulary{};
  T *table{};
  int table_first{};
  ggml_context *cache{};
  ggml_backend_buffer_t storage{};
  ggml_backend_sched_t sched{};
  ggml_context *ctx{};
  ggml_cgraph *graph{};
  T *ids{}, *pos{}, *indices{}, *mask{}, *logits{}, *selected{};
  int n{}, bucket{};
  std::vector<Bank> banks;
  std::vector<int32_t> positions;
  std::vector<int64_t> rows;
  std::vector<ggml_fp16_t> causal;
  ~Target() {
    if (sched) {
      ggml_backend_sched_reset(sched);
      ggml_free(ctx);
      ggml_backend_sched_free(sched);
    }
    ggml_backend_buffer_free(storage);
    ggml_free(cache);
    wctx_free(&weights);
    wctx_free(&vocabulary);
    if (bp.backend)
      backend_release(bp.backend, bp.cpu_backend);
    if (file.mapping)
      gf_close(&file);
  }
};

// Changing the resident rows leaves the recurrent state and KV cache intact.
// The caller discards the old compute graph before replacing this buffer.
static bool load_vocabulary(Target *t, int first, int count) {
  auto copy = t->mapped_vocabulary;
  auto *src = copy.tensor;
  if (!src)
    return false;
  const int64_t rows = first ? count : src->ne[1];
  if (first < 0 || rows <= 0 || rows > src->ne[1] - first)
    return false;
  wctx_free(&t->vocabulary);
  wctx_init(&t->vocabulary, 1);
  auto *table = ggml_new_tensor_2d(t->vocabulary.ctx, src->type, src->ne[0], rows);
  ggml_set_name(table, src->name);
  copy.tensor = table;
  copy.src = static_cast<const uint8_t *>(copy.src) + first * src->nb[1];
  copy.nbytes = ggml_nbytes(table);
  t->vocabulary.pending.push_back(copy);
  t->table = nullptr;
  if (!wctx_alloc(&t->vocabulary, t->bp.backend))
    return false;
  t->table = table;
  t->table_first = first;
  return true;
}

extern "C" Target *ace_target_open(const char *path, int visits, int context,
                                    bool offload) {
  auto t = std::make_unique<Target>();
  if (!gf_load(&t->file, path))
    return nullptr;
  auto &file = t->file;
  auto eps = gguf_find_key(file.gguf, "qwen35.loop.ortho_epsilon");
  if (eps < 0 || gguf_get_val_f32(file.gguf, eps) != 1.e-6f ||
      gf_get_u32(file, "qwen35.loop.length") != 8 ||
      gf_get_u32(file, "qwen35.loop.start") != 8 ||
      gf_get_u32(file, "qwen35.loop.depth") != 3) {
    return nullptr;
  }
  t->bp = backend_init("Flash LM");
#ifdef ACE_REQUIRE_CUDA
  if (!t->bp.has_gpu)
    return nullptr;
#endif
  wctx_init(&t->weights, int(gguf_get_n_tensors(file.gguf)));
  for (int64_t i = 0; i < gguf_get_n_tensors(file.gguf); ++i) {
    const char *name = gguf_get_tensor_name(file.gguf, i);
#ifdef ACE_REQUIRE_CUDA
    if (std::strcmp(name, "token_embd.weight") == 0) {
      auto *src = ggml_get_tensor(file.meta, name);
      if (!src || !ggml_is_matrix(src) || src->ne[0] != 2048)
        return nullptr;
      wctx_init(&t->vocabulary, 1);
      t->table = gf_load_tensor(&t->vocabulary, file, name);
      t->mapped_vocabulary = t->vocabulary.pending.back();
      t->mapped_vocabulary.tensor = src;
      continue;
    }
#endif
    if (std::strcmp(name, "loop.initial_state") == 0) {
      auto *table = ggml_get_tensor(file.meta, name);
      if (ggml_is_matrix(table) && context < table->ne[1]) {
        // Positions are absolute and strictly below the engine's context limit.
        const int64_t shape[] = {table->ne[0], context};
        auto *prefix = gf_load_tensor(&t->weights, file, name, shape, 2);
        t->weights.pending.back().nbytes = ggml_nbytes(prefix);
        continue;
      }
    }
    gf_load_tensor(&t->weights, file, name);
  }
#ifdef ACE_REQUIRE_CUDA
  if (offload && !t->ram.stage(t->weights))
    return nullptr;
#endif
  if (!offload && !wctx_alloc(&t->weights, t->bp.backend))
    return nullptr;
#ifdef ACE_REQUIRE_CUDA
  if (!t->table || !wctx_alloc(&t->vocabulary, t->bp.backend))
    return nullptr;
  // Future uploads need the mapped bytes and tensor descriptor only.
  gguf_free(file.gguf);
  file.gguf = nullptr;
#else
  t->table = ggml_get_tensor(t->weights.ctx, "token_embd.weight");
  if (!t->table)
    return nullptr;
  gf_close(&file);
#endif
  t->sched = backend_sched_new(t->bp, 8192);
  t->cache = ggml_init({ggml_tensor_overhead() * 128 + 1024, nullptr, true});
  t->banks.resize(16 + 8 * visits);
  for (size_t i = 0; i < t->banks.size(); ++i) {
    auto &b = t->banks[i];
    if (i % 4 == 3) {
      b.k = ggml_new_tensor_2d(t->cache, GGML_TYPE_F16, 512, context);
      b.v = ggml_new_tensor_2d(t->cache, GGML_TYPE_F16, 512, context);
    } else {
      b.conv = ggml_new_tensor_2d(t->cache, GGML_TYPE_F32, 3, 6144);
      b.state = ggml_new_tensor_3d(t->cache, GGML_TYPE_F32, 128, 128, 16);
    }
  }
  t->storage = ggml_backend_alloc_ctx_tensors(t->cache, t->bp.backend);
  if (!t->storage)
    return nullptr;
  ggml_backend_buffer_clear(t->storage, 0);
  return t.release();
}
#ifdef ACE_REQUIRE_CUDA
extern "C" bool ace_target_park(Target *t) {
  if (!t->ram.resident(t->weights))
    return false;
  // KV, convolution history and the recurrent state live in separate storage.
  release_render_graph(t->ctx, t->sched, t->bp, 8192);
  t->graph = nullptr;
  t->ram.release(t->weights);
  return true;
}
#endif
extern "C" void ace_target_reset(Target *t) {
  ggml_backend_buffer_clear(t->storage, 0);
}
extern "C" void ace_target_close(Target *t) {
  delete t;
}
extern "C" T *ace_weight(Target *t, const char *name) {
  return ggml_get_tensor(t->weights.ctx, name);
}
extern "C" ggml_context *ace_graph_begin(Target *t, int n, int bucket,
                                         int table_first, int count) {
  ggml_backend_sched_reset(t->sched);
  if (t->ctx)
    ggml_free(t->ctx);
  t->ctx = nullptr;
#ifdef ACE_REQUIRE_CUDA
  if (!t->ram.load(t->weights, t->bp.backend))
    return nullptr;
#endif
  if ((!t->table || t->table_first != table_first ||
       (table_first && t->table->ne[1] != count)) &&
      !load_vocabulary(t, table_first, count))
    return nullptr;
  t->ctx = ggml_init({ggml_tensor_overhead() * 8192 +
                          ggml_graph_overhead_custom(8192, false) + 4096,
                      nullptr, true});
  auto *c = t->ctx;
  t->graph = ggml_new_graph_custom(c, 8192, false);
  t->n = n;
  t->bucket = bucket;
  t->ids = ggml_new_tensor_1d(c, GGML_TYPE_I32, n);
  t->pos = ggml_new_tensor_1d(c, GGML_TYPE_I32, n);
  t->indices = ggml_new_tensor_1d(c, GGML_TYPE_I64, n);
  t->mask = ggml_new_tensor_2d(c, GGML_TYPE_F16, bucket, n);
  for (auto *v : {t->ids, t->pos, t->indices, t->mask})
    ggml_set_input(v);
  return c;
}
extern "C" T *ace_embed(Target *t, T *position_table) {
  return position_table ? ggml_get_rows(t->ctx, position_table, t->pos)
                        : ggml_get_rows(t->ctx, t->table, t->ids);
}
extern "C" T *ace_head(Target *t, T *hidden, int first, int count) {
  auto *c = t->ctx;
  auto *table = t->table;
  auto *rows = ggml_view_2d(c, table, 2048, count, table->nb[1],
                            size_t(first - t->table_first) * table->nb[1]);
  return ggml_mul_mat(
      c, rows, ggml_view_1d(c, hidden, 2048, (t->n - 1) * hidden->nb[1]));
}
extern "C" bool ace_graph_finish(Target *t, T *logits, int keep) {
  t->selected = ggml_top_k(t->ctx, logits, keep);
  t->logits = ggml_get_rows(
      t->ctx, ggml_reshape_2d(t->ctx, logits, 1, logits->ne[0]), t->selected);
  ggml_set_output(t->selected);
  ggml_set_output(t->logits);
  ggml_build_forward_expand(t->graph, t->logits);
  return ggml_backend_sched_alloc_graph(t->sched, t->graph);
}
extern "C" bool ace_graph_run(Target *t, const int32_t *ids, int past,
                              int32_t *selected, float *out, int count) {
  const int n = t->n, bucket = t->bucket;
  if (n + past > bucket || ggml_nelements(t->logits) != count)
    return false;
  t->positions.resize(n);
  t->rows.resize(n);
  t->causal.resize(size_t(n) * bucket);
  for (int i = 0; i < n; ++i) {
    t->positions[i] = past + i;
    t->rows[i] = past + i;
    auto at = t->causal.begin() + size_t(i) * bucket;
    std::fill_n(at, past + i + 1, 0);
    std::fill(at + past + i + 1, at + bucket, 0xfc00);
  }
  ggml_backend_tensor_set(t->ids, ids, 0, n * sizeof(int));
  ggml_backend_tensor_set(t->pos, t->positions.data(), 0, n * sizeof(int));
  ggml_backend_tensor_set(t->indices, t->rows.data(), 0, n * sizeof(int64_t));
  ggml_backend_tensor_set(t->mask, t->causal.data(), 0, t->causal.size() * 2);
  if (ggml_backend_sched_graph_compute(t->sched, t->graph) !=
      GGML_STATUS_SUCCESS)
    return false;
  ggml_backend_tensor_get(t->selected, selected, 0, count * sizeof(int32_t));
  ggml_backend_tensor_get(t->logits, out, 0, count * sizeof(float));
  return true;
}
extern "C" T *ace_attention(Target *t, int layer, T *qg, T *k, T *v, T *qw,
                            T *kw) {
  auto *c = t->ctx;
  const int n = t->n;
  qg = ggml_reshape_3d(c, qg, 512, 8, n);
  auto half = [&](size_t offset) {
    return ggml_cont(
        c, ggml_view_3d(c, qg, 256, 8, n, qg->nb[1], qg->nb[2], offset));
  };
  auto rope = [&](T *x, T *w) {
    return ggml_rope_ext(c, dit_norm(c, x, w, 1e-6f), t->pos, nullptr, 64,
                         GGML_ROPE_TYPE_NEOX, 0, 1e7f, 1, 0, 1, 0, 0);
  };
  auto *q = ggml_permute(c, rope(half(0), qw), 0, 2, 1, 3);
  auto *gate = ggml_reshape_2d(c, half(256 * 4), 2048, n);
  k = rope(ggml_reshape_3d(c, k, 256, 2, n), kw);
  auto cached = [&](T *bank, T *x) {
    auto *updated =
        ggml_set_rows(c, bank, ggml_reshape_2d(c, x, 512, n), t->indices);
    auto *kv = ggml_view_3d(c, updated, 256, 2, t->bucket, 256 * 2, 512 * 2, 0);
    return ggml_permute(c, kv, 0, 2, 1, 3);
  };
  auto &b = t->banks[layer];
  auto *attn = dit_sdpa(c, q, cached(b.k, k), cached(b.v, v), t->mask);
  return ggml_mul(c, ggml_reshape_2d(c, attn, 2048, n), ggml_sigmoid(c, gate));
}
extern "C" T *ace_recurrent(Target *t, int layer, T *qkvz, T *ba, T *kernel,
                            T *bias, T *decay, T *norm) {
  auto *c = t->ctx;
  const int n = t->n;
  auto &b = t->banks[layer];
  auto part = [&](T *src, int width, int offset) {
    return ggml_view_2d(c, src, width, n, src->nb[1], offset * 4);
  };
  auto *qkv = part(qkvz, 6144, 0);
  auto *z =
      ggml_reshape_3d(c, ggml_cont(c, part(qkvz, 2048, 6144)), 128, 16, n);
  auto *joined = ggml_concat(c, b.conv, ggml_transpose(c, qkv), 0);
  auto *tail = ggml_view_2d(c, joined, 3, 6144, joined->nb[1], size_t(n) * 4);
  ggml_build_forward_expand(t->graph, ggml_cpy(c, tail, b.conv));
  auto *mixed = ggml_silu(c, ggml_ssm_conv(c, joined, kernel));
  auto head = [&](int i) {
    return ggml_view_3d(c, mixed, 128, 16, n, 128 * 4, mixed->nb[1],
                        size_t(i) * 2048 * 4);
  };
  auto unit = [&](T *x) {
    return ggml_scale(c, ggml_rms_norm(c, x, 1e-6f / 128),
                      1.f / std::sqrt(128.f));
  };
  auto *beta = ggml_reshape_3d(c, ggml_sigmoid(c, part(ba, 16, 0)), 1, 16, n);
  auto *g =
      ggml_mul(c, ggml_softplus(c, ggml_add(c, part(ba, 16, 16), bias)), decay);
  auto *scan =
      ggml_gated_delta_net(c, unit(head(0)), unit(head(1)), head(2),
                           ggml_reshape_3d(c, g, 1, 16, n), beta, b.state, 1);
  auto *next = ggml_view_1d(c, scan, 128 * 128 * 16, size_t(n) * 2048 * 4);
  // ggml can write the final state straight into a contiguous cache row.
  auto *state_row = ggml_view_1d(c, b.state, ggml_nelements(b.state), 0);
  ggml_build_forward_expand(t->graph, ggml_cpy(c, next, state_row));
  auto *out =
      ggml_reshape_3d(c, ggml_view_1d(c, scan, n * 2048, 0), 128, 16, n);
  return ggml_reshape_2d(
      c, ggml_mul(c, dit_norm(c, out, norm, 1e-6f), ggml_silu(c, z)), 2048, n);
}
