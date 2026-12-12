// Device storage and fused attention primitives for the Rust-owned Flash LM
// graph.
#include "dit.h"
#ifdef ACE_REQUIRE_CUDA
#include "ace-device.h"
#include "ace-qwen.h"
#include "ram-weights.h"
#endif
#include <array>
#include <cstring>
#include <memory>

using T = ggml_tensor;
#include "dspark.h"
struct Bank {
  T *k{}, *v{}, *conv{}, *state{};
  T *snapshots{}, *joined{};
};
struct Target {
  GGUFModel file{};
  BackendPair bp{};
  WeightCtx weights{};
#ifdef ACE_REQUIRE_CUDA
  RamWeights ram;
  bool group_projections{};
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
  bool verify{};
  std::unique_ptr<DSpark> draft;
  std::array<T *, 5> taps{};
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
    draft.reset();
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
  t->group_projections = ace_sm120();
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
extern "C" bool ace_enable_dspark(Target *t, const char *path, int context) {
  auto d = std::make_unique<DSpark>();
  if (!t->bp.has_gpu || !d->load(path, t->bp, context)) return false;
  t->draft = std::move(d);
  return true;
}
extern "C" void ace_disable_dspark(Target *t) {
#ifdef ACE_REQUIRE_CUDA
  // The graph references draft weights. Keep the committed target banks
  // and vocabulary so serial decode can resume without replaying the prefix.
  release_render_graph(t->ctx, t->sched, t->bp, 8192);
  t->graph = nullptr;
  t->verify = false;
  t->draft.reset();
#endif
}
extern "C" bool ace_propose(Target *t, int past, int token, int n, int32_t *out) {
  return t->draft && t->draft->propose(past, token, n, out);
}
extern "C" void ace_tap(Target *t, int slot, T *hidden) {
  t->taps[slot] = hidden;
}
extern "C" bool ace_commit(Target *t, int used) {
#ifdef ACE_REQUIRE_CUDA
  if (!t->verify || used < 1 || used > t->n) return false;
  AceCommit data{};
  int layers = 0;
  for (auto &b : t->banks) {
    if (!b.state) continue;
    // ggml numbers the newest snapshot zero. History is [3 + n, 6144].
    auto offset = 2048 * t->n + (t->n - used) * ggml_nelements(b.state);
    data.rows[layers++] = {static_cast<float *>(b.snapshots->data) + offset,
                           static_cast<float *>(b.joined->data) + used,
                           static_cast<float *>(b.state->data),
                           static_cast<float *>(b.conv->data)};
  }
  return ace_commit_cuda(&data, layers, 3 + t->n);
#else
  return false;
#endif
}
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
                                         int table_first, int count, bool verify) {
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
  t->verify = verify;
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
extern "C" T *ace_loop_projection(Target *t, T *w, T *x) {
  auto *c = t->ctx;
  if (!t->verify) return ggml_mul_mat(c, w, x);
  T *all = nullptr;
  for (int i = 0; i < t->n; ++i) {
    auto *row = ggml_mul_mat(c, w, ggml_view_1d(c, x, 2048, i * x->nb[1]));
    all = all ? ggml_concat(c, all, row, 1) : row;
  }
  return all;
}
extern "C" T *ace_head(Target *t, T *hidden, int first, int count) {
  auto *c = t->ctx;
  auto *table = t->table;
  auto *rows = ggml_view_2d(c, table, 2048, count, table->nb[1],
                            size_t(first - t->table_first) * table->nb[1]);
  if (t->verify) return ggml_mul_mat(c, rows, hidden);
  return ggml_mul_mat(
      c, rows, ggml_view_1d(c, hidden, 2048, (t->n - 1) * hidden->nb[1]));
}
extern "C" bool ace_graph_finish(Target *t, T *logits, int keep) {
  t->selected = ggml_top_k(t->ctx, logits, keep);
  auto *scores = ggml_reshape_3d(t->ctx, logits, 1, logits->ne[0], logits->ne[1]);
  t->logits = ggml_get_rows(t->ctx, scores, t->selected);
  ggml_set_output(t->selected);
  ggml_set_output(t->logits);
  ggml_build_forward_expand(t->graph, t->logits);
  if (t->draft)
    t->draft->append(t->ctx, t->graph, t->taps, t->pos, t->indices);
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
#ifdef ACE_REQUIRE_CUDA
// Fold independent one-token GEMVs before the graph is scheduled. Both
// mixers reuse a Q8_1 row, with the original GGUF matrices left in place.
static void project_mixer(Target *t, T *&a, T *&b, T **v = nullptr) {
  if (!t->group_projections || t->n != 1 || a->op != GGML_OP_MUL_MAT)
    return;
  T *x = a->src[1];
  if (!ace_qwen::packed_source(x))
    return;
  auto fits = [x](T *mul, int rows, bool allow_q6) {
    if (mul->op != GGML_OP_MUL_MAT || mul->src[1] != x) return false;
    T *w = mul->src[0];
    return (w->type == GGML_TYPE_Q4_K || (allow_q6 && w->type == GGML_TYPE_Q6_K)) &&
           ggml_is_matrix(w) && ggml_is_contiguous(w) &&
           w->ne[0] == ace_qwen::hidden && w->ne[1] == rows;
  };
  const int na = v ? 4096 : 8192, nb = v ? 512 : 32;
  if (!fits(a, na, !v) || !fits(b, nb, false) || (v && !fits(*v, 512, true)))
    return;
  T *args[] = {x->view_src, a->src[0], b->src[0], v ? (*v)->src[0] : nullptr};
  auto *out = ggml_custom_4d(t->ctx, GGML_TYPE_F32, na + nb + (v ? 512 : 0), 1, 1, 1,
                             args, v ? 4 : 3, ace_qwen::project, 1, nullptr);
  a = ggml_view_1d(t->ctx, out, na, 0);
  b = ggml_view_1d(t->ctx, out, nb, na * sizeof(float));
  if (v) *v = ggml_view_1d(t->ctx, out, 512, (na + nb) * sizeof(float));
}
#endif

extern "C" T *ace_attention(Target *t, int layer, T *qg, T *k, T *v, T *qw,
                            T *kw) {
#ifdef ACE_REQUIRE_CUDA
  project_mixer(t, qg, k, &v);
#endif
  auto *c = t->ctx;
  const int n = t->n;
  qg = ggml_reshape_3d(c, qg, 512, 8, n);
  auto half = [&](size_t offset) {
    return ggml_cont(
        c, ggml_view_3d(c, qg, 256, 8, n, qg->nb[1], qg->nb[2], offset));
  };
  auto rope = [&](T *x, T *w, T *pos) {
    return ggml_rope_ext(c, dit_norm(c, x, w, 1e-6f), pos, nullptr, 64,
                         GGML_ROPE_TYPE_NEOX, 0, 1e7f, 1, 0, 1, 0, 0);
  };
  auto *q = ggml_permute(c, rope(half(0), qw, t->pos), 0, 2, 1, 3);
  auto *gate = ggml_reshape_2d(c, half(256 * 4), 2048, n);
  if (t->verify) {
    // Fused RMSNorm + NeoX uses a different reduction for multiple
    // positions. Keep the 256-thread decode reduction for each key.
    T *all = nullptr;
    for (int i = 0; i < n; ++i) {
      auto *pos = ggml_view_1d(c, t->pos, 1, i * sizeof(int32_t));
      ggml_build_forward_expand(t->graph, pos);
      auto *row = ggml_view_2d(c, k, 256, 2, 256 * sizeof(float), i * k->nb[1]);
      auto *rotated = rope(row, kw, pos);
      all = all ? ggml_concat(c, all, rotated, 2) : rotated;
    }
    k = all;
  } else {
    k = rope(ggml_reshape_3d(c, k, 256, 2, n), kw, t->pos);
  }
  auto cached = [&](T *bank, T *x) {
    auto *updated =
        ggml_set_rows(c, bank, ggml_reshape_2d(c, x, 512, n), t->indices);
    auto *kv = ggml_view_3d(c, updated, 256, 2, t->bucket, 256 * 2, 512 * 2, 0);
    return ggml_permute(c, kv, 0, 2, 1, 3);
  };
  auto &b = t->banks[layer];
  auto *keys = cached(b.k, k), *values = cached(b.v, v);
  T *attn = nullptr;
  if (t->verify) {
    // Match the one-query attention kernel and its reduction order.
    for (int i = 0; i < n; ++i) {
      auto *qi = ggml_view_3d(c, q, 256, 1, 8, q->nb[1], q->nb[2], i * q->nb[1]);
      auto *mask = ggml_view_1d(c, t->mask, t->bucket, i * t->mask->nb[1]);
      auto *row = ggml_reshape_2d(c, dit_sdpa(c, qi, keys, values, mask), 2048, 1);
      attn = attn ? ggml_concat(c, attn, row, 1) : row;
    }
  } else {
    attn = dit_sdpa(c, q, keys, values, t->mask);
  }
  return ggml_mul(c, ggml_reshape_2d(c, attn, 2048, n), ggml_sigmoid(c, gate));
}
static T *delta_scan(Target *t, Bank &b, T *q, T *k, T *v, T *g, T *beta) {
  auto *c = t->ctx;
  auto *scan = ggml_gated_delta_net(c, q, k, v, g, beta, b.state, t->verify ? t->n : 1);
  const int count = t->n * 2048;
  if (t->verify) {
    b.snapshots = scan;
    ggml_set_output(scan);
    return ggml_reshape_3d(c, ggml_view_1d(c, scan, count, 0), 128, 16, t->n);
  }
  auto *next = ggml_view_1d(c, scan, ggml_nelements(b.state), count * sizeof(float));
  // Keep the copy adjacent so ggml writes the final state straight to cache.
  auto *state_row = ggml_view_1d(c, b.state, ggml_nelements(b.state), 0);
  ggml_build_forward_expand(t->graph, ggml_cpy(c, next, state_row));
  return ggml_reshape_3d(c, ggml_view_1d(c, scan, count, 0), 128, 16, t->n);
}

#ifdef ACE_REQUIRE_CUDA
static T *packed_norm(ggml_context *c, T *x, T *w, T *extra = nullptr, T **skip = nullptr) {
  using namespace ace_qwen;
  T *args[] = {x, w, extra};
  auto *out = ggml_custom_4d(c, GGML_TYPE_F32, skip ? with_residual : normalized,
                             1, 1, 1, args, extra ? 3 : 2, normalize, 1, nullptr);
  if (skip)
    *skip = ggml_view_1d(c, out, hidden, normalized * sizeof(float));
  return ggml_view_1d(c, out, hidden, 0);
}
#endif

extern "C" T *ace_target_norm(ggml_context *c, T **skip, T *w) {
  auto *x = *skip;
#ifdef ACE_REQUIRE_CUDA
  if (ggml_is_vector(x) && x->ne[0] == ace_qwen::hidden &&
      x->type == GGML_TYPE_F32 && ggml_is_contiguous(x) &&
      w->type == GGML_TYPE_F32 && ggml_is_contiguous(w) &&
      ggml_are_same_shape(x, w)) {
    // Replace the pending add before either of its two consumers enters
    // the graph. The next residual reads the raw sum, never the RMS output.
    auto dense = [x](T *v) {
      return v->type == GGML_TYPE_F32 && ggml_is_contiguous(v) &&
             ggml_are_same_shape(x, v) && v->view_offs % 16 == 0;
    };
    if (x->op == GGML_OP_ADD && dense(x->src[0]) && dense(x->src[1]))
      return packed_norm(c, x->src[0], w, x->src[1], skip);
    return packed_norm(c, x, w);
  }
#endif
  return dit_norm(c, x, w, 1e-6f);
}

#ifdef ACE_REQUIRE_CUDA
static T *delta_token(Target *t, Bank &b, T *qkvz, T *ba, T *kernel,
                      T *bias, T *decay, T *norm) {
  using namespace ace_qwen;
  auto *c = t->ctx;
  auto dense = [](T *x, int rows, int cols = 1) {
    return x->type == GGML_TYPE_F32 && ggml_is_contiguous(x) &&
           x->ne[0] == rows && x->ne[1] == cols && ggml_is_matrix(x);
  };
  if (!dense(qkvz, 4 * hidden) || !dense(ba, 2 * heads) ||
      !dense(kernel, 4, gate) || !dense(bias, heads) ||
      !dense(decay, heads) || !dense(norm, width))
    return nullptr;

  T *inputs[] = {qkvz, ba, kernel, bias, decay, b.conv};
  auto *packed = ggml_custom_4d(c, GGML_TYPE_F32, elements, 1, 1, 1,
                                inputs, 6, prepare, 1, nullptr);
  auto view = [&](int offset, int rows, int cols) {
    return ggml_view_2d(c, packed, rows, cols, rows * sizeof(float),
                        offset * sizeof(float));
  };
  auto *tail = view(history, 3, gate);
  ggml_build_forward_expand(t->graph, ggml_cpy(c, tail, b.conv));
  auto *scan = delta_scan(t, b, view(0, width, heads), view(hidden, width, heads),
                          view(2 * hidden, width, heads), view(gate, 1, heads),
                          view(beta, 1, heads));
  auto *z = ggml_view_1d(c, qkvz, hidden, gate * sizeof(float));
  return packed_norm(c, scan, norm, z);
}
#endif

extern "C" T *ace_recurrent(Target *t, int layer, T *qkvz, T *ba, T *kernel,
                            T *bias, T *decay, T *norm) {
  auto *c = t->ctx;
  const int n = t->n;
  auto &b = t->banks[layer];
#ifdef ACE_REQUIRE_CUDA
  if (n == 1) {
    project_mixer(t, qkvz, ba);
    if (auto *step = delta_token(t, b, qkvz, ba, kernel, bias, decay, norm))
      return step;
  }
#endif
  auto part = [&](T *src, int width, int offset) {
    return ggml_view_2d(c, src, width, n, src->nb[1], offset * 4);
  };
  auto *qkv = part(qkvz, 6144, 0);
  auto *z =
      ggml_reshape_3d(c, ggml_cont(c, part(qkvz, 2048, 6144)), 128, 16, n);
  auto *joined = ggml_concat(c, b.conv, ggml_transpose(c, qkv), 0);
  if (t->verify) {
    b.joined = joined;
    ggml_set_output(joined);
  } else {
    auto *tail = ggml_view_2d(c, joined, 3, 6144, joined->nb[1], size_t(n) * 4);
    ggml_build_forward_expand(t->graph, ggml_cpy(c, tail, b.conv));
  }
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
  auto *out = delta_scan(t, b, unit(head(0)), unit(head(1)), head(2),
                         ggml_reshape_3d(c, g, 1, 16, n), beta);
  return ggml_reshape_2d(
      c, ggml_mul(c, dit_norm(c, out, norm, 1e-6f), ggml_silu(c, z)), 2048, n);
}
