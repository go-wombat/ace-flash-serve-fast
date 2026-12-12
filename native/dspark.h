#pragma once

// ACE's five-layer music drafter. An anchor and the mask slots attend
// to the same committed target features and to the anchor itself.
struct DSpark {
  struct Layer {
    T *in, *post, *q, *k, *v, *o, *qn, *kn, *gate, *up, *down, *keys, *values;
  };
  std::array<Layer, 5> layers{};
  WeightCtx weights{};
  ggml_context *cache{}, *ctx{};
  ggml_backend_buffer_t storage{};
  ggml_backend_sched_t sched{};
  ggml_cgraph *graph{};
  T *table{}, *fc{}, *hidden_norm{}, *norm{}, *w1{}, *w2{};
  T *ids{}, *positions{}, *mask{}, *choices{};
  int bucket{}, width{}, capacity{};
  std::vector<ggml_fp16_t> visible;

  ~DSpark() {
    if (sched) ggml_backend_sched_free(sched);
    if (ctx) ggml_free(ctx);
    if (storage) ggml_backend_buffer_free(storage);
    if (cache) ggml_free(cache);
    wctx_free(&weights);
  }

  bool load(const char *path, BackendPair &bp, int context) {
    GGUFModel file{};
    if (!gf_load(&file, path)) return false;
    capacity = context;
    wctx_init(&weights, 64);
    bool valid = true;
    auto read = [&](const std::string &name, int cols, int rows = 1) {
      auto *x = gf_try_load_tensor(&weights, file, name + ".weight");
      if (!x || x->ne[0] != cols || x->ne[1] != rows || !ggml_is_matrix(x) ||
          x->type != (rows == 1 ? GGML_TYPE_F32 : GGML_TYPE_Q8_0))
        valid = false;
      return x;
    };
    table = read("embed_tokens", 2048, 32768);
    fc = read("fc", 10240, 2048);
    hidden_norm = read("hidden_norm", 2048);
    norm = read("norm", 2048);
    w1 = read("markov_head.markov_w1", 256, 32768);
    w2 = read("markov_head.markov_w2", 256, 32768);
    cache = ggml_init({ggml_tensor_overhead() * 12 + 1024, nullptr, true});
    int index = 0;
    for (auto &l : layers) {
      const auto p = "layers." + std::to_string(index++) + ".";
      l.in = read(p + "input_layernorm", 2048);
      l.post = read(p + "post_attention_layernorm", 2048);
      l.q = read(p + "self_attn.q_proj", 2048, 2048);
      l.k = read(p + "self_attn.k_proj", 2048, 512);
      l.v = read(p + "self_attn.v_proj", 2048, 512);
      l.o = read(p + "self_attn.o_proj", 2048, 2048);
      l.qn = read(p + "self_attn.q_norm", 256);
      l.kn = read(p + "self_attn.k_norm", 256);
      l.gate = read(p + "mlp.gate_proj", 2048, 6144);
      l.up = read(p + "mlp.up_proj", 2048, 6144);
      l.down = read(p + "mlp.down_proj", 6144, 2048);
      l.keys = ggml_new_tensor_2d(cache, GGML_TYPE_F16, 512, context);
      l.values = ggml_new_tensor_2d(cache, GGML_TYPE_F16, 512, context);
    }
    valid = valid && wctx_alloc(&weights, bp.backend);
    gf_close(&file);
    if (!valid) return false;
    storage = ggml_backend_alloc_ctx_tensors(cache, bp.backend);
    if (!storage) return false;
    ggml_backend_buffer_clear(storage, 0);
    sched = backend_sched_new(bp, 1024);
    return sched != nullptr;
  }

  static T *rotate(ggml_context *c, T *x, T *gain, T *pos) {
    auto *heads = ggml_reshape_3d(c, x, 256, x->ne[0] / 256, x->ne[1]);
    return ggml_rope_ext(c, dit_norm(c, heads, gain, 1.e-6f), pos, nullptr,
                         256, GGML_ROPE_TYPE_NEOX, 0, 1.e7f, 1, 0, 1, 0, 0);
  }

  // Append inside the target graph. KV rows beyond the committed prefix
  // are masked out and overwritten on the next round.
  void append(ggml_context *c, ggml_cgraph *g, const std::array<T *, 5> &taps,
              T *pos, T *indices) {
    T *x = taps[0];
    for (int i = 1; i < 5; ++i) x = ggml_concat(c, x, taps[i], 0);
    x = dit_norm(c, ggml_mul_mat(c, fc, x), hidden_norm, 1.e-6f);
    for (const auto &l : layers) {
      auto *h = dit_norm(c, x, l.in, 1.e-6f);
      auto *k = rotate(c, ggml_mul_mat(c, l.k, h), l.kn, pos);
      k = ggml_reshape_2d(c, k, 512, x->ne[1]);
      ggml_build_forward_expand(g, ggml_set_rows(c, l.keys, k, indices));
      ggml_build_forward_expand(g, ggml_set_rows(c, l.values, ggml_mul_mat(c, l.v, h), indices));
    }
  }

  bool build(int length, int slots) {
    ggml_backend_sched_reset(sched);
    if (ctx) ggml_free(ctx);
    ctx = ggml_init({ggml_tensor_overhead() * 1024 + ggml_graph_overhead_custom(1024, false) + 4096,
                     nullptr, true});
    auto *c = ctx;
    graph = ggml_new_graph_custom(c, 1024, false);
    ids = ggml_new_tensor_1d(c, GGML_TYPE_I32, slots);
    positions = ggml_new_tensor_1d(c, GGML_TYPE_I32, slots);
    mask = ggml_new_tensor_2d(c, GGML_TYPE_F16, length, slots);
    for (auto *input : {ids, positions, mask}) ggml_set_input(input);
    auto *anchor = ggml_view_1d(c, positions, 1, 0);
    auto *x = dit_norm(c, ggml_get_rows(c, table, ids), hidden_norm, 1.e-6f);
    for (const auto &l : layers) {
      auto *h = dit_norm(c, x, l.in, 1.e-6f);
      auto *q = rotate(c, ggml_mul_mat(c, l.q, h), l.qn, positions);
      auto *first = ggml_view_1d(c, h, 2048, 0);
      auto *k = rotate(c, ggml_mul_mat(c, l.k, first), l.kn, anchor);
      auto kv = [&](T *bank, T *row) {
        auto *updated = ggml_set_rows(c, bank, ggml_reshape_1d(c, row, 512), anchor);
        auto *view = ggml_view_3d(c, updated, 256, 2, length, 512, 1024, 0);
        return ggml_permute(c, view, 0, 2, 1, 3);
      };
      auto *a = dit_sdpa(c, ggml_permute(c, q, 0, 2, 1, 3), kv(l.keys, k),
                         kv(l.values, ggml_mul_mat(c, l.v, first)), mask);
      x = ggml_add(c, x, ggml_mul_mat(c, l.o, ggml_reshape_2d(c, a, 2048, slots)));
      h = dit_norm(c, x, l.post, 1.e-6f);
      auto *ff = ggml_swiglu_split(c, ggml_mul_mat(c, l.gate, h), ggml_mul_mat(c, l.up, h));
      x = ggml_add(c, x, ggml_mul_mat(c, l.down, ff));
    }
    auto *scores = ggml_mul_mat(c, table, dit_norm(c, x, norm, 1.e-6f));
    auto *previous = ggml_view_1d(c, ids, 1, 0);
    choices = nullptr;
    for (int i = 0; i < slots; ++i) {
      auto *bias = ggml_mul_mat(c, w2, ggml_get_rows(c, w1, previous));
      auto *row = ggml_view_1d(c, scores, 32768, i * scores->nb[1]);
      previous = ggml_argmax(c, ggml_add(c, row, bias));
      choices = choices ? ggml_concat(c, choices, previous, 0) : previous;
    }
    ggml_set_output(choices);
    ggml_build_forward_expand(graph, choices);
    if (!ggml_backend_sched_alloc_graph(sched, graph)) return false;
    bucket = length;
    width = slots;
    return true;
  }

  bool propose(int past, int token, int slots, int32_t *out) {
    if (slots < 1 || slots > 2 || past < 0 || past + slots >= capacity ||
        token < 0 || token >= 32768) return false;
    int length = (past / 256 + 1) * 256;
    if ((length != bucket || slots != width) && !build(length, slots)) return false;
    // The mask token is row zero in the compact music vocabulary.
    const int32_t tokens[] = {token, 0}, pos[] = {past, past + 1};
    visible.assign(slots * bucket, 0xfc00);
    for (int i = 0; i < slots; ++i)
      std::fill_n(visible.begin() + i * bucket, past + 1, 0);
    ggml_backend_tensor_set(ids, tokens, 0, slots * 4);
    ggml_backend_tensor_set(positions, pos, 0, slots * 4);
    ggml_backend_tensor_set(mask, visible.data(), 0, visible.size() * 2);
    if (ggml_backend_sched_graph_compute(sched, graph) != GGML_STATUS_SUCCESS) return false;
    ggml_backend_tensor_get(choices, out, 0, slots * 4);
    return true;
  }
};
