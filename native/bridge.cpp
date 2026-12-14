// Fixed-shape boundary to ACE's ggml graphs. Rust owns scheduling and all
// output buffers.
#include "audio-decoder.h"
#include "dit-generate.h"
#ifdef ACE_REQUIRE_CUDA
#include "ram-weights.h"
#include <cuda_runtime_api.h>
#endif
#include <algorithm>
#include <memory>

#ifdef ACE_REQUIRE_CUDA
void ace_snake_conv(ggml_tensor *, int, int, void *) {
  GGML_ABORT("Fused decoder convolution requires CUDA");
}
#endif

struct Audio {
  Dit dit{};
  DitCondition condition{};
  AudioDecoder codec{};
#ifdef ACE_REQUIRE_CUDA
  WeightCtx parked{};
  RamWeights ram, decoder_ram;
  int spectrum_front{};
  ~Audio() { wctx_free(&parked); }
#endif
};

#ifdef ACE_REQUIRE_CUDA
extern "C" void ace_cuda_blocking_wait() {
  unsigned flags = 0;
  auto status = cudaGetDeviceFlags(&flags);
  if (status == cudaSuccess && (flags & cudaDeviceScheduleMask) == cudaDeviceScheduleAuto)
    status = cudaSetDeviceFlags(flags | cudaDeviceScheduleBlockingSync);
  if (status != cudaSuccess)
    fprintf(stderr, "Could not configure CUDA wait policy: %s\n", cudaGetErrorString(status));
}
#endif

// The GGUF stays mapped for sparse embedding rows and future batch jobs. Once a
// tower has been copied to CUDA, Linux can drop its clean pages from this process.
static void release_host_pages(const GGUFModel &file) {
#if defined(ACE_REQUIRE_CUDA) && defined(__linux__)
  (void)madvise(file.mapping, file.file_size, MADV_DONTNEED);
#else
  (void)file;
#endif
}

extern "C" Audio *ace_open(const char *dit_path, const char *decoder_path,
                           const char *refiner, int ram_layers, bool offload_decoder) {
  auto a = std::make_unique<Audio>();
#ifdef ACE_REQUIRE_CUDA
  if (ram_layers)
    wctx_init(&a->parked, 1400);
  dit_load(&a->dit, dit_path, refiner, &a->parked, ram_layers);
  if (ram_layers && !a->ram.stage(a->parked)) {
    dit_free(&a->dit);
    return nullptr;
  }
  release_host_pages(a->dit.file);
  audio_decoder_load(&a->codec, decoder_path, offload_decoder ? &a->decoder_ram : nullptr);
#else
  dit_load(&a->dit, dit_path, refiner);
  audio_decoder_load(&a->codec, decoder_path);
#endif
  auto &c = a->codec;
  if (c.chunk != 128 || c.overlap != 32 || c.samples_per_latent != 1920 ||
      c.latent_channels != 128 || c.istft.fft_size != 4096 ||
      c.istft.hop != 480) {
    dit_free(&a->dit);
    audio_decoder_free(&c);
    return nullptr;
  }
  return a.release();
}
extern "C" void ace_close(Audio *a) {
  audio_decoder_free(&a->codec);
  dit_free(&a->dit);
  delete a;
}
#ifdef ACE_REQUIRE_CUDA
extern "C" void ace_decoder_window_done(Audio *a) {
  auto &codec = a->codec;
  release_render_graph(codec.graph_ctx, codec.sched, codec.backends, 4096);
  codec.graph_frames = 0;
  a->decoder_ram.release(codec.weights);
}

extern "C" void ace_backbone_done(Audio *a) {
  auto &dit = a->dit;
  release_render_graph(dit.graph_ctx, dit.sched, dit.backends, 8192);
  dit.graph_audio = -1;
  a->ram.release(a->parked);
}

static bool encode_transient(Dit &m, DitTower &tower, const char *name,
                             const ggml_fp16_t *table, const int32_t *ids,
                             int count, std::vector<float> &result) {
  WeightCtx weights{};
  wctx_init(&weights, gguf_get_n_tensors(m.file.gguf));
  dit_load_tower(&m, &tower, name, &weights);
  const bool loaded = wctx_alloc(&weights, m.backends.backend);
  if (loaded) {
    result = dit_encode_text(&m, tower, table, ids, count);
  }
  // The backbone uses the hidden width and the encoded rows, never the text weights.
  tower.layers.clear();
  tower.norm = nullptr;
  wctx_free(&weights);
  release_host_pages(m.file);
  return loaded;
}
#endif

extern "C" bool ace_condition(Audio *a, const int32_t *p, int pn,
                              const int32_t *l, int ln) {
  auto &m = a->dit;
#ifdef ACE_REQUIRE_CUDA
  ace_decoder_window_done(a);
  ace_backbone_done(a);
  // Zero-length input reuses the rows from the last successful condition.
  // Commit both changes only after every requested tower has succeeded.
  std::vector<float> prompt, lyric;
  if (pn && !encode_transient(m, m.prompt, "prompt", m.prompt_embed, p, pn, prompt))
    return false;
  if (ln && !encode_transient(m, m.lyric, "lyric", m.lyric_embed, l, ln, lyric))
    return false;
  if (pn)
    a->condition.prompt = std::move(prompt);
  if (ln)
    a->condition.lyric = std::move(lyric);
#else
  if (pn)
    a->condition.prompt = dit_encode_text(&m, m.prompt, m.prompt_embed, p, pn);
  if (ln)
    a->condition.lyric = dit_encode_text(&m, m.lyric, m.lyric_embed, l, ln);
#endif
  return true;
}
extern "C" float ace_window(Audio *a, const int32_t *ids, int n, uint64_t seed,
                            float *noise, bool whole) {
  if (n <= 0 || n > (whole ? 15000 : 768))
    return NAN;
  auto &c = a->condition;
  auto &m = a->dit;
#ifdef ACE_REQUIRE_CUDA
  if (!a->ram.load(a->parked, m.backends.backend))
    return NAN;
#endif
  // Match ACE's full-context recipe. For an odd length, repeat the last
  // code but mask the extra frame and keep its latent at silence.
  c.frames = n + (whole && n % 2);
  c.codes.assign(ids, ids + n);
  c.codes.resize(c.frames, ids[n - 1]);
  c.mask.assign(c.frames, 1);
  if (c.frames > n)
    c.mask[n] = 0;
  c.marks.resize(c.frames);
  c.source.resize(size_t(c.frames) * 128);
  for (int i = 0; i < c.frames; ++i) {
    c.marks[i] = i % 5 == 0 ? std::min(i / 5 + 1, m.time_marks - 1) : 0;
    std::copy_n(m.silence + size_t(i % m.silence_rows) * 128, 128,
                c.source.data() + size_t(i) * 128);
  }
  auto seeded = dit_seeded_noise(whole ? n : 768, seed);
  std::copy_n(seeded.data(), size_t(n) * 128, noise);
  if (c.frames > n)
    std::copy_n(c.source.data() + n * 128, 128, noise + n * 128);
  return m.shift;
}
extern "C" void ace_velocity(Audio *a, const float *x, float t, float *v) {
  dit_velocity(&a->dit, a->condition, x, t, v);
}
extern "C" int ace_spectrum(Audio *a, const float *latent, int frames, int front, int back,
                            float *left, float *right, size_t capacity) {
  auto &m = a->codec;
  int keep = frames;
#ifdef ACE_REQUIRE_CUDA
  if (!a->decoder_ram.load(m.weights, m.backends.backend))
    return 0;
  // The smallest remaining 3x3 convolution has 16 thread blocks per
  // latent row. Keep ggml's single-partition FP32 reduction on this GPU.
  const int trim = front + back;
  if (trim > 0 && frames == 128 && trim <= 96 && ace_sm120()) {
    int id, sms;
    if (cudaGetDevice(&id) == cudaSuccess &&
        cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, id) == cudaSuccess &&
        (frames - trim) * 16 >= 8 * sms)
      keep -= trim;
  }
  if (keep == frames) front = 0;
  if (m.graph_frames != frames || m.left->ne[1] != 4 * keep || a->spectrum_front != front) {
    audio_decoder_build(&m, frames, front, frames - keep);
    a->spectrum_front = front;
  }
#else
  (void)front;
  (void)back;
  if (m.graph_frames != frames)
    audio_decoder_build(&m, frames);
#endif
  const size_t count = size_t(keep) * 4 * 4096;
  if (count > capacity || ggml_nelements(m.left) != int64_t(count) ||
      ggml_nelements(m.right) != int64_t(count))
    return 0;
  ggml_backend_tensor_set(m.input, latent, 0,
                          size_t(frames) * 128 * sizeof(float));
  if (ggml_backend_sched_graph_compute(m.sched, m.graph) != GGML_STATUS_SUCCESS)
    return 0;
  ggml_backend_tensor_get(m.left, left, 0, count * sizeof(float));
  ggml_backend_tensor_get(m.right, right, 0, count * sizeof(float));
  return keep;
}
