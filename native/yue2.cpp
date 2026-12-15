// ACE and YuE2 define different types with identical names (BackendPair,
// GGUFModel, BPE, ...). Isolate the header implementations, share GGML.
#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "gguf.h"
#include "yyjson.h"
#include <algorithm>
#include <array>
#include <cassert>
#include <chrono>
#include <climits>
#include <cmath>
#include <cstdarg>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dirent.h>
#include <fcntl.h>
#include <map>
#include <memory>
#include <numeric>
#include <optional>
#include <random>
#include <string>
#include <sys/mman.h>
#include <sys/stat.h>
#include <thread>
#include <tuple>
#include <unistd.h>
#include <unordered_map>
#include <vector>

namespace yue {
// YuE2 views a short prefix of a head-major KV cache. The pinned CUDA
// FlashAttention decode path misreads those strided heads on SM120.
// Materialize just the live window. NAR's dense K/V pass through unchanged.
static ggml_tensor *attention(ggml_context *ctx, ggml_tensor *q, ggml_tensor *k,
                              ggml_tensor *v, ggml_tensor *mask, float scale,
                              float bias, float softcap) {
    if (!ggml_is_contiguous(k)) k = ggml_cont(ctx, k);
    if (!ggml_is_contiguous(v)) v = ggml_cont(ctx, v);
    return ggml_flash_attn_ext(ctx, q, k, v, mask, scale, bias, softcap);
}

#define ggml_flash_attn_ext attention
#include "model-store.cpp"
#include "request.cpp"
#include "pipeline.h"
#undef ggml_flash_attn_ext

struct Session {
    Yue2Pipeline pipe{};
    Session() { pipe.store = store_create(EVICT_STRICT); }
    ~Session() {
        pipeline_free(&pipe);
        if (pipe.store) store_free(pipe.store);
    }
};
} // namespace yue

// The owner keeps the planar float audio and ABC alive until Rust finishes
// streaming to its normal WAV / PCM sink. No native file IO or mastering.
struct YueOutput {
    yue::Yue2Song *owner;
    const float *pcm;
    const char *score;
    int frames;
    int truncated;
};

extern "C" void ace_yue_free(yue::Yue2Song *song) { delete song; }

extern "C" bool ace_yue_render(const char *model, const char *vae, const char *style,
                               const char *lyrics, const char *abc, int64_t seed,
                               int limit, int steps, YueOutput *out,
                               char *error, size_t capacity) noexcept {
    using namespace yue;
    auto fail = [&](const char *why) {
        snprintf(error, capacity, "%s", why);
        return false;
    };
    try {
#ifdef ACE_REQUIRE_CUDA
        if (!backend_set_device("CUDA0")) return fail("YuE2 requires a CUDA device");
#endif
        Yue2Request r;
        request_init(&r);
        r.style = style;
        r.lyrics = lyrics;
        r.abc = abc;
        r.lm_seed = r.seed = seed;
        r.duration = static_cast<float>(limit);
        r.steps = steps;

        // Reserve both semantic and acoustic rows and the full planning
        // budget. Byte length bounds the size of the byte-pair prompt.
        const auto text = yue2_request_text(YUE2_COT_FULL, r.style, r.lyrics);
        const size_t plan = r.abc.empty() ? r.abc_sampling.max_tokens : r.abc.size();
        const size_t rows = text.size() + plan + 2 * YUE2_FRAME_RATE * limit + 8;
        Yue2PipelineParams params;
        params.max_seq = static_cast<int>(std::min<size_t>(YUE2_CONTEXT, GGML_PAD(rows, 256)));
        Session session;
        if (!session.pipe.store || !pipeline_configure(&session.pipe, model, vae, params))
            return fail("cannot configure YuE2 backbone and tokenizer");

        std::vector<Yue2Song> songs;
        std::string message;
        if (!pipeline_generate(&session.pipe, r, &songs, &message))
            return fail(message.empty() ? "YuE2 synthesis failed" : message.c_str());
        if (songs.size() != 1 || songs[0].T_audio <= 0 ||
            songs[0].audio.size() < 2ULL * songs[0].T_audio)
            return fail("YuE2 returned invalid stereo audio");

        auto *song = new Yue2Song(std::move(songs.front()));
        *out = {song, song->audio.data(), song->score.c_str(), song->T_audio, song->truncated};
        return true;
    } catch (const std::exception &e) {
        return fail(e.what());
    } catch (...) {
        return fail("unexpected YuE2 error");
    }
}
