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
#include <future>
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
// AR and NAR tensors alternate in the GGUF. While the LM is decoding,
// ask Linux to read the next stage into reclaimable file cache. The task
// owns only offsets and a path. No mapping or GPU allocation stays alive.
static std::future<void> prefetch_nar(const gguf_context *gguf, const char *path) {
#ifdef __linux__
    std::vector<std::pair<size_t, size_t>> spans;
    for (int64_t i = 0; i < gguf_get_n_tensors(gguf); ++i) {
        if (strstr(gguf_get_tensor_name(gguf, i), ".nar_"))
            spans.emplace_back(gguf_get_data_offset(gguf) + gguf_get_tensor_offset(gguf, i),
                               gguf_get_tensor_size(gguf, i));
    }
    return std::async([file = std::string(path), spans = std::move(spans)] {
        int fd = open(file.c_str(), O_RDONLY | O_CLOEXEC);
        if (fd < 0) return;
        constexpr size_t chunk = 1 << 20;
        for (auto [offset, size] : spans)
            for (size_t i = 0; i < size; i += chunk)
                (void)posix_fadvise(fd, offset + i, std::min(chunk, size - i), POSIX_FADV_WILLNEED);
        close(fd);
    });
#else
    return {};
#endif
}

// Replay builds the prefix KV cache without sampling a single logit.
enum class Head { Full, Semantic, CacheOnly };
#include "prompt.h"
#include "model-store.cpp"
#include "request.cpp"
#include "pipeline.h"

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
                               const char *lyrics, const char *abc, const int32_t *codes,
                               size_t count, int64_t seed,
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
        if (count) {
            if (!codes || count > size_t(limit) * YUE2_FRAME_RATE || !r.abc.empty())
                return fail("invalid ACE replay request");
            r.cot = "off";
        }

        // Reserve both semantic and acoustic rows and the full planning
        // budget. Byte length bounds the size of the byte-pair prompt.
        const auto text = yue2_request_text(count ? YUE2_COT_OFF : YUE2_COT_FULL, r.style, r.lyrics);
        const size_t plan = count ? 0 : (r.abc.empty() ? r.abc_sampling.max_tokens : r.abc.size());
        const size_t rows = text.size() + plan + 2 * (count ? count : YUE2_FRAME_RATE * limit) + 8;
        Yue2PipelineParams params;
        params.max_seq = static_cast<int>(std::min<size_t>(YUE2_CONTEXT, GGML_PAD(rows, 256)));
        Session session;
        if (!session.pipe.store || !pipeline_configure(&session.pipe, model, vae, params))
            return fail("cannot configure YuE2 backbone and tokenizer");
        session.pipe.store->head = count ? Head::CacheOnly : (r.abc.empty() ? Head::Full : Head::Semantic);

        std::vector<Yue2Song> songs;
        std::string message;
        if (!pipeline_generate(&session.pipe, r, &songs, &message, codes, count))
            return fail(message.empty() ? "YuE2 synthesis failed" : message.c_str());
        if (songs.size() != 1 || songs[0].T_audio <= 0 ||
            songs[0].audio.size() < 2ULL * songs[0].T_audio)
            return fail("YuE2 returned invalid stereo audio");
        if (count && (songs[0].truncated || songs[0].tokens.size() != count ||
                      !std::equal(songs[0].tokens.begin(), songs[0].tokens.end(), codes)))
            return fail("YuE2 changed the ACE token stream");

        auto *song = new Yue2Song(std::move(songs.front()));
        *out = {song, song->audio.data(), song->score.c_str(), song->T_audio, song->truncated};
        return true;
    } catch (const std::exception &e) {
        return fail(e.what());
    } catch (...) {
        return fail("unexpected YuE2 error");
    }
}
