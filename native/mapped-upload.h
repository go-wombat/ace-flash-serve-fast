#pragma once
#include "ggml-backend.h"
#include <algorithm>
#include <cstdint>
#ifdef __linux__
#include <sys/mman.h>
#include <unistd.h>
#endif

// Only read-only GGUF mappings use this path. Converted weights live on the heap.
static void ace_upload_mapped(ggml_tensor *dst, const void *src, size_t offset, size_t bytes) {
#ifdef __linux__
  static const long page = sysconf(_SC_PAGESIZE);
  if (page > 0 && bytes >= 65536) {
    constexpr size_t chunk = 16 * 1024 * 1024;
    auto *data = static_cast<const uint8_t *>(src);
    for (size_t pos = 0; pos < bytes; pos += chunk) {
      const size_t count = std::min(chunk, bytes - pos);
      ggml_backend_tensor_set(dst, data + pos, offset + pos, count);
      // The ggml copy is synchronous. Discard only complete source pages.
      const auto addr = reinterpret_cast<uintptr_t>(data + pos);
      const auto first = (addr + page - 1) / page * page;
      const auto end = (addr + count) / page * page;
      if (first < end)
        (void)madvise(reinterpret_cast<void *>(first), end - first, MADV_DONTNEED);
    }
    return;
  }
#endif
  ggml_backend_tensor_set(dst, src, offset, bytes);
}
