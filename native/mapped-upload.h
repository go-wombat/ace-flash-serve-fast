#pragma once
#include "ggml-backend.h"
#include <algorithm>
#include <cstdint>
#ifdef __linux__
#include <sys/mman.h>
#include <unistd.h>
#endif

// Only discard complete pages of read-only GGUF mappings after their last use.
static void ace_discard_mapped(const void *src, size_t bytes) {
#ifdef __linux__
  static const long page = sysconf(_SC_PAGESIZE);
  if (page > 0) {
    const auto addr = reinterpret_cast<uintptr_t>(src);
    const auto first = (addr + page - 1) / page * page;
    const auto end = (addr + bytes) / page * page;
    if (first < end)
      (void)madvise(reinterpret_cast<void *>(first), end - first, MADV_DONTNEED);
  }
#endif
}

// Converted weights live on the heap and never use this path.
static void ace_upload_mapped(ggml_tensor *dst, const void *src, size_t offset, size_t bytes) {
#ifdef __linux__
  if (bytes >= 65536) {
    constexpr size_t chunk = 16 * 1024 * 1024;
    auto *data = static_cast<const uint8_t *>(src);
    for (size_t pos = 0; pos < bytes; pos += chunk) {
      const size_t count = std::min(chunk, bytes - pos);
      ggml_backend_tensor_set(dst, data + pos, offset + pos, count);
      ace_discard_mapped(data + pos, count);
    }
    return;
  }
#endif
  ggml_backend_tensor_set(dst, src, offset, bytes);
}
