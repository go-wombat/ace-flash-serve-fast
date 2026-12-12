#pragma once
#include <cuda_runtime_api.h>

inline bool ace_sm120() {
  int id, major, minor;
  return cudaGetDevice(&id) == cudaSuccess &&
         cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, id) == cudaSuccess &&
         cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, id) == cudaSuccess &&
         major == 12 && minor == 0;
}
