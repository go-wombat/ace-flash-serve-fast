#pragma once
#include "ace-device.h"
#include "ggml.h"
#include <cstdlib>

extern "C" void ace_dit_conv_cpu(ggml_tensor *dst, int ith, int nth, void *userdata);
extern "C" void ace_dit_qkv(ggml_tensor *, int, int, void *);
extern "C" void ace_dit_gate(ggml_tensor *, int, int, void *);
