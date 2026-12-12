#pragma once
#include "ggml.h"

extern "C" void ace_dit_conv_cpu(ggml_tensor *dst, int ith, int nth, void *userdata);
