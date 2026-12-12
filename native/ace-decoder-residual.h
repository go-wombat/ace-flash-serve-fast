#pragma once
#include "ggml.h"

extern "C" void ace_decoder_residual_cpu(ggml_tensor *dst, int ith, int nth, void *userdata);
