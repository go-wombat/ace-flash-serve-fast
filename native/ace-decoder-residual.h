#pragma once
#include "ace-device.h"
#include "ggml.h"

extern "C" void ace_decoder_residual_cpu(ggml_tensor *dst, int ith, int nth, void *userdata);
void ace_snake_conv(ggml_tensor *, int, int, void *);
