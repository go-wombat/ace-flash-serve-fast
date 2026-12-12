#pragma once
#include "ggml.h"

extern "C" void ace_decoder_residual_cpu(ggml_tensor *dst, int ith, int nth, void *userdata);
bool ace_decoder_fusion_available();
void ace_snake_conv(ggml_tensor *, int, int, void *);
