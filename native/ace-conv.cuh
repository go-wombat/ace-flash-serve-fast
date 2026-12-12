#pragma once
#include "ace-snake.cuh"
#include <type_traits>

// Included by the pinned ggml CUDA convolution backend, after conv_params and mma.cuh.
static constexpr int ace_spatial_group = 64;

// Each block owns a row segment, including its one-pixel outer border.
// Round once to FP16 at the same point as the ordinary convolution input.
static __global__ void ace_snake_pad(const float *input, const float *alpha, const float *inv_beta,
                                     const float *bias, half *output, int width, int height) {
    const int f = blockIdx.x * blockDim.x + threadIdx.x, t = blockIdx.y, c = blockIdx.z;
    if (f >= width) return;
    half *row = output + (c * (height + 2) + t) * (width + 2);
    if (f == 0) row[0] = row[width + 1] = __float2half(0.f);
    float v = 0.f;
    if (t > 0 && t <= height) {
        v = input[(c * height + t - 1) * width + f];
        if (bias) v = __fadd_rn(v, bias[c]);
        v = ace_snake(v, alpha[f], inv_beta[f]);
    }
    row[f + 1] = __float2half(v);
}

// Each block stages one input patch for all its output channels. Dense filters
// share the patch across up to 256 channels; the spectrum filter has only two.
template<int OC> static constexpr int ace_channel_tile = OC == 2 ? 16 : (OC >= 256 ? 256 : 128);
template<int OC> static constexpr int ace_conv_warps = OC == 2 ? 4 : 8;

static __global__ void ace_pad_rows(const float *input, half *output, int iw, int ih, int pw,
                                    int ph, int px, int py) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x, y = blockIdx.y, c = blockIdx.z;
    if (x >= pw) return;
    const int ix = x - px, iy = y - py;
    output[(c * ph + y) * pw + x] = __float2half(
        unsigned(ix) < unsigned(iw) && unsigned(iy) < unsigned(ih) ? input[(c * ih + iy) * iw + ix] : 0.0f);
}

// The last decoder filter has seven horizontal taps and two output channels.
// One warp reads 64 pixels plus the six needed by the last tap. All seven shifted
// windows can then be gathered from registers. The padded row starts on a half2 boundary.
static __device__ __forceinline__ void ace_load_seven_taps(
        const half *input, half2 (&tile)[64][36], int k0, int ih, int spatial_tile) {
#if defined(TURING_MMA_AVAILABLE)
    constexpr int width = 2048, padded_width = width + 6;
    const int lane = threadIdx.x;
    for (int row = k0 / 7 + threadIdx.y; row <= (k0 + 63) / 7; row += 4) {
        const int channel = row / 7, y = spatial_tile / width + row % 7;
        const int base = (channel * ih + y) * padded_width + spatial_tile % width;
        const auto *pixels = reinterpret_cast<const uint32_t *>(input + base);
        const uint32_t pair = pixels[lane], halo = lane < 3 ? pixels[32 + lane] : 0;
        uint32_t words[4] = {pair};
#pragma unroll
        for (int shift = 1; shift <= 3; ++shift)
            words[shift] = __shfl_sync(0xffffffff, lane < shift ? halo : pair, (lane + shift) % 32);
#pragma unroll
        for (int tap = 0; tap < 7; ++tap) {
            const int k = row * 7 + tap - k0;
            if (unsigned(k) < 64) {
                const uint32_t bits = tap % 2 ? __byte_perm(words[tap / 2], words[(tap + 1) / 2], 0x5432)
                                               : words[tap / 2];
                reinterpret_cast<uint32_t *>(tile[k])[lane] = bits;
            }
        }
    }
#else
    GGML_UNUSED_VARS(input, tile, k0, ih, spatial_tile);
#endif
}

// Only the halo is untouched by the upsampling stores.
static __global__ void ace_clear_halo(half *out, int height) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int plane = (height + 6) * 2054;
    half *base = out + blockIdx.y * plane;
    if (i < 6 * 2054) {
        base[i < 3 * 2054 ? i : i + height * 2054] = __float2half(0.f);
    } else {
        const int t = i - 6 * 2054;
        if (t >= height) return;
        half *row = base + (t + 3) * 2054;
#pragma unroll
        for (int j = 0; j < 3; ++j) row[j] = row[2051 + j] = __float2half(0.f);
    }
}

// Upsampling stores frequency phases as adjacent channels. Apply the
// crop and residual directly to the accumulator, in the original order.
// The last layer rounds once into the padded input of the 7x7 filter.
template<int W, int SF, typename Out>
static __device__ __forceinline__ void ace_emit_bin(Out *out, const float *skip,
        const float *bias, float v, int co, int x, int height) {
    const int c = co / SF, t = x / (W + 1);
    const int f = SF * (x % (W + 1)) + co % SF - SF / 2;
    if (unsigned(f) >= W * SF) return;
    const float s = skip[(c * height + t) * W + f / SF];
    const float y = __fadd_rn(__fadd_rn(v, s), bias[c]);
    if constexpr (std::is_same_v<Out, half>) {
        static_assert(W * SF == 2048);
        out[(c * (height + 6) + t + 3) * 2054 + f + 3] = __float2half(y);
    } else {
        out[(c * height + t) * (W * SF) + f] = y;
    }
}

template<int IW, int KW, int KH, int IC, int OC, int SF, typename Out>
static __global__ void ace_conv_mma(const half *__restrict__ input, const half *__restrict__ weights,
                                    Out *__restrict__ output, int ih, int oh,
                                    const float *skip = nullptr, const float *bias = nullptr) {
#if defined(TURING_MMA_AVAILABLE)
    using namespace ggml_cuda_mma;
    constexpr int ow = IW - KW + 1, reduction = IC * KW * KH;
    constexpr bool spectrum = OC == 2;
    constexpr int rows = ace_channel_tile<OC>, warps = ace_conv_warps<OC>;
    constexpr int channel_fragments = spectrum ? 1 : rows / (16 * (warps / 2));
    constexpr int spatial_fragments = spectrum ? 1 : 2;
    static_assert(reduction % 64 == 0 && (OC % rows == 0 || spectrum));
    static_assert(!spectrum || (IW == 2054 && KW == 7 && KH == 7));
    __shared__ __align__(16) half2 a[rows][36], b[64][36];
    using operand = tile<16, 8, half2, get_input_data_layout()>;
    tile<16, 16, float> sums[channel_fragments][spatial_fragments];

    const int lane = threadIdx.x, warp = threadIdx.y, tid = warp * 32 + lane;
    const int positions = ow * oh;
    int m0 = 0, n0 = blockIdx.x * 64;
    if constexpr (!spectrum) {
        // Visit all output-channel blocks for a short run of spatial tiles while
        // their input patches are still in L2. The last group can be partial.
        const int first = blockIdx.y * ace_spatial_group;
        const int span = min(ace_spatial_group, (positions + 63) / 64 - first);
        if (int(blockIdx.x) >= span * (OC / rows)) return;
        m0 = int(blockIdx.x) / span * rows;
        n0 = (first + int(blockIdx.x) % span) * 64;
    }
    const int pos = n0 + 2 * lane;
    const int lo = min(pos, positions - 1), hi = min(pos + 1, positions - 1);
    const int input_lo = lo / ow * IW + lo % ow, input_hi = hi / ow * IW + hi % ow;
    const int wm = spectrum ? 0 : warp / 2 * (16 * channel_fragments);
    const int wn = spectrum ? warp * 16 : warp % 2 * 32;
    for (int k0 = 0; k0 < reduction; k0 += 64) {
        for (int i = tid; i < rows * 8; i += warps * 32) {
            const int row = i / 8, col = (i % 8) * 8;
            const auto v = m0 + row < OC ? reinterpret_cast<const int4 *>(weights)[((m0 + row) * reduction + k0 + col) / 8]
                                         : make_int4(0, 0, 0, 0);
            *reinterpret_cast<int4 *>(&a[row][col / 2]) = v;
        }
        if constexpr (spectrum) {
            ace_load_seven_taps(input, b, k0, ih, n0);
        } else {
            for (int k = warp; k < 64; k += warps) {
                const int ix = k0 + k;
                const int offset = (ix / (KW * KH) * ih + ix / KW % KH) * IW + ix % KW;
                b[k][lane] = __halves2half2(pos < positions ? input[offset + input_lo] : __float2half(0),
                                            pos + 1 < positions ? input[offset + input_hi] : __float2half(0));
            }
        }
        __syncthreads();
#pragma unroll
        for (int k = 0; k < 64; k += 16) {
            operand av[channel_fragments], bv[spatial_fragments];
#pragma unroll
            for (int i = 0; i < channel_fragments; ++i) {
                load_ldmatrix(av[i], &a[wm + 16 * i][k / 2], 36);
            }
#pragma unroll
            for (int i = 0; i < spatial_fragments; ++i) {
                load_ldmatrix_trans(bv[i], &b[k][(wn + 16 * i) / 2], 36);
            }
#pragma unroll
            for (int i = 0; i < channel_fragments; ++i)
#pragma unroll
                for (int j = 0; j < spatial_fragments; ++j)
                    mma(sums[i][j], av[i], bv[j]);
        }
        __syncthreads();
    }
#pragma unroll
    for (int i = 0; i < channel_fragments; ++i)
#pragma unroll
        for (int j = 0; j < spatial_fragments; ++j) {
            const auto &acc = sums[i][j];
#pragma unroll
            for (int l = 0; l < acc.ne; ++l) {
                const int co = m0 + wm + 16 * i + acc.get_i(l), x = n0 + wn + 16 * j + acc.get_j(l);
                if (co >= OC || x >= positions) continue;
                if constexpr (SF) {
                    static_assert(KW == 2 && KH == 3 && OC == IC * SF);
                    ace_emit_bin<IW - 2, SF>(output, skip, bias, acc.x[l], co, x, oh);
                } else {
                    output[co * positions + x] = acc.x[l];
                }
            }
        }
#else
    GGML_UNUSED_VARS(input, weights, output, ih, oh, skip, bias);
    NO_DEVICE_CODE;
#endif
}

template<int IW, int KW, int KH, int IC, int OC, int SF = 0, typename Out>
static void ace_launch_conv(const half *input, const half *weights, Out *output, int ih, int oh,
                            cudaStream_t stream, const float *skip = nullptr, const float *bias = nullptr) {
    const int tiles = int(((IW - KW + 1) * oh + 63) / 64);
    const dim3 grid = OC == 2 ? dim3(tiles) : dim3((OC / ace_channel_tile<OC>) * ace_spatial_group,
                                                  (tiles + ace_spatial_group - 1) / ace_spatial_group);
    ace_conv_mma<IW, KW, KH, IC, OC, SF><<<grid, dim3(32, ace_conv_warps<OC>), 0, stream>>>(
        input, weights, output, ih, oh, skip, bias);
}

// The graph owns both the intermediate activation and the padded
// spectrum input, so it can reuse memory from earlier decoder blocks.
template<int W, int C, int SF, typename Out>
static void ace_upsample(ggml_backend_cuda_context &ctx, ggml_tensor *dst, Out *out) {
    auto src = [&](int i) { return static_cast<const float *>(dst->src[i]->data); };
    const int h = int(dst->src[1]->ne[1]);
    const auto st = ctx.stream();
    ggml_cuda_pool_alloc<half> input(ctx.pool(), (W + 2) * (h + 2) * C);
    ace_snake_pad<<<dim3((W + 255) / 256, h + 2, C), 256, 0, st>>>(
        src(1), src(2), src(3), src(4), input.get(), W, h);
    if constexpr (std::is_same_v<Out, half>) {
        ace_clear_halo<<<dim3((6 * 2054 + h + 255) / 256, C), 256, 0, st>>>(out, h);
    }
    ace_launch_conv<W + 2, 2, 3, C, C * SF, SF>(input.get(), static_cast<const half *>(dst->src[0]->data),
                                                 out, h + 2, h, st, src(5), src(6));
}

static void ace_decoder_head(ggml_backend_cuda_context &ctx, ggml_tensor *dst) {
    const auto *input = dst->src[1];
    if (input->type == GGML_TYPE_F16) {
        const int h = int(dst->ne[1]);
        ace_launch_conv<2054, 7, 7, 128, 2>(static_cast<const half *>(input->data),
            static_cast<const half *>(dst->src[0]->data), static_cast<float *>(dst->data), h + 6, h, ctx.stream());
    } else if (dst->type == GGML_TYPE_F16) {
        ace_upsample<1024, 128, 2>(ctx, dst, static_cast<half *>(dst->data));
    } else if (input->ne[0] == 512) {
        ace_upsample<512, 256, 2>(ctx, dst, static_cast<float *>(dst->data));
    } else {
        ace_upsample<128, 256, 4>(ctx, dst, static_cast<float *>(dst->data));
    }
}

template<int IW, int KW, int KH, int IC, int OC>
static bool ace_try_conv_shape(const conv_params &p, const half *input, const half *weights, float *output,
                               cudaStream_t stream) {
    if (p.IW != IW || p.KW != KW || p.KH != KH || p.IC != IC || p.OC != OC) return false;
    ace_launch_conv<IW, KW, KH, IC, OC>(input, weights, output, int(p.IH), int(p.OH), stream);
    return true;
}

static bool ace_decoder_conv(const conv_params &p, const half *input, const half *weights, float *out,
                             cudaStream_t st) {
    if (p.B != 1 || p.ST_X != 1 || p.ST_Y != 1 || p.DL_X != 1 || p.DL_Y != 1 ||
        p.OW != p.IW - p.KW + 1 || p.OH != p.IH - p.KH + 1 || uintptr_t(weights) % 16 != 0) return false;
    // These are the fixed frequency widths and channel counts in decoder.gguf.
    // Time varies with the chunk and is supplied at launch.
    return ace_try_conv_shape<2054, 7, 7, 128, 2>(p, input, weights, out, st)
        || ace_try_conv_shape<514, 2, 3, 256, 512>(p, input, weights, out, st)
        || ace_try_conv_shape<1026, 2, 3, 128, 256>(p, input, weights, out, st)
        || ace_try_conv_shape<130, 2, 3, 256, 1024>(p, input, weights, out, st)
        || ace_try_conv_shape<66, 2, 3, 512, 1024>(p, input, weights, out, st)
        || ace_try_conv_shape<34, 2, 3, 512, 1024>(p, input, weights, out, st)
        || ace_try_conv_shape<1026, 3, 3, 256, 128>(p, input, weights, out, st)
        || ace_try_conv_shape<514, 3, 3, 256, 256>(p, input, weights, out, st)
        || ace_try_conv_shape<130, 3, 3, 512, 256>(p, input, weights, out, st)
        || ace_try_conv_shape<66, 3, 3, 512, 512>(p, input, weights, out, st)
        || ace_try_conv_shape<34, 3, 3, 512, 512>(p, input, weights, out, st);
}
