#pragma once

namespace sg_quant {
// Keep these in sync with QuantSource in src/cuda_ffi.rs.
enum Source { Values = 0, MaxReady = 1, GateUp = 2 };

using bf = __nv_bfloat16;
struct alignas(16) Eight {
    bf values[8];
};

// With checkpoint scales the down projection can consume [gate | up] directly.
// Keep the BF16 rounding point of the unfused SwiGLU before computing any scale.
template <bool Gated> __device__ __forceinline__ void read_eight(float* values, const bf* input, int dim) {
    const Eight first = *reinterpret_cast<const Eight*>(input);
    if constexpr (Gated) {
        const Eight second = *reinterpret_cast<const Eight*>(input + dim);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float gate = __bfloat162float(first.values[i]);
            const float silu = gate / (1.0f + expf(-gate));
            const bf activation = __float2bfloat16(silu * __bfloat162float(second.values[i]));
            values[i] = __bfloat162float(activation);
        }
    } else {
#pragma unroll
        for (int i = 0; i < 8; ++i)
            values[i] = __bfloat162float(first.values[i]);
    }
}

__device__ __forceinline__ uint2 pack_fp8(const float* values, float inv) {
    unsigned pairs[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float2 pair = make_float2(values[2 * i] * inv, values[2 * i + 1] * inv);
        pairs[i] = __nv_cvt_float2_to_fp8x2(pair, __NV_SATFINITE, __NV_E4M3);
    }
    return make_uint2(pairs[0] | (pairs[1] << 16), pairs[2] | (pairs[3] << 16));
}

__device__ __forceinline__ uint2 pack_fp4(const float* values, float s2, __nv_fp8_e4m3* out_scale) {
    float maximum = 0;
#pragma unroll
    for (int j = 0; j < 16; ++j) {
        const float v = fabsf(values[j]);
        if (isnan(v) || v > maximum)
            maximum = v;
    }
    const float raw = (isfinite(maximum) && isfinite(s2)) ? fminf(maximum / (6.0f * s2), 448.0f) : NAN;
    const __nv_fp8_e4m3 scale(raw);
    *out_scale = scale;
    const float eff = float(scale) * s2;
    const float inv = eff > 0.0f ? 1.0f / eff : 0.0f;
    unsigned packed[2] = {};
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const float2 pair = make_float2(values[2 * j] * inv, values[2 * j + 1] * inv);
        const unsigned byte = __nv_cvt_float2_to_fp4x2(pair, __NV_E2M1, cudaRoundNearest);
        packed[j / 4] |= byte << (8 * (j % 4));
    }
    return make_uint2(packed[0], packed[1]);
}

template <bool Gated>
__global__ void fp8(const bf* __restrict__ x, const uint32_t* __restrict__ absmax_bits,
                    uint2* __restrict__ out, float* __restrict__ out_act_scale,
                    const int* __restrict__ d_seq_len, int fixed_seq_len, int m_pad, int dim,
                    float input_scale) {
    const int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (col >= dim / 8)
        return;
    const int rows = d_seq_len ? *d_seq_len : fixed_seq_len;
    const float absmax = input_scale > 0 ? 0.0f : __uint_as_float(*absmax_bits);
    const float scale = input_scale > 0    ? input_scale
                        : isfinite(absmax) ? fmaxf(absmax / 448.0f, 1e-12f)
                                           : NAN;
    if (col == 0 && blockIdx.y == 0)
        *out_act_scale = scale;
    const float inv = 1.0f / scale;
    for (int row = blockIdx.y; row < m_pad; row += gridDim.y) {
        uint2 packed = {};
        if (row < rows) {
            float values[8];
            read_eight<Gated>(values, x + int64_t(row) * dim * (Gated ? 2 : 1) + col * 8, dim);
            packed = pack_fp8(values, inv);
        }
        out[int64_t(row) * (dim / 8) + col] = packed;
    }
}

template <bool Gated>
__global__ void nvfp4(const bf* __restrict__ x, const uint32_t* __restrict__ absmax_bits,
                      uint2* __restrict__ out, __nv_fp8_e4m3* __restrict__ scales,
                      float* __restrict__ out_act_scale, const int* __restrict__ d_seq_len, int fixed_seq_len,
                      int m_pad, int dim, float input_scale) {
    const int blocks = dim / 16; // Host requires a multiple of four scale blocks.
    const int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (col >= blocks)
        return;
    const int rows = d_seq_len ? *d_seq_len : fixed_seq_len;
    const float absmax = input_scale > 0 ? 0.0f : __uint_as_float(*absmax_bits);
    const float s2 = input_scale > 0    ? input_scale
                     : isfinite(absmax) ? fmaxf(absmax / (6.0f * 448.0f), 1e-12f)
                                        : NAN;
    if (col == 0 && blockIdx.y == 0)
        *out_act_scale = s2;
    for (int row = blockIdx.y; row < m_pad; row += gridDim.y) {
        const size_t offset = swizzled_scale_offset(row, col, blocks);
        const int64_t dst = int64_t(row) * blocks + col;
        if (row >= rows) {
            scales[offset] = __nv_fp8_e4m3(0.0f);
            out[dst] = make_uint2(0, 0);
            continue;
        }
        const bf* src = x + int64_t(row) * dim * (Gated ? 2 : 1) + col * 16;
        float values[16];
        read_eight<Gated>(values, src, dim);
        read_eight<Gated>(values + 8, src + 8, dim);
        out[dst] = pack_fp4(values, s2, scales + offset);
    }
}
} // namespace sg_quant
