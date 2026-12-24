#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_fp4.h>
#include <mma.h>
#include <cublas_v2.h>
#include <cublasLt.h>
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <stddef.h>
#include <stdio.h>
#include <new>
#include <algorithm>
#include <unordered_map>
#include "attention.cuh"

using namespace nvcuda;

static inline int calc_grid_blocks(int64_t total_work, int threads) {
    int64_t blocks = (total_work + threads - 1) / threads;
    if (blocks > 65535) blocks = 65535;
    if (blocks < 1) blocks = 1;
    return (int)blocks;
}

// NVIDIA Blackwell 128x4 scale factor swizzle for cuBLASLt VEC16_UE4M3.
// Logical scale matrix [rows, k_blocks] (rows padded to 128, k_blocks padded to 4).
__host__ __device__ __forceinline__ size_t swizzled_scale_offset(int r, int c, int k_blocks_padded) {
    int r_tile = r >> 7;          // r / 128
    int c_tile = c >> 2;          // c / 4
    int r_in = r & 127;           // r % 128
    int grp = r_in & 31;          // r_in % 32
    int sub = r_in >> 5;          // r_in / 32 (0..3)
    int c_in = c & 3;             // c % 4
    size_t tiles_per_row = (size_t)(k_blocks_padded >> 2);
    size_t tile_idx = (size_t)r_tile * tiles_per_row + (size_t)c_tile;
    return tile_idx * 512 + (size_t)grp * 16 + (size_t)sub * 4 + (size_t)c_in;
}

// ---------------------------------------------------------------------------
// 1. Dynamic Activation Quantization: BF16 -> FP8 E4M3 / Swizzled NVFP4 E2M1
//    100% GPU-resident & CUDA-Graph compatible (reads optional *d_seq_len).
// ---------------------------------------------------------------------------

__device__ __forceinline__ float warp_reduce_max(float val) {
    for (int offset = 16; offset > 0; offset >>= 1) {
        float other = __shfl_down_sync(0xffffffff, val, offset);
        if (isnan(other) || other > val) val = other;
    }
    return val;
}

__global__ void absmax_bf16_kernel(
    const __nv_bfloat16* __restrict__ x,
    uint32_t* __restrict__ out_absmax_bits,
    const int* __restrict__ d_seq_len,
    int fixed_seq_len,
    int in_dim
) {
    int active_rows = d_seq_len ? *d_seq_len : fixed_seq_len;
    int64_t numel = (int64_t)active_rows * in_dim;
    float local_max = 0.0f;
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t stride = (int64_t)gridDim.x * blockDim.x;
    for (int64_t i = idx; i < numel; i += stride) {
        float v = fabsf(__bfloat162float(x[i]));
        if (isnan(v) || v > local_max) local_max = v;
    }

    local_max = warp_reduce_max(local_max);
    __shared__ float smem[32];
    int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;
    if (lane == 0) smem[warp] = local_max;
    __syncthreads();

    if (warp == 0) {
        int num_warps = blockDim.x >> 5;
        float val = (lane < num_warps) ? smem[lane] : 0.0f;
        val = warp_reduce_max(val);
        if (lane == 0) {
            uint32_t bits = isnan(val) ? 0x7fc00000u : __float_as_uint(val);
            atomicMax(out_absmax_bits, bits);
        }
    }
}

#include "quantize.cuh"

__global__ void compute_nvfp4_alpha_beta_kernel(
    const float* __restrict__ d_act_scale_2,
    float weight_scale_2,
    float* __restrict__ d_alpha_beta // [0]=alpha, [1]=beta(0.0f)
) {
    d_alpha_beta[0] = (*d_act_scale_2) * weight_scale_2;
    d_alpha_beta[1] = 0.0f;
}

// ---------------------------------------------------------------------------
// 2. RMSNorm (FP32 variance accumulation -> BF16 output)
//    Supports optional fused residual add (x += delta in-place) and optional
//    fused absmax reduction into out_absmax_bits (bit-identical to standalone).
// ---------------------------------------------------------------------------

__device__ __forceinline__ float warp_reduce_sum(float val) {
    for (int offset = 16; offset > 0; offset >>= 1) {
        val += __shfl_down_sync(0xffffffff, val, offset);
    }
    return val;
}

// Hold the 16 values owned by each thread across the normalization barrier.
// This keeps the exact 256-thread reduction tree of the general kernel and
// avoids loading the residual stream a second time. The output may alias delta.
template <bool Residual>
__device__ __forceinline__ void rmsnorm_row_4096(
    __nv_bfloat16* __restrict__ x, const __nv_bfloat16* delta,
    const __nv_bfloat16* __restrict__ w, __nv_bfloat16* row, float eps
) {
    const int t = threadIdx.x;
    const int64_t base = (int64_t)blockIdx.x * 4096 + t;
    float values[16], sum = 0.0f;
    #pragma unroll
    for (int j = 0; j < 16; ++j) {
        const int64_t i = base + j * 256;
        float v = __bfloat162float(x[i]);
        if constexpr (Residual) {
            const auto updated = __float2bfloat16(v + __bfloat162float(delta[i]));
            x[i] = updated;
            v = __bfloat162float(updated);
        }
        values[j] = v;
        sum += v * v;
    }
    __shared__ float partial[8];
    const int lane = t & 31;
    const float warp_sum = warp_reduce_sum(sum);
    if (lane == 0) partial[t >> 5] = warp_sum;
    __syncthreads();
    const float total = warp_reduce_sum(lane < 8 ? partial[lane] : 0.0f);
    const float inv_rms = rsqrtf(__shfl_sync(0xffffffff, total, 0) / 4096.0f + eps);
    #pragma unroll
    for (int j = 0; j < 16; ++j) {
        row[t + j * 256] = __float2bfloat16(values[j] * inv_rms * __bfloat162float(w[t + j * 256]));
    }
}

template <bool Residual>
__global__ void rmsnorm_4096(
    __nv_bfloat16* __restrict__ x, const __nv_bfloat16* delta,
    const __nv_bfloat16* __restrict__ w, __nv_bfloat16* out,
    const int* __restrict__ d_seq_len, float eps
) {
    if (d_seq_len && blockIdx.x >= *d_seq_len) return;
    rmsnorm_row_4096<Residual>(x, delta, w, out + int64_t(blockIdx.x) * 4096, eps);
}

// A fused projection with a checkpoint scale has just one consumer for this
// row. Keep the BF16 rounding and reduction order, then regroup 16 consecutive
// values per thread in shared memory for the FP4 block or two FP8 vectors.
template <bool FP4>
__global__ void rmsnorm_quant_4096(
    __nv_bfloat16* __restrict__ x, const __nv_bfloat16* __restrict__ delta,
    const __nv_bfloat16* __restrict__ w, uint2* __restrict__ out,
    __nv_fp8_e4m3* __restrict__ scales, float* __restrict__ out_scale,
    const int* __restrict__ d_seq_len, int rows, float eps, float scale
) {
    const int row = blockIdx.x, t = threadIdx.x;
    const int64_t block = int64_t(row) * 256 + t;
    const size_t sw = swizzled_scale_offset(row, t, 256);
    if (block == 0) *out_scale = scale;
    if (row >= (d_seq_len ? *d_seq_len : rows)) {
        if constexpr (FP4) {
            out[block] = make_uint2(0, 0);
            scales[sw] = __nv_fp8_e4m3(0.0f);
        } else {
            out[2 * block] = out[2 * block + 1] = make_uint2(0, 0);
        }
        return;
    }
    __shared__ __align__(16) __nv_bfloat16 norm[4096];
    if (delta) rmsnorm_row_4096<true>(x, delta, w, norm, eps);
    else rmsnorm_row_4096<false>(x, nullptr, w, norm, eps);
    __syncthreads();
    float values[16];
    sg_quant::read_eight<false>(values, norm + t * 16, 0);
    sg_quant::read_eight<false>(values + 8, norm + t * 16 + 8, 0);
    if constexpr (FP4) {
        out[block] = sg_quant::pack_fp4(values, scale, scales + sw);
    } else {
        out[2 * block] = sg_quant::pack_fp8(values, 1.0f / scale);
        out[2 * block + 1] = sg_quant::pack_fp8(values + 8, 1.0f / scale);
    }
}

__global__ void rmsnorm_fused_bf16_kernel(
    __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* delta,                   // optional: if non-null, x += delta in-place (may alias out)
    const __nv_bfloat16* __restrict__ w,
    __nv_bfloat16* out,                           // may alias delta (read before __syncthreads, written after)
    uint32_t* __restrict__ out_absmax_bits,       // optional: if non-null, atomicMax(|out|)
    const int* __restrict__ d_seq_len,
    int fixed_seq_len,
    int hidden_size,
    float eps
) {
    int row = blockIdx.x;
    int active_rows = d_seq_len ? *d_seq_len : fixed_seq_len;
    if (row >= active_rows) return;

    __nv_bfloat16* x_row = x + (int64_t)row * hidden_size;
    const __nv_bfloat16* d_row = delta ? (delta + (int64_t)row * hidden_size) : nullptr;
    __nv_bfloat16* out_row = out + (int64_t)row * hidden_size;

    float sum_sq = 0.0f;
    if (d_row) {
        for (int i = threadIdx.x; i < hidden_size; i += blockDim.x) {
            __nv_bfloat16 updated = __float2bfloat16(__bfloat162float(x_row[i]) + __bfloat162float(d_row[i]));
            x_row[i] = updated;
            float v = __bfloat162float(updated);
            sum_sq += v * v;
        }
    } else {
        for (int i = threadIdx.x; i < hidden_size; i += blockDim.x) {
            float v = __bfloat162float(x_row[i]);
            sum_sq += v * v;
        }
    }

    sum_sq = warp_reduce_sum(sum_sq);
    __shared__ float smem[32];
    __shared__ float inv_rms_s;
    int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;
    if (lane == 0) smem[warp] = sum_sq;
    __syncthreads();

    if (warp == 0) {
        int num_warps = blockDim.x >> 5;
        float total = (lane < num_warps) ? smem[lane] : 0.0f;
        total = warp_reduce_sum(total);
        if (lane == 0) {
            inv_rms_s = rsqrtf(total / (float)hidden_size + eps);
        }
    }
    __syncthreads();
    float inv_rms = inv_rms_s;

    float local_max = 0.0f;
    for (int i = threadIdx.x; i < hidden_size; i += blockDim.x) {
        float v = __bfloat162float(x_row[i]) * inv_rms * __bfloat162float(w[i]);
        __nv_bfloat16 ov = __float2bfloat16(v);
        out_row[i] = ov;
        if (out_absmax_bits) {
            float av = fabsf(__bfloat162float(ov));
            if (isnan(av) || av > local_max) local_max = av;
        }
    }

    if (out_absmax_bits) {
        local_max = warp_reduce_max(local_max);
        if (lane == 0) smem[warp] = local_max;
        __syncthreads();
        if (warp == 0) {
            int num_warps = blockDim.x >> 5;
            float val = (lane < num_warps) ? smem[lane] : 0.0f;
            val = warp_reduce_max(val);
            if (lane == 0) {
                uint32_t bits = isnan(val) ? 0x7fc00000u : __float_as_uint(val);
                atomicMax(out_absmax_bits, bits);
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 3. NeoX YaRN RoPE + Ministral 3 Llama-4 Query Scaling
//    Supports single-seq, CUDA-Graph d_seq_len, packed varlen d_pos_ids,
//    and fused QKV split + RoPE from packed [Q|K|V] GEMM output.
// ---------------------------------------------------------------------------

template <bool Decision>
__global__ void split_qkv_yarn_rope_l4_kernel(
    const __nv_bfloat16* __restrict__ qkv,  // [total_tokens, (num_q_heads + 2*num_kv_heads) * head_dim]
    __nv_bfloat16* __restrict__ q_out,      // [total_tokens, num_q_heads * head_dim]
    __nv_bfloat16* __restrict__ k_out,      // [total_tokens, num_kv_heads * head_dim]
    __nv_bfloat16* __restrict__ v_out,      // [total_tokens, num_kv_heads * head_dim]
    const float* __restrict__ inv_freq,     // [head_dim / 2]
    const int* __restrict__ d_pos_ids,      // optional [total_tokens] local positions
    const int* __restrict__ d_seq_len,      // optional [1] active token count
    int fixed_seq_len,
    int num_q_heads,
    int num_kv_heads,
    int head_dim,
    float mscale,
    float l4_beta,
    float orig_max_pos
) {
    int tok = blockIdx.x;
    int active_rows = d_seq_len ? *d_seq_len : fixed_seq_len;
    if (tok >= active_rows) return;
    int pos = d_pos_ids ? d_pos_ids[tok] : tok;
    if constexpr (Decision) {
        num_q_heads = 32;
        num_kv_heads = 8;
        head_dim = 128;
    }
    int half = head_dim >> 1;
    int q_dim = num_q_heads * head_dim;
    int kv_dim = num_kv_heads * head_dim;
    int qkv_stride = q_dim + 2 * kv_dim;
    const __nv_bfloat16* row_in = qkv + (int64_t)tok * qkv_stride;

    float q_scale = 1.0f;
    if (l4_beta != 0.0f) {
        float bucket = floorf((float)pos / orig_max_pos);
        q_scale = 1.0f + l4_beta * logf(1.0f + bucket);
    }

    // On the 32/8 head model, a 512-thread block rotates eight heads per
    // step. Each lane can reuse the same sine and cosine for all five steps.
    const int qk_pairs = (num_q_heads + num_kv_heads) * half;
    const int stride = Decision ? 512 : int(blockDim.x);
    for (int p = threadIdx.x; p < qk_pairs; p += stride) {
        int h = p / half;
        int d = Decision ? (threadIdx.x & 63) : p % half;
        float angle = (float)pos * inv_freq[d];
        float c = cosf(angle) * mscale;
        float s = sinf(angle) * mscale;

        if (h < num_q_heads) {
            int in_off = h * head_dim;
            int64_t out_off = (int64_t)tok * q_dim + in_off;
            float x0 = __bfloat162float(row_in[in_off + d]);
            float x1 = __bfloat162float(row_in[in_off + d + half]);
            q_out[out_off + d]        = __float2bfloat16((x0 * c - x1 * s) * q_scale);
            q_out[out_off + d + half] = __float2bfloat16((x1 * c + x0 * s) * q_scale);
        } else {
            int kh = h - num_q_heads;
            int in_off = q_dim + kh * head_dim;
            int64_t out_off = (int64_t)tok * kv_dim + kh * head_dim;
            float x0 = __bfloat162float(row_in[in_off + d]);
            float x1 = __bfloat162float(row_in[in_off + d + half]);
            k_out[out_off + d]        = __float2bfloat16(x0 * c - x1 * s);
            k_out[out_off + d + half] = __float2bfloat16(x1 * c + x0 * s);
        }
    }

    // Copy V slice [q_dim + kv_dim .. q_dim + 2*kv_dim] vectorized (4 bytes = 2 BF16)
    const uint32_t* v_src32 = reinterpret_cast<const uint32_t*>(row_in + q_dim + kv_dim);
    uint32_t* v_dst32 = reinterpret_cast<uint32_t*>(v_out + (int64_t)tok * kv_dim);
    int kv_pairs = kv_dim >> 1;
    for (int i = threadIdx.x; i < kv_pairs; i += blockDim.x) {
        v_dst32[i] = v_src32[i];
    }
}

__global__ void yarn_rope_l4_kernel(
    __nv_bfloat16* __restrict__ q,          // [total_tokens, num_q_heads * head_dim]
    __nv_bfloat16* __restrict__ k,          // [total_tokens, num_kv_heads * head_dim]
    const float* __restrict__ inv_freq,     // [head_dim / 2]
    const int* __restrict__ d_pos_ids,      // optional [total_tokens] local positions
    const int* __restrict__ d_seq_len,      // optional [1] active token count
    int fixed_seq_len,
    int num_q_heads,
    int num_kv_heads,
    int head_dim,
    float mscale,
    float l4_beta,
    float orig_max_pos
) {
    int tok = blockIdx.x;
    int active_rows = d_seq_len ? *d_seq_len : fixed_seq_len;
    if (tok >= active_rows) return;
    int pos = d_pos_ids ? d_pos_ids[tok] : tok;
    int half = head_dim >> 1;
    int total_heads = num_q_heads + num_kv_heads;

    float q_scale = 1.0f;
    if (l4_beta != 0.0f) {
        float bucket = floorf((float)pos / orig_max_pos);
        q_scale = 1.0f + l4_beta * logf(1.0f + bucket);
    }

    int idx = threadIdx.x;
    int total_pairs = total_heads * half;
    for (int p = idx; p < total_pairs; p += blockDim.x) {
        int h = p / half;
        int d = p % half;
        float angle = (float)pos * inv_freq[d];
        float c = cosf(angle) * mscale;
        float s = sinf(angle) * mscale;

        if (h < num_q_heads) {
            int64_t base = ((int64_t)tok * num_q_heads + h) * head_dim;
            float x0 = __bfloat162float(q[base + d]);
            float x1 = __bfloat162float(q[base + d + half]);
            float y0 = (x0 * c - x1 * s) * q_scale;
            float y1 = (x1 * c + x0 * s) * q_scale;
            q[base + d]        = __float2bfloat16(y0);
            q[base + d + half] = __float2bfloat16(y1);
        } else {
            int kh = h - num_q_heads;
            int64_t base = ((int64_t)tok * num_kv_heads + kh) * head_dim;
            float x0 = __bfloat162float(k[base + d]);
            float x1 = __bfloat162float(k[base + d + half]);
            float y0 = x0 * c - x1 * s;
            float y1 = x1 * c + x0 * s;
            k[base + d]        = __float2bfloat16(y0);
            k[base + d + half] = __float2bfloat16(y1);
        }
    }
}

// ---------------------------------------------------------------------------
// 4. Tensor Core WMMA Bidirectional GQA FlashAttention (head_dim == 128)
//    Br = 64 (4 warps x 16 rows), Bc = 32, BF16 Tensor Cores -> FP32 accum.
//    Supports single-seq eager, CUDA-Graph d_seq_offsets, and varlen batching.
// ---------------------------------------------------------------------------

#define WMMA_ATTN_BR 64
#define WMMA_ATTN_BC 32

struct alignas(32) WmmaAttnSmem {
    alignas(32) __nv_bfloat16 q[WMMA_ATTN_BR][136];   // 17,408 B (stride 272B, 16B aligned)
    alignas(32) __nv_bfloat16 kv[WMMA_ATTN_BC][136];  //  8,704 B (stride 272B, 16B aligned)
    alignas(32) float s[WMMA_ATTN_BR][36];            //  9,216 B (stride 144B, 16B aligned)
    alignas(32) __nv_bfloat16 p[WMMA_ATTN_BR][40];    //  5,120 B (stride  80B, 16B aligned)
    alignas(32) float o[WMMA_ATTN_BR][132];           // 33,792 B (stride 528B, 16B aligned)
    alignas(32) float m_row[WMMA_ATTN_BR];            //    256 B
    alignas(32) float l_row[WMMA_ATTN_BR];            //    256 B
    alignas(32) float rescale_row[WMMA_ATTN_BR];      //    256 B
};

// WMMA starts at row multiples of 16 and column multiples of 16 elements.
static_assert(alignof(WmmaAttnSmem) >= 32);
static_assert(offsetof(WmmaAttnSmem, q) % 32 == 0 && offsetof(WmmaAttnSmem, kv) % 32 == 0);
static_assert(offsetof(WmmaAttnSmem, s) % 32 == 0 && offsetof(WmmaAttnSmem, p) % 32 == 0);
static_assert(offsetof(WmmaAttnSmem, o) % 32 == 0);

__global__ void wmma_bidirectional_flash_attn_d128_kernel(
    const __nv_bfloat16* __restrict__ q,        // [total_tokens, num_q_heads * 128]
    const __nv_bfloat16* __restrict__ k,        // [total_tokens, num_kv_heads * 128]
    const __nv_bfloat16* __restrict__ v,        // [total_tokens, num_kv_heads * 128]
    __nv_bfloat16* __restrict__ out,            // [total_tokens, num_q_heads * 128]
    const int* __restrict__ d_seq_offsets,      // optional [batch_size + 1]
    const int* __restrict__ d_tile_seq_idx,     // optional [num_q_tiles]
    const int* __restrict__ d_tile_q_offset,    // optional [num_q_tiles]
    int fixed_seq_len,
    int num_q_heads,
    int num_kv_heads,
    float sm_scale
) {
    extern __shared__ __align__(32) uint8_t raw_smem[];
    WmmaAttnSmem* smem = reinterpret_cast<WmmaAttnSmem*>(raw_smem);

    int seq_start = 0;
    int seq_end = fixed_seq_len;
    int q_start = blockIdx.x * WMMA_ATTN_BR;

    if (d_tile_seq_idx != nullptr) {
        int b = d_tile_seq_idx[blockIdx.x];
        seq_start = d_seq_offsets[b];
        seq_end = d_seq_offsets[b + 1];
        q_start = seq_start + d_tile_q_offset[blockIdx.x];
    } else if (d_seq_offsets != nullptr) {
        seq_start = d_seq_offsets[0];
        seq_end = d_seq_offsets[1];
        q_start = seq_start + blockIdx.x * WMMA_ATTN_BR;
    }

    if (q_start >= seq_end) return;

    int tid = threadIdx.x; // 0..127 (4 warps)
    int warp = tid >> 5;
    int lane = tid & 31;
    int qh = blockIdx.y;
    int group_size = num_q_heads / num_kv_heads;
    int kvh = qh / group_size;

    int q_valid_rows = seq_end - q_start;
    if (q_valid_rows > WMMA_ATTN_BR) q_valid_rows = WMMA_ATTN_BR;

    // 1. Load Q tile [64, 128] into smem (vectorized uint4 = 8 BF16 elements per load)
    //    64 rows * 16 uint4/row = 1024 uint4 loads across 128 threads -> 8 loads/thread
    const uint4 zero_u4 = make_uint4(0, 0, 0, 0);
    for (int idx = tid; idx < WMMA_ATTN_BR * 16; idx += 128) {
        int r = idx >> 4;
        int vec = idx & 15; // 0..15 -> col = vec * 8
        uint4* dst = reinterpret_cast<uint4*>(&smem->q[r][vec * 8]);
        if (r < q_valid_rows) {
            int64_t g_off = ((int64_t)(q_start + r) * num_q_heads + qh) * 128 + vec * 8;
            *dst = *reinterpret_cast<const uint4*>(&q[g_off]);
        } else {
            *dst = zero_u4;
        }
    }

    // Initialize online softmax state
    if (tid < WMMA_ATTN_BR) {
        smem->m_row[tid] = -INFINITY;
        smem->l_row[tid] = 0.0f;
        smem->rescale_row[tid] = 0.0f;
    }
    __syncthreads();

    // 2. Main K/V tile loop
    for (int k_pos = seq_start; k_pos < seq_end; k_pos += WMMA_ATTN_BC) {
        int tile_len = seq_end - k_pos;
        if (tile_len > WMMA_ATTN_BC) tile_len = WMMA_ATTN_BC;

        // Load K tile [32, 128] into smem->kv (32 * 16 = 512 uint4 loads -> 4 loads/thread)
        for (int idx = tid; idx < WMMA_ATTN_BC * 16; idx += 128) {
            int r = idx >> 4;
            int vec = idx & 15;
            uint4* dst = reinterpret_cast<uint4*>(&smem->kv[r][vec * 8]);
            if (r < tile_len) {
                int64_t g_off = ((int64_t)(k_pos + r) * num_kv_heads + kvh) * 128 + vec * 8;
                *dst = *reinterpret_cast<const uint4*>(&k[g_off]);
            } else {
                *dst = zero_u4;
            }
        }
        __syncthreads();

        // WMMA: S[w*16..+16, 0..32] = Q[w*16..+16, 0..128] @ K[0..32, 0..128]^T
        {
            wmma::fragment<wmma::accumulator, 16, 16, 16, float> s_frag0;
            wmma::fragment<wmma::accumulator, 16, 16, 16, float> s_frag1;
            wmma::fill_fragment(s_frag0, 0.0f);
            wmma::fill_fragment(s_frag1, 0.0f);

            int q_row_base = warp * 16;
            #pragma unroll
            for (int kd = 0; kd < 128; kd += 16) {
                wmma::fragment<wmma::matrix_a, 16, 16, 16, __nv_bfloat16, wmma::row_major> q_frag;
                wmma::fragment<wmma::matrix_b, 16, 16, 16, __nv_bfloat16, wmma::col_major> k_frag0;
                wmma::fragment<wmma::matrix_b, 16, 16, 16, __nv_bfloat16, wmma::col_major> k_frag1;

                wmma::load_matrix_sync(q_frag, &smem->q[q_row_base][kd], 136);
                wmma::load_matrix_sync(k_frag0, &smem->kv[0][kd], 136);
                wmma::load_matrix_sync(k_frag1, &smem->kv[16][kd], 136);

                wmma::mma_sync(s_frag0, q_frag, k_frag0, s_frag0);
                wmma::mma_sync(s_frag1, q_frag, k_frag1, s_frag1);
            }
            wmma::store_matrix_sync(&smem->s[q_row_base][0], s_frag0, 36, wmma::mem_row_major);
            wmma::store_matrix_sync(&smem->s[q_row_base][16], s_frag1, 36, wmma::mem_row_major);
        }
        __syncthreads();

        // Overlap: Load V tile into smem->kv AND compute exact FP32 online softmax on smem->s
        for (int idx = tid; idx < WMMA_ATTN_BC * 16; idx += 128) {
            int r = idx >> 4;
            int vec = idx & 15;
            uint4* dst = reinterpret_cast<uint4*>(&smem->kv[r][vec * 8]);
            if (r < tile_len) {
                int64_t g_off = ((int64_t)(k_pos + r) * num_kv_heads + kvh) * 128 + vec * 8;
                *dst = *reinterpret_cast<const uint4*>(&v[g_off]);
            } else {
                *dst = zero_u4;
            }
        }

        if (tid < WMMA_ATTN_BR) {
            int r = tid;
            float m_old = smem->m_row[r];
            float tile_max = m_old;
            // Fixed bounds let ptxas keep all scores in registers. Mask the last
            // partial tile before computing the maximum, including negative logits.
            float scaled[WMMA_ATTN_BC];
            #pragma unroll
            for (int c = 0; c < WMMA_ATTN_BC; ++c) {
                float val = c < tile_len ? smem->s[r][c] * sm_scale : -INFINITY;
                scaled[c] = val;
                if (isnan(val) || val > tile_max) {
                    tile_max = val;
                }
            }
            float rescale = (k_pos == seq_start || (m_old == -INFINITY && !isnan(tile_max)))
                ? 0.0f
                : expf(m_old - tile_max);
            smem->rescale_row[r] = rescale;

            float row_sum = 0.0f;
            __nv_bfloat16 zero_bf = __float2bfloat16(0.0f);
            #pragma unroll
            for (int c = 0; c < WMMA_ATTN_BC; ++c) {
                if (c < tile_len) {
                    float w_val = (tile_max == -INFINITY) ? 0.0f : expf(scaled[c] - tile_max);
                    row_sum += w_val;
                    smem->p[r][c] = __float2bfloat16(w_val);
                } else {
                    smem->p[r][c] = zero_bf;
                }
            }
            smem->l_row[r] = smem->l_row[r] * rescale + row_sum;
            smem->m_row[r] = tile_max;
        }
        __syncthreads();

        // Rescale warp's own 16 rows of smem->o in-place before WMMA accumulate (no extra block barrier)
        int q_row_base = warp * 16;
        if (k_pos > seq_start) {
            // 16 rows * 32 float4/row = 512 float4 across 32 lanes -> 16 float4/lane
            for (int idx = lane; idx < 16 * 32; idx += 32) {
                int r = q_row_base + (idx >> 5);
                int c4 = (idx & 31) * 4;
                float sc = smem->rescale_row[r];
                float4* ptr = reinterpret_cast<float4*>(&smem->o[r][c4]);
                float4 cur = *ptr;
                cur.x *= sc;
                cur.y *= sc;
                cur.z *= sc;
                cur.w *= sc;
                *ptr = cur;
            }
            __syncwarp();
        }

        // WMMA: O[w*16..+16, dt*16..+16] += P[w*16..+16, 0..32] @ V[0..32, dt*16..+16]
        {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, __nv_bfloat16, wmma::row_major> p_frag0;
            wmma::fragment<wmma::matrix_a, 16, 16, 16, __nv_bfloat16, wmma::row_major> p_frag1;
            wmma::load_matrix_sync(p_frag0, &smem->p[q_row_base][0], 40);
            wmma::load_matrix_sync(p_frag1, &smem->p[q_row_base][16], 40);

            #pragma unroll
            for (int dt = 0; dt < 128; dt += 16) {
                wmma::fragment<wmma::accumulator, 16, 16, 16, float> o_frag;
                if (k_pos == seq_start) {
                    wmma::fill_fragment(o_frag, 0.0f);
                } else {
                    wmma::load_matrix_sync(o_frag, &smem->o[q_row_base][dt], 132, wmma::mem_row_major);
                }
                wmma::fragment<wmma::matrix_b, 16, 16, 16, __nv_bfloat16, wmma::row_major> v_frag0;
                wmma::fragment<wmma::matrix_b, 16, 16, 16, __nv_bfloat16, wmma::row_major> v_frag1;
                wmma::load_matrix_sync(v_frag0, &smem->kv[0][dt], 136);
                wmma::load_matrix_sync(v_frag1, &smem->kv[16][dt], 136);

                wmma::mma_sync(o_frag, p_frag0, v_frag0, o_frag);
                wmma::mma_sync(o_frag, p_frag1, v_frag1, o_frag);
                wmma::store_matrix_sync(&smem->o[q_row_base][dt], o_frag, 132, wmma::mem_row_major);
            }
        }
        __syncthreads();
    }

    // 3. Finalize O / l_row and write BF16 output (explicit NaN propagation)
    const __nv_bfloat16 nan_bf16 = __float2bfloat16(NAN);
    for (int idx = tid; idx < q_valid_rows * 128; idx += 128) {
        int r = idx >> 7;
        int d = idx & 127;
        float l_val = smem->l_row[r];
        int64_t out_off = ((int64_t)(q_start + r) * num_q_heads + qh) * 128 + d;
        if (!isfinite(l_val) || l_val <= 0.0f) {
            out[out_off] = nan_bf16;
        } else {
            out[out_off] = __float2bfloat16(smem->o[r][d] / l_val);
        }
    }
}

// ---------------------------------------------------------------------------
// 5. SwiGLU & Residual Add (CUDA-Graph compatible via optional d_seq_len)
// ---------------------------------------------------------------------------

__global__ void swiglu_bf16_kernel(
    const __nv_bfloat16* gate,
    const __nv_bfloat16* __restrict__ up,
    __nv_bfloat16* out,
    const int* __restrict__ d_seq_len,
    int fixed_seq_len,
    int dim
) {
    int active_rows = d_seq_len ? *d_seq_len : fixed_seq_len;
    int64_t numel = (int64_t)active_rows * dim;
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t stride = (int64_t)gridDim.x * blockDim.x;
    for (int64_t i = idx; i < numel; i += stride) {
        float g = __bfloat162float(gate[i]);
        float u = __bfloat162float(up[i]);
        float silu = g / (1.0f + expf(-g));
        out[i] = __float2bfloat16(silu * u);
    }
}

__global__ void swiglu_interleaved_absmax_bf16_kernel(
    const __nv_bfloat16* __restrict__ gate_up, // [active_rows, 2 * dim] = [gate | up] per row
    __nv_bfloat16* __restrict__ out,           // [active_rows, dim]
    uint32_t* __restrict__ out_absmax_bits,    // optional [1] atomicMax(|out|)
    const int* __restrict__ d_seq_len,
    int fixed_seq_len,
    int dim
) {
    int active_rows = d_seq_len ? *d_seq_len : fixed_seq_len;
    int64_t numel = (int64_t)active_rows * dim;
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t stride = (int64_t)gridDim.x * blockDim.x;
    int64_t two_dim = (int64_t)dim * 2;
    float local_max = 0.0f;

    for (int64_t i = idx; i < numel; i += stride) {
        int64_t row = i / dim;
        int64_t col = i - row * dim;
        int64_t base = row * two_dim + col;
        float g = __bfloat162float(gate_up[base]);
        float u = __bfloat162float(gate_up[base + dim]);
        float silu = g / (1.0f + expf(-g));
        __nv_bfloat16 ov = __float2bfloat16(silu * u);
        out[i] = ov;
        if (out_absmax_bits) {
            float av = fabsf(__bfloat162float(ov));
            if (isnan(av) || av > local_max) local_max = av;
        }
    }

    if (out_absmax_bits) {
        local_max = warp_reduce_max(local_max);
        __shared__ float smem[32];
        int lane = threadIdx.x & 31;
        int warp = threadIdx.x >> 5;
        if (lane == 0) smem[warp] = local_max;
        __syncthreads();
        if (warp == 0) {
            int num_warps = blockDim.x >> 5;
            float val = (lane < num_warps) ? smem[lane] : 0.0f;
            val = warp_reduce_max(val);
            if (lane == 0) {
                uint32_t bits = isnan(val) ? 0x7fc00000u : __float_as_uint(val);
                atomicMax(out_absmax_bits, bits);
            }
        }
    }
}

__global__ void residual_add_bf16_kernel(
    __nv_bfloat16* __restrict__ dst,
    const __nv_bfloat16* __restrict__ src,
    const int* __restrict__ d_seq_len,
    int fixed_seq_len,
    int dim
) {
    int active_rows = d_seq_len ? *d_seq_len : fixed_seq_len;
    int64_t numel = (int64_t)active_rows * dim;
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t stride = (int64_t)gridDim.x * blockDim.x;
    for (int64_t i = idx; i < numel; i += stride) {
        float v = __bfloat162float(dst[i]) + __bfloat162float(src[i]);
        dst[i] = __float2bfloat16(v);
    }
}

// ---------------------------------------------------------------------------
// 6. cuBLASLt Cached Heuristic Engine + CUDA Graph Cache
// ---------------------------------------------------------------------------

struct AlgoKey {
    int kind; // 0 = FP8, 1 = NVFP4
    int m_pad;
    int n;
    int k;
    bool operator==(const AlgoKey& o) const {
        return kind == o.kind && m_pad == o.m_pad && n == o.n && k == o.k;
    }
};

struct AlgoKeyHash {
    size_t operator()(const AlgoKey& x) const {
        size_t h = (size_t)x.kind;
        h = h * 1315423911u ^ (size_t)x.m_pad;
        h = h * 1315423911u ^ (size_t)x.n;
        h = h * 1315423911u ^ (size_t)x.k;
        return h;
    }
};

struct CachedAlgo {
    cublasLtMatmulAlgo_t algo;
    size_t workspace_size;
};

struct SgCudaCtx {
    cublasLtHandle_t lt;
    cudaStream_t stream;
    bool register_attention;
    std::unordered_map<AlgoKey, CachedAlgo, AlgoKeyHash> algo_cache;
    std::unordered_map<int, cudaGraphExec_t> graph_cache;
};

static bool is_graph_bucket(int m) {
    return m > 0 && m <= 2304 && m % 64 == 0;
}

static int get_or_cache_algo(
    SgCudaCtx* ctx,
    const AlgoKey& key,
    cublasLtMatmulDesc_t desc,
    cublasLtMatrixLayout_t layB,
    cublasLtMatrixLayout_t layA,
    cublasLtMatrixLayout_t layC,
    const void* alpha_ptr,
    const void* b_ptr,
    const void* a_ptr,
    const void* beta_ptr,
    void* c_ptr,
    void* workspace,
    size_t ws_bytes,
    cublasLtMatmulAlgo_t* out_algo
) {
    auto it = ctx->algo_cache.find(key);
    if (it != ctx->algo_cache.end() && it->second.workspace_size <= ws_bytes) {
        *out_algo = it->second.algo;
        return 0;
    }
    cublasLtMatmulPreference_t pref = nullptr;
    cublasStatus_t st = cublasLtMatmulPreferenceCreate(&pref);
    if (st != CUBLAS_STATUS_SUCCESS) return 10000 + (int)st;
    st = cublasLtMatmulPreferenceSetAttribute(
        pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws_bytes, sizeof(ws_bytes)
    );
    if (st != CUBLAS_STATUS_SUCCESS) {
        cublasLtMatmulPreferenceDestroy(pref);
        return 10000 + (int)st;
    }
    // A split-K reduction can change BF16 rounding when the same rows are
    // evaluated in another batch. Keep autotuning within single-pass GEMMs.
    const uint32_t no_reduction = CUBLASLT_REDUCTION_SCHEME_NONE;
    st = cublasLtMatmulPreferenceSetAttribute(
        pref, CUBLASLT_MATMUL_PREF_REDUCTION_SCHEME_MASK, &no_reduction, sizeof(no_reduction)
    );
    if (st != CUBLAS_STATUS_SUCCESS) {
        cublasLtMatmulPreferenceDestroy(pref);
        return 10000 + (int)st;
    }
    constexpr int MAX_CANDIDATES = 16;
    cublasLtMatmulHeuristicResult_t heurs[MAX_CANDIDATES] = {};
    int ret_algos = 0;
    st = cublasLtMatmulAlgoGetHeuristic(
        ctx->lt, desc, layB, layA, layC, layC, pref, MAX_CANDIDATES, heurs, &ret_algos
    );
    cublasLtMatmulPreferenceDestroy(pref);
    if (st != CUBLAS_STATUS_SUCCESS) return 10000 + (int)st;

    int best_idx = -1;
    for (int i = 0; i < ret_algos; ++i) {
        if (heurs[i].state == CUBLAS_STATUS_SUCCESS && heurs[i].workspaceSize <= ws_bytes) {
            best_idx = i;
            break;
        }
    }
    if (best_idx < 0) {
        return 10099;
    }

    // Long eager inputs on GB10 paid hundreds of milliseconds per new size
    // for little steady-state gain. Cache the first viable heuristic there.
    const bool tune = !ctx->register_attention || is_graph_bucket(key.m_pad);
    cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusNone;
    bool can_autotune = tune && (ret_algos > 1)
        && (cudaStreamIsCapturing(ctx->stream, &cap_status) == cudaSuccess)
        && (cap_status == cudaStreamCaptureStatusNone);
    if (can_autotune) {
        cudaEvent_t ev_start = nullptr, ev_stop = nullptr;
        if (cudaEventCreate(&ev_start) == cudaSuccess && cudaEventCreate(&ev_stop) == cudaSuccess) {
            float best_ms = 1e30f;
            int tuned_idx = best_idx;
            for (int i = 0; i < ret_algos; ++i) {
                if (heurs[i].state != CUBLAS_STATUS_SUCCESS || heurs[i].workspaceSize > ws_bytes) {
                    continue;
                }
                // 1 warmup launch
                cublasStatus_t wst = cublasLtMatmul(
                    ctx->lt, desc, alpha_ptr, b_ptr, layB, a_ptr, layA, beta_ptr,
                    c_ptr, layC, c_ptr, layC, &heurs[i].algo, workspace, ws_bytes, ctx->stream
                );
                if (wst != CUBLAS_STATUS_SUCCESS) continue;
                if (cudaEventRecord(ev_start, ctx->stream) != cudaSuccess) break;
                bool ok = true;
                for (int r = 0; r < 3; ++r) {
                    if (cublasLtMatmul(
                        ctx->lt, desc, alpha_ptr, b_ptr, layB, a_ptr, layA, beta_ptr,
                        c_ptr, layC, c_ptr, layC, &heurs[i].algo, workspace, ws_bytes, ctx->stream
                    ) != CUBLAS_STATUS_SUCCESS) {
                        ok = false;
                        break;
                    }
                }
                if (!ok) continue;
                if (cudaEventRecord(ev_stop, ctx->stream) != cudaSuccess) break;
                if (cudaEventSynchronize(ev_stop) != cudaSuccess) {
                    (void)cudaGetLastError();
                    break;
                }
                float ms = 0.0f;
                if (cudaEventElapsedTime(&ms, ev_start, ev_stop) == cudaSuccess && ms > 0.0f && ms < best_ms) {
                    best_ms = ms;
                    tuned_idx = i;
                }
            }
            best_idx = tuned_idx;
        }
        if (ev_start) (void)cudaEventDestroy(ev_start);
        if (ev_stop) (void)cudaEventDestroy(ev_stop);
        // Clear any sticky CUDA error left by a rejected autotune candidate or event call.
        (void)cudaGetLastError();
    }

    // Keep CUDA Graph bucket heuristics pinned across eviction so capture never hits a miss.
    try {
        if (ctx->algo_cache.size() >= 1024) {
            for (auto iter = ctx->algo_cache.begin(); iter != ctx->algo_cache.end(); ) {
                if (!is_graph_bucket(iter->first.m_pad)) {
                    iter = ctx->algo_cache.erase(iter);
                } else {
                    ++iter;
                }
            }
        }
        ctx->algo_cache[key] = CachedAlgo{heurs[best_idx].algo, heurs[best_idx].workspaceSize};
    } catch (...) {
        // Proceed uncached on host OOM rather than unwinding across extern "C".
    }
    *out_algo = heurs[best_idx].algo;
    return 0;
}

// ---------------------------------------------------------------------------
// 7. C FFI exports for Rust
// ---------------------------------------------------------------------------

extern "C" {

int sg_cuda_init(void** out_ctx, int* attention) {
    if (!attention || *attention < 0 || *attention > 2) return (int)cudaErrorInvalidValue;
    cudaError_t err = cudaSetDevice(0);
    if (err != cudaSuccess) return (int)err;

    // 0 = auto. Only change the default for the device family tested on hardware.
    if (*attention == 0) {
        int major = 0, minor = 0;
        err = cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, 0);
        if (err != cudaSuccess) return (int)err;
        err = cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, 0);
        if (err != cudaSuccess) return (int)err;
        *attention = (major == 12 && minor == 1) ? 2 : 1;
    }
    bool use_mma = *attention == 2;
    const void* kernel = use_mma ? (const void*)sg_attn::attention_d128<false>
                                 : (const void*)wmma_bidirectional_flash_attn_d128_kernel;
    const size_t dynamic_bytes = use_mma ? 0 : sizeof(WmmaAttnSmem);
    if (!use_mma) {
        err = cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                   (int)dynamic_bytes);
        if (err != cudaSuccess) return (int)err;
    }

    if (getenv("STREAMLINE_GUARD_PROFILE")) {
        cudaFuncAttributes attr{};
        int resident = 0;
        err = cudaFuncGetAttributes(&attr, kernel);
        if (err != cudaSuccess) return (int)err;
        err = cudaOccupancyMaxActiveBlocksPerMultiprocessor(
            &resident, kernel, 128, dynamic_bytes);
        if (err != cudaSuccess) return (int)err;
        fprintf(stderr, "%s shared_bytes=%zu registers_per_thread=%d local_bytes_per_thread=%zu max_blocks_per_sm=%d\n",
            use_mma ? "MMA" : "WMMA", dynamic_bytes + attr.sharedSizeBytes, attr.numRegs, attr.localSizeBytes, resident);
    }

    SgCudaCtx* ctx = new (std::nothrow) SgCudaCtx();
    if (!ctx) return (int)cudaErrorMemoryAllocation;
    ctx->lt = nullptr;
    ctx->stream = nullptr;
    ctx->register_attention = use_mma;

    err = cudaStreamCreateWithFlags(&ctx->stream, cudaStreamNonBlocking);
    if (err != cudaSuccess) {
        delete ctx;
        return (int)err;
    }
    cublasStatus_t st = cublasLtCreate(&ctx->lt);
    if (st != CUBLAS_STATUS_SUCCESS) {
        cudaStreamDestroy(ctx->stream);
        delete ctx;
        return 10000 + (int)st;
    }
    *out_ctx = (void*)ctx;
    return 0;
}

void sg_cuda_destroy(void* raw_ctx) {
    if (!raw_ctx) return;
    SgCudaCtx* ctx = (SgCudaCtx*)raw_ctx;
    if (ctx->stream) (void)cudaStreamSynchronize(ctx->stream);
    (void)cudaDeviceSynchronize();
    for (auto& kv : ctx->graph_cache) {
        if (kv.second) (void)cudaGraphExecDestroy(kv.second);
    }
    ctx->graph_cache.clear();
    if (ctx->lt) cublasLtDestroy(ctx->lt);
    if (ctx->stream) cudaStreamDestroy(ctx->stream);
    delete ctx;
}

int sg_cuda_malloc(void** ptr, size_t bytes) {
    return (int)cudaMalloc(ptr, bytes);
}

int sg_cuda_free(void* ptr) {
    if (!ptr) return 0;
    return (int)cudaFree(ptr);
}

int sg_cuda_memcpy_h2d(void* dst, const void* src, size_t bytes) {
    return (int)cudaMemcpy(dst, src, bytes, cudaMemcpyHostToDevice);
}

int sg_cuda_memcpy_h2d_async(void* raw_ctx, void* dst, const void* src, size_t bytes) {
    if (!raw_ctx) return (int)cudaErrorInvalidValue;
    SgCudaCtx* ctx = (SgCudaCtx*)raw_ctx;
    return (int)cudaMemcpyAsync(dst, src, bytes, cudaMemcpyHostToDevice, ctx->stream);
}

int sg_cuda_memcpy_d2h(void* dst, const void* src, size_t bytes) {
    return (int)cudaMemcpy(dst, src, bytes, cudaMemcpyDeviceToHost);
}

int sg_cuda_sync(void* raw_ctx) {
    if (!raw_ctx) return (int)cudaDeviceSynchronize();
    SgCudaCtx* ctx = (SgCudaCtx*)raw_ctx;
    return (int)cudaStreamSynchronize(ctx->stream);
}

int sg_cuda_sync_device(void) {
    return (int)cudaDeviceSynchronize();
}

int sg_cuda_mem_info(size_t* free_bytes, size_t* total_bytes) {
    return (int)cudaMemGetInfo(free_bytes, total_bytes);
}

int sg_graph_has(void* raw_ctx, int bucket) {
    if (!raw_ctx) return 0;
    SgCudaCtx* ctx = (SgCudaCtx*)raw_ctx;
    return ctx->graph_cache.find(bucket) != ctx->graph_cache.end() ? 1 : 0;
}

int sg_graph_begin_capture(void* raw_ctx) {
    if (!raw_ctx) return (int)cudaErrorInvalidValue;
    SgCudaCtx* ctx = (SgCudaCtx*)raw_ctx;
    cudaError_t err = cudaStreamBeginCapture(ctx->stream, cudaStreamCaptureModeThreadLocal);
    if (err != cudaSuccess) {
        (void)cudaGetLastError();
    }
    return (int)err;
}

int sg_graph_end_capture(void* raw_ctx, int bucket) {
    if (!raw_ctx || bucket <= 0) return (int)cudaErrorInvalidValue;
    SgCudaCtx* ctx = (SgCudaCtx*)raw_ctx;
    cudaGraph_t graph = nullptr;
    cudaError_t err = cudaStreamEndCapture(ctx->stream, &graph);
    if (err != cudaSuccess) {
        if (graph) (void)cudaGraphDestroy(graph);
        (void)cudaGetLastError();
        return (int)err;
    }
    cudaGraphExec_t exec = nullptr;
    err = cudaGraphInstantiate(&exec, graph, 0);
    (void)cudaGraphDestroy(graph);
    if (err != cudaSuccess) {
        if (exec) (void)cudaGraphExecDestroy(exec);
        (void)cudaGetLastError();
        return (int)err;
    }
    try {
        auto it = ctx->graph_cache.find(bucket);
        if (it != ctx->graph_cache.end()) {
            if (it->second) (void)cudaGraphExecDestroy(it->second);
            it->second = exec;
        } else {
            ctx->graph_cache[bucket] = exec;
        }
    } catch (...) {
        (void)cudaGraphExecDestroy(exec);
        return (int)cudaErrorMemoryAllocation;
    }
    return 0;
}

void sg_graph_abort_capture(void* raw_ctx) {
    if (!raw_ctx) return;
    SgCudaCtx* ctx = (SgCudaCtx*)raw_ctx;
    cudaStreamCaptureStatus status = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(ctx->stream, &status) == cudaSuccess && status != cudaStreamCaptureStatusNone) {
        cudaGraph_t graph = nullptr;
        (void)cudaStreamEndCapture(ctx->stream, &graph);
        if (graph) (void)cudaGraphDestroy(graph);
    }
    // Always clear sticky thread-local CUDA error so eager fallback starts clean.
    (void)cudaGetLastError();
}

int sg_graph_launch(void* raw_ctx, int bucket) {
    if (!raw_ctx) return (int)cudaErrorInvalidValue;
    SgCudaCtx* ctx = (SgCudaCtx*)raw_ctx;
    auto it = ctx->graph_cache.find(bucket);
    if (it == ctx->graph_cache.end() || !it->second) {
        return (int)cudaErrorInvalidValue;
    }
    return (int)cudaGraphLaunch(it->second, ctx->stream);
}

int sg_quant_bf16_to_fp8(
    void* raw_ctx,
    const void* x_bf16,
    void* d_absmax_bits,
    void* out_fp8,
    void* out_act_scale,
    const void* d_seq_len,
    int seq_len,
    int m_pad,
    int in_dim,
    int source,
    float input_scale
) {
    if (!raw_ctx || seq_len <= 0 || m_pad < seq_len || in_dim <= 0 || (in_dim & 7) != 0
            || (m_pad & 15) != 0 || source < sg_quant::Values || source > sg_quant::GateUp
            || (source == sg_quant::GateUp && !(input_scale > 0.0f))) {
        return (int)cudaErrorInvalidValue;
    }
    SgCudaCtx* ctx = (SgCudaCtx*)raw_ctx;
    int64_t grid_numel = (int64_t)m_pad * in_dim;
    int threads = 256;

    if (source == sg_quant::Values && input_scale == 0.0f) {
        cudaError_t err = cudaMemsetAsync(d_absmax_bits, 0, sizeof(uint32_t), ctx->stream);
        if (err != cudaSuccess) return (int)err;
        int blocks1 = calc_grid_blocks(grid_numel, threads);
        if (blocks1 > 1024) blocks1 = 1024;
        absmax_bf16_kernel<<<blocks1, threads, 0, ctx->stream>>>(
            (const __nv_bfloat16*)x_bf16, (uint32_t*)d_absmax_bits, (const int*)d_seq_len, seq_len, in_dim
        );
        err = cudaGetLastError();
        if (err != cudaSuccess) return (int)err;
    }

    dim3 grid((in_dim / 8 + threads - 1) / threads, std::min(m_pad, 65535));
    auto kernel = source == sg_quant::GateUp ? sg_quant::fp8<true> : sg_quant::fp8<false>;
    kernel<<<grid, threads, 0, ctx->stream>>>(
        (const __nv_bfloat16*)x_bf16,
        (const uint32_t*)d_absmax_bits,
        (uint2*)out_fp8,
        (float*)out_act_scale,
        (const int*)d_seq_len,
        seq_len,
        m_pad,
        in_dim,
        input_scale
    );
    return (int)cudaGetLastError();
}

int sg_quant_bf16_to_nvfp4(
    void* raw_ctx,
    const void* x_bf16,
    void* d_absmax_bits,
    void* out_fp4,
    void* out_scales_sw,
    void* out_act_scale_2,
    const void* d_seq_len,
    int seq_len,
    int m_pad,
    int in_dim,
    int source,
    float input_scale
) {
    if (!raw_ctx || seq_len <= 0 || m_pad < seq_len || in_dim < 64 || (in_dim & 63) != 0
            || (m_pad & 127) != 0 || source < sg_quant::Values || source > sg_quant::GateUp
            || (source == sg_quant::GateUp && !(input_scale > 0.0f))) {
        return (int)cudaErrorInvalidValue;
    }
    SgCudaCtx* ctx = (SgCudaCtx*)raw_ctx;
    int threads = 256;

    if (source == sg_quant::Values && input_scale == 0.0f) {
        cudaError_t err = cudaMemsetAsync(d_absmax_bits, 0, sizeof(uint32_t), ctx->stream);
        if (err != cudaSuccess) return (int)err;
        int64_t grid_numel = (int64_t)m_pad * in_dim;
        int blocks1 = calc_grid_blocks(grid_numel, threads);
        if (blocks1 > 1024) blocks1 = 1024;
        absmax_bf16_kernel<<<blocks1, threads, 0, ctx->stream>>>(
            (const __nv_bfloat16*)x_bf16, (uint32_t*)d_absmax_bits, (const int*)d_seq_len, seq_len, in_dim
        );
        err = cudaGetLastError();
        if (err != cudaSuccess) return (int)err;
    }

    threads = 128;
    dim3 grid((in_dim / 16 + threads - 1) / threads, std::min(m_pad, 65535));
    auto kernel = source == sg_quant::GateUp ? sg_quant::nvfp4<true> : sg_quant::nvfp4<false>;
    kernel<<<grid, threads, 0, ctx->stream>>>(
        (const __nv_bfloat16*)x_bf16,
        (const uint32_t*)d_absmax_bits,
        (uint2*)out_fp4,
        (__nv_fp8_e4m3*)out_scales_sw,
        (float*)out_act_scale_2,
        (const int*)d_seq_len,
        seq_len,
        m_pad,
        in_dim,
        input_scale
    );
    return (int)cudaGetLastError();
}

int sg_gemm_fp8_lt(
    void* raw_ctx,
    const void* a_fp8,
    const void* d_act_scale,
    const void* b_fp8,
    const void* d_weight_scale,
    void* c_bf16,
    int m_pad,
    int n,
    int k,
    void* workspace,
    size_t ws_bytes
) {
    if (!raw_ctx || m_pad <= 0 || n <= 0 || k <= 0 || (m_pad & 15) != 0 || (n & 7) != 0 || (k & 15) != 0) {
        return (int)cudaErrorInvalidValue;
    }
    SgCudaCtx* ctx = (SgCudaCtx*)raw_ctx;

    cublasLtMatmulDesc_t desc = nullptr;
    cublasLtMatrixLayout_t layB = nullptr, layA = nullptr, layC = nullptr;
    cublasStatus_t st;
    int rc = 0;

    st = cublasLtMatmulDescCreate(&desc, CUBLAS_COMPUTE_32F, CUDA_R_32F);
    if (st != CUBLAS_STATUS_SUCCESS) { rc = 10000 + (int)st; goto cleanup; }

    {
        cublasOperation_t opT = CUBLAS_OP_T, opN = CUBLAS_OP_N;
        st = cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSA, &opT, sizeof(opT));
        if (st != CUBLAS_STATUS_SUCCESS) { rc = 10000 + (int)st; goto cleanup; }
        st = cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSB, &opN, sizeof(opN));
        if (st != CUBLAS_STATUS_SUCCESS) { rc = 10000 + (int)st; goto cleanup; }
        st = cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &d_weight_scale, sizeof(d_weight_scale));
        if (st != CUBLAS_STATUS_SUCCESS) { rc = 10000 + (int)st; goto cleanup; }
        st = cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &d_act_scale, sizeof(d_act_scale));
        if (st != CUBLAS_STATUS_SUCCESS) { rc = 10000 + (int)st; goto cleanup; }
    }

    st = cublasLtMatrixLayoutCreate(&layB, CUDA_R_8F_E4M3, k, n, k);
    if (st != CUBLAS_STATUS_SUCCESS) { rc = 10000 + (int)st; goto cleanup; }
    st = cublasLtMatrixLayoutCreate(&layA, CUDA_R_8F_E4M3, k, m_pad, k);
    if (st != CUBLAS_STATUS_SUCCESS) { rc = 10000 + (int)st; goto cleanup; }
    st = cublasLtMatrixLayoutCreate(&layC, CUDA_R_16BF, n, m_pad, n);
    if (st != CUBLAS_STATUS_SUCCESS) { rc = 10000 + (int)st; goto cleanup; }

    {
        const float alpha = 1.0f;
        const float beta = 0.0f;
        cublasLtMatmulAlgo_t algo;
        AlgoKey key{0, m_pad, n, k};
        rc = get_or_cache_algo(
            ctx, key, desc, layB, layA, layC,
            &alpha, b_fp8, a_fp8, &beta, c_bf16, workspace, ws_bytes, &algo
        );
        if (rc != 0) goto cleanup;

        st = cublasLtMatmul(
            ctx->lt, desc,
            &alpha,
            b_fp8, layB,
            a_fp8, layA,
            &beta,
            c_bf16, layC,
            c_bf16, layC,
            &algo,
            workspace, ws_bytes,
            ctx->stream
        );
        if (st != CUBLAS_STATUS_SUCCESS) rc = 10000 + (int)st;
    }

cleanup:
    if (layC) cublasLtMatrixLayoutDestroy(layC);
    if (layA) cublasLtMatrixLayoutDestroy(layA);
    if (layB) cublasLtMatrixLayoutDestroy(layB);
    if (desc) cublasLtMatmulDescDestroy(desc);
    return rc;
}

int sg_gemm_nvfp4_lt(
    void* raw_ctx,
    const void* a_fp4,
    const void* a_scales_sw,
    const void* d_act_scale_2,
    const void* b_fp4,
    const void* b_scales_sw,
    float weight_scale_2,
    void* d_alpha_beta,
    void* c_bf16,
    int m_pad,
    int n,
    int k,
    void* workspace,
    size_t ws_bytes
) {
    if (!raw_ctx || m_pad <= 0 || n <= 0 || k < 64 || (k & 63) != 0 || (m_pad & 63) != 0 || (n & 127) != 0) {
        return (int)cudaErrorInvalidValue;
    }
    SgCudaCtx* ctx = (SgCudaCtx*)raw_ctx;

    compute_nvfp4_alpha_beta_kernel<<<1, 1, 0, ctx->stream>>>(
        (const float*)d_act_scale_2, weight_scale_2, (float*)d_alpha_beta
    );
    cudaError_t cerr = cudaGetLastError();
    if (cerr != cudaSuccess) return (int)cerr;

    cublasLtMatmulDesc_t desc = nullptr;
    cublasLtMatrixLayout_t layB = nullptr, layA = nullptr, layC = nullptr;
    cublasStatus_t st;
    int rc = 0;

    st = cublasLtMatmulDescCreate(&desc, CUBLAS_COMPUTE_32F, CUDA_R_32F);
    if (st != CUBLAS_STATUS_SUCCESS) { rc = 10000 + (int)st; goto cleanup; }

    {
        cublasOperation_t opT = CUBLAS_OP_T, opN = CUBLAS_OP_N;
        cublasLtPointerMode_t pmode = CUBLASLT_POINTER_MODE_DEVICE;
        cublasLtMatmulMatrixScale_t smode = CUBLASLT_MATMUL_MATRIX_SCALE_VEC16_UE4M3;

        st = cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSA, &opT, sizeof(opT));
        if (st != CUBLAS_STATUS_SUCCESS) { rc = 10000 + (int)st; goto cleanup; }
        st = cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSB, &opN, sizeof(opN));
        if (st != CUBLAS_STATUS_SUCCESS) { rc = 10000 + (int)st; goto cleanup; }
        st = cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_POINTER_MODE, &pmode, sizeof(pmode));
        if (st != CUBLAS_STATUS_SUCCESS) { rc = 10000 + (int)st; goto cleanup; }
        st = cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_A_SCALE_MODE, &smode, sizeof(smode));
        if (st != CUBLAS_STATUS_SUCCESS) { rc = 10000 + (int)st; goto cleanup; }
        st = cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_B_SCALE_MODE, &smode, sizeof(smode));
        if (st != CUBLAS_STATUS_SUCCESS) { rc = 10000 + (int)st; goto cleanup; }
        st = cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &b_scales_sw, sizeof(b_scales_sw));
        if (st != CUBLAS_STATUS_SUCCESS) { rc = 10000 + (int)st; goto cleanup; }
        st = cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &a_scales_sw, sizeof(a_scales_sw));
        if (st != CUBLAS_STATUS_SUCCESS) { rc = 10000 + (int)st; goto cleanup; }
    }

    st = cublasLtMatrixLayoutCreate(&layB, CUDA_R_4F_E2M1, k, n, k);
    if (st != CUBLAS_STATUS_SUCCESS) { rc = 10000 + (int)st; goto cleanup; }
    st = cublasLtMatrixLayoutCreate(&layA, CUDA_R_4F_E2M1, k, m_pad, k);
    if (st != CUBLAS_STATUS_SUCCESS) { rc = 10000 + (int)st; goto cleanup; }
    st = cublasLtMatrixLayoutCreate(&layC, CUDA_R_16BF, n, m_pad, n);
    if (st != CUBLAS_STATUS_SUCCESS) { rc = 10000 + (int)st; goto cleanup; }

    {
        const float* d_alpha = (const float*)d_alpha_beta;
        const float* d_beta = d_alpha + 1;
        cublasLtMatmulAlgo_t algo;
        AlgoKey key{1, m_pad, n, k};
        rc = get_or_cache_algo(
            ctx, key, desc, layB, layA, layC,
            d_alpha, b_fp4, a_fp4, d_beta, c_bf16, workspace, ws_bytes, &algo
        );
        if (rc != 0) goto cleanup;

        st = cublasLtMatmul(
            ctx->lt, desc,
            d_alpha,
            b_fp4, layB,
            a_fp4, layA,
            d_beta,
            c_bf16, layC,
            c_bf16, layC,
            &algo,
            workspace, ws_bytes,
            ctx->stream
        );
        if (st != CUBLAS_STATUS_SUCCESS) rc = 10000 + (int)st;
    }

cleanup:
    if (layC) cublasLtMatrixLayoutDestroy(layC);
    if (layA) cublasLtMatrixLayoutDestroy(layA);
    if (layB) cublasLtMatrixLayoutDestroy(layB);
    if (desc) cublasLtMatmulDescDestroy(desc);
    return rc;
}

// A scale matrix selects NVFP4. FP8 needs only the global activation scale.
int sg_rmsnorm_quant_4096(
    void* raw_ctx, void* x, const void* delta, const void* w,
    void* out, void* scales, void* out_scale, const void* d_seq_len,
    int rows, int m_pad, float eps, float scale
) {
    if (!raw_ctx || !x || !w || !out || !out_scale || rows <= 0 || rows > m_pad ||
        m_pad % 128 != 0 || !isfinite(scale) || scale <= 0 || !isfinite(eps) || eps <= 0)
        return (int)cudaErrorInvalidValue;
    SgCudaCtx* ctx = (SgCudaCtx*)raw_ctx;
    auto kernel = scales ? rmsnorm_quant_4096<true> : rmsnorm_quant_4096<false>;
    kernel<<<m_pad, 256, 0, ctx->stream>>>(
        (__nv_bfloat16*)x, (const __nv_bfloat16*)delta, (const __nv_bfloat16*)w,
        (uint2*)out, (__nv_fp8_e4m3*)scales, (float*)out_scale,
        (const int*)d_seq_len, rows, eps, scale
    );
    return (int)cudaGetLastError();
}

int sg_rmsnorm_fused_bf16(
    void* raw_ctx,
    void* x,
    const void* delta,
    const void* w,
    void* out,
    void* out_absmax_bits,
    const void* d_seq_len,
    int grid_rows,
    int hidden_size,
    float eps
) {
    if (!raw_ctx || grid_rows <= 0 || hidden_size <= 0) return (int)cudaErrorInvalidValue;
    SgCudaCtx* ctx = (SgCudaCtx*)raw_ctx;
    if (hidden_size == 4096 && !out_absmax_bits) {
        auto kernel = delta ? rmsnorm_4096<true> : rmsnorm_4096<false>;
        kernel<<<grid_rows, 256, 0, ctx->stream>>>(
            (__nv_bfloat16*)x, (const __nv_bfloat16*)delta, (const __nv_bfloat16*)w,
            (__nv_bfloat16*)out, (const int*)d_seq_len, eps
        );
        return (int)cudaGetLastError();
    }
    if (out_absmax_bits) {
        cudaError_t err = cudaMemsetAsync(out_absmax_bits, 0, sizeof(uint32_t), ctx->stream);
        if (err != cudaSuccess) return (int)err;
    }
    int threads = 256;
    rmsnorm_fused_bf16_kernel<<<grid_rows, threads, 0, ctx->stream>>>(
        (__nv_bfloat16*)x,
        (const __nv_bfloat16*)delta,
        (const __nv_bfloat16*)w,
        (__nv_bfloat16*)out,
        (uint32_t*)out_absmax_bits,
        (const int*)d_seq_len,
        grid_rows,
        hidden_size,
        eps
    );
    return (int)cudaGetLastError();
}

int sg_split_qkv_yarn_rope_l4(
    void* raw_ctx,
    const void* qkv,
    void* q_out,
    void* k_out,
    void* v_out,
    const float* inv_freq,
    const void* d_pos_ids,
    const void* d_seq_len,
    int grid_rows,
    int num_q_heads,
    int num_kv_heads,
    int head_dim,
    float mscale,
    float l4_beta,
    float orig_max_pos
) {
    if (!raw_ctx || grid_rows <= 0 || num_q_heads <= 0 || num_kv_heads <= 0 || head_dim <= 0 || (head_dim & 1) != 0 || orig_max_pos <= 0.0f) {
        return (int)cudaErrorInvalidValue;
    }
    SgCudaCtx* ctx = (SgCudaCtx*)raw_ctx;
    const bool decision = num_q_heads == 32 && num_kv_heads == 8 && head_dim == 128;
    auto kernel = decision ? split_qkv_yarn_rope_l4_kernel<true> : split_qkv_yarn_rope_l4_kernel<false>;
    kernel<<<grid_rows, decision ? 512 : 256, 0, ctx->stream>>>(
        (const __nv_bfloat16*)qkv,
        (__nv_bfloat16*)q_out,
        (__nv_bfloat16*)k_out,
        (__nv_bfloat16*)v_out,
        inv_freq,
        (const int*)d_pos_ids,
        (const int*)d_seq_len,
        grid_rows,
        num_q_heads,
        num_kv_heads,
        head_dim,
        mscale,
        l4_beta,
        orig_max_pos
    );
    return (int)cudaGetLastError();
}

int sg_yarn_rope_l4(
    void* raw_ctx,
    void* q,
    void* k,
    const float* inv_freq,
    const void* d_pos_ids,
    const void* d_seq_len,
    int grid_rows,
    int num_q_heads,
    int num_kv_heads,
    int head_dim,
    float mscale,
    float l4_beta,
    float orig_max_pos
) {
    if (!raw_ctx || grid_rows <= 0 || num_q_heads <= 0 || num_kv_heads <= 0 || head_dim <= 0 || (head_dim & 1) != 0 || orig_max_pos <= 0.0f) {
        return (int)cudaErrorInvalidValue;
    }
    SgCudaCtx* ctx = (SgCudaCtx*)raw_ctx;
    int threads = 256;
    yarn_rope_l4_kernel<<<grid_rows, threads, 0, ctx->stream>>>(
        (__nv_bfloat16*)q,
        (__nv_bfloat16*)k,
        inv_freq,
        (const int*)d_pos_ids,
        (const int*)d_seq_len,
        grid_rows,
        num_q_heads,
        num_kv_heads,
        head_dim,
        mscale,
        l4_beta,
        orig_max_pos
    );
    return (int)cudaGetLastError();
}

int sg_bidirectional_flash_attn(
    void* raw_ctx,
    const void* q,
    const void* k,
    const void* v,
    void* out,
    const void* d_seq_offsets,
    const void* d_tile_seq_idx,
    const void* d_tile_q_offset,
    int num_q_tiles,
    int fixed_seq_len,
    int num_q_heads,
    int num_kv_heads,
    float sm_scale,
    const void* residual,
    void* gathered,
    int readouts
) {
    if (!raw_ctx || num_q_tiles <= 0 || fixed_seq_len <= 0 || num_q_heads <= 0 || num_kv_heads <= 0 || (num_q_heads % num_kv_heads) != 0) {
        return (int)cudaErrorInvalidValue;
    }
    SgCudaCtx* ctx = (SgCudaCtx*)raw_ctx;
    if (readouts < 0 || readouts > fixed_seq_len || (readouts > 1 && !d_seq_offsets)
            || (readouts && (!ctx->register_attention || !residual || !gathered ||
                             residual == gathered || gathered == out || residual == out))) {
        return (int)cudaErrorInvalidValue;
    }
    dim3 grid(readouts ? readouts : num_q_tiles, num_q_heads);
    if (ctx->register_attention) {
        auto kernel = readouts ? sg_attn::attention_d128<true> : sg_attn::attention_d128<false>;
        kernel<<<grid, 128, 0, ctx->stream>>>(
            (const __nv_bfloat16*)q, (const __nv_bfloat16*)k, (const __nv_bfloat16*)v,
            (__nv_bfloat16*)out, (const int*)d_seq_offsets, (const int*)d_tile_seq_idx,
            (const int*)d_tile_q_offset, fixed_seq_len, num_q_heads, num_kv_heads, sm_scale);
        if (readouts) {
            cudaError_t err = cudaGetLastError();
            if (err != cudaSuccess) return (int)err;
            sg_attn::gather_residuals<<<readouts, 256, 0, ctx->stream>>>(
                (const __nv_bfloat16*)residual, (__nv_bfloat16*)gathered,
                (const int*)d_seq_offsets, fixed_seq_len, num_q_heads);
        }
        return (int)cudaGetLastError();
    }
    wmma_bidirectional_flash_attn_d128_kernel<<<grid, 128, sizeof(WmmaAttnSmem), ctx->stream>>>(
        (const __nv_bfloat16*)q,
        (const __nv_bfloat16*)k,
        (const __nv_bfloat16*)v,
        (__nv_bfloat16*)out,
        (const int*)d_seq_offsets,
        (const int*)d_tile_seq_idx,
        (const int*)d_tile_q_offset,
        fixed_seq_len,
        num_q_heads,
        num_kv_heads,
        sm_scale
    );
    return (int)cudaGetLastError();
}

int sg_swiglu_bf16(
    void* raw_ctx,
    const void* gate,
    const void* up,
    void* out,
    const void* d_seq_len,
    int grid_rows,
    int dim
) {
    if (!raw_ctx || grid_rows <= 0 || dim <= 0) return (int)cudaErrorInvalidValue;
    SgCudaCtx* ctx = (SgCudaCtx*)raw_ctx;
    int threads = 256;
    int blocks = calc_grid_blocks((int64_t)grid_rows * dim, threads);
    swiglu_bf16_kernel<<<blocks, threads, 0, ctx->stream>>>(
        (const __nv_bfloat16*)gate,
        (const __nv_bfloat16*)up,
        (__nv_bfloat16*)out,
        (const int*)d_seq_len,
        grid_rows,
        dim
    );
    return (int)cudaGetLastError();
}

int sg_swiglu_interleaved_absmax_bf16(
    void* raw_ctx,
    const void* gate_up,
    void* out,
    void* out_absmax_bits,
    const void* d_seq_len,
    int grid_rows,
    int dim
) {
    if (!raw_ctx || grid_rows <= 0 || dim <= 0) return (int)cudaErrorInvalidValue;
    SgCudaCtx* ctx = (SgCudaCtx*)raw_ctx;
    if (out_absmax_bits) {
        cudaError_t err = cudaMemsetAsync(out_absmax_bits, 0, sizeof(uint32_t), ctx->stream);
        if (err != cudaSuccess) return (int)err;
    }
    int threads = 256;
    int blocks = calc_grid_blocks((int64_t)grid_rows * dim, threads);
    if (blocks > 2048) blocks = 2048;
    swiglu_interleaved_absmax_bf16_kernel<<<blocks, threads, 0, ctx->stream>>>(
        (const __nv_bfloat16*)gate_up,
        (__nv_bfloat16*)out,
        (uint32_t*)out_absmax_bits,
        (const int*)d_seq_len,
        grid_rows,
        dim
    );
    return (int)cudaGetLastError();
}

int sg_residual_add_bf16(
    void* raw_ctx,
    void* dst,
    const void* src,
    const void* d_seq_len,
    int grid_rows,
    int dim
) {
    if (!raw_ctx || grid_rows <= 0 || dim <= 0) return (int)cudaErrorInvalidValue;
    SgCudaCtx* ctx = (SgCudaCtx*)raw_ctx;
    int threads = 256;
    int blocks = calc_grid_blocks((int64_t)grid_rows * dim, threads);
    residual_add_bf16_kernel<<<blocks, threads, 0, ctx->stream>>>(
        (__nv_bfloat16*)dst,
        (const __nv_bfloat16*)src,
        (const int*)d_seq_len,
        grid_rows,
        dim
    );
    return (int)cudaGetLastError();
}

} // extern "C"
