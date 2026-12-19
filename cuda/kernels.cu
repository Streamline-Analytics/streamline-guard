#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_fp4.h>
#include <cublas_v2.h>
#include <cublasLt.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <new>
#include <unordered_map>

static inline int calc_grid_blocks(int64_t total_work, int threads) {
    int64_t blocks = (total_work + threads - 1) / threads;
    if (blocks > 65535) blocks = 65535;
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
//    100% GPU-resident (zero host-device syncs!).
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
    int64_t numel
) {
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
            // For non-negative IEEE-754 floats (including +Inf and quiet NaN 0x7fc00000),
            // unsigned integer max preserves numeric ordering and propagates Inf/NaN.
            uint32_t bits = isnan(val) ? 0x7fc00000u : __float_as_uint(val);
            atomicMax(out_absmax_bits, bits);
        }
    }
}

__global__ void quant_bf16_to_fp8_kernel(
    const __nv_bfloat16* __restrict__ x,        // [seq_len, in_dim]
    const uint32_t* __restrict__ absmax_bits,   // [1]
    __nv_fp8_e4m3* __restrict__ out_fp8,        // [m_pad, in_dim]
    float* __restrict__ out_act_scale,          // [1]
    int seq_len,
    int m_pad,
    int in_dim
) {
    float absmax = __uint_as_float(*absmax_bits);
    float scale = isfinite(absmax) ? fmaxf(absmax / 448.0f, 1e-12f) : NAN;
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        *out_act_scale = scale;
    }
    float inv_scale = 1.0f / scale;

    int64_t active_numel = (int64_t)seq_len * in_dim;
    int64_t total_numel = (int64_t)m_pad * in_dim;
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t stride = (int64_t)gridDim.x * blockDim.x;
    __nv_fp8_e4m3 zero_fp8 = __nv_fp8_e4m3(0.0f);

    for (int64_t i = idx; i < total_numel; i += stride) {
        if (i < active_numel) {
            float v = __bfloat162float(x[i]) * inv_scale;
            out_fp8[i] = __nv_fp8_e4m3(v);
        } else {
            out_fp8[i] = zero_fp8;
        }
    }
}

__global__ void quant_bf16_to_nvfp4_swizzled_kernel(
    const __nv_bfloat16* __restrict__ x,          // [seq_len, in_dim]
    const uint32_t* __restrict__ absmax_bits,     // [1]
    uint8_t* __restrict__ out_fp4,                // [m_pad, in_dim / 2]
    __nv_fp8_e4m3* __restrict__ out_scales_sw,    // [m_pad, k_blocks_pad] swizzled 128x4
    float* __restrict__ out_act_scale_2,          // [1]
    int seq_len,
    int m_pad,
    int in_dim
) {
    float absmax = __uint_as_float(*absmax_bits);
    float s2 = isfinite(absmax) ? fmaxf(absmax / (6.0f * 448.0f), 1e-12f) : NAN;
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        *out_act_scale_2 = s2;
    }

    int k_blocks = in_dim >> 4;
    int k_blocks_pad = (k_blocks + 3) & ~3;
    int half_in = in_dim >> 1;
    int64_t total_blocks = (int64_t)m_pad * k_blocks_pad;

    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t stride = (int64_t)gridDim.x * blockDim.x;
    __nv_fp8_e4m3 zero_fp8 = __nv_fp8_e4m3(0.0f);

    for (int64_t b_idx = idx; b_idx < total_blocks; b_idx += stride) {
        int m = (int)(b_idx / k_blocks_pad);
        int blk = (int)(b_idx % k_blocks_pad);
        size_t sw_off = swizzled_scale_offset(m, blk, k_blocks_pad);

        if (m >= seq_len || blk >= k_blocks) {
            out_scales_sw[sw_off] = zero_fp8;
            if (blk < k_blocks) {
                uint8_t* dst = out_fp4 + (int64_t)m * half_in + blk * 8;
                #pragma unroll
                for (int j = 0; j < 8; ++j) dst[j] = 0;
            }
            continue;
        }

        const __nv_bfloat16* src = x + (int64_t)m * in_dim + (blk << 4);
        float vals[16];
        float blk_max = 0.0f;
        #pragma unroll
        for (int j = 0; j < 16; ++j) {
            float v = __bfloat162float(src[j]);
            vals[j] = v;
            float av = fabsf(v);
            if (isnan(av) || av > blk_max) blk_max = av;
        }

        float raw_blk_scale = (isfinite(blk_max) && isfinite(s2))
            ? fminf(blk_max / (6.0f * s2), 448.0f)
            : NAN;
        __nv_fp8_e4m3 blk_scale_fp8 = __nv_fp8_e4m3(raw_blk_scale);
        out_scales_sw[sw_off] = blk_scale_fp8;

        float eff_scale = (float)blk_scale_fp8 * s2;
        float inv_eff = (eff_scale > 0.0f) ? (1.0f / eff_scale) : 0.0f;

        uint8_t* dst = out_fp4 + (int64_t)m * half_in + blk * 8;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            float2 pair = make_float2(vals[2 * j] * inv_eff, vals[2 * j + 1] * inv_eff);
            dst[j] = (uint8_t)__nv_cvt_float2_to_fp4x2(pair, __NV_E2M1, cudaRoundNearest);
        }
    }
}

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
// ---------------------------------------------------------------------------

__device__ __forceinline__ float warp_reduce_sum(float val) {
    for (int offset = 16; offset > 0; offset >>= 1) {
        val += __shfl_down_sync(0xffffffff, val, offset);
    }
    return val;
}

__device__ __forceinline__ float warp_allreduce_sum(float val) {
    for (int offset = 16; offset > 0; offset >>= 1) {
        val += __shfl_xor_sync(0xffffffff, val, offset);
    }
    return val;
}

__global__ void rmsnorm_bf16_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ w,
    __nv_bfloat16* __restrict__ out,
    int hidden_size,
    float eps
) {
    int row = blockIdx.x;
    const __nv_bfloat16* x_row = x + (int64_t)row * hidden_size;
    __nv_bfloat16* out_row = out + (int64_t)row * hidden_size;

    float sum_sq = 0.0f;
    for (int i = threadIdx.x; i < hidden_size; i += blockDim.x) {
        float v = __bfloat162float(x_row[i]);
        sum_sq += v * v;
    }

    sum_sq = warp_reduce_sum(sum_sq);
    __shared__ float smem[32];
    int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;
    if (lane == 0) smem[warp] = sum_sq;
    __syncthreads();

    if (warp == 0) {
        int num_warps = blockDim.x >> 5;
        float total = (lane < num_warps) ? smem[lane] : 0.0f;
        total = warp_reduce_sum(total);
        if (lane == 0) {
            smem[0] = rsqrtf(total / (float)hidden_size + eps);
        }
    }
    __syncthreads();
    float inv_rms = smem[0];

    for (int i = threadIdx.x; i < hidden_size; i += blockDim.x) {
        float v = __bfloat162float(x_row[i]) * inv_rms * __bfloat162float(w[i]);
        out_row[i] = __float2bfloat16(v);
    }
}

// ---------------------------------------------------------------------------
// 3. NeoX YaRN RoPE + Ministral 3 Llama-4 Query Scaling
// ---------------------------------------------------------------------------

__global__ void yarn_rope_l4_kernel(
    __nv_bfloat16* __restrict__ q,          // [seq_len, num_q_heads * head_dim]
    __nv_bfloat16* __restrict__ k,          // [seq_len, num_kv_heads * head_dim]
    const float* __restrict__ inv_freq,     // [head_dim / 2]
    int seq_len,
    int num_q_heads,
    int num_kv_heads,
    int head_dim,
    float mscale,
    float l4_beta,
    float orig_max_pos
) {
    int pos = blockIdx.x;
    if (pos >= seq_len) return;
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
            int64_t base = ((int64_t)pos * num_q_heads + h) * head_dim;
            float x0 = __bfloat162float(q[base + d]);
            float x1 = __bfloat162float(q[base + d + half]);
            float y0 = (x0 * c - x1 * s) * q_scale;
            float y1 = (x1 * c + x0 * s) * q_scale;
            q[base + d]        = __float2bfloat16(y0);
            q[base + d + half] = __float2bfloat16(y1);
        } else {
            int kh = h - num_q_heads;
            int64_t base = ((int64_t)pos * num_kv_heads + kh) * head_dim;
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
// 4. Q-Tiled Warp-per-Query Bidirectional GQA FlashAttention (head_dim == 128)
// ---------------------------------------------------------------------------

#define ATTN_BLOCK_Q 8
#define ATTN_TILE_K 16

__global__ void bidirectional_flash_attn_d128_kernel(
    const __nv_bfloat16* __restrict__ q,   // [seq_len, num_q_heads * 128]
    const __nv_bfloat16* __restrict__ k,   // [seq_len, num_kv_heads * 128]
    const __nv_bfloat16* __restrict__ v,   // [seq_len, num_kv_heads * 128]
    __nv_bfloat16* __restrict__ out,       // [seq_len, num_q_heads * 128]
    int seq_len,
    int num_q_heads,
    int num_kv_heads,
    float sm_scale
) {
    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;

    int q_pos = blockIdx.x * ATTN_BLOCK_Q + warp;
    int qh = blockIdx.y;
    int group_size = num_q_heads / num_kv_heads;
    int kvh = qh / group_size;

    bool q_valid = (q_pos < seq_len);
    int d_base = lane * 4;

    float q0 = 0.0f, q1 = 0.0f, q2 = 0.0f, q3 = 0.0f;
    if (q_valid) {
        int64_t q_off = ((int64_t)q_pos * num_q_heads + qh) * 128 + d_base;
        q0 = __bfloat162float(q[q_off + 0]) * sm_scale;
        q1 = __bfloat162float(q[q_off + 1]) * sm_scale;
        q2 = __bfloat162float(q[q_off + 2]) * sm_scale;
        q3 = __bfloat162float(q[q_off + 3]) * sm_scale;
    }

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    float m_max = -INFINITY;
    float l_sum = 0.0f;

    __shared__ __nv_bfloat16 k_smem[ATTN_TILE_K][128];
    __shared__ __nv_bfloat16 v_smem[ATTN_TILE_K][128];

    int load_row_off = tid >> 7;
    int load_col = tid & 127;

    for (int k_start = 0; k_start < seq_len; k_start += ATTN_TILE_K) {
        int tile_len = seq_len - k_start;
        if (tile_len > ATTN_TILE_K) tile_len = ATTN_TILE_K;

        for (int t = load_row_off; t < tile_len; t += 2) {
            int64_t kv_off = ((int64_t)(k_start + t) * num_kv_heads + kvh) * 128 + load_col;
            k_smem[t][load_col] = k[kv_off];
            v_smem[t][load_col] = v[kv_off];
        }
        __syncthreads();

        if (q_valid) {
            float scores[ATTN_TILE_K];
            float tile_max = m_max;

            for (int t = 0; t < tile_len; ++t) {
                float p = q0 * __bfloat162float(k_smem[t][d_base + 0])
                        + q1 * __bfloat162float(k_smem[t][d_base + 1])
                        + q2 * __bfloat162float(k_smem[t][d_base + 2])
                        + q3 * __bfloat162float(k_smem[t][d_base + 3]);
                float s = warp_allreduce_sum(p);
                scores[t] = s;
                if (isnan(s) || s > tile_max) {
                    tile_max = s;
                }
            }

            float rescale = (k_start == 0) ? 0.0f : expf(m_max - tile_max);
            acc0 *= rescale;
            acc1 *= rescale;
            acc2 *= rescale;
            acc3 *= rescale;
            l_sum *= rescale;

            for (int t = 0; t < tile_len; ++t) {
                float w = expf(scores[t] - tile_max);
                l_sum += w;
                acc0 += w * __bfloat162float(v_smem[t][d_base + 0]);
                acc1 += w * __bfloat162float(v_smem[t][d_base + 1]);
                acc2 += w * __bfloat162float(v_smem[t][d_base + 2]);
                acc3 += w * __bfloat162float(v_smem[t][d_base + 3]);
            }
            m_max = tile_max;
        }
        __syncthreads();
    }

    if (q_valid) {
        int64_t out_off = ((int64_t)q_pos * num_q_heads + qh) * 128 + d_base;
        if (!isfinite(l_sum) || l_sum <= 0.0f) {
            __nv_bfloat16 nan_bf16 = __float2bfloat16(NAN);
            out[out_off + 0] = nan_bf16;
            out[out_off + 1] = nan_bf16;
            out[out_off + 2] = nan_bf16;
            out[out_off + 3] = nan_bf16;
        } else {
            float inv_l = 1.0f / l_sum;
            out[out_off + 0] = __float2bfloat16(acc0 * inv_l);
            out[out_off + 1] = __float2bfloat16(acc1 * inv_l);
            out[out_off + 2] = __float2bfloat16(acc2 * inv_l);
            out[out_off + 3] = __float2bfloat16(acc3 * inv_l);
        }
    }
}

// ---------------------------------------------------------------------------
// 5. SwiGLU & Residual Add
// ---------------------------------------------------------------------------

__global__ void swiglu_bf16_kernel(
    const __nv_bfloat16* gate,
    const __nv_bfloat16* __restrict__ up,
    __nv_bfloat16* out,
    int64_t numel
) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t stride = (int64_t)gridDim.x * blockDim.x;
    for (int64_t i = idx; i < numel; i += stride) {
        float g = __bfloat162float(gate[i]);
        float u = __bfloat162float(up[i]);
        float silu = g / (1.0f + expf(-g));
        out[i] = __float2bfloat16(silu * u);
    }
}

__global__ void residual_add_bf16_kernel(
    __nv_bfloat16* __restrict__ dst,
    const __nv_bfloat16* __restrict__ src,
    int64_t numel
) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t stride = (int64_t)gridDim.x * blockDim.x;
    for (int64_t i = idx; i < numel; i += stride) {
        float v = __bfloat162float(dst[i]) + __bfloat162float(src[i]);
        dst[i] = __float2bfloat16(v);
    }
}

// ---------------------------------------------------------------------------
// 6. cuBLASLt Cached Heuristic Engine (FP8 E4M3 & Blackwell NVFP4 VEC16_UE4M3)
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
    std::unordered_map<AlgoKey, CachedAlgo, AlgoKeyHash> algo_cache;
};

static int get_or_cache_algo(
    SgCudaCtx* ctx,
    const AlgoKey& key,
    cublasLtMatmulDesc_t desc,
    cublasLtMatrixLayout_t layB,
    cublasLtMatrixLayout_t layA,
    cublasLtMatrixLayout_t layC,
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
    cublasLtMatmulHeuristicResult_t heur = {};
    int ret_algos = 0;
    st = cublasLtMatmulAlgoGetHeuristic(
        ctx->lt, desc, layB, layA, layC, layC, pref, 1, &heur, &ret_algos
    );
    cublasLtMatmulPreferenceDestroy(pref);
    if (st != CUBLAS_STATUS_SUCCESS) return 10000 + (int)st;
    if (ret_algos == 0 || heur.state != CUBLAS_STATUS_SUCCESS || heur.workspaceSize > ws_bytes) {
        return 10099; // No supported heuristic algorithm available
    }

    // Cap cache size to prevent unbounded growth across arbitrary seq_len buckets.
    // Never let std::bad_alloc unwind across the extern "C" boundary.
    try {
        if (ctx->algo_cache.size() >= 1024) {
            ctx->algo_cache.clear();
        }
        ctx->algo_cache[key] = CachedAlgo{heur.algo, heur.workspaceSize};
    } catch (...) {
        // Proceed uncached on host OOM rather than unwinding across FFI.
    }
    *out_algo = heur.algo;
    return 0;
}

// ---------------------------------------------------------------------------
// 7. C FFI exports for Rust
// ---------------------------------------------------------------------------

extern "C" {

int sg_cuda_init(void** out_ctx) {
    cudaError_t err = cudaSetDevice(0);
    if (err != cudaSuccess) return (int)err;
    SgCudaCtx* ctx = new (std::nothrow) SgCudaCtx();
    if (!ctx) return (int)cudaErrorMemoryAllocation;
    ctx->lt = nullptr;
    cublasStatus_t st = cublasLtCreate(&ctx->lt);
    if (st != CUBLAS_STATUS_SUCCESS) {
        delete ctx;
        return 10000 + (int)st;
    }
    *out_ctx = (void*)ctx;
    return 0;
}

void sg_cuda_destroy(void* raw_ctx) {
    if (!raw_ctx) return;
    SgCudaCtx* ctx = (SgCudaCtx*)raw_ctx;
    // Ensure all in-flight stream-0 kernels complete before destroying the cuBLASLt handle.
    (void)cudaDeviceSynchronize();
    if (ctx->lt) cublasLtDestroy(ctx->lt);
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

int sg_cuda_memcpy_d2h(void* dst, const void* src, size_t bytes) {
    return (int)cudaMemcpy(dst, src, bytes, cudaMemcpyDeviceToHost);
}

int sg_cuda_sync(void) {
    return (int)cudaDeviceSynchronize();
}

int sg_cuda_mem_info(size_t* free_bytes, size_t* total_bytes) {
    return (int)cudaMemGetInfo(free_bytes, total_bytes);
}

int sg_quant_bf16_to_fp8(
    const void* x_bf16,
    void* d_absmax_bits,
    void* out_fp8,
    void* out_act_scale,
    int seq_len,
    int m_pad,
    int in_dim
) {
    if (seq_len <= 0 || m_pad < seq_len || in_dim <= 0 || (m_pad & 15) != 0) {
        return (int)cudaErrorInvalidValue;
    }
    cudaError_t err = cudaMemsetAsync(d_absmax_bits, 0, sizeof(uint32_t), 0);
    if (err != cudaSuccess) return (int)err;

    int64_t active_numel = (int64_t)seq_len * in_dim;
    int threads = 256;
    int blocks1 = calc_grid_blocks(active_numel, threads);
    if (blocks1 > 1024) blocks1 = 1024;
    absmax_bf16_kernel<<<blocks1, threads>>>(
        (const __nv_bfloat16*)x_bf16, (uint32_t*)d_absmax_bits, active_numel
    );
    err = cudaGetLastError();
    if (err != cudaSuccess) return (int)err;

    int64_t total_numel = (int64_t)m_pad * in_dim;
    int blocks2 = calc_grid_blocks(total_numel, threads);
    quant_bf16_to_fp8_kernel<<<blocks2, threads>>>(
        (const __nv_bfloat16*)x_bf16,
        (const uint32_t*)d_absmax_bits,
        (__nv_fp8_e4m3*)out_fp8,
        (float*)out_act_scale,
        seq_len,
        m_pad,
        in_dim
    );
    return (int)cudaGetLastError();
}

int sg_quant_bf16_to_nvfp4(
    const void* x_bf16,
    void* d_absmax_bits,
    void* out_fp4,
    void* out_scales_sw,
    void* out_act_scale_2,
    int seq_len,
    int m_pad,
    int in_dim
) {
    if (seq_len <= 0 || m_pad < seq_len || in_dim < 64 || (in_dim & 63) != 0 || (m_pad & 127) != 0) {
        return (int)cudaErrorInvalidValue;
    }
    cudaError_t err = cudaMemsetAsync(d_absmax_bits, 0, sizeof(uint32_t), 0);
    if (err != cudaSuccess) return (int)err;

    int64_t active_numel = (int64_t)seq_len * in_dim;
    int threads = 256;
    int blocks1 = calc_grid_blocks(active_numel, threads);
    if (blocks1 > 1024) blocks1 = 1024;
    absmax_bf16_kernel<<<blocks1, threads>>>(
        (const __nv_bfloat16*)x_bf16, (uint32_t*)d_absmax_bits, active_numel
    );
    err = cudaGetLastError();
    if (err != cudaSuccess) return (int)err;

    int k_blocks_pad = ((in_dim >> 4) + 3) & ~3;
    int64_t total_blocks = (int64_t)m_pad * k_blocks_pad;
    int blocks2 = calc_grid_blocks(total_blocks, threads);
    quant_bf16_to_nvfp4_swizzled_kernel<<<blocks2, threads>>>(
        (const __nv_bfloat16*)x_bf16,
        (const uint32_t*)d_absmax_bits,
        (uint8_t*)out_fp4,
        (__nv_fp8_e4m3*)out_scales_sw,
        (float*)out_act_scale_2,
        seq_len,
        m_pad,
        in_dim
    );
    return (int)cudaGetLastError();
}

// Native FP8 E4M3 x FP8 E4M3 -> BF16 Tensor Core GEMM via cuBLASLt
// Row-major C[m_pad, n] = A[m_pad, k] * B[n, k]^T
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
        cublasLtMatmulAlgo_t algo;
        AlgoKey key{0, m_pad, n, k};
        rc = get_or_cache_algo(ctx, key, desc, layB, layA, layC, ws_bytes, &algo);
        if (rc != 0) goto cleanup;

        const float alpha = 1.0f;
        const float beta = 0.0f;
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
            0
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

// Native Blackwell NVFP4 E2M1 x NVFP4 E2M1 (VEC16_UE4M3) -> BF16 Tensor Core GEMM via cuBLASLt
// Row-major C[m_pad, n] = A[m_pad, k] * B[n, k]^T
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
    if (!raw_ctx || m_pad <= 0 || n <= 0 || k < 64 || (k & 63) != 0 || (m_pad & 127) != 0 || (n & 127) != 0) {
        return (int)cudaErrorInvalidValue;
    }
    SgCudaCtx* ctx = (SgCudaCtx*)raw_ctx;

    compute_nvfp4_alpha_beta_kernel<<<1, 1>>>(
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
        cublasLtMatmulAlgo_t algo;
        AlgoKey key{1, m_pad, n, k};
        rc = get_or_cache_algo(ctx, key, desc, layB, layA, layC, ws_bytes, &algo);
        if (rc != 0) goto cleanup;

        const float* d_alpha = (const float*)d_alpha_beta;
        const float* d_beta = d_alpha + 1;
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
            0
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

int sg_rmsnorm_bf16(
    const void* x,
    const void* w,
    void* out,
    int seq_len,
    int hidden_size,
    float eps
) {
    if (seq_len <= 0 || hidden_size <= 0) return (int)cudaErrorInvalidValue;
    int threads = 256;
    rmsnorm_bf16_kernel<<<seq_len, threads>>>(
        (const __nv_bfloat16*)x, (const __nv_bfloat16*)w, (__nv_bfloat16*)out, hidden_size, eps
    );
    return (int)cudaGetLastError();
}

int sg_yarn_rope_l4(
    void* q,
    void* k,
    const float* inv_freq,
    int seq_len,
    int num_q_heads,
    int num_kv_heads,
    int head_dim,
    float mscale,
    float l4_beta,
    float orig_max_pos
) {
    if (seq_len <= 0 || num_q_heads <= 0 || num_kv_heads <= 0 || head_dim <= 0 || (head_dim & 1) != 0 || orig_max_pos <= 0.0f) {
        return (int)cudaErrorInvalidValue;
    }
    int threads = 256;
    yarn_rope_l4_kernel<<<seq_len, threads>>>(
        (__nv_bfloat16*)q,
        (__nv_bfloat16*)k,
        inv_freq,
        seq_len,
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
    const void* q,
    const void* k,
    const void* v,
    void* out,
    int seq_len,
    int num_q_heads,
    int num_kv_heads,
    float sm_scale
) {
    if (seq_len <= 0 || num_q_heads <= 0 || num_kv_heads <= 0 || (num_q_heads % num_kv_heads) != 0) {
        return (int)cudaErrorInvalidValue;
    }
    int q_blocks = (seq_len + ATTN_BLOCK_Q - 1) / ATTN_BLOCK_Q;
    dim3 grid(q_blocks, num_q_heads);
    bidirectional_flash_attn_d128_kernel<<<grid, 256>>>(
        (const __nv_bfloat16*)q,
        (const __nv_bfloat16*)k,
        (const __nv_bfloat16*)v,
        (__nv_bfloat16*)out,
        seq_len,
        num_q_heads,
        num_kv_heads,
        sm_scale
    );
    return (int)cudaGetLastError();
}

int sg_swiglu_bf16(const void* gate, const void* up, void* out, int64_t numel) {
    if (numel <= 0) return (int)cudaErrorInvalidValue;
    int threads = 256;
    int blocks = calc_grid_blocks(numel, threads);
    swiglu_bf16_kernel<<<blocks, threads>>>(
        (const __nv_bfloat16*)gate, (const __nv_bfloat16*)up, (__nv_bfloat16*)out, numel
    );
    return (int)cudaGetLastError();
}

int sg_residual_add_bf16(void* dst, const void* src, int64_t numel) {
    if (numel <= 0) return (int)cudaErrorInvalidValue;
    int threads = 256;
    int blocks = calc_grid_blocks(numel, threads);
    residual_add_bf16_kernel<<<blocks, threads>>>(
        (__nv_bfloat16*)dst, (const __nv_bfloat16*)src, numel
    );
    return (int)cudaGetLastError();
}

} // extern "C"
