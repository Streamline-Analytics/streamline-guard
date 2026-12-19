#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cublas_v2.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>

// Standard NVIDIA ModelOpt / Blackwell FP4 E2M1 lookup table (sign bit 3, exp 2:1, mantissa 0)
__device__ __constant__ float E2M1_LUT[16] = {
     0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
    -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
};

static inline int calc_grid_blocks(int64_t total_work, int threads) {
    int64_t blocks = (total_work + threads - 1) / threads;
    if (blocks > 65535) blocks = 65535;
    return (int)blocks;
}

// ---------------------------------------------------------------------------
// 1. Dequantization kernels: packed FP8 / NVFP4 weights -> shared BF16 scratch
// ---------------------------------------------------------------------------

__global__ void dequant_fp8_to_bf16_kernel(
    const __nv_fp8_e4m3* __restrict__ w_fp8,
    float weight_scale,
    __nv_bfloat16* __restrict__ out_bf16,
    int64_t numel
) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t stride = (int64_t)gridDim.x * blockDim.x;
    for (int64_t i = idx; i < numel; i += stride) {
        float v = (float)w_fp8[i] * weight_scale;
        out_bf16[i] = __float2bfloat16(v);
    }
}

__global__ void dequant_nvfp4_to_bf16_kernel(
    const uint8_t* __restrict__ w_u8,            // [out_dim, in_dim / 2]
    const __nv_fp8_e4m3* __restrict__ w_scale,   // [out_dim, in_dim / 16]
    float weight_scale_2,
    __nv_bfloat16* __restrict__ out_bf16,        // [out_dim, in_dim]
    int out_dim,
    int in_dim
) {
    int half_in = in_dim >> 1;
    int scale_cols = in_dim >> 4;
    int64_t total_bytes = (int64_t)out_dim * half_in;
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t stride = (int64_t)gridDim.x * blockDim.x;

    for (int64_t b = idx; b < total_bytes; b += stride) {
        int row = (int)(b / half_in);
        int byte_col = (int)(b % half_in);
        int col0 = byte_col << 1;
        int blk = col0 >> 4; // block of 16 elements along in_dim

        uint8_t packed = w_u8[b];
        float s = (float)w_scale[(int64_t)row * scale_cols + blk] * weight_scale_2;

        float v0 = E2M1_LUT[packed & 0x0F] * s;
        float v1 = E2M1_LUT[(packed >> 4) & 0x0F] * s;

        int64_t out_base = (int64_t)row * in_dim + col0;
        out_bf16[out_base]     = __float2bfloat16(v0);
        out_bf16[out_base + 1] = __float2bfloat16(v1);
    }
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

    // Llama-4 query attention scaling: 1 + beta * ln(1 + floor(pos / orig_max_pos))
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
//
//    Each block has ATTN_BLOCK_Q = 8 warps (256 threads), handling 8 query
//    tokens simultaneously while sharing K/V tiles (ATTN_TILE_K = 16) in
//    shared memory (only 8 KiB smem -> high SM occupancy, zero register spill).
//    Each warp (32 lanes) owns 1 query token (4 elements of head_dim=128 per lane)
//    and computes Q*K^T dot products via pure warp-shuffle allreduce with ZERO
//    __syncthreads() inside the key tile loop.
//    Propagates NaN explicitly (fails closed) instead of silently zeroing.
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
    int tid = threadIdx.x;            // 0..255
    int warp = tid >> 5;              // 0..7 (query index within block)
    int lane = tid & 31;              // 0..31 (owns d = lane*4 .. lane*4+3)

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

    int load_row_off = tid >> 7;      // 0 or 1 (256 threads load 2 rows of 128 in parallel)
    int load_col = tid & 127;         // 0..127

    for (int k_start = 0; k_start < seq_len; k_start += ATTN_TILE_K) {
        int tile_len = seq_len - k_start;
        if (tile_len > ATTN_TILE_K) tile_len = ATTN_TILE_K;

        // Cooperative load of K and V tile (2 rows per step)
        for (int t = load_row_off; t < tile_len; t += 2) {
            int64_t kv_off = ((int64_t)(k_start + t) * num_kv_heads + kvh) * 128 + load_col;
            k_smem[t][load_col] = k[kv_off];
            v_smem[t][load_col] = v[kv_off];
        }
        __syncthreads();

        if (q_valid) {
            float scores[ATTN_TILE_K];
            float tile_max = m_max;

            // Warp-local Q*K^T dot products: ZERO __syncthreads()!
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
            // Propagate NaN explicitly so host fails closed instead of silently zeroing corrupted heads.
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
// 6. C FFI exports for Rust
// ---------------------------------------------------------------------------

extern "C" {

int sg_cuda_init(cublasHandle_t* out_handle) {
    cudaError_t err = cudaSetDevice(0);
    if (err != cudaSuccess) return (int)err;
    cublasStatus_t st = cublasCreate(out_handle);
    if (st != CUBLAS_STATUS_SUCCESS) return 10000 + (int)st;
    cublasSetMathMode(*out_handle, CUBLAS_DEFAULT_MATH);
    return 0;
}

void sg_cuda_destroy(cublasHandle_t handle) {
    if (handle) cublasDestroy(handle);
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

int sg_dequant_fp8_to_bf16(
    const void* w_fp8,
    float weight_scale,
    void* out_bf16,
    int64_t numel
) {
    if (numel <= 0) return (int)cudaErrorInvalidValue;
    int threads = 256;
    int blocks = calc_grid_blocks(numel, threads);
    dequant_fp8_to_bf16_kernel<<<blocks, threads>>>(
        (const __nv_fp8_e4m3*)w_fp8, weight_scale, (__nv_bfloat16*)out_bf16, numel
    );
    return (int)cudaGetLastError();
}

int sg_dequant_nvfp4_to_bf16(
    const void* w_u8,
    const void* w_scale,
    float weight_scale_2,
    void* out_bf16,
    int out_dim,
    int in_dim
) {
    if (out_dim <= 0 || in_dim < 16 || (in_dim & 15) != 0) {
        return (int)cudaErrorInvalidValue;
    }
    int64_t total_bytes = (int64_t)out_dim * (in_dim >> 1);
    int threads = 256;
    int blocks = calc_grid_blocks(total_bytes, threads);
    dequant_nvfp4_to_bf16_kernel<<<blocks, threads>>>(
        (const uint8_t*)w_u8,
        (const __nv_fp8_e4m3*)w_scale,
        weight_scale_2,
        (__nv_bfloat16*)out_bf16,
        out_dim,
        in_dim
    );
    return (int)cudaGetLastError();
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

// Row-major C[M, N] = A[M, K] * B[N, K]^T
// In column-major cuBLAS: C_col[N, M] = B_col[K, N]^T * A_col[K, M]
int sg_gemm_bf16(
    cublasHandle_t handle,
    const void* a_row_mk,
    const void* b_row_nk,
    void* c_row_mn,
    int m,
    int n,
    int k
) {
    if (m <= 0 || n <= 0 || k <= 0) return (int)cudaErrorInvalidValue;
    const float alpha = 1.0f;
    const float beta = 0.0f;
    cublasStatus_t st = cublasGemmEx(
        handle,
        CUBLAS_OP_T,
        CUBLAS_OP_N,
        n, m, k,
        &alpha,
        b_row_nk, CUDA_R_16BF, k,
        a_row_mk, CUDA_R_16BF, k,
        &beta,
        c_row_mn, CUDA_R_16BF, n,
        CUBLAS_COMPUTE_32F,
        CUBLAS_GEMM_DEFAULT_TENSOR_OP
    );
    return (st == CUBLAS_STATUS_SUCCESS) ? 0 : (10000 + (int)st);
}

} // extern "C"
