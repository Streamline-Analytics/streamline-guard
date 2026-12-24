#pragma once
// A warp owns 16 queries and two 8-row halves. Four lanes share a query.
// The m16n8k16 fragments stay in registers across all 32-key tiles.
namespace sg_attn {
using bf = __nv_bfloat16;

__device__ __forceinline__ void mma(float (&d)[4], uint4 a, uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                 : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b0), "r"(b1));
}

template <bool Transpose> __device__ __forceinline__ uint4 read_tile(const bf* p) {
    uint4 t;
    unsigned ptr = __cvta_generic_to_shared(p);
    if constexpr (Transpose) {
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];"
                     : "=r"(t.x), "=r"(t.y), "=r"(t.z), "=r"(t.w)
                     : "r"(ptr));
    } else {
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                     : "=r"(t.x), "=r"(t.y), "=r"(t.z), "=r"(t.w)
                     : "r"(ptr));
    }
    return t;
}

__device__ __forceinline__ uint32_t pack_pair(float a, float b) {
    return (unsigned)__bfloat16_as_ushort(__float2bfloat16(a)) |
           ((unsigned)__bfloat16_as_ushort(__float2bfloat16(b)) << 16);
}

__device__ __forceinline__ float max_nan(float a, float b) {
    float r;
    asm("max.NaN.f32 %0,%1,%2;" : "=f"(r) : "f"(a), "f"(b));
    return r;
}

__device__ __forceinline__ void copy_kv(bf (*dest)[136], const bf* src, int stride, int rows) {
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        int r = i * 8 + (threadIdx.x >> 4);
        int c = (threadIdx.x & 15) * 8;
        unsigned dst = __cvta_generic_to_shared(&dest[r][c]);
        const bf* p = r < rows ? src + r * stride + c : src;
        asm volatile("cp.async.ca.shared.global [%0], [%1], 16, %2;" ::"r"(dst), "l"(p),
                     "r"(r < rows ? 16 : 0)
                     : "memory");
    }
}

// In the last layer the classifier needs one query per sequence. Keep the full
// key/value range and identical arithmetic, but emit a dense row per readout.
template <bool Readout>
__global__ void attention_d128(const bf* __restrict__ q, const bf* __restrict__ k, const bf* __restrict__ v,
                               bf* __restrict__ out, const int* __restrict__ offsets,
                               const int* __restrict__ tile_seq, const int* __restrict__ tile_q,
                               int fixed_len, int heads, int kv_heads, float scale) {
    // Prefetch the next key tile while both current K and V are still in use.
    __shared__ __align__(32) bf tiles[3][32][136];
    auto* ks = tiles[0];
    auto* vs = tiles[1];
    auto* next = tiles[2];
    const int seq = Readout ? int(blockIdx.x) : tile_seq ? tile_seq[blockIdx.x] : 0;
    const int start = offsets ? offsets[seq] : 0;
    const int stop = offsets ? offsets[seq + 1] : fixed_len;
    const int tile = Readout ? stop - 1 : start + (tile_seq ? tile_q[blockIdx.x] : int(blockIdx.x) * 64);
    if (tile >= stop)
        return;
    const int lane = threadIdx.x & 31;
    const int row = tile + (threadIdx.x >> 5) * 16 + (lane >> 2);
    const int col = (lane & 3) * 2;
    const int qh = blockIdx.y;
    const int kvh = qh / (heads / kv_heads);
    const int stride = kv_heads * 128;

    uint4 query[8];
#pragma unroll
    for (int h = 0; h < 8; ++h) {
        uint32_t pair[4];
#pragma unroll
        for (int a = 0; a < 4; ++a) {
            int r = row + (a & 1) * 8;
            int c = h * 16 + col + (a >> 1) * 8;
            pair[a] =
                r < stop ? *reinterpret_cast<const uint32_t*>(q + ((int64_t)r * heads + qh) * 128 + c) : 0;
        }
        query[h] = make_uint4(pair[0], pair[1], pair[2], pair[3]);
    }

    float acc[16][4] = {};
    float prev[2] = {-INFINITY, -INFINITY};
    float den[2] = {0, 0};
    copy_kv(ks, k + (int64_t)start * stride + kvh * 128, stride, stop - start);
    asm volatile("cp.async.commit_group;" ::: "memory");
    for (int pos = start; pos < stop; pos += 32) {
        const int n = min(stop - pos, 32);
        const int64_t base = ((int64_t)pos * kv_heads + kvh) * 128;
        copy_kv(vs, v + base, stride, n);
        asm volatile("cp.async.commit_group; cp.async.wait_group 1;" ::: "memory");
        __syncthreads();
        // K is ready. The previous V tile can now be reused for the next K.
        if (pos + 32 < stop)
            copy_kv(next, k + base + 32 * stride, stride, stop - pos - 32);
        // Keep the same wait depth for the last tile by committing an empty group.
        asm volatile("cp.async.commit_group;" ::: "memory");
        float s[4][4] = {};
#pragma unroll
        for (int h = 0; h < 8; ++h) {
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                const uint4 b =
                    read_tile<false>(&ks[j * 16 + (lane & 7) + (lane >> 4) * 8][h * 16 + (lane & 8)]);
                mma(s[j * 2], query[h], b.x, b.y);
                mma(s[j * 2 + 1], query[h], b.z, b.w);
            }
        }

        uint32_t p[4][2];
        float rescale[2];
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            float peaks[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
#pragma unroll
                for (int i = 0; i < 2; ++i) {
                    float& x = s[j][r * 2 + i];
                    x = j * 8 + col + i < n ? x * scale : -INFINITY;
                }
                peaks[j] = max_nan(s[j][r * 2], s[j][r * 2 + 1]);
            }
            float m = max_nan(prev[r], max_nan(max_nan(peaks[0], peaks[1]), max_nan(peaks[2], peaks[3])));
            m = max_nan(m, __shfl_xor_sync(0xffffffff, m, 1));
            m = max_nan(m, __shfl_xor_sync(0xffffffff, m, 2));
            rescale[r] = (pos == start || (prev[r] == -INFINITY && !isnan(m))) ? 0.0f : expf(prev[r] - m);
            prev[r] = m;
            float sum = 0;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                // Masked keys were set to -infinity before the maximum reduction.
                float a = m != -INFINITY ? expf(s[j][r * 2] - m) : 0.0f;
                float b = m != -INFINITY ? expf(s[j][r * 2 + 1] - m) : 0.0f;
                p[j][r] = pack_pair(a, b);
                // Preserve left-to-right summation, including the order within each pair.
#pragma unroll
                for (int t = 0; t < 4; ++t) {
                    sum += __shfl_sync(0xffffffff, a, t, 4);
                    sum += __shfl_sync(0xffffffff, b, t, 4);
                }
            }
            den[r] = den[r] * rescale[r] + sum;
        }
#pragma unroll
        for (int d = 0; d < 16; ++d) {
#pragma unroll
            for (int i = 0; i < 4; ++i)
                acc[d][i] *= rescale[i >> 1];
        }
        asm volatile("cp.async.wait_group 1;" ::: "memory");
        __syncthreads();
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const uint4 a = make_uint4(p[2 * j][0], p[2 * j][1], p[2 * j + 1][0], p[2 * j + 1][1]);
#pragma unroll
            for (int d = 0; d < 8; ++d) {
                const uint4 b = read_tile<true>(&vs[j * 16 + (lane & 15)][d * 16 + (lane >> 4) * 8]);
                mma(acc[d * 2], a, b.x, b.y);
                mma(acc[d * 2 + 1], a, b.z, b.w);
            }
        }
        // The barrier just before the V reads released K for the next V copy.
        auto* released = ks;
        ks = next;
        next = vs;
        vs = released;
    }

#pragma unroll
    for (int r = 0; r < 2; ++r) {
        if (row + r * 8 < stop) {
            const int index = Readout ? seq : row + r * 8;
            bf* dst = out + ((int64_t(index) * heads + qh) * 128 + col);
            const float norm = den[r] > 0 && isfinite(den[r]) ? den[r] : NAN;
#pragma unroll
            for (int d = 0; d < 16; ++d) {
                *reinterpret_cast<uint32_t*>(dst + d * 8) =
                    pack_pair(acc[d][2 * r] / norm, acc[d][2 * r + 1] / norm);
            }
        }
    }
}

// A separate launch allows the destination to reuse the Q buffer on split
// projections, even when a source sequence has just one token.
__global__ void gather_residuals(const bf* __restrict__ x, bf* __restrict__ dst, const int* offsets,
                                 int fixed_len, int heads) {
    const int row = (offsets ? offsets[blockIdx.x + 1] : fixed_len) - 1;
    const int width = heads * 16; // eight BF16 values per uint4
    for (int i = threadIdx.x; i < width; i += blockDim.x) {
        reinterpret_cast<uint4*>(dst)[int64_t(blockIdx.x) * width + i] =
            reinterpret_cast<const uint4*>(x)[int64_t(row) * width + i];
    }
}
} // namespace sg_attn
