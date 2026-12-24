// Independent FP32 inference for two pinned 22-layer ModernBERT classifiers.
// The Rust loader verifies tensor types and shapes and keeps the embedding table
// mapped on the host. No matrix or activation belongs to the Nemotron context.
#include <cublas_v2.h>
#include <cuda_runtime.h>
#include <cmath>
#include <cstddef>
#include <memory>
#include <new>

namespace review {
constexpr int dim = 64, ff = 1152, layers = 22, limit = 2048;

template <int width>
struct Layout {
    static_assert(width == 384 || width == 768);
    static constexpr int heads = width / dim;
    static constexpr size_t plane = limit * width;
    static constexpr size_t matrices = 4 * width * width + 3 * width * ff;
    static constexpr size_t words = layers * (matrices + 2 * width) + width * width + 4 * width + 2;
    static constexpr size_t weights = (words + 63) & ~size_t(63);
    static constexpr size_t scratch = 6 * plane + 2 * ff * limit + heads * limit * limit;
};
using Horizon = Layout<384>;
using Wolf = Layout<768>;
static_assert(Horizon::words == 42338306 && Wolf::words == 110923778);
static_assert(Horizon::weights * sizeof(float) == 169353472 && Horizon::scratch * sizeof(float) == 138412032);
static_assert(Wolf::weights * sizeof(float) == 443695360 && Wolf::scratch * sizeof(float) == 257949696);

struct Context {
    int width = 0;
    cudaStream_t stream = nullptr;
    cublasHandle_t blas = nullptr;
    float* memory = nullptr;

    ~Context() {
        if (stream) cudaStreamSynchronize(stream);
        if (blas) cublasDestroy(blas);
        if (memory) cudaFree(memory);
        if (stream) cudaStreamDestroy(stream);
    }
};

#define REVIEW_CUDA(call) do { cudaError_t rc = (call); if (rc != cudaSuccess) return int(rc); } while (0)
#define REVIEW_BLAS(call) do { cublasStatus_t rc = (call); if (rc != CUBLAS_STATUS_SUCCESS) return -int(rc); } while (0)

template <bool Max>
__device__ float reduce(float value) {
    __shared__ float scratch[8];
    const int t = threadIdx.x, lane = t & 31;
    for (int off = 16; off; off /= 2) {
        const float v = __shfl_down_sync(0xffffffff, value, off);
        value = Max ? fmaxf(value, v) : value + v;
    }
    if (lane == 0) scratch[t / 32] = value;
    __syncthreads();
    value = lane < blockDim.x / 32 ? scratch[lane] : (Max ? -INFINITY : 0.0f);
    // All warps read the partials before the next reduction reuses them.
    __syncthreads();
    for (int off = 16; off; off /= 2) {
        const float v = __shfl_down_sync(0xffffffff, value, off);
        value = Max ? fmaxf(value, v) : value + v;
    }
    return __shfl_sync(0xffffffff, value, 0);
}

__device__ float gelu(float x) {
    return 0.5f * x * (1.0f + erff(x * 0.7071067811865475f));
}

// One 128-thread block per token. Preserve x across the pre-normalized sublayers.
template <int width, bool Add, bool Activate = false>
__global__ void norm(float* x, const float* delta, const float* scale, float* out) {
    const int offset = blockIdx.x * width;
    constexpr int elements = width / 128;
    float v[elements];
    float sum = 0;
    #pragma unroll
    for (int j = 0; j < elements; ++j) {
        const int i = offset + threadIdx.x + j * 128;
        float a = x[i];
        if constexpr (Add) {
            a += delta[i];
            x[i] = a;
        }
        if constexpr (Activate) a = gelu(a);
        v[j] = a;
        sum += a;
    }
    const float mean = reduce<false>(sum) / width;
    float ss = 0;
    #pragma unroll
    for (float& a : v) {
        a -= mean;
        ss += a * a;
    }
    const float inv = rsqrtf(reduce<false>(ss) / width + 1.0e-5f);
    #pragma unroll
    for (int j = 0; j < elements; ++j) {
        const int col = threadIdx.x + j * 128;
        out[offset + col] = v[j] * inv * scale[col];
    }
}

template <int width>
__global__ void rotate(float* qkv) {
    const int pair = threadIdx.x % 32;
    float s, c;
    sincosf(float(blockIdx.x) * powf(160000.f, -float(pair) / 32.f), &s, &c);
    float* p = qkv + blockIdx.x * 3 * width + (threadIdx.x / 32) * dim + pair;
    const float a = p[0], b = p[32];
    p[0] = a * c - b * s;
    p[32] = b * c + a * s;
}

// All local layers use an inclusive radius of 64. For longer inputs a batch
// entry covers one head and 64 consecutive queries, including their shared
// neighbourhood. The global layers always use every key.
constexpr int radius = 64, tile_rows = 64, tile_cols = tile_rows + 2 * radius;
constexpr int tiled_from = 384;
static_assert(limit % tile_rows == 0 && tiled_from >= tile_cols && tiled_from <= limit);

static int padded_rows(int n) {
    return (n + tile_rows - 1) / tile_rows * tile_rows;
}

__device__ int first_key(int start, int n) {
    // Shift the edge tiles inwards so the entire K and V spans are in bounds.
    return min(max(0, start - radius), n - tile_cols);
}

template <int width>
__global__ void local_tiles(int n, int groups, float* qkv, float* scores,
                            float* result, float** batch) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int count = (width / dim) * groups;
    if (i >= count) return;
    const int head = i / groups;
    const int start = (i % groups) * tile_rows;
    float* k = qkv + first_key(start, n) * 3 * width + width + head * dim;
    batch[i] = k;
    batch[count + i] = qkv + start * 3 * width + head * dim;
    batch[2 * count + i] = scores + i * tile_rows * tile_cols;
    batch[3 * count + i] = k + width;
    batch[4 * count + i] = result + start * width + head * dim;
}

template <bool Tiled>
__global__ void softmax(float* scores, int n, int padded, bool local) {
    const int q = blockIdx.x % padded;
    if (q >= n) return;
    const int stride = Tiled ? tile_cols : n;
    float* row = scores + blockIdx.x * stride;
    const int offset = Tiled ? first_key(q / tile_rows * tile_rows, n) : 0;
    const int lo = local ? max(0, q - radius) - offset : 0;
    const int hi = local ? min(n, q + radius + 1) - offset : n;
    float peak = -INFINITY;
    for (int k = lo + threadIdx.x; k < hi; k += blockDim.x) peak = fmaxf(peak, row[k]);
    peak = reduce<true>(peak);
    float sum = 0;
    for (int k = lo + threadIdx.x; k < hi; k += blockDim.x) {
        const float e = expf(row[k] - peak);
        row[k] = e;
        sum += e;
    }
    const float inv = 1.f / reduce<false>(sum);
    for (int k = threadIdx.x; k < stride; k += blockDim.x)
        row[k] = k >= lo && k < hi ? row[k] * inv : 0.0f;
}

__global__ void gate(const float* in, float* out) {
    const int row = blockIdx.x;
    for (int i = threadIdx.x; i < ff; i += blockDim.x) {
        const float* p = in + row * (2 * ff) + i;
        out[row * ff + i] = gelu(*p) * p[ff];
    }
}

template <int width>
__global__ void mean_pool(const float* rows, float* out, int n) {
    float v = 0;
    for (int j = 0; j < n; ++j) v += rows[j * width + threadIdx.x];
    out[threadIdx.x] = v / n;
}

template <int width>
__global__ void logits(const float* row, const float* classifier, const float* bias, float* out) {
    float sum = 0;
    for (int i = threadIdx.x; i < width; i += blockDim.x)
        sum += row[i] * classifier[blockIdx.x * width + i];
    sum = reduce<false>(sum);
    if (threadIdx.x == 0) out[blockIdx.x] = sum + bias[blockIdx.x];
}

template <int width>
static int attention(Context& ctx, int n, bool local, float* qkv, float* normalized,
                     float* scores, float* wide) {
    constexpr int heads = Layout<width>::heads;
    const auto stream = ctx.stream;
    const auto blas = ctx.blas;
    const float one = 1, zero = 0, scale = 0.125f;
    if (local && n >= tiled_from) {
        const int padded = padded_rows(n);
        const int groups = padded / tile_rows;
        const int count = heads * groups;
        // The MLP buffer is idle during attention. Reuse its start for the
        // five arrays of device pointers (K, Q, probabilities, V, output).
        constexpr int max_batch = heads * (limit / tile_rows);
        static_assert(5 * max_batch * sizeof(float*) <= 2 * ff * limit * sizeof(float));
        float** b = reinterpret_cast<float**>(wide);
        local_tiles<width><<<(count + 127) / 128, 128, 0, stream>>>(
            n, groups, qkv, scores, normalized, b);
        REVIEW_CUDA(cudaGetLastError());
        REVIEW_BLAS(cublasSgemmBatched(blas, CUBLAS_OP_T, CUBLAS_OP_N, tile_cols, tile_rows,
            dim, &scale, b, 3 * width, b + count, 3 * width, &zero, b + 2 * count, tile_cols, count));
        softmax<true><<<padded * heads, 128, 0, stream>>>(scores, n, padded, true);
        REVIEW_CUDA(cudaGetLastError());
        REVIEW_BLAS(cublasSgemmBatched(blas, CUBLAS_OP_N, CUBLAS_OP_N, dim, tile_rows, tile_cols, &one,
            b + 3 * count, 3 * width, b + 2 * count, tile_cols, &zero, b + 4 * count, width, count));
    } else {
        REVIEW_BLAS(cublasSgemmStridedBatched(blas, CUBLAS_OP_T, CUBLAS_OP_N, n, n, dim, &scale,
            qkv + width, 3 * width, dim, qkv, 3 * width, dim, &zero, scores, n, n * n, heads));
        softmax<false><<<n * heads, 128, 0, stream>>>(scores, n, n, local);
        REVIEW_CUDA(cudaGetLastError());
        REVIEW_BLAS(cublasSgemmStridedBatched(blas, CUBLAS_OP_N, CUBLAS_OP_N, dim, n, n, &one,
            qkv + 2 * width, 3 * width, dim, scores, n, n * n, &zero, normalized, width, dim, heads));
    }
    return 0;
}

template <int width>
static int forward(Context& ctx, const float* input, int n, float* output) {
    constexpr auto plane = Layout<width>::plane;
    constexpr int heads = Layout<width>::heads;
    const auto stream = ctx.stream;
    const auto blas = ctx.blas;
    const float* w = ctx.memory;
    float* x = ctx.memory + Layout<width>::weights;
    float* normalized = x + plane;
    float* delta = normalized + plane;
    float* qkv = delta + plane;
    float* wide = qkv + 3 * plane;
    float* scores = wide + 2 * ff * limit;
    // Only the tiled Q product reads beyond n. Zero that tail once, since
    // neither the projections nor the MLP overwrite it between layers.
    static_assert(ff <= 3 * width);
    if (n >= tiled_from && n != padded_rows(n))
        REVIEW_CUDA(cudaMemsetAsync(qkv + n * 3 * width, 0,
                                    (padded_rows(n) - n) * 3 * width * sizeof(float), stream));
    const float one = 1, zero = 0;
    // Row-major x @ W.T with an [out, in] checkpoint matrix.
    auto linear = [&](int m, int k, int cols, const float* src, float* dst) {
        auto status = cublasSgemm(blas, CUBLAS_OP_T, CUBLAS_OP_N, cols, m, k,
                                  &one, w, k, src, k, &zero, dst, cols);
        w += k * cols;
        return status;
    };

    REVIEW_CUDA(cudaMemcpyAsync(x, input, size_t(n) * width * sizeof(float), cudaMemcpyHostToDevice, stream));
    norm<width, false><<<n, 128, 0, stream>>>(x, nullptr, w, x);
    w += width;
    for (int layer = 0; layer < layers; ++layer) {
        if (layer) {
            norm<width, true><<<n, 128, 0, stream>>>(x, delta, w, normalized);
            w += width;
        }
        REVIEW_BLAS(linear(n, width, 3 * width, layer ? normalized : x, qkv));
        rotate<width><<<n, 2 * heads * 32, 0, stream>>>(qkv);
        REVIEW_CUDA(cudaGetLastError());
        const int status = attention<width>(ctx, n, layer % 3 != 0, qkv, normalized, scores, wide);
        if (status) return status;
        REVIEW_BLAS(linear(n, width, width, normalized, delta));
        norm<width, true><<<n, 128, 0, stream>>>(x, delta, w, normalized);
        w += width;
        REVIEW_BLAS(linear(n, width, 2 * ff, normalized, wide));
        gate<<<n, 256, 0, stream>>>(wide, qkv);
        REVIEW_CUDA(cudaGetLastError());
        REVIEW_BLAS(linear(n, ff, width, qkv, delta));
    }
    norm<width, true><<<n, 128, 0, stream>>>(x, delta, w, normalized);
    w += width;
    mean_pool<width><<<1, width, 0, stream>>>(normalized, x, n);
    REVIEW_BLAS(linear(1, width, width, x, delta));
    norm<width, false, true><<<1, 128, 0, stream>>>(delta, nullptr, w, x);
    w += width;
    logits<width><<<2, 128, 0, stream>>>(x, w, w + 2 * width, delta);
    REVIEW_CUDA(cudaGetLastError());
    REVIEW_CUDA(cudaMemcpyAsync(output, delta, 2 * sizeof(float), cudaMemcpyDeviceToHost, stream));
    return 0;
}
} // namespace review

extern "C" int sg_review_create(void** result, const void* weights, size_t bytes) {
    using namespace review;
    if (!result || !weights) return int(cudaErrorInvalidValue);
    *result = nullptr;
    const bool base = bytes == Wolf::words * sizeof(float);
    if (!base && bytes != Horizon::words * sizeof(float)) return int(cudaErrorInvalidValue);
    auto ctx = std::unique_ptr<Context>(new (std::nothrow) Context);
    if (!ctx) return int(cudaErrorMemoryAllocation);
    REVIEW_CUDA(cudaStreamCreateWithFlags(&ctx->stream, cudaStreamNonBlocking));
    REVIEW_BLAS(cublasCreate(&ctx->blas));
    REVIEW_BLAS(cublasSetStream(ctx->blas, ctx->stream));
    REVIEW_BLAS(cublasSetMathMode(ctx->blas, CUBLAS_PEDANTIC_MATH));
    ctx->width = base ? 768 : 384;
    const auto words = base ? Wolf::weights + Wolf::scratch : Horizon::weights + Horizon::scratch;
    REVIEW_CUDA(cudaMalloc(&ctx->memory, words * sizeof(float)));
    REVIEW_CUDA(cudaMemcpyAsync(ctx->memory, weights, bytes, cudaMemcpyHostToDevice, ctx->stream));
    REVIEW_CUDA(cudaStreamSynchronize(ctx->stream));
    *result = ctx.release();
    return 0;
}

extern "C" int sg_review_run(void* raw, const void* input, size_t bytes, float* output) {
    using namespace review;
    if (!raw || !input || !output || !bytes) return int(cudaErrorInvalidValue);
    auto& ctx = *static_cast<Context*>(raw);
    const size_t stride = ctx.width * sizeof(float);
    if (bytes % stride || bytes / stride > limit) return int(cudaErrorInvalidValue);
    const auto* data = static_cast<const float*>(input);
    const int n = int(bytes / stride);
    const int status = ctx.width == 384 ? forward<384>(ctx, data, n, output)
                                        : forward<768>(ctx, data, n, output);
    // Drain even a partially submitted pass before returning either host buffer.
    const int sync = int(cudaStreamSynchronize(ctx.stream));
    return status ? status : sync;
}

extern "C" void sg_review_free(void* raw) {
    delete static_cast<review::Context*>(raw);
}
#undef REVIEW_CUDA
#undef REVIEW_BLAS
