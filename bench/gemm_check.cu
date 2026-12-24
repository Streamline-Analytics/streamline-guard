// Isolate row-count-dependent rounding from the attention and prompt stack.
#include "../cuda/kernels.cu"
#include <algorithm>
#include <vector>
#include <random>
#include <cstring>
#include <cstdlib>
#define CUDA(expr)                                                                                           \
    do {                                                                                                     \
        cudaError_t err = (expr);                                                                            \
        if (err != cudaSuccess) {                                                                            \
            fprintf(stderr, "CUDA error at line %d: %s\n", __LINE__, cudaGetErrorString(err));               \
            exit(2);                                                                                         \
        }                                                                                                    \
    } while (0)
template <class T> T* alloc(size_t n) {
    T* dev = nullptr;
    CUDA(cudaMalloc(&dev, n * sizeof(T)));
    return dev;
}
template <class T> T* upload(const std::vector<T>& x) {
    auto p = alloc<T>(x.size());
    CUDA(cudaMemcpy(p, x.data(), x.size() * sizeof(T), cudaMemcpyHostToDevice));
    return p;
}
static int property(cublasLtMatmulAlgo_t& algo, cublasLtMatmulAlgoConfigAttributes_t key) {
    int v = 0;
    size_t n = 0;
    if (cublasLtMatmulAlgoConfigGetAttribute(&algo, key, &v, sizeof(v), &n) != CUBLAS_STATUS_SUCCESS)
        return -1;
    return v;
}
// Copy an odd number of input rows cyclically through every alignment within
// 128-row matrix tiles. Compare every output to the same prefix from M=128.
constexpr int PERIOD = 71;
__global__ void compare_rows(const uint16_t* x, const uint16_t* ref, unsigned* counts, int rows, int width) {
    for (int r = blockIdx.x; r < rows; r += gridDim.x) {
        unsigned bad = 0;
        for (int d = threadIdx.x; d < width; d += blockDim.x) {
            const uint16_t bits = x[size_t(r) * width + d];
            if ((bits & 0x7f80) == 0x7f80 || bits != ref[size_t(r % PERIOD) * width + d])
                ++bad;
        }
        if (bad)
            atomicAdd(counts + (r < PERIOD ? 0 : 1), bad);
    }
}
static int exercise(SgCudaCtx* ctx, bool fp4, int n, int k, int rows, int seed) {
    const size_t ws_bytes = 32 * 1024 * 1024;
    auto workspace = alloc<unsigned char>(ws_bytes);
    std::mt19937 gen(seed);
    std::uniform_int_distribution<unsigned> dist(0, 255);
    auto matrix = [&](int height, int width, bool repeat, int type) {
        std::vector<unsigned char> data(size_t(height) * width);
        for (size_t i = 0; i < data.size(); i++) {
            if (repeat && i >= size_t(PERIOD) * width)
                data[i] = data[i - size_t(PERIOD) * width];
            else {
                int x = dist(gen);
                // Avoid the two E4M3 NaN encodings.
                data[i] = type == 0 ? x : (x & 128) + ((x & 127) % 126);
            }
        }
        return upload(data);
    };
    auto a = matrix(rows, fp4 ? k / 2 : k, true, fp4 ? 0 : 1);
    auto b = matrix(n, fp4 ? k / 2 : k, false, fp4 ? 0 : 1);
    auto scales = [&](int height, bool repeat) {
        std::vector<unsigned char> data(size_t(height) * (k / 16));
        for (int r = 0; r < height; ++r)
            for (int i = 0; i < k / 16; i++) {
                auto j = swizzled_scale_offset(r, i, k / 16);
                data[j] = repeat && r >= PERIOD ? data[swizzled_scale_offset(r - PERIOD, i, k / 16)]
                                                : (dist(gen) % 105) + 13;
            }
        return upload(data);
    };
    auto sa = fp4 ? scales(rows, true) : nullptr;
    auto sb = fp4 ? scales(n, false) : nullptr;
    auto act = upload(std::vector<float>{0.006789f});
    auto weight = upload(std::vector<float>{0.002223f});
    auto ab = alloc<float>(2);
    auto c = alloc<uint16_t>(size_t(rows) * n);
    auto baseline = alloc<uint16_t>(size_t(PERIOD) * n);
    auto counts = alloc<unsigned>(2);
    CUDA(cudaStreamSynchronize(nullptr));
    int bad = 0;
    // The upper two four-byte groups within each 16-byte swizzled scale
    // vector correspond to the upper 64 rows of a 128-row tile. Descending
    // sizes let us clear the unused half without disturbing a later test.
    std::vector<int> sizes{128};
    for (int m = rows; m > 128; m -= 64)
        sizes.push_back(m);
    for (int m : sizes) {
        if (fp4 && m % 128) {
            const size_t tile = size_t(m - 64) * (k / 16);
            CUDA(cudaMemset2DAsync(sa + tile + 8, 16, 0, 8, 128 * (k / 16) / 16, ctx->stream));
        }
        auto launch = [&]() {
            int st =
                fp4 ? sg_gemm_nvfp4_lt(ctx, a, sa, act, b, sb, 0.002223f, ab, c, m, n, k, workspace, ws_bytes)
                    : sg_gemm_fp8_lt(ctx, a, act, b, weight, c, m, n, k, workspace, ws_bytes);
            if (st) {
                fprintf(stderr, "GEMM status=%d\n", st);
                exit(2);
            }
        };
        launch();
        if (m == 128)
            CUDA(cudaMemcpyAsync(baseline, c, size_t(PERIOD) * n * sizeof(uint16_t), cudaMemcpyDeviceToDevice,
                                 ctx->stream));
        CUDA(cudaMemsetAsync(counts, 0, sizeof(unsigned) * 2, ctx->stream));
        compare_rows<<<m, 256, 0, ctx->stream>>>(c, baseline, counts, m, n);
        CUDA(cudaGetLastError());
        unsigned values[2]{};
        CUDA(cudaMemcpyAsync(values, counts, sizeof(values), cudaMemcpyDeviceToHost, ctx->stream));
        CUDA(cudaStreamSynchronize(ctx->stream));
        AlgoKey key{int(fp4), m, n, k};
        auto& entry = ctx->algo_cache.at(key);
        auto& algo = entry.algo;
        const int splits = property(algo, CUBLASLT_ALGO_CONFIG_SPLITK_NUM);
        const int reduction = property(algo, CUBLASLT_ALGO_CONFIG_REDUCTION_SCHEME);
        if (values[0] || values[1] || splits < 0 || splits > 1 || reduction != CUBLASLT_REDUCTION_SCHEME_NONE)
            ++bad;
        printf("%s,%d,%d,%d,%d,%d,%d,%d,%d,%d,%zu,%u,%u\n", fp4 ? "FP4" : "FP8", n, k, m,
               property(algo, CUBLASLT_ALGO_CONFIG_ID), property(algo, CUBLASLT_ALGO_CONFIG_TILE_ID), splits,
               reduction, property(algo, CUBLASLT_ALGO_CONFIG_STAGES_ID),
               property(algo, CUBLASLT_ALGO_CONFIG_CUSTOM_OPTION), entry.workspace_size, values[0],
               values[1]);
        fflush(stdout);
    }
    for (void* p : {a, b, sa, sb, workspace})
        if (p)
            CUDA(cudaFree(p));
    for (void* p : {act, weight, ab})
        CUDA(cudaFree(p));
    for (void* p : {baseline, c})
        CUDA(cudaFree(p));
    CUDA(cudaFree(counts));
    return bad;
}
int main(int argc, char** argv) {
    const int rows = argc == 2 ? atoi(argv[1]) : 8192;
    if (argc > 2 || rows < 128 || rows % 128 || rows > 8192)
        return 2;
    void* raw = nullptr;
    int mode = 0;
    if (sg_cuda_init(&raw, &mode))
        return 2;
    SgCudaCtx* ctx = static_cast<SgCudaCtx*>(raw);
    int bad = 0;
    printf("kind,n,k,m,id,tile,split,reduction,stages,custom,workspace,prefix_changed,rest_changed\n");
    for (bool fp4 : {false, true}) {
        for (auto pair :
             std::vector<std::pair<int, int>>{{6144, 4096}, {4096, 4096}, {28672, 4096}, {4096, 14336}}) {
            bad += exercise(ctx, fp4, pair.first, pair.second, rows, 401);
        }
    }
    sg_cuda_destroy(raw);
    fprintf(stderr, "failing shapes=%d\n", bad);
    return bad ? 1 : 0;
}
