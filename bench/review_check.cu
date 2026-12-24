// Test the exact local and global attention masks in the optional reviewers.
// No checkpoints or tokenizer downloads required.
#include "../cuda/review.cu"
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace {
using namespace review;

void check(int status, const char* what) {
    if (status) {
        std::fprintf(stderr, "%s failed (%d)\n", what, status);
        std::exit(1);
    }
}

template <int width>
void run(bool quick) {
    Context ctx;
    check(cudaStreamCreateWithFlags(&ctx.stream, cudaStreamNonBlocking), "stream");
    check(cublasCreate(&ctx.blas), "cuBLAS");
    check(cublasSetStream(ctx.blas, ctx.stream), "set stream");
    check(cublasSetMathMode(ctx.blas, CUBLAS_PEDANTIC_MATH), "math mode");
    check(cudaMalloc(&ctx.memory, Layout<width>::scratch * sizeof(float)), "scratch");
    float* qkv = ctx.memory;
    float* out = qkv + 3 * Layout<width>::plane;
    float* wide = out + Layout<width>::plane;
    float* scores = wide + 2 * ff * limit;
    std::mt19937 rng(489);
    int rows = 0;
    double worst = 0;
    for (int n : {1, 63, 64, 65, 129, 383, 384, 385, 447, 448, 449, 512, 513, 1001, 2047, 2048}) {
        if (quick && n != 383 && n != 385) continue;
        std::vector<float> input(padded_rows(n) * 3 * width, 0);
        std::vector<float> actual(n * width);
        // Use exactly representable values, including a flat first query.
        for (int i = width; i < n * 3 * width; ++i)
            input[i] = float(int(rng() % 257) - 128) / 64;
        check(cudaMemcpyAsync(qkv, input.data(), input.size() * sizeof(float),
                              cudaMemcpyHostToDevice, ctx.stream), "input");
        for (bool local : {false, true}) {
            check(cudaMemsetAsync(out, 0xff, Layout<width>::plane * sizeof(float), ctx.stream), "fill");
            check(attention<width>(ctx, n, local, qkv, out, scores, wide), "attention");
            check(cudaMemcpyAsync(actual.data(), out, actual.size() * sizeof(float),
                                  cudaMemcpyDeviceToHost, ctx.stream), "output");
            check(cudaStreamSynchronize(ctx.stream), "sync");
            // Check all heads at tile edges and inside the first and last
            // local neighbourhoods. The FP64 reference uses absolute positions.
            for (int q = 0; q < n; ++q) {
                if (q % 64 > 1 && q % 64 < 63 && q != n / 2 && q < n - 2 && q != n - 65) continue;
                const int lo = local ? std::max(0, q - 64) : 0;
                const int hi = local ? std::min(n, q + 65) : n;
                for (int h = 0; h < width; h += 64) {
                    double expected[64]{}, denominator = 0;
                    for (int k = lo; k < hi; ++k) {
                        double dot = 0;
                        for (int j = 0; j < 64; ++j)
                            dot += double(input[q * 3 * width + h + j]) * input[(3 * k + 1) * width + h + j];
                        const double weight = std::exp(dot / 8);
                        denominator += weight;
                        for (int j = 0; j < 64; ++j)
                            expected[j] += weight * input[(3 * k + 2) * width + h + j];
                    }
                    for (int j = 0; j < 64; ++j) {
                        double err = std::abs(actual[q * width + h + j] - expected[j] / denominator);
                        if (!(err <= 1e-5)) {
                            std::fprintf(stderr, "width=%d n=%d local=%d q=%d col=%d abs_error=%.9g\n",
                                         width, n, int(local), q, h + j, err);
                            std::exit(1);
                        }
                        worst = std::max(worst, err);
                    }
                    ++rows;
                }
            }
        }
    }
    std::printf("review attention width=%d checked_head_rows=%d max_abs_error=%.9g\n", width, rows, worst);
}
} // namespace

int main(int argc, char** argv) {
    const bool quick = argc == 2 && !std::strcmp(argv[1], "--quick");
    if (argc > 1 && !quick) return 2;
    run<384>(quick);
    run<768>(quick);
}
