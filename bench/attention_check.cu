// Device comparison harness. Inputs never contain production traffic.
// Build this as a standalone translation unit to exercise both production kernels.
// nvcc -O3 -std=c++17 -arch=sm_121a bench/attention_check.cu -lcublasLt -lcublas -o attention_check
#include "../cuda/kernels.cu"
#include <algorithm>
#include <cmath>
#include <set>
#include <vector>
#include <random>
#include <cstring>

#define CHECK(expr)                                                                                          \
    do {                                                                                                     \
        cudaError_t status = (expr);                                                                         \
        if (status != cudaSuccess) {                                                                         \
            fprintf(stderr, "CUDA error at line %d: %s\n", __LINE__, cudaGetErrorString(status));            \
            exit(2);                                                                                         \
        }                                                                                                    \
    } while (0)
using bf = __nv_bfloat16;
template <class T> T* upload(const std::vector<T>& x) {
    T* p = nullptr;
    CHECK(cudaMalloc(&p, x.size() * sizeof(T)));
    CHECK(cudaMemcpy(p, x.data(), x.size() * sizeof(T), cudaMemcpyHostToDevice));
    return p;
}

// Independently check nonuniform bidirectional attention in FP64. For each
// sampled query, compute the full dot products and a single stable softmax
// over its own sequence. No tiling, online rescaling or CUDA math is involved.
static int check_row(const std::vector<bf>& q, const std::vector<bf>& k, const std::vector<bf>& v,
                     const std::vector<bf>& got, int qh, int kvh, int first, int end, int row, int head,
                     double& largest) {
    const size_t query = (size_t(row) * qh + head) * 128;
    const int kv_head = head * kvh / qh;
    std::vector<double> scores(end - first);
    for (int r = first; r < end; ++r) {
        const size_t key = (size_t(r) * kvh + kv_head) * 128;
        double dot = 0;
        for (int i = 0; i < 128; ++i)
            dot += double(__bfloat162float(q[query + i])) * __bfloat162float(k[key + i]);
        scores[r - first] = dot / std::sqrt(128.0);
    }
    const double top = *std::max_element(scores.begin(), scores.end());
    double sum = 0, output[128] = {}, magnitude[128] = {};
    for (int r = first; r < end; ++r) {
        const size_t value = (size_t(r) * kvh + kv_head) * 128;
        const double p = std::exp(scores[r - first] - top);
        sum += p;
        for (int i = 0; i < 128; ++i) {
            const double term = p * __bfloat162float(v[value + i]);
            output[i] += term;
            magnitude[i] += std::abs(term);
        }
    }
    int errors = 0;
    for (int i = 0; i < 128; ++i) {
        const double actual = __bfloat162float(got[query + i]);
        // Allow for BF16 rounding of both probabilities and final outputs.
        // Use the weighted magnitude so cancellation near zero stays well conditioned.
        const double error = std::abs(actual * sum - output[i]) / std::max(magnitude[i], 1e-12 * sum);
        largest = std::max(largest, error);
        if (!std::isfinite(error) || error > 0.01)
            ++errors;
    }
    return errors;
}

static int test(std::vector<int> lengths, int mode, float scale, int reps, unsigned seed, int qh = 32,
                int kvh = 8, bool special = false) {
    std::vector<int> offsets{0}, ids, tiles;
    for (int i = 0; i < int(lengths.size()); ++i) {
        offsets.push_back(offsets.back() + lengths[i]);
        for (int t = 0; t < lengths[i]; t += 64) {
            ids.push_back(i);
            tiles.push_back(t);
        }
    }
    // 0 passes a fixed length, 1 masks padded graph rows, 2 uses the packed tile map.
    const int n = offsets.back(), cap = mode == 1 ? n + 128 : n;
    int* offsets_d = upload(offsets);
    int* ids_d = upload(ids);
    int* tiles_d = upload(tiles);
    std::mt19937 gen(seed);
    std::normal_distribution<float> normal(0.f, 1.f);
    auto input = [&](int heads, bool values = false) {
        std::vector<bf> x(size_t(cap) * heads * 128);
        for (size_t i = 0; i < x.size(); i++) {
            const bool guard = i >= size_t(n) * heads * 128;
            const float v = values && scale == 0 ? float(int(i % 17) - 8) : scale * normal(gen);
            x[i] = __float2bfloat16(guard ? NAN : v);
        }
        if (special)
            x[23] = __float2bfloat16(NAN);
        return x;
    };
    auto host_q = input(qh), host_k = input(kvh), host_v = input(kvh, true);
    auto q = upload(host_q), k = upload(host_k), v = upload(host_v);
    const size_t size = size_t(cap) * qh * 128;
    std::vector<bf> copy(size);
    memset(copy.data(), 0x5c, size * sizeof(bf));
    auto a = upload(copy), b = upload(copy);
    const auto dim = dim3(mode == 1 ? (cap + 63) / 64 : ids.size(), qh);
    auto run = [&](int which) {
        const int* off = mode ? offsets_d : nullptr;
        const int* id = mode == 2 ? ids_d : nullptr;
        const int* tile = mode == 2 ? tiles_d : nullptr;
        float factor = 1.f / sqrtf(128.f);
        if (which == 0)
            wmma_bidirectional_flash_attn_d128_kernel<<<dim, 128, sizeof(WmmaAttnSmem)>>>(
                q, k, v, a, off, id, tile, cap, qh, kvh, factor);
        else
            sg_attn::attention_d128<false><<<dim, 128>>>(q, k, v, b, off, id, tile, cap, qh, kvh, factor);
        CHECK(cudaGetLastError());
    };
    run(0);
    run(1);
    std::vector<bf> got(size);
    CHECK(cudaMemcpy(copy.data(), a, size * sizeof(bf), cudaMemcpyDeviceToHost));
    CHECK(cudaMemcpy(got.data(), b, size * sizeof(bf), cudaMemcpyDeviceToHost));
    int diff = 0;
    float worst = 0;
    for (size_t i = 0; i < size; i++) {
        float x = __bfloat162float(copy[i]), y = __bfloat162float(got[i]);
        if (i >= size_t(n) * qh * 128) {
            // Neither implementation may touch the poisoned tail.
            if (__bfloat16_as_ushort(got[i]) != 0x5c5c || __bfloat16_as_ushort(copy[i]) != 0x5c5c)
                ++diff;
            continue;
        }
        // The poisoned first K head must affect only its own sequence and query group.
        const bool poisoned = special && i / (qh * 128) < size_t(lengths[0]) && (i / 128) % qh < qh / kvh;
        if (poisoned ? !(isnan(x) && isnan(y)) : (!isfinite(x) || !isfinite(y) || x != y)) {
            if (diff == 0)
                fprintf(stderr, "First mismatch n=%d row=%zu d=%zu expected=%.9g got=%.9g\n", n,
                        i / (qh * 128), i % 128, x, y);
            diff++;
            worst = std::max(worst, fabsf(x - y));
        }
    }

    double largest = 0;
    int sampled = 0;
    if (!special && scale > 0.f && scale <= 5.f) {
        for (size_t seq = 0; seq < lengths.size(); ++seq) {
            const int start = offsets[seq], end = offsets[seq + 1];
            for (int row : std::set<int>{start, start + lengths[seq] / 2, end - 1}) {
                for (int head : std::set<int>{0, qh / 2, qh - 1}) {
                    diff += check_row(host_q, host_k, host_v, got, qh, kvh, start, end, row, head, largest);
                    ++sampled;
                }
            }
        }
    }

    // Zero logits give uniform probabilities. A CPU sum of small integers
    // checks GQA head selection, tile boundaries and isolation independently.
    if (scale == 0.f) {
        for (size_t seq = 0; seq < lengths.size(); ++seq) {
            for (int j = 0; j < qh * 128; ++j) {
                const int col = (j / 128) / (qh / kvh) * 128 + j % 128;
                int sum = 0;
                for (int row = offsets[seq]; row < offsets[seq + 1]; ++row)
                    sum += (row * kvh * 128 + col) % 17 - 8;
                const bf mean = __float2bfloat16(float(sum) / lengths[seq]);
                for (int row = offsets[seq]; row < offsets[seq + 1]; ++row)
                    diff += __bfloat162float(got[row * qh * 128 + j]) != __bfloat162float(mean);
            }
        }
    }

    // The last layer compacts output rows. Compare to the last row of each
    // original sequence, including nonuniform offsets and one-token inputs.
    const int* off = mode ? offsets_d : nullptr;
    const size_t width = qh * 128;
    const size_t compact_size = lengths.size() * width;
    std::vector<bf> dense(compact_size), gathered(compact_size);
    auto dense_d = upload(dense), gathered_d = upload(gathered);
    sg_attn::attention_d128<true><<<dim3(lengths.size(), qh), 128>>>(q, k, v, dense_d, off, nullptr, nullptr,
                                                                     cap, qh, kvh, 1.f / sqrtf(128.f));
    CHECK(cudaGetLastError());
    sg_attn::gather_residuals<<<lengths.size(), 256>>>(a, gathered_d, off, cap, qh);
    CHECK(cudaGetLastError());
    CHECK(cudaMemcpy(dense.data(), dense_d, compact_size * sizeof(bf), cudaMemcpyDeviceToHost));
    CHECK(cudaMemcpy(gathered.data(), gathered_d, compact_size * sizeof(bf), cudaMemcpyDeviceToHost));
    for (size_t i = 0; i < compact_size; ++i) {
        const auto ref = copy[(offsets[i / width + 1] - 1) * width + i % width];
        const float x = __bfloat162float(ref), y = __bfloat162float(dense[i]);
        if ((x != y && !(isnan(x) && isnan(y))) ||
            __bfloat16_as_ushort(ref) != __bfloat16_as_ushort(gathered[i]))
            ++diff;
    }
    CHECK(cudaFree(dense_d));
    CHECK(cudaFree(gathered_d));
    float med[2]{};
    if (reps) {
        std::vector<float> times[2];
        cudaEvent_t start, end;
        CHECK(cudaEventCreate(&start));
        CHECK(cudaEventCreate(&end));
        for (int i = 0; i < reps + 3; ++i)
            for (int phase = 0; phase < 2; ++phase) {
                int w = (i + phase) % 2;
                CHECK(cudaEventRecord(start));
                run(w);
                CHECK(cudaEventRecord(end));
                CHECK(cudaEventSynchronize(end));
                float ms = 0;
                CHECK(cudaEventElapsedTime(&ms, start, end));
                if (i >= 3)
                    times[w].push_back(ms);
            }
        CHECK(cudaEventDestroy(start));
        CHECK(cudaEventDestroy(end));
        for (int i = 0; i < 2; ++i) {
            std::sort(times[i].begin(), times[i].end());
            med[i] = times[i][times[i].size() / 2];
        }
    }
    printf("n=%d mode=%d seqs=%zu amp=%g diff=%d peak=%g stock=%.5f candidate=%.5f speedup=%.2f "
           "cpu_rows=%d max_scaled_error=%.7g\n",
           n, mode, lengths.size(), scale, diff, worst, med[0], med[1], med[1] > 0 ? med[0] / med[1] : 0,
           sampled, largest);
    fflush(stdout);
    for (void* p : {q, k, v, a, b})
        CHECK(cudaFree(p));
    for (void* p : {offsets_d, ids_d, tiles_d})
        CHECK(cudaFree(p));
    return diff != 0;
}

int main(int argc, char** argv) {
    bool quick = argc == 2 && strcmp(argv[1], "--quick") == 0;
    if (argc != 1 && !quick) {
        fprintf(stderr, "Usage: %s [--quick]\n", argv[0]);
        return 2;
    }
    CHECK(cudaFuncSetAttribute(wmma_bidirectional_flash_attn_d128_kernel,
                               cudaFuncAttributeMaxDynamicSharedMemorySize, sizeof(WmmaAttnSmem)));
    cudaFuncAttributes f;
    CHECK(cudaFuncGetAttributes(&f, sg_attn::attention_d128<false>));
    int blocks = 0;
    CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks, sg_attn::attention_d128<false>, 128, 0));
    printf("registers=%d shared=%zu local=%zu blocks=%d\n", f.numRegs, f.sharedSizeBytes, f.localSizeBytes,
           blocks);
    int bad = 0;
    // Fixed, graph-padded, and packed tails on a small grid for Compute Sanitizer.
    bad += test({33}, 0, 1.f, 0, 398, 2, 1);
    bad += test({65}, 1, 1.f, 0, 396, 2, 1);
    bad += test({1, 33, 64, 65}, 2, 1.f, 0, 395, 2, 1);
    bad += test({1, 32, 73, 105}, 2, 0.f, 0, 400, 4, 2);
    if (quick)
        return bad ? 1 : 0;
    for (int n : {1, 2, 7, 8, 9, 15, 16, 17, 31, 32, 33, 63, 64, 65, 96, 127, 129, 257})
        for (int mode : {0, 1})
            bad += test({n}, mode, 1.f, 0, 123 + n);
    for (float scale : {0.f, 0.01f, 1.f, 5.f, 100.f}) {
        bad += test({1, 3, 33, 31, 127, 64, 129, 19, 67}, 2, scale, 0, 577, 8, 8);
        bad += test({18, 117, 64, 145}, 2, scale, 0, 825, 32, 8);
    }
    bad += test({65, 16}, 2, 1.f, 0, 577, 8, 1, true);
    bad += test({48, 32, 1}, 2, 1.f, 0, 578, 8, 2, true);
    for (int n : {128, 256, 384, 512, 768, 1024, 1536, 2048, 2049, 2252, 4096, 8192})
        bad += test({n}, 1, 1.f, 15, 475 + n);
    bad += test({198, 255, 309, 111, 129, 298}, 2, 1.f, 15, 178);
    printf("failing cases=%d\n", bad);
    return bad ? 1 : 0;
}
