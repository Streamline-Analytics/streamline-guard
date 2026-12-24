// Exercise the production FFI, comparing against a scalar reference and an
// intermediate BF16 tensor computed by the dynamic-scaling SwiGLU kernel.
#include "../cuda/kernels.cu"
#include <random>
#include <vector>
#include <cstring>
using bf = __nv_bfloat16;
#define CHECK(expr)                                                                                          \
    do {                                                                                                     \
        int rc = (int)(expr);                                                                                \
        if (rc) {                                                                                            \
            fprintf(stderr, "Failure at line %d: status %d\n", __LINE__, rc);                                \
            exit(2);                                                                                         \
        }                                                                                                    \
    } while (0)

template <class T> T* alloc(size_t n) {
    T* p = nullptr;
    CHECK(cudaMalloc(&p, n * sizeof(T)));
    return p;
}
static bool equal_bytes(const void* a, const void* b, size_t n) {
    std::vector<unsigned char> x(n), y(n);
    CHECK(cudaMemcpy(x.data(), a, n, cudaMemcpyDeviceToHost));
    CHECK(cudaMemcpy(y.data(), b, n, cudaMemcpyDeviceToHost));
    if (x == y)
        return true;
    const size_t idx = std::mismatch(x.begin(), x.end(), y.begin()).first - x.begin();
    fprintf(stderr, "Mismatch at byte %zu: %u != %u\n", idx, x[idx], y[idx]);
    return false;
}
__global__ void reference(const bf* x, unsigned char* dst, __nv_fp8_e4m3* scales, bool fp4, int rows, int dim,
                          float scale) {
    const int row = blockIdx.y;
    const int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (col >= dim / 16)
        return;
    const int base = row * dim + col * 16;
    float values[16]{}, maximum = 0;
    if (row < rows) {
        for (int i = 0; i < 16; ++i) {
            values[i] = __bfloat162float(x[base + i]);
            const float v = fabsf(values[i]);
            if (isnan(v) || v > maximum)
                maximum = v;
        }
    }
    if (fp4) {
        const __nv_fp8_e4m3 local(isfinite(maximum) ? fminf(maximum / (6.f * scale), 448.f) : NAN);
        scales[swizzled_scale_offset(row, col, dim / 16)] = local;
        const float eff = float(local) * scale;
        const float inv = eff > 0 ? 1.0f / eff : 0.f;
        for (int i = 0; i < 8; ++i) {
            const float2 pair = make_float2(values[2 * i] * inv, values[2 * i + 1] * inv);
            dst[base / 2 + i] = __nv_cvt_float2_to_fp4x2(pair, __NV_E2M1, cudaRoundNearest);
        }
    } else {
        for (int i = 0; i < 16; ++i)
            reinterpret_cast<__nv_fp8_e4m3*>(dst)[base + i] = __nv_fp8_e4m3(values[i] * (1.f / scale));
    }
}

static int test(SgCudaCtx* ctx, int rows, int dim, bool dynamic_length, bool special) {
    const int pad = (rows + 127) / 128 * 128;
    const size_t size = size_t(pad) * dim;
    std::mt19937 gen(27 + rows);
    std::normal_distribution<float> d(0.f, 3.f);
    std::vector<bf> inputs(size_t(rows) * 2 * dim);
    for (auto& x : inputs)
        x = __float2bfloat16(d(gen));
    if (special) {
        inputs[3] = __float2bfloat16(NAN);
        inputs[20] = __float2bfloat16(-INFINITY);
        inputs[44] = __float2bfloat16(1e-35f);
        inputs[50] = __float2bfloat16(0.f);
    }
    auto gu = alloc<bf>(inputs.size()), mid = alloc<bf>(size);
    auto want = alloc<unsigned char>(size), out = alloc<unsigned char>(size);
    auto sw = alloc<unsigned char>(size / 16), expected = alloc<unsigned char>(size / 16);
    auto peak = alloc<uint32_t>(1);
    auto scale = alloc<float>(1);
    auto length = dynamic_length ? alloc<int>(1) : nullptr;
    if (length)
        CHECK(cudaMemcpy(length, &rows, 4, cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(gu, inputs.data(), inputs.size() * sizeof(bf), cudaMemcpyHostToDevice));
    CHECK(cudaStreamSynchronize(nullptr));
    const int grid = dynamic_length ? pad : rows;
    CHECK(sg_swiglu_interleaved_absmax_bf16(ctx, gu, mid, peak, length, grid, dim));
    float maximum;
    CHECK(cudaStreamSynchronize(ctx->stream));
    CHECK(cudaMemcpy(&maximum, peak, 4, cudaMemcpyDeviceToHost));
    unsigned failures = 0;
    for (bool fp4 : {false, true}) {
        for (float supplied : {0.f, 0.000317f, 0.0123f, 1.f}) {
            if (special && !supplied)
                continue;
            const float target = supplied ? supplied : std::max(maximum / (fp4 ? 2688.f : 448.f), 1e-12f);
            const dim3 grid_ref((dim / 16 + 127) / 128, pad);
            reference<<<grid_ref, 128, 0, ctx->stream>>>(mid, want, (__nv_fp8_e4m3*)expected, fp4, rows, dim,
                                                         target);
            CHECK(cudaGetLastError());
            for (int mode : {sg_quant::MaxReady, sg_quant::Values, sg_quant::GateUp}) {
                if (!supplied && mode == sg_quant::GateUp)
                    continue;
                auto src = mode == sg_quant::GateUp ? gu : mid;
                CHECK(cudaMemsetAsync(out, 0xcc, size, ctx->stream));
                CHECK(cudaMemsetAsync(sw, 0xcc, size / 16, ctx->stream));
                if (fp4)
                    CHECK(sg_quant_bf16_to_nvfp4(ctx, src, peak, out, sw, scale, length, grid, pad, dim, mode,
                                                 supplied));
                else
                    CHECK(sg_quant_bf16_to_fp8(ctx, src, peak, out, scale, length, grid, pad, dim, mode,
                                               supplied));
                CHECK(cudaStreamSynchronize(ctx->stream));
                float actual;
                CHECK(cudaMemcpy(&actual, scale, 4, cudaMemcpyDeviceToHost));
                if (actual != target || !equal_bytes(want, out, fp4 ? size / 2 : size) ||
                    (fp4 && !equal_bytes(expected, sw, size / 16))) {
                    fprintf(stderr, "rows=%d dim=%d mode=%d fp4=%d scale=%g expected=%g\n", rows, dim, mode,
                            fp4, actual, target);
                    ++failures;
                }
            }
        }
    }
    for (void* p : {gu, mid})
        CHECK(cudaFree(p));
    for (void* p : {out, want, sw, expected})
        CHECK(cudaFree(p));
    CHECK(cudaFree(peak));
    CHECK(cudaFree(scale));
    if (length)
        CHECK(cudaFree(length));
    printf("rows=%d dim=%d dynamic_length=%d special=%d failures=%u\n", rows, dim, dynamic_length, special,
           failures);
    return failures;
}
// The down and output projections reuse the norm buffer for their delta.
// Check the residual as well as that in-place output, including masked rows.
static int check_norm(SgCudaCtx* ctx, int rows, bool graph, bool residual, bool special = false) {
    constexpr int dim = 4096;
    constexpr float eps = 1.e-5f;
    const int pad = (rows + 127) / 128 * 128;
    const int grid = graph ? (rows + 63) / 64 * 64 : rows;
    const size_t n = size_t(grid) * dim;
    auto a = alloc<bf>(n), b = alloc<bf>(n), ref = alloc<bf>(n), out = alloc<bf>(n);
    auto w = alloc<bf>(dim);
    auto len = graph ? alloc<int>(1) : nullptr;
    if (graph)
        CHECK(cudaMemcpy(len, &rows, 4, cudaMemcpyHostToDevice));
    std::mt19937 gen(139 + rows);
    std::normal_distribution<float> dist(0.f, 2.f);
    auto fill = [&](bf* p, bf* q, size_t count) {
        std::vector<bf> data(count);
        for (auto& v : data)
            v = __float2bfloat16(dist(gen));
        CHECK(cudaMemcpy(p, data.data(), count * sizeof(bf), cudaMemcpyHostToDevice));
        if (q)
            CHECK(cudaMemcpy(q, data.data(), count * sizeof(bf), cudaMemcpyHostToDevice));
    };
    fill(w, nullptr, dim);
    fill(a, b, n);
    fill(ref, out, n);
    if (special) {
        const bf values[] = {__float2bfloat16(NAN), __float2bfloat16(-INFINITY)};
        CHECK(cudaMemcpy(a, values, sizeof(values), cudaMemcpyHostToDevice));
        CHECK(cudaMemcpy(b, values, sizeof(values), cudaMemcpyHostToDevice));
    }
    auto initial = alloc<bf>(n), delta = alloc<bf>(n);
    CHECK(cudaMemcpy(initial, b, n * sizeof(bf), cudaMemcpyDeviceToDevice));
    CHECK(cudaMemcpy(delta, out, n * sizeof(bf), cudaMemcpyDeviceToDevice));
    CHECK(cudaStreamSynchronize(nullptr));
    rmsnorm_fused_bf16_kernel<<<grid, 256, 0, ctx->stream>>>(a, residual ? ref : nullptr, w, ref, nullptr,
                                                             len, grid, dim, eps);
    CHECK(cudaGetLastError());
    CHECK(sg_rmsnorm_fused_bf16(ctx, b, residual ? out : nullptr, w, out, nullptr, len, grid, dim, eps));
    CHECK(cudaStreamSynchronize(ctx->stream));
    int failures = !equal_bytes(a, b, n * sizeof(bf)) || !equal_bytes(ref, out, n * sizeof(bf));

    // The fused path must preserve the residual, packed bytes and both scale
    // levels. Fill padding with sentinels to catch stale data on graph replay.
    const size_t bytes = size_t(pad) * dim;
    auto expected = alloc<unsigned char>(bytes), packed = alloc<unsigned char>(bytes);
    auto ref_sw = alloc<__nv_fp8_e4m3>(bytes / 16), sw = alloc<__nv_fp8_e4m3>(bytes / 16);
    auto act_scale = alloc<float>(1);
    for (bool fp4 : {false, true}) {
        const float scale = fp4 ? 0.00131f : 0.0107f;
        CHECK(cudaMemcpyAsync(b, initial, n * sizeof(bf), cudaMemcpyDeviceToDevice, ctx->stream));
        CHECK(cudaMemsetAsync(packed, 0xa5, bytes, ctx->stream));
        CHECK(cudaMemsetAsync(sw, 0xa5, bytes / 16, ctx->stream));
        CHECK(cudaMemsetAsync(act_scale, 0, sizeof(float), ctx->stream));
        reference<<<dim3(1, pad), 256, 0, ctx->stream>>>(ref, expected, ref_sw, fp4, rows, dim, scale);
        CHECK(cudaGetLastError());
        CHECK(sg_rmsnorm_quant_4096(ctx, b, residual ? delta : nullptr, w, packed, fp4 ? sw : nullptr,
                                    act_scale, len, grid, pad, eps, scale));
        CHECK(cudaStreamSynchronize(ctx->stream));
        float actual;
        CHECK(cudaMemcpy(&actual, act_scale, sizeof(float), cudaMemcpyDeviceToHost));
        failures += actual != scale;
        failures += !equal_bytes(a, b, n * sizeof(bf));
        failures += !equal_bytes(expected, packed, bytes / (fp4 ? 2 : 1));
        if (fp4)
            failures += !equal_bytes(ref_sw, sw, bytes / 16);
    }
    for (auto p : {a, b, ref, out, w, initial, delta})
        CHECK(cudaFree(p));
    for (auto p : {expected, packed})
        CHECK(cudaFree(p));
    CHECK(cudaFree(sw));
    CHECK(cudaFree(ref_sw));
    CHECK(cudaFree(act_scale));
    if (len)
        CHECK(cudaFree(len));
    printf("RMSNorm rows=%d graph=%d residual=%d special=%d failures=%d\n",
           rows, graph, residual, special, failures);
    return failures;
}

// Compare fused QKV splitting and rotary embedding with separately rotated
// Q and K. Local positions cross the Llama 4 scaling boundary and reset.
static int check_rope(SgCudaCtx* ctx, int rows, bool graph, bool packed) {
    constexpr int q = 4096, kv = 1024, width = q + 2 * kv;
    const int grid = graph ? (rows + 127) / 128 * 128 : rows;
    auto src = alloc<bf>(size_t(rows) * width);
    auto ref = alloc<bf>(size_t(grid) * width);
    auto out = alloc<bf>(size_t(grid) * width);
    auto freq = alloc<float>(64);
    auto pos = packed ? alloc<int>(rows) : nullptr;
    auto len = graph ? alloc<int>(1) : nullptr;
    std::mt19937 gen(rows);
    std::normal_distribution<float> normal;
    std::vector<bf> data(size_t(rows) * width);
    for (auto& x : data)
        x = __float2bfloat16(normal(gen));
    CHECK(cudaMemcpy(src, data.data(), data.size() * sizeof(bf), cudaMemcpyHostToDevice));
    float frequencies[64];
    for (int i = 0; i < 64; ++i)
        frequencies[i] = powf(10000.f, -float(i) / 64);
    CHECK(cudaMemcpy(freq, frequencies, sizeof(frequencies), cudaMemcpyHostToDevice));
    if (len)
        CHECK(cudaMemcpy(len, &rows, sizeof(rows), cudaMemcpyHostToDevice));
    if (pos) {
        std::vector<int> ids(rows);
        const int positions[] = {0, 1, 16383, 16384, 16385, 32768, 131071};
        for (int i = 0; i < rows; ++i)
            ids[i] = positions[i % 7];
        CHECK(cudaMemcpy(pos, ids.data(), rows * sizeof(int), cudaMemcpyHostToDevice));
    }
    CHECK(cudaStreamSynchronize(nullptr));
    const size_t bytes = size_t(grid) * width * sizeof(bf);
    CHECK(cudaMemsetAsync(ref, 0x5c, bytes, ctx->stream));
    CHECK(cudaMemsetAsync(out, 0x5c, bytes, ctx->stream));
    for (int offset : {0, q, q + kv}) {
        const size_t pitch = (offset ? kv : q) * sizeof(bf);
        CHECK(cudaMemcpy2DAsync(ref + grid * offset, pitch, src + offset, width * sizeof(bf), pitch, rows,
                                cudaMemcpyDeviceToDevice, ctx->stream));
    }
    CHECK(sg_yarn_rope_l4(ctx, ref, ref + grid * q, freq, pos, len, grid, 32, 8, 128, 1.028f, .05f, 16384.f));
    CHECK(sg_split_qkv_yarn_rope_l4(ctx, src, out, out + grid * q, out + grid * (q + kv), freq, pos, len,
                                    grid, 32, 8, 128, 1.028f, .05f, 16384.f));
    CHECK(cudaStreamSynchronize(ctx->stream));
    const int failures = !equal_bytes(ref, out, bytes);
    for (auto p : {src, ref, out})
        CHECK(cudaFree(p));
    CHECK(cudaFree(freq));
    if (pos)
        CHECK(cudaFree(pos));
    if (len)
        CHECK(cudaFree(len));
    printf("RoPE rows=%d graph=%d packed=%d failures=%d\n", rows, graph, packed, failures);
    return failures;
}

int main(int argc, char** argv) {
    bool quick = argc == 2 && strcmp(argv[1], "--quick") == 0;
    if (argc != 1 && !quick)
        return 2;
    void* raw = nullptr;
    int mode = 0;
    CHECK(sg_cuda_init(&raw, &mode));
    SgCudaCtx* ctx = static_cast<SgCudaCtx*>(raw);
    int failures = 0;
    failures += test(ctx, 3, 64, false, true);
    failures += test(ctx, 9, 192, true, false);
    failures += check_norm(ctx, 1, false, false);
    failures += check_norm(ctx, 7, true, true);
    failures += check_norm(ctx, 3, false, true, true);
    failures += check_rope(ctx, 7, true, false);
    failures += check_rope(ctx, 11, false, true);
    if (!quick) {
        failures += check_rope(ctx, 384, false, false);
        failures += check_rope(ctx, 2252, true, false);
        failures += check_rope(ctx, 2049, false, true);
        for (bool residual : {false, true}) {
            failures += check_norm(ctx, 300, true, residual);
            failures += check_norm(ctx, 384, false, residual);
            failures += check_norm(ctx, 2252, true, residual);
        }
        for (int n : {1, 63, 127, 128, 129, 384}) {
            for (int dim : {4096, 14336})
                failures += test(ctx, n, dim, n % 2, false);
        }
    }
    sg_cuda_destroy(raw);
    return failures ? 1 : 0;
}
