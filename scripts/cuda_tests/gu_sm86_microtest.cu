// 청크 FFN 2패스 융합(gemma4_gemm_gu_128x128 + gemma4_gu_a8_fin) ↔ cuBLAS(gate) + cuBLAS(up) + gemma4_gu_a8_w32_v2
// 출력 q·osx·osq 비트 동일 검증 + 마이크로벤치(FITQ2 v2, down rot_in = 128).
// 빌드: nvcc -O3 -arch=sm_86 -I kernels/sm86 scripts/cuda_tests/gu_sm86_microtest.cu -lcublas -o /tmp/gu_mt
// 실행: CUDA_VISIBLE_DEVICES=0 /tmp/gu_mt
#include "../../kernels/sm86/gemma4_gemm_sm86.cu"
#include "../../kernels/sm86/gemma4_prefill_sm86.cu"
#include <cublas_v2.h>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#define CK(x) do { auto e_ = (x); if (e_ != 0) { printf("ERR %s:%d %d\n", __FILE__, __LINE__, int(e_)); exit(1); } } while (0)

static uint32_t rs = 987654321u;
static uint32_t rnd() { rs ^= rs << 13; rs ^= rs >> 17; rs ^= rs << 5; return rs; }

template <class T> static T* dup(const std::vector<T>& v) {
    T* d; CK(cudaMalloc(&d, v.size() * sizeof(T)));
    CK(cudaMemcpy(d, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice)); return d;
}

int main() {
    struct S { int m, n, k; const char* tag; };
    // n = K_ffn(gate/up 출력 = down 입력), k = hidden
    std::vector<S> shapes = {{4096, 15360, 3840, "12B"}, {4096, 21504, 5376, "31B"},
                             {3133, 15360, 3840, "12B-tail"}, {200, 21504, 5376, "31B-small"}};
    cublasHandle_t hb; CK(cublasCreate(&hb));
    CK(cudaFuncSetAttribute(gemma4_gemm_gu_128x128, cudaFuncAttributeMaxDynamicSharedMemorySize, g4gemm::SMEM_GU));
    int bad = 0;
    for (auto s : shapes) {
        const int M = s.m, N = s.n, K = s.k, Mp = (M + 3) / 4 * 4;
        std::vector<int8_t> ha(size_t(Mp) * K, 0), hg(size_t(N) * K), hu(size_t(N) * K);
        for (size_t i = 0; i < size_t(M) * K; ++i) ha[i] = int8_t(rnd() & 0xff);
        for (auto& v : hg) v = int8_t(rnd() & 0xff);
        for (auto& v : hu) v = int8_t(rnd() & 0xff);
        std::vector<float> hsx(M), hsq(M), hrg(N), hru(N);
        for (int i = 0; i < M; ++i) {
            hsx[i] = 0.5f + (rnd() % 1000) * 1e-3f;
            int sum = int(rnd() % 20000) - 10000; memcpy(&hsq[i], &sum, 4);
        }
        for (int i = 0; i < N; ++i) { hrg[i] = 2e-5f + (rnd() % 1000) * 1e-7f; hru[i] = 2e-5f + (rnd() % 1000) * 1e-7f; }
        std::vector<uint32_t> hsg(N / 32), hsu(N / 32), hds(N / 32);
        for (auto& v : hsg) v = rnd();
        for (auto& v : hsu) v = rnd();
        for (auto& v : hds) v = rnd();
        int8_t *da = dup(ha), *dg = dup(hg), *du = dup(hu);
        float *dsx = dup(hsx), *dsq = dup(hsq), *drg = dup(hrg), *dru = dup(hru);
        uint32_t *dsg = dup(hsg), *dsu = dup(hsu), *dds = dup(hds);
        int *gacc, *uacc; float *hbuf, *osx0, *osq0, *osx1, *osq1; int8_t *q0, *q1;
        CK(cudaMalloc(&gacc, size_t(Mp) * N * 4)); CK(cudaMalloc(&uacc, size_t(Mp) * N * 4));
        CK(cudaMalloc(&hbuf, size_t(M) * N * 4));
        CK(cudaMalloc(&q0, size_t(M) * N)); CK(cudaMalloc(&q1, size_t(M) * N));
        CK(cudaMalloc(&osx0, M * 4)); CK(cudaMalloc(&osq0, M * 4)); CK(cudaMalloc(&osx1, M * 4)); CK(cudaMalloc(&osq1, M * 4));
        const float ug = 0.75f, uu = 0.625f, cg = -0.5f, cu = 1.25f, scale = 1.0f / sqrtf(128.f);
        auto ref_gemm = [&]() {
            int alpha = 1, beta = 0;
            CK(cublasGemmEx(hb, CUBLAS_OP_T, CUBLAS_OP_N, N, Mp, K, &alpha, dg, CUDA_R_8I, K, da, CUDA_R_8I, K, &beta,
                            gacc, CUDA_R_32I, N, CUBLAS_COMPUTE_32I, CUBLAS_GEMM_DEFAULT));
            CK(cublasGemmEx(hb, CUBLAS_OP_T, CUBLAS_OP_N, N, Mp, K, &alpha, du, CUDA_R_8I, K, da, CUDA_R_8I, K, &beta,
                            uacc, CUDA_R_32I, N, CUBLAS_COMPUTE_32I, CUBLAS_GEMM_DEFAULT));
        };
        auto ref_gu = [&]() {
            gemma4_gu_a8_w32_v2<<<M, 1024>>>(gacc, uacc, dsx, dsq, drg, dru, dsg, dsu, ug, uu, cg, cu, dds, q0, osx0,
                                             osq0, N, 128, scale);
        };
        auto k1 = [&]() {
            gemma4_gemm_gu_128x128<<<(N / 128) * ((M + 127) / 128), 256, g4gemm::SMEM_GU>>>(
                da, dg, du, hbuf, dsx, dsq, drg, dru, dsg, dsu, ug, uu, cg, cu, dds, M, N, K);
        };
        auto k2 = [&]() { gemma4_gu_a8_fin<<<M, G4_GU_FIN_NT>>>(hbuf, q1, osx1, osq1, N, scale); };
        CK(cudaMemset(q1, 0x5a, size_t(M) * N));
        ref_gemm(); ref_gu(); k1(); k2(); CK(cudaGetLastError()); CK(cudaDeviceSynchronize());
        std::vector<int8_t> r0(size_t(M) * N), r1(size_t(M) * N);
        std::vector<float> x0(M), x1(M), s0(M), s1(M);
        CK(cudaMemcpy(r0.data(), q0, r0.size(), cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(r1.data(), q1, r1.size(), cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(x0.data(), osx0, M * 4, cudaMemcpyDeviceToHost)); CK(cudaMemcpy(x1.data(), osx1, M * 4, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(s0.data(), osq0, M * 4, cudaMemcpyDeviceToHost)); CK(cudaMemcpy(s1.data(), osq1, M * 4, cudaMemcpyDeviceToHost));
        size_t dq = 0, dx = 0, ds = 0; int mq = 0;
        for (size_t i = 0; i < r0.size(); ++i) if (r0[i] != r1[i]) { ++dq; mq = std::max(mq, abs(int(r0[i]) - int(r1[i]))); }
        for (int i = 0; i < M; ++i) { dx += memcmp(&x0[i], &x1[i], 4) != 0; ds += memcmp(&s0[i], &s1[i], 4) != 0; }
        cudaEvent_t e0, e1; cudaEventCreate(&e0); cudaEventCreate(&e1);
        auto tm = [&](auto f) {
            for (int w = 0; w < 3; ++w) f();
            const int IT = 10; float t;
            cudaEventRecord(e0); for (int i = 0; i < IT; ++i) f(); cudaEventRecord(e1); cudaEventSynchronize(e1);
            cudaEventElapsedTime(&t, e0, e1); return t / IT;
        };
        float tg = tm(ref_gemm), ta = tm(ref_gu), t1 = tm(k1), t2 = tm(k2);
        float tr = tg + ta, tf = t1 + t2;
        printf("%-9s M=%5d N=%5d K=%5d | ref cuBLAS×2 %.3f + gu_a8 %.3f = %.3f ms | K1 %.3f + K2 %.3f = %.3f ms | x%.3f | "
               "bitdiff q %zu (max %d) osx %zu osq %zu\n",
               s.tag, M, N, K, tg, ta, tr, t1, t2, tf, tr / tf, dq, mq, dx, ds);
        if (dq || dx || ds) ++bad;
        cudaFree(da); cudaFree(dg); cudaFree(du); cudaFree(dsx); cudaFree(dsq); cudaFree(drg); cudaFree(dru);
        cudaFree(dsg); cudaFree(dsu); cudaFree(dds); cudaFree(gacc); cudaFree(uacc); cudaFree(hbuf);
        cudaFree(q0); cudaFree(q1); cudaFree(osx0); cudaFree(osq0); cudaFree(osx1); cudaFree(osq1);
    }
    printf(bad ? "FAIL %d\n" : "PASS\n", bad);
    return bad != 0;
}
