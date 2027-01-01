// gemma4_gemm_s8_epi_f32 ↔ cuBLAS INT8 + fitq2_i32_epilogue_f32_kernel 비트 동일 검증 + 마이크로벤치.
// 빌드: nvcc -O3 -arch=sm_86 -I kernels/sm86 scripts/cuda_tests/gemm_sm86_microtest.cu -lcublas -o /tmp/gemm_mt
// 실행: CUDA_VISIBLE_DEVICES=0 /tmp/gemm_mt
#include "../../kernels/sm86/gemma4_gemm_sm86.cu"
#include "../../kernels/sm86/fitq2_sm86.cu"
#include <cublas_v2.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#define CK(x) do { auto e_ = (x); if (e_ != 0) { printf("ERR %s:%d %d\n", __FILE__, __LINE__, int(e_)); exit(1); } } while (0)

static uint32_t rs = 12345;
static uint32_t rnd() { rs ^= rs << 13; rs ^= rs >> 17; rs ^= rs << 5; return rs; }

int main(int argc, char** argv) {
    struct S { int m, n, k; };
    std::vector<S> shapes = {{4096, 3840, 3840}, {4096, 15360, 3840}, {4096, 3840, 15360}, {3133, 4096, 8192},
                             {128, 8192, 3840}, {4096, 4096, 8192}, {3133, 15360, 15360}, {4096, 8192, 3840},
                             {200, 3840, 3840}, {4096, 5376, 21504}};
    cublasHandle_t h; CK(cublasCreate(&h));
    CK(cudaFuncSetAttribute(gemma4_gemm_s8_epi_f32_256x128, cudaFuncAttributeMaxDynamicSharedMemorySize,
                            g4gemm::SMEM_BIG));
    int bad = 0;
    for (auto s : shapes) {
        int M = s.m, N = s.n, K = s.k;
        std::vector<int8_t> ha(size_t(M) * K), hb(size_t(N) * K);
        for (auto& v : ha) v = int8_t(rnd() & 0xff);
        for (auto& v : hb) v = int8_t(rnd() & 0xff);
        std::vector<float> hamax(M), hrows(N); std::vector<int> hsum(M); std::vector<uint32_t> hsg(N / 32);
        for (int i = 0; i < M; ++i) { hamax[i] = 0.5f + (rnd() % 1000) * 1e-3f; hsum[i] = int(rnd() % 20000) - 10000; }
        for (int i = 0; i < N; ++i) hrows[i] = 1e-3f + (rnd() % 1000) * 1e-5f;
        for (auto& v : hsg) v = rnd();
        int8_t *da, *db; float *damax, *drows, *y0, *y1; int *dsum, *c32; uint32_t* dsg;
        CK(cudaMalloc(&da, ha.size())); CK(cudaMalloc(&db, hb.size()));
        CK(cudaMalloc(&damax, M * 4)); CK(cudaMalloc(&drows, N * 4)); CK(cudaMalloc(&dsum, M * 4));
        CK(cudaMalloc(&dsg, N / 8)); size_t Mp = (M + 3) / 4 * 4;
        CK(cudaMalloc(&c32, Mp * N * 4)); CK(cudaMalloc(&y0, size_t(M) * N * 4)); CK(cudaMalloc(&y1, size_t(M) * N * 4));
        CK(cudaMemcpy(da, ha.data(), ha.size(), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(db, hb.data(), hb.size(), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(damax, hamax.data(), M * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(drows, hrows.data(), N * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(dsum, hsum.data(), M * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(dsg, hsg.data(), N / 8, cudaMemcpyHostToDevice));
        uint32_t code = 8; float unit = 0.75f;
        for (uint32_t rot : {128u, 1u}) {
            auto ref = [&]() {
                int alpha = 1, beta = 0;
                CK(cublasGemmEx(h, CUBLAS_OP_T, CUBLAS_OP_N, N, int(Mp), K, &alpha, db, CUDA_R_8I, K, da, CUDA_R_8I, K,
                                &beta, c32, CUDA_R_32I, N, CUBLAS_COMPUTE_32I, CUBLAS_GEMM_DEFAULT));
                fitq2_i32_epilogue_f32_kernel<<<dim3(N / 128, (M + 15) / 16), 128>>>(c32, damax, dsum, drows, dsg, y0,
                                                                                    M, N, code, unit, rot);
            };
            // 형상 디스패치: M≥256 → 256×128, 128≤M<256 → 128×128(BIG_MIN_M로 임계 변경 가능, 비교용)
            const bool big = M >= (getenv("BIG_MIN_M") ? atoi(getenv("BIG_MIN_M")) : 256);
            auto cus = [&]() {
                if (big)
                    gemma4_gemm_s8_epi_f32_256x128<<<dim3((N / 128) * ((M + 255) / 256)), 256, g4gemm::SMEM_BIG>>>(
                        da, db, y1, damax, dsum, drows, dsg, M, N, K, code, unit, rot);
                else
                    gemma4_gemm_s8_epi_f32<<<dim3((N / 128) * ((M + 127) / 128)), 256>>>(da, db, y1, damax, dsum, drows,
                                                                                   dsg, M, N, K, code, unit, rot);
            };
            // cuBLAS는 Mp(4배수)행을 읽으므로 A 꼬리 패딩이 필요 없도록 M%4==0 형상만 cuBLAS Mp 그대로(3133은 읽기 초과 회피용 별도 할당 불필요: da 크기 M*K < Mp*K → 재할당)
            if (Mp != size_t(M)) {
                int8_t* dpad; CK(cudaMalloc(&dpad, Mp * K)); CK(cudaMemset(dpad, 0, Mp * K));
                CK(cudaMemcpy(dpad, da, size_t(M) * K, cudaMemcpyDeviceToDevice)); CK(cudaFree(da)); da = dpad;
            }
            CK(cudaMemset(y1, 0xff, size_t(M) * N * 4));
            ref(); cus(); CK(cudaGetLastError()); CK(cudaDeviceSynchronize());
            std::vector<float> r0(size_t(M) * N), r1(size_t(M) * N);
            CK(cudaMemcpy(r0.data(), y0, r0.size() * 4, cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(r1.data(), y1, r1.size() * 4, cudaMemcpyDeviceToHost));
            size_t diff = 0; double mad = 0;
            for (size_t i = 0; i < r0.size(); ++i)
                if (memcmp(&r0[i], &r1[i], 4)) { ++diff; mad = fmax(mad, fabs(double(r0[i]) - r1[i])); }
            cudaEvent_t e0, e1; cudaEventCreate(&e0); cudaEventCreate(&e1);
            const int IT = 20; float t0, t1;
            for (int w = 0; w < 3; ++w) ref();
            cudaEventRecord(e0); for (int i = 0; i < IT; ++i) ref(); cudaEventRecord(e1); cudaEventSynchronize(e1);
            cudaEventElapsedTime(&t0, e0, e1);
            for (int w = 0; w < 3; ++w) cus();
            cudaEventRecord(e0); for (int i = 0; i < IT; ++i) cus(); cudaEventRecord(e1); cudaEventSynchronize(e1);
            cudaEventElapsedTime(&t1, e0, e1);
            t0 /= IT; t1 /= IT;
            double ops = 2.0 * M * N * K;
            printf("%s M=%5d N=%5d K=%5d rot=%3u | cuBLAS+epi %.3f ms (%.0f TOPS) | fused %.3f ms (%.0f TOPS) | x%.3f | bitdiff %zu maxabs %.3g\n",
                   big ? "256x128" : "128x128", M, N, K, rot, t0, ops / t0 / 1e9, t1, ops / t1 / 1e9, t0 / t1, diff, mad);
            if (diff) ++bad;
        }
        cudaFree(da); cudaFree(db); cudaFree(damax); cudaFree(drows); cudaFree(dsum); cudaFree(dsg);
        cudaFree(c32); cudaFree(y0); cudaFree(y1);
    }
    printf(bad ? "FAIL %d\n" : "PASS\n", bad);
    return bad != 0;
}
