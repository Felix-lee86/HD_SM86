// SM86 전용 s8×s8 IMMA GEMM + FITQ2 i32→f32 에필로그 융합(청크 프리필 선형층).
//
// y[M, N] = epi(A[M, K] · B[N, K]ᵀ)  — A = 행 양자화 활성(s8, 행 스케일 amax/127·합 sum_a),
// B = 언팩된 가중치(s8, 행 = 출력 열), epi = fitq2_i32_epilogue_f32_kernel과 같은 식(+rot_out=128 역-FHT).
// 정수 누산은 순서와 무관하게 정확하므로 cuBLAS INT8 + 에필로그 2단 경로와 출력이 비트 동일하다.
// i32 중간 버퍼 쓰기·읽기(M·N·8 B)와 에필로그 런치 1회를 없앤다.
//
// 타일: CTA 128×128×64, 8워프(2×4), 워프 64×32 = m16n8k32 4×4, cp.async 16 B 3단, XOR 스위즐(ldmatrix 충돌 0).
// 에필로그: 누산기를 64행씩 smem(i32)에 내린 뒤 워프 1개가 행 1개(128열 = 레인당 4열)를 맡아
// 공용 에필로그와 같은 레인 배치로 fht128을 수행한다.
// 계약: N % 128 == 0, K % 64 == 0, 포인터 16 B 정렬. M은 임의(꼬리 행은 0 채움·저장 가드).
// grid((N/128)·ceil(M/128), 1, 1), block(256, 1, 1), 정적 smem 48 KiB.
#include "gemma4_common.cuh"

namespace g4gemm {
using u32 = uint32_t;
constexpr int BM = 128, BN = 128, BK = 64, NST = 3, NT = 256;
constexpr int TILE = BM * BK;   // 단 1개 A(또는 B) 바이트
constexpr int EPI_LD = BN + 8;  // i32 단위 행 간격(int2 저장 반워프 충돌 0)
constexpr float norm128 = 0.08838834764831844f;
constexpr u32 full = 0xffffffffu;

__device__ __forceinline__ u32 swz(int row, int chunk) {
    return u32(row * BK + ((chunk ^ ((row >> 1) & 3)) << 4));
}
__device__ __forceinline__ void cp16(u32 dst, const void* src, int bytes) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(dst), "l"(src), "r"(bytes));
}
__device__ __forceinline__ void ldm4(u32 addr, u32& r0, u32& r1, u32& r2, u32& r3) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
}
__device__ __forceinline__ void mma(int* d, const u32* a, u32 b0, u32 b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

// fitq2_sm86.cu fq2::fht128/signs4와 같은 연산 순서(비트 동일 계약).
__device__ __forceinline__ void butterfly(float& a, float& b) { float x = a; a = x + b; b = x - b; }
__device__ __forceinline__ float step(float x, int d) {
    float y = __shfl_xor_sync(full, x, d);
    return (threadIdx.x & d) ? y - x : x + y;
}
__device__ __forceinline__ float4 fht128(float4 x) {
    butterfly(x.x, x.y); butterfly(x.z, x.w);
    butterfly(x.x, x.z); butterfly(x.y, x.w);
#pragma unroll
    for (int d = 1; d < 32; d *= 2) {
        x.x = step(x.x, d); x.y = step(x.y, d);
        x.z = step(x.z, d); x.w = step(x.w, d);
    }
    return x;
}
__device__ __forceinline__ float4 signs4(float4 x, const u32* bits, u32 i) {
    if (bits) {
        u32 s = bits[i >> 5] >> (i & 31);
        if (s & 1) x.x = -x.x;
        if (s & 2) x.y = -x.y;
        if (s & 4) x.z = -x.z;
        if (s & 8) x.w = -x.w;
    }
    return x;
}
}  // namespace g4gemm

extern "C" __global__ void __launch_bounds__(256, 2) gemma4_gemm_s8_epi_f32(
    const int8_t* __restrict__ a, const int8_t* __restrict__ b, float* __restrict__ y,
    const float* __restrict__ amax, const int* __restrict__ sum_a, const float* __restrict__ rows,
    const uint32_t* __restrict__ out_signs, uint32_t M, uint32_t N, uint32_t K, uint32_t code_id,
    float unit, uint32_t rot_out) {
    using namespace g4gemm;
    __shared__ __align__(128) uint8_t smem[NST * 2 * TILE];
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int wm = warp >> 2, wn = warp & 3;
    // 그룹 래스터(GROUP_M=8): 동시 상주 CTA가 A 8타일 × B 다수 타일을 공유해 L2(6 MB) 재사용을 키운다.
    const u32 nm = (M + BM - 1) / BM, nn = N / BN, gw = 8 * nn;
    const u32 bid = blockIdx.x, fm = (bid / gw) * 8, gs = min(nm - fm, 8u), r = bid % gw;
    const u32 m0 = (fm + r % gs) * BM, n0 = (r / gs) * BN;
    const u32 sbase = u32(__cvta_generic_to_shared(smem));
    const int KT = int(K / BK);

    // 단 적재: 스레드당 A 2청크 + B 2청크(16 B). 꼬리 행은 src-size 0(0 채움).
    const int8_t* ga[2];
    const int8_t* gb[2];
    u32 so[2];
    int abytes[2];
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        int idx = tid + i * NT, rr = idx >> 2, c = idx & 3;
        bool ok = m0 + rr < M;
        ga[i] = a + size_t(ok ? m0 + rr : 0) * K + c * 16;
        gb[i] = b + size_t(n0 + rr) * K + c * 16;
        abytes[i] = ok ? 16 : 0;
        so[i] = swz(rr, c);
    }
    auto load = [&](int stage, int kt) {
        u32 sa = sbase + stage * 2 * TILE, sb = sa + TILE;
        size_t ko = size_t(kt) * BK;
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            cp16(sa + so[i], ga[i] + ko, abytes[i]);
            cp16(sb + so[i], gb[i] + ko, 16);
        }
    };

    int acc[4][4][4];
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int j = 0; j < 4; ++j)
#pragma unroll
            for (int e = 0; e < 4; ++e) acc[i][j][e] = 0;

#pragma unroll
    for (int s = 0; s < NST - 1; ++s) {
        if (s < KT) load(s, s);
        asm volatile("cp.async.commit_group;\n");
    }

    // ldmatrix 주소 성분(레인 고정).
    const int j8 = lane >> 3, r8 = lane & 7;
    const int arow = wm * 64 + r8 + (j8 & 1) * 8, achk = j8 >> 1;
    const int brow = wn * 32 + r8 + (j8 >> 1) * 8, bchk = j8 & 1;

    for (int kt = 0; kt < KT; ++kt) {
        asm volatile("cp.async.wait_group %0;\n" ::"n"(NST - 2));
        __syncthreads();
        int nk = kt + NST - 1;
        if (nk < KT) load(nk % NST, nk);
        asm volatile("cp.async.commit_group;\n");
        u32 sa = sbase + (kt % NST) * 2 * TILE, sb = sa + TILE;
#pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            u32 af[4][4], bf[4][2];
#pragma unroll
            for (int mi = 0; mi < 4; ++mi)
                ldm4(sa + swz(arow + mi * 16, ks * 2 + achk), af[mi][0], af[mi][1], af[mi][2], af[mi][3]);
#pragma unroll
            for (int np = 0; np < 2; ++np)
                ldm4(sb + swz(brow + np * 16, ks * 2 + bchk), bf[2 * np][0], bf[2 * np][1], bf[2 * np + 1][0],
                     bf[2 * np + 1][1]);
#pragma unroll
            for (int mi = 0; mi < 4; ++mi)
#pragma unroll
                for (int ni = 0; ni < 4; ++ni) mma(acc[mi][ni], af[mi], bf[ni][0], bf[ni][1]);
        }
    }
    asm volatile("cp.async.wait_group 0;\n");
    __syncthreads();

    // 융합 에필로그: fitq2_i32_epilogue_f32_kernel과 같은 식·같은 레인 배치.
    int* epi = reinterpret_cast<int*>(smem);
    const u32 col = n0 + lane * 4;
    float4 sr = *reinterpret_cast<const float4*>(rows + col);
    sr.x *= unit; sr.y *= unit; sr.z *= unit; sr.w *= unit;
    const float centre = fq2_centre_s8(code_id);
    const int g = lane >> 2, t4 = lane & 3;
#pragma unroll
    for (int p = 0; p < 2; ++p) {
        if (wm == p) {
#pragma unroll
            for (int mi = 0; mi < 4; ++mi)
#pragma unroll
                for (int ni = 0; ni < 4; ++ni) {
                    int r = mi * 16 + g, c = wn * 32 + ni * 8 + t4 * 2;
                    *reinterpret_cast<int2*>(epi + r * EPI_LD + c) = make_int2(acc[mi][ni][0], acc[mi][ni][1]);
                    *reinterpret_cast<int2*>(epi + (r + 8) * EPI_LD + c) = make_int2(acc[mi][ni][2], acc[mi][ni][3]);
                }
        }
        __syncthreads();
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            int lr = warp * 8 + i;
            u32 m = m0 + p * 64 + lr;
            if (m >= M) break;
            int4 ci = *reinterpret_cast<const int4*>(epi + lr * EPI_LD + lane * 4);
            float sc = amax[m] * (1.0f / 127.0f);
            float off = centre * float(sum_a[m]);
            float4 v = make_float4(
                (float(ci.x) - off) * sc * sr.x,
                (float(ci.y) - off) * sc * sr.y,
                (float(ci.z) - off) * sc * sr.z,
                (float(ci.w) - off) * sc * sr.w);
            if (rot_out == 128) {
                v = signs4(fht128(v), out_signs, col);
                v.x *= norm128; v.y *= norm128; v.z *= norm128; v.w *= norm128;
            }
            *reinterpret_cast<float4*>(y + size_t(m) * N + col) = v;
        }
        __syncthreads();
    }
}
