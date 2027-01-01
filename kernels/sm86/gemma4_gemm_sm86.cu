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

// 대형 타일 변형: CTA 256×128×64, 8워프(4×2), 워프 64×64 = m16n8k32 4×8(k32당 ldmatrix 8회 : MMA 32회),
// 동적 smem NST단(단 24 KiB: A 16 KiB + B 8 KiB), 1 CTA/SM. 에필로그는 같은 smem을 128행씩 2회 재사용한다.
// 계약은 128×128 변형과 같다. grid((N/128)·ceil(M/256), 1, 1), block(256, 1, 1), 동적 smem NST·24 KiB.
namespace g4gemm {
constexpr int BM2 = 256;
constexpr int TILE_A2 = BM2 * BK, TILE_B2 = BN * BK, STAGE2 = TILE_A2 + TILE_B2;

template <int S>
__device__ __forceinline__ void gemm256x128_body(
    const int8_t* __restrict__ a, const int8_t* __restrict__ b, float* __restrict__ y,
    const float* __restrict__ amax, const int* __restrict__ sum_a, const float* __restrict__ rows,
    const uint32_t* __restrict__ out_signs, uint32_t M, uint32_t N, uint32_t K, uint32_t code_id,
    float unit, uint32_t rot_out, uint8_t* smem) {
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int wm = warp >> 1, wn = warp & 1;
    const u32 nm = (M + BM2 - 1) / BM2, nn = N / BN, gw = 8 * nn;
    const u32 bid = blockIdx.x, fm = (bid / gw) * 8, gs = min(nm - fm, 8u), r = bid % gw;
    const u32 m0 = (fm + r % gs) * BM2, n0 = (r / gs) * BN;
    const u32 sbase = u32(__cvta_generic_to_shared(smem));
    const int KT = int(K / BK);

    // 단 적재: 스레드당 A 4청크 + B 2청크(16 B). 행 = tid/4 + 64·i, 청크 = tid%4(스위즐 오프셋 i 무관 + 행 기준).
    const int rr0 = tid >> 2, c = tid & 3;
    const int8_t* ga = a + size_t(rr0) * K + c * 16;
    const int8_t* gb = b + size_t(n0 + rr0) * K + c * 16;
    int abytes[4];
    u32 aoff[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        u32 m = m0 + rr0 + i * 64;
        abytes[i] = m < M ? 16 : 0;
        aoff[i] = (m < M ? m : 0u) - u32(rr0);  // ga 기준 행 증분(꼬리 행은 행 0을 가리켜 0 채움)
    }
    const u32 so = swz(rr0, c);  // (rr0 + 64i)>>1 & 3 == rr0>>1 & 3 → 행 64i 오프셋만 더하면 된다
    auto load = [&](int stage, int kt) {
        u32 sa = sbase + stage * STAGE2, sb = sa + TILE_A2;
        size_t ko = size_t(kt) * BK;
#pragma unroll
        for (int i = 0; i < 4; ++i) cp16(sa + so + i * 64 * BK, ga + size_t(aoff[i]) * K + ko, abytes[i]);
#pragma unroll
        for (int i = 0; i < 2; ++i) cp16(sb + so + i * 64 * BK, gb + size_t(i * 64) * K + ko, 16);
    };

    int acc[4][8][4];
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int j = 0; j < 8; ++j)
#pragma unroll
            for (int e = 0; e < 4; ++e) acc[i][j][e] = 0;

#pragma unroll
    for (int s = 0; s < S - 1; ++s) {
        if (s < KT) load(s, s);
        asm volatile("cp.async.commit_group;\n");
    }

    const int j8 = lane >> 3, r8 = lane & 7;
    const int arow = wm * 64 + r8 + (j8 & 1) * 8, achk = j8 >> 1;
    const int brow = wn * 64 + r8 + (j8 >> 1) * 8, bchk = j8 & 1;

    // 레지스터 단편 2중 버퍼(k32 0/1): 다음 k32 단편 ldmatrix를 현재 MMA 32회와 겹치고,
    // k-타일당 배리어 1회를 두 MMA 묶음 사이에 둔다(배리어 대기 중에도 MMA 발행).
    u32 af[2][4][4], bf[2][8][2];
    auto ldfrag = [&](int buf, int stage, int ks) {
        u32 sa = sbase + stage * STAGE2, sb = sa + TILE_A2;
#pragma unroll
        for (int mi = 0; mi < 4; ++mi)
            ldm4(sa + swz(arow + mi * 16, ks * 2 + achk), af[buf][mi][0], af[buf][mi][1], af[buf][mi][2],
                 af[buf][mi][3]);
#pragma unroll
        for (int np = 0; np < 4; ++np)
            ldm4(sb + swz(brow + np * 16, ks * 2 + bchk), bf[buf][2 * np][0], bf[buf][2 * np][1],
                 bf[buf][2 * np + 1][0], bf[buf][2 * np + 1][1]);
    };
    auto mmas = [&](int buf) {
#pragma unroll
        for (int mi = 0; mi < 4; ++mi)
#pragma unroll
            for (int ni = 0; ni < 8; ++ni) mma(acc[mi][ni], af[buf][mi], bf[buf][ni][0], bf[buf][ni][1]);
    };
    asm volatile("cp.async.wait_group %0;\n" ::"n"(S - 2));
    __syncthreads();
    ldfrag(0, 0, 0);
    int rst = 0, wst = S - 1;
    for (int kt = 0; kt < KT; ++kt) {
        ldfrag(1, rst, 1);
        // wst = (kt-1)%S: 직전 반복 배리어 이후 모든 워프가 이 단 읽기를 마쳤다.
        if (kt + S - 1 < KT) load(wst, kt + S - 1);
        asm volatile("cp.async.commit_group;\n");
        mmas(0);
        asm volatile("cp.async.wait_group %0;\n" ::"n"(S - 2));
        __syncthreads();
        rst = rst + 1 == S ? 0 : rst + 1;
        wst = wst + 1 == S ? 0 : wst + 1;
        if (kt + 1 < KT) ldfrag(0, rst, 0);
        mmas(1);
    }
    asm volatile("cp.async.wait_group 0;\n");
    __syncthreads();

    // 융합 에필로그(128×128 변형과 같은 식·같은 레인 배치): 128행씩 2회 smem i32 스테이징.
    int* epi = reinterpret_cast<int*>(smem);
    const u32 col = n0 + lane * 4;
    float4 sr = *reinterpret_cast<const float4*>(rows + col);
    sr.x *= unit; sr.y *= unit; sr.z *= unit; sr.w *= unit;
    const float centre = fq2_centre_s8(code_id);
    const int g = lane >> 2, t4 = lane & 3;
#pragma unroll
    for (int p = 0; p < 2; ++p) {
        if ((wm >> 1) == p) {
            const int rb = (wm & 1) * 64;
#pragma unroll
            for (int mi = 0; mi < 4; ++mi)
#pragma unroll
                for (int ni = 0; ni < 8; ++ni) {
                    int rl = rb + mi * 16 + g, cl = wn * 64 + ni * 8 + t4 * 2;
                    *reinterpret_cast<int2*>(epi + rl * EPI_LD + cl) = make_int2(acc[mi][ni][0], acc[mi][ni][1]);
                    *reinterpret_cast<int2*>(epi + (rl + 8) * EPI_LD + cl) = make_int2(acc[mi][ni][2], acc[mi][ni][3]);
                }
        }
        __syncthreads();
#pragma unroll 4
        for (int i = 0; i < 16; ++i) {
            int lr = warp * 16 + i;
            u32 m = m0 + p * 128 + lr;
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
}  // namespace g4gemm

#ifndef G4GEMM256_NST
#define G4GEMM256_NST 3
#endif
namespace g4gemm {
constexpr int SMEM_BIG = G4GEMM256_NST * STAGE2;  // 호스트가 MAX_DYNAMIC_SHARED_SIZE_BYTES로 올릴 동적 smem
static_assert(128 * EPI_LD * 4 <= SMEM_BIG, "에필로그 128행 스테이징이 동적 smem을 넘는다");
}  // namespace g4gemm
extern "C" __global__ void __launch_bounds__(256, 1) gemma4_gemm_s8_epi_f32_256x128(
    const int8_t* __restrict__ a, const int8_t* __restrict__ b, float* __restrict__ y,
    const float* __restrict__ amax, const int* __restrict__ sum_a, const float* __restrict__ rows,
    const uint32_t* __restrict__ out_signs, uint32_t M, uint32_t N, uint32_t K, uint32_t code_id,
    float unit, uint32_t rot_out) {
    extern __shared__ __align__(128) uint8_t g4gemm_dsm[];
    g4gemm::gemm256x128_body<G4GEMM256_NST>(a, b, y, amax, sum_a, rows, out_signs, M, N, K, code_id, unit, rot_out,
                                            g4gemm_dsm);
}


// ───────────── 청크 FFN 2패스 융합(FITQ2, down rot_in = 128) ─────────────
// K1 gemma4_gemm_gu_128x128: gate·up s8 GEMM을 공유 A 1회 적재로 함께 누산하고, 에필로그에서
//   g4_gu_a8(v2)와 같은 연산 순서로 dequant → out_signs H128 역회전 → gelu_tanh(g)·u → dsign → H128(rot 128)까지
//   끝내 양자화 직전 값 h[M, N](f32)를 1회 기록한다(gate/up i32 중간 버퍼 2개 → f32 1개).
// K2 gemma4_gu_a8_fin: h 1회 읽기(레지스터 보관) → 행 amax → A8(s8 자연 순서) + g4_a8_meta(v2).
// 정수 누산은 순서와 무관하고, 부동소수 단계는 g4_gu_a8과 같은 식·같은 레인 배치(레인 = 128열 묶음의 연속 4열),
// amax는 순서 무관, 행 합은 |Σ| < 2^24 정수라 f32 축약 순서와 무관 → 출력 q·osx·osq 비트 동일.
// 타일: CTA 128×128×64, 8워프(4×2), 워프 32×64 = m16n8k32 2×8 × {gate, up}(누산기 128 reg).
// 동적 smem 3단 × (A 8 KiB + Bg 8 KiB + Bu 8 KiB) = 72 KiB, 에필로그는 같은 smem에 64행 × {g, u} i32 스테이징 2회.
// 계약: N % 128 == 0(128열 묶음 = 타일), K % 64 == 0, 포인터 16 B 정렬, M 임의. grid((N/128)·ceil(M/128)), block 256.
namespace g4gemm {
constexpr int STAGE_GU = 3 * TILE;               // A + Bg + Bu
constexpr int SMEM_GU = NST * STAGE_GU;          // 73728 B
constexpr int GU_ROWS = 64;                      // 에필로그 스테이징 행 수
static_assert(2 * GU_ROWS * EPI_LD * 4 <= SMEM_GU, "gu 에필로그 스테이징이 동적 smem을 넘는다");
}  // namespace g4gemm

extern "C" __global__ void __launch_bounds__(256, 1) gemma4_gemm_gu_128x128(
    const int8_t* __restrict__ a, const int8_t* __restrict__ bg, const int8_t* __restrict__ bu,
    float* __restrict__ h, const float* __restrict__ sx, const float* __restrict__ sq,
    const float* __restrict__ sr_g, const float* __restrict__ sr_u, const uint32_t* __restrict__ sg_g,
    const uint32_t* __restrict__ sg_u, float unit_g, float unit_u, float corr_g, float corr_u,
    const uint32_t* __restrict__ dsign, uint32_t M, uint32_t N, uint32_t K) {
    using namespace g4gemm;
    extern __shared__ __align__(128) uint8_t g4gu_dsm[];
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int wm = warp >> 1, wn = warp & 1;
    const u32 nm = (M + BM - 1) / BM, nn = N / BN, gw = 8 * nn;
    const u32 bid = blockIdx.x, fm = (bid / gw) * 8, gs = min(nm - fm, 8u), r = bid % gw;
    const u32 m0 = (fm + r % gs) * BM, n0 = (r / gs) * BN;
    const u32 sbase = u32(__cvta_generic_to_shared(g4gu_dsm));
    const int KT = int(K / BK);

    // 단 적재: 스레드당 A·Bg·Bu 각 2청크(16 B). 꼬리 행은 src-size 0(0 채움).
    const int8_t* ga[2];
    size_t gbo[2];
    u32 so[2];
    int abytes[2];
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        int idx = tid + i * NT, rr = idx >> 2, c = idx & 3;
        bool ok = m0 + rr < M;
        ga[i] = a + size_t(ok ? m0 + rr : 0) * K + c * 16;
        gbo[i] = size_t(n0 + rr) * K + c * 16;
        abytes[i] = ok ? 16 : 0;
        so[i] = swz(rr, c);
    }
    auto load = [&](int stage, int kt) {
        u32 sa = sbase + stage * STAGE_GU;
        size_t ko = size_t(kt) * BK;
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            cp16(sa + so[i], ga[i] + ko, abytes[i]);
            cp16(sa + TILE + so[i], bg + gbo[i] + ko, 16);
            cp16(sa + 2 * TILE + so[i], bu + gbo[i] + ko, 16);
        }
    };

    int accg[2][8][4], accu[2][8][4];
#pragma unroll
    for (int i = 0; i < 2; ++i)
#pragma unroll
        for (int j = 0; j < 8; ++j)
#pragma unroll
            for (int e = 0; e < 4; ++e) accg[i][j][e] = accu[i][j][e] = 0;

#pragma unroll
    for (int s = 0; s < NST - 1; ++s) {
        if (s < KT) load(s, s);
        asm volatile("cp.async.commit_group;\n");
    }

    const int j8 = lane >> 3, r8 = lane & 7;
    const int arow = wm * 32 + r8 + (j8 & 1) * 8, achk = j8 >> 1;
    const int brow = wn * 64 + r8 + (j8 >> 1) * 8, bchk = j8 & 1;

    // 레지스터 단편 2중 버퍼(k32 0/1, 256×128 변형과 같은 파이프라인): 다음 k32 단편 ldmatrix를 현재 MMA 32회와 겹치고
    // k-타일당 배리어 1회를 두 MMA 묶음 사이에 둔다.
    u32 af[2][2][4], bgf[2][8][2], buf[2][8][2];
    auto ldfrag = [&](int fb, int stage, int ks) {
        u32 sa = sbase + stage * STAGE_GU;
#pragma unroll
        for (int mi = 0; mi < 2; ++mi)
            ldm4(sa + swz(arow + mi * 16, ks * 2 + achk), af[fb][mi][0], af[fb][mi][1], af[fb][mi][2], af[fb][mi][3]);
#pragma unroll
        for (int np = 0; np < 4; ++np)
            ldm4(sa + TILE + swz(brow + np * 16, ks * 2 + bchk), bgf[fb][2 * np][0], bgf[fb][2 * np][1],
                 bgf[fb][2 * np + 1][0], bgf[fb][2 * np + 1][1]);
#pragma unroll
        for (int np = 0; np < 4; ++np)
            ldm4(sa + 2 * TILE + swz(brow + np * 16, ks * 2 + bchk), buf[fb][2 * np][0], buf[fb][2 * np][1],
                 buf[fb][2 * np + 1][0], buf[fb][2 * np + 1][1]);
    };
    auto mmas = [&](int fb) {
#pragma unroll
        for (int mi = 0; mi < 2; ++mi)
#pragma unroll
            for (int ni = 0; ni < 8; ++ni) mma(accg[mi][ni], af[fb][mi], bgf[fb][ni][0], bgf[fb][ni][1]);
#pragma unroll
        for (int mi = 0; mi < 2; ++mi)
#pragma unroll
            for (int ni = 0; ni < 8; ++ni) mma(accu[mi][ni], af[fb][mi], buf[fb][ni][0], buf[fb][ni][1]);
    };
    asm volatile("cp.async.wait_group %0;\n" ::"n"(NST - 2));
    __syncthreads();
    ldfrag(0, 0, 0);
    int rst = 0, wst = NST - 1;
    for (int kt = 0; kt < KT; ++kt) {
        ldfrag(1, rst, 1);
        if (kt + NST - 1 < KT) load(wst, kt + NST - 1);
        asm volatile("cp.async.commit_group;\n");
        mmas(0);
        asm volatile("cp.async.wait_group %0;\n" ::"n"(NST - 2));
        __syncthreads();
        rst = rst + 1 == NST ? 0 : rst + 1;
        wst = wst + 1 == NST ? 0 : wst + 1;
        if (kt + 1 < KT) ldfrag(0, rst, 0);
        mmas(1);
    }
    asm volatile("cp.async.wait_group 0;\n");
    __syncthreads();

    // 융합 에필로그: 64행씩 {g, u} i32 스테이징 → 워프 1개가 행 1개(128열 = 레인당 연속 4열)를 g4_gu_a8(v2) 순서로.
    int* eg = reinterpret_cast<int*>(g4gu_dsm);
    int* eu = eg + GU_ROWS * EPI_LD;
    const int g = lane >> 2, t4 = lane & 3;
    const int gi = int(n0) + 4 * lane;
    const uint32_t swg = __ldg(sg_g + (gi >> 5)), swu = __ldg(sg_u + (gi >> 5));
    const uint32_t nib = (__ldg(dsign + (gi >> 5)) >> (gi & 31)) & 0xFu;
#pragma unroll
    for (int p = 0; p < 2; ++p) {
        if ((wm >> 1) == p) {
            const int rb = (wm & 1) * 32;
#pragma unroll
            for (int mi = 0; mi < 2; ++mi)
#pragma unroll
                for (int ni = 0; ni < 8; ++ni) {
                    int rl = rb + mi * 16 + g, cl = wn * 64 + ni * 8 + t4 * 2;
                    *reinterpret_cast<int2*>(eg + rl * EPI_LD + cl) = make_int2(accg[mi][ni][0], accg[mi][ni][1]);
                    *reinterpret_cast<int2*>(eg + (rl + 8) * EPI_LD + cl) = make_int2(accg[mi][ni][2], accg[mi][ni][3]);
                    *reinterpret_cast<int2*>(eu + rl * EPI_LD + cl) = make_int2(accu[mi][ni][0], accu[mi][ni][1]);
                    *reinterpret_cast<int2*>(eu + (rl + 8) * EPI_LD + cl) = make_int2(accu[mi][ni][2], accu[mi][ni][3]);
                }
        }
        __syncthreads();
#pragma unroll 2
        for (int i = 0; i < 8; ++i) {
            int lr = warp * 8 + i;
            u32 m = m0 + p * GU_ROWS + lr;
            if (m >= M) break;
            const int4 ca = *reinterpret_cast<const int4*>(eg + lr * EPI_LD + lane * 4);
            const int4 cc = *reinterpret_cast<const int4*>(eu + lr * EPI_LD + lane * 4);
            const float xs = __ldg(sx + m) * (1.f / 127.f);
            const float sqr = (float)__float_as_int(__ldg(sq + m));
            const float cg = corr_g * sqr, cu = corr_u * sqr;
            const float4 gv = g4_h128_out(g4_epi4(ca, xs, cg, sr_g, unit_g, gi), swg, gi, lane);
            const float4 uv = g4_h128_out(g4_epi4(cc, xs, cu, sr_u, unit_u, gi), swu, gi, lane);
            const float a0 = g4_gelu_tanh(gv.x) * uv.x, a1 = g4_gelu_tanh(gv.y) * uv.y;
            const float a2 = g4_gelu_tanh(gv.z) * uv.z, a3 = g4_gelu_tanh(gv.w) * uv.w;
            float v0 = nib & 1u ? -a0 : a0, v1 = nib & 2u ? -a1 : a1;
            float v2 = nib & 4u ? -a2 : a2, v3 = nib & 8u ? -a3 : a3;
            float x, y;
            x = v0; y = v1; v0 = x + y; v1 = x - y;
            x = v2; y = v3; v2 = x + y; v3 = x - y;
            x = v0; y = v2; v0 = x + y; v2 = x - y;
            x = v1; y = v3; v1 = x + y; v3 = x - y;
#pragma unroll
            for (int s = 0; s < 5; ++s) {
                const float sg = ((lane >> s) & 1) ? -1.0f : 1.0f;
                v0 = fmaf(sg, v0, __shfl_xor_sync(full, v0, 1 << s));
                v1 = fmaf(sg, v1, __shfl_xor_sync(full, v1, 1 << s));
                v2 = fmaf(sg, v2, __shfl_xor_sync(full, v2, 1 << s));
                v3 = fmaf(sg, v3, __shfl_xor_sync(full, v3, 1 << s));
            }
            *reinterpret_cast<float4*>(h + size_t(m) * N + gi) = make_float4(v0, v1, v2, v3);
        }
        __syncthreads();
    }
}

// K2: 행당 1 CTA(512스레드), 스레드당 float4 최대 12개를 레지스터에 두고 amax → A8(g4_gu_a8 v2와 같은 식).
// 계약: K % 4 == 0, K ≤ 512·4·12 = 24576. grid(M), block(512).
#define G4_GU_FIN_NT 512
#define G4_GU_FIN_MAXV 12
extern "C" __global__ void __launch_bounds__(G4_GU_FIN_NT) gemma4_gu_a8_fin(
    const float* __restrict__ h, int8_t* __restrict__ q, float* __restrict__ osx, float* __restrict__ osq, int K,
    float scale) {
    constexpr int NT = G4_GU_FIN_NT, NW = NT / 32;
    __shared__ float red[NW];
    const int row = blockIdx.x, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, k4 = K >> 2;
    const size_t base = (size_t)row * K;
    const float4* hr = reinterpret_cast<const float4*>(h + base);
    float4 v[G4_GU_FIN_MAXV];
    float mx = 0.f;
#pragma unroll
    for (int j = 0; j < G4_GU_FIN_MAXV; ++j) {
        const int i = tid + j * NT;
        v[j] = i < k4 ? __ldg(hr + i) : make_float4(0.f, 0.f, 0.f, 0.f);
        mx = fmaxf(mx, fmaxf(fmaxf(fabsf(v[j].x), fabsf(v[j].y)), fmaxf(fabsf(v[j].z), fabsf(v[j].w))));
    }
    mx = g4_warp_max(mx);
    if (!lane) red[warp] = mx;
    __syncthreads();
#pragma unroll
    for (int i = 0; i < NW; ++i) mx = fmaxf(mx, red[i]);
    __syncthreads();
    const float inv = mx > 0 ? 127.f / mx : 0.f;
    int total = 0;
#pragma unroll
    for (int j = 0; j < G4_GU_FIN_MAXV; ++j) {
        const int i = tid + j * NT;
        if (i < k4) {
            const int t0 = __float2int_rn(v[j].x * inv), t1 = __float2int_rn(v[j].y * inv);
            const int t2 = __float2int_rn(v[j].z * inv), t3 = __float2int_rn(v[j].w * inv);
            total += t0 + t1 + t2 + t3;
            const unsigned w = (t0 & 255u) | ((t1 & 255u) << 8) | ((t2 & 255u) << 16) | ((t3 & 255u) << 24);
            *reinterpret_cast<unsigned*>(q + base + g4_a8_col(4 * i, true)) = w;
        }
    }
    const float s = g4_block_sum<NT>((float)total, red);
    if (!tid) g4_a8_meta(osx, osq, row, mx, scale, s, true);
}
