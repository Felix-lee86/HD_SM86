// Gemma 4 sm_86 커널 모듈 `gemma4_fq2_sm86` — FITQ2 전치 MMA 디코드·검증(gemma4_fq2_mma_c{8..11}, cp.async 심층 파이프라인).
// gemma4_sm86.cu 를 기능별로 분할한 파일(커널 본문·__launch_bounds__ 불변). 공용 정의는 gemma4_common.cuh.
// 호스트는 `Gemma4Kernels::load()`가 gemma4_*_sm86 cubin 전체를 로드하고 커널 이름으로 자동 라우팅한다.

#include "gemma4_common.cuh"

namespace g4q {
using u32 = uint32_t;
constexpr float kNorm128 = 0.08838834764831844f;

__device__ __forceinline__ void bfly(float& a, float& b) {
  const float x = a;
  a = x + b;
  b = x - b;
}
__device__ __forceinline__ float fstep(float x, int d) {
  const float y = __shfl_xor_sync(0xffffffffu, x, d);
  return (threadIdx.x & d) ? y - x : x + y;
}
// fq2::fht128과 같은 연산 순서.
__device__ __forceinline__ float4 fht128(float4 x) {
  bfly(x.x, x.y); bfly(x.z, x.w);
  bfly(x.x, x.z); bfly(x.y, x.w);
#pragma unroll
  for (int d = 1; d < 32; d *= 2) {
    x.x = fstep(x.x, d); x.y = fstep(x.y, d);
    x.z = fstep(x.z, d); x.w = fstep(x.w, d);
  }
  return x;
}
__device__ __forceinline__ float4 signs4(float4 x, const u32* bits, u32 i) {
  if (bits) {
    const u32 s = bits[i >> 5] >> (i & 31);
    if (s & 1) x.x = -x.x;
    if (s & 2) x.y = -x.y;
    if (s & 4) x.z = -x.z;
    if (s & 8) x.w = -x.w;
  }
  return x;
}
__device__ __forceinline__ float accumulate(float y, int dot, float scale, float centre, int sum) {
  return fmaf(scale, float(dot) - centre * float(sum), y);
}
__device__ __forceinline__ void cp16_cg(void* dst, const void* src) {
  const u32 d = (u32)__cvta_generic_to_shared(dst);
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(d), "l"(src));
}
__device__ __forceinline__ void cp16_ca_z(void* dst, const void* src, u32 src_bytes) {
  const u32 d = (u32)__cvta_generic_to_shared(dst);
  asm volatile("cp.async.ca.shared.global [%0], [%1], 16, %2;" ::"r"(d), "l"(src), "r"(src_bytes));
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;"); }
template <int N>
__device__ __forceinline__ void cp_wait() { asm volatile("cp.async.wait_group %0;" ::"n"(N)); }
__device__ __forceinline__ void mma_act_w(int4& d, u32 a0, u32 a1, u32 a2, u32 a3, u32 b0, u32 b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
      : "+r"(d.x), "+r"(d.y), "+r"(d.z), "+r"(d.w)
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
// fq2::tile_row_m16과 같은 디코드(C=9·11 3워드 무분기, 그 밖은 공용 tile_row).
template <int C>
__device__ __forceinline__ uint4 tile_row_m16(const u32* w, int r) {
  using fq2::fold;
  if constexpr (C == 9) {
    constexpr u32 k00 = FQ2_K0[0], k01 = FQ2_K0[1], k02 = FQ2_K0[2], k03 = FQ2_K0[3];
    constexpr u32 pairs = 0x03030303u, mask24 = 0x00ffffffu;
    const int bit_end = 24 * (r + 1);
    const int i2 = (bit_end - 1) >> 5;
    const int i1 = i2 ? i2 - 1 : 11;
    const int i0 = i1 ? i1 - 1 : 11;
    const u32 sh = ((bit_end - 1) & 31) + 1;
    const u32 w2 = w[i2], w1 = w[i1], w0 = w[i0];
    const u32 hi = __funnelshift_lc(w2, w1, sh);
    const u32 lo = __funnelshift_lc(w1, w0, sh);
    const u32 q0 = fold((__funnelshift_rc(hi, lo, 18) & mask24) * k00);
    const u32 q1 = fold((__funnelshift_rc(hi, lo, 12) & mask24) * k01);
    const u32 q2 = fold((__funnelshift_rc(hi, lo, 6) & mask24) * k02);
    const u32 q3 = fold((hi & mask24) * k03);
    const u32 v = w[12 + r];
    return make_uint4(q0 + 4u * (v & pairs), q1 + 4u * ((v >> 2) & pairs), q2 + 4u * ((v >> 4) & pairs),
                      q3 + 4u * ((v >> 6) & pairs));
  } else if constexpr (C == 11) {
    constexpr u32 k00 = FQ2_K0[0], k01 = FQ2_K0[1], k02 = FQ2_K0[2], k03 = FQ2_K0[3];
    constexpr u32 k10 = FQ2_K1[0], k11 = FQ2_K1[1], k12 = FQ2_K1[2], k13 = FQ2_K1[3];
    constexpr u32 pairs = 0x03030303u, nib = 0x0f0f0f0fu;
    const int bit_end = 40 * (r + 1);
    const int i2 = (bit_end - 1) >> 5;
    const int i1 = i2 ? i2 - 1 : 19;
    const int i0 = i1 ? i1 - 1 : 19;
    const u32 sh = ((bit_end - 1) & 31) + 1;
    const u32 w2 = w[i2], w1 = w[i1], w0 = w[i0];
    const u32 hi = __funnelshift_lc(w2, w1, sh);
    const u32 lo = __funnelshift_lc(w1, w0, sh);
    const u32 s0 = __funnelshift_rc(hi, lo, 30);
    const u32 s1 = __funnelshift_rc(hi, lo, 20);
    const u32 s2 = __funnelshift_rc(hi, lo, 10);
    const u32 s3 = hi;
    const u32 q0 = fold(s0 * k00) + ((s0 * k10) & nib);
    const u32 q1 = fold(s1 * k01) + ((s1 * k11) & nib);
    const u32 q2 = fold(s2 * k02) + ((s2 * k12) & nib);
    const u32 q3 = fold(s3 * k03) + ((s3 * k13) & nib);
    const u32 v = w[20 + r];
    return make_uint4(q0 + 4u * (v & pairs), q1 + 4u * ((v >> 2) & pairs), q2 + 4u * ((v >> 4) & pairs),
                      q3 + 4u * ((v >> 6) & pairs));
  } else {
    return fq2::tile_row<C>(w, r);
  }
}

// 호스트 Fitq2GroupArgsC와 같은 배치(투영 1~4개 묶음, M=1..8 공용).
struct Desc {
  const void* streams;
  const float* rows;
  const u32* out_signs;
  float* y;
  u32 n, tile_begin, code_id;
  float unit;
  u32 rot_out, pad;
};
struct Args {
  const int8_t* a;
  const float* scales;
  const int* sums;
  float* part;
  u32* counters;
  u32 k, m, count, s;
  Desc d[4];
};

template <int C>
struct Cfg {
  static constexpr u32 W = fq2_words(C);
  static constexpr u32 KBS = 8 * W + 4;  // kb 한 줄 = CTA 8타일 연속 + 뱅크 패딩 4워드(공용과 같은 배치)
  static constexpr u32 WST = 8 * KBS;    // 단당 가중치 u32
  static constexpr u32 AST = 8 * 36;     // 단당 활성 int(8토큰 × 144 B)
  static constexpr u32 STAGE = WST + AST;
  // CTA 3개/SM(smem 102 KB 구성)을 지키는 최대 단 수: fq3 4단, fq3p5·fq4·fq4p5 3단.
  static constexpr u32 NST = 8192u / STAGE >= 4 ? 4u : 3u;
  static constexpr u32 SMEM = NST * STAGE > 1040 ? NST * STAGE : 1040;
};

__device__ __forceinline__ void cp16_cg_s(u32 dst, const void* src) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(dst), "l"(src));
}
__device__ __forceinline__ void cp16_ca_zs(u32 dst, const void* src, u32 src_bytes) {
  asm volatile("cp.async.ca.shared.global [%0], [%1], 16, %2;" ::"r"(dst), "l"(src), "r"(src_bytes));
}
__device__ __forceinline__ void cp4_ca_zs(u32 dst, const void* src, u32 src_bytes) {
  asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;" ::"r"(dst), "l"(src), "r"(src_bytes));
}

// 단 = [가중치 WST u32 | 활성 8토큰 × 36 u32]. 활성 행은 128 B + 패딩 16 B이고, 패딩의 u32 32·33에
// 그 토큰의 블록 스케일·합을 함께 싣는다(루프 안 전역 스케일 로드·주소 계산 제거).
template <int C>
__device__ __forceinline__ void body(const Args& A, u32* sm) {
  using G = Cfg<C>;
  constexpr u32 W = G::W, KBS = G::KBS, NST = G::NST, NQ = 2 * W, STB = G::STAGE * 4;
  constexpr float centre = fq2_centre_s8(C);
  const u32 gx = blockIdx.x;
  u32 p = A.count - 1;
  for (u32 i = 0; i + 1 < A.count; ++i) {
    if (gx < A.d[i + 1].tile_begin) { p = i; break; }
  }
  const Desc& D = A.d[p];
  const u32 local_bx = gx - D.tile_begin;
  const u32 tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  const u32 S = A.s, s = blockIdx.y, K = A.k, M = A.m, N = D.n, n0 = local_bx * 128;
  const u32 nb = K / 128, per = (nb + S - 1) / S, b0 = s * per, b1 = min(nb, b0 + per);
  const u32 sm_base = (u32)__cvta_generic_to_shared(sm);
  // 가중치 발행: 워프 w가 kb 8b+w 줄의 CTA 8타일 연속 구간(8W u32)을 복사. 블록마다 8·stride_kb 진행.
  const size_t wstep = size_t(8) * size_t(N >> 4) * W;  // u32
  const uint4* wsrc = reinterpret_cast<const uint4*>(static_cast<const u32*>(D.streams) + size_t(local_bx * 8) * W +
                                                     size_t(8 * b0 + warp) * size_t(N >> 4) * W) + lane;
  const u32 wdst = sm_base + (warp * KBS) * 4 + lane * 16;
  // 활성·스케일 발행: tid<64 → 토큰 tid/8의 16 B 조각, 64..71 → 스케일, 72..79 → 합(4 B). 비활성 토큰은 0.
  const u32 xr = tid < 64 ? (tid >> 3) : ((tid - 64) & 7);
  const bool xrole = tid < 80;
  const bool xvalid = xrole && xr < M;
  const char* xsrc;
  u32 xstep, xdst;
  if (tid < 64) {
    xsrc = reinterpret_cast<const char*>(A.a + size_t(xr) * K + size_t(b0) * 128 + (tid & 7) * 16);
    xstep = 128;
    xdst = sm_base + (G::WST + xr * 36 + (tid & 7) * 4) * 4;
  } else {
    const bool is_sum = tid >= 72;
    xsrc = is_sum ? reinterpret_cast<const char*>(A.sums + size_t(xr) * nb + b0)
                  : reinterpret_cast<const char*>(A.scales + size_t(xr) * nb + b0);
    xstep = 4;
    xdst = sm_base + (G::WST + xr * 36 + 32 + (is_sum ? 1 : 0)) * 4;
  }
  if (!xvalid) xsrc = reinterpret_cast<const char*>(A.a);
  const u32 xbytes = xvalid ? (tid < 64 ? 16u : 4u) : 0u;
  auto issue = [&](u32 slot) {
    const u32 so = slot * STB;
#pragma unroll
    for (u32 i = 0; i * 32 < NQ; ++i) {
      if (i * 32 + lane < NQ) cp16_cg_s(wdst + so + i * 512, wsrc + i * 32);
    }
    wsrc += wstep / 4;
    if (tid < 64) cp16_ca_zs(xdst + so, xsrc, xbytes);
    else if (xrole) cp4_ca_zs(xdst + so, xsrc, xbytes);
    if (xvalid) xsrc += xstep;
    cp_commit();
  };

#pragma unroll
  for (u32 i = 0; i + 1 < NST; ++i) {
    if (b0 + i < b1) issue(i);
    else cp_commit();
  }
  // 전치 MMA: A = 가중치 16행(행 g, g+8), B = 활성 8토큰(토큰 g). 스레드 (g,t)의 결과는 행 g·g+8 × 토큰 2t·2t+1.
  // 정수 내적은 배치와 무관하게 정확하고, (토큰, 행)마다 같은 accumulate 사슬을 같은 순서로 밟는다 → 비트 동일.
  // 비활성 토큰은 스케일·합이 0이라 누산해도 값이 그대로이고(fmaf(0, x, v) = v) 출력하지 않는다.
  const u32 tk0 = 2 * t, tk1 = 2 * t + 1;
  float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
  u32 slot = 0, wslot = NST - 1;
#pragma unroll 1
  for (u32 b = b0; b < b1; ++b) {
    cp_wait<NST - 2>();
    __syncthreads();  // 블록 b 전원 도착 + 블록 b-1 소비 완료 → 그 단에 b+NST-1 발행
    if (b + NST - 1 < b1) issue(wslot);
    else cp_commit();
    const u32* st = sm + slot * G::STAGE;
    const u32* xa = st + G::WST + g * 36;
    const float2 ss0 = *reinterpret_cast<const float2*>(st + G::WST + tk0 * 36 + 32);
    const float2 ss1 = *reinterpret_cast<const float2*>(st + G::WST + tk1 * 36 + 32);
    const u32* sp = st + warp * W;
    int4 d = make_int4(0, 0, 0, 0);
#pragma unroll
    for (u32 h = 0; h < 2; ++h) {
      const u32 kbl = 4 * h + t;
      const uint4 al = reinterpret_cast<const uint4*>(xa)[kbl];
      const u32* tw = sp + kbl * KBS;
      const uint4 w0 = tile_row_m16<C>(tw, int(g));
      const uint4 w1 = tile_row_m16<C>(tw, int(g + 8));
      mma_act_w(d, w0.x, w1.x, w0.y, w1.y, al.x, al.y);
      mma_act_w(d, w0.z, w1.z, w0.w, w1.w, al.z, al.w);
    }
    const int su0 = __float_as_int(ss0.y), su1 = __float_as_int(ss1.y);
    v.x = accumulate(v.x, d.x, ss0.x, centre, su0);
    v.z = accumulate(v.z, d.z, ss0.x, centre, su0);
    v.y = accumulate(v.y, d.y, ss1.x, centre, su1);
    v.w = accumulate(v.w, d.w, ss1.x, centre, su1);
    slot = slot + 1 == NST ? 0 : slot + 1;
    wslot = wslot + 1 == NST ? 0 : wslot + 1;
  }
  cp_wait<0>();

  const bool act0 = tk0 < M, act1 = tk1 < M;
  const u32 c = warp * 16 + g, col = lane * 4;
  float4 sr = *reinterpret_cast<const float4*>(D.rows + n0 + col);
  sr.x *= D.unit; sr.y *= D.unit; sr.z *= D.unit; sr.w *= D.unit;
  float* ep = reinterpret_cast<float*>(sm);  // [8][128], 단 영역 재사용
  __syncthreads();
  if (S == 1) {
    if (act0) { ep[tk0 * 128 + c] = v.x; ep[tk0 * 128 + c + 8] = v.z; }
    if (act1) { ep[tk1 * 128 + c] = v.y; ep[tk1 * 128 + c + 8] = v.w; }
    __syncthreads();
    if (warp < M) {
      float4 acc = *reinterpret_cast<const float4*>(ep + warp * 128 + col);
      acc.x *= sr.x; acc.y *= sr.y; acc.z *= sr.z; acc.w *= sr.w;
      if (D.rot_out == 128) {
        acc = signs4(fht128(acc), D.out_signs, n0 + col);
        acc = make_float4(acc.x * kNorm128, acc.y * kNorm128, acc.z * kNorm128, acc.w * kNorm128);
      }
      *reinterpret_cast<float4*>(D.y + size_t(warp) * N + n0 + col) = acc;
    }
    return;
  }
  // S >= 2: 타일별 [S, M, 128] 부분합 → 마지막 도착 CTA가 sp=0..S-1 고정 순서로 합산(공용과 같은 배치·순서).
  float* ws = A.part + size_t(gx) * S * M * 128;
  if (act0) { float* dst = ws + (s * M + tk0) * 128 + c; dst[0] = v.x; dst[8] = v.z; }
  if (act1) { float* dst = ws + (s * M + tk1) * 128 + c; dst[0] = v.y; dst[8] = v.w; }
  __syncthreads();
  u32* flag = sm + 1024;
  if (tid == 0) {
    u32 old;
    asm volatile("atom.acq_rel.gpu.global.inc.u32 %0, [%1], %2;" : "=r"(old) : "l"(A.counters + gx), "r"(S - 1) : "memory");
    *flag = (old == S - 1) ? 1u : 0u;
  }
  __syncthreads();
  if (!*flag) return;
  if (warp < M) {
    float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
    for (u32 q = 0; q < S; ++q) {
      const float4 pv = __ldcg(reinterpret_cast<const float4*>(ws + (q * M + warp) * 128 + col));
      acc.x += pv.x; acc.y += pv.y; acc.z += pv.z; acc.w += pv.w;
    }
    acc.x *= sr.x; acc.y *= sr.y; acc.z *= sr.z; acc.w *= sr.w;
    if (D.rot_out == 128) {
      acc = signs4(fht128(acc), D.out_signs, n0 + col);
      acc = make_float4(acc.x * kNorm128, acc.y * kNorm128, acc.z * kNorm128, acc.w * kNorm128);
    }
    *reinterpret_cast<float4*>(D.y + size_t(warp) * N + n0 + col) = acc;
  }
}
}  // namespace g4q

// grid(Σ N/128, S), block 256, M=1..8, K%128==0, 묶음 안 코드 동일. 코드별 커널(런타임 코드 분기 0).
#define G4Q_MMA(C)                                                                            \
  extern "C" __global__ void __launch_bounds__(256, 3) gemma4_fq2_mma_c##C(const g4q::Args args) { \
    __shared__ alignas(16) uint32_t sm[g4q::Cfg<C>::SMEM];                                    \
    g4q::body<C>(args, sm);                                                                   \
  }

G4Q_MMA(8)

G4Q_MMA(9)

G4Q_MMA(10)

G4Q_MMA(11)
