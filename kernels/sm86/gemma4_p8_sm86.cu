// Gemma 4 sm_86 커널 모듈 `gemma4_p8_sm86` — M=1 INT8 A8 dp4a GEMV·MoE 슬롯 GEMV·plain8·A8 양자화/RHT(gemma4_p8_*, quant_q8b64, rht_in_q8).
// gemma4_sm86.cu 를 기능별로 분할한 파일(커널 본문·__launch_bounds__ 불변). 공용 정의는 gemma4_common.cuh.
// 호스트는 `Gemma4Kernels::load()`가 gemma4_*_sm86 cubin 전체를 로드하고 커널 이름으로 자동 라우팅한다.

#include "gemma4_common.cuh"

// ───────────────────────────── HD-P3-B2: INT8 A8 × FITQ 1.0 packed M=1 GEMV(__dp4a) ─────────────────────────────
// 활성 x_rot(f32, 회전 기저)를 64원소 블록마다 대칭 int8(scale = amax/127)로 양자화하고, 가중치 바이트 q를
// 정수 중심화(q − cb)한 int8 4개와 __dp4a 1명령으로 곱·누산한다. 블록(64열 = 타일 4개) 끝에서만 FP32 스케일 적용:
//   Σ_k (q_k − centre)·x_k = Σ_b s_b·[ Σ (q − cb)·xq  −  (centre − cb)·Σ xq ]
// cb: split 티어(t3p5~t6)는 floor(centre) — q ≤ 127 + cb라 (q + 128 − cb)는 바이트 자리올림 없이 [0,255],
//     ^0x80으로 정확한 int8(q − cb). 비분할(t2~t3, q ∈ [0,255])은 cb = 128(^0x80만).
// 정수 누산은 블록 안에서 |Σ| ≤ 128·127·16 < 2^24 → float 변환 정확.
// 워프 w는 64열 청크 c = w, w+NW, ...를 맡고(청크 안 타일 4개 연속), 링 단 1개 = 같은 청크의 타일 2개.

// 64원소 블록 대칭 int8 양자화: grid = ceil(K/64 / 8), block = 256(워프 = 블록). xs[b] = {amax/127, Σxq}.
extern "C" __global__ void __launch_bounds__(256)
gemma4_quant_q8b64_f32(const float* __restrict__ x, int8_t* __restrict__ xq, float2* __restrict__ xs, int K) {
  const int b = blockIdx.x * 8 + (threadIdx.x >> 5);
  if (b >= (K >> 6)) return;  // 워프 균일 가드
  const int lane = threadIdx.x & 31;
  const float2 v = *reinterpret_cast<const float2*>(x + (size_t)b * 64 + 2 * lane);
  g4_quant64_warp(v.x, v.y, lane, xq + (size_t)b * 64, xs + b);
}

// qwen4_rht_in_f32와 같은 산술(y 비트 동일) + 64원소 블록 A8 양자화 융합(별도 양자화 런치 제거).
// grid = (K/rot, M), block = clamp(rot/2, 32, 1024), 동적 smem = rot·4 B. rot ≥ 64(2의 거듭제곱).
extern "C" __global__ void __launch_bounds__(1024)
gemma4_rht_in_q8_f32(const float* __restrict__ x, const uint32_t* __restrict__ sign_bits, float* __restrict__ y,
                     int8_t* __restrict__ xq, float2* __restrict__ xs, int K, int rot, float scale) {
  extern __shared__ float g4_rq_sm[];
  const int tid = threadIdx.x;
  const int nt = blockDim.x;
  const size_t off = (size_t)blockIdx.y * K + (size_t)blockIdx.x * rot;
  const int gbase = blockIdx.x * rot;
  for (int i = tid; i < rot; i += nt) {
    const float v = x[off + i];
    const int gi = gbase + i;
    const uint32_t neg = (__ldg(sign_bits + (gi >> 5)) >> (gi & 31)) & 1u;
    // rot과 nt는 32의 배수다. 처음 5단은 워프 안에서 같은 순서로 계산하여
    // 공유 메모리 왕복과 CTA 배리어 5회를 없앤다. 상위 레인은 항상 하위 값에서 뺀다.
    float a = neg ? -v : v;
#pragma unroll
    for (int h = 1; h < 32; h <<= 1) {
      const float b = __shfl_xor_sync(0xffffffffu, a, h);
      a = (i & h) ? b - a : a + b;
    }
    g4_rq_sm[i] = a;
  }
  __syncthreads();
  for (int h = 32; h < rot; h <<= 1) {
    for (int p = tid; p < (rot >> 1); p += nt) {
      const int i = ((p & ~(h - 1)) << 1) | (p & (h - 1));
      const float a = g4_rq_sm[i];
      const float b = g4_rq_sm[i + h];
      g4_rq_sm[i] = a + b;
      g4_rq_sm[i + h] = a - b;
    }
    __syncthreads();
  }
  for (int i = tid; i < rot; i += nt) y[off + i] = g4_rq_sm[i] * scale;
  const int lane = tid & 31;
  for (int sb = tid >> 5; sb < (rot >> 6); sb += nt >> 5) {  // 워프 균일 루프
    const float v0 = g4_rq_sm[sb * 64 + 2 * lane] * scale;
    const float v1 = g4_rq_sm[sb * 64 + 2 * lane + 1] * scale;
    g4_quant64_warp(v0, v1, lane, xq + off + (size_t)sb * 64, xs + ((off >> 6) + sb));
  }
}

// 단일 행렬: grid = N/16, block = NW·32.
#define G4P8_GEMV_KERNEL(T, NAME, NW)                                                                \
  extern "C" __global__ void __launch_bounds__(NW * 32) gemma4_p8_gemv_##NAME##_w##NW(                \
      const int8_t* __restrict__ xq, const float2* __restrict__ xs, const uint32_t* __restrict__ st,  \
      const __half* __restrict__ sr, float* __restrict__ y, int K, float unit) {                      \
    __shared__ __align__(16) uint32_t ring[NW * G4P8Ring<NW>::WARP_WORDS];                           \
    __shared__ float red[NW][16];                                                                   \
    __shared__ float2 ssc[G4P8_MAX_CHUNKS];                                                         \
    const size_t off = (size_t)blockIdx.y * K;                                                      \
    g4p8_gemv_body<T, NW>(xq + off, xs + off / 64, st, sr, y + blockIdx.y * gridDim.x * 16,         \
                          K, unit, blockIdx.x, ring, red, ssc);                  \
  }

#define G4P8_GEMV_KERNELS(T, NAME) \
  G4P8_GEMV_KERNEL(T, NAME, 8) G4P8_GEMV_KERNEL(T, NAME, 16) G4P8_GEMV_KERNEL(T, NAME, 32)

G4P8_GEMV_KERNELS(0, t2)

G4P8_GEMV_KERNELS(1, t2p5)

G4P8_GEMV_KERNELS(2, t3)

G4P8_GEMV_KERNELS(3, t3p5)

G4P8_GEMV_KERNELS(4, t4)

G4P8_GEMV_KERNELS(5, t5)

G4P8_GEMV_KERNELS(6, t6)

// 전문가 slots개 동시 A8 packed GEMV. grid = (N/16, slots). SHARED_X면 xq/xs 공유(gate_up), 아니면 슬롯별(down).
template <bool SHARED_X, int NW>
__device__ __forceinline__ void g4p8_moe_body(const int8_t* __restrict__ xq, const float2* __restrict__ xs,
                                              const uint64_t* __restrict__ tb_streams,
                                              const uint64_t* __restrict__ tb_srow,
                                              const uint32_t* __restrict__ tb_tier,
                                              const float* __restrict__ tb_unit, const int* __restrict__ ids,
                                              float* __restrict__ y, int N, int K, uint32_t* ring,
                                              float (*red)[16], float2* ssc) {
  const int slot = blockIdx.z * gridDim.y + blockIdx.y;
  const int xr = SHARED_X ? blockIdx.z : slot;
  const int e = ids[slot];
  const uint32_t* st = reinterpret_cast<const uint32_t*>(tb_streams[e]);
  const __half* sr = reinterpret_cast<const __half*>(tb_srow[e]);
  const float unit = tb_unit[e];
  const int8_t* xqs = xq + (size_t)xr * K;
  const float2* xss = xs + (size_t)xr * (K >> 6);
  float* ys = y + (size_t)slot * N;
  const int blk = blockIdx.x;
  switch (tb_tier[e]) {
    case 0: g4p8_gemv_body<0, NW>(xqs, xss, st, sr, ys, K, unit, blk, ring, red, ssc); break;
    case 1: g4p8_gemv_body<1, NW>(xqs, xss, st, sr, ys, K, unit, blk, ring, red, ssc); break;
    case 2: g4p8_gemv_body<2, NW>(xqs, xss, st, sr, ys, K, unit, blk, ring, red, ssc); break;
    case 3: g4p8_gemv_body<3, NW>(xqs, xss, st, sr, ys, K, unit, blk, ring, red, ssc); break;
    case 4: g4p8_gemv_body<4, NW>(xqs, xss, st, sr, ys, K, unit, blk, ring, red, ssc); break;
    case 5: g4p8_gemv_body<5, NW>(xqs, xss, st, sr, ys, K, unit, blk, ring, red, ssc); break;
    default: g4p8_gemv_body<6, NW>(xqs, xss, st, sr, ys, K, unit, blk, ring, red, ssc); break;
  }
}

#define G4P8_MOE_KERNEL(NAME, SHARED, NW)                                                              \
  extern "C" __global__ void __launch_bounds__(NW * 32) gemma4_p8_moe_##NAME##_w##NW(                  \
      const int8_t* __restrict__ xq, const float2* __restrict__ xs,                                    \
      const uint64_t* __restrict__ tb_streams, const uint64_t* __restrict__ tb_srow,                   \
      const uint32_t* __restrict__ tb_tier, const float* __restrict__ tb_unit,                         \
      const int* __restrict__ ids, float* __restrict__ y, int N, int K) {                              \
    __shared__ __align__(16) uint32_t ring[NW * G4P8Ring<NW>::WARP_WORDS];                             \
    __shared__ float red[NW][16];                                                                     \
    __shared__ float2 ssc[G4P8_MAX_CHUNKS];                                                           \
    g4p8_moe_body<SHARED, NW>(xq, xs, tb_streams, tb_srow, tb_tier, tb_unit, ids, y, N, K, ring, red, ssc); \
  }

G4P8_MOE_KERNEL(gu, true, 4)

G4P8_MOE_KERNEL(gu, true, 8)

G4P8_MOE_KERNEL(gu, true, 16)

G4P8_MOE_KERNEL(dn, false, 2)

G4P8_MOE_KERNEL(dn, false, 4)

G4P8_MOE_KERNEL(dn, false, 8)

G4P8_MOE_KERNEL(dn, false, 16)

// ───────────────────────────── HD-P3-B2: plain8 M=1 A8 GEMV(__dp4a) ─────────────────────────────
// qwen4_fitq_gemv_plain8_w{WPR}_m1(바이트당 PRMT·FADD·FFMA 3명령 + x f32 4B)의 A8판: 16B 청크당
// (u8 ^ 0x80) = u8 − 128 정확한 int8 4워드 × xq 4워드 dp4a 4회 + 청크 스케일 FFMA 1회(바이트당 ~0.6명령, x 1B).
// 같은 행·워프 배치(rpb = 8/WPR 행/블록, 행당 WPR 워프, 레인 청크 c = sub·32 + lane, 보폭 32·WPR).
template <int WPR>
__device__ __forceinline__ void g4p8_plain8_body(const int8_t* __restrict__ xq, const float2* __restrict__ xs,
                                                 const uint8_t* __restrict__ u8, const __half* __restrict__ s_row,
                                                 float* __restrict__ y, int N, int K) {
  __shared__ float red[8];
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  const int rpb = 8 / WPR;
  const int row = blockIdx.x * rpb + warp / WPR;
  const int sub = warp % WPR;
  float acc = 0.f;
  if (row < N) {
    const uint4* wrow = reinterpret_cast<const uint4*>(u8 + (size_t)row * K);
    const uint4* xr = reinterpret_cast<const uint4*>(xq);
    const int chunks = K >> 4;
#pragma unroll 4
    for (int c = sub * 32 + lane; c < chunks; c += 32 * WPR) {
      const uint4 w = __ldg(wrow + c);
      const uint4 xv = __ldg(xr + c);
      int ia = g4_dp4a((int)(w.x ^ 0x80808080u), (int)xv.x, 0);
      ia = g4_dp4a((int)(w.y ^ 0x80808080u), (int)xv.y, ia);
      ia = g4_dp4a((int)(w.z ^ 0x80808080u), (int)xv.z, ia);
      ia = g4_dp4a((int)(w.w ^ 0x80808080u), (int)xv.w, ia);
      acc = fmaf(__ldg(reinterpret_cast<const float*>(xs + (c >> 2))), (float)ia, acc);
    }
  }
  acc = g4_warp_sum(acc);
  if (lane == 0) red[warp] = acc;
  __syncthreads();
  const int t = threadIdx.x;
  if (t < rpb) {
    const int orow = blockIdx.x * rpb + t;
    if (orow < N) {
      float s = 0.f;
#pragma unroll
      for (int w = 0; w < WPR; ++w) s += red[t * WPR + w];
      y[orow] = s * __half2float(__ldg(s_row + orow));
    }
  }
}

#define G4P8_PLAIN8_KERNEL(WPR)                                                                        \
  extern "C" __global__ void __launch_bounds__(256) gemma4_p8_plain8_w##WPR(                           \
      const int8_t* __restrict__ xq, const float2* __restrict__ xs, const uint8_t* __restrict__ u8,     \
      const __half* __restrict__ sr, float* __restrict__ y, int N, int K) {                            \
    const size_t off = (size_t)blockIdx.y * K;                                                       \
    g4p8_plain8_body<WPR>(xq + off, xs + off / 64, u8, sr, y + blockIdx.y * N, N, K);                                                    \
  }

G4P8_PLAIN8_KERNEL(1)

G4P8_PLAIN8_KERNEL(2)

G4P8_PLAIN8_KERNEL(4)

G4P8_PLAIN8_KERNEL(8)
