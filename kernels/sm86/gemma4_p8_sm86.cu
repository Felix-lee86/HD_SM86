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
  if (y != nullptr) {
    for (int i = tid; i < rot; i += nt) y[off + i] = g4_rq_sm[i] * scale;
  }
  const int lane = tid & 31;
  for (int sb = tid >> 5; sb < (rot >> 6); sb += nt >> 5) {  // 워프 균일 루프
    const float v0 = g4_rq_sm[sb * 64 + 2 * lane] * scale;
    const float v1 = g4_rq_sm[sb * 64 + 2 * lane + 1] * scale;
    g4_quant64_warp(v0, v1, lane, xq + off + (size_t)sb * 64, xs + ((off >> 6) + sb));
  }
}

// HD-SURG-2: rot=64 / rot=256 전용 0-SMEM·0-배리어 워프 RHT+A8(y 헛쓰기 제거, gemma4_rht_in_q8_f32와 비트 동일).
// grid = (K/64, M), block = 32.
extern "C" __global__ void __launch_bounds__(32)
gemma4_rht_in_q8_w64(const float* __restrict__ x, const uint32_t* __restrict__ sign_bits,
                     int8_t* __restrict__ xq, float2* __restrict__ xs, int K) {
  constexpr float kScale = 0.125f;
  const int lane = (int)threadIdx.x;
  const size_t off = (size_t)blockIdx.y * (size_t)K + (size_t)blockIdx.x * 64u;
  const uint32_t gi = blockIdx.x * 64u + 2u * (uint32_t)lane;
  float2 v = *reinterpret_cast<const float2*>(x + off + 2 * lane);
  const uint32_t s = __ldg(sign_bits + (gi >> 5)) >> (gi & 31u);
  if (s & 1u) v.x = -v.x;
  if (s & 2u) v.y = -v.y;
  float a = v.x; v.x = a + v.y; v.y = a - v.y;
#pragma unroll
  for (int d = 1; d < 32; d <<= 1) {
    const int neg = lane & d;
    const float ox = __shfl_xor_sync(0xffffffffu, v.x, d);
    const float oy = __shfl_xor_sync(0xffffffffu, v.y, d);
    v.x = neg ? (ox - v.x) : (v.x + ox);
    v.y = neg ? (oy - v.y) : (v.y + oy);
  }
  g4_quant64_warp(v.x * kScale, v.y * kScale, lane, xq + off, xs + (off >> 6));
}

// grid = (K/256, M), block = 32(1워프 = 256원소 = 4×64블록, SMEM 0 B, __syncthreads() 0회).
extern "C" __global__ void __launch_bounds__(32)
gemma4_rht_in_q8_w256(const float* __restrict__ x, const uint32_t* __restrict__ sign_bits,
                      int8_t* __restrict__ xq, float2* __restrict__ xs, int K) {
  constexpr float kScale = 0.0625f;
  const int lane = (int)threadIdx.x;
  const size_t off = (size_t)blockIdx.y * (size_t)K + (size_t)blockIdx.x * 256u;
  float2 v[4];
#pragma unroll
  for (int s = 0; s < 4; ++s) {
    const uint32_t gi = blockIdx.x * 256u + (uint32_t)s * 64u + 2u * (uint32_t)lane;
    float2 t = *reinterpret_cast<const float2*>(x + off + (size_t)s * 64u + 2 * lane);
    const uint32_t sb = __ldg(sign_bits + (gi >> 5)) >> (gi & 31u);
    if (sb & 1u) t.x = -t.x;
    if (sb & 2u) t.y = -t.y;
    const float a = t.x; t.x = a + t.y; t.y = a - t.y;
#pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
      const int neg = lane & d;
      const float ox = __shfl_xor_sync(0xffffffffu, t.x, d);
      const float oy = __shfl_xor_sync(0xffffffffu, t.y, d);
      t.x = neg ? (ox - t.x) : (t.x + ox);
      t.y = neg ? (oy - t.y) : (t.y + oy);
    }
    v[s] = t;
  }
  // h = 64: (0,1), (2,3)
  float2 t0 = make_float2(v[0].x + v[1].x, v[0].y + v[1].y);
  float2 t1 = make_float2(v[0].x - v[1].x, v[0].y - v[1].y);
  float2 t2 = make_float2(v[2].x + v[3].x, v[2].y + v[3].y);
  float2 t3 = make_float2(v[2].x - v[3].x, v[2].y - v[3].y);
  // h = 128: (0,2), (1,3)
  v[0] = make_float2(t0.x + t2.x, t0.y + t2.y);
  v[2] = make_float2(t0.x - t2.x, t0.y - t2.y);
  v[1] = make_float2(t1.x + t3.x, t1.y + t3.y);
  v[3] = make_float2(t1.x - t3.x, t1.y - t3.y);
#pragma unroll
  for (int s = 0; s < 4; ++s) {
    g4_quant64_warp(v[s].x * kScale, v[s].y * kScale, lane, xq + off + (size_t)s * 64u, xs + ((off >> 6) + s));
  }
}

// HD-SURG-2: 2D 워프 셔플 RHT+A8(rot=4096/8192, __syncthreads() 7~8회→2회, 0-way 뱅크 충돌).
__device__ __forceinline__ float4 g4p8_fht128(float4 x, int lane) {
  float a = x.x; x.x = a + x.y; x.y = a - x.y;
  a = x.z; x.z = a + x.w; x.w = a - x.w;
  a = x.x; x.x = a + x.z; x.z = a - x.z;
  a = x.y; x.y = a + x.w; x.w = a - x.w;
#pragma unroll
  for (int d = 1; d < 32; d <<= 1) {
    const int neg = lane & d;
    float y = __shfl_xor_sync(0xffffffffu, x.x, d); x.x = neg ? y - x.x : x.x + y;
    y = __shfl_xor_sync(0xffffffffu, x.y, d); x.y = neg ? y - x.y : x.y + y;
    y = __shfl_xor_sync(0xffffffffu, x.z, d); x.z = neg ? y - x.z : x.z + y;
    y = __shfl_xor_sync(0xffffffffu, x.w, d); x.w = neg ? y - x.w : x.w + y;
  }
  return x;
}

__device__ __forceinline__ float g4p8_fht32(float v, int lane) {
#pragma unroll
  for (int d = 1; d < 32; d <<= 1) {
    const float o = __shfl_xor_sync(0xffffffffu, v, d);
    v = (lane & d) ? (o - v) : (v + o);
  }
  return v;
}

// grid = (K/4096, M), block = 1024(32워프), smem = 32*129*4 = 16512 B.
extern "C" __global__ void __launch_bounds__(1024)
gemma4_rht_in_q8_w4096(const float* __restrict__ x, const uint32_t* __restrict__ sign_bits,
                       int8_t* __restrict__ xq, float2* __restrict__ xs, int K) {
  constexpr float kScale = 0.015625f;  // 1/64
  constexpr int STR = 129;
  __shared__ float sm[32 * STR];
  const int tid = (int)threadIdx.x;
  const int warp = tid >> 5, lane = tid & 31;
  const size_t off = (size_t)blockIdx.y * (size_t)K + (size_t)blockIdx.x * 4096u;
  const uint32_t gbase = blockIdx.x * 4096u + (uint32_t)warp * 128u + 4u * (uint32_t)lane;
  float4 v = *reinterpret_cast<const float4*>(x + off + (size_t)warp * 128u + 4 * lane);
  const uint32_t s = __ldg(sign_bits + (gbase >> 5)) >> (gbase & 31u);
  if (s & 1u) v.x = -v.x;
  if (s & 2u) v.y = -v.y;
  if (s & 4u) v.z = -v.z;
  if (s & 8u) v.w = -v.w;
  v = g4p8_fht128(v, lane);
  float* dst = sm + warp * STR + 4 * lane;
  dst[0] = v.x; dst[1] = v.y; dst[2] = v.z; dst[3] = v.w;
  __syncthreads();
  // 각 워프가 4개 열(c = warp*4 + 0..3)의 32개 행(lane)에 H_32 적용.
  const int c0 = warp * 4;
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    sm[lane * STR + c0 + j] = g4p8_fht32(sm[lane * STR + c0 + j], lane);
  }
  __syncthreads();
  const float* rptr = sm + warp * STR;
  const size_t qbase = off + (size_t)warp * 128u;
  g4_quant64_warp(rptr[2 * lane] * kScale, rptr[2 * lane + 1] * kScale, lane, xq + qbase, xs + (qbase >> 6));
  g4_quant64_warp(rptr[64 + 2 * lane] * kScale, rptr[64 + 2 * lane + 1] * kScale, lane,
                  xq + qbase + 64u, xs + ((qbase + 64u) >> 6));
}

// grid = (K/8192, M), block = 1024(32워프), smem = 64*129*4 = 33024 B.
extern "C" __global__ void __launch_bounds__(1024)
gemma4_rht_in_q8_w8192(const float* __restrict__ x, const uint32_t* __restrict__ sign_bits,
                       int8_t* __restrict__ xq, float2* __restrict__ xs, int K) {
  constexpr float kScale = 0.011048543456039806f;  // 1/sqrt(8192)
  constexpr int STR = 129;
  __shared__ float sm[64 * STR];
  const int tid = (int)threadIdx.x;
  const int warp = tid >> 5, lane = tid & 31;
  const size_t off = (size_t)blockIdx.y * (size_t)K + (size_t)blockIdx.x * 8192u;
  const uint32_t g0 = blockIdx.x * 8192u + (uint32_t)warp * 128u + 4u * (uint32_t)lane;
  const uint32_t g1 = g0 + 4096u;
  float4 v0 = *reinterpret_cast<const float4*>(x + off + (size_t)warp * 128u + 4 * lane);
  float4 v1 = *reinterpret_cast<const float4*>(x + off + 4096u + (size_t)warp * 128u + 4 * lane);
  const uint32_t s0 = __ldg(sign_bits + (g0 >> 5)) >> (g0 & 31u);
  const uint32_t s1 = __ldg(sign_bits + (g1 >> 5)) >> (g1 & 31u);
  if (s0 & 1u) v0.x = -v0.x; if (s0 & 2u) v0.y = -v0.y; if (s0 & 4u) v0.z = -v0.z; if (s0 & 8u) v0.w = -v0.w;
  if (s1 & 1u) v1.x = -v1.x; if (s1 & 2u) v1.y = -v1.y; if (s1 & 4u) v1.z = -v1.z; if (s1 & 8u) v1.w = -v1.w;
  v0 = g4p8_fht128(v0, lane);
  v1 = g4p8_fht128(v1, lane);
  // h = 4096 버터플라이를 먼저 수행(H_2 ⊗ H_32 ⊗ H_128 교환법칙).
  float* d0 = sm + warp * STR + 4 * lane;
  float* d1 = sm + (warp + 32) * STR + 4 * lane;
  d0[0] = v0.x + v1.x; d1[0] = v0.x - v1.x;
  d0[1] = v0.y + v1.y; d1[1] = v0.y - v1.y;
  d0[2] = v0.z + v1.z; d1[2] = v0.z - v1.z;
  d0[3] = v0.w + v1.w; d1[3] = v0.w - v1.w;
  __syncthreads();
  const int c0 = warp * 4;
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    sm[lane * STR + c0 + j] = g4p8_fht32(sm[lane * STR + c0 + j], lane);
    sm[(lane + 32) * STR + c0 + j] = g4p8_fht32(sm[(lane + 32) * STR + c0 + j], lane);
  }
  __syncthreads();
#pragma unroll
  for (int half = 0; half < 2; ++half) {
    const int rw = half * 32 + warp;
    const float* rptr = sm + rw * STR;
    const size_t qbase = off + (size_t)rw * 128u;
    g4_quant64_warp(rptr[2 * lane] * kScale, rptr[2 * lane + 1] * kScale, lane, xq + qbase, xs + (qbase >> 6));
    g4_quant64_warp(rptr[64 + 2 * lane] * kScale, rptr[64 + 2 * lane + 1] * kScale, lane,
                    xq + qbase + 64u, xs + ((qbase + 64u) >> 6));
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
    const int c0 = sub * 32 + lane;
    // HD-SURG-2: 가중치·x 1단 선적재로 DRAM 지연 은닉(누산 순서 불변 → 비트 동일).
    uint4 w = c0 < chunks ? __ldg(wrow + c0) : make_uint4(0u, 0u, 0u, 0u);
    uint4 xv = c0 < chunks ? __ldg(xr + c0) : make_uint4(0u, 0u, 0u, 0u);
    for (int c = c0; c < chunks; c += 32 * WPR) {
      const int cn = c + 32 * WPR;
      const uint4 wn = cn < chunks ? __ldg(wrow + cn) : w;
      const uint4 xn = cn < chunks ? __ldg(xr + cn) : xv;
      int ia = g4_dp4a((int)(w.x ^ 0x80808080u), (int)xv.x, 0);
      ia = g4_dp4a((int)(w.y ^ 0x80808080u), (int)xv.y, ia);
      ia = g4_dp4a((int)(w.z ^ 0x80808080u), (int)xv.z, ia);
      ia = g4_dp4a((int)(w.w ^ 0x80808080u), (int)xv.w, ia);
      acc = fmaf(__ldg(reinterpret_cast<const float*>(xs + (c >> 2))), (float)ia, acc);
      w = wn;
      xv = xn;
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
  extern "C" __global__ void __launch_bounds__(256, 4) gemma4_p8_plain8_w##WPR(                        \
      const int8_t* __restrict__ xq, const float2* __restrict__ xs, const uint8_t* __restrict__ u8,     \
      const __half* __restrict__ sr, float* __restrict__ y, int N, int K) {                            \
    const size_t off = (size_t)blockIdx.y * K;                                                       \
    g4p8_plain8_body<WPR>(xq + off, xs + off / 64, u8, sr, y + blockIdx.y * N, N, K);                                                    \
  }

G4P8_PLAIN8_KERNEL(1)

G4P8_PLAIN8_KERNEL(2)

G4P8_PLAIN8_KERNEL(4)

G4P8_PLAIN8_KERNEL(8)
