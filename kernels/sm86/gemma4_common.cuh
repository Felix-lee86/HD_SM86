#pragma once
// gemma4_sm86.cu 기능별 모듈 분할 — 모든 gemma4_*_sm86.cu가 공유하는 헤더.
// 커널(`__global__`)은 포함하지 않는다: 공용 매크로·헬퍼·구조체·템플릿만 원래 순서대로 둔다.
// 커널 정의는 gemma4_{decode,pk,p8,verify,fq2,prefill,imma,dflash}_sm86.cu 에 있다.

// Gemma 4 확정 3종(26B-A4B MoE / 12B Dense / 31B Dense) sm_86 보조 커널 모음.
//
// 계약:
// - 모든 활성 입출력은 f32(Zero-Conversion). 가중치/norm/router 스케일만
//   디바이스에서 `__nv_bfloat16`을 직접 읽는다.
// - 선형 투영(FITQ 1.0 packed/plain8/exact BF16 GEMV + RHT)은 기존
//   `qwen4_fitq_sm86.cu` / `qwen4_fitq_gpu.rs`를 그대로 재사용한다(중복 금지).
// - INT8 KV 메타는 128원소 블록마다 FP16 scale 2B, 셀 원소 수 기준 16B 정렬
//   (`gemma4_layout.rs::kv_int8_meta_bytes` 계약과 동일).
// - SWA(head_dim=256)와 Global(head_dim=512, raw Wk x, p-RoPE 64쌍) 어텐션 커널은
//   레지스터 스필 방지를 위해 완전히 분리한다.
// - `__shfl_xor_sync(0xffffffffu)` 앞 레인별 조기 return 금지(워프/블록 균일 가드만 사용).
#include <cuda_bf16.h>

#include <cuda_fp16.h>

#include <stdint.h>

// ───────────────────────────── 공통 헬퍼 ─────────────────────────────
__device__ __forceinline__ float g4_warp_sum(float v) {
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
  return v;
}

__device__ __forceinline__ float g4_warp_max(float v) {
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
  return v;
}

__device__ __forceinline__ float g4_bf16_at(const __nv_bfloat16* p, int i) {
  return __bfloat162float(p[i]);
}

__device__ __forceinline__ float g4_gelu_tanh(float x) {
  const float k = 0.7978845608f;
  return 0.5f * x * (1.0f + tanhf(k * (x + 0.044715f * x * x * x)));
}

template <int NT>
__device__ __forceinline__ float g4_block_sum(float v, float* __restrict__ sm) {
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  v = g4_warp_sum(v);
  if (lane == 0) sm[warp] = v;
  __syncthreads();
  float r = 0.0f;
#pragma unroll
  for (int w = 0; w < NT / 32; ++w) r += sm[w];
  __syncthreads();
  return r;
}

__device__ __forceinline__ float g4_block_max4(float v, float* __restrict__ sm) {
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  v = g4_warp_max(v);
  if (lane == 0) sm[warp] = v;
  __syncthreads();
  return fmaxf(fmaxf(sm[0], sm[1]), fmaxf(sm[2], sm[3]));
}

// 워프 1개가 64원소(레인당 v0 = 원소 2·lane, v1 = 2·lane+1)를 대칭 int8로 양자화해 xq[0..64), xs = {amax/127, Σxq}.
__device__ __forceinline__ void g4_quant64_warp(float v0, float v1, int lane, int8_t* __restrict__ xq,
                                                float2* __restrict__ xs) {
  const float amax = g4_warp_max(fmaxf(fabsf(v0), fabsf(v1)));
  const float inv = amax > 0.f ? 127.0f / amax : 0.f;
  const int q0 = max(-127, min(127, __float2int_rn(v0 * inv)));
  const int q1 = max(-127, min(127, __float2int_rn(v1 * inv)));
  reinterpret_cast<int16_t*>(xq)[lane] = (int16_t)((q0 & 0xFF) | ((q1 & 0xFF) << 8));
  int sum = q0 + q1;
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
  if (lane == 0) *xs = make_float2(amax * (1.0f / 127.0f), (float)sum);
}

// ───────────────────────────── HD-P3-B: 비트 동일 norm 체인 융합 ─────────────────────────────
// 1차 실측(nsys): 단일 블록 norm 커널이 토큰당 26B 241회/31B 241회/12B 193회, 회당 4~6 µs(대부분 런치·램프 고정비).
// 아래 융합 커널은 원 커널들과 같은 스레드 매핑(i = tid + 256k)·같은 g4_block_sum<256> 축약·같은 식을 순서대로
// 수행한다(각 스레드는 자기 인덱스만 쓰고 다시 읽으므로 단계 사이 전역 배리어 불필요) → 비트 동일.

// Σ v[i]^2 (rmsnorm_direct / residual_scale와 같은 누산·축약) → inv = rsqrt(mean + eps).
__device__ __forceinline__ float g4_rms_inv(const float* __restrict__ v, int H, float eps, float* sm) {
  float sq = 0.0f;
  for (int i = threadIdx.x; i < H; i += 256) {
    const float a = v[i];
    sq = fmaf(a, a, sq);
  }
  sq = g4_block_sum<256>(sq, sm);
  return rsqrtf(sq / (float)H + eps);
}

// ───────────────────────────── Split-KV(Flash-Decoding) 공통 ─────────────────────────────
//
// 디코드 어텐션 = (1) 분할 부분합 커널 grid=(M*n_q, n_splits) + (2) 축약 커널 grid=(M*n_q).
// 키 범위 [lo, pos] (SWA: lo = max(0, pos+1-window), Global: lo = 0)를 n_splits개
// 연속 청크로 나눈다. 청크 크기 chunk = ceil(n/n_splits), 활성 분할 수 = ceil(n/chunk).
// pos는 디바이스 positions에서 읽으므로 CUDA Graph 리플레이 시 호스트 분기/D2H가 없다.
// 빈 분할(split >= n_active)은 블록 균일 조기 리턴하고, 축약 커널은 같은 식으로
// n_active를 재계산해 활성 분할만 합산한다.
//
// 부분합 레이아웃(호스트 `Gemma4AuxLayout::attn_partial`):
//   partial_o [(task * n_splits + s) * head_dim + d]  (블록 max m_s 기준 비정규화 acc)
//   partial_ml[(task * n_splits + s) * 2 + {0: m_s, 1: l_s}]
// 키 1개당 점수/값 산술은 기존 직렬 커널과 동일(레인 소유 차원·워프 합 순서 동일)하고,
// online-softmax 합산 순서만 (워프 내 → 블록 4워프 → 분할 축약)으로 바뀐다.
#define G4_ATTN_MAX_SPLITS 32  // 축약 커널이 분할 1개 = 레인 1개로 처리(워프 1개)

#define G4_NEG_BIG (-3.402823466e+38F)

__device__ __forceinline__ void g4_split_geom(int pos, int window, int n_splits,
                                              int* lo, int* chunk, int* n_active) {
  int l = 0;
  if (window > 0) {
    l = pos - window + 1;
    if (l < 0) l = 0;
  }
  const int n = pos - l + 1;
  const int c = (n + n_splits - 1) / n_splits;
  *lo = l;
  *chunk = c;
  *n_active = (n + c - 1) / c;
}

// 블록(4워프) 부분 상태 병합 → partial_o/partial_ml 기록. acc는 워프별 레지스터,
// 레인 차원 d = lane + 32k. sm_o는 [4][HD] 정적 smem.
template <int HD>
__device__ __forceinline__ void g4_block_merge_store(const float (&acc)[HD / 32],
                                                     float mval, float lval,
                                                     float* __restrict__ sm_o,
                                                     float* __restrict__ sm_ml,
                                                     float* __restrict__ po,
                                                     float* __restrict__ pml) {
  constexpr int KPL = HD / 32;
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  if (lane == 0) {
    sm_ml[warp] = mval;
    sm_ml[4 + warp] = lval;
  }
  __syncthreads();
  const float bm = fmaxf(fmaxf(sm_ml[0], sm_ml[1]), fmaxf(sm_ml[2], sm_ml[3]));
  const float c = expf(mval - bm);  // 빈 워프(mval=G4_NEG_BIG) → 0
#pragma unroll
  for (int k = 0; k < KPL; ++k) sm_o[warp * HD + lane + 32 * k] = acc[k] * c;
  __syncthreads();
#pragma unroll
  for (int j = 0; j < HD / 128; ++j) {
    const int d = (int)threadIdx.x + 128 * j;
    po[d] = ((sm_o[d] + sm_o[HD + d]) + sm_o[2 * HD + d]) + sm_o[3 * HD + d];
  }
  if (threadIdx.x == 0) {
    float bl = 0.0f;
#pragma unroll
    for (int w = 0; w < 4; ++w) bl = fmaf(sm_ml[4 + w], expf(sm_ml[w] - bm), bl);
    pml[0] = bm;
    pml[1] = bl;
  }
}

// ───────────────────────────── MoE 디바이스 간접 인덱싱 보조 (HD-P2-B) ─────────────────────────────
// 8전문가 packed GEMV는 기존 `qwen4_moe_gemv_{gu,dn}_w*`(디바이스 ids + 포인터 테이블)를 그대로 쓰고,
// 26B 고유 회전 폭(gate_up rot_out=64, down rot_in=64)과 N=2816 down 합산만 여기서 슬롯 병렬로 처리한다.
// 호스트 D2H·동기화 0회(CUDA Graph 캡처 가능). 산술은 기존 직렬 경로
// (gemma4_rht_out_f32 → gemma4_geglu_interleaved_f32 → qwen4_rht_in_f32 / qwen4_rht_out_f32 → moe_accum_slot)와
// 단계·연산 순서가 같아 비트 동일하다(FWHT 단계 h=1,2,4,..의 a+b / a−b, 부호·스케일 위치 동일).

// smem `v[0..n)`을 폭 rot(2의 거듭제곱) 블록마다 제자리 FWHT(스케일 없음). 블록 전체 스레드가 호출해야 한다.
__device__ __forceinline__ void g4_fwht_blocks(float* __restrict__ v, int n, int rot) {
  const int half = rot >> 1;
  const int lg_half = __ffs(half) - 1;  // half = 2^lg_half
  const int pairs = n >> 1;
  for (int h = 1; h < rot; h <<= 1) {
    for (int p = threadIdx.x; p < pairs; p += blockDim.x) {
      const int blk = p >> lg_half;
      const int q = p & (half - 1);
      const int i = blk * rot + (((q & ~(h - 1)) << 1) | (q & (h - 1)));
      const float a = v[i];
      const float b = v[i + h];
      v[i] = a + b;
      v[i + h] = a - b;
    }
    __syncthreads();
  }
}

__device__ __forceinline__ bool g4_sign_bit(const uint32_t* __restrict__ bits, int i) {
  return ((__ldg(bits + (i >> 5)) >> (i & 31)) & 1u) != 0u;
}

template <int T> struct G4Tier;

#define G4_DEF_TIER(ID, KSC, FB_, L_, W_, SC_, DEL_, CEN)                      \
  template <> struct G4Tier<ID> {                                              \
    static constexpr int KS_C = KSC, FB = FB_, L = L_, W = W_, SC = SC_, DEL = DEL_; \
    static constexpr bool SPLIT = (FB_ > 0);                                   \
    static constexpr int WC = (FB_ > 0) ? ((64 * KSC + 31) / 32) : W_;         \
    static constexpr float CENTRE = CEN;                                       \
  };

G4_DEF_TIER(0, 8, 0, 32, 16, 1, 0, 32347.0f / 256.0f)   // t2

G4_DEF_TIER(1, 10, 0, 32, 20, 1, 0, 32347.0f / 256.0f)  // t2p5

G4_DEF_TIER(2, 12, 0, 32, 24, 1, 0, 32347.0f / 256.0f)  // t3

G4_DEF_TIER(3, 6, 2, 24, 28, 1, 4, 21.0f)               // t3p5

G4_DEF_TIER(4, 8, 2, 32, 32, 1, 4, 28.5f)               // t4

G4_DEF_TIER(5, 8, 3, 32, 40, 4, 7, 114.5f)              // t5

G4_DEF_TIER(6, 8, 4, 32, 48, 4, 3, 112.5f)              // t6

__device__ __forceinline__ void g4_cp_async16_cg(void* smem, const void* gmem) {
  const uint32_t d = (uint32_t)__cvta_generic_to_shared(smem);
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(d), "l"(gmem));
}

__device__ __forceinline__ void g4_cp_commit() { asm volatile("cp.async.commit_group;\n" ::); }

template <int N>
__device__ __forceinline__ void g4_cp_wait() { asm volatile("cp.async.wait_group %0;\n" ::"n"(N)); }

// 링 단(stage) 1개 = 워프의 연속 타일 2개(i = 2s, 2s+1 → j = warp + NW·i): 가중치 2·W 워드 + x 2·16 f32.
#define G4PK_TPS 2

#define G4PK_XW 16

template <int W>
struct G4PkStage {
  static constexpr int WORDS = G4PK_TPS * W + G4PK_TPS * G4PK_XW;
};

#define G4P8_TPS 2

template <int NW>
struct G4P8Ring {
  static constexpr int NST = (NW >= 32) ? 2 : 4;
  static constexpr int STAGE = G4P8_TPS * 48 + G4P8_TPS * 4;  // 가중치 최대 2·48 + int8 x 2·16B = 104 워드
  static constexpr int WARP_WORDS = NST * STAGE;
};

#define G4P8_MAX_CHUNKS 384  // K ≤ 24576

// 레인 역할: L < 2·W/4는 가중치 16B, 다음 2레인은 int8 x 16B. 단 s → 청크 w + NW·(s>>1), 타일 2(s&1) + ti.
struct G4P8Lane {
  const uint32_t* src0;
  int odd;   // (s & 1) 1당 워드 오프셋
  int pair;  // (s >> 1) 1당 워드 오프셋
  int dst;
  bool active;
};

template <int T, int NW>
__device__ __forceinline__ G4P8Lane g4p8_lane(const uint32_t* __restrict__ base, const int8_t* __restrict__ xq,
                                              int warp, int lane) {
  typedef G4Tier<T> TR;
  constexpr int WCH = TR::W / 4;
  G4P8Lane r;
  r.active = lane < G4P8_TPS * WCH + G4P8_TPS;
  if (lane < G4P8_TPS * WCH) {
    const int ti = lane / WCH;
    const int ch = lane - ti * WCH;
    r.src0 = base + (size_t)(4 * warp + ti) * TR::W + ch * 4;
    r.odd = 2 * TR::W;
    r.pair = 4 * NW * TR::W;
    r.dst = ti * TR::W + ch * 4;
  } else {
    const int ti = r.active ? lane - G4P8_TPS * WCH : 0;
    r.src0 = reinterpret_cast<const uint32_t*>(xq) + (size_t)(4 * warp + ti) * 4;
    r.odd = 8;
    r.pair = 16 * NW;
    r.dst = G4P8_TPS * TR::W + ti * 4;
  }
  return r;
}

__device__ __forceinline__ void g4p8_issue(uint32_t* ring_stage, const G4P8Lane& L, int s, int nstage) {
  if (L.active && s < nstage)
    g4_cp_async16_cg(ring_stage + L.dst, L.src0 + (size_t)(s & 1) * L.odd + (size_t)(s >> 1) * L.pair);
  g4_cp_commit();
}

__device__ __forceinline__ int g4_dp4a(int a, int b, int c) { return __dp4a(a, b, c); }

// 레인 = (타일 ti = lane>>4, 행 r = lane&15). 행 r = 스텝 t = 4r + c (c = 0..3, 열 4c..4c+3, 바이트 k ↔ 열 4c+k).
// 스텝 창은 행마다 연속이라 창 워드 2~3개 + 플래그 워드 1~3개만 읽고 4스텝을 언팩한다(스텝당 3 LDS → 행당 3~6 LDS).
// 창 범위: 시작 비트 sh0 < 32, 마지막 스텝 창 끝 = sh0 + 3·KS_C + L ≤ 31 + 68 → 워드 3개 안(t3: 28 + 68 = 96).
struct G4RowDec {
  int wb[3];  // 창 워드 인덱스(wb, wb+1, wb+2 mod WC)
  int sh0;    // 스텝 c=0 창 시작 비트 − 32·wb ∈ [0, 32)
  int fw;     // 플래그 워드 시작(WC 기준 오프셋)
  bool odd;   // FB==3: 행 홀짝(8스텝 그룹의 뒤 4스텝)
};

template <int T>
__device__ __forceinline__ G4RowDec g4_rowdec(int r) {
  typedef G4Tier<T> TR;
  G4RowDec d;
  const int total = TR::WC * 32;
  const int s0 = ((4 * r + 1) * TR::KS_C - TR::L + total) % total;
  const int w = s0 >> 5;
  d.wb[0] = w;
  d.wb[1] = (w + 1) % TR::WC;
  d.wb[2] = (w + 2) % TR::WC;
  d.sh0 = s0 & 31;
  d.fw = (TR::FB == 2) ? r : (TR::FB == 4) ? 2 * r : 3 * (r >> 1);
  d.odd = (r & 1) != 0;
  return d;
}

__device__ __forceinline__ uint32_t g4_k0c(int c) {
  return c == 0 ? 0xA4B0A0D3u : c == 1 ? 0x56A38BFBu : c == 2 ? 0x67BC822Du : 0xED744423u;
}

__device__ __forceinline__ uint32_t g4_k1c(int c) {
  return c == 0 ? 0xCA260199u : c == 1 ? 0xE0A3BAE7u : c == 2 ? 0x30541CA5u : 0x6764AA37u;
}

__device__ __forceinline__ uint32_t g4_syavc(int c) {
  return c == 0 ? 0x229C08B7u : c == 1 ? 0x1721C301u : c == 2 ? 0x1CBE79B1u : 0xEF93FDEDu;
}

// 행 r의 스텝 c 4바이트 q(=q4_decode_step과 같은 값)를 int8 (q − cb)로 반환.
template <int T, int C>
__device__ __forceinline__ int g4_row_step(uint32_t W0, uint32_t W1, uint32_t W2, const G4RowDec& d,
                                           uint32_t F0, uint32_t F1, uint32_t F2) {
  typedef G4Tier<T> TR;
  constexpr int CB = TR::SPLIT ? (int)TR::CENTRE : 128;
  constexpr uint32_t OFF = (uint32_t)(128 - CB) * 0x01010101u;
  // W0..W2는 호출부가 KS_C≠8이면 창 시작(sh0)으로 정규화한 96비트 [A|B|C]: 스텝 c 창 = 상대 비트 KS_C·c.
  constexpr int RO = TR::KS_C * C;
  uint32_t x;
  if constexpr (TR::KS_C == 8 && TR::L == 32) {
    // s0 ≡ 8 (mod 32): c = 0..2 → (W0,W1) 시프트 8(c+1), c = 3 → W1 그대로
    x = (C == 3) ? W1 : __funnelshift_l(W1, W0, 8 * (C + 1));
  } else if constexpr (RO == 0) {
    x = W0;
  } else if constexpr (RO < 32) {
    x = __funnelshift_l(W1, W0, RO);
  } else if constexpr (RO == 32) {
    x = W1;
  } else {
    x = __funnelshift_l(W2, W1, RO - 32);
  }
  uint32_t q;
  if constexpr (!TR::SPLIT) {
    const uint32_t r1 = x * g4_syavc(C);
    q = ((r1 & 0x87878787u) * 0x11u) + r1;
  } else {
    if (TR::L == 24) x >>= 8;
    const uint32_t a2 = x * g4_k0c(C);
    uint32_t c = (a2 & 0x0F0F0F0Fu) + ((a2 >> 4) & 0x0F0F0F0Fu);
    if (T != 3) c += (x * g4_k1c(C)) & 0x0F0F0F0Fu;
    uint32_t f;
    if constexpr (TR::FB == 2) {
      f = (F0 >> (2 * C)) & 0x03030303u;
    } else if constexpr (TR::FB == 4) {
      f = ((C < 2 ? F0 : F1) >> (4 * (C & 1))) & 0x0F0F0F0Fu;
    } else {  // FB == 3: 짝 행 = 그룹 스텝 0..3, 홀 행 = 4..7 (q4_make_step 표와 동일)
      uint32_t fe, fo;
      if (C == 0) { fe = F0 & 0x07070707u;        fo = F2 & 0x07070707u; }
      else if (C == 1) { fe = (F0 >> 3) & 0x07070707u; fo = (F2 >> 3) & 0x07070707u; }
      else if (C == 2) { fe = F1 & 0x07070707u;        fo = ((F0 >> 6) & 0x03030303u) | ((F1 >> 4) & 0x04040404u); }
      else { fe = (F1 >> 3) & 0x07070707u; fo = ((F1 >> 7) & 0x01010101u) | ((F2 >> 5) & 0x06060606u); }
      f = d.odd ? fo : fe;
    }
    q = (uint32_t)TR::SC * c + (uint32_t)TR::DEL * f;
  }
  return (int)((q + OFF) ^ 0x80808080u);
}

// M=1 packed GEMV(INT8 A8 dp4a) 블록 본체. K % 64 == 0. ring: NW·WARP_WORDS 워드, red: [NW][16],
// ssc: [K/64] float2 {블록 스케일, Σxq}.
template <int T, int NW, int R = 1>
__device__ __forceinline__ void g4p8_gemv_body(const int8_t* __restrict__ xq, const float2* __restrict__ xs,
                                               const uint32_t* __restrict__ streams,
                                               const __half* __restrict__ s_row, float* __restrict__ y, int K,
                                               float unit, int blk, uint32_t* ring, float (*red)[16],
                                               float2* ssc, int rows = 1) {
  typedef G4Tier<T> TR;
  typedef G4P8Ring<NW> RG;
  constexpr int NST = RG::NST;
  constexpr int CB = TR::SPLIT ? (int)TR::CENTRE : 128;
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  const int nb = K >> 6;
  const int nch = (nb > warp) ? (nb - warp + NW - 1) / NW : 0;  // 워프 로컬 청크 수
  const int nstage = 2 * nch;
  uint32_t* wring = ring + warp * RG::WARP_WORDS;
  const uint32_t* base = streams + (size_t)blk * (K >> 4) * TR::W;
  const G4P8Lane L = g4p8_lane<T, NW>(base, xq, warp, lane);
#pragma unroll
  for (int s = 0; s < NST - 1; ++s) g4p8_issue(wring + s * RG::STAGE, L, s, nstage);
  for (int i = threadIdx.x; i < nb; i += NW * 32) ssc[i] = __ldg(xs + i);
  __syncthreads();

  const int ti = lane >> 4;
  const int r = lane & 15;
  const G4RowDec d = g4_rowdec<T>(r);
  // 행 보정 (centre − cb)·Σx는 타일 반쪽(ti=0) 레인만 청크당 1회 적용(ti=1과 합산 시 행당 1회).
  const float cf = (ti == 0) ? (TR::CENTRE - (float)CB) : 0.f;
  float fa[R] = {};
  int ia[R] = {};
#pragma unroll 1
  for (int s = 0; s < nstage; ++s) {
    g4_cp_wait<NST - 2>();
    __syncwarp();
    const int ns = s + NST - 1;
    g4p8_issue(wring + (ns & (NST - 1)) * RG::STAGE, L, ns, nstage);
    const uint32_t* tile = wring + (s & (NST - 1)) * RG::STAGE + ti * TR::W;
    uint32_t W0 = tile[d.wb[0]];
    uint32_t W1 = tile[d.wb[1]];
    uint32_t W2 = 0u;
    if constexpr (!(TR::KS_C == 8 && TR::L == 32)) {
      const uint32_t w2 = tile[d.wb[2]];
      const uint32_t A = __funnelshift_l(W1, W0, d.sh0);
      const uint32_t B = __funnelshift_l(w2, W1, d.sh0);
      W2 = w2 << d.sh0;
      W0 = A;
      W1 = B;
    }
    uint32_t F0 = 0, F1 = 0, F2 = 0;
    if constexpr (TR::FB == 2) {
      F0 = tile[TR::WC + d.fw];
    } else if constexpr (TR::FB == 4) {
      const uint2 f2 = *reinterpret_cast<const uint2*>(tile + TR::WC + d.fw);
      F0 = f2.x; F1 = f2.y;
    } else if constexpr (TR::FB == 3) {
      F0 = tile[TR::WC + d.fw]; F1 = tile[TR::WC + d.fw + 1]; F2 = tile[TR::WC + d.fw + 2];
    }
    // 큰 투영의 검증 경로는 같은 가중치 디코드 결과를 최대 4행에서 공유한다.
    const int wa = g4_row_step<T, 0>(W0, W1, W2, d, F0, F1, F2);
    const int wb = g4_row_step<T, 1>(W0, W1, W2, d, F0, F1, F2);
    const int wc = g4_row_step<T, 2>(W0, W1, W2, d, F0, F1, F2);
    const int wd = g4_row_step<T, 3>(W0, W1, W2, d, F0, F1, F2);
    const int chunk = warp + NW * (s >> 1);
#pragma unroll
    for (int j = 0; j < R; j++) {
      const int row = min(j, rows-1);
      const uint4 xv = j == 0 ?
        *reinterpret_cast<const uint4*>(wring + (s & (NST - 1)) * RG::STAGE + G4P8_TPS * TR::W + ti * 4) :
        *reinterpret_cast<const uint4*>(xq + row*K + chunk*64 + (s&1)*32 + ti*16);
      ia[j] = g4_dp4a(wa, (int)xv.x, ia[j]);
      ia[j] = g4_dp4a(wb, (int)xv.y, ia[j]);
      ia[j] = g4_dp4a(wc, (int)xv.z, ia[j]);
      ia[j] = g4_dp4a(wd, (int)xv.w, ia[j]);
      if (s & 1) {
        const float2 sc = j == 0 ? ssc[chunk] : xs[row*nb + chunk];
        fa[j] = fmaf(sc.x, fmaf(-cf, sc.y, (float)ia[j]), fa[j]);
        ia[j] = 0;
      }
    }
  }
  g4_cp_wait<0>();
#pragma unroll
  for (int j=0;j<R;j++) {
    fa[j] += __shfl_xor_sync(0xffffffffu, fa[j], 16);
    if (lane < 16) red[j*NW+warp][lane] = fa[j];
  }
  __syncthreads();
  const int t = threadIdx.x;
  if (t < 16*R && t < 16*rows) {
    float acc = 0.f;
#pragma unroll
    for (int w = 0; w < NW; ++w) acc += red[(t/16)*NW+w][t%16];
    const int n = blk * 16 + t%16;
    y[(t/16)*gridDim.x*16+n] = acc * unit * __half2float(__ldg(s_row + n));
  }
}

// 26B down K=704는 공용 K128 커널에서 끝 64열을 잃는다. 같은 작업 목록을 K32 IMMA로 소비한다.
#include "qwen4_pf_decode.cuh"

template<int D>
struct G4Pack {
  uint32_t k[D/16][32][4];
  uint32_t v[D][8];
  float ks[D/128][32], vs[D/128][32];
};

// 1024스레드 배타 누적합(스레드 순서).
__device__ __forceinline__ int g4_block_excl1024(int v, int* sm) {
  const int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
  int x = v;
#pragma unroll
  for (int o = 1; o < 32; o <<= 1) {
    const int y = __shfl_up_sync(0xffffffffu, x, o);
    if (lane >= o) x += y;
  }
  __syncthreads();
  if (lane == 31) sm[wid] = x;
  __syncthreads();
  int base = 0;
  for (int i = 0; i < wid; i++) base += sm[i];
  return base + x - v;
}

// ───────────── HD-P3-B3: FITQ2 디코드·검증(M=1..8) 심층 cp.async m16 (공용 m16_fused와 비트 동일) ─────────────
// 1차 실측(ncu, 31B AR): 공용 fitq2_mma_m16_fused(_group)는 2단 버퍼 + 블록마다 cp.async.wait_group 0(전량 드레인)이라
// CTA당 진행 중 가중치가 1단(6~9 KB)뿐이다. smem 102 KB 구성에서 CTA 3개/SM(246 동시)인데 qkv·o·down은
// 126~144 CTA(0.5 웨이브), gate/up은 336 CTA(1.37 웨이브: 두 번째 웨이브는 SM당 1 CTA)라 DRAM 64~75%에 머문다.
// 이 커널은 산술(정수 MMA 단편 배치·accumulate 순서·S 분할 경계·고정순서 부분합·에필로그)을 그대로 두고
// 가중치 단만 NST단(코드별, CTA 3개/SM 유지)으로 늘리고 스케일·합을 한 블록 앞서 읽는다 → 출력 비트 동일.
// M<=8이라 MMA를 전치(A = 가중치 16행, B = 활성 8토큰)해 블록당 IMMA 8→4, 0 채움 피연산자 MOV를 없앤다.
// 발행 주소는 블록마다 고정 보폭만 더한다(공용은 블록마다 64비트 곱으로 재계산, SASS 루프 294명령 중 ~61).
#include "fitq2_sm86.cuh"

// ───────────── 청크 FFN 1-Pass 공용 헬퍼(gemma4_prefill gu_a8 ↔ gemma4_gemm 융합 K1/K2 비트 동일 계약) ─────────────
// pf_unpack_s8_*의 32열 교차 배치와 동일하게 4바이트 묶음을 재배치한다.
// FITQ1 언팩은 32열 안에서 두 16열 타일의 워드를 교차한다. FITQ2는 자연 순서와
// 공용 i32_epilogue_f32의 amax(f32), sum(i32) 규약을 따른다.
__device__ __forceinline__ int g4_a8_col(int i, bool v2) {
  return v2 ? i : (i & ~31) + ((i & 15) << 1) + ((i & 16) >> 2);
}

__device__ __forceinline__ void g4_a8_meta(float* sx, float* sum, int row, float mx, float scale, float s, bool v2) {
  sx[row] = v2 ? mx * scale : (mx / 127.f) * scale;
  sum[row] = v2 ? __int_as_float((int)s) : s;
}

// ── HD-P3-C 청크 FFN 1-Pass ──
// pf_epi4(qwen4_prefill)와 같은 식: (acc + corr·sq[m])·sx[m]·unit·s_row[n], 4열.
__device__ __forceinline__ float4 g4_epi4(int4 a, float xs, float cq, const __half* __restrict__ sr,
                                          float unit, int n) {
  const uint2 s2 = __ldg(reinterpret_cast<const uint2*>(sr + n));
  const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&s2.x));
  const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&s2.y));
  float4 o;
  o.x = ((float)a.x + cq) * (xs * (unit * f0.x));
  o.y = ((float)a.y + cq) * (xs * (unit * f0.y));
  o.z = ((float)a.z + cq) * (xs * (unit * f1.x));
  o.w = ((float)a.w + cq) * (xs * (unit * f1.y));
  return o;
}

// FITQ2는 행 스케일이 f32다. 입력 보정과 H128은 GeGLU 직전에 융합한다.
__device__ __forceinline__ float4 g4_epi4(int4 a, float xs, float cq, const float* sr, float unit, int n) {
  const float4 r = __ldg(reinterpret_cast<const float4*>(sr + n));
  return make_float4(((float)a.x + cq) * (xs * (unit * r.x)), ((float)a.y + cq) * (xs * (unit * r.y)),
                     ((float)a.z + cq) * (xs * (unit * r.z)), ((float)a.w + cq) * (xs * (unit * r.w)));
}

// q4c_h128_out_w(qwen4_common)와 같은 H128·부호·1/√128. 레인은 128열 묶음의 연속 4원소를 갖는다.
__device__ __forceinline__ float4 g4_h128_out(float4 in, uint32_t sword, int gi, int lane) {
  float v0 = in.x, v1 = in.y, v2 = in.z, v3 = in.w, a, b;
  a = v0; b = v1; v0 = a + b; v1 = a - b;
  a = v2; b = v3; v2 = a + b; v3 = a - b;
  a = v0; b = v2; v0 = a + b; v2 = a - b;
  a = v1; b = v3; v1 = a + b; v3 = a - b;
#pragma unroll
  for (int s = 0; s < 5; ++s) {
    const float sg = ((lane >> s) & 1) ? -1.0f : 1.0f;
    const float o0 = __shfl_xor_sync(0xffffffffu, v0, 1 << s);
    const float o1 = __shfl_xor_sync(0xffffffffu, v1, 1 << s);
    const float o2 = __shfl_xor_sync(0xffffffffu, v2, 1 << s);
    const float o3 = __shfl_xor_sync(0xffffffffu, v3, 1 << s);
    v0 = fmaf(sg, v0, o0);
    v1 = fmaf(sg, v1, o1);
    v2 = fmaf(sg, v2, o2);
    v3 = fmaf(sg, v3, o3);
  }
  const float scale = 1.0f / sqrtf(128.0f);
  const uint32_t nib = (sword >> (gi & 31)) & 0xFu;
  float4 o;
  o.x = (nib & 1u ? -v0 : v0) * scale;
  o.y = (nib & 2u ? -v1 : v1) * scale;
  o.z = (nib & 4u ? -v2 : v2) * scale;
  o.w = (nib & 8u ? -v3 : v3) * scale;
  return o;
}

