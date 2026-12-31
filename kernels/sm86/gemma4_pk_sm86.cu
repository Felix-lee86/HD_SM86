// Gemma 4 sm_86 커널 모듈 `gemma4_pk_sm86` — M=1 FITQ1 packed 비동기 스트리밍 GEMV·MoE 슬롯 GEMV(gemma4_pk_*).
// gemma4_sm86.cu 를 기능별로 분할한 파일(커널 본문·__launch_bounds__ 불변). 공용 정의는 gemma4_common.cuh.
// 호스트는 `Gemma4Kernels::load()`가 gemma4_*_sm86 cubin 전체를 로드하고 커널 이름으로 자동 라우팅한다.

#include "gemma4_common.cuh"

// ───────────────────────────── HD-P3-B: packed M=1 비동기 스트리밍 GEMV ─────────────────────────────
// 기존 `qwen4_fitq_gemv_<tier>_w{NW}_m1` / `qwen4_moe_gemv_{gu,dn}_w{NW}`(q4_gemv_tier_at<T,1,NW>)의
// 1차 실측 병목(ncu: L1TEX 스코어보드 대기 67.6%, issue 52~70%, DRAM 55~62%)은 타일 워드를 레인별
// 스칼라 LDG로 읽고 곧바로 디코드하는 지연 사슬이다. 여기서는 워프 전용 smem 링(NST단 × 타일 2개)에
// 가중치 타일과 x 조각을 cp.async 16B로 NST-1단 앞서 흘려 넣고, 디코드는 smem에서만 읽는다.
// 워프 w의 타일 순서(j = w, w+NW, ...), 레인별 산술(언팩·매직 2^23·fmaf 순서·xsum·frac 보정),
// 블록 리덕션 순서(w = 0..NW-1)가 원본과 같아 출력은 비트 단위로 동일하다.
// 블록 배리어는 끝 리덕션 1회뿐(링은 워프 전용 → __syncwarp만).
// 코덱 상수·언팩 수식은 qwen4_fitq_sm86.cu와 같다(공용 cubin 불변 계약 때문에 사본을 둔다).
__device__ __forceinline__ uint32_t g4q_syav_k(int i) {
  i &= 3;
  return i == 0 ? 0x229C08B7u : i == 1 ? 0x1721C301u : i == 2 ? 0x1CBE79B1u : 0xEF93FDEDu;
}

__device__ __forceinline__ uint32_t g4q_k0(int i) {
  i &= 3;
  return i == 0 ? 0xA4B0A0D3u : i == 1 ? 0x56A38BFBu : i == 2 ? 0x67BC822Du : 0xED744423u;
}

__device__ __forceinline__ uint32_t g4q_k1(int i) {
  i &= 3;
  return i == 0 ? 0xCA260199u : i == 1 ? 0xE0A3BAE7u : i == 2 ? 0x30541CA5u : 0x6764AA37u;
}

template <int K>
__device__ __forceinline__ float g4q_byte_raw(uint32_t w) {
  return __int_as_float(__byte_perm(w, 0x4B000000u, 0x7440 | K));
}

struct G4Step {
  int w0, w1, sh;
  uint32_t k0, k1;
  int fw0, fs0, fw1, fs1;
  uint32_t fm0, fm1;
};

template <int T>
__device__ __forceinline__ G4Step g4q_make_step(int t) {
  typedef G4Tier<T> TR;
  G4Step s;
  const int total = TR::WC * 32;
  const int end = ((t + 1) * TR::KS_C) % total;
  const int start = (end + total - TR::L) % total;
  s.w0 = start >> 5;
  s.sh = start & 31;
  s.w1 = (s.w0 + 1 == TR::WC) ? 0 : s.w0 + 1;
  s.fw0 = s.fw1 = 0;
  s.fs0 = s.fs1 = 0;
  s.fm0 = s.fm1 = 0;
  if (TR::SPLIT) {
    s.k0 = g4q_k0(t);
    s.k1 = g4q_k1(t);
    if (TR::FB == 2) {
      s.fw0 = t >> 2; s.fs0 = 2 * (t & 3); s.fm0 = 0x03030303u;
    } else if (TR::FB == 4) {
      s.fw0 = t >> 1; s.fs0 = 4 * (t & 1); s.fm0 = 0x0F0F0F0Fu;
    } else {
      const int g3 = 3 * (t >> 3);
      switch (t & 7) {
        case 0: s.fw0 = g3;     s.fs0 = 0; s.fm0 = 0x07070707u; break;
        case 1: s.fw0 = g3;     s.fs0 = 3; s.fm0 = 0x07070707u; break;
        case 2: s.fw0 = g3 + 1; s.fs0 = 0; s.fm0 = 0x07070707u; break;
        case 3: s.fw0 = g3 + 1; s.fs0 = 3; s.fm0 = 0x07070707u; break;
        case 4: s.fw0 = g3 + 2; s.fs0 = 0; s.fm0 = 0x07070707u; break;
        case 5: s.fw0 = g3 + 2; s.fs0 = 3; s.fm0 = 0x07070707u; break;
        case 6:
          s.fw0 = g3;     s.fs0 = 6; s.fm0 = 0x03030303u;
          s.fw1 = g3 + 1; s.fs1 = 4; s.fm1 = 0x04040404u;
          break;
        default:
          s.fw0 = g3 + 1; s.fs0 = 7; s.fm0 = 0x01010101u;
          s.fw1 = g3 + 2; s.fs1 = 5; s.fm1 = 0x06060606u;
          break;
      }
    }
  } else {
    s.k0 = g4q_syav_k(t);
    s.k1 = 0;
  }
  return s;
}

// smem 타일에서 스텝 하나(4값) 언팩 — q4_decode_step과 같은 수식(로드만 smem).
template <int T>
__device__ __forceinline__ uint32_t g4q_decode_step(const uint32_t* tile, const G4Step& s) {
  typedef G4Tier<T> TR;
  const uint32_t a = tile[s.w0];
  const uint32_t b = tile[s.w1];
  uint32_t x = __funnelshift_l(b, a, s.sh);
  if (!TR::SPLIT) {
    const uint32_t r1 = x * s.k0;
    return ((r1 & 0x87878787u) * 0x11u) + r1;
  }
  if (TR::L == 24) x >>= 8;
  const uint32_t a2 = x * s.k0;
  uint32_t c = (a2 & 0x0F0F0F0Fu) + ((a2 >> 4) & 0x0F0F0F0Fu);
  if (T != 3) {
    const uint32_t b2 = x * s.k1;
    c += b2 & 0x0F0F0F0Fu;
  }
  uint32_t f = (tile[TR::WC + s.fw0] >> s.fs0) & s.fm0;
  if (TR::FB == 3) f |= (tile[TR::WC + s.fw1] >> s.fs1) & s.fm1;
  return (uint32_t)TR::SC * c + (uint32_t)TR::DEL * f;
}

// 워프 전용 링 크기(워드): 최대 티어(W=48) 기준으로 잡아 MoE 티어 분기에서도 한 버퍼를 공유한다.
template <int NW>
struct G4PkRing {
  static constexpr int NST = (NW >= 32) ? 2 : 4;
  static constexpr int STAGE = G4PK_TPS * 48 + G4PK_TPS * G4PK_XW;  // 128 워드
  static constexpr int WARP_WORDS = NST * STAGE;
};

// 레인별 cp.async 역할(루프 밖 1회 계산): 레인 L < 2·W/4는 가중치 16B, 그다음 8레인은 x 16B, 나머지는 유휴.
// 단 s의 원천 = src0 + s·step(워드), 대상 = 링 슬롯 + dst(워드), 유효 = 2s + ti < cnt.
struct G4PkLane {
  const uint32_t* src0;
  int step;
  int dst;
  int ti;
  bool active;
};

template <int T, int NW>
__device__ __forceinline__ G4PkLane g4pk_lane(const uint32_t* __restrict__ base, const float* __restrict__ x,
                                              int warp, int lane) {
  typedef G4Tier<T> TR;
  constexpr int WCH = TR::W / 4;
  G4PkLane r;
  r.active = lane < G4PK_TPS * WCH + G4PK_TPS * 4;
  if (lane < G4PK_TPS * WCH) {
    r.ti = lane / WCH;
    const int ch = lane - r.ti * WCH;
    r.src0 = base + (size_t)(warp + NW * r.ti) * TR::W + ch * 4;
    r.step = G4PK_TPS * NW * TR::W;
    r.dst = r.ti * TR::W + ch * 4;
  } else {
    const int q = r.active ? lane - G4PK_TPS * WCH : 0;
    r.ti = q >> 2;
    const int ch = q & 3;
    r.src0 = reinterpret_cast<const uint32_t*>(x) + (size_t)(warp + NW * r.ti) * 16 + ch * 4;
    r.step = G4PK_TPS * NW * 16;
    r.dst = G4PK_TPS * TR::W + r.ti * G4PK_XW + ch * 4;
  }
  return r;
}

__device__ __forceinline__ void g4pk_issue(uint32_t* ring_stage, const G4PkLane& L, int s, int cnt) {
  if (L.active && G4PK_TPS * s + L.ti < cnt) g4_cp_async16_cg(ring_stage + L.dst, L.src0 + (size_t)s * L.step);
  g4_cp_commit();
}

// q4_gemv_tier_at<T,1,NW>(m0=0, M=1)과 비트 동일한 M=1 packed GEMV 블록 본체.
// ring: 블록 smem(NW·WARP_WORDS 워드), red: [NW][16] f32.
template <int T, int NW>
__device__ __forceinline__ void g4pk_gemv_body(const float* __restrict__ x, const uint32_t* __restrict__ streams,
                                               const __half* __restrict__ s_row, float* __restrict__ y, int K,
                                               float unit, int blk, uint32_t* ring, float (*red)[16]) {
  typedef G4Tier<T> TR;
  typedef G4PkRing<NW> RG;
  constexpr int NST = RG::NST;
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  const int tc = K >> 4;
  const int cnt = (tc > warp) ? (tc - warp + NW - 1) / NW : 0;  // 워프 로컬 타일 수
  const int nstage = (cnt + G4PK_TPS - 1) / G4PK_TPS;
  uint32_t* wring = ring + warp * RG::WARP_WORDS;
  const uint32_t* base = streams + (size_t)blk * tc * TR::W;
  const G4PkLane L = g4pk_lane<T, NW>(base, x, warp, lane);
#pragma unroll
  for (int s = 0; s < NST - 1; ++s) g4pk_issue(wring + s * RG::STAGE, L, s, cnt);

  const G4Step sa = g4q_make_step<T>(lane);
  const G4Step sb = g4q_make_step<T>(lane + 32);
  const float cen = TR::CENTRE;
  const float cfl = floorf(cen);
  const float frac = cen - cfl;
  const float cmag = 8388608.0f + cfl;
  const int c0 = (lane & 3) * 4;
  float accA = 0.f, accB = 0.f, xsum = 0.f;
#pragma unroll 1
  for (int s = 0; s < nstage; ++s) {
    g4_cp_wait<NST - 2>();
    __syncwarp();  // 단 s 전 레인 도착 + 단 s-1 소비 완료 → 그 슬롯에 s+NST-1 발행
    const int ns = s + NST - 1;
    g4pk_issue(wring + (ns & (NST - 1)) * RG::STAGE, L, ns, cnt);
    const uint32_t* st = wring + (s & (NST - 1)) * RG::STAGE;
#pragma unroll
    for (int ti = 0; ti < G4PK_TPS; ++ti) {
      if (G4PK_TPS * s + ti < cnt) {
        const uint32_t* tile = st + ti * TR::W;
        const uint32_t ra = g4q_decode_step<T>(tile, sa);
        const uint32_t rb = g4q_decode_step<T>(tile, sb);
        const float wa0 = g4q_byte_raw<0>(ra) - cmag, wa1 = g4q_byte_raw<1>(ra) - cmag;
        const float wa2 = g4q_byte_raw<2>(ra) - cmag, wa3 = g4q_byte_raw<3>(ra) - cmag;
        const float wb0 = g4q_byte_raw<0>(rb) - cmag, wb1 = g4q_byte_raw<1>(rb) - cmag;
        const float wb2 = g4q_byte_raw<2>(rb) - cmag, wb3 = g4q_byte_raw<3>(rb) - cmag;
        const float4 xv = *reinterpret_cast<const float4*>(st + G4PK_TPS * TR::W + ti * G4PK_XW + c0);
        accA = fmaf(wa0, xv.x, fmaf(wa1, xv.y, fmaf(wa2, xv.z, fmaf(wa3, xv.w, accA))));
        accB = fmaf(wb0, xv.x, fmaf(wb1, xv.y, fmaf(wb2, xv.z, fmaf(wb3, xv.w, accB))));
        xsum += (xv.x + xv.y) + (xv.z + xv.w);
      }
    }
  }
  g4_cp_wait<0>();
  accA = fmaf(-frac, xsum, accA);
  accB = fmaf(-frac, xsum, accB);
  accA += __shfl_xor_sync(0xffffffffu, accA, 1);
  accA += __shfl_xor_sync(0xffffffffu, accA, 2);
  accB += __shfl_xor_sync(0xffffffffu, accB, 1);
  accB += __shfl_xor_sync(0xffffffffu, accB, 2);
  if ((lane & 3) == 0) {
    red[warp][lane >> 2] = accA;
    red[warp][(lane >> 2) + 8] = accB;
  }
  __syncthreads();
  const int t = threadIdx.x;
  if (t < 16) {
    float s = 0.f;
#pragma unroll
    for (int w = 0; w < NW; ++w) s += red[w][t];
    const int n = blk * 16 + t;
    y[n] = s * unit * __half2float(__ldg(s_row + n));
  }
}

// 단일 행렬: grid = N/16, block = NW·32. y[n] = unit·s_row[n]·Σ_k (q − centre)·x_rot[k].
#define G4PK_GEMV_KERNEL(T, NAME, NW)                                                              \
  extern "C" __global__ void __launch_bounds__(NW * 32) gemma4_pk_gemv_##NAME##_w##NW(              \
      const float* __restrict__ x, const uint32_t* __restrict__ st, const __half* __restrict__ sr, \
      float* __restrict__ y, int K, float unit) {                                                 \
    __shared__ __align__(16) uint32_t ring[NW * G4PkRing<NW>::WARP_WORDS];                         \
    __shared__ float red[NW][16];                                                                 \
    g4pk_gemv_body<T, NW>(x, st, sr, y, K, unit, blockIdx.x, ring, red);                          \
  }

#define G4PK_GEMV_KERNELS(T, NAME) \
  G4PK_GEMV_KERNEL(T, NAME, 8) G4PK_GEMV_KERNEL(T, NAME, 16) G4PK_GEMV_KERNEL(T, NAME, 32)

G4PK_GEMV_KERNELS(0, t2)

G4PK_GEMV_KERNELS(1, t2p5)

G4PK_GEMV_KERNELS(2, t3)

G4PK_GEMV_KERNELS(3, t3p5)

G4PK_GEMV_KERNELS(4, t4)

G4PK_GEMV_KERNELS(5, t5)

G4PK_GEMV_KERNELS(6, t6)

// 전문가 slots개 동시 packed GEMV(qwen4_moe_gemv_{gu,dn}_w{NW}와 비트 동일). grid = (N/16, slots).
// 슬롯 s의 전문가 = ids[s], 티어는 포인터 테이블에서 블록 균일 분기. SHARED_X: gate_up 공유 입력.
template <bool SHARED_X, int NW>
__device__ __forceinline__ void g4pk_moe_body(const float* __restrict__ x, const uint64_t* __restrict__ tb_streams,
                                              const uint64_t* __restrict__ tb_srow,
                                              const uint32_t* __restrict__ tb_tier,
                                              const float* __restrict__ tb_unit, const int* __restrict__ ids,
                                              float* __restrict__ y, int N, int K, uint32_t* ring,
                                              float (*red)[16]) {
  const int slot = blockIdx.y;
  const int e = ids[slot];
  const uint32_t* st = reinterpret_cast<const uint32_t*>(tb_streams[e]);
  const __half* sr = reinterpret_cast<const __half*>(tb_srow[e]);
  const float unit = tb_unit[e];
  const float* xs = SHARED_X ? x : x + (size_t)slot * K;
  float* ys = y + (size_t)slot * N;
  const int blk = blockIdx.x;
  switch (tb_tier[e]) {
    case 0: g4pk_gemv_body<0, NW>(xs, st, sr, ys, K, unit, blk, ring, red); break;
    case 1: g4pk_gemv_body<1, NW>(xs, st, sr, ys, K, unit, blk, ring, red); break;
    case 2: g4pk_gemv_body<2, NW>(xs, st, sr, ys, K, unit, blk, ring, red); break;
    case 3: g4pk_gemv_body<3, NW>(xs, st, sr, ys, K, unit, blk, ring, red); break;
    case 4: g4pk_gemv_body<4, NW>(xs, st, sr, ys, K, unit, blk, ring, red); break;
    case 5: g4pk_gemv_body<5, NW>(xs, st, sr, ys, K, unit, blk, ring, red); break;
    default: g4pk_gemv_body<6, NW>(xs, st, sr, ys, K, unit, blk, ring, red); break;
  }
}

#define G4PK_MOE_KERNEL(NAME, SHARED, NW)                                                              \
  extern "C" __global__ void __launch_bounds__(NW * 32) gemma4_pk_moe_##NAME##_w##NW(                  \
      const float* __restrict__ x, const uint64_t* __restrict__ tb_streams,                            \
      const uint64_t* __restrict__ tb_srow, const uint32_t* __restrict__ tb_tier,                      \
      const float* __restrict__ tb_unit, const int* __restrict__ ids, float* __restrict__ y, int N,    \
      int K) {                                                                                         \
    __shared__ __align__(16) uint32_t ring[NW * G4PkRing<NW>::WARP_WORDS];                             \
    __shared__ float red[NW][16];                                                                     \
    g4pk_moe_body<SHARED, NW>(x, tb_streams, tb_srow, tb_tier, tb_unit, ids, y, N, K, ring, red);      \
  }

G4PK_MOE_KERNEL(gu, true, 4)

G4PK_MOE_KERNEL(gu, true, 8)

G4PK_MOE_KERNEL(gu, true, 16)

G4PK_MOE_KERNEL(dn, false, 2)

G4PK_MOE_KERNEL(dn, false, 4)

G4PK_MOE_KERNEL(dn, false, 8)

G4PK_MOE_KERNEL(dn, false, 16)
