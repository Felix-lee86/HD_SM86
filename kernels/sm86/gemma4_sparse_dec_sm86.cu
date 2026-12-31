// Gemma 4 sm_86 커널 모듈 `gemma4_sparse_dec_sm86` — 장문 희소 디코드·검증 Global 어텐션: z∪max 타일 선택·GQA 공유 재구성 텐서코어(HD-DEC-LONG).
// gemma4_sm86.cu 를 기능별로 분할한 파일(커널 본문·__launch_bounds__ 불변). 공용 정의는 gemma4_common.cuh.
// 호스트는 `Gemma4Kernels::load()`가 gemma4_*_sm86 cubin 전체를 로드하고 커널 이름으로 자동 라우팅한다.

#include "gemma4_common.cuh"

// ═════════════════════════════ HD-DEC-LONG: 장문 디코드·검증 희소 전역 어텐션 ═════════════════════════════
// 디코드(AR M=1)·검증(M=2..16)의 Global(D=512) 어텐션은 키마다 정규화·회전·내적을 질의 헤드별로 다시 하는 연산
// 바운드라 위치에 선형으로 느려진다(31B 검증 4K 39 ms → 256K 539 ms). 장문 행은 키를 고정 예산만 읽는다.
// 규칙은 행(위치 p)별로 독립이라 AR과 검증이 같은 위치에서 같은 키 집합·같은 산술을 쓴다(AR == Spec 비트 동일).
// - 국소 시작 타일 L0(p) = max(0, p+1-lw)/32, 후보 타일 [sink_t, L0). p >= from이면 희소 행(호스트가 from을 후보 >= 1로 보정).
// - 희소 가상 키열 = 싱크 [0, 32·sink_t) ++ 선택 nsel = min(후보, k_t)타일(위치 오름차순, 후보 <= k_t면 전부) ++ 국소 [32·L0, p].
// - 선택(KV 헤드별): 32키 타일 요약 [중앙 | alpha·반경](gemma4_tile_sum_512, 영속 버퍼)과 그룹 질의 [q | |q|]의 INT8 점수로
//   z-점수 상위 절반 ∪ 최댓값 정규화 상위(gemma4_dtopk_g, 그룹 전 헤드가 같은 키를 읽는다).
// - 희소 행 어텐션은 키 재구성(역양자화·RMS·k_norm·p-RoPE)을 KV 헤드당 1회만 하고 그룹 질의 헤드가 SMEM에서 공유하며
//   Q·Kᵀ·P·V는 텐서코어(m16n8k16 f16, f32 누산)로 계산한다.
// - 31B는 절대 타일 순서를 고정해 16행의 선택표 합집합을 처리한다. 다른 모델의 정독 행은 기존 디코드 산술을 쓴다.
__device__ __forceinline__ int g4_dl0(int p, int lw) { return max(0, p + 1 - lw) >> 5; }

__device__ __forceinline__ bool g4_dsparse(int p, int from, int sink_t, int k_t, int lw) {
  return p >= from && g4_dl0(p, lw) > sink_t;
}

// 희소 행의 선택 타일 수 min(후보, k_t).
__device__ __forceinline__ int g4_dnsel(int p, int sink_t, int k_t, int lw) { return min(g4_dl0(p, lw) - sink_t, k_t); }

// 가상 키열 길이(희소: 싱크 + 선택 + 국소, 정독: p+1).
__device__ __forceinline__ int g4_dnv(int p, int from, int sink_t, int k_t, int lw) {
  return g4_dsparse(p, from, sink_t, k_t, lw) ? (sink_t + g4_dnsel(p, sink_t, k_t, lw)) * 32 + p + 1 - g4_dl0(p, lw) * 32
                                              : p + 1;
}

// 질의(정규화·RoPE 후 f32 [M][nq][512]) → [q8 | |q8|] 1024원소·벡터당 1스케일(gemma4_q_sample_512와 같은 형식).
// 워프 = (행, 헤드) 1개, 레인 원소 d = lane + 32j. 희소가 아닌 행은 건너뛴다. grid = ceil(M*nq/4), 128스레드.
extern "C" __global__ void __launch_bounds__(128)
gemma4_dq8_512(const float* __restrict__ q, int8_t* __restrict__ qq, float* __restrict__ qs,
               const int* __restrict__ positions, int M, int nq, int from, int sink_t, int k_t, int lw) {
  const int lane = threadIdx.x & 31, wid = blockIdx.x * 4 + (threadIdx.x >> 5);
  if (wid >= M * nq) return;                                                  // 워프 균일 가드
  if (!g4_dsparse(positions[wid / nq], from, sink_t, k_t, lw)) return;  // 워프 균일 가드
  const float* src = q + (size_t)wid * 512;
  float v[16], mx = 1e-20f;
#pragma unroll
  for (int j = 0; j < 16; j++) {
    v[j] = src[lane + 32 * j];
    mx = fmaxf(mx, fabsf(v[j]));
  }
  mx = g4_warp_max(mx);
  const float inv = 127.f / mx;
  int8_t* dst = qq + (size_t)wid * 1024;
#pragma unroll
  for (int j = 0; j < 16; j++) {
    const int d = lane + 32 * j, q8 = __float2int_rn(v[j] * inv);
    dst[d] = (int8_t)q8;
    dst[512 + d] = (int8_t)abs(q8);
  }
  if (!lane) qs[wid] = mx / 127.f;
}

// 후보 타일 점수 score[m][qh][t] = qs·st·([q8 | |q8|]·[중앙 | alpha·반경]). 행의 후보 [sink_t, L0) 밖과 정독 행은 쓰지 않는다.
// INT8 IMMA(m16n8k32): A = 쌍(행 m × 그룹 g, 16행 m블록 MB개) × 1024, B = 타일 요약 8개(n블록 2개) × 1024, 정수 누산이라
// 결과는 누산 순서·M과 무관하게 정확하다. K 32원소 안 위치 사상(하드웨어 k t*4+j ↔ 메모리 t*8+j, 16+t*4+j ↔ t*8+4+j)을
// A·B에 똑같이 써서 스레드가 8바이트씩 연속 적재한다(gemma4_group_down과 같은 배치).
// grid = (ceil(타일 수/64), nk), 128스레드(워프 = 연속 16타일 × 모든 쌍).
template <int MB>
__device__ __forceinline__ void g4_dscore(const int8_t* __restrict__ qq, const float* __restrict__ qs,
                                          const int8_t* __restrict__ sum, const float* __restrict__ sscale,
                                          float* __restrict__ score, const int* __restrict__ positions, int M, int nq,
                                          int nk, int ldt, int from, int sink_t, int k_t, int lw) {
  const int lane = threadIdx.x & 31, w = threadIdx.x >> 5, g = lane >> 2, tg = lane & 3;
  const int kvh = blockIdx.y, G = nq / nk, P = M * G, p_base = (int)blockIdx.z * 128;
  const int tb = sink_t + (blockIdx.x * 4 + w) * 16;
  if (tb >= g4_dl0(positions[M - 1], lw)) return;  // 워프 균일 가드(모든 행의 후보 밖, 블록 동기화 없음)
  int aoff[MB][2];
#pragma unroll
  for (int mb = 0; mb < MB; mb++) {
#pragma unroll
    for (int h = 0; h < 2; h++) {
      const int p = min(p_base + mb * 16 + g + 8 * h, P - 1);  // 범위 밖 쌍은 마지막 쌍(출력 버림)
      aoff[mb][h] = ((p / G) * nq + kvh * G + p % G) * 1024 + tg * 8;
    }
  }
  const int8_t* b0p = sum + ((size_t)kvh * ldt + min(tb + g, ldt - 1)) * 1024 + tg * 8;
  const int8_t* b1p = sum + ((size_t)kvh * ldt + min(tb + 8 + g, ldt - 1)) * 1024 + tg * 8;
  int acc[MB][2][4];
#pragma unroll
  for (int mb = 0; mb < MB; mb++)
#pragma unroll
    for (int i = 0; i < 4; i++) acc[mb][0][i] = acc[mb][1][i] = 0;
#pragma unroll 8
  for (int k0 = 0; k0 < 1024; k0 += 32) {
    const uint2 b0 = __ldg(reinterpret_cast<const uint2*>(b0p + k0));
    const uint2 b1 = __ldg(reinterpret_cast<const uint2*>(b1p + k0));
#pragma unroll
    for (int mb = 0; mb < MB; mb++) {
      const uint2 x = *reinterpret_cast<const uint2*>(qq + aoff[mb][0] + k0);
      const uint2 y = *reinterpret_cast<const uint2*>(qq + aoff[mb][1] + k0);
      pf_mma_s8(acc[mb][0], x.x, y.x, x.y, y.y, b0.x, b0.y);
      pf_mma_s8(acc[mb][1], x.x, y.x, x.y, y.y, b1.x, b1.y);
    }
  }
#pragma unroll
  for (int mb = 0; mb < MB; mb++) {
#pragma unroll
    for (int i = 0; i < 4; i++) {
      const int p = p_base + mb * 16 + g + (i >> 1) * 8;
      if (p >= P) continue;
      const int m = p / G, qh = kvh * G + p % G, pos = positions[m];
      const int l0 = g4_dl0(pos, lw);
      if (!g4_dsparse(pos, from, sink_t, k_t, lw) || l0 - sink_t <= k_t) continue;
      const float a = qs[m * nq + qh];
      float* dst = score + ((size_t)m * nq + qh) * ldt;
#pragma unroll
      for (int nb = 0; nb < 2; nb++) {
        const int t = tb + nb * 8 + tg * 2 + (i & 1);
        if (t < l0) dst[t] = (float)acc[mb][nb][i] * a * sscale[(size_t)kvh * ldt + t];
      }
    }
  }
}

#define G4_DSCORE(MB)                                                                                              \
  extern "C" __global__ void __launch_bounds__(128) gemma4_dscore_512_m##MB(                                      \
      const int8_t* qq, const float* qs, const int8_t* sum, const float* sscale, float* score, const int* positions, \
      int M, int nq, int nk, int ldt, int from, int sink_t, int k_t, int lw) {                                       \
    g4_dscore<MB>(qq, qs, sum, sscale, score, positions, M, nq, nk, ldt, from, sink_t, k_t, lw);                     \
  }

G4_DSCORE(1)

G4_DSCORE(2)

G4_DSCORE(4)

G4_DSCORE(8)

// f32 → 순서 보존 u32(음수 포함 실수 순서 = 부호 없는 정수 순서).
__device__ __forceinline__ unsigned g4_fkey(float f) {
  const unsigned u = __float_as_uint(f);
  return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

// 블록(1024스레드) 기수 선택: 스레드별 연속 구간 key[0..8)의 valid 비트 원소 중 상위 need개를 비트로 돌려준다(동점은 앞
// 인덱스). 8비트 4단계, 블록 공유 히스토그램 256칸(워프 match_any 집계 원자 가산).
#define G4_DTOPK_PER 8

// 스레드 연속 구간 [lo, lo+cnt) 점수 적재(1패스 통계·2패스 집계 공용). 16B 정렬 + cnt=4|8이면 float4로 읽는다.
__device__ __forceinline__ void g4_load_scores(const float* __restrict__ src, int cnt, bool vec,
                                               float (&x)[G4_DTOPK_PER]) {
  if (vec) {
    const float4 a = *reinterpret_cast<const float4*>(src);
    x[0] = a.x; x[1] = a.y; x[2] = a.z; x[3] = a.w;
    if (cnt == 8) {
      const float4 b = *reinterpret_cast<const float4*>(src + 4);
      x[4] = b.x; x[5] = b.y; x[6] = b.z; x[7] = b.w;
    }
  } else {
#pragma unroll
    for (int i = 0; i < G4_DTOPK_PER; i++) x[i] = i < cnt ? src[i] : 0.f;
  }
}

__device__ __forceinline__ unsigned g4_radix_top(const unsigned (&key)[G4_DTOPK_PER], unsigned valid, int need,
                                                 unsigned* hist, int* sm) {
  const int tid = threadIdx.x, lane = tid & 31;
  unsigned prefix = 0, pmask = 0;
#pragma unroll 1
  for (int shift = 24; shift >= 0; shift -= 8) {
    if (tid < 256) hist[tid] = 0;
    __syncthreads();
#pragma unroll
    for (int i = 0; i < G4_DTOPK_PER; i++) {
      const bool on = ((valid >> i) & 1u) && (key[i] & pmask) == prefix;
      const unsigned dg = on ? (key[i] >> shift) & 255u : 256u;
      const unsigned grp = __match_any_sync(0xffffffffu, dg);
      if (on && lane == __ffs(grp) - 1) atomicAdd(&hist[dg], (unsigned)__popc(grp));
    }
    __syncthreads();
    if (tid < 32) {
      // 레인 L = 칸 [8L, 8L+8). 위쪽(큰 키) 칸부터 누적해 need번째 원소가 속한 칸 d를 찾는다.
      unsigned c[8], tot = 0;
#pragma unroll
      for (int jj = 0; jj < 8; jj++) {
        c[jj] = hist[lane * 8 + jj];
        tot += c[jj];
      }
      unsigned incl = tot;  // 레인 >= L 칸 합
#pragma unroll
      for (int o = 1; o < 32; o <<= 1) {
        const unsigned y = __shfl_down_sync(0xffffffffu, incl, o);
        if (lane + o < 32) incl += y;
      }
      const unsigned above = incl - tot;
      if ((int)above < need && need <= (int)incl) {
        unsigned acc = above;
        int d = lane * 8;
#pragma unroll
        for (int jj = 7; jj >= 0; jj--) {
          if ((int)(acc + c[jj]) >= need) {
            d = lane * 8 + jj;
            break;
          }
          acc += c[jj];
        }
        sm[32] = d;
        sm[33] = need - (int)acc;
      }
    }
    __syncthreads();
    prefix |= (unsigned)sm[32] << shift;
    pmask |= 255u << shift;
    need = sm[33];
    __syncthreads();
  }
  // prefix = 경계 키. 큰 키 전부 + 같은 키 중 앞 인덱스 need개.
  int eq = 0;
#pragma unroll
  for (int i = 0; i < G4_DTOPK_PER; i++) eq += ((valid >> i) & 1u) && key[i] == prefix;
  int er = g4_block_excl1024(eq, sm);
  unsigned sel = 0;
#pragma unroll
  for (int i = 0; i < G4_DTOPK_PER; i++)
    if (((valid >> i) & 1u) && (key[i] > prefix || (key[i] == prefix && er++ < need))) sel |= 1u << i;
  return sel;
}

// 행·KV 헤드별 후보 [sink_t, L0)에서 k_t타일(동점은 앞 인덱스)을 골라 위치 오름차순으로 tab[m][kvh][0..k_t)에 쓴다.
// 질의 헤드 g별 점수 s_g(t)의 집계(헤드 순서 고정): agg=0 질량 Σ_g exp(s_g - max_g), agg=1 최댓값 정규화 max_g (s_g - max_g),
// agg=2 z-점수 max_g (s_g - μ_g)/σ_g, agg=3(기본) = z-점수 상위 ceil(k_t/2) ∪ 나머지 중 최댓값 정규화 상위(합 k_t).
// z-점수는 점수 분포가 평평한 헤드의 최댓값 근처 타일이 슬롯을 독식하지 않게 하고(뾰족한 검색 헤드의 상위 타일 보존),
// 최댓값 정규화는 헤드마다 최상위 타일을 보장한다. 8비트 기수 4단계(블록 공유 히스토그램 256칸, 워프 match_any 집계
// 원자 가산)로 경계 키를 찾고 스레드별 연속 구간의 순서 보존 배타 누적합으로 기록한다.
// grid = (nk, M), 1024스레드, 후보 <= 1024 * G4_DTOPK_PER, 그룹 G <= 16.
template <int G>
__device__ __forceinline__ void g4_dtopk_g(const float* __restrict__ score, int* __restrict__ tab,
                                           const int* __restrict__ positions, int nq, int nk, int ldt, int from,
                                           int sink_t, int k_t, int lw, int agg) {
  __shared__ unsigned hist[256];
  __shared__ int sm[34];
  __shared__ float gmx[32][16], gs1[32][16], gs2[32][16];
  const int kvh = blockIdx.x, m = blockIdx.y, tid = threadIdx.x, lane = tid & 31, wid = tid >> 5;
  const int p = positions[m];
  if (!g4_dsparse(p, from, sink_t, k_t, lw)) return;  // 블록 균일 가드
  const int n = g4_dl0(p, lw) - sink_t;  // >= 1
  int* out = tab + ((size_t)m * nk + kvh) * k_t;
  if (n <= k_t) {  // 블록 균일: 후보 전부(오름차순)
    for (int i = tid; i < n; i += 1024) out[i] = sink_t + i;
    return;
  }
  const float* s0 = score + ((size_t)m * nq + kvh * G) * ldt + sink_t;
  const int per = (n + 1023) / 1024, lo = min(n, tid * per), cnt = min(n, lo + per) - lo;
  // 256K(per=8)·128K(per=4)의 32B 스트라이드 스칼라 읽기를 16B 정렬 float4 벡터 적재로 바꾼다(원소 순서·산술 불변).
  const bool vec = (cnt == 4 || cnt == 8) && ((ldt & 3) == 0) && ((reinterpret_cast<uintptr_t>(s0 + lo) & 15u) == 0);
  // 질의 헤드별 후보 최댓값·합·제곱합(헤드마다 원소 적재를 독립 발행).
#pragma unroll 2
  for (int g = 0; g < G; g++) {
    float xv[G4_DTOPK_PER];
    g4_load_scores(s0 + (size_t)g * ldt + lo, cnt, vec, xv);
    float mx = G4_NEG_BIG, a1 = 0.f, a2 = 0.f;
#pragma unroll
    for (int i = 0; i < G4_DTOPK_PER; i++)
      if (i < cnt) {
        const float x = xv[i];
        mx = fmaxf(mx, x);
        a1 += x;
        a2 = fmaf(x, x, a2);
      }
    mx = g4_warp_max(mx);
    a1 = g4_warp_sum(a1);
    a2 = g4_warp_sum(a2);
    if (!lane) {
      gmx[wid][g] = mx;
      gs1[wid][g] = a1;
      gs2[wid][g] = a2;
    }
  }
  __syncthreads();
  if (tid < G) {
    float mx = G4_NEG_BIG, a1 = 0.f, a2 = 0.f;
    for (int w = 0; w < 32; w++) {
      mx = fmaxf(mx, gmx[w][tid]);
      a1 += gs1[w][tid];
      a2 += gs2[w][tid];
    }
    const float mean = a1 / (float)n;
    gmx[0][tid] = mx;
    gs1[0][tid] = mean;
    gs2[0][tid] = rsqrtf(fmaxf(a2 / (float)n - mean * mean, 0.f) + 1e-12f);
  }
  __syncthreads();
  // 집계 키: kz = z-점수(또는 질량), km = 최댓값 정규화.
  float az[G4_DTOPK_PER], am[G4_DTOPK_PER];
#pragma unroll
  for (int i = 0; i < G4_DTOPK_PER; i++) {
    az[i] = agg == 0 ? 0.f : G4_NEG_BIG;
    am[i] = G4_NEG_BIG;
  }
#pragma unroll 2
  for (int g = 0; g < G; g++) {
    float xv[G4_DTOPK_PER];
    g4_load_scores(s0 + (size_t)g * ldt + lo, cnt, vec, xv);
    const float mxg = gmx[0][g], mug = gs1[0][g], ig = gs2[0][g];
#pragma unroll
    for (int i = 0; i < G4_DTOPK_PER; i++) {
      if (i < cnt) {
        const float x = xv[i];
        am[i] = fmaxf(am[i], x - mxg);
        az[i] = agg == 0 ? az[i] + __expf(x - mxg) : fmaxf(az[i], (x - mug) * ig);
      }
    }
  }
  unsigned kz[G4_DTOPK_PER], km[G4_DTOPK_PER];
#pragma unroll
  for (int i = 0; i < G4_DTOPK_PER; i++) {
    kz[i] = g4_fkey(agg == 1 ? am[i] : az[i]);
    km[i] = g4_fkey(am[i]);
  }
  const unsigned valid = cnt >= 32 ? 0xffffffffu : ((1u << cnt) - 1u);
  const int k1 = agg == 3 ? (k_t + 1) / 2 : k_t;
  unsigned sel = g4_radix_top(kz, valid, k1, hist, sm);
  if (agg == 3) sel |= g4_radix_top(km, valid & ~sel, k_t - k1, hist, sm);
  int at = g4_block_excl1024(__popc(sel), sm);
#pragma unroll
  for (int i = 0; i < G4_DTOPK_PER; i++)
    if ((sel >> i) & 1u) out[at++] = sink_t + lo + i;
}

#define G4_DTOPK(G)                                                                                                 \
  extern "C" __global__ void __launch_bounds__(1024, 1) gemma4_dtopk_g##G(                                         \
      const float* score, int* tab, const int* positions, int nq, int nk, int ldt, int from, int sink_t, int k_t,   \
      int lw, int agg) {                                                                                             \
    g4_dtopk_g<G>(score, tab, positions, nq, nk, ldt, from, sink_t, k_t, lw, agg);                                   \
  }

G4_DTOPK(8)

G4_DTOPK(16)

// 희소 스텝의 정독 행 Split-KV 부분합: gemma4_attn_global_rawwk_decode_i8과 같은 그리드·키 산술·코드(희소 행만 블록
// 균일 조기 리턴, 희소 행은 gemma4_attn_global_gsparse_i8). 희소/정독 경계를 걸친 검증 묶음에서만 실행한다.
extern "C" __global__ void __launch_bounds__(128)
gemma4_attn_global_dmix_i8(const float* __restrict__ q_f32,
                              const uint8_t* __restrict__ kv_slot_base,
                              const __nv_bfloat16* __restrict__ k_norm_bf16,
                              const float* __restrict__ cos_compact,
                              const float* __restrict__ sin_compact,
                              float* __restrict__ partial_o,
                              float* __restrict__ partial_ml,
                              const int* __restrict__ positions, int M, int n_q,
                              int n_kv, int n_splits, int64_t cell_bytes,
                              int64_t meta_offset, float eps, int from, int sink_t, int k_t, int lw) {
  constexpr int HD = 512;
  constexpr int ROT_PAIRS = 64;
  __shared__ float sm_o[4 * HD];
  __shared__ float sm_ml[8];
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  const int task = blockIdx.x;
  const int split = blockIdx.y;
  if (task >= M * n_q) return;  // 블록 균일 가드
  const int m = task / n_q;
  const int qh = task - m * n_q;
  const int group = n_q / n_kv;
  const int kvh = qh / group;
  const int pos = positions[m];
  if (g4_dsparse(pos, from, sink_t, k_t, lw)) return;  // 블록 균일 가드(희소 행)
  int lo, chunk, n_active;
  g4_split_geom(pos, 0, n_splits, &lo, &chunk, &n_active);
  if (split >= n_active) return;  // 블록 균일 가드(빈 분할)
  const int t0 = lo + split * chunk;
  const int t1 = min(t0 + chunk, pos + 1);

  float qv[16];
  float acc[16];
  float kn[16];
#pragma unroll
  for (int k = 0; k < 16; ++k) {
    const int d = lane + 32 * k;
    qv[k] = q_f32[(size_t)task * (size_t)HD + (size_t)d];
    acc[k] = 0.0f;
    kn[k] = g4_bf16_at(k_norm_bf16, d);
  }

  const int kv_off = kvh * HD;
  const int meta_kv_base = kvh * 4;  // head_dim=512 = 4×128 블록
  float mval = G4_NEG_BIG;
  float lval = 0.0f;

  for (int t = t0 + warp; t < t1; t += 4) {
    const uint8_t* cell = kv_slot_base + (int64_t)t * cell_bytes;
    const uint8_t* raw = cell + kv_off;
    const __half* mbase = reinterpret_cast<const __half*>(cell + meta_offset);
    const float s0f = __half2float(mbase[meta_kv_base + 0]);
    const float s1f = __half2float(mbase[meta_kv_base + 1]);
    const float s2f = __half2float(mbase[meta_kv_base + 2]);
    const float s3f = __half2float(mbase[meta_kv_base + 3]);
    float z[16];
    float sq = 0.0f;
#pragma unroll
    for (int k = 0; k < 16; ++k) {
      const int d = lane + 32 * k;
      const float sc = (k < 4) ? s0f : (k < 8) ? s1f : (k < 12) ? s2f : s3f;
      const float zv = (float)(int8_t)raw[d] * sc;
      z[k] = zv;
      sq = fmaf(zv, zv, sq);
    }
    sq = g4_warp_sum(sq);
    const float inv = rsqrtf(sq / (float)HD + eps);

    const float* cp = cos_compact + (size_t)t * (size_t)ROT_PAIRS;
    const float* sp2 = sin_compact + (size_t)t * (size_t)ROT_PAIRS;
    float dot = 0.0f;
#pragma unroll
    for (int k = 0; k < 2; ++k) {
      const int i = lane + 32 * k;
      const float c = cp[i];
      const float s = sp2[i];
      const float za = z[k] * inv * kn[k];
      const float zb = z[k + 8] * inv * kn[k + 8];
      const float ka = za * c - zb * s;
      const float kb = zb * c + za * s;
      dot = fmaf(qv[k], ka, dot);
      dot = fmaf(qv[k + 8], kb, dot);
    }
#pragma unroll
    for (int k = 2; k < 8; ++k) {
      const float ka = z[k] * inv * kn[k];
      const float kb = z[k + 8] * inv * kn[k + 8];
      dot = fmaf(qv[k], ka, dot);
      dot = fmaf(qv[k + 8], kb, dot);
    }
    dot = g4_warp_sum(dot);
    const float new_m = fmaxf(mval, dot);
    const float corr = expf(mval - new_m);
    const float p = expf(dot - new_m);
    lval = lval * corr + p;
    mval = new_m;
#pragma unroll
    for (int k = 0; k < 16; ++k) {
      acc[k] = acc[k] * corr + p * (z[k] * inv);
    }
  }
  const size_t ps = (size_t)task * (size_t)n_splits + (size_t)split;
  g4_block_merge_store<HD>(acc, mval, lval, sm_o, sm_ml, partial_o + ps * HD,
                           partial_ml + ps * 2);
}

// 희소 행 Split-KV 부분합(텐서코어 플래시 디코딩). grid = (M*nk, n_splits), block = 8워프.
// 분할(가상 키열을 n_splits개 연속 청크, 정독과 같은 분할 식)의 키를 16개씩 재구성(역양자화·RMS·k_norm·p-RoPE → K, z·inv → V,
// 워프당 2키, 다음 16키는 MMA 단계와 겹쳐 선적재)해 SMEM에 f16으로 두고, S = Q·Kᵀ(질의 그룹 G헤드 × 16키, 워프가 512차원을
// 64씩 나눠 m16n8k16 부분합 → SMEM 합) → 행별 online softmax → O += P·V(워프가 출력 64차원 소유)로 누산한다. 키 재구성은 KV 헤드당 1회, 질의 헤드 공유.
// 부분합 배치는 gemma4_attn_dsparse_reduce_f32와 같다(task = m·nq + qh). 정독 행은 블록 균일 조기 리턴(dmix가 처리).
__device__ __forceinline__ void g4_hmma(float (&c)[4], unsigned a0, unsigned a1, unsigned a2, unsigned a3, unsigned b0,
                                        unsigned b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
               : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
               : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ unsigned g4_h2(float a, float b) {
  const __half2 h = __floats2half2_rn(a, b);
  return *reinterpret_cast<const unsigned*>(&h);
}

__device__ __forceinline__ void g4_ldm_x2t(unsigned& b0, unsigned& b1, const __half* p) {
  const unsigned a = (unsigned)__cvta_generic_to_shared(p);
  asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0,%1}, [%2];\n" : "=r"(b0), "=r"(b1) : "r"(a));
}

// 31B 정독은 절대 위치 16키 타일을 split에 순환 배정한다. 검증 묶음의 시작 위치가
// 달라도 각 행의 유효 타일과 누산 순서는 AR과 같다. 희소 경로는 행별 선택표를 유지한다.
template <int G, bool Dense = false, int HD = 512, int SNK = 16>
__device__ __forceinline__ void g4_hsparse(const float* __restrict__ q_f32, const uint8_t* __restrict__ kv_slot_base,
                                           const __nv_bfloat16* __restrict__ k_norm_bf16,
                                           const float* __restrict__ cos_compact, const float* __restrict__ sin_compact,
                                           float* __restrict__ partial_o, float* __restrict__ partial_ml,
                                           const int* __restrict__ positions, const int* __restrict__ tab, int nq, int nk,
                                           int n_splits, int64_t cell_bytes, int64_t meta_offset, float eps, int from,
                                           int sink_t, int k_t, int lw, int M = 1, int capacity = 0) {
  // Global에서 워프 w는 키 w와 w+8을 재구성한다. 질의 그룹 내 워프들은 D차원씩 나눈다.
  // 재구성 레인 L = 차원 쌍 (8L+j, 256+8L+j), j < 8(8바이트 벡터 적재 2회, p-RoPE 쌍이 같은 레인, 회전은 L < 8).
  constexpr int ROT_PAIRS = 64, NK = 16, KS = HD + 8, NW = HD / 64;  // 행 간격 패딩 = 뱅크 충돌 회피
  constexpr int SWA_CELL = SNK * 520, SWA_META = SNK * 512, SWA_VSC = SNK * 2;
  __shared__ __align__(16) __half ks[NK * KS];
  __shared__ __align__(16) __half vs[NK * KS];
  __shared__ float sp[NW][16][17];
  __shared__ __align__(16) float knw[HD];
  const int lane = threadIdx.x & 31, w = threadIdx.x >> 5, g = lane >> 2, tq = lane & 3;
  constexpr int Groups = Dense && HD == 512 ? 2 : 1;
  constexpr int Warps = NW / Groups, D = HD / Warps;
  const int group = w / Warps, tile = 16 * group, d0 = (w % Warps) * D;
  constexpr int Rows = Dense ? Groups * 16 / G : 1;
  const int m = (blockIdx.x / nk) * Rows, kvh = blockIdx.x - (blockIdx.x / nk) * nk, split = blockIdx.y;
  const int pos = positions[m];
  const int last = Dense ? positions[min(m + Rows, M) - 1] : pos;
  int v0, v1, step, s0 = 0, s1 = 0, loc = 0;
  const int* sel = nullptr;
  if constexpr (Dense) {
    const int first = HD == 256 ? max(0, pos + 1 - 1024) / NK : 0;
    v0 = (first + ((split - first) & (n_splits - 1))) * NK;
    v1 = last + 1;
    step = NK * n_splits;
  } else {
    if (!g4_dsparse(pos, from, sink_t, k_t, lw)) return;
    const int nv = g4_dnv(pos, from, sink_t, k_t, lw);
    int lo, chunk, n_active;
    g4_split_geom(nv - 1, 0, n_splits, &lo, &chunk, &n_active);
    if (split >= n_active) return;  // 블록 균일 가드(빈 분할)
    v0 = lo + split * chunk;
    v1 = min(v0 + chunk, nv);
    step = NK;
    s0 = sink_t * 32;
    s1 = s0 + g4_dnsel(pos, sink_t, k_t, lw) * 32;
    loc = g4_dl0(pos, lw) * 32 - s1;
    sel = tab + ((size_t)m * nk + kvh) * k_t;
  }
  if constexpr (HD == 512)
    for (int d = threadIdx.x; d < HD; d += NW * 32) knw[d] = g4_bf16_at(k_norm_bf16, d);
  auto task = [&](int h) { return (m + (tile + h) / G) * nq + kvh * G + h % G; };
  auto valid = [&](int h) { return Dense ? m + (tile + h) / G < M : h < G; };
  const int p0 = Dense ? positions[min(m + (tile + g) / G, M - 1)] : 0;
  const int p1 = Dense ? positions[min(m + (tile + g + 8) / G, M - 1)] : 0;
  // 질의 A 조각. 토큰별 G헤드를 연속 배치하고 없는 행은 기록하지 않는다.
  unsigned qa[D / 16][4];
  {
    const float* q0 = q_f32 + (size_t)(Dense ? (valid(g) ? task(g) : 0) : m * nq + kvh * G + g) * HD;
    const float* q1 = q_f32 + (size_t)(Dense ? (valid(g + 8) ? task(g + 8) : 0) : m * nq + kvh * G + g + 8) * HD;
    const bool r1 = valid(g + 8);
#pragma unroll
    for (int kk = 0; kk < D / 16; kk++) {
      const int k0 = d0 + 16 * kk + 2 * tq;
      const float2 x0 = *reinterpret_cast<const float2*>(q0 + k0), x2 = *reinterpret_cast<const float2*>(q0 + k0 + 8);
      qa[kk][0] = g4_h2(x0.x, x0.y);
      qa[kk][2] = g4_h2(x2.x, x2.y);
      if (r1) {
        const float2 y0 = *reinterpret_cast<const float2*>(q1 + k0), y2 = *reinterpret_cast<const float2*>(q1 + k0 + 8);
        qa[kk][1] = g4_h2(y0.x, y0.y);
        qa[kk][3] = g4_h2(y2.x, y2.y);
      } else {
        qa[kk][1] = qa[kk][3] = 0u;
      }
    }
  }
  float o[D / 8][4];
#pragma unroll
  for (int jn = 0; jn < D / 8; jn++) o[jn][0] = o[jn][1] = o[jn][2] = o[jn][3] = 0.f;
  float mr[2] = {G4_NEG_BIG, G4_NEG_BIG}, lr[2] = {0.f, 0.f};
  // 선적재 레지스터(키 2개: w, w+8): 원시 8바이트 2개(앞·뒤 절반), 블록 스케일 2개, 회전 레인(L < 8)의 cos/sin 8개씩.
  uint2 pra[2], prb[2];
  float psa[2], psb[2];
  // 8헤드 희소 경로는 2 CTA/SM을 유지하도록 cos 선적재를 공유 메모리에 둔다.
  __shared__ float4 cs_stage[!Dense && G == 8 ? 64 : 1][2][2];
  float4 pc_reg[2][2], ps4[2][2];
  auto pc = !Dense && G == 8 ? cs_stage[w * 8 + (lane & 7)] : pc_reg;
  auto fetch = [&](int b) {
#pragma unroll
    for (int i = 0; i < 2; i++) {
      const int v = b + w + 8 * i;
      if (v < v1) {  // 워프 균일
        const int t = v < s0 ? v : (v < s1 ? __ldg(sel + ((v - s0) >> 5)) * 32 + ((v - s0) & 31) : v + loc);
        const uint8_t* cell = kv_slot_base + (int64_t)t * cell_bytes;
        const uint8_t* raw = cell + kvh * HD;
        const __half* sc = reinterpret_cast<const __half*>(cell + meta_offset) + kvh * 4;
        pra[i] = *reinterpret_cast<const uint2*>(raw + 8 * lane);
        prb[i] = *reinterpret_cast<const uint2*>(raw + 256 + 8 * lane);
        psa[i] = __half2float(sc[lane >> 4]);
        psb[i] = __half2float(sc[2 + (lane >> 4)]);
        if (lane < 8) {
          const float4* cp = reinterpret_cast<const float4*>(cos_compact + (size_t)t * ROT_PAIRS + 8 * lane);
          const float4* sp4 = reinterpret_cast<const float4*>(sin_compact + (size_t)t * ROT_PAIRS + 8 * lane);
          pc[i][0] = cp[0];
          pc[i][1] = cp[1];
          ps4[i][0] = sp4[0];
          ps4[i][1] = sp4[1];
        }
      }
    }
  };
  if constexpr (HD == 512) fetch(v0);
  __syncthreads();  // knw
  for (int b = v0; b < v1; b += step) {
    const int nb = min(NK, v1 - b);
    if constexpr (HD == 256) {
      // 워프당 4키. K/V 8바이트 적재 후 16개 질의가 같은 반정밀도 타일을 읽는다.
#pragma unroll
      for (int i = 0; i < NK / NW; ++i) {
        const int j = w + i * NW;
        uint4 kh = {}, vh = {};
        if (j < nb) {
          const int row = (b + j) % capacity;
          const uint8_t* cell = kv_slot_base + row * SWA_CELL;
          const int d = kvh * HD + lane * 8;
          const __half* sc = reinterpret_cast<const __half*>(cell + SWA_META) + d / 128;
          auto unpack = [&](int offset, float scale) {
            const uint2 a = *reinterpret_cast<const uint2*>(cell + offset + d);
            unsigned pair[4];
#pragma unroll
            for (int e = 0; e < 4; ++e) {
              const unsigned u = (e < 2 ? a.x : a.y) >> (16 * (e & 1));
              pair[e] = g4_h2((float)(int8_t)u * scale, (float)(int8_t)(u >> 8) * scale);
            }
            return make_uint4(pair[0], pair[1], pair[2], pair[3]);
          };
          kh = unpack(0, __half2float(sc[0]));
          vh = unpack(SNK * HD, __half2float(sc[SWA_VSC]));
        }
        *reinterpret_cast<uint4*>(ks + j * KS + 8 * lane) = kh;
        *reinterpret_cast<uint4*>(vs + j * KS + 8 * lane) = vh;
      }
    } else {
#pragma unroll
      for (int i = 0; i < 2; i++) {  // 워프 균일: 선적재한 키 w + 8i 재구성(범위 밖은 영)
        const int jk = w + 8 * i;
        uint4 ka = make_uint4(0, 0, 0, 0), kb = ka, va4 = ka, vb4 = ka;
        if (jk < nb) {
          float za[8], zb[8], sq = 0.0f;
#pragma unroll
          for (int e = 0; e < 8; ++e) {
            const unsigned wa = e < 4 ? pra[i].x : pra[i].y, wb = e < 4 ? prb[i].x : prb[i].y;
            za[e] = (float)(int8_t)((wa >> (8 * (e & 3))) & 255u) * psa[i];
            zb[e] = (float)(int8_t)((wb >> (8 * (e & 3))) & 255u) * psb[i];
            sq = fmaf(za[e], za[e], sq);
            sq = fmaf(zb[e], zb[e], sq);
          }
          const float inv = rsqrtf(g4_warp_sum(sq) / (float)HD + eps);
          const float4* kn4 = reinterpret_cast<const float4*>(knw + 8 * lane);
          const float4* kn4b = reinterpret_cast<const float4*>(knw + 256 + 8 * lane);
          const float4 n0 = kn4[0], n1 = kn4[1], n2 = kn4b[0], n3 = kn4b[1];
          const float kna[8] = {n0.x, n0.y, n0.z, n0.w, n1.x, n1.y, n1.z, n1.w};
          const float knb[8] = {n2.x, n2.y, n2.z, n2.w, n3.x, n3.y, n3.z, n3.w};
          const float cc[8] = {pc[i][0].x, pc[i][0].y, pc[i][0].z, pc[i][0].w, pc[i][1].x, pc[i][1].y, pc[i][1].z, pc[i][1].w};
          const float ss[8] = {ps4[i][0].x, ps4[i][0].y, ps4[i][0].z, ps4[i][0].w,
                               ps4[i][1].x, ps4[i][1].y, ps4[i][1].z, ps4[i][1].w};
          unsigned kh[8], vh[8];
#pragma unroll
          for (int e = 0; e < 8; e += 2) {
            float k2[2][2], v2[2][2];
#pragma unroll
            for (int u = 0; u < 2; u++) {
              const float va = za[e + u] * inv, vb = zb[e + u] * inv;
              float a = va * kna[e + u], bb = vb * knb[e + u];
              if (lane < 8) {
                const float ra = a * cc[e + u] - bb * ss[e + u], rb = bb * cc[e + u] + a * ss[e + u];
                a = ra;
                bb = rb;
              }
              k2[0][u] = a;
              k2[1][u] = bb;
              v2[0][u] = va;
              v2[1][u] = vb;
            }
            kh[e / 2] = g4_h2(k2[0][0], k2[0][1]);
            kh[4 + e / 2] = g4_h2(k2[1][0], k2[1][1]);
            vh[e / 2] = g4_h2(v2[0][0], v2[0][1]);
            vh[4 + e / 2] = g4_h2(v2[1][0], v2[1][1]);
          }
          ka = make_uint4(kh[0], kh[1], kh[2], kh[3]);
          kb = make_uint4(kh[4], kh[5], kh[6], kh[7]);
          va4 = make_uint4(vh[0], vh[1], vh[2], vh[3]);
          vb4 = make_uint4(vh[4], vh[5], vh[6], vh[7]);
        }
        *reinterpret_cast<uint4*>(ks + jk * KS + 8 * lane) = ka;
        *reinterpret_cast<uint4*>(ks + jk * KS + 256 + 8 * lane) = kb;
        *reinterpret_cast<uint4*>(vs + jk * KS + 8 * lane) = va4;
        *reinterpret_cast<uint4*>(vs + jk * KS + 256 + 8 * lane) = vb4;
      }
      if (b + step < v1) fetch(b + step);  // 다음 16키 적재를 MMA 단계와 겹친다
    }
    __syncthreads();
    // S 부분합(이 워프 D차원) → SMEM.
    float sc2[2][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};
#pragma unroll
    for (int kk = 0; kk < D / 16; kk++) {
      const int k0 = d0 + 16 * kk + 2 * tq;
#pragma unroll
      for (int nt = 0; nt < 2; nt++) {
        const __half* kr = ks + (nt * 8 + g) * KS + k0;
        g4_hmma(sc2[nt], qa[kk][0], qa[kk][1], qa[kk][2], qa[kk][3], *reinterpret_cast<const unsigned*>(kr),
                *reinterpret_cast<const unsigned*>(kr + 8));
      }
    }
#pragma unroll
    for (int nt = 0; nt < 2; nt++) {
      sp[w][g][nt * 8 + 2 * tq] = sc2[nt][0];
      sp[w][g][nt * 8 + 2 * tq + 1] = sc2[nt][1];
      sp[w][g + 8][nt * 8 + 2 * tq] = sc2[nt][2];
      sp[w][g + 8][nt * 8 + 2 * tq + 1] = sc2[nt][3];
    }
    __syncthreads();
    // 행(g, g+8)별 online softmax: 스레드 키 = 2tq, 2tq+1, 2tq+8, 2tq+9(쿼드 4레인이 16키).
    unsigned pa[4];
#pragma unroll
    for (int r = 0; r < 2; r++) {
      const int row = g + 8 * r;
      float sv[4], mx = G4_NEG_BIG;
#pragma unroll
      for (int kk = 0; kk < 4; kk++) {
        const int key = 2 * tq + (kk & 1) + (kk >> 1) * 8;
        float x = 0.f;
#pragma unroll
        for (int ww = 0; ww < Warps; ww++) x += sp[group * Warps + ww][row][key];
        const int delta = (r ? p1 : p0) - (b + key);
        const bool ok = Dense ? delta >= 0 && (HD == 512 || delta < 1024) : key < nb;
        sv[kk] = ok ? x : G4_NEG_BIG;
        mx = fmaxf(mx, sv[kk]);
      }
      mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
      mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
      const float nm = fmaxf(mr[r], mx), corr = __expf(mr[r] - nm);
      float pv[4], sum = 0.f;
#pragma unroll
      for (int kk = 0; kk < 4; kk++) {
        pv[kk] = Dense && sv[kk] == G4_NEG_BIG ? 0.f : __expf(sv[kk] - nm);
        sum += pv[kk];
      }
      sum += __shfl_xor_sync(0xffffffffu, sum, 1);
      sum += __shfl_xor_sync(0xffffffffu, sum, 2);
      lr[r] = fmaf(lr[r], corr, sum);
      mr[r] = nm;
#pragma unroll
      for (int jn = 0; jn < D / 8; jn++) {
        o[jn][2 * r] *= corr;
        o[jn][2 * r + 1] *= corr;
      }
      pa[r] = g4_h2(pv[0], pv[1]);      // a0(r=0: 행 g) / a1(r=1: 행 g+8), 키 2tq, 2tq+1
      pa[2 + r] = g4_h2(pv[2], pv[3]);  // a2 / a3, 키 2tq+8, 2tq+9
    }
    // O(이 워프 D차원) += P·V. V(키 행 우선) B 조각은 ldmatrix.trans(행 = 키 lane&15).
#pragma unroll
    for (int jn = 0; jn < D / 8; jn++) {
      unsigned b0, b1;
      g4_ldm_x2t(b0, b1, vs + (lane & 15) * KS + d0 + 8 * jn);
      g4_hmma(o[jn], pa[0], pa[1], pa[2], pa[3], b0, b1);
    }
    __syncthreads();
  }
#pragma unroll
  for (int r = 0; r < 2; r++) {
    const int h = g + 8 * r;
    if (!valid(h)) continue;
    const size_t ps = (size_t)(Dense ? task(h) : m * nq + kvh * G + h) * n_splits + split;
#pragma unroll
    for (int jn = 0; jn < D / 8; jn++) {
      const int d = d0 + 8 * jn + 2 * tq;
      *reinterpret_cast<float2*>(partial_o + ps * HD + d) = make_float2(o[jn][2 * r], o[jn][2 * r + 1]);
    }
    if (w % Warps == 0 && tq == 0) {
      partial_ml[ps * 2] = mr[r];
      partial_ml[ps * 2 + 1] = lr[r];
    }
  }
}

#define G4_HSPARSE(G, MINB)                                                                                         \
  extern "C" __global__ void __launch_bounds__(256, MINB) gemma4_attn_global_hsparse_i8_g##G(                              \
      const float* q, const uint8_t* kv, const __nv_bfloat16* kn, const float* cs, const float* sn, float* po,        \
      float* pml, const int* positions, const int* tab, int nq, int nk, int n_splits, int64_t cell, int64_t meta,    \
      float eps, int from, int sink_t, int k_t, int lw) {                                                            \
    g4_hsparse<G>(q, kv, kn, cs, sn, po, pml, positions, tab, nq, nk, n_splits, cell, meta, eps, from, sink_t, k_t,  \
                  lw);                                                                                               \
  }

G4_HSPARSE(8, 2)

G4_HSPARSE(16, 1)

// 31B 전용. SWA는 8토큰 × 2헤드, Global은 4토큰 × 8헤드.
extern "C" __global__ void __launch_bounds__(128) gemma4_swa_tile16(
    const float* q, const uint8_t* kv, float* po, float* pml, const int* pos, int m, int capacity, int splits) {
  g4_hsparse<2, true, 256>(q, kv, nullptr, nullptr, nullptr, po, pml, pos, nullptr, 32, 16, splits,
                            8320, 8192, 0.f, 0, 0, 0, 0, m, capacity);
}

extern "C" __global__ void __launch_bounds__(256) gemma4_global_tile32(
    const float* q, const uint8_t* kv, const __nv_bfloat16* kn, const float* cs, const float* sn, float* po,
    float* pml, const int* pos, int m, int splits, int64_t cell, int64_t meta, float eps) {
  g4_hsparse<8, true>(q, kv, kn, cs, sn, po, pml, pos, nullptr, 32, 4, splits, cell, meta, eps, 0, 0, 0, 0, m);
}

// 12B 전용. SWA는 8토큰 × 2헤드(nq=16, nk=8, cell=4160, meta=4096),
// Global은 2토큰 × 16헤드(nq=16, nk=1, 그룹 16, KV 1회 재구성).
extern "C" __global__ void __launch_bounds__(128) gemma4_swa_tile16_12b(
    const float* q, const uint8_t* kv, float* po, float* pml, const int* pos, int m, int capacity, int splits) {
  g4_hsparse<2, true, 256, 8>(q, kv, nullptr, nullptr, nullptr, po, pml, pos, nullptr, 16, 8, splits,
                              4160, 4096, 0.f, 0, 0, 0, 0, m, capacity);
}

extern "C" __global__ void __launch_bounds__(256) gemma4_global_tile16_12b(
    const float* q, const uint8_t* kv, const __nv_bfloat16* kn, const float* cs, const float* sn, float* po,
    float* pml, const int* pos, int m, int splits, int64_t cell, int64_t meta, float eps) {
  g4_hsparse<16, true>(q, kv, kn, cs, sn, po, pml, pos, nullptr, 16, 1, splits, cell, meta, eps, 0, 0, 0, 0, m);
}

// 16행의 합집합. 분할 s는 절대 타일 s, s+32, ... 를 담당하고 16비트 행 마스크를 남긴다.
extern "C" __global__ void __launch_bounds__(256) gemma4_u16_list(
    const int* pos, const int* tab, unsigned* list, int M, int from, int sink, int kt, int lw) {
  __shared__ unsigned members[256], prefix[8];
  const int kvh = blockIdx.x, split = blockIdx.y, idx = threadIdx.x, t = 32 * idx + split;
  const int w = idx / 32, lane = idx % 32;
  unsigned mask = 0;
#pragma unroll
  for (int i = 0; i < 16; ++i) {
    const int q = pos[min(i, M - 1)];
    if (i < M && q >= from && t <= q / 32 && (t < sink || t >= g4_dl0(q, lw)))
      mask |= 1u << i;
  }
  members[idx] = mask;
  __syncthreads();
  for (int i = 0; i < M; ++i) {
    const int q = pos[i];
    if (q >= from && idx < g4_dnsel(q, sink, kt, lw)) {
      const int key = tab[(i * 4 + kvh) * kt + idx];
      if ((key & 31) == split) atomicOr(&members[key >> 5], 1u << i);
    }
  }
  __syncthreads();
  mask = members[idx];
  const unsigned live = __ballot_sync(0xffffffffu, mask != 0);
  if (!lane) prefix[w] = __popc(live);
  __syncthreads();
  int off = __popc(live & ((1u << lane) - 1)), total = 0;
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    total += prefix[i];
    if (i < w) off += prefix[i];
  }
  unsigned* result = list + (kvh * 32 + split) * 257;
  if (!idx) result[0] = total;
  if (mask) result[off + 1] = t | (mask << 16);
}

// 16행의 128개 질의 헤드가 키 재구성 1회를 공유한다. [타일,16키 절반,2행,레인,8점수].
// NW=4는 M<=8 전용(128스레드, 레지스터·공유 절반으로 2 CTA/SM), NW=8은 256스레드 16행.
template <int NW>
__device__ __forceinline__ void g4_u16_qk(const float* q, const uint8_t* kv, const __nv_bfloat16* kn, const float* cs,
                                          const float* sn, const int* pos, const unsigned* list, float* scores,
                                          float* invs, int M, float eps) {
  constexpr int KS = 520;
  __shared__ __align__(16) __half ks[16 * KS];
  __shared__ float knw[512];
  const int kvh = blockIdx.x, split = blockIdx.y, lane = threadIdx.x % 32, w = threadIdx.x / 32;
  const int g = lane >> 2, tq = lane & 3;
  const int last = pos[M - 1];
  list += (kvh * 32 + split) * 257;
  const int n = list[0];
  if (blockIdx.z >= n) return;  // 블록 균일: 그리드 z=4 중 담당 타일이 없는 블록은 초기화 전에 종료
  for (int d = threadIdx.x; d < 512; d += NW * 32) knw[d] = g4_bf16_at(kn, d);
  struct __align__(16) Row { uint2 raw[64]; float cos[64], sin[64]; __half scales[8]; };
  __shared__ Row next[16];
  auto load = [&](int index, int half) {
    const int first = (list[index + 1] & 65535) * 32 + half * 16;
#pragma unroll
    for (int i = w; i < 16; i += NW) {
      const int t = min(first + i, last);
      const uint8_t* cell = kv + (size_t)t * 2080;
      g4_cp_async16_cg(next[i].raw + lane * 2, cell + kvh * 512 + lane * 16);
      if (lane < 16) g4_cp_async16_cg(next[i].cos + 4*lane, cs + t*64 + 4*lane);
      else g4_cp_async16_cg(next[i].sin + 4*(lane-16), sn + t*64 + 4*(lane-16));
      if (!lane) g4_cp_async16_cg(next[i].scales, cell + 2048 + (kvh / 2) * 16);
    }
    g4_cp_commit();
  };
  load(blockIdx.z, 0);
  unsigned qa[32][4];
#pragma unroll
  for (int k = 0; k < 32; ++k) {
#pragma unroll
    for (int r = 0; r < 2; ++r) {
      if (2 * w + r < M) {  // M 초과 행은 list 마스크 비트가 없어 HMMA가 쓰지 않는다.
        const float* qp = q + ((2 * w + r) * 32 + kvh * 8 + g) * 512 + k * 16 + tq * 2;
        const float2 a = *reinterpret_cast<const float2*>(qp);
        const float2 b = *reinterpret_cast<const float2*>(qp + 8);
        qa[k][r] = g4_h2(a.x, a.y);
        qa[k][r + 2] = g4_h2(b.x, b.y);
      } else {
        qa[k][r] = qa[k][r + 2] = 0u;
      }
    }
  }
  __syncthreads();
  for (int idx = blockIdx.z; idx < n; idx += gridDim.z) {
    const unsigned info = list[idx + 1];
    const int tile = info & 65535, base = tile * 32;
    const bool use = (info >> (16 + w * 2)) & 3;
#pragma unroll 1
    for (int h = 0; h < 2; ++h) {
      g4_cp_wait<0>();
      __syncthreads();
#pragma unroll
      for (int i = 0; i < 16 / NW; ++i) {
        const int j = w + NW * i, t = base + h * 16 + j;
        const __half* sc = next[j].scales + (kvh & 1) * 4;
        const uint2 a = next[j].raw[lane], b = next[j].raw[32 + lane];
        const float sa = __half2float(sc[lane / 16]), sb = __half2float(sc[2 + lane / 16]);
        const float* cp = next[j].cos + lane * 8;
        const float* sp = next[j].sin + lane * 8;
        float4 ca={}, cb={}, sta={}, stb={};
        if (lane < 8) {
          ca = *reinterpret_cast<const float4*>(cp);
          cb = *reinterpret_cast<const float4*>(cp + 4);
          sta = *reinterpret_cast<const float4*>(sp);
          stb = *reinterpret_cast<const float4*>(sp + 4);
        }
        const float c0[8] = {ca.x,ca.y,ca.z,ca.w,cb.x,cb.y,cb.z,cb.w};
        const float s0[8] = {sta.x,sta.y,sta.z,sta.w,stb.x,stb.y,stb.z,stb.w};
        float za[8], zb[8], sq = 0.f;
#pragma unroll
        for (int e = 0; e < 8; ++e) {
          za[e] = (float)(int8_t)((e < 4 ? a.x : a.y) >> (8 * (e & 3))) * sa;
          zb[e] = (float)(int8_t)((e < 4 ? b.x : b.y) >> (8 * (e & 3))) * sb;
          sq = fmaf(za[e], za[e], sq);
          sq = fmaf(zb[e], zb[e], sq);
        }
        const float inv = rsqrtf(g4_warp_sum(sq) / 512.f + eps);
        if (!lane) invs[t * 4 + kvh] = inv;
        unsigned ha[4], hb[4];
#pragma unroll
        for (int e = 0; e < 8; e += 2) {
          float x[2], y[2];
#pragma unroll
          for (int l = 0; l < 2; ++l) {
            const float ka = za[e + l] * inv * knw[lane * 8 + e + l];
            const float kb = zb[e + l] * inv * knw[256 + lane * 8 + e + l];
            x[l] = lane < 8 ? ka * c0[e + l] - kb * s0[e + l] : ka;
            y[l] = lane < 8 ? kb * c0[e + l] + ka * s0[e + l] : kb;
          }
          ha[e/2] = g4_h2(x[0], x[1]);
          hb[e/2] = g4_h2(y[0], y[1]);
        }
        *reinterpret_cast<uint4*>(ks + j * KS + lane * 8) = make_uint4(ha[0],ha[1],ha[2],ha[3]);
        *reinterpret_cast<uint4*>(ks + j * KS + 256 + lane * 8) = make_uint4(hb[0],hb[1],hb[2],hb[3]);
      }
      __syncthreads();
      if (h == 0) load(idx, 1);
      else if (idx + gridDim.z < n) load(idx + gridDim.z, 0);
      if (use) {
        float sc[2][4] = {};
#pragma unroll
        for (int k = 0; k < 32; ++k) {
          const unsigned ptr = (unsigned)__cvta_generic_to_shared(ks + (lane & 15) * KS + 16*k + (lane/16)*8);
          unsigned a, b, c, d;
          asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];" :
                       "=r"(a), "=r"(b), "=r"(c), "=r"(d) : "r"(ptr));
          g4_hmma(sc[0], qa[k][0], qa[k][1], qa[k][2], qa[k][3], a, c);
          g4_hmma(sc[1], qa[k][0], qa[k][1], qa[k][2], qa[k][3], b, d);
        }
        float4* dst = reinterpret_cast<float4*>(scores) + (((tile * 4 + kvh) * 2 + h) * 8 + w) * 64 + lane;
#pragma unroll
        for (int nt = 0; nt < 2; ++nt)
          dst[nt * 32] = make_float4(sc[nt][0], sc[nt][1], sc[nt][2], sc[nt][3]);
      }
    }
  }
}

extern "C" __global__ void __launch_bounds__(256) gemma4_u16_qk(
    const float* q, const uint8_t* kv, const __nv_bfloat16* kn, const float* cs, const float* sn,
    const int* pos, const unsigned* list, float* scores, float* invs, int M, float eps) {
  g4_u16_qk<8>(q, kv, kn, cs, sn, pos, list, scores, invs, M, eps);
}

// M<=8: 128스레드 4워프·행 8개, 레지스터·공유 절반으로 2 CTA/SM.
extern "C" __global__ void __launch_bounds__(128, 2) gemma4_u16_qk_w4(
    const float* q, const uint8_t* kv, const __nv_bfloat16* kn, const float* cs, const float* sn,
    const int* pos, const unsigned* list, float* scores, float* invs, int M, float eps) {
  g4_u16_qk<4>(q, kv, kn, cs, sn, pos, list, scores, invs, M, eps);
}

// 출력 차원 128개씩 나눠 16행 PV를 병렬 계산한다. V 블록 128B는 한 번만 읽는다.
extern "C" __global__ void __launch_bounds__(256) gemma4_u16_pv(
    const uint8_t* kv, const int* pos, const unsigned* list, const float* scores,
    const float* invs, float* po, float* pml, int M, int from) {
  constexpr int VS = 136;
  __shared__ __align__(16) __half vs[32 * VS];
  const int kvh = blockIdx.x, split = blockIdx.y, z = blockIdx.z;
  const int lane = threadIdx.x % 32, w = threadIdx.x / 32, g = lane >> 2, tq = lane & 3;
  const int last = pos[M - 1];
  list += (kvh * 32 + split) * 257;
  const int n = list[0];
  const int p0 = pos[min(2 * w, M - 1)], p1 = pos[min(2 * w + 1, M - 1)];
  __shared__ uint4 raw_tile[256], scale_tile[32];
  __shared__ float inv_tile[32];
  const int j = threadIdx.x / 8, d = (lane & 7) * 16;
  auto load = [&](int idx) {
    const int t = 32 * (list[idx + 1] & 65535) + j;
    const uint8_t* cell = kv + (size_t)min(t, last) * 2080;
    g4_cp_async16_cg(raw_tile + threadIdx.x, cell + kvh * 512 + z * 128 + d);
    if ((lane & 7) == 0) {
      g4_cp_async16_cg(scale_tile + j, cell + 2048 + (kvh / 2) * 16);
      const unsigned ptr = (unsigned)__cvta_generic_to_shared(inv_tile + j);
      asm volatile("cp.async.ca.shared.global [%0], [%1], 4;" :: "r"(ptr), "l"(invs + t * 4 + kvh));
    }
    g4_cp_commit();
  };
  if (n) load(0);
  float o[16][4] = {}, mr[2] = {G4_NEG_BIG, G4_NEG_BIG}, lr[2] = {};
  for (int idx = 0; idx < n; ++idx) {
    const unsigned info = list[idx + 1];
    const int tile = info & 65535, base = tile * 32;
    const int use = (info >> (16 + w * 2)) & 3;
    {
      const float4* src = reinterpret_cast<const float4*>(scores) + ((tile * 4 + kvh) * 16 + w) * 64 + lane;
      unsigned pa[8];
      if (use) {
        const float4 a = src[0], b = src[32], c = src[512], d1 = src[544];
#pragma unroll
        for (int r = 0; r < 2; ++r) {
          const bool valid = use & (1 << r);
          const int lim = (r ? p1 : p0) - base;
          float sv[8] = {r ? a.z : a.x, r ? a.w : a.y, r ? b.z : b.x, r ? b.w : b.y,
                         r ? c.z : c.x, r ? c.w : c.y, r ? d1.z : d1.x, r ? d1.w : d1.y};
          float mx = G4_NEG_BIG;
#pragma unroll
          for (int k = 0; k < 8; ++k) {
            if (!valid || 2*tq + (k & 1) + (k >> 1)*8 > lim) sv[k] = G4_NEG_BIG;
            mx = fmaxf(mx, sv[k]);
          }
          mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
          mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
          const float nm = fmaxf(mr[r], mx), corr = __expf(mr[r] - nm);
          float sum = 0.f;
#pragma unroll
          for (int k = 0; k < 8; ++k) {
            sv[k] = sv[k] == G4_NEG_BIG ? 0.f : __expf(sv[k] - nm);
            sum += sv[k];
          }
          sum += __shfl_xor_sync(0xffffffffu, sum, 1);
          sum += __shfl_xor_sync(0xffffffffu, sum, 2);
          lr[r] = fmaf(lr[r], corr, sum);
          mr[r] = nm;
#pragma unroll
          for (int k = 0; k < 16; ++k) {
            o[k][2*r] *= corr;
            o[k][2*r+1] *= corr;
          }
          pa[r] = g4_h2(sv[0], sv[1]);
          pa[2+r] = g4_h2(sv[2], sv[3]);
          pa[4+r] = g4_h2(sv[4], sv[5]);
          pa[6+r] = g4_h2(sv[6], sv[7]);
        }
      }
      g4_cp_wait<0>();
      __syncthreads();
      const uint4 raw = raw_tile[threadIdx.x];
      const float sc = __half2float(reinterpret_cast<const __half*>(scale_tile + j)[(kvh & 1) * 4 + z]);
      const float inv = inv_tile[j];
      unsigned v[8];
#pragma unroll
      for (int e = 0; e < 8; ++e) {
        const unsigned u = (e < 2 ? raw.x : e < 4 ? raw.y : e < 6 ? raw.z : raw.w) >> (16 * (e & 1));
        v[e] = g4_h2((float)(int8_t)u * sc * inv, (float)(int8_t)(u >> 8) * sc * inv);
      }
      *reinterpret_cast<uint4*>(vs + j * VS + d) = make_uint4(v[0],v[1],v[2],v[3]);
      *reinterpret_cast<uint4*>(vs + j * VS + d + 8) = make_uint4(v[4],v[5],v[6],v[7]);
      __syncthreads();
      if (idx + 1 < n) load(idx + 1);
      if (use) {
#pragma unroll
        for (int k = 0; k < 16; ++k) {
          unsigned b0, b1;
          g4_ldm_x2t(b0, b1, vs + (lane & 15) * VS + 8 * k);
          g4_hmma(o[k], pa[0], pa[1], pa[2], pa[3], b0, b1);
          g4_ldm_x2t(b0, b1, vs + ((lane & 15) + 16) * VS + 8 * k);
          g4_hmma(o[k], pa[4], pa[5], pa[6], pa[7], b0, b1);
        }
      }
    }
  }
#pragma unroll
  for (int r = 0; r < 2; ++r) {
    const int m = 2*w+r;
    if (m >= M || (r ? p1 : p0) < from) continue;
    const int slot = (m * 32 + kvh * 8 + g) * 32 + split;
#pragma unroll
    for (int k = 0; k < 16; ++k)
      *reinterpret_cast<float2*>(po + slot * 512 + 128*z + k*8 + 2*tq) = make_float2(o[k][2*r], o[k][2*r+1]);
    if (!z && !tq) {
      pml[slot*2] = mr[r];
      pml[slot*2+1] = lr[r];
    }
  }
}

// Split-KV 축약(gemma4_attn_splitkv_reduce_f32와 같은 식, 키열 길이만 가상 키열 길이).
extern "C" __global__ void __launch_bounds__(128)
gemma4_attn_dsparse_reduce_f32(const float* __restrict__ partial_o,
                               const float* __restrict__ partial_ml,
                               float* __restrict__ out_f32,
                               const int* __restrict__ positions, int M, int n_q,
                               int head_dim, int n_splits, int from, int sink_t, int k_t, int lw, int tiled) {
  __shared__ float sw[G4_ATTN_MAX_SPLITS];
  __shared__ float s_inv_l;
  const int task = blockIdx.x;
  if (task >= M * n_q) return;  // 블록 균일 가드
  const int m = task / n_q;
  const int nv = g4_dnv(positions[m], from, sink_t, k_t, lw);
  int lo, chunk, n_active;
  g4_split_geom(nv - 1, 0, n_splits, &lo, &chunk, &n_active);
  // 31B 정독과 합집합은 빈 분할에도 (G4_NEG_BIG, 0, 0)을 쓴다. 기존 희소 경로는 연속 분할이다.
  if (tiled == 2 || (tiled && positions[m] < from)) n_active = n_splits;
  const size_t base = (size_t)task * (size_t)n_splits;
  if (threadIdx.x < 32) {  // 워프 0 균일
    const int s = (int)threadIdx.x;
    const bool on = s < n_active;
    const float ms = on ? partial_ml[(base + s) * 2] : G4_NEG_BIG;
    const float ls = on ? partial_ml[(base + s) * 2 + 1] : 0.0f;
    const float gm = g4_warp_max(ms);
    const float w = on ? expf(ms - gm) : 0.0f;
    const float gl = g4_warp_sum(ls * w);
    sw[s] = w;
    if (s == 0) s_inv_l = 1.0f / gl;
  }
  __syncthreads();
  const float inv_l = s_inv_l;
  for (int d = 2 * (int)threadIdx.x; d < head_dim; d += 256) {
    float2 o = {};
#pragma unroll 4
    for (int s = 0; s < n_active; ++s) {
      const float2 v = *reinterpret_cast<const float2*>(partial_o + (base + s) * head_dim + d);
      o.x = fmaf(v.x, sw[s], o.x);
      o.y = fmaf(v.y, sw[s], o.y);
    }
    *reinterpret_cast<float2*>(out_f32 + (size_t)task * head_dim + d) = make_float2(o.x * inv_l, o.y * inv_l);
  }
}
