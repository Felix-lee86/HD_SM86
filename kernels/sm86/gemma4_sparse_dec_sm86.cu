// Gemma 4 sm_86 커널 모듈 `gemma4_sparse_dec_sm86` — 장문 희소 디코드·검증 Global 어텐션: z∪max 타일 선택·GQA 공유 재구성 텐서코어(HD-DEC-LONG).
// gemma4_sm86.cu 를 기능별로 분할한 파일(커널 본문·__launch_bounds__ 불변). 공용 정의는 gemma4_common.cuh.
// 호스트는 `Gemma4Kernels::load()`가 gemma4_*_sm86 cubin 전체를 로드하고 커널 이름으로 자동 라우팅한다.

#include "gemma4_common.cuh"

// ═════════════════════════════ HD-DEC-LONG: 장문 디코드·검증 희소 전역 어텐션 ═════════════════════════════
// 디코드(AR M=1)·검증(M=2..8)의 Global(D=512) 어텐션은 키마다 정규화·회전·내적을 질의 헤드별로 다시 하는 연산
// 바운드라 위치에 선형으로 느려진다(31B 검증 4K 39 ms → 256K 539 ms). 장문 행은 키를 고정 예산만 읽는다.
// 규칙은 행(위치 p)별로 독립이라 AR과 검증이 같은 위치에서 같은 키 집합·같은 산술을 쓴다(AR == Spec 비트 동일).
// - 국소 시작 타일 L0(p) = max(0, p+1-lw)/32, 후보 타일 [sink_t, L0). p >= from이면 희소 행(호스트가 from을 후보 >= 1로 보정).
// - 희소 가상 키열 = 싱크 [0, 32·sink_t) ++ 선택 nsel = min(후보, k_t)타일(위치 오름차순, 후보 <= k_t면 전부) ++ 국소 [32·L0, p].
// - 선택(KV 헤드별): 32키 타일 요약 [중앙 | alpha·반경](gemma4_tile_sum_512, 영속 버퍼)과 그룹 질의 [q | |q|]의 INT8 점수로
//   z-점수 상위 절반 ∪ 최댓값 정규화 상위(gemma4_dtopk_g, 그룹 전 헤드가 같은 키를 읽는다).
// - 희소 행 어텐션은 키 재구성(역양자화·RMS·k_norm·p-RoPE)을 KV 헤드당 1회만 하고 그룹 질의 헤드가 SMEM에서 공유하며
//   Q·Kᵀ·P·V는 텐서코어(m16n8k16 f16, f32 누산)로 계산한다.
// - 정독 행(희소 조건 밖)은 gemma4_attn_global_dmix_i8 = 기존 정독 커널과 같은 코드(희소 행만 건너뜀)라 비트 동일하다.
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
  const int kvh = blockIdx.y, G = nq / nk, P = M * G;
  const int tb = sink_t + (blockIdx.x * 4 + w) * 16;
  if (tb >= g4_dl0(positions[M - 1], lw)) return;  // 워프 균일 가드(모든 행의 후보 밖, 블록 동기화 없음)
  int aoff[MB][2];
#pragma unroll
  for (int mb = 0; mb < MB; mb++) {
#pragma unroll
    for (int h = 0; h < 2; h++) {
      const int p = min(mb * 16 + g + 8 * h, P - 1);  // 범위 밖 쌍은 마지막 쌍(출력 버림)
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
      const int p = mb * 16 + g + (i >> 1) * 8;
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
  // 질의 헤드별 후보 최댓값·합·제곱합(헤드마다 원소 적재를 독립 발행).
#pragma unroll 2
  for (int g = 0; g < G; g++) {
    float mx = G4_NEG_BIG, a1 = 0.f, a2 = 0.f;
#pragma unroll
    for (int i = 0; i < G4_DTOPK_PER; i++)
      if (i < cnt) {
        const float x = s0[(size_t)g * ldt + lo + i];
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
    const float* sg = s0 + (size_t)g * ldt + lo;
    const float mxg = gmx[0][g], mug = gs1[0][g], ig = gs2[0][g];
#pragma unroll
    for (int i = 0; i < G4_DTOPK_PER; i++) {
      if (i < cnt) {
        const float x = sg[i];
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

template <int G>
__device__ __forceinline__ void g4_hsparse(const float* __restrict__ q_f32, const uint8_t* __restrict__ kv_slot_base,
                                           const __nv_bfloat16* __restrict__ k_norm_bf16,
                                           const float* __restrict__ cos_compact, const float* __restrict__ sin_compact,
                                           float* __restrict__ partial_o, float* __restrict__ partial_ml,
                                           const int* __restrict__ positions, const int* __restrict__ tab, int nq, int nk,
                                           int n_splits, int64_t cell_bytes, int64_t meta_offset, float eps, int from,
                                           int sink_t, int k_t, int lw) {
  // 8워프: 워프 w = 키 재구성 w·w+8, S 부분합 차원 [64w, 64w+64), 출력 차원 [64w, 64w+64).
  // 재구성 레인 L = 차원 쌍 (8L+j, 256+8L+j), j < 8(8바이트 벡터 적재 2회, p-RoPE 쌍이 같은 레인, 회전은 L < 8).
  constexpr int HD = 512, ROT_PAIRS = 64, NK = 16, KS = 520, NW = 8;  // 행 간격 패딩 = 뱅크 충돌 회피
  __shared__ __align__(16) __half ks[NK * KS];
  __shared__ __align__(16) __half vs[NK * KS];
  __shared__ float sp[NW][16][17];
  __shared__ __align__(16) float knw[HD];
  const int lane = threadIdx.x & 31, w = threadIdx.x >> 5, g = lane >> 2, tq = lane & 3;
  const int m = blockIdx.x / nk, kvh = blockIdx.x - m * nk, split = blockIdx.y;
  const int pos = positions[m];
  if (!g4_dsparse(pos, from, sink_t, k_t, lw)) return;  // 블록 균일 가드(정독 행)
  const int nv = g4_dnv(pos, from, sink_t, k_t, lw);
  int lo, chunk, n_active;
  g4_split_geom(nv - 1, 0, n_splits, &lo, &chunk, &n_active);
  if (split >= n_active) return;  // 블록 균일 가드(빈 분할)
  const int v0 = lo + split * chunk, v1 = min(v0 + chunk, nv);
  const int s0 = sink_t * 32, s1 = s0 + g4_dnsel(pos, sink_t, k_t, lw) * 32, loc = g4_dl0(pos, lw) * 32 - s1;
  const int* sel = tab + ((size_t)m * nk + kvh) * k_t;
  for (int d = threadIdx.x; d < HD; d += NW * 32) knw[d] = g4_bf16_at(k_norm_bf16, d);
  // 질의 A 조각(이 워프의 차원 [64w, 64w+64), k 단계 4개). 행 = 그룹 헤드(G=8이면 8..15 영).
  unsigned qa[4][4];
  {
    const float* q0 = q_f32 + ((size_t)m * nq + kvh * G + g) * HD;
    const float* q1 = q_f32 + ((size_t)m * nq + kvh * G + g + 8) * HD;
    const bool r1 = g + 8 < G;
#pragma unroll
    for (int kk = 0; kk < 4; kk++) {
      const int k0 = 64 * w + 16 * kk + 2 * tq;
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
  float o[8][4];
#pragma unroll
  for (int jn = 0; jn < 8; jn++) o[jn][0] = o[jn][1] = o[jn][2] = o[jn][3] = 0.f;
  float mr[2] = {G4_NEG_BIG, G4_NEG_BIG}, lr[2] = {0.f, 0.f};
  // 선적재 레지스터(키 2개: w, w+8): 원시 8바이트 2개(앞·뒤 절반), 블록 스케일 2개, 회전 레인(L < 8)의 cos/sin 8개씩.
  uint2 pra[2], prb[2];
  float psa[2], psb[2];
  float4 pc[2][2], ps4[2][2];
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
  fetch(v0);
  __syncthreads();  // knw
  for (int b = v0; b < v1; b += NK) {
    const int nb = min(NK, v1 - b);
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
    if (b + NK < v1) fetch(b + NK);  // 다음 16키 적재를 MMA 단계와 겹친다
    __syncthreads();
    // S 부분합(이 워프 64차원) → SMEM.
    float sc2[2][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};
#pragma unroll
    for (int kk = 0; kk < 4; kk++) {
      const int k0 = 64 * w + 16 * kk + 2 * tq;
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
        for (int ww = 0; ww < NW; ww++) x += sp[ww][row][key];
        sv[kk] = key < nb ? x : G4_NEG_BIG;
        mx = fmaxf(mx, sv[kk]);
      }
      mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
      mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
      const float nm = fmaxf(mr[r], mx), corr = __expf(mr[r] - nm);
      float pv[4], sum = 0.f;
#pragma unroll
      for (int kk = 0; kk < 4; kk++) {
        pv[kk] = __expf(sv[kk] - nm);
        sum += pv[kk];
      }
      sum += __shfl_xor_sync(0xffffffffu, sum, 1);
      sum += __shfl_xor_sync(0xffffffffu, sum, 2);
      lr[r] = fmaf(lr[r], corr, sum);
      mr[r] = nm;
#pragma unroll
      for (int jn = 0; jn < 8; jn++) {
        o[jn][2 * r] *= corr;
        o[jn][2 * r + 1] *= corr;
      }
      pa[r] = g4_h2(pv[0], pv[1]);      // a0(r=0: 행 g) / a1(r=1: 행 g+8), 키 2tq, 2tq+1
      pa[2 + r] = g4_h2(pv[2], pv[3]);  // a2 / a3, 키 2tq+8, 2tq+9
    }
    // O(이 워프 64차원) += P·V. V(키 행 우선) B 조각은 ldmatrix.trans(행 = 키 lane&15).
#pragma unroll
    for (int jn = 0; jn < 8; jn++) {
      unsigned b0, b1;
      g4_ldm_x2t(b0, b1, vs + (lane & 15) * KS + 64 * w + 8 * jn);
      g4_hmma(o[jn], pa[0], pa[1], pa[2], pa[3], b0, b1);
    }
    __syncthreads();
  }
#pragma unroll
  for (int r = 0; r < 2; r++) {
    const int h = g + 8 * r;
    if (h >= G) continue;
    const size_t ps = (size_t)(m * nq + kvh * G + h) * n_splits + split;
#pragma unroll
    for (int jn = 0; jn < 8; jn++) {
      const int d = 64 * w + 8 * jn + 2 * tq;
      *reinterpret_cast<float2*>(partial_o + ps * HD + d) = make_float2(o[jn][2 * r], o[jn][2 * r + 1]);
    }
    if (w == 0 && tq == 0) {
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

// Split-KV 축약(gemma4_attn_splitkv_reduce_f32와 같은 식, 키열 길이만 가상 키열 길이).
extern "C" __global__ void __launch_bounds__(128)
gemma4_attn_dsparse_reduce_f32(const float* __restrict__ partial_o,
                               const float* __restrict__ partial_ml,
                               float* __restrict__ out_f32,
                               const int* __restrict__ positions, int M, int n_q,
                               int head_dim, int n_splits, int from, int sink_t, int k_t, int lw) {
  __shared__ float sw[G4_ATTN_MAX_SPLITS];
  __shared__ float s_inv_l;
  const int task = blockIdx.x;
  if (task >= M * n_q) return;  // 블록 균일 가드
  const int m = task / n_q;
  const int nv = g4_dnv(positions[m], from, sink_t, k_t, lw);
  int lo, chunk, n_active;
  g4_split_geom(nv - 1, 0, n_splits, &lo, &chunk, &n_active);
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
  for (int d = (int)threadIdx.x; d < head_dim; d += 128) {
    float o = 0.0f;
    for (int s = 0; s < n_active; ++s) {
      o = fmaf(partial_o[(base + s) * (size_t)head_dim + d], sw[s], o);
    }
    out_f32[(size_t)task * (size_t)head_dim + (size_t)d] = o * inv_l;
  }
}
