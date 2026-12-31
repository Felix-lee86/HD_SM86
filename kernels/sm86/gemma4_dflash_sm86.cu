// Gemma 4 sm_86 커널 모듈 `gemma4_dflash_sm86` — DFlash2 드래프터 g4df_* + 하이브리드 SVD 헤드(gemma4_svd_*).
// gemma4_sm86.cu 를 기능별로 분할한 파일(커널 본문·__launch_bounds__ 불변). 공용 정의는 gemma4_common.cuh.
// 호스트는 `Gemma4Kernels::load()`가 gemma4_*_sm86 cubin 전체를 로드하고 커널 이름으로 자동 라우팅한다.

#include "gemma4_common.cuh"

// ═════════════════════════════ HD-P3-D: Gemma-4 DFlash2 드래프터 ═════════════════════════════
#define G4DF_NINF __int_as_float(0xff800000)

// 드래프터 선형은 FITQ 2.0 fq4(rot_in=128)로 공용 `fitq2_sm86`(RHT+A8 → mma_m16_fused)가 실행한다. 이 절의
// 커널은 선형 사이의 f32 원소·norm·RoPE·어텐션만 맡는다. 드래프트는 타깃 Verify가 전부 검증하므로 출력 무손실과
// 무관하고 수락률만 좌우한다(드래프터 내부 누산 순서는 타깃 AR과 독립).

// ── 행별 RMSNorm(가중치 그대로 곱함) → xn f32 ──
// o != nullptr이면 먼저 h[t] += a를 반영해 h를 갱신한다. a = dyn != nullptr이면 finish 2탭 conv(o, dyn, base)
// (호출부가 finish 오프셋 dyn + 2·groups, base + 2H로 넘긴다), 아니면 o 그대로(conv 없는 z-lab DFlash).
// grid = rows, block = 256, 동적 smem = H·4 B.
extern "C" __global__ void __launch_bounds__(256)
g4df_res_rms(float* __restrict__ h, const float* __restrict__ o, const float* __restrict__ dyn, int ld_dyn,
             const __nv_bfloat16* __restrict__ base, const __nv_bfloat16* __restrict__ w,
             float* __restrict__ xn, int H, int group, float eps) {
  extern __shared__ float g4df_hrow[];
  __shared__ float red[8];
  const int t = blockIdx.x, tid = threadIdx.x;
  float* hr = h + (size_t)t * H;
  float ss = 0.f;
  for (int c = tid; c < H; c += 256) {
    float v = hr[c];
    if (o != nullptr) {
      float a = o[(size_t)t * H + c];
      if (dyn != nullptr) {
        const float* dr = dyn + (size_t)t * ld_dyn;
        const int g = c / group, groups = H / group;
        a = (__bfloat162float(base[c]) + dr[g]) * a;
        if (t > 0) a += (__bfloat162float(base[H + c]) + dr[groups + g]) * o[(size_t)(t - 1) * H + c];
      }
      v += a;
      hr[c] = v;
    }
    g4df_hrow[c] = v;
    ss = fmaf(v, v, ss);
  }
  ss = g4_block_sum<256>(ss, red);
  const float inv = rsqrtf(ss / (float)H + eps);
  for (int c = tid; c < H; c += 256) xn[(size_t)t * H + c] = g4df_hrow[c] * inv * __bfloat162float(w[c]);
}

// ── prepare 2탭 conv(x, dyn, base) → f32. grid = (ceil(H/256), rows), block = 256 ──
extern "C" __global__ void __launch_bounds__(256)
g4df_conv(const float* __restrict__ x, const float* __restrict__ dyn, int ld_dyn,
          const __nv_bfloat16* __restrict__ base, float* __restrict__ out, int H, int group) {
  const int t = blockIdx.y, c = blockIdx.x * 256 + threadIdx.x;
  if (c >= H) return;
  const int groups = H / group, g = c / group;
  const float* dr = dyn + (size_t)t * ld_dyn;
  const float* xr = x + (size_t)t * H;
  float a = (__bfloat162float(base[c]) + dr[g]) * xr[c];
  if (t > 0) a += (__bfloat162float(base[H + c]) + dr[groups + g]) * xr[c - H];
  out[(size_t)t * H + c] = a;
}

// ── act(gate)·up → f32(gate 자리에 덮어씀). act 0 = SiLU, 1 = GELU(tanh). grid = (ceil(n/256)) ──
extern "C" __global__ void __launch_bounds__(256)
g4df_act(float* __restrict__ g, const float* __restrict__ u, int n, int act) {
  const int i = blockIdx.x * 256 + threadIdx.x;
  if (i >= n) return;
  const float x = g[i];
  g[i] = (act ? g4_gelu_tanh(x) : x / (1.0f + expf(-x))) * u[i];
}

// ── 타깃 탭 [nt][tm][H] → 행 우선 [rows][nt·H] f32(fc 입력). grid = (ceil(nt·H/256), rows) ──
extern "C" __global__ void __launch_bounds__(256)
g4df_tap(const float* __restrict__ taps, int tm, float* __restrict__ out, int H, int nt) {
  const int r = blockIdx.y, c = blockIdx.x * 256 + threadIdx.x;
  if (c >= nt * H) return;
  const int i = c / H;
  out[(size_t)r * nt * H + c] = taps[((size_t)i * tm + r) * H + (c - i * H)];
}

// ── q/k 헤드 RMSNorm + RoPE(rotate_half, 앞 rot_pairs 쌍만 회전), v는 그대로 → FP16 링 ──
// meta = {s, ctx_pos0, anchor, k_acc, cs, ..}. mode 0 = 블록(행 8개, 위치 s+t, q·k·v), mode 1 = 컨텍스트
// (행 r < k_acc, 위치 ctx_pos0 + r, k·v만: grid.y = 2·nkv, 헤드 오프셋 nq). block = HD(128|256).
// 링 K = [cells][nkv][HD], V = 전치 [nkv][HD][cells](어텐션 PV MMA의 B 조각이 연속 2원소).
// 각도는 HF와 같이 f32 곱 `pos · inv_freq` 후 정확한 sincosf.
extern "C" __global__ void __launch_bounds__(256)
g4df_qkv_prep(const float* __restrict__ qb, const float* __restrict__ kb, const float* __restrict__ vb,
              const __nv_bfloat16* __restrict__ qn, const __nv_bfloat16* __restrict__ kn,
              const float* __restrict__ inv_freq, int rot_pairs, const int* __restrict__ meta, int mode,
              float* __restrict__ qo, __half* __restrict__ ring_k, __half* __restrict__ ring_vt,
              int nq, int nkv, int HD, int cells, float eps) {
  __shared__ float xrow[256];
  __shared__ float red[8];
  const int t = blockIdx.x, d = threadIdx.x;
  const int hh = mode == 0 ? (int)blockIdx.y : (int)blockIdx.y + nq;
  int pos;
  if (mode == 0) {
    pos = meta[0] + t;
  } else {
    if (t >= meta[3]) return;  // 블록 균일 가드
    pos = meta[1] + t;
  }
  const int cell = pos % cells;
  if (hh >= nq + nkv) {  // V(블록 균일)
    const int h = hh - nq - nkv;
    ring_vt[((size_t)h * HD + d) * cells + cell] = __float2half_rn(vb[((size_t)t * nkv + h) * HD + d]);
    return;
  }
  const bool isq = hh < nq;
  const int h = isq ? hh : hh - nq;
  const float x = isq ? qb[((size_t)t * nq + h) * HD + d] : kb[((size_t)t * nkv + h) * HD + d];
  const float sq = g4_warp_sum(x * x);
  if ((d & 31) == 0) red[d >> 5] = sq;
  __syncthreads();
  float ss = 0.f;
  for (int w = 0; w < (HD >> 5); ++w) ss += red[w];
  const float y = x * rsqrtf(ss / (float)HD + eps) * __bfloat162float(isq ? qn[d] : kn[d]);
  xrow[d] = y;
  __syncthreads();
  const int half = HD >> 1, i = d < half ? d : d - half;
  float out = y;
  if (i < rot_pairs) {
    float sn, cs;
    sincosf(__fmul_rn((float)pos, inv_freq[i]), &sn, &cs);
    out = d < half ? y * cs - xrow[d + half] * sn : y * cs + xrow[d - half] * sn;
  }
  if (isq) qo[((size_t)t * nq + h) * HD + d] = out;
  else ring_k[((size_t)cell * nkv + h) * HD + d] = __float2half_rn(out);
}

__device__ __forceinline__ void g4df_mma16816(float (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

__device__ __forceinline__ uint32_t g4df_h2(float lo, float hi) {
  const __half2 v = __floats2half2_rn(lo, hi);
  return *reinterpret_cast<const uint32_t*>(&v);
}

// ── 블록 어텐션(GQA, FP16 MMA m16n8k16, f32 누산) ──
// CTA = (kv 헤드 g·MT + m-타일 mt, 분할 sp), 4워프. m-타일 행 p(0..15) = (q 헤드 g·G + 2·mt + p/8, 블록 행 p%8).
// 워프 w는 머리 차원 [w·HD/4, (w+1)·HD/4)를 맡는다: QK 부분합을 smem에서 고정 순서로 4워프 합산 →
// 모든 워프가 같은 점수로 온라인 softmax → 자기 차원의 PV를 누적한다. 키는 16위치 단위 타일(16 정렬,
// cells % 16 == 0이라 V 전치 링의 연속 2원소가 끊기지 않는다).
// 가시: 행 t(위치 s+t)는 [max(cs, s+t-W+1), s+8)(비인과) 또는 [.., s+t+1)(인과). W ≤ 0이면 창 없음.
// meta = {s, ctx_pos0, anchor, k_acc, cs(문맥 시작), 0, 0, 0}.
// 출력: 분할별 미정규화 O[16][HD] + (m, l)[16]. 빈 분할은 m = -inf, l = 0.
template <int HD, int BLK>
__device__ __forceinline__ void g4df_attn_body(const float* __restrict__ qo, const __half* __restrict__ ring_k,
                                               const __half* __restrict__ ring_vt, const int* __restrict__ meta,
                                               float* __restrict__ part_o, float* __restrict__ part_ml,
                                               int nq, int nkv, int cells, int window, int causal, float scale) {
  constexpr int DW = HD / 4, KS = DW / 16, NT = DW / 8;
  __shared__ float sS[2][4][16][17];
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, c = lane & 3;
  const int G = nq / nkv, MT = (BLK == 16) ? G : (G >> 1);
  const int kvh = blockIdx.x / MT, mt = blockIdx.x - kvh * MT;
  const int sp = blockIdx.y, nsp = gridDim.y;
  const int h0 = (BLK == 16) ? (kvh * G + mt) : (kvh * G + mt * 2);
  const int s = meta[0];
  const int d0 = warp * DW;
  // Q A 조각(전 키 공통, 레지스터 상주). BLK=8: (h0,g)/(h0+1,g), BLK=16: (h0,g)/(h0,g+8).
  uint32_t qa[KS][4];
#pragma unroll
  for (int ks = 0; ks < KS; ++ks) {
    const int dd = d0 + ks * 16 + 2 * c;
    const float* q0 = qo + ((size_t)g * nq + h0) * HD + dd;
    const float* q1 = (BLK == 16) ? (qo + ((size_t)(g + 8) * nq + h0) * HD + dd)
                                  : (qo + ((size_t)g * nq + h0 + 1) * HD + dd);
    qa[ks][0] = g4df_h2(q0[0], q0[1]);
    qa[ks][1] = g4df_h2(q1[0], q1[1]);
    qa[ks][2] = g4df_h2(q0[8], q0[9]);
    qa[ks][3] = g4df_h2(q1[8], q1[9]);
  }
  const int cs0 = max(0, meta[4]);  // 문맥 시작(프리필 탭을 받지 못한 앞 위치는 가린다)
  const int lo_t0 = window > 0 ? max(cs0, s + g - window + 1) : cs0;
  const int lo_t1 = (BLK == 16) ? (window > 0 ? max(cs0, s + g + 8 - window + 1) : cs0) : lo_t0;
  const int hi_t0 = causal ? s + g + 1 : s + BLK;
  const int hi_t1 = (BLK == 16) ? (causal ? s + g + 8 + 1 : s + BLK) : hi_t0;
  const int lo_min = window > 0 ? max(cs0, s - window + 1) : cs0;
  const int t0 = lo_min & ~15;
  const int ntile = (s + BLK - t0 + 15) >> 4;
  const int per = (ntile + nsp - 1) / nsp;
  const int j0 = sp * per, j1 = min(ntile, j0 + per);
  float m0 = G4DF_NINF, m1 = G4DF_NINF, l0 = 0.f, l1 = 0.f;
  float o[NT][4];
#pragma unroll
  for (int j = 0; j < NT; ++j) o[j][0] = o[j][1] = o[j][2] = o[j][3] = 0.f;
  const __half* vt = ring_vt + (size_t)kvh * HD * cells;
  for (int j = j0; j < j1; ++j) {
    const int P = t0 + 16 * j;
    float sc[2][4];
#pragma unroll
    for (int nt = 0; nt < 2; ++nt) {
      sc[nt][0] = sc[nt][1] = sc[nt][2] = sc[nt][3] = 0.f;
      const int cell = (P + 8 * nt + g) % cells;
      const __half* kr = ring_k + ((size_t)cell * nkv + kvh) * HD + d0 + 2 * c;
#pragma unroll
      for (int ks = 0; ks < KS; ++ks) {
        const uint32_t b0 = *reinterpret_cast<const uint32_t*>(kr + ks * 16);
        const uint32_t b1 = *reinterpret_cast<const uint32_t*>(kr + ks * 16 + 8);
        g4df_mma16816(sc[nt], qa[ks], b0, b1);
      }
    }
    const int buf = j & 1;
#pragma unroll
    for (int nt = 0; nt < 2; ++nt) {
      sS[buf][warp][g][8 * nt + 2 * c] = sc[nt][0];
      sS[buf][warp][g][8 * nt + 2 * c + 1] = sc[nt][1];
      sS[buf][warp][g + 8][8 * nt + 2 * c] = sc[nt][2];
      sS[buf][warp][g + 8][8 * nt + 2 * c + 1] = sc[nt][3];
    }
    __syncthreads();
    float v[2][4];
    float tm0 = G4DF_NINF, tm1 = G4DF_NINF;
#pragma unroll
    for (int nt = 0; nt < 2; ++nt) {
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        const int row = g + (e >> 1) * 8, col = 8 * nt + 2 * c + (e & 1);
        const float a = sS[buf][0][row][col] + sS[buf][1][row][col] + sS[buf][2][row][col] + sS[buf][3][row][col];
        const int kp = P + col;
        const int lo_r = (e < 2) ? lo_t0 : lo_t1;
        const int hi_r = (e < 2) ? hi_t0 : hi_t1;
        const bool vis = kp >= lo_r && kp < hi_r;
        v[nt][e] = vis ? a * scale : G4DF_NINF;
      }
      tm0 = fmaxf(tm0, fmaxf(v[nt][0], v[nt][1]));
      tm1 = fmaxf(tm1, fmaxf(v[nt][2], v[nt][3]));
    }
    tm0 = fmaxf(tm0, __shfl_xor_sync(0xffffffffu, tm0, 1));
    tm0 = fmaxf(tm0, __shfl_xor_sync(0xffffffffu, tm0, 2));
    tm1 = fmaxf(tm1, __shfl_xor_sync(0xffffffffu, tm1, 1));
    tm1 = fmaxf(tm1, __shfl_xor_sync(0xffffffffu, tm1, 2));
    const float n0 = fmaxf(m0, tm0), n1 = fmaxf(m1, tm1);
    const float c0 = n0 == G4DF_NINF ? 1.f : __expf(m0 - n0);
    const float c1 = n1 == G4DF_NINF ? 1.f : __expf(m1 - n1);
    float ps0 = 0.f, ps1 = 0.f;
#pragma unroll
    for (int nt = 0; nt < 2; ++nt) {
      v[nt][0] = n0 == G4DF_NINF ? 0.f : __expf(v[nt][0] - n0);
      v[nt][1] = n0 == G4DF_NINF ? 0.f : __expf(v[nt][1] - n0);
      v[nt][2] = n1 == G4DF_NINF ? 0.f : __expf(v[nt][2] - n1);
      v[nt][3] = n1 == G4DF_NINF ? 0.f : __expf(v[nt][3] - n1);
      ps0 += v[nt][0] + v[nt][1];
      ps1 += v[nt][2] + v[nt][3];
    }
    ps0 += __shfl_xor_sync(0xffffffffu, ps0, 1);
    ps0 += __shfl_xor_sync(0xffffffffu, ps0, 2);
    ps1 += __shfl_xor_sync(0xffffffffu, ps1, 1);
    ps1 += __shfl_xor_sync(0xffffffffu, ps1, 2);
    l0 = l0 * c0 + ps0;
    l1 = l1 * c1 + ps1;
    m0 = n0;
    m1 = n1;
    uint32_t pa[4];
    pa[0] = g4df_h2(v[0][0], v[0][1]);
    pa[1] = g4df_h2(v[0][2], v[0][3]);
    pa[2] = g4df_h2(v[1][0], v[1][1]);
    pa[3] = g4df_h2(v[1][2], v[1][3]);
    const int cell0 = P % cells;
#pragma unroll
    for (int jn = 0; jn < NT; ++jn) {
      o[jn][0] *= c0; o[jn][1] *= c0; o[jn][2] *= c1; o[jn][3] *= c1;
      const __half* vr = vt + (size_t)(d0 + 8 * jn + g) * cells + cell0 + 2 * c;
      const uint32_t b0 = *reinterpret_cast<const uint32_t*>(vr);
      const uint32_t b1 = *reinterpret_cast<const uint32_t*>(vr + 8);
      g4df_mma16816(o[jn], pa, b0, b1);
    }
  }
  const size_t cta = (size_t)sp * gridDim.x + blockIdx.x;
  float* po = part_o + cta * 16 * HD;
#pragma unroll
  for (int jn = 0; jn < NT; ++jn) {
    const int dd = d0 + 8 * jn + 2 * c;
    *reinterpret_cast<float2*>(po + (size_t)g * HD + dd) = make_float2(o[jn][0], o[jn][1]);
    *reinterpret_cast<float2*>(po + (size_t)(g + 8) * HD + dd) = make_float2(o[jn][2], o[jn][3]);
  }
  if (warp == 0 && c == 0) {
    part_ml[cta * 32 + g * 2] = m0;
    part_ml[cta * 32 + g * 2 + 1] = l0;
    part_ml[cta * 32 + (g + 8) * 2] = m1;
    part_ml[cta * 32 + (g + 8) * 2 + 1] = l1;
  }
}

#define G4DF_ATTN(HD)                                                                                          \
  extern "C" __global__ void __launch_bounds__(128) g4df_attn_##HD(                                            \
      const float* qo, const __half* ring_k, const __half* ring_vt, const int* meta, float* part_o,            \
      float* part_ml, int nq, int nkv, int cells, int window, int causal, float scale) {                       \
    g4df_attn_body<HD, 8>(qo, ring_k, ring_vt, meta, part_o, part_ml, nq, nkv, cells, window, causal, scale);  \
  }                                                                                                            \
  extern "C" __global__ void __launch_bounds__(128) g4df_attn_##HD##_b16(                                      \
      const float* qo, const __half* ring_k, const __half* ring_vt, const int* meta, float* part_o,            \
      float* part_ml, int nq, int nkv, int cells, int window, int causal, float scale) {                       \
    g4df_attn_body<HD, 16>(qo, ring_k, ring_vt, meta, part_o, part_ml, nq, nkv, cells, window, causal, scale); \
  }

G4DF_ATTN(128)

G4DF_ATTN(256)

// ── 분할 병합 → f32 [8][nq·HD](o_proj 입력). 스레드 = (행 t, 원소 2개). grid = (ceil(nq·HD/2/256), 8) ──
extern "C" __global__ void __launch_bounds__(256)
g4df_attn_merge(const float* __restrict__ part_o, const float* __restrict__ part_ml, int nq, int nkv, int HD,
                int nsp, float* __restrict__ out) {
  const int t = blockIdx.y, i2 = blockIdx.x * 256 + threadIdx.x;
  const int qd = nq * HD;
  if (2 * i2 >= qd) return;
  const int G = nq / nkv, MT = G >> 1, ncta = nkv * MT;
  const int col = 2 * i2, h = col / HD, d = col - h * HD;
  const int kvh = h / G, hr = h - kvh * G, mt = hr >> 1, p = (hr & 1) * 8 + t;
  const int cx = kvh * MT + mt;
  float M = G4DF_NINF;
  for (int sp = 0; sp < nsp; ++sp) M = fmaxf(M, part_ml[((size_t)sp * ncta + cx) * 32 + p * 2]);
  float L = 0.f, a0 = 0.f, a1 = 0.f;
  for (int sp = 0; sp < nsp; ++sp) {
    const size_t ci = (size_t)sp * ncta + cx;
    const float ms = part_ml[ci * 32 + p * 2];
    if (ms == G4DF_NINF) continue;
    const float e = __expf(ms - M);
    L = fmaf(e, part_ml[ci * 32 + p * 2 + 1], L);
    const float2 ov = *reinterpret_cast<const float2*>(part_o + (ci * 16 + p) * HD + d);
    a0 = fmaf(e, ov.x, a0);
    a1 = fmaf(e, ov.y, a1);
  }
  const float inv = L > 0.f ? 1.0f / L : 0.f;
  *reinterpret_cast<float2*>(out + (size_t)t * qd + col) = make_float2(a0 * inv, a1 * inv);
}

// ── block_size=16 분할 병합 → f32 [16][nq·HD]. CTA당 Q헤드 1개 × 16행. grid = (ceil(nq·HD/2/256), 16) ──
extern "C" __global__ void __launch_bounds__(256)
g4df_attn_merge_b16(const float* __restrict__ part_o, const float* __restrict__ part_ml, int nq, int nkv, int HD,
                    int nsp, float* __restrict__ out) {
  (void)nkv;
  const int t = blockIdx.y, i2 = blockIdx.x * 256 + threadIdx.x;
  const int qd = nq * HD;
  if (2 * i2 >= qd) return;
  const int col = 2 * i2, h = col / HD, d = col - h * HD;
  const int ncta = nq, cx = h, p = t;
  float M = G4DF_NINF;
  for (int sp = 0; sp < nsp; ++sp) M = fmaxf(M, part_ml[((size_t)sp * ncta + cx) * 32 + p * 2]);
  float L = 0.f, a0 = 0.f, a1 = 0.f;
  for (int sp = 0; sp < nsp; ++sp) {
    const size_t ci = (size_t)sp * ncta + cx;
    const float ms = part_ml[ci * 32 + p * 2];
    if (ms == G4DF_NINF) continue;
    const float e = __expf(ms - M);
    L = fmaf(e, part_ml[ci * 32 + p * 2 + 1], L);
    const float2 ov = *reinterpret_cast<const float2*>(part_o + (ci * 16 + p) * HD + d);
    a0 = fmaf(e, ov.x, a0);
    a1 = fmaf(e, ov.y, a1);
  }
  const float inv = L > 0.f ? 1.0f / L : 0.f;
  *reinterpret_cast<float2*>(out + (size_t)t * qd + col) = make_float2(a0 * inv, a1 * inv);
}

// ── 0 채우기(링 초기화: 마스크된 키의 V가 NaN이면 0·NaN이 PV를 오염시킨다) ──
extern "C" __global__ void __launch_bounds__(256) g4df_zero(uint4* __restrict__ p, long long n16) {
  for (long long i = (long long)blockIdx.x * 256 + threadIdx.x; i < n16; i += (long long)gridDim.x * 256)
    p[i] = make_uint4(0u, 0u, 0u, 0u);
}

// ───────────── HD-P3-B3: 드래프터 하이브리드 SVD 헤드(lmhead_svd512.bin, FITQ2 plain8 타깃 lm_head) ─────────────
// 1차 실측(nsys 31B 드래프트): 타깃 plain8 헤드 M=7이 1.66 ms(드래프트 GPU의 41%) + 선택기 top-k 0.10 ms였다.
// core(0..core_vocab)·special(spec_start..vocab)은 원본 헤드로 정확 계산하고, tail은 U·(Vt·x) rank-512 근사에서
// 청크별 상위 16개(공용 dflash_shortlist_screen_kernel)만 원본 행으로 정확 재평가한다. 후보 로짓은
// fitq2_plain8_lmhead_m16과 같은 산술(블록 128 정수 내적 → 블록 순서 fmaf(스케일) → ×s_row)이라 전체 헤드와 같은 값이다.

// 후보 정확 로짓. grid(rows, ceil(n_cand/8)), block 256(워프당 후보 1개), 동적 smem = K B(행 A8).
extern "C" __global__ void __launch_bounds__(256)
gemma4_svd_cand(const int8_t* __restrict__ q, const float* __restrict__ sx, const uint8_t* __restrict__ u8,
                const float* __restrict__ s_row, const int* __restrict__ cand, float* __restrict__ out, int K,
                int n_cand) {
  extern __shared__ __align__(16) uint4 g4sv[];
  const int row = blockIdx.x, warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int nb = K >> 7;
  const uint4* qr = reinterpret_cast<const uint4*>(q + (size_t)row * K);
  for (int i = threadIdx.x; i < (K >> 4); i += 256) g4sv[i] = qr[i];
  __syncthreads();
  const int ci = blockIdx.y * 8 + warp;
  if (ci >= n_cand) return;  // 워프 균일(이후 블록 동기화 없음)
  const int id = cand[(size_t)row * n_cand + ci];
  const uint4* w = reinterpret_cast<const uint4*>(u8 + (size_t)(id < 0 ? 0 : id) * K);
  // 레인 l이 블록 l, l+32의 128원소 정수 내적(정확)을 전부 맡는다.
  int dot[2] = {0, 0};
#pragma unroll
  for (int h = 0; h < 2; ++h) {
    const int b = lane + 32 * h;
    if (b < nb) {
      int a = 0;
#pragma unroll
      for (int c = 0; c < 8; ++c) {
        const uint4 wv = __ldg(w + b * 8 + c);
        const uint4 xv = g4sv[b * 8 + c];
        a = g4_dp4a((int)(wv.x ^ 0x80808080u), (int)xv.x, a);
        a = g4_dp4a((int)(wv.y ^ 0x80808080u), (int)xv.y, a);
        a = g4_dp4a((int)(wv.z ^ 0x80808080u), (int)xv.z, a);
        a = g4_dp4a((int)(wv.w ^ 0x80808080u), (int)xv.w, a);
      }
      dot[h] = a;
    }
  }
  // 블록 0..nb-1 순서로 부동소수 누산(plain8_lmhead_m16의 v = fmaf(sc, float(d), v)와 같은 순서).
  float v = 0.f;
  const float* sr = sx + (size_t)row * nb;
  for (int b = 0; b < nb; ++b) {
    const int db = __shfl_sync(0xffffffffu, b < 32 ? dot[0] : dot[1], b & 31);
    v = fmaf(sr[b], (float)db, v);
  }
  if (lane == 0) out[(size_t)row * n_cand + ci] = id < 0 ? -INFINITY : (v * s_row[id]) * 1.0f;
}

// core ∪ special ∪ 후보 → softcap(cap > 0) → top-16(값 내림차순·id 오름차순) + log_softmax(분모 = 합집합).
// 선택기 경로는 행 안 상대값만 쓰므로 분모가 행마다 상수만큼 달라도 경로 선택이 같다.
// grid(rows), block 256. 스레드별 상위 16을 smem에 정렬 보관 후 16회 블록 선택.
__device__ __forceinline__ float g4sv_cap(float v, float cap) {
  v = (v != v) ? -INFINITY : v;
  return cap > 0.f ? cap * tanhf(v / cap) : v;
}

extern "C" __global__ void __launch_bounds__(256)
gemma4_svd_topk(const float* __restrict__ core, int nc, const float* __restrict__ spec, int ns, int spec_start,
                const int* __restrict__ cand, const float* __restrict__ cand_v, int n_cand, float cap, int top_k,
                int* __restrict__ out_ids, float* __restrict__ out_lp) {
  __shared__ float tv[256 * 16];
  __shared__ int ti[256 * 16];
  __shared__ float red_v[8];
  __shared__ int red_i[8];
  const int row = blockIdx.x, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  float* myv = tv + tid * 16;
  int* myi = ti + tid * 16;
#pragma unroll
  for (int j = 0; j < 16; ++j) { myv[j] = -INFINITY; myi[j] = 0x7fffffff; }
  int cnt = 0;  // 보관 수(<= 16), myv는 내림차순
  float mx = -INFINITY;
  auto push = [&](float v, int id) {
    mx = fmaxf(mx, v);
    if (cnt == 16 && !(v > myv[15] || (v == myv[15] && id < myi[15]))) return;
    int p = cnt < 16 ? cnt : 15;
    while (p > 0 && (v > myv[p - 1] || (v == myv[p - 1] && id < myi[p - 1]))) {
      myv[p] = myv[p - 1]; myi[p] = myi[p - 1]; --p;
    }
    myv[p] = v; myi[p] = id;
    if (cnt < 16) ++cnt;
  };
  const float* cr = core + (size_t)row * nc;
  for (int i = tid; i < nc; i += 256) push(g4sv_cap(cr[i], cap), i);
  const float* sp = spec + (size_t)row * ns;
  for (int i = tid; i < ns; i += 256) push(g4sv_cap(sp[i], cap), spec_start + i);
  const int* cd = cand + (size_t)row * n_cand;
  const float* cv = cand_v + (size_t)row * n_cand;
  for (int i = tid; i < n_cand; i += 256) {
    const int id = cd[i];
    if (id >= 0) push(g4sv_cap(cv[i], cap), id);
  }
  // 행 최댓값
  float m = g4_warp_max(mx);
  if (lane == 0) red_v[warp] = m;
  __syncthreads();
  float bm = red_v[0];
#pragma unroll
  for (int w = 1; w < 8; ++w) bm = fmaxf(bm, red_v[w]);
  __syncthreads();
  // Σ exp(v - bm)
  float s = 0.f;
  for (int i = tid; i < nc; i += 256) s += expf(g4sv_cap(cr[i], cap) - bm);
  for (int i = tid; i < ns; i += 256) s += expf(g4sv_cap(sp[i], cap) - bm);
  for (int i = tid; i < n_cand; i += 256) {
    if (cd[i] >= 0) s += expf(g4sv_cap(cv[i], cap) - bm);
  }
  s = g4_warp_sum(s);
  if (lane == 0) red_v[warp] = s;
  __syncthreads();
  float sum = 0.f;
#pragma unroll
  for (int w = 0; w < 8; ++w) sum += red_v[w];
  __syncthreads();
  const float lse = bm + logf(sum);
  int head = 0;
  for (int j = 0; j < top_k; ++j) {
    float bv = head < 16 ? myv[head] : -INFINITY;
    int bi = head < 16 ? myi[head] : 0x7fffffff;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
      const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
      const int oi = __shfl_xor_sync(0xffffffffu, bi, o);
      if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
    }
    if (lane == 0) { red_v[warp] = bv; red_i[warp] = bi; }
    __syncthreads();
    float wv = red_v[0];
    int wi = red_i[0];
#pragma unroll
    for (int w = 1; w < 8; ++w) {
      if (red_v[w] > wv || (red_v[w] == wv && red_i[w] < wi)) { wv = red_v[w]; wi = red_i[w]; }
    }
    if (head < 16 && myi[head] == wi && wi != 0x7fffffff) ++head;
    if (tid == 0) {
      const bool real = wi != 0x7fffffff;
      out_ids[(size_t)row * top_k + j] = real ? wi : -1;
      out_lp[(size_t)row * top_k + j] = real ? wv - lse : -INFINITY;
    }
    __syncthreads();
  }
}
