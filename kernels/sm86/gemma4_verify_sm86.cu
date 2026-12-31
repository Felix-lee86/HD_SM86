// Gemma 4 sm_86 커널 모듈 `gemma4_verify_sm86` — 검증 M=2..16: verify4/verifyw/verify_plain·MoE 토큰 그룹(moe_group/group_down/p8_moeg).
// gemma4_sm86.cu 를 기능별로 분할한 파일(커널 본문·__launch_bounds__ 불변). 공용 정의는 gemma4_common.cuh.
// 호스트는 `Gemma4Kernels::load()`가 gemma4_*_sm86 cubin 전체를 로드하고 커널 이름으로 자동 라우팅한다.

#include "gemma4_common.cuh"

template<int T>
__device__ __forceinline__ unsigned g4_s8(const uint32_t* tile, const PfStep& step) {
  constexpr int center = T <= 2 ? 128 : PfTier<T>::CFL;
  return (pf_decode_step<T>(tile,step) + (128-center)*0x01010101u)^0x80808080u;
}

template<int T>
__device__ __forceinline__ void g4_down(const uint32_t* st, const __half* sr, float unit,
    const int* slots, int cnt, const int8_t* q, const float* sx, const float* sums, float* y, int N, int K) {
  const int lane=threadIdx.x%32, g=lane/4, t=lane%4, tile=4*blockIdx.x+threadIdx.x/32;
  const PfStep a=pf_make_step<T>(lane), b=pf_make_step<T>(lane+32);
  constexpr int W=PfTier<T>::W;
  constexpr float corr=(T<=2 ? 2.f : 0.f)-PfTier<T>::FRAC;
  int acc[4][4]={};
  st+=(size_t)tile*(K/16)*W;
  for(int i=0;i<K;i+=32,st+=2*W) {
    unsigned a0=g4_s8<T>(st,a), a1=g4_s8<T>(st,b);
    unsigned a2=g4_s8<T>(st+W,a), a3=g4_s8<T>(st+W,b);
#pragma unroll
    for(int j=0;j<4;j++) if(j*8<cnt) {
      int row=slots[min(j*8+g,cnt-1)];
      uint2 v=*reinterpret_cast<const uint2*>(q+(size_t)row*K+i+t*8);
      pf_mma_s8(acc[j],a0,a1,a2,a3,v.x,v.y);
    }
  }
#pragma unroll
  for(int j=0;j<4;j++) {
#pragma unroll
    for(int i=0;i<4;i++) {
      int r=j*8+2*t+(i&1);
      if(r<cnt) {
        int slot=slots[r], n=tile*16+g+(i/2)*8;
        y[(size_t)slot*N+n]=fmaf(corr,sums[slot],(float)acc[j][i])*sx[slot]*unit*__half2float(sr[n]);
      }
    }
  }
}

extern "C" __global__ void __launch_bounds__(128)
gemma4_group_down(const int8_t* q,const float* sx,const float* sums,const uint64_t* streams,
 const uint64_t* scales,const uint32_t* tiers,const float* units,const int4* work,const int* count,
 const int* sorted,float* y,int N,int K) {
  if(blockIdx.y >= *count) return;
  int4 job=work[blockIdx.y];
  if (blockIdx.z) { job.y+=32; job.z-=32; }
  if (job.z<=0) return;
  int e=job.x;
#define G4_DN(T) case T: g4_down<T>((const uint32_t*)streams[e],(const __half*)scales[e],units[e], \
 sorted+job.y,job.z,q,sx,sums,y,N,K); break
  switch(tiers[e]) { G4_DN(0); G4_DN(1); G4_DN(2); G4_DN(3); G4_DN(4); G4_DN(5); G4_DN(6); }
#undef G4_DN
}

// ───────────── HD-DEC-SPEED: 검증 M행 x·스케일 링 스트리밍(g4p8_gemv_body<T,NW,R>와 비트 동일) ─────────────
// 1차 실측(eager nsys, 12B): gemma4_verify4_t6 87.6 µs(M=4)·98.7 µs(M=8) vs AR p8_gemv_t6_w8 53.9 µs. 행 수 R을
// 8→4로 줄여도 0%였다 → 병목은 연산이 아니라 루프 안 행 1..R-1의 x(16 B)·스케일(xs) 전역 동기 적재 지연이다.
// 여기서는 가중치 타일과 같은 cp.async 링 단에 R행의 x(행당 32 B)와 청크 스케일(행당 8 B)을 함께 실어 NST-1 단
// 앞서 적재한다. 값·행별 dp4a 사슬·FMA·워프 간 축소 순서는 g4p8_gemv_body와 같다 → 각 행이 M=1 AR과 비트 동일.
// 링 단 = 가중치 2·W 워드 | x R행 × 8 워드 | 스케일 R행 × 2 워드. 축소용 red는 루프 뒤 링 메모리를 재사용한다.
template <int R>
struct G4VRing {
  static constexpr int NST = 4;
  static constexpr int STAGE = (G4P8_TPS * 48 + 8 * R + 2 * R + 3) & ~3;  // 16 B 정렬(R 홀수 대비)
};

__device__ __forceinline__ void g4_cp_async8_ca(void* smem, const void* gmem) {
  const uint32_t d = (uint32_t)__cvta_generic_to_shared(smem);
  asm volatile("cp.async.ca.shared.global [%0], [%1], 8;\n" ::"r"(d), "l"(gmem));
}

// 레인당 최대 2개 적재(q = lane, lane + 32): q < 2·WCH 가중치 16 B, 다음 2R개 x 16 B, 다음 R개 스케일 8 B.
struct G4VLoad {
  const uint32_t* src;
  int odd, pair, dst;
  int kind;  // 0 없음, 1 = 16 B, 2 = 8 B
};

template <int T, int NW, int R>
__device__ __forceinline__ G4VLoad g4v_load(int q, const uint32_t* __restrict__ base, const int8_t* __restrict__ xq,
                                            const float2* __restrict__ xs, int warp, int K, int rows) {
  typedef G4Tier<T> TR;
  constexpr int WCH = TR::W / 4;
  G4VLoad L;
  L.src = base; L.odd = 0; L.pair = 0; L.dst = 0; L.kind = 0;
  if (q < G4P8_TPS * WCH) {
    const int ti = q / WCH, ch = q - ti * WCH;
    L.src = base + (size_t)(4 * warp + ti) * TR::W + ch * 4;
    L.odd = 2 * TR::W;
    L.pair = 4 * NW * TR::W;
    L.dst = ti * TR::W + ch * 4;
    L.kind = 1;
  } else if (q < G4P8_TPS * WCH + 2 * R) {
    const int qq = q - G4P8_TPS * WCH, j = qq >> 1, ti = qq & 1;
    const int row = min(j, rows - 1);
    L.src = reinterpret_cast<const uint32_t*>(xq + (size_t)row * K) + (size_t)(4 * warp + ti) * 4;
    L.odd = 8;
    L.pair = 16 * NW;
    L.dst = G4P8_TPS * TR::W + 8 * j + ti * 4;
    L.kind = 1;
  } else if (q < G4P8_TPS * WCH + 3 * R) {
    const int j = q - G4P8_TPS * WCH - 2 * R;
    const int row = min(j, rows - 1);
    L.src = reinterpret_cast<const uint32_t*>(xs + (size_t)row * (K >> 6) + warp);
    L.odd = 0;
    L.pair = 2 * NW;
    L.dst = G4P8_TPS * TR::W + 8 * R + 2 * j;
    L.kind = 2;
  }
  return L;
}

__device__ __forceinline__ void g4v_issue(uint32_t* st, const G4VLoad& A, const G4VLoad& B, int s, int nstage) {
  if (s < nstage) {
    const size_t oa = (size_t)(s & 1) * A.odd + (size_t)(s >> 1) * A.pair;
    if (A.kind == 1) g4_cp_async16_cg(st + A.dst, A.src + oa);
    else if (A.kind == 2) g4_cp_async8_ca(st + A.dst, A.src + oa);
    const size_t ob = (size_t)(s & 1) * B.odd + (size_t)(s >> 1) * B.pair;
    if (B.kind == 1) g4_cp_async16_cg(st + B.dst, B.src + ob);
    else if (B.kind == 2) g4_cp_async8_ca(st + B.dst, B.src + ob);
  }
  g4_cp_commit();
}

template <int T, int NW, int R>
__device__ __forceinline__ void g4v_gemv_body(const int8_t* __restrict__ xq, const float2* __restrict__ xs,
                                              const uint32_t* __restrict__ streams, const __half* __restrict__ s_row,
                                              float* __restrict__ y, int K, float unit, int blk, uint32_t* ring,
                                              int rows) {
  typedef G4Tier<T> TR;
  typedef G4VRing<R> RG;
  constexpr int NST = RG::NST;
  constexpr int CB = TR::SPLIT ? (int)TR::CENTRE : 128;
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  const int nb = K >> 6;
  const int nch = (nb > warp) ? (nb - warp + NW - 1) / NW : 0;
  const int nstage = 2 * nch;
  uint32_t* wring = ring + warp * (NST * RG::STAGE);
  const uint32_t* base = streams + (size_t)blk * (K >> 4) * TR::W;
  const G4VLoad LA = g4v_load<T, NW, R>(lane, base, xq, xs, warp, K, rows);
  const G4VLoad LB = g4v_load<T, NW, R>(lane + 32, base, xq, xs, warp, K, rows);
#pragma unroll
  for (int s = 0; s < NST - 1; ++s) g4v_issue(wring + s * RG::STAGE, LA, LB, s, nstage);

  const int ti = lane >> 4;
  const int r = lane & 15;
  const G4RowDec d = g4_rowdec<T>(r);
  const float cf = (ti == 0) ? (TR::CENTRE - (float)CB) : 0.f;
  float fa[R] = {};
  int ia[R] = {};
#pragma unroll 1
  for (int s = 0; s < nstage; ++s) {
    g4_cp_wait<NST - 2>();
    __syncwarp();
    const int ns = s + NST - 1;
    g4v_issue(wring + (ns & (NST - 1)) * RG::STAGE, LA, LB, ns, nstage);
    const uint32_t* stg = wring + (s & (NST - 1)) * RG::STAGE;
    const uint32_t* tile = stg + ti * TR::W;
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
    const int wa = g4_row_step<T, 0>(W0, W1, W2, d, F0, F1, F2);
    const int wb = g4_row_step<T, 1>(W0, W1, W2, d, F0, F1, F2);
    const int wc = g4_row_step<T, 2>(W0, W1, W2, d, F0, F1, F2);
    const int wd = g4_row_step<T, 3>(W0, W1, W2, d, F0, F1, F2);
#pragma unroll
    for (int j = 0; j < R; j++) {
      const uint4 xv = *reinterpret_cast<const uint4*>(stg + G4P8_TPS * TR::W + 8 * j + ti * 4);
      ia[j] = g4_dp4a(wa, (int)xv.x, ia[j]);
      ia[j] = g4_dp4a(wb, (int)xv.y, ia[j]);
      ia[j] = g4_dp4a(wc, (int)xv.z, ia[j]);
      ia[j] = g4_dp4a(wd, (int)xv.w, ia[j]);
      if (s & 1) {
        const float2 sc = *reinterpret_cast<const float2*>(stg + G4P8_TPS * TR::W + 8 * R + 2 * j);
        fa[j] = fmaf(sc.x, fmaf(-cf, sc.y, (float)ia[j]), fa[j]);
        ia[j] = 0;
      }
    }
  }
  g4_cp_wait<0>();
  __syncthreads();  // 링 → red 재사용 전 모든 워프의 링 읽기 완료
  float (*red)[16] = reinterpret_cast<float (*)[16]>(ring);
#pragma unroll
  for (int j = 0; j < R; j++) {
    fa[j] += __shfl_xor_sync(0xffffffffu, fa[j], 16);
    if (lane < 16) red[j * NW + warp][lane] = fa[j];
  }
  __syncthreads();
  const int t = threadIdx.x;
  if (t < 16 * R && t < 16 * rows) {
    float acc = 0.f;
#pragma unroll
    for (int w = 0; w < NW; ++w) acc += red[(t / 16) * NW + w][t % 16];
    const int n = blk * 16 + t % 16;
    y[(t / 16) * gridDim.x * 16 + n] = acc * unit * __half2float(__ldg(s_row + n));
  }
}

// 작은 N은 CTA 병렬성을 위해 기존 1행 블록을 유지한다.
// HD-P3-D: 검증 M≤8행을 블록 1개(R=8)가 처리해 가중치 타일을 한 번만 디코드·적재한다(이전 R=4·grid.y=2는
// 같은 타일을 두 번 읽었다). 행마다 fa/ia 누산·축소 순서는 R과 무관하므로 M=1 AR과 비트 동일하다.
// 커널 선택: M>4 또는 K>3072는 x 링 스트리밍(g4v), 그 외(작은 K·M≤4)는 기존 g4p8_gemv_body(실측: 26B K=2816
// M=4는 기존판 19.3 µs < 링판 21.9 µs, 12B K=3840·15360 M=4는 87.6 → 77.9 µs, M=8은 모든 형상에서 링판이 빠름).
// 두 본문은 같은 정적 smem 버퍼를 나눠 써서 점유율(4 CTA/SM)을 유지한다. 어느 쪽이든 행별 결과는 AR과 비트 동일.
// HD-DEC-BW: 본문 R을 M에 정확히 맞춘다(이전엔 항상 R=8이라 M=5(E3 K=4)도 빈 3행의 x 링 적재·dp4a를 수행).
// 실측(12B E3, eager 동일 출력): 검증 라운드 22.2 → 20.7 ms. 행별 사슬·축소 순서는 R과 무관 → 비트 동일. 64 reg 유지.
#define G4_VSMEM_WORDS(NW) (NW * G4VRing<8>::NST * G4VRing<8>::STAGE)
#define G4_VERIFY_DISPATCH(T, NW) \
  __shared__ __align__(16) uint32_t vsm[G4_VSMEM_WORDS(NW)]; \
  static_assert(NW * G4P8Ring<NW>::WARP_WORDS + 8 * NW * 16 + 2 * G4P8_MAX_CHUNKS <= G4_VSMEM_WORDS(NW), "verify smem"); \
  if (K > 3072 || M > 4) { \
    switch (M) { \
      case 2: g4v_gemv_body<T,NW,2>(xq,xs,st,sr,y,K,unit,blockIdx.x,vsm,M); break; \
      case 3: g4v_gemv_body<T,NW,3>(xq,xs,st,sr,y,K,unit,blockIdx.x,vsm,M); break; \
      case 4: g4v_gemv_body<T,NW,4>(xq,xs,st,sr,y,K,unit,blockIdx.x,vsm,M); break; \
      case 5: g4v_gemv_body<T,NW,5>(xq,xs,st,sr,y,K,unit,blockIdx.x,vsm,M); break; \
      case 6: g4v_gemv_body<T,NW,6>(xq,xs,st,sr,y,K,unit,blockIdx.x,vsm,M); break; \
      case 7: g4v_gemv_body<T,NW,7>(xq,xs,st,sr,y,K,unit,blockIdx.x,vsm,M); break; \
      default: g4v_gemv_body<T,NW,8>(xq,xs,st,sr,y,K,unit,blockIdx.x,vsm,M); break; \
    } \
  } else { \
    uint32_t* ring = vsm; \
    float (*red)[16] = reinterpret_cast<float (*)[16]>(vsm + NW * G4P8Ring<NW>::WARP_WORDS); \
    float2* ssc = reinterpret_cast<float2*>(vsm + NW * G4P8Ring<NW>::WARP_WORDS + 8 * NW * 16); \
    switch (M) { \
      case 2: g4p8_gemv_body<T,NW,2>(xq,xs,st,sr,y,K,unit,blockIdx.x,ring,red,ssc,M); break; \
      case 3: g4p8_gemv_body<T,NW,3>(xq,xs,st,sr,y,K,unit,blockIdx.x,ring,red,ssc,M); break; \
      default: g4p8_gemv_body<T,NW,4>(xq,xs,st,sr,y,K,unit,blockIdx.x,ring,red,ssc,M); break; \
    } \
  }

#define G4_VERIFY4(T, NAME) \
extern "C" __global__ void __launch_bounds__(256, 4) gemma4_verify4_##NAME( \
 const int8_t* xq,const float2* xs,const uint32_t* st,const __half* sr,float* y,int K,float unit,int M) { \
  G4_VERIFY_DISPATCH(T, 8) \
}

G4_VERIFY4(0,t2) G4_VERIFY4(1,t2p5) G4_VERIFY4(2,t3) G4_VERIFY4(3,t3p5)

G4_VERIFY4(4,t4) G4_VERIFY4(5,t5) G4_VERIFY4(6,t6)

// HD-P3-B3: N이 작아 AR이 NW=16·32를 쓰는 packed(26B k_proj 2048·1024 등)도 검증 M≤8행을 블록 1개(R=8)로 처리한다.
// 이전에는 grid.y = M으로 같은 가중치를 M번 읽었다(26B 검증 t6_w16 29.9 µs × 26). NW는 AR과 같아 행별 결과 비트 동일.
#define G4_VERIFYW(T, NAME, NW) \
extern "C" __global__ void __launch_bounds__(NW * 32, 1024 / (NW * 32)) gemma4_verify_w##NW##_##NAME( \
 const int8_t* xq,const float2* xs,const uint32_t* st,const __half* sr,float* y,int K,float unit,int M) { \
  G4_VERIFY_DISPATCH(T, NW) \
}

G4_VERIFYW(0,t2,16) G4_VERIFYW(1,t2p5,16) G4_VERIFYW(2,t3,16) G4_VERIFYW(3,t3p5,16)

G4_VERIFYW(4,t4,16) G4_VERIFYW(5,t5,16) G4_VERIFYW(6,t6,16)

// ───────────── HD-M16: 검증 M=9..16 packed GEMV(가중치 1회 디코드·적재, M=1 AR과 비트 동일) ─────────────
template <int T>
struct G4VRing16 {
  static constexpr int NST = 3;
  static constexpr int STAGE = (G4P8_TPS * G4Tier<T>::W + 10 * 16 + 3) & ~3;
};

__device__ __forceinline__ void g4v_issue3(uint32_t* st, const G4VLoad& A, const G4VLoad& B, const G4VLoad& C,
                                           int s, int nstage) {
  if (s < nstage) {
    const size_t oa = (size_t)(s & 1) * A.odd + (size_t)(s >> 1) * A.pair;
    if (A.kind == 1) g4_cp_async16_cg(st + A.dst, A.src + oa);
    else if (A.kind == 2) g4_cp_async8_ca(st + A.dst, A.src + oa);
    const size_t ob = (size_t)(s & 1) * B.odd + (size_t)(s >> 1) * B.pair;
    if (B.kind == 1) g4_cp_async16_cg(st + B.dst, B.src + ob);
    else if (B.kind == 2) g4_cp_async8_ca(st + B.dst, B.src + ob);
    const size_t oc = (size_t)(s & 1) * C.odd + (size_t)(s >> 1) * C.pair;
    if (C.kind == 1) g4_cp_async16_cg(st + C.dst, C.src + oc);
    else if (C.kind == 2) g4_cp_async8_ca(st + C.dst, C.src + oc);
  }
  g4_cp_commit();
}

template <int T, int NW>
__device__ __forceinline__ void g4v_gemv_m16_body(const int8_t* __restrict__ xq, const float2* __restrict__ xs,
                                                  const uint32_t* __restrict__ streams, const __half* __restrict__ s_row,
                                                  float* __restrict__ y, int K, float unit, int blk, uint32_t* ring,
                                                  int rows) {
  typedef G4Tier<T> TR;
  typedef G4VRing16<T> RG;
  constexpr int R = 16;
  constexpr int NST = RG::NST;
  constexpr int CB = TR::SPLIT ? (int)TR::CENTRE : 128;
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  const int nb = K >> 6;
  const int nch = (nb > warp) ? (nb - warp + NW - 1) / NW : 0;
  const int nstage = 2 * nch;
  uint32_t* wring = ring + warp * (NST * RG::STAGE);
  const uint32_t* base = streams + (size_t)blk * (K >> 4) * TR::W;
  const G4VLoad LA = g4v_load<T, NW, R>(lane, base, xq, xs, warp, K, rows);
  const G4VLoad LB = g4v_load<T, NW, R>(lane + 32, base, xq, xs, warp, K, rows);
  const G4VLoad LC = g4v_load<T, NW, R>(lane + 64, base, xq, xs, warp, K, rows);
#pragma unroll
  for (int s = 0; s < NST - 1; ++s) g4v_issue3(wring + s * RG::STAGE, LA, LB, LC, s, nstage);

  const int ti = lane >> 4;
  const int r = lane & 15;
  const G4RowDec d = g4_rowdec<T>(r);
  const float cf = (ti == 0) ? (TR::CENTRE - (float)CB) : 0.f;
  float fa[R] = {};
  int ia[R] = {};
  int slot = 0, wslot = NST - 1;
#pragma unroll 1
  for (int s = 0; s < nstage; ++s) {
    g4_cp_wait<NST - 2>();
    __syncwarp();
    g4v_issue3(wring + wslot * RG::STAGE, LA, LB, LC, s + NST - 1, nstage);
    const uint32_t* stg = wring + slot * RG::STAGE;
    const uint32_t* tile = stg + ti * TR::W;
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
    const int wa = g4_row_step<T, 0>(W0, W1, W2, d, F0, F1, F2);
    const int wb = g4_row_step<T, 1>(W0, W1, W2, d, F0, F1, F2);
    const int wc = g4_row_step<T, 2>(W0, W1, W2, d, F0, F1, F2);
    const int wd = g4_row_step<T, 3>(W0, W1, W2, d, F0, F1, F2);
#pragma unroll
    for (int j = 0; j < R; j++) {
      const uint4 xv = *reinterpret_cast<const uint4*>(stg + G4P8_TPS * TR::W + 8 * j + ti * 4);
      ia[j] = g4_dp4a(wa, (int)xv.x, ia[j]);
      ia[j] = g4_dp4a(wb, (int)xv.y, ia[j]);
      ia[j] = g4_dp4a(wc, (int)xv.z, ia[j]);
      ia[j] = g4_dp4a(wd, (int)xv.w, ia[j]);
      if (s & 1) {
        const float2 sc = *reinterpret_cast<const float2*>(stg + G4P8_TPS * TR::W + 8 * R + 2 * j);
        fa[j] = fmaf(sc.x, fmaf(-cf, sc.y, (float)ia[j]), fa[j]);
        ia[j] = 0;
      }
    }
    slot = (slot + 1 == NST) ? 0 : (slot + 1);
    wslot = (wslot + 1 == NST) ? 0 : (wslot + 1);
  }
  g4_cp_wait<0>();
  __syncthreads();
  float (*red)[16] = reinterpret_cast<float (*)[16]>(ring);
#pragma unroll
  for (int j = 0; j < R; j++) {
    fa[j] += __shfl_xor_sync(0xffffffffu, fa[j], 16);
    if (lane < 16) red[j * NW + warp][lane] = fa[j];
  }
  __syncthreads();
  for (int t = threadIdx.x; t < 16 * rows; t += NW * 32) {
    float acc = 0.f;
#pragma unroll
    for (int w = 0; w < NW; ++w) acc += red[(t / 16) * NW + w][t % 16];
    const int n = blk * 16 + t % 16;
    y[(size_t)(t / 16) * gridDim.x * 16 + n] = acc * unit * __half2float(__ldg(s_row + n));
  }
}

#define G4_VERIFY4_M16(T, NAME) \
extern "C" __global__ void __launch_bounds__(256, 2) gemma4_verify4_m16_##NAME( \
 const int8_t* xq,const float2* xs,const uint32_t* st,const __half* sr,float* y,int K,float unit,int M) { \
  __shared__ __align__(16) uint32_t vsm[8 * G4VRing16<T>::NST * G4VRing16<T>::STAGE]; \
  g4v_gemv_m16_body<T, 8>(xq, xs, st, sr, y, K, unit, blockIdx.x, vsm, M); \
}

G4_VERIFY4_M16(0,t2) G4_VERIFY4_M16(1,t2p5) G4_VERIFY4_M16(2,t3) G4_VERIFY4_M16(3,t3p5)

G4_VERIFY4_M16(4,t4) G4_VERIFY4_M16(5,t5) G4_VERIFY4_M16(6,t6)

#define G4_VERIFYW_M16(T, NAME) \
extern "C" __global__ void __launch_bounds__(512, 1) gemma4_verify_w16_m16_##NAME( \
 const int8_t* xq,const float2* xs,const uint32_t* st,const __half* sr,float* y,int K,float unit,int M) { \
  __shared__ __align__(16) uint32_t vsm[16 * G4VRing16<T>::NST * G4VRing16<T>::STAGE]; \
  g4v_gemv_m16_body<T, 16>(xq, xs, st, sr, y, K, unit, blockIdx.x, vsm, M); \
}

G4_VERIFYW_M16(0,t2) G4_VERIFYW_M16(1,t2p5) G4_VERIFYW_M16(2,t3) G4_VERIFYW_M16(3,t3p5)

G4_VERIFYW_M16(4,t4) G4_VERIFYW_M16(5,t5) G4_VERIFYW_M16(6,t6)

// HD-DEC-BW: 레인당 가중치 16 B 청크를 한 단 앞서 적재(전역 지연 겹침)하고 행 수를 컴파일타임 MM으로 맞춘다.
// 청크 순서·행별 dp4a·FMA 사슬·워프 합은 그대로 → 출력 비트 동일(적재 시점만 이동).
template <int MM>
__device__ __forceinline__ void g4_verify_plain1(const int8_t* xq, const float2* xs, const uint8_t* u8,
                                                 const __half* sr, float* y, int N, int K, int M, int n, int lane) {
  float acc[MM] = {};
  const uint4* wrow = reinterpret_cast<const uint4*>(u8 + (size_t)n * K);
  const int chunks = K / 16;
  uint4 w = lane < chunks ? wrow[lane] : make_uint4(0u, 0u, 0u, 0u);
  for (int c = lane; c < chunks; c += 32) {
    const uint4 wn = (c + 32 < chunks) ? wrow[c + 32] : w;
#pragma unroll
    for (int j = 0; j < MM; j++) if (j < M) {
      const uint4 v = *reinterpret_cast<const uint4*>(xq + j * K + c * 16);
      int a = g4_dp4a(w.x ^ 0x80808080u, v.x, 0);
      a = g4_dp4a(w.y ^ 0x80808080u, v.y, a);
      a = g4_dp4a(w.z ^ 0x80808080u, v.z, a);
      a = g4_dp4a(w.w ^ 0x80808080u, v.w, a);
      acc[j] = fmaf(xs[j * (K / 64) + c / 4].x, (float)a, acc[j]);
    }
    w = wn;
  }
#pragma unroll
  for (int j = 0; j < MM; j++) if (j < M) {
    const float val = g4_warp_sum(acc[j]);
    if (!lane) y[(size_t)j * N + n] = val * __half2float(sr[n]);
  }
}

extern "C" __global__ void __launch_bounds__(256)
gemma4_verify_plain(const int8_t* xq, const float2* xs, const uint8_t* u8,
                    const __half* sr, float* y, int N, int K, int M) {
  const int lane = threadIdx.x % 32, n = blockIdx.x * 8 + threadIdx.x / 32;
  if (n >= N) return;
  switch (M) {
    case 2: g4_verify_plain1<2>(xq, xs, u8, sr, y, N, K, M, n, lane); break;
    case 3: g4_verify_plain1<3>(xq, xs, u8, sr, y, N, K, M, n, lane); break;
    case 4: g4_verify_plain1<4>(xq, xs, u8, sr, y, N, K, M, n, lane); break;
    case 5: g4_verify_plain1<5>(xq, xs, u8, sr, y, N, K, M, n, lane); break;
    case 6: g4_verify_plain1<6>(xq, xs, u8, sr, y, N, K, M, n, lane); break;
    default: g4_verify_plain1<8>(xq, xs, u8, sr, y, N, K, M, n, lane); break;
  }
}

extern "C" __global__ void __launch_bounds__(256)
gemma4_verify_plain_m16(const int8_t* xq, const float2* xs, const uint8_t* u8,
                        const __half* sr, float* y, int N, int K, int M) {
  const int lane = threadIdx.x % 32, n = blockIdx.x * 8 + threadIdx.x / 32;
  if (n >= N) return;
  g4_verify_plain1<16>(xq, xs, u8, sr, y, N, K, M, n, lane);
}

// HD-P3-D: N≤2048 plain8 검증(M=2..8). 이전에는 `gemma4_p8_plain8_w{WPR}`를 grid.y = M으로 실행해 같은 가중치
// 행을 M번 읽었다. 여기서는 레인의 16B 가중치 청크를 한 번 읽고 M행에 곱한다. 레인 청크 배치(c = sub·32 + lane,
// 보폭 32·WPR)·행별 FMA 순서·워프 합·워프 간 합(0 + red[0] + … + red[WPR-1])이 `g4p8_plain8_body<WPR>`와 같아
// M=1 AR과 비트 동일하다.
template <int WPR, int MM>
__device__ __forceinline__ void g4_verify_plain_w(const int8_t* __restrict__ xq, const float2* __restrict__ xs,
                                                  const uint8_t* __restrict__ u8, const __half* __restrict__ s_row,
                                                  float* __restrict__ y, int N, int K, int M, float (*red)[8]) {
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  const int rpb = 8 / WPR;
  const int row = blockIdx.x * rpb + warp / WPR;
  const int sub = warp % WPR;
  float acc[8] = {};
  if (row < N) {
    const uint4* wrow = reinterpret_cast<const uint4*>(u8 + (size_t)row * K);
    const int chunks = K >> 4;
    const int c0 = sub * 32 + lane;
    uint4 w = c0 < chunks ? __ldg(wrow + c0) : make_uint4(0u, 0u, 0u, 0u);
    for (int c = c0; c < chunks; c += 32 * WPR) {
      const uint4 wn = (c + 32 * WPR < chunks) ? __ldg(wrow + c + 32 * WPR) : w;  // 한 단 앞 적재(순서 불변)
#pragma unroll
      for (int j = 0; j < MM; ++j) {
        if (j < M) {
          const uint4 xv = __ldg(reinterpret_cast<const uint4*>(xq + (size_t)j * K) + c);
          int ia = g4_dp4a((int)(w.x ^ 0x80808080u), (int)xv.x, 0);
          ia = g4_dp4a((int)(w.y ^ 0x80808080u), (int)xv.y, ia);
          ia = g4_dp4a((int)(w.z ^ 0x80808080u), (int)xv.z, ia);
          ia = g4_dp4a((int)(w.w ^ 0x80808080u), (int)xv.w, ia);
          acc[j] = fmaf(__ldg(reinterpret_cast<const float*>(xs + (size_t)j * (K >> 6) + (c >> 2))), (float)ia, acc[j]);
        }
      }
      w = wn;
    }
  }
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    acc[j] = g4_warp_sum(acc[j]);
    if (lane == 0) red[warp][j] = acc[j];
  }
  __syncthreads();
  const int t = threadIdx.x;
  if (t < rpb * M) {
    const int r = t % rpb, j = t / rpb;
    const int orow = blockIdx.x * rpb + r;
    if (orow < N) {
      float s = 0.f;
#pragma unroll
      for (int w = 0; w < WPR; ++w) s += red[r * WPR + w][j];
      y[(size_t)j * N + orow] = s * __half2float(__ldg(s_row + orow));
    }
  }
}

#define G4_VERIFY_PLAIN_W(WPR)                                                                         \
  extern "C" __global__ void __launch_bounds__(256) gemma4_verify_plain_w##WPR(                        \
      const int8_t* xq, const float2* xs, const uint8_t* u8, const __half* sr, float* y, int N, int K,  \
      int M) {                                                                                         \
    __shared__ float red[8][8];                                                                        \
    switch (M) {                                                                                       \
      case 2: g4_verify_plain_w<WPR, 2>(xq, xs, u8, sr, y, N, K, M, red); break;                        \
      case 3: g4_verify_plain_w<WPR, 3>(xq, xs, u8, sr, y, N, K, M, red); break;                        \
      case 4: g4_verify_plain_w<WPR, 4>(xq, xs, u8, sr, y, N, K, M, red); break;                        \
      case 5: g4_verify_plain_w<WPR, 5>(xq, xs, u8, sr, y, N, K, M, red); break;                        \
      case 6: g4_verify_plain_w<WPR, 6>(xq, xs, u8, sr, y, N, K, M, red); break;                        \
      default: g4_verify_plain_w<WPR, 8>(xq, xs, u8, sr, y, N, K, M, red); break;                       \
    }                                                                                                  \
  }

G4_VERIFY_PLAIN_W(2)

G4_VERIFY_PLAIN_W(4)

G4_VERIFY_PLAIN_W(8)

template <int WPR>
__device__ __forceinline__ void g4_verify_plain_w_m16(const int8_t* __restrict__ xq, const float2* __restrict__ xs,
                                                      const uint8_t* __restrict__ u8, const __half* __restrict__ s_row,
                                                      float* __restrict__ y, int N, int K, int M, float (*red)[16]) {
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  const int rpb = 8 / WPR;
  const int row = blockIdx.x * rpb + warp / WPR;
  const int sub = warp % WPR;
  float acc[16] = {};
  if (row < N) {
    const uint4* wrow = reinterpret_cast<const uint4*>(u8 + (size_t)row * K);
    const int chunks = K >> 4;
    const int c0 = sub * 32 + lane;
    uint4 w = c0 < chunks ? __ldg(wrow + c0) : make_uint4(0u, 0u, 0u, 0u);
    for (int c = c0; c < chunks; c += 32 * WPR) {
      const uint4 wn = (c + 32 * WPR < chunks) ? __ldg(wrow + c + 32 * WPR) : w;
#pragma unroll
      for (int j = 0; j < 16; ++j) {
        if (j < M) {
          const uint4 xv = __ldg(reinterpret_cast<const uint4*>(xq + (size_t)j * K) + c);
          int ia = g4_dp4a((int)(w.x ^ 0x80808080u), (int)xv.x, 0);
          ia = g4_dp4a((int)(w.y ^ 0x80808080u), (int)xv.y, ia);
          ia = g4_dp4a((int)(w.z ^ 0x80808080u), (int)xv.z, ia);
          ia = g4_dp4a((int)(w.w ^ 0x80808080u), (int)xv.w, ia);
          acc[j] = fmaf(__ldg(reinterpret_cast<const float*>(xs + (size_t)j * (K >> 6) + (c >> 2))), (float)ia, acc[j]);
        }
      }
      w = wn;
    }
  }
#pragma unroll
  for (int j = 0; j < 16; ++j) {
    acc[j] = g4_warp_sum(acc[j]);
    if (lane == 0) red[warp][j] = acc[j];
  }
  __syncthreads();
  for (int t = threadIdx.x; t < rpb * M; t += 256) {
    const int r = t % rpb, j = t / rpb;
    const int orow = blockIdx.x * rpb + r;
    if (orow < N) {
      float s = 0.f;
#pragma unroll
      for (int w = 0; w < WPR; ++w) s += red[r * WPR + w][j];
      y[(size_t)j * N + orow] = s * __half2float(__ldg(s_row + orow));
    }
  }
}

#define G4_VERIFY_PLAIN_W_M16(WPR)                                                                     \
  extern "C" __global__ void __launch_bounds__(256) gemma4_verify_plain_w##WPR##_m16(                  \
      const int8_t* xq, const float2* xs, const uint8_t* u8, const __half* sr, float* y, int N, int K, \
      int M) {                                                                                         \
    __shared__ float red[8][16];                                                                       \
    g4_verify_plain_w_m16<WPR>(xq, xs, u8, sr, y, N, K, M, red);                                       \
  }

G4_VERIFY_PLAIN_W_M16(2)

G4_VERIFY_PLAIN_W_M16(4)

G4_VERIFY_PLAIN_W_M16(8)

// 회전 없는 plain8은 이상치가 분산되지 않는다. K64 부분합마다 AR의 A8 스케일을 적용한다.
extern "C" __global__ void __launch_bounds__(256)
gemma4_plain_k64(const int* parts, const float* scales, const __half* sr, float* y, int stride, int N, int blocks) {
  int n = blockIdx.x*256 + threadIdx.x;
  if (n >= N) return;
  int m = blockIdx.y;
  float acc = 0.f;
  for (int b=0;b<blocks;b++) acc = fmaf(scales[m*blocks+b],(float)parts[(size_t)b*stride+m*N+n],acc);
  y[(size_t)m*N+n] = acc * __half2float(sr[n]);
}

// ───────────── HD-P3-B3: 검증 M>1 MoE 토큰 그룹(고유 전문가 1회 디코드, M=1 AR과 비트 동일) ─────────────
// 1차 실측(nsys 26B 검증 M=8): p8_moe가 (토큰, 슬롯)마다 CTA(R=1)라 같은 전문가 타일을 토큰마다 다시 읽고 디코드한다
// (gate_up 162 µs = AR의 6.9배, down 99 µs). 8토큰의 top-8 합집합(고유 전문가)마다 CTA가 타일을 한 번 디코드하고
// 그 전문가를 고른 토큰 행(<= 8)을 함께 누산한다. 행별 ia/fa 누산·워프 간 축소 순서는 g4p8_gemv_body와 같고
// NW도 AR과 같게 호출한다 → 각 (토큰, 슬롯) 출력이 AR과 비트 동일.

// 행별 top-k 전문가 ids[M][top_k](전문가 < 128)의 합집합(오름차순)과 전문가별 슬롯 목록(토큰 오름차순).
// grid 1, block 128, M·top_k <= 128. glist[u][j] = slot(= token·top_k + k), gcnt[u] = 토큰 수(<= M <= 16).
extern "C" __global__ void __launch_bounds__(128)
gemma4_moe_group(const int* __restrict__ ids, int M, int top_k, int* __restrict__ uids, int* __restrict__ gcnt,
                 int* __restrict__ glist, int* __restrict__ n_uniq) {
  __shared__ int s_e[128];
  __shared__ unsigned bm[4];
  const int tid = threadIdx.x, P = M * top_k;
  if (tid < 4) bm[tid] = 0u;
  if (tid < P) s_e[tid] = ids[tid] & 127;
  __syncthreads();
  if (tid < P) atomicOr(&bm[s_e[tid] >> 5], 1u << (s_e[tid] & 31));
  __syncthreads();
  if (tid < P) {
    const int e = s_e[tid], w = e >> 5;
    bool first = true;
    for (int j = 0; j < tid; ++j) first &= (s_e[j] != e);
    if (first) {
      int rank = __popc(bm[w] & ((1u << (e & 31)) - 1u));
      for (int q = 0; q < w; ++q) rank += __popc(bm[q]);
      int c = 0;
      for (int j = 0; j < P; ++j) {
        if (s_e[j] == e && c < 16) glist[rank * 16 + c++] = j;
      }
      uids[rank] = e;
      gcnt[rank] = c;
    }
  }
  if (tid == 0) *n_uniq = __popc(bm[0]) + __popc(bm[1]) + __popc(bm[2]) + __popc(bm[3]);
}

// g4p8_gemv_body<T, NW, R>와 같은 산술. 행 j의 입력 행 xr[j]·출력 행 yr[j]만 간접(smem, 호출부가 동기화).
template <int T, int NW, int R>
__device__ __forceinline__ void g4p8_gemv_ind(const int8_t* __restrict__ xq, const float2* __restrict__ xs,
                                              const uint32_t* __restrict__ streams, const __half* __restrict__ s_row,
                                              float* __restrict__ y, int N, int K, float unit, int blk,
                                              uint32_t* ring, float (*red)[16], float2* ssc, int rows,
                                              const int* xr, const int* yr, uint4* xbuf, float2* sxs) {
  typedef G4Tier<T> TR;
  typedef G4P8Ring<NW> RG;
  constexpr int NST = RG::NST;
  constexpr int CB = TR::SPLIT ? (int)TR::CENTRE : 128;
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  const int nb = K >> 6;
  const int nch = (nb > warp) ? (nb - warp + NW - 1) / NW : 0;
  const int nstage = 2 * nch;
  uint32_t* wring = ring + warp * RG::WARP_WORDS;
  const uint32_t* base = streams + (size_t)blk * (K >> 4) * TR::W;
  const int8_t* xq0 = xq + (size_t)xr[0] * K;
  const G4P8Lane L = g4p8_lane<T, NW>(base, xq0, warp, lane);
#pragma unroll
  for (int s = 0; s < NST - 1; ++s) g4p8_issue(wring + s * RG::STAGE, L, s, nstage);
  // 그룹 행 R개의 x(K B)·스케일을 smem에 협력 적재(루프 안 전역 동기 로드 제거, 값 동일).
  const int k16 = K >> 4;
  for (int i = threadIdx.x; i < R * k16; i += NW * 32) {
    const int j = i / k16, c = i - j * k16;
    xbuf[i] = __ldg(reinterpret_cast<const uint4*>(xq + (size_t)xr[min(j, rows - 1)] * K) + c);
  }
  for (int i = threadIdx.x; i < R * nb; i += NW * 32) {
    const int j = i / nb, c = i - j * nb;
    sxs[i] = __ldg(xs + (size_t)xr[min(j, rows - 1)] * nb + c);
  }
  (void)ssc;
  __syncthreads();

  const int ti = lane >> 4;
  const int r = lane & 15;
  const G4RowDec d = g4_rowdec<T>(r);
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
    const int wa = g4_row_step<T, 0>(W0, W1, W2, d, F0, F1, F2);
    const int wb = g4_row_step<T, 1>(W0, W1, W2, d, F0, F1, F2);
    const int wc = g4_row_step<T, 2>(W0, W1, W2, d, F0, F1, F2);
    const int wd = g4_row_step<T, 3>(W0, W1, W2, d, F0, F1, F2);
    const int chunk = warp + NW * (s >> 1);
#pragma unroll
    for (int j = 0; j < R; j++) {
      const uint4 xv = xbuf[j * k16 + chunk * 4 + (s & 1) * 2 + ti];
      ia[j] = g4_dp4a(wa, (int)xv.x, ia[j]);
      ia[j] = g4_dp4a(wb, (int)xv.y, ia[j]);
      ia[j] = g4_dp4a(wc, (int)xv.z, ia[j]);
      ia[j] = g4_dp4a(wd, (int)xv.w, ia[j]);
      if (s & 1) {
        const float2 sc = sxs[j * nb + chunk];
        fa[j] = fmaf(sc.x, fmaf(-cf, sc.y, (float)ia[j]), fa[j]);
        ia[j] = 0;
      }
    }
  }
  g4_cp_wait<0>();
#pragma unroll
  for (int j = 0; j < R; j++) {
    fa[j] += __shfl_xor_sync(0xffffffffu, fa[j], 16);
    if (lane < 16) red[j * NW + warp][lane] = fa[j];
  }
  __syncthreads();
  const int t = threadIdx.x;
  if (t < 16 * R && t < 16 * rows) {
    float acc = 0.f;
#pragma unroll
    for (int w = 0; w < NW; ++w) acc += red[(t / 16) * NW + w][t % 16];
    const int n = blk * 16 + t % 16;
    y[(size_t)yr[t / 16] * N + n] = acc * unit * __half2float(__ldg(s_row + n));
  }
}

template <bool SHARED_X, int NW>
__device__ __forceinline__ void g4p8_moeg_body(const int8_t* __restrict__ xq, const float2* __restrict__ xs,
                                               const uint64_t* __restrict__ tb_streams,
                                               const uint64_t* __restrict__ tb_srow,
                                               const uint32_t* __restrict__ tb_tier,
                                               const float* __restrict__ tb_unit, const int* __restrict__ uids,
                                               const int* __restrict__ gcnt, const int* __restrict__ glist,
                                               const int* __restrict__ n_uniq, float* __restrict__ y, int N, int K,
                                               int top_k, uint32_t* ring, float (*red)[16], float2* ssc, int* sxr,
                                               int* syr, uint4* xbuf, float2* sxs) {
  const int u = blockIdx.y, z = blockIdx.z;
  if (u >= *n_uniq) return;  // 블록 균일
  const int e = uids[u], cnt = gcnt[u];
  if (4 * z >= cnt) return;  // 행 그룹 z = 토큰 4z..4z+3(대부분 전문가는 1~2토큰이라 z=1은 거의 비어 있다)
  const int rows = min(4, cnt - 4 * z);
  if (threadIdx.x < 4) {
    const int sl = glist[u * 16 + 4 * z + min((int)threadIdx.x, rows - 1)];
    syr[threadIdx.x] = sl;
    sxr[threadIdx.x] = SHARED_X ? sl / top_k : sl;
  }
  __syncthreads();
  const uint32_t* st = reinterpret_cast<const uint32_t*>(tb_streams[e]);
  const __half* sr = reinterpret_cast<const __half*>(tb_srow[e]);
  const float unit = tb_unit[e];
  const int blk = blockIdx.x;
  // 행 수(대부분 1~2)에 맞춘 R로 실행해 빈 행의 x 적재·dp4a를 없앤다(행별 사슬·축소 순서는 R과 무관 → 비트 동일).
#define G4_MOEG_T(R) \
  switch (tb_tier[e]) { \
    case 0: g4p8_gemv_ind<0, NW, R>(xq, xs, st, sr, y, N, K, unit, blk, ring, red, ssc, rows, sxr, syr, xbuf, sxs); break; \
    case 1: g4p8_gemv_ind<1, NW, R>(xq, xs, st, sr, y, N, K, unit, blk, ring, red, ssc, rows, sxr, syr, xbuf, sxs); break; \
    case 2: g4p8_gemv_ind<2, NW, R>(xq, xs, st, sr, y, N, K, unit, blk, ring, red, ssc, rows, sxr, syr, xbuf, sxs); break; \
    case 3: g4p8_gemv_ind<3, NW, R>(xq, xs, st, sr, y, N, K, unit, blk, ring, red, ssc, rows, sxr, syr, xbuf, sxs); break; \
    case 4: g4p8_gemv_ind<4, NW, R>(xq, xs, st, sr, y, N, K, unit, blk, ring, red, ssc, rows, sxr, syr, xbuf, sxs); break; \
    case 5: g4p8_gemv_ind<5, NW, R>(xq, xs, st, sr, y, N, K, unit, blk, ring, red, ssc, rows, sxr, syr, xbuf, sxs); break; \
    default: g4p8_gemv_ind<6, NW, R>(xq, xs, st, sr, y, N, K, unit, blk, ring, red, ssc, rows, sxr, syr, xbuf, sxs); break; \
  }
  if (rows == 1) { G4_MOEG_T(1) }
  else if (rows == 2) { G4_MOEG_T(2) }
  else { G4_MOEG_T(4) }
#undef G4_MOEG_T
}

// grid = (N/16, M·top_k, 2), block = NW·32 (NW >= 4), K <= MAXK(gu 3072, dn 1024). 고유 전문가 수 밖·행 그룹 밖의
// CTA는 바로 끝난다.
#define G4P8_MOEG_KERNEL(NAME, SHARED, NW, MAXK)                                                        \
  extern "C" __global__ void __launch_bounds__(NW * 32, 1024 / (NW * 32)) gemma4_p8_moeg_##NAME##_w##NW( \
      const int8_t* __restrict__ xq, const float2* __restrict__ xs,                                     \
      const uint64_t* __restrict__ tb_streams, const uint64_t* __restrict__ tb_srow,                    \
      const uint32_t* __restrict__ tb_tier, const float* __restrict__ tb_unit,                          \
      const int* __restrict__ uids, const int* __restrict__ gcnt, const int* __restrict__ glist,         \
      const int* __restrict__ n_uniq, float* __restrict__ y, int N, int K, int top_k) {                 \
    __shared__ __align__(16) uint32_t ring[NW * G4P8Ring<NW>::WARP_WORDS];                              \
    __shared__ float red[4 * NW][16];                                                                  \
    __shared__ int sxr[4], syr[4];                                                                     \
    __shared__ uint4 xbuf[4 * (MAXK / 16)];                                                            \
    __shared__ float2 sxs[4 * (MAXK / 64)];                                                            \
    g4p8_moeg_body<SHARED, NW>(xq, xs, tb_streams, tb_srow, tb_tier, tb_unit, uids, gcnt, glist, n_uniq, \
                               y, N, K, top_k, ring, red, nullptr, sxr, syr, xbuf, sxs);              \
  }

G4P8_MOEG_KERNEL(gu, true, 4, 3072)

G4P8_MOEG_KERNEL(gu, true, 8, 3072)

G4P8_MOEG_KERNEL(gu, true, 16, 3072)

G4P8_MOEG_KERNEL(dn, false, 4, 1024)

G4P8_MOEG_KERNEL(dn, false, 8, 1024)

G4P8_MOEG_KERNEL(dn, false, 16, 1024)

// ───────────── HD-P3-B3: plain8 다행 GEMV 지속형(x smem 상주, gemma4_verify_plain과 비트 동일) ─────────────
// 1차 실측(nsys): 26B·12B 드래프트 헤드(M=7)와 검증 lm_head(M=8)의 gemma4_verify_plain은 625~766 GB/s다. 가중치
// 16 B 청크마다 토큰 x 16 B를 M번 전역(L1)에서 다시 읽는다. CTA를 SM 배수로 고정하고 x(M·K B)·블록 스케일을 시작 시
// smem에 한 번 올린 뒤 워프가 행을 보폭으로 돈다. 행별 레인 청크 배치(c = lane + 32i)·dp4a 사슬·FMA 순서·워프 합은
// gemma4_verify_plain(= g4p8_plain8_body<1>)과 같다 → M=1 AR과 비트 동일. 동적 smem = M·K + M·(K/64)·4 B.
extern "C" __global__ void __launch_bounds__(256)
gemma4_verify_plain_p(const int8_t* __restrict__ xq, const float2* __restrict__ xs, const uint8_t* __restrict__ u8,
                      const __half* __restrict__ sr, float* __restrict__ y, int N, int K, int M) {
  extern __shared__ __align__(16) uint4 g4vp[];
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  const int chunks = K >> 4, nb = K >> 6;
  float* ssx = reinterpret_cast<float*>(g4vp + M * chunks);
  for (int i = threadIdx.x; i < M * chunks; i += 256) g4vp[i] = __ldg(reinterpret_cast<const uint4*>(xq) + i);
  for (int i = threadIdx.x; i < M * nb; i += 256) ssx[i] = __ldg(reinterpret_cast<const float*>(xs + i));
  __syncthreads();
  for (int n = blockIdx.x * 8 + warp; n < N; n += gridDim.x * 8) {
    const uint4* wrow = reinterpret_cast<const uint4*>(u8 + (size_t)n * K);
    float acc[8] = {};
#pragma unroll 2
    for (int c = lane; c < chunks; c += 32) {
      const uint4 w = __ldg(wrow + c);
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        if (j < M) {
          const uint4 v = g4vp[j * chunks + c];
          int a = g4_dp4a(w.x ^ 0x80808080u, v.x, 0);
          a = g4_dp4a(w.y ^ 0x80808080u, v.y, a);
          a = g4_dp4a(w.z ^ 0x80808080u, v.z, a);
          a = g4_dp4a(w.w ^ 0x80808080u, v.w, a);
          acc[j] = fmaf(ssx[j * nb + (c >> 2)], (float)a, acc[j]);
        }
      }
    }
    const float s = __half2float(__ldg(sr + n));
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      if (j < M) {
        const float val = g4_warp_sum(acc[j]);
        if (!lane) y[(size_t)j * N + n] = val * s;
      }
    }
  }
}

extern "C" __global__ void __launch_bounds__(256)
gemma4_verify_plain_p16(const int8_t* __restrict__ xq, const float2* __restrict__ xs, const uint8_t* __restrict__ u8,
                        const __half* __restrict__ sr, float* __restrict__ y, int N, int K, int M) {
  extern __shared__ __align__(16) uint4 g4vp16[];
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  const int chunks = K >> 4, nb = K >> 6;
  float* ssx = reinterpret_cast<float*>(g4vp16 + M * chunks);
  for (int i = threadIdx.x; i < M * chunks; i += 256) g4vp16[i] = __ldg(reinterpret_cast<const uint4*>(xq) + i);
  for (int i = threadIdx.x; i < M * nb; i += 256) ssx[i] = __ldg(reinterpret_cast<const float*>(xs + i));
  __syncthreads();
  for (int n = blockIdx.x * 8 + warp; n < N; n += gridDim.x * 8) {
    const uint4* wrow = reinterpret_cast<const uint4*>(u8 + (size_t)n * K);
    float acc[16] = {};
#pragma unroll 2
    for (int c = lane; c < chunks; c += 32) {
      const uint4 w = __ldg(wrow + c);
#pragma unroll
      for (int j = 0; j < 16; ++j) {
        if (j < M) {
          const uint4 v = g4vp16[j * chunks + c];
          int a = g4_dp4a(w.x ^ 0x80808080u, v.x, 0);
          a = g4_dp4a(w.y ^ 0x80808080u, v.y, a);
          a = g4_dp4a(w.z ^ 0x80808080u, v.z, a);
          a = g4_dp4a(w.w ^ 0x80808080u, v.w, a);
          acc[j] = fmaf(ssx[j * nb + (c >> 2)], (float)a, acc[j]);
        }
      }
    }
    const float s = __half2float(__ldg(sr + n));
#pragma unroll
    for (int j = 0; j < 16; ++j) {
      if (j < M) {
        const float val = g4_warp_sum(acc[j]);
        if (!lane) y[(size_t)j * N + n] = val * s;
      }
    }
  }
}

// 31B ExactBf16 O 투영. 워프당 출력 4개 × 최대 16토큰을 레지스터에 보관한다.
// 가중치 8개를 16 B로 한 번 읽고 모든 토큰에서 재사용한다. 원래 w1 경로의
// 레인별 K 순서(3,2,1,0,7,6,5,4)와 XOR 워프 축약을 그대로 따른다.
extern "C" __global__ void __launch_bounds__(256, 2) gemma4_bf16_gemv_m16(
    const float* __restrict__ x, const uint4* __restrict__ weights, float* __restrict__ y, int m) {
  constexpr int N = 5376, K = 8192, R = 4;
  const int lane = threadIdx.x & 31, row = (blockIdx.x * 8 + threadIdx.x / 32) * R;
  __shared__ float4 xs[2][16][64];
  auto fetch = [&](int step) {
    const int r = threadIdx.x / 64, t = threadIdx.x & 63;
#pragma unroll
    for (int i = 0; i < 16; i += 4) {
      const int token = min(r + i, m - 1);
      g4_cp_async16_cg(&xs[step & 1][r + i][(t >> 1) + 32 * (t & 1)], x + token * K + step * 256 + 4 * t);
    }
    g4_cp_commit();
  };
  fetch(0);
  float a[16][R] = {};
#pragma unroll 1
  for (int k = lane; k < K / 8; k += 32) {
    const int step = k >> 5;
    if (step + 1 < K / 256) fetch(step + 1);
    else g4_cp_commit();
    float w[R][8];
#pragma unroll
    for (int j = 0; j < R; ++j) {
      const uint4 v = __ldg(weights + (row + j) * (K / 8) + k);
      w[j][0] = __uint_as_float(v.x << 16); w[j][1] = __uint_as_float(v.x & 0xffff0000u);
      w[j][2] = __uint_as_float(v.y << 16); w[j][3] = __uint_as_float(v.y & 0xffff0000u);
      w[j][4] = __uint_as_float(v.z << 16); w[j][5] = __uint_as_float(v.z & 0xffff0000u);
      w[j][6] = __uint_as_float(v.w << 16); w[j][7] = __uint_as_float(v.w & 0xffff0000u);
    }
    g4_cp_wait<1>();
    __syncthreads();
#pragma unroll
    for (int r = 0; r < 16; ++r) {
      const float4 u = xs[step & 1][r][lane], v = xs[step & 1][r][32 + lane];
#pragma unroll
      for (int j = 0; j < R; ++j) {
        const float* f = w[j];
        float b = fmaf(f[0], u.x, fmaf(f[1], u.y, fmaf(f[2], u.z, fmaf(f[3], u.w, a[r][j]))));
        a[r][j] = fmaf(f[4], v.x, fmaf(f[5], v.y, fmaf(f[6], v.z, fmaf(f[7], v.w, b))));
      }
    }
    __syncthreads();
  }
#pragma unroll
  for (int r = 0; r < 16; ++r) {
#pragma unroll
    for (int j = 0; j < R; ++j) {
      const float sum = g4_warp_sum(a[r][j]);
      if (lane == 0 && r < m) y[r * N + row + j] = 0.f + sum;
    }
  }
}
