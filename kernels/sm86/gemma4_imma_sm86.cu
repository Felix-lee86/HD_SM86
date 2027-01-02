// Gemma 4 sm_86 커널 모듈 `gemma4_imma_sm86` — 청크 프리필 IMMA 어텐션(1-pass/2-pass·희소 Top-K 접두·streaming, gemma4_imma*).
// gemma4_sm86.cu 를 기능별로 분할한 파일(커널 본문·__launch_bounds__ 불변). 공용 정의는 gemma4_common.cuh.
// 호스트는 `Gemma4Kernels::load()`가 gemma4_*_sm86 cubin 전체를 로드하고 커널 이름으로 자동 라우팅한다.

#include "gemma4_common.cuh"

__device__ __forceinline__ float g4_max4(float v){
  v=fmaxf(v,__shfl_xor_sync(0xffffffffu,v,1));
  return fmaxf(v,__shfl_xor_sync(0xffffffffu,v,2));
}

__device__ __forceinline__ float g4_sum4(float v){
  v+=__shfl_xor_sync(0xffffffffu,v,1);
  return v+__shfl_xor_sync(0xffffffffu,v,2);
}

// 워프당 질의 16행 × 키 32행. 512차원은 V를 256열씩 분할하여 누산 레지스터를 제한한다.
template<int D>
__device__ __forceinline__ void g4_imma_attn(const unsigned* q,const float* qs,
 const G4Pack<D>* __restrict__ pack,float* out,int start,int first,int M,int nq,int nk,int window) {
  const int l=threadIdx.x%32,g=l/4,t=l%4;
  const int h=blockIdx.x, kh=h/(nq/nk), row=16*(blockIdx.y*4+threadIdx.x/32);
  if(row>=M) return;
  const int col=blockIdx.z*256;
  float acc[32][4]={}, mx[2]={G4_NEG_BIG,G4_NEG_BIG},den[2]={};
  const int r0=min(row+g,M-1)*nq+h, r1=min(row+g+8,M-1)*nq+h;
  const int end=start+min(M-1,row+15);
  for(int b=D==512?0:max(0,(start+row-window+1-first)/32); first+b*32<=end; b++){
    const G4Pack<D>& tile=pack[b*nk+kh];
    float score[4][4]={};
#pragma unroll 1
    // 질의 A8 반올림 잔차를 한 번 더 IMMA로 합산한다. 저장된 K/V는 바뀌지 않는다.
    for(int pass=0;pass<2*(D/128);pass++){
      int u=pass/2;
      int dot[4][4]={};
#pragma unroll
      for(int z=0;z<4;z++){
        int j=u*8+z*2;
        const unsigned* x=q+j*4+t+(pass%2)*M*nq*(D/4);
        unsigned a=x[r0*(D/4)],c=x[r1*(D/4)],d=x[r0*(D/4)+4],e=x[r1*(D/4)+4];
#pragma unroll
        for(int i=0;i<4;i++) pf_mma_s8(dot[i],a,c,d,e,tile.k[j][i*8+g][t],tile.k[j+1][i*8+g][t]);
      }
#pragma unroll
      for(int i=0;i<4;i++){
#pragma unroll
        for(int j=0;j<4;j++){
          float s=qs[(j<2?r0:r1)*(D/128)+u]*tile.ks[u][i*8+2*t+j%2];
          score[i][j]=fmaf((float)dot[i][j],(pass%2)?s*(1.f/127.f):s,score[i][j]);
        }
      }
    }
    float corr[2];
#pragma unroll
    for(int a=0;a<2;a++){
      int here=start+row+g+8*a;
      float peak=mx[a];
#pragma unroll
      for(int i=0;i<4;i++){
#pragma unroll
        for(int j=0;j<2;j++){
          int key=first+b*32+(i/2)*16+t*4+(i%2)*2+j;
          float& s=score[i][a*2+j];
          if(key>here || key>end || (D==256 && here-key>=window)) s=G4_NEG_BIG;
          peak=fmaxf(peak,s);
        }
      }
      peak=g4_max4(peak);
      corr[a]=__expf(mx[a]-peak); mx[a]=peak;
      float sum=0;
#pragma unroll
      for(int i=0;i<4;i++){
#pragma unroll
        for(int j=0;j<2;j++){
          float& s=score[i][a*2+j];
          s=(s==G4_NEG_BIG)?0.f:__expf(s-peak); sum+=s;
        }
      }
      den[a]=den[a]*corr[a]+g4_sum4(sum);
    }
#pragma unroll
    for(int u=0;u<2;u++){
      unsigned hi[4]={},lo[4]={};
      float scale[2];
#pragma unroll
      for(int a=0;a<2;a++){
        float p[8],best=1e-20f;
#pragma unroll
        for(int i=0;i<8;i++){
          p[i]=score[i/2][2*a+i%2]*tile.vs[col/128+u][(i/2)*8+t*2+i%2];
          best=fmaxf(best,p[i]);
        }
        best=g4_max4(best);
        scale[a]=best/(127.f*127.f);
#pragma unroll
        for(int i=0;i<8;i++){
          float f=p[i]*(127.f/best);
          int hh=__float2int_rn(f),ll=__float2int_rn((f-hh)*127.f);
          hi[(i/4)*2+a]|=(unsigned)hh<<(8*(i%4));
          lo[(i/4)*2+a]|=(ll&255u)<<(8*(i%4));
        }
      }
#pragma unroll
      for(int j=0;j<16;j++){
        const unsigned* v=tile.v[col+u*128+j*8+g];
        int c[4]={},f[4]={};
        pf_mma_s8(c,hi[0],hi[1],hi[2],hi[3],v[t],v[t+4]);
        pf_mma_s8(f,lo[0],lo[1],lo[2],lo[3],v[t],v[t+4]);
#pragma unroll
        for(int i=0;i<4;i++){
          float& dst=acc[16*u+j][i];
          dst=fmaf((float)(127*c[i]+f[i]),scale[i/2],dst*corr[i/2]);
        }
      }
    }
  }
#pragma unroll
  for(int j=0;j<32;j++){
#pragma unroll
    for(int i=0;i<4;i++) if(row+g+(i/2)*8<M) {
      out[(size_t)(i<2?r0:r1)*D+col+8*j+2*t+i%2]=acc[j][i]/den[i/2];
    }
  }
}

#define G4_IMMA(D) \
extern "C" __global__ void __launch_bounds__(128) gemma4_imma_##D( \
 const unsigned* q,const float* qs,const G4Pack<D>* pack,float* out,int start,int first,int M,int nq,int nk,int window) { \
 g4_imma_attn<D>(q,qs,pack,out,start,first,M,nq,nk,window); }

G4_IMMA(256)

G4_IMMA(512)

// HD-P3-C. D=512 전용: 워프 쌍이 질의 16행을 공유한다. 각 워프가 QK의 절반 차원(u=2h, 2h+1)만 계산해
// 부분 점수를 SMEM으로 교환하고(두 워프 모두 p0+p1 → 점수·softmax·P 양자화 비트 동일), PV는 자기 256열만
// 누산한다. z 분할이 QK를 두 번 계산하던 1.5배 MMA를 없앤다. 교환 버퍼는 타일 홀짝 이중 버퍼(배리어 1회).
extern "C" __global__ void __launch_bounds__(128)
gemma4_imma_512s(const unsigned* q, const float* qs, const G4Pack<512>* __restrict__ pack, float* out,
                 int start, int first, int M, int nq, int nk, int window) {
  constexpr int D = 512;
  __shared__ float xch[2][2][2][16][32];  // [쌍][버퍼][절반][값][레인]
  const int l = threadIdx.x % 32, g = l / 4, t = l % 4, w = threadIdx.x / 32, pr = w >> 1, hf = w & 1;
  const int h = blockIdx.x, kh = h / (nq / nk), row = 16 * (blockIdx.y * 2 + pr);
  if (row >= M) return;  // 쌍 균일
  const int col = hf * 256;
  float acc[32][4] = {}, mx[2] = {G4_NEG_BIG, G4_NEG_BIG}, den[2] = {};
  const int r0 = min(row + g, M - 1) * nq + h, r1 = min(row + g + 8, M - 1) * nq + h;
  const int end = start + min(M - 1, row + 15);
  for (int b = 0; first + b * 32 <= end; b++) {
    const G4Pack<D>& tile = pack[b * nk + kh];
    float score[4][4] = {};
#pragma unroll 1
    for (int pass = 4 * hf; pass < 4 * hf + 4; pass++) {
      int u = pass / 2;
      int dot[4][4] = {};
#pragma unroll
      for (int z = 0; z < 4; z++) {
        int j = u * 8 + z * 2;
        const unsigned* x = q + j * 4 + t + (pass % 2) * M * nq * (D / 4);
        unsigned a = x[r0 * (D / 4)], c = x[r1 * (D / 4)], d = x[r0 * (D / 4) + 4], e = x[r1 * (D / 4) + 4];
#pragma unroll
        for (int i = 0; i < 4; i++) pf_mma_s8(dot[i], a, c, d, e, tile.k[j][i * 8 + g][t], tile.k[j + 1][i * 8 + g][t]);
      }
#pragma unroll
      for (int i = 0; i < 4; i++) {
#pragma unroll
        for (int j = 0; j < 4; j++) {
          float s = qs[(j < 2 ? r0 : r1) * (D / 128) + u] * tile.ks[u][i * 8 + 2 * t + j % 2];
          score[i][j] = fmaf((float)dot[i][j], (pass % 2) ? s * (1.f / 127.f) : s, score[i][j]);
        }
      }
    }
#pragma unroll
    for (int i = 0; i < 4; i++)
#pragma unroll
      for (int j = 0; j < 4; j++) xch[pr][b & 1][hf][i * 4 + j][l] = score[i][j];
    asm volatile("bar.sync %0, 64;" ::"r"(1 + pr) : "memory");
#pragma unroll
    for (int i = 0; i < 4; i++)
#pragma unroll
      for (int j = 0; j < 4; j++) {
        const float o = xch[pr][b & 1][hf ^ 1][i * 4 + j][l];
        score[i][j] = hf ? o + score[i][j] : score[i][j] + o;
      }
    float corr[2];
#pragma unroll
    for (int a = 0; a < 2; a++) {
      int here = start + row + g + 8 * a;
      float peak = mx[a];
#pragma unroll
      for (int i = 0; i < 4; i++) {
#pragma unroll
        for (int j = 0; j < 2; j++) {
          int key = first + b * 32 + (i / 2) * 16 + t * 4 + (i % 2) * 2 + j;
          float& s = score[i][a * 2 + j];
          if (key > here || key > end) s = G4_NEG_BIG;
          peak = fmaxf(peak, s);
        }
      }
      peak = g4_max4(peak);
      corr[a] = __expf(mx[a] - peak);
      mx[a] = peak;
      float sum = 0;
#pragma unroll
      for (int i = 0; i < 4; i++) {
#pragma unroll
        for (int j = 0; j < 2; j++) {
          float& s = score[i][a * 2 + j];
          s = (s == G4_NEG_BIG) ? 0.f : __expf(s - peak);
          sum += s;
        }
      }
      den[a] = den[a] * corr[a] + g4_sum4(sum);
    }
#pragma unroll
    for (int u = 0; u < 2; u++) {
      unsigned hi[4] = {}, lo[4] = {};
      float scale[2];
#pragma unroll
      for (int a = 0; a < 2; a++) {
        float p[8], best = 1e-20f;
#pragma unroll
        for (int i = 0; i < 8; i++) {
          p[i] = score[i / 2][2 * a + i % 2] * tile.vs[col / 128 + u][(i / 2) * 8 + t * 2 + i % 2];
          best = fmaxf(best, p[i]);
        }
        best = g4_max4(best);
        scale[a] = best / (127.f * 127.f);
#pragma unroll
        for (int i = 0; i < 8; i++) {
          float f = p[i] * (127.f / best);
          int hh = __float2int_rn(f), ll = __float2int_rn((f - hh) * 127.f);
          hi[(i / 4) * 2 + a] |= (unsigned)hh << (8 * (i % 4));
          lo[(i / 4) * 2 + a] |= (ll & 255u) << (8 * (i % 4));
        }
      }
#pragma unroll
      for (int j = 0; j < 16; j++) {
        const unsigned* v = tile.v[col + u * 128 + j * 8 + g];
        int c[4] = {}, f[4] = {};
        pf_mma_s8(c, hi[0], hi[1], hi[2], hi[3], v[t], v[t + 4]);
        pf_mma_s8(f, lo[0], lo[1], lo[2], lo[3], v[t], v[t + 4]);
#pragma unroll
        for (int i = 0; i < 4; i++) {
          float& dst = acc[16 * u + j][i];
          dst = fmaf((float)(127 * c[i] + f[i]), scale[i / 2], dst * corr[i / 2]);
        }
      }
    }
  }
#pragma unroll
  for (int j = 0; j < 32; j++) {
#pragma unroll
    for (int i = 0; i < 4; i++)
      if (row + g + (i / 2) * 8 < M) out[(size_t)(i < 2 ? r0 : r1) * D + col + 8 * j + 2 * t + i % 2] = acc[j][i] / den[i / 2];
  }
}

// ───────────── HD-P3-C2 어텐션 V2 (HD_PF_ATTN_V2=0이면 위 V1 커널) ─────────────
// 근본 지점: V1은 키 타일(32행)마다 질의 단편을 전역에서 다시 읽었다. 레인 g가 8개 행(행 간격 nq·D B)에
// 흩어져 LDG 1회가 L1 웨이브프런트 8개가 되고, 타일당 질의 단편만 웨이브프런트 512개였다(MMA 128회 대비 L1 포화).
// V2는 워프의 질의 슬라이스(16행 × 64워드, hi/lo 두 평면)를 시작 시 단편 순서로 SMEM에 1회 적재해
// 타일마다 LDS.128 1회(무충돌)로 읽는다. K 단편은 hi/lo 두 MMA가 공유하고 qs는 레지스터에 둔다.
// 정수 내적은 순서 무관이고 FP32 누산(fmaf) 순서는 V1과 같으므로 출력은 V1과 비트 동일하다.
// PL = 적재할 질의 평면 수(2 = hi/lo, 1 = HD-PF-2000 1-pass hi만).
template <int PL = 2>
__device__ __forceinline__ void g4_qfrag_fill(uint4* __restrict__ qf, const unsigned* __restrict__ q, int row,
                                              int M, int nq, int h, int words, int qb, size_t plane) {
  const int l = threadIdx.x % 32;
#pragma unroll 4
  for (int it = 0; it < 32 * PL; it++) {
    const int idx = it * 32 + l, p = idx >> 10, rr = (idx >> 6) & 15, w = idx & 63;
    const unsigned v = q[p * plane + (size_t)(min(row + rr, M - 1) * nq + h) * words + qb + w];
    const int c = w >> 3, t = w & 3, half = (w >> 2) & 1, g = rr & 7;
    reinterpret_cast<unsigned*>(qf)[((p * 8 + c) * 32 + g * 4 + t) * 4 + (rr >> 3) + 2 * half] = v;
  }
  __syncwarp();
}

// 질의 16행 × 키 32행 QK: 128열 블록 u(전역 차원) 두 개를 hi→lo 순서로 누산(V1 pass 순서와 동일).
// 팩은 단편 순서(gemma4_prepare2_*): K 단편 8워드 = LDG.128 2회, ks는 float2.
// HD-PF-2000 ONE: 질의 hi 평면만 쓰는 1-pass QK(정수 MMA 절반). K 저장값·스케일은 같다.
template <int D, bool ONE = false>
__device__ __forceinline__ void g4_qk2(const uint4* __restrict__ qf, const G4Pack<D>& tile, int u0,
                                       const float (&qsr)[2][2], float (&score)[4][4]) {
  const int l = threadIdx.x % 32, t = l % 4;
  const uint4* kf = reinterpret_cast<const uint4*>(&tile.k[0][0][0]);
#pragma unroll 1
  for (int k = 0; k < 2; k++) {
    const int u = u0 + k;
    int dh[4][4] = {}, dl[4][4] = {};
#pragma unroll
    for (int z = 0; z < 4; z++) {
      const int c = u * 4 + z, qc = k * 4 + z;
      const uint4 A = qf[qc * 32 + l];
      const uint4 K0 = kf[(c * 32 + l) * 2], K1 = kf[(c * 32 + l) * 2 + 1];
      const unsigned kb[8] = {K0.x, K0.y, K0.z, K0.w, K1.x, K1.y, K1.z, K1.w};
      if constexpr (ONE) {
#pragma unroll
        for (int i = 0; i < 4; i++) pf_mma_s8(dh[i], A.x, A.y, A.z, A.w, kb[2 * i], kb[2 * i + 1]);
      } else {
        const uint4 B = qf[(8 + qc) * 32 + l];
#pragma unroll
        for (int i = 0; i < 4; i++) {
          pf_mma_s8(dh[i], A.x, A.y, A.z, A.w, kb[2 * i], kb[2 * i + 1]);
          pf_mma_s8(dl[i], B.x, B.y, B.z, B.w, kb[2 * i], kb[2 * i + 1]);
        }
      }
    }
    const float2* ks = reinterpret_cast<const float2*>(tile.ks[u]);
#pragma unroll
    for (int i = 0; i < 4; i++) {
      const float2 kk = ks[i * 4 + t];
#pragma unroll
      for (int j = 0; j < 4; j++) {
        const float s = (k ? qsr[j >> 1][1] : qsr[j >> 1][0]) * (j % 2 ? kk.y : kk.x);
        score[i][j] = fmaf((float)dh[i][j], s, score[i][j]);
        if constexpr (!ONE) score[i][j] = fmaf((float)dl[i][j], s * (1.f / 127.f), score[i][j]);
      }
    }
  }
}

// P(≥0) u8 × V s8 정수 MMA(m16n8k32). 1-pass P는 255단계(부호 없는 8비트)로 양자화한다.
__device__ __forceinline__ void g4_mma_u8s8(int (&c)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                            uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.u8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
               : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
               : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ unsigned g4_pack4(int a, int b, int c, int d) {
  return __byte_perm(__byte_perm(a, b, 0x0040), __byte_perm(c, d, 0x0040), 0x5410);
}

// 마스크·온라인 softmax·P hi/lo 양자화·PV(256열). V1 본문과 같은 식·같은 순서.
// 비트 동일 단축: ① 타일 전체가 인과·창 안이면(워프 균일) 마스크 생략. ② 워프 전체 corr==1이면
// acc*corr(=acc) 생략, 아니면 PV 전에 acc*=corr를 먼저 반올림해 fmaf(x,s,acc*corr)와 같게 한다.
// k0 = 타일 첫 키 위치, pre = 희소 접두 타일(모든 질의보다 앞서 마스크 없음).
// ONE(HD-PF-2000): P를 타일·행·128열 최댓값 기준 u8 1-pass로 양자화해 PV MMA를 절반으로 줄인다.
template <int D, bool SWA, bool ONE = false, bool MM = false>
__device__ __forceinline__ void g4_softmax_pv(const G4Pack<D>& tile, float (&score)[4][4], float (&acc)[32][4],
                                              float (&mx)[2], float (&den)[2], int start, int row, int k0,
                                              bool pre, int end, int window, int col,
                                              const int2* __restrict__ mmg = nullptr, int M = 0) {
  const int l = threadIdx.x % 32, g = l / 4, t = l % 4;
  const bool full = !MM && (pre || (k0 + 31 <= start + row && (!SWA || start + row + 15 - k0 < window)));
  int2 gg = make_int2(0, 0);
  float corr[2];
#pragma unroll
  for (int a = 0; a < 2; a++) {
    const int here = start + row + g + 8 * a;
    if constexpr (MM) gg = mmg[min(row + g + 8 * a, M - 1)];
    float peak = mx[a];
    if (full) {
#pragma unroll
      for (int i = 0; i < 4; i++)
#pragma unroll
        for (int j = 0; j < 2; j++) peak = fmaxf(peak, score[i][a * 2 + j]);
      peak = g4_max4(peak);
      corr[a] = __expf(mx[a] - peak);
      mx[a] = peak;
      float sum = 0;
#pragma unroll
      for (int i = 0; i < 4; i++)
#pragma unroll
        for (int j = 0; j < 2; j++) {
          float& s = score[i][a * 2 + j];
          s = __expf(s - peak);
          sum += s;
        }
      den[a] = den[a] * corr[a] + g4_sum4(sum);
    } else {
#pragma unroll
      for (int i = 0; i < 4; i++) {
#pragma unroll
        for (int j = 0; j < 2; j++) {
          const int key = k0 + (i / 2) * 16 + t * 4 + (i % 2) * 2 + j;
          float& s = score[i][a * 2 + j];
          bool allow_future = false;
          if constexpr (MM) allow_future = (key >= gg.x && key < gg.y);
          if (!allow_future && (key > here || key > end || (SWA && here - key >= window))) s = G4_NEG_BIG;
          peak = fmaxf(peak, s);
        }
      }
      peak = g4_max4(peak);
      corr[a] = __expf(mx[a] - peak);
      mx[a] = peak;
      float sum = 0;
#pragma unroll
      for (int i = 0; i < 4; i++) {
#pragma unroll
        for (int j = 0; j < 2; j++) {
          float& s = score[i][a * 2 + j];
          s = (s == G4_NEG_BIG) ? 0.f : __expf(s - peak);
          sum += s;
        }
      }
      den[a] = den[a] * corr[a] + g4_sum4(sum);
    }
  }
  if (!__all_sync(0xffffffffu, corr[0] == 1.f && corr[1] == 1.f)) {
#pragma unroll
    for (int j = 0; j < 32; j++)
#pragma unroll
      for (int i = 0; i < 4; i++) acc[j][i] *= corr[i / 2];
  }
  const uint4* vf = reinterpret_cast<const uint4*>(&tile.v[0][0]);
#pragma unroll
  for (int u = 0; u < 2; u++) {
    unsigned hi[4], lo[4];
    float scale[2];
    const float2* vs = reinterpret_cast<const float2*>(tile.vs[col / 128 + u]);
#pragma unroll
    for (int a = 0; a < 2; a++) {
      float p[8], best = 1e-20f;
#pragma unroll
      for (int q = 0; q < 4; q++) {
        const float2 vv = vs[q * 4 + t];
        p[2 * q] = score[q][2 * a] * vv.x;
        p[2 * q + 1] = score[q][2 * a + 1] * vv.y;
      }
#pragma unroll
      for (int i = 0; i < 8; i++) best = fmaxf(best, p[i]);
      best = g4_max4(best);
      if constexpr (ONE) {
        scale[a] = best / 255.f;
        int hh[8];
#pragma unroll
        for (int i = 0; i < 8; i++) hh[i] = __float2int_rn(p[i] * (255.f / best));
        hi[a] = g4_pack4(hh[0], hh[1], hh[2], hh[3]);
        hi[2 + a] = g4_pack4(hh[4], hh[5], hh[6], hh[7]);
      } else {
        scale[a] = best / (127.f * 127.f);
        int hh[8], ll[8];
#pragma unroll
        for (int i = 0; i < 8; i++) {
          const float f = p[i] * (127.f / best);
          hh[i] = __float2int_rn(f);
          ll[i] = __float2int_rn((f - hh[i]) * 127.f);
        }
        hi[a] = g4_pack4(hh[0], hh[1], hh[2], hh[3]);
        hi[2 + a] = g4_pack4(hh[4], hh[5], hh[6], hh[7]);
        lo[a] = g4_pack4(ll[0], ll[1], ll[2], ll[3]);
        lo[2 + a] = g4_pack4(ll[4], ll[5], ll[6], ll[7]);
      }
    }
#pragma unroll
    for (int jp = 0; jp < 8; jp++) {
      const uint4 V = vf[((col / 128 + u) * 8 + jp) * 32 + l];
#pragma unroll
      for (int e = 0; e < 2; e++) {
        const unsigned v0 = e ? V.z : V.x, v1 = e ? V.w : V.y;
        if constexpr (ONE) {
          int c[4] = {};
          g4_mma_u8s8(c, hi[0], hi[1], hi[2], hi[3], v0, v1);
#pragma unroll
          for (int i = 0; i < 4; i++) {
            float& dst = acc[16 * u + 2 * jp + e][i];
            dst = fmaf((float)c[i], scale[i / 2], dst);
          }
        } else {
          int c[4] = {}, f[4] = {};
          pf_mma_s8(c, hi[0], hi[1], hi[2], hi[3], v0, v1);
          pf_mma_s8(f, lo[0], lo[1], lo[2], lo[3], v0, v1);
#pragma unroll
          for (int i = 0; i < 4; i++) {
            float& dst = acc[16 * u + 2 * jp + e][i];
            dst = fmaf((float)(127 * c[i] + f[i]), scale[i / 2], dst);
          }
        }
      }
    }
  }
}

template <int D>
__device__ __forceinline__ void g4_attn_store(const float (&acc)[32][4], const float (&den)[2], float* out, int row,
                                              int M, int r0, int r1, int col) {
  const int l = threadIdx.x % 32, g = l / 4, t = l % 4;
#pragma unroll
  for (int j = 0; j < 32; j++) {
#pragma unroll
    for (int i = 0; i < 4; i++)
      if (row + g + (i / 2) * 8 < M) out[(size_t)(i < 2 ? r0 : r1) * D + col + 8 * j + 2 * t + i % 2] = acc[j][i] / den[i / 2];
  }
}

// D=256(SWA): 워프 = 질의 16행 × 256열 전부. grid=(nq, M/64), 128스레드.
template <bool ONE, bool MM = false>
__device__ __forceinline__ void g4_imma2_256(const unsigned* q, const float* qs, const G4Pack<256>* __restrict__ pack,
                                             float* out, int start, int first, int M, int nq, int nk, int window,
                                             const int2* __restrict__ mmg = nullptr,
                                             const int* __restrict__ mm_lo = nullptr,
                                             const int* __restrict__ mm_hi = nullptr) {
  constexpr int D = 256, PL = ONE ? 1 : 2;
  __shared__ uint4 qfs[4][PL * 8 * 32];
  const int l = threadIdx.x % 32, g = l / 4, w = threadIdx.x / 32;
  const int h = blockIdx.x, kh = h / (nq / nk), row = 16 * (blockIdx.y * 4 + w);
  if (row >= M) return;
  const int r0 = min(row + g, M - 1) * nq + h, r1 = min(row + g + 8, M - 1) * nq + h;
  g4_qfrag_fill<PL>(qfs[w], q, row, M, nq, h, D / 4, 0, (size_t)M * nq * (D / 4));
  const float qsr[2][2] = {{qs[r0 * 2], qs[r0 * 2 + 1]}, {qs[r1 * 2], qs[r1 * 2 + 1]}};
  float acc[32][4] = {}, mx[2] = {G4_NEG_BIG, G4_NEG_BIG}, den[2] = {};
  const int end = MM ? mm_hi[row >> 4] - 1 : start + min(M - 1, row + 15);
  const int scan0 = MM ? mm_lo[row >> 4] : start + row - window + 1;
  for (int b = max(0, (scan0 - first) / 32); first + b * 32 <= end; b++) {
    const G4Pack<D>& tile = pack[b * nk + kh];
    float score[4][4] = {};
    g4_qk2<D, ONE>(qfs[w], tile, 0, qsr, score);
    g4_softmax_pv<D, true, ONE, MM>(tile, score, acc, mx, den, start, row, first + b * 32, false, end, window, 0, mmg, M);
  }
  g4_attn_store<D>(acc, den, out, row, M, r0, r1, 0);
}

extern "C" __global__ void __launch_bounds__(128)
gemma4_imma2_256(const unsigned* q, const float* qs, const G4Pack<256>* __restrict__ pack, float* out,
                 int start, int first, int M, int nq, int nk, int window) {
  g4_imma2_256<false>(q, qs, pack, out, start, first, M, nq, nk, window);
}

// HD-PF-2000: SWA 1-pass(QK hi 평면 + P u8). 같은 팩·같은 질의 A8 버퍼를 쓴다.
extern "C" __global__ void __launch_bounds__(128)
gemma4_imma1_256(const unsigned* q, const float* qs, const G4Pack<256>* __restrict__ pack, float* out,
                 int start, int first, int M, int nq, int nk, int window) {
  g4_imma2_256<true>(q, qs, pack, out, start, first, M, nq, nk, window);
}

// 이미지 그룹 양방향 마스크(MM) SWA 변형: 그룹 경계는 mmg, 블록 스캔 범위는 mm_lo/mm_hi.
extern "C" __global__ void __launch_bounds__(128)
gemma4_imma1_256_mm(const unsigned* q, const float* qs, const G4Pack<256>* __restrict__ pack, float* out,
                    int start, int first, int M, int nq, int nk, int window, const int2* __restrict__ mmg,
                    const int* __restrict__ mm_lo, const int* __restrict__ mm_hi) {
  g4_imma2_256<true, true>(q, qs, pack, out, start, first, M, nq, nk, window, mmg, mm_lo, mm_hi);
}

extern "C" __global__ void __launch_bounds__(128)
gemma4_imma2_256_mm(const unsigned* q, const float* qs, const G4Pack<256>* __restrict__ pack, float* out,
                    int start, int first, int M, int nq, int nk, int window, const int2* __restrict__ mmg,
                    const int* __restrict__ mm_lo, const int* __restrict__ mm_hi) {
  g4_imma2_256<false, true>(q, qs, pack, out, start, first, M, nq, nk, window, mmg, mm_lo, mm_hi);
}

// D=512(Global): 워프 쌍이 질의 16행 공유, 각 워프는 QK 절반(블록 2hf, 2hf+1)과 자기 256열 PV.
// 부분 점수는 SMEM 이중 버퍼로 교환(p0+p1, gemma4_imma_512s와 같은 순서).
// HD-PF-2000: ONE = 1-pass(QK hi + P u8). SPARSE = 행 묶음(16행, 첫 위치 p0)마다 국소 시작 타일
// L0 = max(0, p0 - lw + 1) / 32를 두고, 팩 앞 npre개 접두(싱크 + 선택, tab 오름차순) 중 L0 앞 타일(마스크 없음)과
// 국소 타일 L0..마지막 키 타일(팩 인덱스 npre + ti - first/32, 인과 마스크)만 본다. 행당 키 ≈ 싱크 + 선택 + lw.
template <bool Stream, bool ONE = false, bool SPARSE = false, bool BLK = false, bool MM = false>
__device__ __forceinline__ void g4_imma2_512s(const unsigned* q, const float* qs,
    const G4Pack<512>* __restrict__ pack, float* out, int start, int first, int M, int nq, int nk,
    int window, int last, float2* state, int npre = 0, const int* tab = nullptr, int lw = 0,
    int sp_B = 1, int sp_qblk = 1, const int2* __restrict__ mmg = nullptr,
    const int* __restrict__ mm_lo = nullptr, const int* __restrict__ mm_hi = nullptr) {
  (void)mm_lo;
  constexpr int D = 512, PL = ONE ? 1 : 2;
  __shared__ uint4 qfs[4][PL * 8 * 32];
  __shared__ float xch[2][2][2][16][32];  // [쌍][버퍼][절반][값][레인]
  const int l = threadIdx.x % 32, g = l / 4, w = threadIdx.x / 32, pr = w >> 1, hf = w & 1;
  const int h = blockIdx.x, kh = h / (nq / nk), row = 16 * (blockIdx.y * 2 + pr);
  if (row >= M) return;  // 쌍 균일
  const int col = hf * 256;
  const int r0 = min(row + g, M - 1) * nq + h, r1 = min(row + g + 8, M - 1) * nq + h;
  g4_qfrag_fill<PL>(qfs[w], q, row, M, nq, h, D / 4, hf * 64, (size_t)M * nq * (D / 4));
  const float qsr[2][2] = {{qs[r0 * 4 + 2 * hf], qs[r0 * 4 + 2 * hf + 1]}, {qs[r1 * 4 + 2 * hf], qs[r1 * 4 + 2 * hf + 1]}};
  float acc[32][4] = {}, mx[2] = {G4_NEG_BIG, G4_NEG_BIG}, den[2] = {};
  const int row_end = start + min(M - 1, row + 15);
  const int end = Stream ? min(row_end, last) : (MM ? mm_hi[row >> 4] - 1 : row_end);
  if constexpr (Stream) {
    if (first > end) return;  // 이 쌍은 앞 블록에서 이미 정규화했다.
    if (first != 0) {
#pragma unroll
      for (int a = 0; a < 2; a++) {
        const int r = a ? r1 : r0;
        const float2 prev = state[r];
        mx[a] = prev.x;
        den[a] = prev.y;
#pragma unroll
        for (int j = 0; j < 32; j++) {
          const float2 v = reinterpret_cast<const float2*>(out + (size_t)r * D + col)[4 * j + l % 4];
          acc[j][2 * a] = v.x;
          acc[j][2 * a + 1] = v.y;
        }
      }
    }
  }
  int np = 0, l0 = first >> 5, poff = 0, base_pre = 0, base_loc = npre;
  if constexpr (SPARSE) {
    l0 = max(0, start + row - lw + 1) >> 5;
    int blk = 0;
    if constexpr (BLK) {
      blk = row / sp_qblk;
      base_pre = blk * npre;
      base_loc = sp_B * npre;
    }
    const int* tb = tab + (BLK ? blk * nk + kh : kh) * npre;
    while (np < npre && tb[np] < l0) np++;  // 워프 쌍 균일
    poff = base_loc + l0 - (first >> 5);
  }
  // 연속 경로: 타일 b의 첫 키 = first + 32b(기존과 같다). 희소: 접두 b < np, 국소 타일 l0 + (b - np).
  const int nb = SPARSE ? np + (end >> 5) - l0 + 1 : (end - first) / 32 + 1;  // end >= first(스트림은 위에서 반환)
  for (int b = 0; b < nb; b++) {
    const bool pre = SPARSE && b < np;
    const G4Pack<D>& tile = pack[(SPARSE ? (pre ? base_pre + b : poff + b - np) : b) * nk + kh];
    float score[4][4] = {};
    g4_qk2<D, ONE>(qfs[w], tile, 2 * hf, qsr, score);
#pragma unroll
    for (int i = 0; i < 4; i++)
#pragma unroll
      for (int j = 0; j < 4; j++) xch[pr][b & 1][hf][i * 4 + j][l] = score[i][j];
    asm volatile("bar.sync %0, 64;" ::"r"(1 + pr) : "memory");
#pragma unroll
    for (int i = 0; i < 4; i++)
#pragma unroll
      for (int j = 0; j < 4; j++) {
        const float o = xch[pr][b & 1][hf ^ 1][i * 4 + j][l];
        score[i][j] = hf ? o + score[i][j] : score[i][j] + o;
      }
    const int k0 = SPARSE ? (l0 + b - np) * 32 : first + b * 32;
    g4_softmax_pv<D, false, ONE, MM>(tile, score, acc, mx, den, start, row, k0, pre, end, window, col, mmg, M);
  }
  if constexpr (Stream) {
    if (last < row_end) {
      // 32행 경계에서만 중단한다. 다음 팩의 첫 타일도 같은 mx 기준으로 보정한다.
#pragma unroll
      for (int a = 0; a < 2; a++) {
        if (row + g + 8 * a >= M) continue;
        const int r = a ? r1 : r0;
        // 유효 행만 다시 색인해 상태 주소 두 개가 타일 루프 내내 살아 있지 않게 한다.
        if (!hf && l % 4 == 0) state[(row + g + 8 * a) * nq + h] = make_float2(mx[a], den[a]);
#pragma unroll
        for (int j = 0; j < 32; j++)
          reinterpret_cast<float2*>(out + (size_t)r * D + col)[4 * j + l % 4] =
              make_float2(acc[j][2 * a], acc[j][2 * a + 1]);
      }
      return;
    }
  }
  g4_attn_store<D>(acc, den, out, row, M, r0, r1, col);
}

extern "C" __global__ void __launch_bounds__(128)
gemma4_imma2_512s(const unsigned* q, const float* qs, const G4Pack<512>* __restrict__ pack, float* out,
                  int start, int first, int M, int nq, int nk, int window) {
  g4_imma2_512s<false>(q, qs, pack, out, start, first, M, nq, nk, window, 0, nullptr);
}

extern "C" __global__ void __launch_bounds__(128)
gemma4_imma2_512s_stream(const unsigned* q, const float* qs, const G4Pack<512>* pack, float* out,
                         int start, int first, int M, int nq, int nk, int window, int last, float2* state) {
  g4_imma2_512s<true>(q, qs, pack, out, start, first, M, nq, nk, window, last, state);
}

// ───────────── HD-PF-2000 전역 1-pass·희소 프리필 어텐션 ─────────────
extern "C" __global__ void __launch_bounds__(128)
gemma4_imma1_512s(const unsigned* q, const float* qs, const G4Pack<512>* __restrict__ pack, float* out,
                  int start, int first, int M, int nq, int nk, int window) {
  g4_imma2_512s<false, true>(q, qs, pack, out, start, first, M, nq, nk, window, 0, nullptr);
}

// 이미지 그룹 양방향 마스크(MM) Global 변형.
extern "C" __global__ void __launch_bounds__(128)
gemma4_imma1_512s_mm(const unsigned* q, const float* qs, const G4Pack<512>* __restrict__ pack, float* out,
                     int start, int first, int M, int nq, int nk, int window, const int2* __restrict__ mmg,
                     const int* __restrict__ mm_lo, const int* __restrict__ mm_hi) {
  g4_imma2_512s<false, true, false, false, true>(q, qs, pack, out, start, first, M, nq, nk, window, 0,
                                                 nullptr, 0, nullptr, 0, 0, 0, mmg, mm_lo, mm_hi);
}

extern "C" __global__ void __launch_bounds__(128)
gemma4_imma2_512s_mm(const unsigned* q, const float* qs, const G4Pack<512>* __restrict__ pack, float* out,
                     int start, int first, int M, int nq, int nk, int window, const int2* __restrict__ mmg,
                     const int* __restrict__ mm_lo, const int* __restrict__ mm_hi) {
  g4_imma2_512s<false, false, false, false, true>(q, qs, pack, out, start, first, M, nq, nk, window, 0,
                                                  nullptr, 0, nullptr, 0, 0, 0, mmg, mm_lo, mm_hi);
}

extern "C" __global__ void __launch_bounds__(128)
gemma4_imma1_512s_stream(const unsigned* q, const float* qs, const G4Pack<512>* pack, float* out,
                         int start, int first, int M, int nq, int nk, int window, int last, float2* state) {
  g4_imma2_512s<true, true>(q, qs, pack, out, start, first, M, nq, nk, window, last, state);
}

// 팩 = [npre 접두 타일(싱크 + 선택, tab[kh][0..npre) 오름차순)] + [first부터 연속 국소 타일]. grid=(nq, M/32).
extern "C" __global__ void __launch_bounds__(128)
gemma4_imma1_512s_sparse(const unsigned* q, const float* qs, const G4Pack<512>* __restrict__ pack, float* out,
                         int start, int first, int M, int nq, int nk, int window, int npre, const int* tab, int lw) {
  g4_imma2_512s<false, true, true>(q, qs, pack, out, start, first, M, nq, nk, window, 0, nullptr, npre, tab, lw);
}

// HD-SPARSE-PF-FA2PORT: 행 블록 b=row/qblk마다 독립 tab[b]·pack[b] 접두를 읽는다. 국소팩은 B*npre 뒤.
extern "C" __global__ void __launch_bounds__(128)
gemma4_imma1_512s_sparse_v2(const unsigned* q, const float* qs, const G4Pack<512>* __restrict__ pack, float* out,
                            int start, int first, int M, int nq, int nk, int window, int npre, const int* tab,
                            int lw, int B, int qblk) {
  g4_imma2_512s<false, true, true, true>(q, qs, pack, out, start, first, M, nq, nk, window, 0, nullptr,
                                         npre, tab, lw, B, qblk);
}

// 희소 후보 타일 요약: 정규화·p-RoPE 후 32키의 차원별 [중앙 (mx+mn)/2 | alpha·반경 (mx-mn)/2] 1024원소를
// 타일당 1스케일 int8로 낸다(질의 [q | |q|]와의 내적 = q·mid + alpha·|q|·rad, alpha=1이면 최대 점수 상한).
// K 재구성 식은 g4_prepare<512>와 같다. grid=(타일 수, nk), 128스레드(워프당 키 8개).
extern "C" __global__ void __launch_bounds__(128)
gemma4_tile_sum_512(const uint8_t* kv, const __nv_bfloat16* kn, const float* cs, const float* sn, int8_t* sum,
                    float* sscale, int t0, int ldt, int cell, int meta, float eps, float alpha) {
  __shared__ float pmn[4][16][32], pmx[4][16][32], psum[4][16][32];
  const int w = threadIdx.x >> 5, l = threadIdx.x & 31, h = blockIdx.y, tile = t0 + blockIdx.x;
  float mn[16], mx[16], sm[16];
#pragma unroll
  for (int j = 0; j < 16; j++) {
    mn[j] = 3.402823466e+38F;
    mx[j] = G4_NEG_BIG;
    sm[j] = 0.f;
  }
  for (int r = w; r < 32; r += 4) {
    const int t = tile * 32 + r;
    const uint8_t* src = kv + (size_t)t * cell;
    const __half* sc = (const __half*)(src + meta) + h * 4;
    const int8_t* raw = (const int8_t*)src + h * 512;
    float z[16], sq = 0;
#pragma unroll
    for (int j = 0; j < 16; j++) {
      z[j] = raw[l + j * 32] * __half2float(sc[j / 4]);
      sq = fmaf(z[j], z[j], sq);
    }
    const float inv = rsqrtf(g4_warp_sum(sq) / 512.f + eps);
#pragma unroll
    for (int j = 0; j < 8; j++) {
      const int d = l + 32 * j;
      const float a = z[j] * inv * g4_bf16_at(kn, d), b = z[j + 8] * inv * g4_bf16_at(kn, d + 256);
      float ka = a, kb = b;
      if (j < 2) {
        const float co = cs[t * 64 + d], si = sn[t * 64 + d];
        ka = a * co - b * si;
        kb = b * co + a * si;
      }
      mn[j] = fminf(mn[j], ka);
      mx[j] = fmaxf(mx[j], ka);
      mn[j + 8] = fminf(mn[j + 8], kb);
      mx[j + 8] = fmaxf(mx[j + 8], kb);
      sm[j] += ka;
      sm[j + 8] += kb;
    }
  }
#pragma unroll
  for (int j = 0; j < 16; j++) {
    pmn[w][j][l] = mn[j];
    pmx[w][j][l] = mx[j];
    psum[w][j][l] = sm[j];
  }
  __syncthreads();
  if (w) return;
  float v[32], amax = 1e-20f;
#pragma unroll
  for (int j = 0; j < 16; j++) {
    const float a = fminf(fminf(pmn[0][j][l], pmn[1][j][l]), fminf(pmn[2][j][l], pmn[3][j][l]));
    const float b = fmaxf(fmaxf(pmx[0][j][l], pmx[1][j][l]), fmaxf(pmx[2][j][l], pmx[3][j][l]));
    v[j] = 0.5f * (a + b);
    v[16 + j] = alpha * 0.5f * (b - a);
    amax = fmaxf(amax, fmaxf(fabsf(v[j]), v[16 + j]));
  }
  amax = g4_warp_max(amax);
  const float inv = 127.f / amax;
  int8_t* dst = sum + ((size_t)h * ldt + blockIdx.x) * 1024;
#pragma unroll
  for (int j = 0; j < 16; j++) {
    dst[l + 32 * j] = (int8_t)__float2int_rn(v[j] * inv);
    dst[512 + l + 32 * j] = (int8_t)__float2int_rn(v[16 + j] * inv);
  }
  if (!l) sscale[h * ldt + blockIdx.x] = amax / 127.f;
}
