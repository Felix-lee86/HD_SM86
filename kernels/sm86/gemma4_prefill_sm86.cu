// Gemma 4 sm_86 커널 모듈 `gemma4_prefill_sm86` — 청크 프리필(어텐션 제외): 임베딩·SWA KV 1-pass·row_a8/gu_a8·prepare/prepare2·희소 Top-K 선택(sc_*)·q_norm_rope_qa8.
// gemma4_sm86.cu 를 기능별로 분할한 파일(커널 본문·__launch_bounds__ 불변). 공용 정의는 gemma4_common.cuh.
// 호스트는 `Gemma4Kernels::load()`가 gemma4_*_sm86 cubin 전체를 로드하고 커널 이름으로 자동 라우팅한다.

#include "gemma4_common.cuh"

// HD-P3-C 청크 임베딩: lookup_embed_scaled(CPU)와 같은 식 (scale·(u−128))·√H (비트 동일). grid (⌈H/256⌉, M).
extern "C" __global__ void __launch_bounds__(256)
gemma4_embed_rows(const uint8_t* __restrict__ u8, const __half* __restrict__ sc, float* __restrict__ out, int H,
                  float sqrt_h) {
  const int i = blockIdx.x * 256 + threadIdx.x;
  const size_t r = blockIdx.y;
  if (i >= H) return;
  const float v = __half2float(sc[r]) * (float)((int)u8[r * H + i] - 128);
  out[r * H + i] = v * sqrt_h;
}

// HD-PF-2000 청크 SWA K/V 1-Pass: gemma4_qk_norm_rope_f32(K) + gemma4_v_unit_norm_f32(V) + gemma4_kv_append_swa_i8를
// 한 커널로 낸다. 워프 = (행, KV 헤드, K|V), 레인 원소 d = lane + 32j(세 커널과 같은 누산 순서·같은 식) → 셀 바이트 동일.
// head_dim = 256 고정(128원소 양자화 블록 2개 = j 0..3 / 4..7). grid = ceil(M*n_kv*2/4), 128스레드.
extern "C" __global__ void __launch_bounds__(128)
gemma4_kv_swa_fused_i8(const float* __restrict__ k_f32, const float* __restrict__ v_f32,
                       const __nv_bfloat16* __restrict__ kn, const float* __restrict__ cos_compact,
                       const float* __restrict__ sin_compact, uint8_t* __restrict__ kv_slot_base,
                       const int* __restrict__ positions, int M, int n_kv, int rot_pairs, int ring,
                       int64_t cell_bytes, int64_t v_offset, int64_t meta_offset, float eps) {
  constexpr int HD = 256;
  const int lane = threadIdx.x & 31;
  const int wid = blockIdx.x * 4 + (threadIdx.x >> 5);
  if (wid >= M * n_kv * 2) return;  // 워프 균일 가드
  const int is_v = wid & 1, unit = wid >> 1, m = unit / n_kv, h = unit - m * n_kv;
  const int pos = positions[m];
  if (pos < 0) return;  // 워프 균일 가드
  const float* base = (is_v ? v_f32 : k_f32) + ((size_t)m * n_kv + h) * HD;
  float y[8], sq = 0.0f;
#pragma unroll
  for (int j = 0; j < 8; j++) {
    y[j] = base[lane + 32 * j];
    sq = fmaf(y[j], y[j], sq);
  }
  sq = g4_warp_sum(sq);
  const float inv = rsqrtf(sq / (float)HD + eps);
  if (is_v) {
#pragma unroll
    for (int j = 0; j < 8; j++) y[j] *= inv;
  } else {
    const float* cp = cos_compact + (size_t)pos * (size_t)rot_pairs;
    const float* sp = sin_compact + (size_t)pos * (size_t)rot_pairs;
#pragma unroll
    for (int j = 0; j < 4; j++) {
      const int i = lane + 32 * j;
      const float y1 = (y[j] * inv) * g4_bf16_at(kn, i);
      const float y2 = (y[j + 4] * inv) * g4_bf16_at(kn, i + HD / 2);
      if (i < rot_pairs) {
        const float c = cp[i], s = sp[i];
        y[j] = y1 * c - y2 * s;
        y[j + 4] = y2 * c + y1 * s;
      } else {
        y[j] = y1;
        y[j + 4] = y2;
      }
    }
  }
  uint8_t* cell = kv_slot_base + (int64_t)(pos % ring) * cell_bytes;
  int8_t* dst = reinterpret_cast<int8_t*>(cell + (is_v ? v_offset : 0)) + h * HD;
#pragma unroll
  for (int half = 0; half < 2; half++) {
    float mx = 0.0f;
#pragma unroll
    for (int j = 0; j < 4; j++) mx = fmaxf(mx, fabsf(y[half * 4 + j]));
    const float scale = fmaxf(g4_warp_max(mx), 1e-8f) / 127.0f;
#pragma unroll
    for (int j = 0; j < 4; j++) {
      const int q = __float2int_rn(y[half * 4 + j] / scale);
      dst[lane + 32 * (half * 4 + j)] = (int8_t)max(-127, min(127, q));
    }
    if (!lane) {
      const int chunk = (is_v ? n_kv * 2 : 0) + h * 2 + half;
      *reinterpret_cast<__half*>(cell + meta_offset + (int64_t)chunk * 2) = __float2half_rn(scale);
    }
  }
}

// HD-P3-C. 한 CTA가 행 전체를 처리한다. 긴 행은 선행 RHT 출력을 두 번 읽는다.
extern "C" __global__ void __launch_bounds__(256)
gemma4_row_a8(const float* x, const uint32_t* sign, int8_t* q, float* sx, float* sum,
              int K, int rot, float scale, int v2) {
  extern __shared__ float buf[];
  __shared__ float red[8];
  const int row = blockIdx.x, tid = threadIdx.x;
  x += (size_t)row * K;
  q += (size_t)row * K;
  if (rot > 1) {
    for (int i = tid; i < K; i += 256) buf[i] = g4_sign_bit(sign, i) ? -x[i] : x[i];
    __syncthreads();
    g4_fwht_blocks(buf, K, rot);
    x = buf;
  }
  float mx = 0.f;
  for (int i = tid; i < K; i += 256) mx = fmaxf(mx, fabsf(x[i]));
  mx = g4_warp_max(mx);
  if (!(tid & 31)) red[tid >> 5] = mx;
  __syncthreads();
#pragma unroll
  for (int i = 0; i < 8; ++i) mx = fmaxf(mx, red[i]);
  __syncthreads();
  const float inv = mx > 0 ? 127.f / mx : 0.f;
  int total = 0;
  for (int i = tid * 4; i < K; i += 1024) {
    unsigned w = 0;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      int v = __float2int_rn(x[i+j] * inv);
      total += v;
      w |= (v & 255u) << (8*j);
    }
    int dst = g4_a8_col(i, v2);
    *reinterpret_cast<unsigned*>(q + dst) = w;
  }
  float s = g4_block_sum<256>((float)total, red);
  if (!tid) g4_a8_meta(sx, sum, row, mx, scale, s, v2);
}

// HD-P3-C. gemma4_residual_norm_f32(잔차·norm 2단)와 같은 식으로 out을 쓰고, 다음 선형 입력 norm 값은
// 전역 f32로 내보내지 않고(y2_opt가 null이면) 바로 gemma4_row_a8과 같은 부호·FWHT·행 A8로 낸다(비트 동일).
// 청크 행마다 1 CTA, 동적 smem H f32.
extern "C" __global__ void __launch_bounds__(256)
gemma4_residual_norm_a8(const float* __restrict__ x, const __nv_bfloat16* __restrict__ w_bf16, const float* res,
                        const __nv_bfloat16* layer_scalar_bf16_opt, float* out,
                        const __nv_bfloat16* __restrict__ w2_bf16, float* __restrict__ y2_opt,
                        const uint32_t* __restrict__ sign, int8_t* __restrict__ q, float* __restrict__ sx,
                        float* __restrict__ sum, int H, float eps, int rot, float scale, int v2) {
  const int row = blockIdx.x, tid = threadIdx.x;
  const size_t off = (size_t)row * H;
  x += off; res += off; out += off;
  extern __shared__ float g4_fz[];
  __shared__ float sm[8];
  const float inv = g4_rms_inv(x, H, eps, sm);
  const float sc = (layer_scalar_bf16_opt != nullptr) ? __bfloat162float(*layer_scalar_bf16_opt) : 1.0f;
  for (int i = tid; i < H; i += 256) {
    const float normed = (x[i] * inv) * g4_bf16_at(w_bf16, i);
    g4_fz[i] = (res[i] + normed) * sc;
  }
  for (int i = tid; i < H; i += 256) out[i] = g4_fz[i];
  const float inv2 = g4_rms_inv(g4_fz, H, eps, sm);
  for (int i = tid; i < H; i += 256) {
    const float v = (g4_fz[i] * inv2) * g4_bf16_at(w2_bf16, i);
    if (y2_opt != nullptr) y2_opt[off + i] = v;
    g4_fz[i] = (rot > 1 && g4_sign_bit(sign, i)) ? -v : v;
  }
  __syncthreads();
  if (rot > 1) g4_fwht_blocks(g4_fz, H, rot);
  float mx = 0.f;
  for (int i = tid; i < H; i += 256) mx = fmaxf(mx, fabsf(g4_fz[i]));
  mx = g4_warp_max(mx);
  if (!(tid & 31)) sm[tid >> 5] = mx;
  __syncthreads();
#pragma unroll
  for (int i = 0; i < 8; ++i) mx = fmaxf(mx, sm[i]);
  __syncthreads();
  const float iv = mx > 0 ? 127.f / mx : 0.f;
  int total = 0;
  q += off;
  for (int i = tid * 4; i < H; i += 1024) {
    unsigned w = 0;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      int v = __float2int_rn(g4_fz[i + j] * iv);
      total += v;
      w |= (v & 255u) << (8 * j);
    }
    int dst = g4_a8_col(i, v2);
    *reinterpret_cast<unsigned*>(q + dst) = w;
  }
  float s = g4_block_sum<256>((float)total, sm);
  if (!tid) g4_a8_meta(sx, sum, row, mx, scale, s, v2);
}

// 청크 라우터(ExactBf16): y[M,N] = x[M,K]·W[N,K]ᵀ, f32 누산.
// BF16 텐서코어(m16n8k16, f32 누산)로 32토큰×128열 타일을 처리한다. 가중치는 BF16 원본을
// 그대로 A로 쓰고, f32 입력 x는 BF16 hi+lo 두 조각으로 나눠 두 번 누산해 정밀도를 유지한다.
// 계약: N % 16 == 0, K % 32 == 0. grid((N+127)/128, ceil(M/32)), block(256).
namespace g4r {
constexpr int BM = 32, BN = 128, BK = 32, WST = 20, XST = 20, OST = 132;

__device__ __forceinline__ void split_bf2(float a, float b, uint32_t& hi, uint32_t& lo) {
  const __nv_bfloat16 ha = __float2bfloat16_rn(a), hb = __float2bfloat16_rn(b);
  hi = uint32_t(__bfloat16_as_ushort(ha)) | (uint32_t(__bfloat16_as_ushort(hb)) << 16);
  const __nv_bfloat16 la = __float2bfloat16_rn(a - __bfloat162float(ha));
  const __nv_bfloat16 lb = __float2bfloat16_rn(b - __bfloat162float(hb));
  lo = uint32_t(__bfloat16_as_ushort(la)) | (uint32_t(__bfloat16_as_ushort(lb)) << 16);
}

__device__ __forceinline__ void mma_bf16(float (&c)[4], uint32_t a0, uint32_t a1,
                                         uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
}  // namespace g4r

extern "C" __global__ void __launch_bounds__(256, 2)
gemma4_bf16_gemm(const float* __restrict__ x, const __nv_bfloat16* __restrict__ w,
                 float* __restrict__ y, int M, int N, int K) {
  using namespace g4r;
  __shared__ __align__(16) uint32_t sw[BN][WST];
  __shared__ __align__(16) uint32_t sxh[BM][XST], sxl[BM][XST];
  __shared__ __align__(16) float so[BM][OST];
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int g = lane >> 2, t = lane & 3, wm = warp >> 1, wt = warp & 1;
  const int n0 = blockIdx.x * BN, m0 = blockIdx.y * BM;
  float acc[2][2][4] = {};
  for (int k0 = 0; k0 < K; k0 += BK) {
#pragma unroll
    for (int j = 0; j < 2; ++j) {
      const int id = tid + j * 256, row = id >> 2, chunk = id & 3;
      uint4 v = make_uint4(0, 0, 0, 0);
      if (n0 + row < N)
        v = __ldg(reinterpret_cast<const uint4*>(w + (size_t)(n0 + row) * K + k0) + chunk);
      *reinterpret_cast<uint4*>(&sw[row][chunk * 4]) = v;
    }
    {
      const int row = tid >> 3, chunk = tid & 7;
      float4 xv = make_float4(0.f, 0.f, 0.f, 0.f);
      if (m0 + row < M)
        xv = __ldg(reinterpret_cast<const float4*>(x + (size_t)(m0 + row) * K + k0) + chunk);
      uint32_t h0, h1, l0, l1;
      split_bf2(xv.x, xv.y, h0, l0);
      split_bf2(xv.z, xv.w, h1, l1);
      *reinterpret_cast<uint2*>(&sxh[row][chunk * 2]) = make_uint2(h0, h1);
      *reinterpret_cast<uint2*>(&sxl[row][chunk * 2]) = make_uint2(l0, l1);
    }
    __syncthreads();
#pragma unroll
    for (int kb = 0; kb < BK; kb += 16) {
      uint32_t a[2][4];
#pragma unroll
      for (int mt = 0; mt < 2; ++mt) {
        const int r0 = wm * 32 + mt * 16, wc = (kb >> 1) + 2 * t;
        const uint2 v0 = *reinterpret_cast<const uint2*>(&sw[r0 + g][wc]);
        const uint2 v8 = *reinterpret_cast<const uint2*>(&sw[r0 + g + 8][wc]);
        a[mt][0] = v0.x; a[mt][2] = v0.y; a[mt][1] = v8.x; a[mt][3] = v8.y;
      }
#pragma unroll
      for (int nt = 0; nt < 2; ++nt) {
        const int tok = wt * 16 + nt * 8 + g, wc = (kb >> 1) + 2 * t;
        const uint2 bh = *reinterpret_cast<const uint2*>(&sxh[tok][wc]);
        const uint2 bl = *reinterpret_cast<const uint2*>(&sxl[tok][wc]);
#pragma unroll
        for (int mt = 0; mt < 2; ++mt) {
          float part[4] = {};
          mma_bf16(part, a[mt][0], a[mt][1], a[mt][2], a[mt][3], bh.x, bh.y);
          mma_bf16(part, a[mt][0], a[mt][1], a[mt][2], a[mt][3], bl.x, bl.y);
#pragma unroll
          for (int e = 0; e < 4; ++e) acc[mt][nt][e] += part[e];
        }
      }
    }
    __syncthreads();
  }
#pragma unroll
  for (int mt = 0; mt < 2; ++mt) {
    const int r0 = wm * 32 + mt * 16;
#pragma unroll
    for (int nt = 0; nt < 2; ++nt) {
      const int tok0 = wt * 16 + nt * 8 + 2 * t;
      so[tok0][r0 + g] = acc[mt][nt][0];
      so[tok0 + 1][r0 + g] = acc[mt][nt][1];
      so[tok0][r0 + g + 8] = acc[mt][nt][2];
      so[tok0 + 1][r0 + g + 8] = acc[mt][nt][3];
    }
  }
  __syncthreads();
  const int rows = min(BM, M - m0), cols = min(BN, N - n0);
  for (int idx = tid; idx < rows * BN; idx += 256) {
    const int rr = idx >> 7, cc = idx & 127;
    if (cc < cols) y[(size_t)(m0 + rr) * N + n0 + cc] = so[rr][cc];
  }
}

// 청크 FFN 1-Pass 헬퍼(g4_epi4·g4_h128_out·g4_a8_col·g4_a8_meta)는 gemma4_common.cuh(커스텀 GEMM 융합과 공유).

// gate/up INT8 GEMM의 s32 누산 → 에필로그·H128 역회전(pf_rht_out_i8과 같은 식) → GeGLU(gemma4_geglu_f32와
// 같은 식) → down 입력 부호·FWHT(rot) → 행 amax → A8(gemma4_row_a8과 같은 32열 교차 배치, sx에 1/√rot).
// 행당 1 CTA(16워프). 워프는 rot 블록 단위로 연속한 128열 묶음을 맡고, 값은 끝까지 레지스터에 남는다.
// 전역 왕복: 기존 4커널(rht_out×2·GeGLU·rht_in·A8)의 f32 읽기·쓰기 → s32 1회 읽기 + s8 1회 쓰기.
// 워프당 최대 8묶음(값 32개)으로 레지스터를 64개 이하로 묶어 SM당 32워프가 적재와 계산을 겹치게 한다.
#define G4_GU_MAXG 8

template <int NT, typename Scale>
__device__ __forceinline__ void g4_gu_a8(const int* __restrict__ gacc, const int* __restrict__ uacc,
             const float* __restrict__ sx, const float* __restrict__ sq, const Scale* __restrict__ sr_g,
             const Scale* __restrict__ sr_u, const uint32_t* __restrict__ sg_g, const uint32_t* __restrict__ sg_u,
             float unit_g, float unit_u, float corr_g, float corr_u, const uint32_t* __restrict__ dsign,
             int8_t* __restrict__ q, float* __restrict__ osx, float* __restrict__ osq, int K, int rot, float scale) {
  constexpr int NW = NT / 32;
  __shared__ float red[NW];
  const int row = blockIdx.x, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int gpb = rot >> 7, nb = K / rot, bpw = (nb + NW - 1) / NW;
  const int b0 = min(nb, warp * bpw), b1 = min(nb, b0 + bpw);
  const int g0 = b0 * gpb, ng = (b1 - b0) * gpb;  // 워프 균일
  const size_t base = (size_t)row * K;
  constexpr bool v2 = sizeof(Scale) == sizeof(float);
  const float xs = __ldg(sx + row) * (v2 ? 1.f / 127.f : 1.f);
  const float sqr = v2 ? (float)__float_as_int(__ldg(sq + row)) : __ldg(sq + row);
  const float cg = corr_g * sqr, cu = corr_u * sqr;
  float v[G4_GU_MAXG][4];
#pragma unroll
  for (int j = 0; j < G4_GU_MAXG; ++j) {
    v[j][0] = v[j][1] = v[j][2] = v[j][3] = 0.f;
    if (j < ng) {
      const int gi = (g0 + j) * 128 + 4 * lane;
      const int4 a = __ldg(reinterpret_cast<const int4*>(gacc + base + gi));
      const int4 c = __ldg(reinterpret_cast<const int4*>(uacc + base + gi));
      const float4 g = g4_h128_out(g4_epi4(a, xs, cg, sr_g, unit_g, gi), __ldg(sg_g + (gi >> 5)), gi, lane);
      const float4 u = g4_h128_out(g4_epi4(c, xs, cu, sr_u, unit_u, gi), __ldg(sg_u + (gi >> 5)), gi, lane);
      const uint32_t nib = (__ldg(dsign + (gi >> 5)) >> (gi & 31)) & 0xFu;
      const float a0 = g4_gelu_tanh(g.x) * u.x, a1 = g4_gelu_tanh(g.y) * u.y;
      const float a2 = g4_gelu_tanh(g.z) * u.z, a3 = g4_gelu_tanh(g.w) * u.w;
      v[j][0] = nib & 1u ? -a0 : a0;
      v[j][1] = nib & 2u ? -a1 : a1;
      v[j][2] = nib & 4u ? -a2 : a2;
      v[j][3] = nib & 8u ? -a3 : a3;
    }
  }
  // FWHT: 블록 내 위치 p = (j mod gpb)·128 + 4·lane + c. h=1,2 레인 내, h=4..64 레인 간, h≥128 묶음 간.
#pragma unroll
  for (int j = 0; j < G4_GU_MAXG; ++j) {
    float a, b;
    a = v[j][0]; b = v[j][1]; v[j][0] = a + b; v[j][1] = a - b;
    a = v[j][2]; b = v[j][3]; v[j][2] = a + b; v[j][3] = a - b;
    a = v[j][0]; b = v[j][2]; v[j][0] = a + b; v[j][2] = a - b;
    a = v[j][1]; b = v[j][3]; v[j][1] = a + b; v[j][3] = a - b;
  }
#pragma unroll
  for (int s = 0; s < 5; ++s) {
    const float sg = ((lane >> s) & 1) ? -1.0f : 1.0f;
#pragma unroll
    for (int j = 0; j < G4_GU_MAXG; ++j) {
      if (j < ng) {
#pragma unroll
        for (int c = 0; c < 4; ++c) v[j][c] = fmaf(sg, v[j][c], __shfl_xor_sync(0xffffffffu, v[j][c], 1 << s));
      }
    }
  }
#pragma unroll
  for (int hg = 1; hg < G4_GU_MAXG; hg <<= 1) {
    if (hg < gpb) {
#pragma unroll
      for (int j = 0; j < G4_GU_MAXG; ++j) {
        if ((j & hg) == 0 && j + hg < G4_GU_MAXG) {
#pragma unroll
          for (int c = 0; c < 4; ++c) {
            const float a = v[j][c], b = v[j + hg][c];
            v[j][c] = a + b;
            v[j + hg][c] = a - b;
          }
        }
      }
    }
  }
  float mx = 0.f;
#pragma unroll
  for (int j = 0; j < G4_GU_MAXG; ++j)
#pragma unroll
    for (int c = 0; c < 4; ++c) mx = fmaxf(mx, fabsf(v[j][c]));
  mx = g4_warp_max(mx);
  if (!lane) red[warp] = mx;
  __syncthreads();
#pragma unroll
  for (int i = 0; i < NW; ++i) mx = fmaxf(mx, red[i]);
  __syncthreads();
  const float inv = mx > 0 ? 127.f / mx : 0.f;
  int total = 0;
#pragma unroll
  for (int j = 0; j < G4_GU_MAXG; ++j) {
    if (j < ng) {
      const int i = (g0 + j) * 128 + 4 * lane;
      unsigned w = 0;
#pragma unroll
      for (int c = 0; c < 4; ++c) {
        const int t = __float2int_rn(v[j][c] * inv);
        total += t;
        w |= (t & 255u) << (8 * c);
      }
      const int dst = g4_a8_col(i, v2);
      *reinterpret_cast<unsigned*>(q + base + dst) = w;
    }
  }
  const float s = g4_block_sum<NT>((float)total, red);
  if (!tid) g4_a8_meta(osx, osq, row, mx, scale, s, v2);
}

#define G4_GU_A8(NAME, NT, MINB, Scale)                                                                       \
  extern "C" __global__ void __launch_bounds__(NT, MINB) NAME(                                         \
      const int* __restrict__ gacc, const int* __restrict__ uacc, const float* __restrict__ sx,         \
      const float* __restrict__ sq, const Scale* __restrict__ sr_g, const Scale* __restrict__ sr_u,   \
      const uint32_t* __restrict__ sg_g, const uint32_t* __restrict__ sg_u, float unit_g, float unit_u, \
      float corr_g, float corr_u, const uint32_t* __restrict__ dsign, int8_t* __restrict__ q,          \
      float* __restrict__ osx, float* __restrict__ osq, int K, int rot, float scale) {                  \
    g4_gu_a8<NT>(gacc, uacc, sx, sq, sr_g, sr_u, sg_g, sg_u, unit_g, unit_u, corr_g, corr_u, dsign, q, \
                 osx, osq, K, rot, scale);                                                              \
  }

G4_GU_A8(gemma4_gu_a8, 512, 2, __half)

G4_GU_A8(gemma4_gu_a8_w32, 1024, 1, __half)

G4_GU_A8(gemma4_gu_a8_w32_v2, 1024, 1, float)

// 긴 청크용 IMMA 어텐션. 32개 키를 한 번만 변환하고 모든 질의 타일이 공유한다.
// 원본 KV는 그대로 보존한다. Q/K/V 스케일은 각각 128열별이다.
extern "C" __global__ void __launch_bounds__(128)
gemma4_qa8(const float* x, int8_t* q, float* s) {
  __shared__ float sm[4];
  const int i=blockIdx.x*128+threadIdx.x;
  float v=x[i], sc=fmaxf(g4_block_max4(fabsf(v),sm),1e-12f)/127.f;
  const float val=v/sc;
  const int hi=__float2int_rn(val);
  q[i]=hi;
  q[i+gridDim.x*128]=__float2int_rn((val-hi)*127.f);
  if (!threadIdx.x) s[blockIdx.x]=sc;
}

// F=true(HD-P3-C2 V2): K/V를 레인 단편 순서로 저장해 어텐션이 LDG.128로 읽는다. 값·스케일은 F=false와 같다.
// K: kf[j/2][(p&7)*4+w][(p>>3)*2+(j&1)], V: vf[d/128][(d%128)/16][(d&7)*4+(wd&3)][((d%128)/8&1)*2+wd/4].
template<bool F>
__device__ __forceinline__ int g4_kidx(int j, int p, int w) {
  return F ? (((j >> 1) * 32 + (p & 7) * 4 + w) * 8 + (p >> 3) * 2 + (j & 1)) : ((j * 32 + p) * 4 + w);
}

template<bool F>
__device__ __forceinline__ int g4_vidx(int d, int wd) {
  return F ? ((((d >> 7) * 8 + ((d & 127) >> 4)) * 32 + (d & 7) * 4 + (wd & 3)) * 4 + (((d & 127) >> 3) & 1) * 2 + (wd >> 2))
           : (d * 8 + wd);
}

// HD-PF-2000: split 이상 키는 kv2의 선형 임시 셀(kv2 + (t-split)*cell)에서 읽는다(SWA 물리 링을
// window+63행으로 줄이고 청크 새 키를 링 밖에서 팩). TAB이면 타일 b의 첫 키를 tab[h*ntab+b]*32로 고른다
// (전역 희소 접두). 값·스케일 산술은 기존과 같다.
template<int D, bool F = false, bool TAB = false>
__device__ __forceinline__ void g4_prepare(const uint8_t* kv, const __nv_bfloat16* kn,
    const float* cs,const float* sn, G4Pack<D>* pack,int first,int last,int nk,int cap,
    int cell,int vo,int meta,float eps,const uint8_t* kv2,int split,const int* tab,int ntab,
    int pack_base, int tab_base) {
  __shared__ unsigned vv[4][D/4];
  const int w=threadIdx.x/32, l=threadIdx.x%32, h=blockIdx.y;
  int i=blockIdx.x%8, r=i*4+w;
  const int base=TAB?tab[tab_base+h*ntab+blockIdx.x/8]*32:first+blockIdx.x/8*32;
  int t=min(base+r,(unsigned)last);
  G4Pack<D>& tile=pack[(pack_base+blockIdx.x/8)*nk+h];
  const uint8_t* src=t>=split?kv2+(size_t)(t-split)*cell:kv+(size_t)(D==512?t:t%cap)*cell;
  const __half* sc=(const __half*)(src+meta)+h*(D/128);
  const int8_t* raw=(const int8_t*)src+h*D;
  // 키 순열은 QK 누산 레지스터의 두 값씩을 PV의 4바이트 피연산자로 바로 묶기 위한 것이다.
  int p=(r&16)+((r&2)<<2)+((r&12)>>1)+(r&1);
  if constexpr(D==256) {
#pragma unroll
    for(int u=0;u<2;u++) {
      int j=l+u*32;
      (&tile.k[0][0][0])[g4_kidx<F>(j/4,p,j%4)]=((const unsigned*)raw)[j];
      vv[w][j]=((const unsigned*)(raw+vo))[j];
    }
    if(l<2){tile.ks[l][p]=__half2float(sc[l]);tile.vs[l][p]=__half2float(sc[nk*2+l]);}
  } else {
    float z[16],sq=0;
#pragma unroll
    for(int j=0;j<16;j++){
      z[j]=raw[l+j*32]*__half2float(sc[j/4]);
      sq=fmaf(z[j],z[j],sq);
    }
    const float inv=rsqrtf(g4_warp_sum(sq)/512.f+eps);
    float k[16];
#pragma unroll
    for(int j=0;j<8;j++) {
      int d=l+32*j;
      float a=z[j]*inv*g4_bf16_at(kn,d), b=z[j+8]*inv*g4_bf16_at(kn,d+256);
      if(j<2) {
        float co=cs[t*64+d],si=sn[t*64+d];
        k[j]=a*co-b*si; k[j+8]=b*co+a*si;
      } else {k[j]=a; k[j+8]=b;}
    }
#pragma unroll
    for(int u=0;u<4;u++){
      float mx=1e-12f;
#pragma unroll
      for(int j=0;j<4;j++) mx=fmaxf(mx,fabsf(k[u*4+j]));
      float scale=g4_warp_max(mx)/127.f;
      if(!l){tile.ks[u][p]=scale;tile.vs[u][p]=inv*__half2float(sc[u]);}
#pragma unroll
      for(int j=0;j<4;j++) {
        int d=u*128+j*32+l;
        ((int8_t*)&tile.k[0][0][0])[g4_kidx<F>(d/16,p,(d%16)/4)*4+d%4]=__float2int_rn(k[u*4+j]/scale);
      }
      vv[w][l+32*u]=((const unsigned*)raw)[l+32*u];
    }
  }
  __syncthreads();
  if(threadIdx.x<D/4){
    int d=threadIdx.x;
#pragma unroll
    for(int j=0;j<4;j++) {
      unsigned v=0;
#pragma unroll
      for(int a=0;a<4;a++) v|=((vv[a][d]>>(8*j))&255u)<<(8*a);
      (&tile.v[0][0])[g4_vidx<F>(d*4+j,i)]=v;
    }
  }
}

#define G4_PREP(D) \
extern "C" __global__ void __launch_bounds__(128) gemma4_prepare_##D( \
 const uint8_t* kv,const __nv_bfloat16* kn,const float* cs,const float* sn,G4Pack<D>* pack, \
 int first,int last,int nk,int cap,int cell,int vo,int meta,float eps,const uint8_t* kv2,int split) { \
 g4_prepare<D>(kv,kn,cs,sn,pack,first,last,nk,cap,cell,vo,meta,eps,kv2,split,nullptr,0,0,0); }

G4_PREP(256)

G4_PREP(512)

#define G4_PREP2(D) \
extern "C" __global__ void __launch_bounds__(128) gemma4_prepare2_##D( \
 const uint8_t* kv,const __nv_bfloat16* kn,const float* cs,const float* sn,G4Pack<D>* pack, \
 int first,int last,int nk,int cap,int cell,int vo,int meta,float eps,const uint8_t* kv2,int split) { \
 g4_prepare<D,true>(kv,kn,cs,sn,pack,first,last,nk,cap,cell,vo,meta,eps,kv2,split,nullptr,0,0,0); }

G4_PREP2(256)

G4_PREP2(512)

// HD-PF-2000 전역 희소 접두 팩: 타일 b(0..ntab) = tab[h*ntab+b]번째 32키 타일(KV 헤드별 선택).
extern "C" __global__ void __launch_bounds__(128) gemma4_prepare2t_512(
    const uint8_t* kv, const __nv_bfloat16* kn, const float* cs, const float* sn, G4Pack<512>* pack,
    int last, int nk, int cell, int meta, float eps, const int* tab, int ntab) {
  g4_prepare<512, true, true>(kv, kn, cs, sn, pack, 0, last, nk, 1, cell, 0, meta, eps, kv, 0x7fffffff, tab, ntab, 0, 0);
}

// HD-SPARSE-PF-FA2PORT: 블록별 tab[b]를 pack[b] 접두(npre 타일)에 패킹한다.
// grid=(npre*8, nk, B). pack 타일 오프셋 b*npre*nk, tab 오프셋 b*nk*npre.
extern "C" __global__ void __launch_bounds__(128) gemma4_prepare2t_512_v2(
    const uint8_t* kv, const __nv_bfloat16* kn, const float* cs, const float* sn, G4Pack<512>* pack,
    int last, int nk, int cell, int meta, float eps, const int* tab, int ntab, int npre) {
  const int b = blockIdx.z;
  g4_prepare<512, true, true>(kv, kn, cs, sn, pack, 0, last, nk, 1, cell, 0, meta, eps, kv, 0x7fffffff,
                              tab, ntab, b * npre, b * nk * ntab);
}

// 표본 질의 S개(마지막 행부터 stride 간격)의 정규화·RoPE 질의 q = (hi + lo/127)·qs(2-pass와 같은 값)를
// [q | |q|] 1024원소·벡터당 1스케일 int8로 KV 헤드별 행 묶음(행 = s*G + g)에 쓴다. 워프 = (표본, 헤드).
extern "C" __global__ void __launch_bounds__(128)
gemma4_q_sample_512(const int8_t* xq, const float* qs, int8_t* out, float* oscale, int M, int nq, int nk, int S,
                    int stride, int ld) {
  const int lane = threadIdx.x & 31, wid = blockIdx.x * 4 + (threadIdx.x >> 5);
  if (wid >= S * nq) return;  // 워프 균일 가드
  const int s = wid / nq, h = wid % nq, G = nq / nk, kh = h / G, g = h % G;
  const int row = max(0, M - 1 - s * stride);
  const size_t plane = (size_t)M * nq * 512, off = ((size_t)row * nq + h) * 512;
  const float* sc = qs + ((size_t)row * nq + h) * 4;
  float v[16], mx = 1e-20f;
#pragma unroll
  for (int j = 0; j < 16; j++) {
    const int d = lane + 32 * j;
    v[j] = ((float)xq[off + d] + (float)xq[off + d + plane] * (1.f / 127.f)) * sc[d >> 7];
    mx = fmaxf(mx, fabsf(v[j]));
  }
  mx = g4_warp_max(mx);
  const float inv = 127.f / mx;
  int8_t* dst = out + ((size_t)kh * ld + s * G + g) * 1024;
#pragma unroll
  for (int j = 0; j < 16; j++) {
    const int d = lane + 32 * j, q8 = __float2int_rn(v[j] * inv);
    dst[d] = (int8_t)q8;
    dst[512 + d] = (int8_t)abs(q8);
  }
  if (!lane) oscale[kh * ld + s * G + g] = mx / 127.f;
}

__device__ __forceinline__ float g4_block_max256(float v, float* sm) {
  v = g4_warp_max(v);
  if ((threadIdx.x & 31) == 0) sm[threadIdx.x >> 5] = v;
  __syncthreads();
  v = threadIdx.x < 8 ? sm[threadIdx.x] : G4_NEG_BIG;
  if (threadIdx.x < 32) v = g4_warp_max(v);
  return v;
}

// 표본 질의 q(= s*G + g)가 선택으로 볼 수 있는 후보 수: 행 r = max(0, m-1-s*stride)의 16행 묶음 국소 시작 타일
// L0 = max(0, start + (r & ~15) - lw + 1) / 32 앞(어텐션 커널과 같은 식)의 후보 [sink, L0).
__device__ __forceinline__ int g4_sc_nvalid(int q, int G, int m, int stride, int start, int lw, int sink) {
  const int r = max(0, m - 1 - (q / G) * stride);
  return (max(0, start + (r & ~15) - lw + 1) >> 5) - sink;
}

// 표본 질의 q별 유효 후보 최대 점수 M_q = max_t L[q][t]·sq[q]·st[t]. grid=(nqr, nk), 256스레드.
extern "C" __global__ void __launch_bounds__(256)
gemma4_sc_rowmax(const int* L, const float* sq, const float* st, float* mxq, int n, int ldl, int ldq, int ldt, int G,
                 int m, int stride, int start, int lw, int sink) {
  __shared__ float sm[8];
  const int q = blockIdx.x, kh = blockIdx.y;
  const int* row = L + ((size_t)kh * ldq + q) * ldl;
  const float a = sq[kh * ldq + q];
  const float* s = st + (size_t)kh * ldt;
  const int nv = min(n, g4_sc_nvalid(q, G, m, stride, start, lw, sink));
  float mx = G4_NEG_BIG;
  for (int t = threadIdx.x; t < nv; t += 256) mx = fmaxf(mx, (float)row[t] * a * s[t]);
  mx = g4_block_max256(mx, sm);
  if (threadIdx.x == 0) mxq[kh * ldq + q] = mx;
}

// 후보 타일 질량 mass[t] = Σ_q exp(L[q][t]·sq[q]·st[t] - M_q)(t를 선택으로 볼 수 있는 표본 질의만, 거친 어텐션 질량).
// grid=(ceil(n/256), nk), 256스레드.
extern "C" __global__ void __launch_bounds__(256)
gemma4_sc_mass(const int* L, const float* sq, const float* st, const float* mxq, float* mass, int n, int nqr, int ldl,
               int ldq, int ldt, int G, int m, int stride, int start, int lw, int sink) {
  const int t = blockIdx.x * 256 + threadIdx.x, kh = blockIdx.y;
  if (t >= n) return;
  const float b = st[(size_t)kh * ldt + t];
  const int* col = L + (size_t)kh * ldq * ldl + t;
  const float* a = sq + (size_t)kh * ldq;
  const float* mx = mxq + (size_t)kh * ldq;
  float acc = 0.f;
  for (int q = 0; q < nqr; q++)
    if (t < g4_sc_nvalid(q, G, m, stride, start, lw, sink)) acc += __expf((float)col[(size_t)q * ldl] * a[q] * b - mx[q]);
  mass[(size_t)kh * ldt + t] = acc;
}

__device__ __forceinline__ int g4_block_sum1024(int v, int* sm) {
#pragma unroll
  for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
  __syncthreads();
  if ((threadIdx.x & 31) == 0) sm[threadIdx.x >> 5] = v;
  __syncthreads();
  int s = 0;
#pragma unroll
  for (int i = 0; i < 32; i++) s += sm[i];
  return s;
}

// KV 헤드별 상위 k 후보(질량 내림차순, 동점은 앞 인덱스)를 위치 오름차순으로 tab[kh][sink + j] = sink + idx에,
// tab[kh][0..sink) = 0..sink-1(싱크)을 쓴다. n <= k면 후보 전부. grid=(nk), 1024스레드.
extern "C" __global__ void __launch_bounds__(1024)
gemma4_sc_topk(const float* mass, int* tab, int n, int k, int sink, int ldt, int ntab) {
  __shared__ int sm[32];
  const int kh = blockIdx.x, tid = threadIdx.x;
  const unsigned* mv = reinterpret_cast<const unsigned*>(mass + (size_t)kh * ldt);
  int* out = tab + (size_t)kh * ntab;
  for (int i = tid; i < sink; i += 1024) out[i] = i;
  if (n <= k) {
    // 후보 전부. 남는 칸은 후보 끝 타일(sink + n, 모든 행 묶음의 L0 이상이라 어텐션이 쓰지 않음)로 채운다.
    for (int i = tid; i < k; i += 1024) out[sink + i] = sink + min(i, n);
    return;
  }
  // 질량 >= 0이므로 부호 없는 비트 순서 = 실수 순서. count(v >= th) >= k인 최대 th(k번째 값).
  unsigned th = 0;
  for (int bit = 31; bit >= 0; bit--) {
    const unsigned cand = th | (1u << bit);
    int c = 0;
    for (int i = tid; i < n; i += 1024) c += mv[i] >= cand;
    if (g4_block_sum1024(c, sm) >= k) th = cand;
  }
  const int per = (n + 1023) / 1024, lo = min(n, tid * per), hi = min(n, lo + per);
  int gt = 0, eq = 0;
  for (int i = lo; i < hi; i++) {
    gt += mv[i] > th;
    eq += mv[i] == th;
  }
  const int need = k - g4_block_sum1024(gt, sm);  // 동점 중 앞에서부터 need개
  int er = g4_block_excl1024(eq, sm), take = 0;
  for (int i = lo; i < hi; i++) take += mv[i] > th || (mv[i] == th && er++ < need);
  int pos = g4_block_excl1024(take, sm);
  er = g4_block_excl1024(eq, sm);
  for (int i = lo; i < hi; i++)
    if (mv[i] > th || (mv[i] == th && er++ < need)) out[sink + pos++] = sink + i;
}

// ───────────── HD-SPARSE-PF-FA2PORT: 행 블록별 독립 스크리닝 ─────────────
// 블록 b(0..B-1)의 행 범위 [b*qblk, min(m,(b+1)*qblk)). 마지막 블록은 끝(마지막 행)에 정렬해
// 샘플하고, 범위 밖 행은 점수에서 -inf로 마스킹한다(0 패딩 금지).
__device__ __forceinline__ int g4_sp_row(int s, int spb, int B, int m, int qblk) {
  const int b = s / spb, j = s - b * spb;
  const int r0 = b * qblk, r1 = min(m, r0 + qblk), len = max(1, r1 - r0);
  // 표본이 블록 길이 이상이면 중복 없이 균등 분할하고, 마지막 블록은 끝(마지막 행)에 정렬한다.
  if (len >= spb) {
    if (b == B - 1) return r0 + ((j + 1) * len) / spb - 1;
    return r0 + (j * len) / spb;
  }
  return r0 + (j * len) / spb;
}

// 표본 행 row(16행 묶음 기준)가 볼 수 있는 후보 수. 유효하지 않은 행은 -1.
__device__ __forceinline__ int g4_sp_nvalid(int row, int m, int start, int lw, int sink) {
  if (row < 0 || row >= m) return -1;
  const int l0 = max(0, start + (row & ~15) - lw + 1) >> 5;
  return l0 - sink;
}

extern "C" __global__ void __launch_bounds__(128)
gemma4_q_sample_512_v2(const int8_t* xq, const float* qs, int8_t* out, float* oscale, int M, int nq, int nk,
                       int S, int spb, int B, int qblk, int ld) {
  const int lane = threadIdx.x & 31, wid = blockIdx.x * 4 + (threadIdx.x >> 5);
  if (wid >= S * nq) return;
  const int s = wid / nq, h = wid % nq, G = nq / nk, kh = h / G, g = h % G;
  const int row = g4_sp_row(s, spb, B, M, qblk);
  const bool ok = row >= 0 && row < M;
  const size_t plane = (size_t)M * nq * 512;
  const size_t off = ok ? ((size_t)row * nq + h) * 512 : 0;
  const float* sc = qs + ((size_t)(ok ? row : 0) * nq + h) * 4;
  float v[16], mx = 1e-20f;
#pragma unroll
  for (int j = 0; j < 16; j++) {
    const int d = lane + 32 * j;
    v[j] = ok ? ((float)xq[off + d] + (float)xq[off + d + plane] * (1.f / 127.f)) * sc[d >> 7] : 0.f;
    mx = fmaxf(mx, fabsf(v[j]));
  }
  mx = g4_warp_max(mx);
  const float inv = 127.f / mx;
  int8_t* dst = out + ((size_t)kh * ld + s * G + g) * 1024;
#pragma unroll
  for (int j = 0; j < 16; j++) {
    const int d = lane + 32 * j, q8 = __float2int_rn(v[j] * inv);
    dst[d] = (int8_t)q8;
    dst[512 + d] = (int8_t)abs(q8);
  }
  if (!lane) oscale[kh * ld + s * G + g] = ok ? mx / 127.f : 0.f;
}

extern "C" __global__ void __launch_bounds__(256)
gemma4_sc_rowmax_v2(const int* L, const float* sq, const float* st, float* mxq, int n, int ldl, int ldq,
                    int ldt, int lds, int G, int m, int start, int lw, int sink, int spb, int B, int qblk) {
  __shared__ float sm[8];
  const int q = blockIdx.x, kh = blockIdx.y;
  const int s = q / G;
  const int row = g4_sp_row(s, spb, B, m, qblk);
  int nv = g4_sp_nvalid(row, m, start, lw, sink);
  nv = nv < 0 ? 0 : min(n, nv);
  const int* lrow = L + ((size_t)kh * ldq + q) * ldl;
  const float a = sq[kh * ldq + q];
  const float* sr = st + (size_t)kh * lds;
  float mx = G4_NEG_BIG;
  for (int t = threadIdx.x; t < nv; t += 256) mx = fmaxf(mx, (float)lrow[t] * a * sr[t]);
  mx = g4_block_max256(mx, sm);
  if (threadIdx.x == 0) mxq[kh * ldq + q] = (nv > 0) ? mx : G4_NEG_BIG;
}

// 블록 b·KV헤드 kh·Q헤드 gi별 점수: 블록 표본 spb개의 exp 합(각 Q헤드 독립).
extern "C" __global__ void __launch_bounds__(256)
gemma4_sc_block_mass_v2(const int* L, const float* sq, const float* st, const float* mxq, float* score,
                        int n, int S, int spb, int B, int g, int ldl, int ldq, int ldt, int lds, int m, int start,
                        int lw, int sink, int qblk) {
  const int t = blockIdx.x * 256 + threadIdx.x, kh = blockIdx.y;
  if (t >= n) return;
  const int z = blockIdx.z, b = z / g, gi = z - b * g;
  const float bsc = st[(size_t)kh * lds + t];
  float acc = 0.f;
  for (int j = 0; j < spb; ++j) {
    const int s = b * spb + j;
    if (s >= S) break;
    const int row = g4_sp_row(s, spb, B, m, qblk);
    const int nv = g4_sp_nvalid(row, m, start, lw, sink);
    if (t < nv) {
      const int q = s * g + gi;
      const float mx = mxq[(size_t)kh * ldq + q];
      const int lv = L[((size_t)kh * ldq + q) * ldl + t];
      acc = fmaxf(acc, __expf((float)lv * sq[(size_t)kh * ldq + q] * bsc - mx));
    }
  }
  score[(((size_t)kh * B + b) * g + gi) * ldt + t] = acc;
}

// 블록별 선택: 예산 절반 전체 점수순 + 나머지 Q헤드별 순위 라운드로빈 + 헤드 1위 인접 ±1 보강.
// 출력 tab[(b*nk+kh)*ntab + i] = 전역 타일 번호(싱크 0..sink-1, 선택은 오름차순).
extern "C" __global__ void __launch_bounds__(512)
gemma4_sc_topk_blocks(const float* score, int* tab, int n, int k, int sink, int ldt, int ntab,
                      int B, int g, int nk) {
  constexpr int KPH = 16;
  constexpr int MAXG = 32;
  __shared__ float top_sc[MAXG][KPH];
  __shared__ int top_idx[MAXG][KPH];
  __shared__ unsigned seen[1024];
  const int kh = blockIdx.x, b = blockIdx.y, tid = threadIdx.x;
  int* out = tab + ((size_t)b * nk + kh) * ntab;
  if (n <= k) {
    for (int i = tid; i < ntab; i += 512)
      out[i] = (i < sink) ? i : (sink + min(i - sink, n));
    return;
  }
  const float* sc0 = score + ((size_t)kh * B + b) * g * ldt;
  const int nw = (n + 31) >> 5;
  const int warp = tid >> 5, lane = tid & 31;
  // 워프가 Q헤드를 맡아 후보를 1회만 읽고 레지스터 삽입으로 레인 top-16을 만든 뒤 워프 병합한다.
  for (int gi = warp; gi < g; gi += 16) {
    const float* sc = sc0 + (size_t)gi * ldt;
    const int per = (n + 31) >> 5;
    float lv[KPH];
    int li[KPH];
#pragma unroll
    for (int r = 0; r < KPH; ++r) { lv[r] = -INFINITY; li[r] = 0x7fffffff; }
    for (int i = 0; i < per; ++i) {
      const int t = lane + (i << 5);
      if (t >= n) break;
      float v = sc[t];
      int tv = t;
#pragma unroll
      for (int r = 0; r < KPH; ++r) {
        if (v > lv[r] || (v == lv[r] && tv < li[r])) {
          const float sv = lv[r];
          const int st = li[r];
          lv[r] = v;
          li[r] = tv;
          v = sv;
          tv = st;
        }
      }
    }
#pragma unroll 1
    for (int pass = 0; pass < KPH; ++pass) {
      float best = lv[0];
      int bi = li[0];
#pragma unroll
      for (int o = 16; o > 0; o >>= 1) {
        const float ov = __shfl_down_sync(0xffffffffu, best, o);
        const int oi = __shfl_down_sync(0xffffffffu, bi, o);
        if (ov > best || (ov == best && oi < bi)) { best = ov; bi = oi; }
      }
      best = __shfl_sync(0xffffffffu, best, 0);
      bi = __shfl_sync(0xffffffffu, bi, 0);
      if (lane == 0) {
        top_sc[gi][pass] = best;
        top_idx[gi][pass] = (bi == 0x7fffffff) ? 0xFFFF : bi;
        if (bi == 0x7fffffff)
          for (int q = pass + 1; q < KPH; ++q) { top_sc[gi][q] = -INFINITY; top_idx[gi][q] = 0xFFFF; }
      }
      if (bi == 0x7fffffff) break;
      if (li[0] == bi) {
#pragma unroll
        for (int r = 0; r < KPH - 1; ++r) { lv[r] = lv[r + 1]; li[r] = li[r + 1]; }
        lv[KPH - 1] = -INFINITY;
        li[KPH - 1] = 0x7fffffff;
      }
    }
  }
  __syncthreads();
  for (int i = tid; i < nw; i += 512) seen[i] = 0u;
  __syncthreads();
  __shared__ int s_picked;
  __shared__ float s_rv[16];
  __shared__ int s_ri[16];
  if (tid == 0) {
    int picked = 0;
    const int nbr_budget = min(8, k >> 3);
    const int rr_cap = k - nbr_budget;
    const int g_cap = rr_cap >> 1;
    // (1) 전체 점수순 상위
    while (picked < g_cap) {
      float bv = -INFINITY;
      int bh = -1, br = -1, bi = 0x7fffffff;
      for (int h = 0; h < g; ++h) {
        for (int r = 0; r < KPH; ++r) {
          const int idx = top_idx[h][r];
          if (idx == 0xFFFF) continue;
          if ((seen[idx >> 5] >> (idx & 31)) & 1u) continue;
          const float v = top_sc[h][r];
          if (v > bv || (v == bv && idx < bi)) { bv = v; bh = h; br = r; bi = idx; }
        }
      }
      if (bh < 0) break;
      const int idx = top_idx[bh][br];
      (void)br;
      seen[idx >> 5] |= 1u << (idx & 31);
      ++picked;
    }
    // (2) Q헤드별 순위 라운드로빈
    for (int r = 0; r < KPH && picked < rr_cap; ++r) {
      for (int h = 0; h < g && picked < rr_cap; ++h) {
        const int idx = top_idx[h][r];
        if (idx == 0xFFFF) continue;
        const unsigned bit = 1u << (idx & 31);
        if ((seen[idx >> 5] & bit) == 0u) {
          seen[idx >> 5] |= bit;
          ++picked;
        }
      }
    }
    // (3) 각 Q헤드 1위의 인접 ±1 보강
    for (int h = 0; h < g && picked < k; ++h) {
      const int idx = top_idx[h][0];
      if (idx == 0xFFFF) continue;
      const int nb[2] = {idx - 1, idx + 1};
      for (int q = 0; q < 2 && picked < k; ++q) {
        const int v = nb[q];
        if (v < 0 || v >= n) continue;
        const unsigned bit = 1u << (v & 31);
        if ((seen[v >> 5] & bit) == 0u) {
          seen[v >> 5] |= bit;
          ++picked;
        }
      }
    }
    s_picked = picked;
  }
  __syncthreads();
  // 후보 소진 시 폴백: 전체 타일의 헤드별 최댓값을 블록 병렬로 뽑는다(동점은 앞 인덱스).
  while (s_picked < k) {
    float best = -INFINITY;
    int bi = 0x7fffffff;
    for (int t = tid; t < n; t += 512) {
      if ((seen[t >> 5] >> (t & 31)) & 1u) continue;
      float mv = -INFINITY;
      for (int h = 0; h < g; ++h) mv = fmaxf(mv, sc0[(size_t)h * ldt + t]);
      if (mv > best || (mv == best && t < bi)) { best = mv; bi = t; }
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
      const float ov = __shfl_down_sync(0xffffffffu, best, o);
      const int oi = __shfl_down_sync(0xffffffffu, bi, o);
      if (ov > best || (ov == best && oi < bi)) { best = ov; bi = oi; }
    }
    if (lane == 0) { s_rv[warp] = best; s_ri[warp] = bi; }
    __syncthreads();
    if (tid == 0) {
      float bv = s_rv[0];
      int bt = s_ri[0];
      for (int w = 1; w < 16; ++w)
        if (s_rv[w] > bv || (s_rv[w] == bv && s_ri[w] < bt)) { bv = s_rv[w]; bt = s_ri[w]; }
      if (bt < n) seen[bt >> 5] |= 1u << (bt & 31);
      s_picked = bt < n ? s_picked + 1 : k;
    }
    __syncthreads();
  }
  if (tid == 0) {
    for (int i = 0; i < sink; ++i) out[i] = i;
    int pos = 0;
    for (int w = 0; w < nw && pos < k; ++w) {
      unsigned bits = seen[w];
      while (bits != 0u && pos < k) {
        const int bp = __ffs(bits) - 1;
        bits &= bits - 1u;
        const int idx = w * 32 + bp;
        if (idx < n) out[sink + pos++] = sink + idx;
      }
    }
    while (pos < k) out[sink + pos++] = sink + n;
  }
}

// HD-P3-C2 전처리 융합(HD_PF_FUSE_V2=0이면 qk_norm_rope + qa8 분리): 질의 q_norm·RoPE(gemma4_qk_norm_rope_f32와
// 같은 식) 결과를 f32로 쓰지 않고 레지스터에서 바로 128원소 블록 hi/lo A8(gemma4_qa8과 같은 식)로 낸다.
// 워프 = (행, 헤드) 1개. 레인 원소 d = lane+32k(앞 절반)와 d+D/2, 블록 = d/128 → 블록당 레인 4값.
template <int D>
__device__ __forceinline__ void g4_q_norm_rope_qa8(const float* __restrict__ qk, const __nv_bfloat16* __restrict__ nw,
                                                   const float* __restrict__ cs, const float* __restrict__ sn,
                                                   const int* __restrict__ positions, int8_t* __restrict__ q,
                                                   float* __restrict__ s, int M, int n_heads, int rot_pairs, float eps) {
  constexpr int H = D / 2, K = H / 32;
  const int lane = threadIdx.x & 31;
  const int head_idx = blockIdx.x * 4 + (threadIdx.x >> 5);
  if (head_idx >= M * n_heads) return;  // 워프 균일 가드
  const int m = head_idx / n_heads;
  const int pos = positions[m];
  const float* base = qk + (size_t)head_idx * D;
  float a[K], b[K], sq = 0.0f;
#pragma unroll
  for (int k = 0; k < K; k++) a[k] = base[lane + 32 * k];
#pragma unroll
  for (int k = 0; k < K; k++) b[k] = base[lane + 32 * k + H];
  // gemma4_qk_norm_rope_f32와 같은 누산 순서(d = lane, lane+32, ... 전체 D).
#pragma unroll
  for (int k = 0; k < K; k++) sq = fmaf(a[k], a[k], sq);
#pragma unroll
  for (int k = 0; k < K; k++) sq = fmaf(b[k], b[k], sq);
  sq = g4_warp_sum(sq);
  const float inv = rsqrtf(sq / (float)D + eps);
  const float* cp = cs + (size_t)pos * (size_t)rot_pairs;
  const float* sp = sn + (size_t)pos * (size_t)rot_pairs;
#pragma unroll
  for (int k = 0; k < K; k++) {
    const int i = lane + 32 * k;
    const float y1 = (a[k] * inv) * g4_bf16_at(nw, i);
    const float y2 = (b[k] * inv) * g4_bf16_at(nw, i + H);
    if (i < rot_pairs) {
      const float c = cp[i], si = sp[i];
      a[k] = y1 * c - y2 * si;
      b[k] = y2 * c + y1 * si;
    } else {
      a[k] = y1;
      b[k] = y2;
    }
  }
  const size_t plane = (size_t)M * n_heads * D, off = (size_t)head_idx * D;
#pragma unroll
  for (int blk = 0; blk < D / 128; blk++) {
    float v[4], mx = 0.f;
#pragma unroll
    for (int e = 0; e < 4; e++) {
      const int k = (blk % (H / 128)) * 4 + e;
      v[e] = blk < H / 128 ? a[k] : b[k];
      mx = fmaxf(mx, fabsf(v[e]));
    }
    const float sc = fmaxf(g4_warp_max(mx), 1e-12f) / 127.f;
#pragma unroll
    for (int e = 0; e < 4; e++) {
      const float val = v[e] / sc;
      const int hi = __float2int_rn(val);
      const size_t i = off + blk * 128 + e * 32 + lane;
      q[i] = hi;
      q[i + plane] = __float2int_rn((val - hi) * 127.f);
    }
    if (!lane) s[head_idx * (D / 128) + blk] = sc;
  }
}

#define G4_QNRQ(D) \
extern "C" __global__ void __launch_bounds__(128) gemma4_q_norm_rope_qa8_##D( \
 const float* qk, const __nv_bfloat16* nw, const float* cs, const float* sn, const int* positions, int8_t* q, float* s, \
 int M, int n_heads, int rot_pairs, float eps) { \
 g4_q_norm_rope_qa8<D>(qk, nw, cs, sn, positions, q, s, M, n_heads, rot_pairs, eps); }

G4_QNRQ(256)

G4_QNRQ(512)
