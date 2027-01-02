// Gemma-4 27층 ViT Zero-VRAM 실행기 보조 커널(sm_86).
// 수학 계약: transformers.models.gemma4.modeling_gemma4 (Gemma4VisionModel) 100% 일치.
// - hidden=1152, inter=4304, heads=16, hd=72, patch=16, pooling=3, eps=1e-6, rope_theta=100
// - attention scaling = 1.0 (1/sqrt(72) 아님!)
// - q_norm/k_norm weight 있음, v_norm weight 없음(with_scale=False)
// - 모든 선형은 bias 없음, pooler = 3x3 위치 평균 * sqrt(1152), standardize=(h-std_bias)*std_scale
// 모든 커널은 stack frame 0 B / spill 0 B를 유지한다.

#include <cuda_fp16.h>
#include <stdint.h>
#include "qwen4_common.cuh"

__device__ __forceinline__ float g4v_bf16_at(const uint16_t* p, int i) {
  return __uint_as_float(((uint32_t)__ldg(p + i)) << 16);
}

// 1) BF16 배열 → FP16 배열 변환 (가중치 스트리밍용). grid=ceil(total/256), block=256.
extern "C" __global__ void __launch_bounds__(256)
g4v_bf16_to_f16(const uint16_t* __restrict__ src, __half* __restrict__ dst, int total) {
  const int idx = blockIdx.x * 256 + threadIdx.x;
  if (idx >= total) return;
  dst[idx] = __float2half_rn(q4c_bf16(src, idx));
}

// 2) 패치 입력 [S, 768] f32 [0,1] → 2*(x-0.5) FP16. grid=ceil(total/256), block=256.
extern "C" __global__ void __launch_bounds__(256)
g4v_patch_scale_f16(const float* __restrict__ src, __half* __restrict__ dst, int total) {
  const int idx = blockIdx.x * 256 + threadIdx.x;
  if (idx >= total) return;
  dst[idx] = __float2half_rn(fmaf(2.0f, src[idx], -1.0f));
}

// 3) patch_embed 출력 [S, 1152] f32 += pos_table[0, x, d] + pos_table[1, y, d].
//    pos_table layout [2, 10240, 1152] BF16. grid=ceil(S*D/256), block=256.
extern "C" __global__ void __launch_bounds__(256)
g4v_add_pos_f32(float* __restrict__ hidden, const uint16_t* __restrict__ pos_table,
                const int* __restrict__ pos_xy, int S, int D, int pos_size) {
  const size_t idx = (size_t)blockIdx.x * 256 + threadIdx.x;
  const size_t total = (size_t)S * (size_t)D;
  if (idx >= total) return;
  const int s = (int)(idx / (size_t)D);
  const int d = (int)(idx % (size_t)D);
  const int x = pos_xy[2 * s], y = pos_xy[2 * s + 1];
  if (x < 0 || y < 0) return;
  const size_t row_x = (size_t)x * (size_t)D;
  const size_t row_y = ((size_t)pos_size + (size_t)y) * (size_t)D;
  hidden[idx] += g4v_bf16_at(pos_table + row_x, d) + g4v_bf16_at(pos_table + row_y, d);
}

// 4) Gemma4RMSNorm(with_scale=true): x [S, D] f32 → FP16. grid=S, block=256.
extern "C" __global__ void __launch_bounds__(256)
g4v_rmsnorm_w_f16(const float* __restrict__ x, const uint16_t* __restrict__ w,
                  __half* __restrict__ out, int D, float eps) {
  __shared__ float red[8];
  const size_t row = blockIdx.x;
  const int t = threadIdx.x;
  x += row * (size_t)D;
  out += row * (size_t)D;
  float ss = 0.f;
  for (int i = t; i < D; i += 256) ss = fmaf(x[i], x[i], ss);
  const float inv = rsqrtf(q4c_block_sum<256>(ss, red) / (float)D + eps);
  for (int i = t; i < D; i += 256) {
    out[i] = __float2half_rn(x[i] * inv * q4c_bf16(w, i));
  }
}

// 5) Gemma4RMSNorm(with_scale=false): x [rows, D] f32 → FP16. grid=rows, block=256.
extern "C" __global__ void __launch_bounds__(256)
g4v_rmsnorm_nw_f16(const float* __restrict__ x, __half* __restrict__ out, int D, float eps) {
  __shared__ float red[8];
  const size_t row = blockIdx.x;
  const int t = threadIdx.x;
  x += row * (size_t)D;
  out += row * (size_t)D;
  float ss = 0.f;
  for (int i = t; i < D; i += 256) ss = fmaf(x[i], x[i], ss);
  const float inv = rsqrtf(q4c_block_sum<256>(ss, red) / (float)D + eps);
  for (int i = t; i < D; i += 256) out[i] = __float2half_rn(x[i] * inv);
}

// 6) Q/K/V [S, 1152] f32 → head별 RMSNorm + 2D RoPE → Q,K,V [16, S, 72] FP16.
//    q_norm/k_norm은 weight [72] 적용, v_norm은 weight 없음.
//    cos_t/sin_t [S, 36]: [0..17]=x축 주파수, [18..35]=y축 주파수.
//    grid=(16 heads, S), block=32 (1워프).
extern "C" __global__ void __launch_bounds__(32)
g4v_qkv_norm_rope_f16(const float* __restrict__ q_in, const float* __restrict__ k_in,
                      const float* __restrict__ v_in, const uint16_t* __restrict__ wq,
                      const uint16_t* __restrict__ wk, const float* __restrict__ cos_t,
                      const float* __restrict__ sin_t, __half* __restrict__ Q,
                      __half* __restrict__ K, __half* __restrict__ V, int S) {
  __shared__ float sh[72];
  const int h = blockIdx.x, s = blockIdx.y, lane = threadIdx.x;
  const int base = s * 1152 + h * 72;
  const size_t dst = ((size_t)h * (size_t)S + (size_t)s) * 72;
  const float eps = 1e-6f;
  // Q
  {
    float ss = 0.f;
    for (int i = lane; i < 72; i += 32) {
      const float v = q_in[base + i];
      sh[i] = v;
      ss = fmaf(v, v, ss);
    }
    const float inv = rsqrtf(q4c_warp_sum(ss) / 72.f + eps);
    for (int i = lane; i < 72; i += 32) sh[i] = sh[i] * inv * q4c_bf16(wq, i);
    __syncwarp();
    if (lane < 18) {
      const float c_x = cos_t[(size_t)s * 36 + lane];
      const float s_x = sin_t[(size_t)s * 36 + lane];
      const float c_y = cos_t[(size_t)s * 36 + 18 + lane];
      const float s_y = sin_t[(size_t)s * 36 + 18 + lane];
      const float a = sh[lane], b = sh[lane + 18];
      const float c = sh[36 + lane], d = sh[54 + lane];
      Q[dst + lane] = __float2half_rn(a * c_x - b * s_x);
      Q[dst + lane + 18] = __float2half_rn(b * c_x + a * s_x);
      Q[dst + 36 + lane] = __float2half_rn(c * c_y - d * s_y);
      Q[dst + 54 + lane] = __float2half_rn(d * c_y + c * s_y);
    }
    __syncwarp();
  }
  // K
  {
    float ss = 0.f;
    for (int i = lane; i < 72; i += 32) {
      const float v = k_in[base + i];
      sh[i] = v;
      ss = fmaf(v, v, ss);
    }
    const float inv = rsqrtf(q4c_warp_sum(ss) / 72.f + eps);
    for (int i = lane; i < 72; i += 32) sh[i] = sh[i] * inv * q4c_bf16(wk, i);
    __syncwarp();
    if (lane < 18) {
      const float c_x = cos_t[(size_t)s * 36 + lane];
      const float s_x = sin_t[(size_t)s * 36 + lane];
      const float c_y = cos_t[(size_t)s * 36 + 18 + lane];
      const float s_y = sin_t[(size_t)s * 36 + 18 + lane];
      const float a = sh[lane], b = sh[lane + 18];
      const float c = sh[36 + lane], d = sh[54 + lane];
      K[dst + lane] = __float2half_rn(a * c_x - b * s_x);
      K[dst + lane + 18] = __float2half_rn(b * c_x + a * s_x);
      K[dst + 36 + lane] = __float2half_rn(c * c_y - d * s_y);
      K[dst + 54 + lane] = __float2half_rn(d * c_y + c * s_y);
    }
    __syncwarp();
  }
  // V (weightless RMSNorm, no RoPE)
  {
    float ss = 0.f;
    for (int i = lane; i < 72; i += 32) {
      const float v = v_in[base + i];
      ss = fmaf(v, v, ss);
    }
    const float inv = rsqrtf(q4c_warp_sum(ss) / 72.f + eps);
    for (int i = lane; i < 72; i += 32) {
      V[dst + i] = __float2half_rn(v_in[base + i] * inv);
    }
  }
}

// 7) 비-인과 Full Self-Attention (16헤드, hd=72, scaling=1.0): Q,K,V [16,S,72] half → out [S,1152] half.
//    FlashAttention-2 SRAM 타일링 scalar 폴백. grid=(16, ceil(S/32)), block=128.
extern "C" __global__ void __launch_bounds__(128)
g4v_attn_hd72_f16(const __half* __restrict__ Q, const __half* __restrict__ K,
                  const __half* __restrict__ V, __half* __restrict__ out, int S) {
  enum { BQ = 32, BK = 32, R = 8, HD = 72 };
  __shared__ __align__(16) float sQ[BQ][HD];
  __shared__ float sK[HD][BK + 1];
  __shared__ __align__(16) float sV[BK][HD];
  __shared__ __align__(16) float sP[BK][36];
  const int h = blockIdx.x;
  const int q0 = (int)blockIdx.y * BQ;
  if (q0 >= S) return;
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const size_t head_base = (size_t)h * (size_t)S * HD;
  const float qscale = 1.4426950408889634f; // scaling=1.0 * log2(e)
  for (int idx = tid; idx < BQ * HD; idx += 128) {
    const int r = idx / HD, d = idx % HD;
    const int q = q0 + r;
    sQ[r][d] = (q < S) ? __half2float(Q[head_base + (size_t)q * HD + d]) * qscale : 0.f;
  }
  float m[R], l[R], a0[R], a1[R], a2[R], sc[R];
#pragma unroll
  for (int r = 0; r < R; ++r) {
    m[r] = -INFINITY; l[r] = 0.f; a0[r] = 0.f; a1[r] = 0.f; a2[r] = 0.f;
  }
  __syncthreads();
  for (int t0 = 0; t0 < S; t0 += BK) {
    for (int idx = tid; idx < BK * (HD / 2); idx += 128) {
      const int j = idx / (HD / 2), d2 = (idx % (HD / 2)) * 2;
      const int kj = t0 + j;
      if (kj < S) {
        const size_t off = head_base + (size_t)kj * HD + d2;
        const float2 kf = __half22float2(*reinterpret_cast<const __half2*>(K + off));
        const float2 vf = __half22float2(*reinterpret_cast<const __half2*>(V + off));
        sK[d2][j] = kf.x; sK[d2 + 1][j] = kf.y;
        sV[j][d2] = vf.x; sV[j][d2 + 1] = vf.y;
      } else {
        sK[d2][j] = 0.f; sK[d2 + 1][j] = 0.f;
        sV[j][d2] = 0.f; sV[j][d2 + 1] = 0.f;
      }
    }
    __syncthreads();
#pragma unroll
    for (int r = 0; r < R; ++r) sc[r] = 0.f;
#pragma unroll 4
    for (int d = 0; d < HD; d += 4) {
      const float k0 = sK[d][lane], k1 = sK[d + 1][lane];
      const float k2 = sK[d + 2][lane], k3 = sK[d + 3][lane];
#pragma unroll
      for (int r = 0; r < R; ++r) {
        const float4 qv = *reinterpret_cast<const float4*>(&sQ[warp * R + r][d]);
        sc[r] = fmaf(qv.w, k3, fmaf(qv.z, k2, fmaf(qv.y, k1, fmaf(qv.x, k0, sc[r]))));
      }
    }
    const int kj = t0 + lane;
    const bool valid = kj < S;
#pragma unroll
    for (int r = 0; r < R; ++r) {
      const float s = valid ? sc[r] : -INFINITY;
      float tm = s;
#pragma unroll
      for (int o = 16; o > 0; o >>= 1) tm = fmaxf(tm, __shfl_xor_sync(0xffffffffu, tm, o));
      const float mn = fmaxf(m[r], tm);
      const float corr = (m[r] == -INFINITY) ? 0.f : exp2f(m[r] - mn);
      const float p = valid ? exp2f(s - mn) : 0.f;
      float ps = p;
#pragma unroll
      for (int o = 16; o > 0; o >>= 1) ps += __shfl_xor_sync(0xffffffffu, ps, o);
      l[r] = fmaf(l[r], corr, ps);
      a0[r] *= corr; a1[r] *= corr; a2[r] *= corr;
      m[r] = mn;
      sP[lane][warp * R + r] = p;
    }
    __syncwarp();
    for (int j = 0; j < BK; ++j) {
      const float v0 = sV[j][lane];
      const float v1 = sV[j][lane + 32];
      const float v2 = (lane < 8) ? sV[j][lane + 64] : 0.f;
      const float4 p0 = *reinterpret_cast<const float4*>(&sP[j][warp * R]);
      const float4 p1 = *reinterpret_cast<const float4*>(&sP[j][warp * R + 4]);
      a0[0] = fmaf(p0.x, v0, a0[0]); a1[0] = fmaf(p0.x, v1, a1[0]); a2[0] = fmaf(p0.x, v2, a2[0]);
      a0[1] = fmaf(p0.y, v0, a0[1]); a1[1] = fmaf(p0.y, v1, a1[1]); a2[1] = fmaf(p0.y, v2, a2[1]);
      a0[2] = fmaf(p0.z, v0, a0[2]); a1[2] = fmaf(p0.z, v1, a1[2]); a2[2] = fmaf(p0.z, v2, a2[2]);
      a0[3] = fmaf(p0.w, v0, a0[3]); a1[3] = fmaf(p0.w, v1, a1[3]); a2[3] = fmaf(p0.w, v2, a2[3]);
      a0[4] = fmaf(p1.x, v0, a0[4]); a1[4] = fmaf(p1.x, v1, a1[4]); a2[4] = fmaf(p1.x, v2, a2[4]);
      a0[5] = fmaf(p1.y, v0, a0[5]); a1[5] = fmaf(p1.y, v1, a1[5]); a2[5] = fmaf(p1.y, v2, a2[5]);
      a0[6] = fmaf(p1.z, v0, a0[6]); a1[6] = fmaf(p1.z, v1, a1[6]); a2[6] = fmaf(p1.z, v2, a2[6]);
      a0[7] = fmaf(p1.w, v0, a0[7]); a1[7] = fmaf(p1.w, v1, a1[7]); a2[7] = fmaf(p1.w, v2, a2[7]);
    }
    __syncthreads();
  }
#pragma unroll
  for (int r = 0; r < R; ++r) {
    const int q = q0 + warp * R + r;
    if (q < S) {
      const float inv = 1.0f / l[r];
      const size_t o = (size_t)q * 1152 + h * 72;
      out[o + lane] = __float2half_rn(a0[r] * inv);
      out[o + lane + 32] = __float2half_rn(a1[r] * inv);
      if (lane < 8) out[o + lane + 64] = __float2half_rn(a2[r] * inv);
    }
  }
}

// 8) Tensor Core FlashAttention-2 (비-인과, 16헤드, hd=72, scaling=1.0): Q,K,V [16,S,72] half → out [S,1152] half.
//    블록 = (head, BQ=64 쿼리), 4워프 × 16행, mma.m16n8k16.f32.f16 (hd 72→80 0-패딩 5 k-스텝).
//    온라인 소프트맥스 FP32(log2 도메인). grid=(ceil(S/64), 16), block=128.
#define G4V_TC_BQ 64
#define G4V_TC_BK 64
#define G4V_TC_HS 88 // sK/sV half 행 stride(80 사용 + 8 패딩)

__device__ __forceinline__ void g4v_mma_f16f32(float (&d)[4], uint32_t a0, uint32_t a1, uint32_t a2,
                                               uint32_t a3, uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
      "{%0,%1,%2,%3};\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void g4v_ldsm_x4_t(uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3,
                                              const void* p) {
  const uint32_t a = static_cast<uint32_t>(__cvta_generic_to_shared(p));
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
               : "r"(a));
}

__device__ __forceinline__ uint32_t g4v_pack_h2(float a, float b) {
  const __half2 h = __floats2half2_rn(a, b);
  return *reinterpret_cast<const uint32_t*>(&h);
}

extern "C" __global__ void __launch_bounds__(128)
g4v_attn_hd72_tc_f16(const __half* __restrict__ Q, const __half* __restrict__ K,
                     const __half* __restrict__ V, __half* __restrict__ out, int S) {
  constexpr int BK = G4V_TC_BK, HS = G4V_TC_HS;
  __shared__ __align__(16) __half sV[BK * HS];
  __shared__ __align__(16) __half sK[BK * HS];
  const int h = blockIdx.y;
  const int q0 = (int)blockIdx.x * G4V_TC_BQ;
  if (q0 >= S) return;
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int g = lane >> 2, t = lane & 3;
  const size_t head_base = (size_t)h * (size_t)S * 72;
  const __half* Qh = Q + head_base;
  const __half* Kh = K + head_base;
  const __half* Vh = V + head_base;
  const float kScale = 1.4426950408889634f; // scaling=1.0 * log2(e)
  const int r0 = q0 + warp * 16 + g, r1 = r0 + 8;
  const bool ok0 = r0 < S, ok1 = r1 < S;

  uint32_t qa[5][4];
#pragma unroll
  for (int kk = 0; kk < 5; ++kk) {
    const int c0 = kk * 16 + 2 * t, c1 = c0 + 8;
    qa[kk][0] = ok0 ? *reinterpret_cast<const uint32_t*>(Qh + (size_t)r0 * 72 + c0) : 0u;
    qa[kk][1] = ok1 ? *reinterpret_cast<const uint32_t*>(Qh + (size_t)r1 * 72 + c0) : 0u;
    qa[kk][2] = (ok0 && c1 < 72) ? *reinterpret_cast<const uint32_t*>(Qh + (size_t)r0 * 72 + c1) : 0u;
    qa[kk][3] = (ok1 && c1 < 72) ? *reinterpret_cast<const uint32_t*>(Qh + (size_t)r1 * 72 + c1) : 0u;
  }

  float o[9][4];
#pragma unroll
  for (int i = 0; i < 9; ++i) { o[i][0] = 0.f; o[i][1] = 0.f; o[i][2] = 0.f; o[i][3] = 0.f; }
  float m0 = -INFINITY, m1 = -INFINITY, l0 = 0.f, l1 = 0.f;

  for (int t0 = 0; t0 < S; t0 += BK) {
    __syncthreads();
    // K/V 타일: 64행 × 10청크(16 B), 청크 9 = 패딩 0.
    for (int c = tid; c < BK * 10; c += 128) {
      const int j = c / 10, ch = c % 10;
      const int kj = t0 + j;
      uint4 vv = make_uint4(0u, 0u, 0u, 0u), kv = make_uint4(0u, 0u, 0u, 0u);
      if (ch < 9 && kj < S) {
        vv = *reinterpret_cast<const uint4*>(Vh + (size_t)kj * 72 + ch * 8);
        kv = *reinterpret_cast<const uint4*>(Kh + (size_t)kj * 72 + ch * 8);
      }
      *reinterpret_cast<uint4*>(&sV[j * HS + ch * 8]) = vv;
      *reinterpret_cast<uint4*>(&sK[j * HS + ch * 8]) = kv;
    }
    __syncthreads();

    // S = Q·Kᵀ (warp: 16행 × 64키 = 8 n-타일).
    float s[8][4];
#pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
      float acc[4] = {0.f, 0.f, 0.f, 0.f};
      const __half* kp = sK + (nt * 8 + g) * HS + 2 * t;
#pragma unroll
      for (int kk = 0; kk < 5; ++kk) {
        const uint32_t b0 = *reinterpret_cast<const uint32_t*>(kp + kk * 16);
        const uint32_t b1 = *reinterpret_cast<const uint32_t*>(kp + kk * 16 + 8);
        g4v_mma_f16f32(acc, qa[kk][0], qa[kk][1], qa[kk][2], qa[kk][3], b0, b1);
      }
      s[nt][0] = acc[0] * kScale; s[nt][1] = acc[1] * kScale;
      s[nt][2] = acc[2] * kScale; s[nt][3] = acc[3] * kScale;
    }
    if (t0 + BK > S) {
#pragma unroll
      for (int nt = 0; nt < 8; ++nt) {
        const int kj = t0 + nt * 8 + 2 * t;
        if (kj >= S) { s[nt][0] = -INFINITY; s[nt][2] = -INFINITY; }
        if (kj + 1 >= S) { s[nt][1] = -INFINITY; s[nt][3] = -INFINITY; }
      }
    }

    // 온라인 소프트맥스(행 g: s[.][0,1], 행 g+8: s[.][2,3]).
    float mx0 = -INFINITY, mx1 = -INFINITY;
#pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
      mx0 = fmaxf(mx0, fmaxf(s[nt][0], s[nt][1]));
      mx1 = fmaxf(mx1, fmaxf(s[nt][2], s[nt][3]));
    }
    mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 1));
    mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 2));
    mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 1));
    mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 2));
    const float mn0 = fmaxf(m0, mx0), mn1 = fmaxf(m1, mx1);
    const float c0 = exp2f(m0 - mn0), c1 = exp2f(m1 - mn1);
    m0 = mn0; m1 = mn1;
    float ps0 = 0.f, ps1 = 0.f;
#pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
      s[nt][0] = exp2f(s[nt][0] - mn0); s[nt][1] = exp2f(s[nt][1] - mn0);
      s[nt][2] = exp2f(s[nt][2] - mn1); s[nt][3] = exp2f(s[nt][3] - mn1);
      ps0 += s[nt][0] + s[nt][1];
      ps1 += s[nt][2] + s[nt][3];
    }
    l0 = fmaf(l0, c0, ps0);
    l1 = fmaf(l1, c1, ps1);
#pragma unroll
    for (int i = 0; i < 9; ++i) { o[i][0] *= c0; o[i][1] *= c0; o[i][2] *= c1; o[i][3] *= c1; }

    // O += P·V (키 16개 k-스텝 4회 × d n-타일 9개).
    const int vrow = (lane & 7) + ((lane >> 3) & 1) * 8;
    const int vcol = (lane >> 4) * 8;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const uint32_t pa0 = g4v_pack_h2(s[2 * j][0], s[2 * j][1]);
      const uint32_t pa1 = g4v_pack_h2(s[2 * j][2], s[2 * j][3]);
      const uint32_t pa2 = g4v_pack_h2(s[2 * j + 1][0], s[2 * j + 1][1]);
      const uint32_t pa3 = g4v_pack_h2(s[2 * j + 1][2], s[2 * j + 1][3]);
      const __half* vp = sV + (j * 16 + vrow) * HS + vcol;
#pragma unroll
      for (int dp = 0; dp < 5; ++dp) {
        uint32_t b0, b1, b2, b3;
        g4v_ldsm_x4_t(b0, b1, b2, b3, vp + dp * 16);
        g4v_mma_f16f32(o[2 * dp], pa0, pa1, pa2, pa3, b0, b1);
        if (dp < 4) g4v_mma_f16f32(o[2 * dp + 1], pa0, pa1, pa2, pa3, b2, b3);
      }
    }
  }

  l0 += __shfl_xor_sync(0xffffffffu, l0, 1);
  l0 += __shfl_xor_sync(0xffffffffu, l0, 2);
  l1 += __shfl_xor_sync(0xffffffffu, l1, 1);
  l1 += __shfl_xor_sync(0xffffffffu, l1, 2);
  const float i0 = 1.f / l0, i1 = 1.f / l1;
#pragma unroll
  for (int nt = 0; nt < 9; ++nt) {
    const int d = h * 72 + nt * 8 + 2 * t;
    if (ok0) *reinterpret_cast<__half2*>(out + (size_t)r0 * 1152 + d) = __floats2half2_rn(o[nt][0] * i0, o[nt][1] * i0);
    if (ok1) *reinterpret_cast<__half2*>(out + (size_t)r1 * 1152 + d) = __floats2half2_rn(o[nt][2] * i1, o[nt][3] * i1);
  }
}

// 9) gelu_pytorch_tanh(gate) * up → FP16. grid=ceil(total/256), block=256.
extern "C" __global__ void __launch_bounds__(256)
g4v_geglu_f16(const float* __restrict__ gate, const float* __restrict__ up,
              __half* __restrict__ out, int total) {
  const int idx = blockIdx.x * 256 + threadIdx.x;
  if (idx >= total) return;
  const float v = gate[idx];
  const float g = 0.5f * v * (1.0f + tanhf(0.7978845608028654f * (v + 0.044715f * v * v * v)));
  out[idx] = __float2half_rn(g * up[idx]);
}

// 10) 잔차 합산: hidden [S*D] f32 += f16(y). grid=ceil(total/256), block=256.
extern "C" __global__ void __launch_bounds__(256)
g4v_res_add_f16_f32(float* __restrict__ hidden, const __half* __restrict__ y, int total) {
  const int idx = blockIdx.x * 256 + threadIdx.x;
  if (idx >= total) return;
  hidden[idx] += __half2float(y[idx]);
}

// 11) Pooler(3x3 위치 평균) * sqrt(1152) + Standardize(std_bias, std_scale) → f32.
//     grid=N_soft, block=256. pmap[o*9 + p] = 패치 인덱스.
extern "C" __global__ void __launch_bounds__(256)
g4v_pool_std_f32(const float* __restrict__ hidden, const int* __restrict__ pmap,
                 const uint16_t* __restrict__ std_bias, const uint16_t* __restrict__ std_scale,
                 float* __restrict__ out, int D, float inv_k2, float root) {
  const int o = blockIdx.x, t = threadIdx.x;
  const int* map = pmap + (size_t)o * 9;
  float* dst = out + (size_t)o * (size_t)D;
  for (int d = t; d < D; d += 256) {
    float s = 0.f;
#pragma unroll
    for (int p = 0; p < 9; ++p) s += hidden[(size_t)map[p] * (size_t)D + d];
    const float v = s * inv_k2 * root;
    dst[d] = (v - g4v_bf16_at(std_bias, d)) * g4v_bf16_at(std_scale, d);
  }
}
