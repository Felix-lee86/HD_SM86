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

// ───────────────────────────── RMSNorm / 원소 연산 ─────────────────────────────

extern "C" __global__ void __launch_bounds__(256)
gemma4_rmsnorm_direct_f32(const float* __restrict__ x,
                          const __nv_bfloat16* __restrict__ w_bf16,
                          float* __restrict__ y, int M, int H, float eps) {
  const int row = blockIdx.x;
  if (row >= M) return;
  __shared__ float sm[8];
  const float* xr = x + (size_t)row * (size_t)H;
  float* yr = y + (size_t)row * (size_t)H;
  float sq = 0.0f;
  for (int i = threadIdx.x; i < H; i += 256) {
    const float v = xr[i];
    sq = fmaf(v, v, sq);
  }
  sq = g4_block_sum<256>(sq, sm);
  const float inv = rsqrtf(sq / (float)H + eps);
  for (int i = threadIdx.x; i < H; i += 256) {
    yr[i] = (xr[i] * inv) * g4_bf16_at(w_bf16, i);
  }
}

extern "C" __global__ void __launch_bounds__(256)
gemma4_rmsnorm_residual_scale_f32(const float* __restrict__ x,
                                  const __nv_bfloat16* __restrict__ w_bf16,
                                  const float* __restrict__ res,
                                  const __nv_bfloat16* layer_scalar_bf16_opt,
                                  float* __restrict__ out, int M, int H, float eps) {
  const int row = blockIdx.x;
  if (row >= M) return;
  __shared__ float sm[8];
  const float* xr = x + (size_t)row * (size_t)H;
  const float* rr = res + (size_t)row * (size_t)H;
  float* orow = out + (size_t)row * (size_t)H;
  float sq = 0.0f;
  for (int i = threadIdx.x; i < H; i += 256) {
    const float v = xr[i];
    sq = fmaf(v, v, sq);
  }
  sq = g4_block_sum<256>(sq, sm);
  const float inv = rsqrtf(sq / (float)H + eps);
  const float scale =
      (layer_scalar_bf16_opt != nullptr) ? __bfloat162float(*layer_scalar_bf16_opt) : 1.0f;
  for (int i = threadIdx.x; i < H; i += 256) {
    const float normed = (xr[i] * inv) * g4_bf16_at(w_bf16, i);
    orow[i] = (rr[i] + normed) * scale;
  }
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

// out = (res + rmsnorm(x)·w)·scale  [= gemma4_rmsnorm_residual_scale_f32]
// 그리고 w2 != null이면 y2 = rmsnorm(out)·w2  [= gemma4_rmsnorm_direct_f32(out)]. M=1, block 256.
extern "C" __global__ void __launch_bounds__(256)
gemma4_residual_norm_f32(const float* __restrict__ x, const __nv_bfloat16* __restrict__ w_bf16,
                         const float* res, const __nv_bfloat16* layer_scalar_bf16_opt, float* out,
                         const __nv_bfloat16* __restrict__ w2_bf16_opt, float* __restrict__ y2, int H,
                         float eps) {
  const size_t off = (size_t)blockIdx.x * H;
  x += off; res += off; out += off; y2 += off;
  // res/out이 같은 버퍼(x 제자리)라 로드·저장을 한 루프에 두면 별칭 때문에 로드가 직렬화된다(실측 18 µs) →
  // 결과를 동적 smem(H f32)에 먼저 쌓고 저장 루프를 분리한다(산술 동일).
  extern __shared__ float g4_fz[];
  __shared__ float sm[8];
  const float inv = g4_rms_inv(x, H, eps, sm);
  const float scale =
      (layer_scalar_bf16_opt != nullptr) ? __bfloat162float(*layer_scalar_bf16_opt) : 1.0f;
  for (int i = threadIdx.x; i < H; i += 256) {
    const float normed = (x[i] * inv) * g4_bf16_at(w_bf16, i);
    g4_fz[i] = (res[i] + normed) * scale;
  }
  for (int i = threadIdx.x; i < H; i += 256) out[i] = g4_fz[i];
  if (w2_bf16_opt == nullptr) return;  // 블록 균일
  const float inv2 = g4_rms_inv(g4_fz, H, eps, sm);
  for (int i = threadIdx.x; i < H; i += 256) y2[i] = (g4_fz[i] * inv2) * g4_bf16_at(w2_bf16_opt, i);
}

// 26B MoE 전단: branch = rmsnorm(dense_out)·w_pf1, router_in = router_prep(x), expert_in = rmsnorm(x)·w_pre2.
// router_prep와 pre_ffn_2 rmsnorm은 같은 x·같은 축약이라 inv가 비트 동일 → 1회만 계산.
// expert_in은 dense_out 자리에 덮어쓴다(각 스레드가 자기 인덱스를 읽은 뒤에만 씀).
extern "C" __global__ void __launch_bounds__(256)
gemma4_moe_pre_f32(float* dense_out_expert_in, const float* __restrict__ x,
                   const __nv_bfloat16* __restrict__ w_pf1, const __nv_bfloat16* __restrict__ router_scale,
                   const __nv_bfloat16* __restrict__ w_pre2, float* __restrict__ branch,
                   float* __restrict__ router_in, int H, float eps) {
  const size_t off = (size_t)blockIdx.x * H;
  dense_out_expert_in += off; x += off; branch += off; router_in += off;
  __shared__ float sm[8];
  const float inv1 = g4_rms_inv(dense_out_expert_in, H, eps, sm);
  for (int i = threadIdx.x; i < H; i += 256)
    branch[i] = (dense_out_expert_in[i] * inv1) * g4_bf16_at(w_pf1, i);
  const float inv = g4_rms_inv(x, H, eps, sm);
  const float root_size = rsqrtf((float)H);
  for (int i = threadIdx.x; i < H; i += 256) {
    const float xv = x[i];
    router_in[i] = (xv * inv) * g4_bf16_at(router_scale, i) * root_size;
    dense_out_expert_in[i] = (xv * inv) * g4_bf16_at(w_pre2, i);
  }
}

// 26B MoE 후단: t = rmsnorm(moe)·w_pf2, br = branch + t, x = (x + rmsnorm(br)·w_pf)·scale,
// w_next != null이면 y_next = rmsnorm(x)·w_next. (= rmsnorm_direct → vec_add → residual_scale → rmsnorm_direct)
extern "C" __global__ void __launch_bounds__(256)
gemma4_moe_tail_f32(const float* __restrict__ moe, const __nv_bfloat16* __restrict__ w_pf2, float* branch,
                    const __nv_bfloat16* __restrict__ w_pf, const __nv_bfloat16* layer_scalar_bf16_opt,
                    float* x, const __nv_bfloat16* __restrict__ w_next_opt, float* __restrict__ y_next, int H,
                    float eps) {
  const size_t off = (size_t)blockIdx.x * H;
  moe += off; branch += off; x += off; y_next += off;
  extern __shared__ float g4_fz[];  // [2H]: br, x_new (별칭 직렬화 회피, 산술 동일)
  float* br = g4_fz;
  float* xn = g4_fz + H;
  __shared__ float sm[8];
  const float inv1 = g4_rms_inv(moe, H, eps, sm);
  for (int i = threadIdx.x; i < H; i += 256) {
    const float t = (moe[i] * inv1) * g4_bf16_at(w_pf2, i);
    br[i] = __fadd_rn(branch[i], t);  // vec_add와 같은 단독 덧셈(FMA 축약 금지)
  }
  const float inv2 = g4_rms_inv(br, H, eps, sm);
  const float scale =
      (layer_scalar_bf16_opt != nullptr) ? __bfloat162float(*layer_scalar_bf16_opt) : 1.0f;
  for (int i = threadIdx.x; i < H; i += 256) {
    const float normed = (br[i] * inv2) * g4_bf16_at(w_pf, i);
    xn[i] = (x[i] + normed) * scale;
  }
  for (int i = threadIdx.x; i < H; i += 256) {
    branch[i] = br[i];
    x[i] = xn[i];
  }
  if (w_next_opt == nullptr) return;
  const float inv3 = g4_rms_inv(xn, H, eps, sm);
  for (int i = threadIdx.x; i < H; i += 256) y_next[i] = (xn[i] * inv3) * g4_bf16_at(w_next_opt, i);
}

extern "C" __global__ void __launch_bounds__(256)
gemma4_vec_add_f32(const float* __restrict__ a, const float* __restrict__ b,
                   float* __restrict__ out, int n) {
  const int i = blockIdx.x * 256 + threadIdx.x;
  if (i < n) out[i] = a[i] + b[i];
}

extern "C" __global__ void __launch_bounds__(256)
gemma4_embed_scale_f32(const float* __restrict__ x, float* __restrict__ out, int n,
                       float scale) {
  const int i = blockIdx.x * 256 + threadIdx.x;
  if (i < n) out[i] = x[i] * scale;
}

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

// ───────────────────────────── QK norm / RoPE / V norm ─────────────────────────────

// 각 head [head_dim]에 direct RMSNorm(q_norm/k_norm) 후 반쪽 쌍 (i, i+half)만
// compact (cos, sin)로 회전한다. i >= rot_pairs는 정확한 pass-through.
extern "C" __global__ void __launch_bounds__(128)
gemma4_qk_norm_rope_f32(float* __restrict__ qk,
                        const __nv_bfloat16* __restrict__ norm_w_bf16,
                        const float* __restrict__ cos_compact,
                        const float* __restrict__ sin_compact,
                        const int* __restrict__ positions, int M, int n_heads,
                        int head_dim, int rot_pairs, float eps) {
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  const int total = M * n_heads;
  const int head_idx = blockIdx.x * 4 + warp;
  if (head_idx >= total) return;  // 워프 균일 가드
  const int m = head_idx / n_heads;
  const int h = head_idx - m * n_heads;
  const int pos = positions[m];
  const int half = head_dim >> 1;
  float* base = qk + ((size_t)m * (size_t)n_heads + (size_t)h) * (size_t)head_dim;
  float sq = 0.0f;
  for (int d = lane; d < head_dim; d += 32) {
    const float v = base[d];
    sq = fmaf(v, v, sq);
  }
  sq = g4_warp_sum(sq);
  const float inv = rsqrtf(sq / (float)head_dim + eps);
  const float* cp = cos_compact + (size_t)pos * (size_t)rot_pairs;
  const float* sp = sin_compact + (size_t)pos * (size_t)rot_pairs;
  for (int i = lane; i < half; i += 32) {
    const float y1 = (base[i] * inv) * g4_bf16_at(norm_w_bf16, i);
    const float y2 = (base[i + half] * inv) * g4_bf16_at(norm_w_bf16, i + half);
    if (i < rot_pairs) {
      const float c = cp[i];
      const float s = sp[i];
      base[i] = y1 * c - y2 * s;
      base[i + half] = y2 * c + y1 * s;
    } else {
      base[i] = y1;
      base[i + half] = y2;
    }
  }
}

// parameter-free unit RMSNorm: v * rsqrt(mean(v^2) + eps), [M, n_kv, head_dim] in-place.
extern "C" __global__ void __launch_bounds__(128)
gemma4_v_unit_norm_f32(float* __restrict__ v, int M, int n_kv, int head_dim, float eps) {
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  const int idx = blockIdx.x * 4 + warp;
  const int total = M * n_kv;
  if (idx >= total) return;  // 워프 균일 가드
  float* base = v + (size_t)idx * (size_t)head_dim;
  float sq = 0.0f;
  for (int d = lane; d < head_dim; d += 32) {
    const float x = base[d];
    sq = fmaf(x, x, sq);
  }
  sq = g4_warp_sum(sq);
  const float inv = rsqrtf(sq / (float)head_dim + eps);
  for (int d = lane; d < head_dim; d += 32) base[d] *= inv;
}

// ───────────────────────────── INT8 KV append ─────────────────────────────

// SWA ring append: cell = [K i8][V i8][meta f16-per-128-block].
// grid = (2 * vec_blocks, M), block = 128. vec_elems = n_kv * head_dim (128 배수).
extern "C" __global__ void __launch_bounds__(128)
gemma4_kv_append_swa_i8(const float* __restrict__ k_f32,
                        const float* __restrict__ v_f32,
                        uint8_t* __restrict__ kv_slot_base,
                        const int* __restrict__ positions, int M, int n_kv,
                        int head_dim, int sliding_window, int64_t cell_bytes,
                        int64_t v_offset, int64_t meta_offset) {
  const int vec_elems = n_kv * head_dim;
  const int vec_blocks = vec_elems / 128;
  const int chunk = blockIdx.x;
  const int m = blockIdx.y;
  if (m >= M) return;  // 블록 균일 가드
  const int is_v = chunk >= vec_blocks;
  const int b = chunk - (is_v ? vec_blocks : 0);
  const int pos = positions[m];
  if (pos < 0) return;  // 블록 균일 가드
  const int row = pos % sliding_window;
  uint8_t* cell = kv_slot_base + (int64_t)row * cell_bytes;
  const int elem = b * 128 + (int)threadIdx.x;
  const float* src =
      (is_v ? v_f32 : k_f32) + (size_t)m * (size_t)vec_elems + (size_t)elem;
  const float x = *src;
  __shared__ float smax[4];
  const float blockmax = g4_block_max4(fabsf(x), smax);
  const float scale = fmaxf(blockmax, 1e-8f) / 127.0f;
  int q = __float2int_rn(x / scale);
  q = max(-127, min(127, q));
  const int64_t payload_off = is_v ? v_offset : 0;
  cell[payload_off + (int64_t)elem] = (uint8_t)(int8_t)q;
  if (threadIdx.x == 0) {
    const __half h = __float2half_rn(scale);
    const int64_t meta_off = meta_offset + (int64_t)chunk * 2;
    *reinterpret_cast<__half*>(cell + meta_off) = h;
  }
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

// Global raw Wk x append: cell = [raw Wk x i8][meta f16-per-128-block], row = pos.
// grid = (vec_blocks, M), block = 128. vec_elems = n_kv * head_dim (128 배수).
extern "C" __global__ void __launch_bounds__(128)
gemma4_kv_append_rawwk_i8(const float* __restrict__ raw_k_f32,
                          uint8_t* __restrict__ kv_slot_base,
                          const int* __restrict__ positions, int M, int n_kv,
                          int head_dim, int capacity, int64_t cell_bytes,
                          int64_t meta_offset) {
  const int vec_elems = n_kv * head_dim;
  const int chunk = blockIdx.x;
  const int m = blockIdx.y;
  if (m >= M) return;  // 블록 균일 가드
  const int pos = positions[m];
  if (pos < 0 || pos >= capacity) return;  // 블록 균일 가드
  uint8_t* cell = kv_slot_base + (int64_t)pos * cell_bytes;
  const int elem = chunk * 128 + (int)threadIdx.x;
  const float* src =
      raw_k_f32 + (size_t)m * (size_t)vec_elems + (size_t)elem;
  const float x = *src;
  __shared__ float smax[4];
  const float blockmax = g4_block_max4(fabsf(x), smax);
  const float scale = fmaxf(blockmax, 1e-8f) / 127.0f;
  int q = __float2int_rn(x / scale);
  q = max(-127, min(127, q));
  cell[elem] = (uint8_t)(int8_t)q;
  if (threadIdx.x == 0) {
    const __half h = __float2half_rn(scale);
    *reinterpret_cast<__half*>(cell + meta_offset + (int64_t)chunk * 2) = h;
  }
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

// ───────────────────────────── SWA decode(INT8, head_dim=256) ─────────────────────────────

// Split-KV 부분합. grid=(M*n_q, n_splits), block=128(4워프). 분할 청크 안에서 워프 w가
// 키 t = t0 + w, t0 + w + 4, ...를 처리. scaling=1.0. 인과 + pos - t < sliding_window.
// cell = [K i8][V i8][meta], meta 블록 순서는 K 블록들 → V 블록들. row = t % window.
extern "C" __global__ void __launch_bounds__(128)
gemma4_attn_swa_decode_i8(const float* __restrict__ q_f32,
                          const uint8_t* __restrict__ kv_slot_base,
                          float* __restrict__ partial_o,
                          float* __restrict__ partial_ml,
                          const int* __restrict__ positions, int M, int n_q,
                          int n_kv, int sliding_window, int capacity, int n_splits,
                          int64_t cell_bytes, int64_t v_offset,
                          int64_t meta_offset) {
  constexpr int HD = 256;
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
  int lo, chunk, n_active;
  g4_split_geom(pos, sliding_window, n_splits, &lo, &chunk, &n_active);
  if (split >= n_active) return;  // 블록 균일 가드(빈 분할)
  const int t0 = lo + split * chunk;
  const int t1 = min(t0 + chunk, pos + 1);

  const float* qbase = q_f32 + ((size_t)task) * (size_t)HD;
  float qv[8];
  float acc[8];
#pragma unroll
  for (int k = 0; k < 8; ++k) {
    qv[k] = qbase[lane + 32 * k];
    acc[k] = 0.0f;
  }

  const int vec_blocks = (n_kv * HD) / 128;  // K+V 각 벡터 블록 수
  const int kv_off = kvh * HD;
  const int kb0 = kv_off / 128;
  float mval = G4_NEG_BIG;
  float lval = 0.0f;

  for (int t = t0 + warp; t < t1; t += 4) {
    const int row = t % capacity;
    const uint8_t* cell = kv_slot_base + (int64_t)row * cell_bytes;
    const uint8_t* kptr = cell + kv_off;
    const uint8_t* vptr = cell + v_offset + kv_off;
    const __half* mptr = reinterpret_cast<const __half*>(cell + meta_offset);
    const float ks0 = __half2float(mptr[kb0]);
    const float ks1 = __half2float(mptr[kb0 + 1]);
    const float vs0 = __half2float(mptr[vec_blocks + kb0]);
    const float vs1 = __half2float(mptr[vec_blocks + kb0 + 1]);

    float dot = 0.0f;
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      const int d = lane + 32 * k;
      const float kv = (float)(int8_t)kptr[d] * (k < 4 ? ks0 : ks1);
      dot = fmaf(qv[k], kv, dot);
    }
    dot = g4_warp_sum(dot);
    const float new_m = fmaxf(mval, dot);
    const float corr = expf(mval - new_m);
    const float p = expf(dot - new_m);
    lval = lval * corr + p;
    mval = new_m;
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      const int d = lane + 32 * k;
      const float vv = (float)(int8_t)vptr[d] * (k < 4 ? vs0 : vs1);
      acc[k] = acc[k] * corr + p * vv;
    }
  }
  const size_t ps = (size_t)task * (size_t)n_splits + (size_t)split;
  g4_block_merge_store<HD>(acc, mval, lval, sm_o, sm_ml, partial_o + ps * HD,
                           partial_ml + ps * 2);
}

// ───────────────────────────── Global raw Wk decode(INT8, head_dim=512) ─────────────────────────────

// Split-KV 부분합. grid=(M*n_q, n_splits), block=128(4워프). scaling=1.0.
// 키 t마다 raw z를 1회 역양자화 → inv_rms → K = p-RoPE_64(z*inv_rms*k_norm), V = z*inv_rms.
// lane 16원소 = d=lane+32k (k=0..15). 256 간격이라 반쪽 쌍 (k, k+8)이 같은 레인이다.
extern "C" __global__ void __launch_bounds__(128)
gemma4_attn_global_rawwk_decode_i8(const float* __restrict__ q_f32,
                                   const uint8_t* __restrict__ kv_slot_base,
                                   const __nv_bfloat16* __restrict__ k_norm_bf16,
                                   const float* __restrict__ cos_compact,
                                   const float* __restrict__ sin_compact,
                                   float* __restrict__ partial_o,
                                   float* __restrict__ partial_ml,
                                   const int* __restrict__ positions, int M, int n_q,
                                   int n_kv, int n_splits, int64_t cell_bytes,
                                   int64_t meta_offset, float eps) {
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
    const float s0 = __half2float(mbase[meta_kv_base + 0]);
    const float s1 = __half2float(mbase[meta_kv_base + 1]);
    const float s2 = __half2float(mbase[meta_kv_base + 2]);
    const float s3 = __half2float(mbase[meta_kv_base + 3]);
    float z[16];
    float sq = 0.0f;
#pragma unroll
    for (int k = 0; k < 16; ++k) {
      const int d = lane + 32 * k;
      const float sc = (k < 4) ? s0 : (k < 8) ? s1 : (k < 12) ? s2 : s3;
      const float zv = (float)(int8_t)raw[d] * sc;
      z[k] = zv;
      sq = fmaf(zv, zv, sq);
    }
    sq = g4_warp_sum(sq);
    const float inv = rsqrtf(sq / (float)HD + eps);

    const float* cp = cos_compact + (size_t)t * (size_t)ROT_PAIRS;
    const float* sp = sin_compact + (size_t)t * (size_t)ROT_PAIRS;
    float dot = 0.0f;
#pragma unroll
    for (int k = 0; k < 2; ++k) {
      const int i = lane + 32 * k;
      const float c = cp[i];
      const float s = sp[i];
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

// ───────────────────────────── Split-KV 축약 ─────────────────────────────

// grid=(M*n_q), block=128. window>0이면 SWA, 0이면 Global 키 범위(부분합 커널과 같은 식).
// out[d] = Σ_s o_s[d]·e^{m_s-M} / Σ_s l_s·e^{m_s-M}. n_splits <= G4_ATTN_MAX_SPLITS.
extern "C" __global__ void __launch_bounds__(128)
gemma4_attn_splitkv_reduce_f32(const float* __restrict__ partial_o,
                               const float* __restrict__ partial_ml,
                               float* __restrict__ out_f32,
                               const int* __restrict__ positions, int M, int n_q,
                               int head_dim, int window, int n_splits) {
  __shared__ float sw[G4_ATTN_MAX_SPLITS];
  __shared__ float s_inv_l;
  const int task = blockIdx.x;
  if (task >= M * n_q) return;  // 블록 균일 가드
  const int m = task / n_q;
  const int pos = positions[m];
  int lo, chunk, n_active;
  g4_split_geom(pos, window, n_splits, &lo, &chunk, &n_active);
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

// ───────────────────────────── GeGLU / Router / MoE / Softcap ─────────────────────────────

extern "C" __global__ void __launch_bounds__(256)
gemma4_geglu_f32(const float* __restrict__ gate, const float* __restrict__ up,
                 float* __restrict__ out, int n) {
  const int i = blockIdx.x * 256 + threadIdx.x;
  if (i < n) out[i] = g4_gelu_tanh(gate[i]) * up[i];
}

// [M, 2*inter]: 앞 절반 gate, 뒤 절반 up (chunk(2, -1)).
extern "C" __global__ void __launch_bounds__(256)
gemma4_geglu_interleaved_f32(const float* __restrict__ gate_up,
                             float* __restrict__ out, int M, int inter) {
  const int m = blockIdx.y;
  if (m >= M) return;
  const int i = blockIdx.x * 256 + threadIdx.x;
  if (i >= inter) return;
  const float* row = gate_up + (size_t)m * (size_t)(2 * inter);
  out[(size_t)m * (size_t)inter + (size_t)i] =
      g4_gelu_tanh(row[i]) * row[inter + i];
}

extern "C" __global__ void __launch_bounds__(256)
gemma4_router_prep_f32(const float* __restrict__ hidden,
                       const __nv_bfloat16* __restrict__ router_scale_bf16,
                       float* __restrict__ out, int M, int H, float eps) {
  const int row = blockIdx.x;
  if (row >= M) return;
  __shared__ float sm[8];
  const float* xr = hidden + (size_t)row * (size_t)H;
  float* yr = out + (size_t)row * (size_t)H;
  float sq = 0.0f;
  for (int i = threadIdx.x; i < H; i += 256) {
    const float v = xr[i];
    sq = fmaf(v, v, sq);
  }
  sq = g4_block_sum<256>(sq, sm);
  const float inv = rsqrtf(sq / (float)H + eps);
  const float root_size = rsqrtf((float)H);
  for (int i = threadIdx.x; i < H; i += 256) {
    yr[i] = (xr[i] * inv) * g4_bf16_at(router_scale_bf16, i) * root_size;
  }
}

// fp32 softmax -> top_k 내림차순(동률 시 작은 인덱스 우선) -> top_sum 재정규화
// -> * bf16(per_expert_scale[e]).
extern "C" __global__ void __launch_bounds__(128)
gemma4_router_softmax_topk_f32(const float* __restrict__ scores,
                               const __nv_bfloat16* __restrict__ per_expert_scale_bf16,
                               int* __restrict__ topk_idx,
                               float* __restrict__ topk_w, int M,
                               int num_experts, int top_k) {
  constexpr int MAX_EXPERTS = 256;
  const int row = blockIdx.x;
  if (row >= M) return;  // 블록 균일 가드
  __shared__ float probs[MAX_EXPERTS];
  __shared__ float sm[4];
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const float* sr = scores + (size_t)row * (size_t)num_experts;

  float lmax = -3.402823466e+38F;
  for (int e = tid; e < num_experts; e += 128) lmax = fmaxf(lmax, sr[e]);
  lmax = g4_warp_max(lmax);
  if (lane == 0) sm[warp] = lmax;
  __syncthreads();
  const float bmax = fmaxf(fmaxf(sm[0], sm[1]), fmaxf(sm[2], sm[3]));
  __syncthreads();

  float lsum = 0.0f;
  for (int e = tid; e < num_experts; e += 128) {
    const float p = expf(sr[e] - bmax);
    probs[e] = p;
    lsum += p;
  }
  lsum = g4_warp_sum(lsum);
  if (lane == 0) sm[warp] = lsum;
  __syncthreads();
  const float bsum = sm[0] + sm[1] + sm[2] + sm[3];
  const float inv_sum = 1.0f / bsum;
  for (int e = tid; e < num_experts; e += 128) probs[e] *= inv_sum;
  __syncthreads();

  // 워프 0 병렬 top-k(HD-P3-B): 레인별 오름차순 스캔(`p > best` → 같은 최댓값이면 작은 e) 뒤
  // (값 내림차순, 인덱스 오름차순) 워프 축약 → 스레드 0 직렬 스캔과 같은 선택·같은 합산 순서(비트 동일).
  if (warp == 0) {
    float top_sum = 0.0f;
    for (int k = 0; k < top_k; ++k) {
      float bv = -3.402823466e+38F;
      int bi = 0x7fffffff;
      for (int e = lane; e < num_experts; e += 32) {
        const float p = probs[e];
        if (p > bv) {
          bv = p;
          bi = e;
        }
      }
#pragma unroll
      for (int o = 16; o > 0; o >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
        const int oi = __shfl_xor_sync(0xffffffffu, bi, o);
        if (ov > bv || (ov == bv && oi < bi)) {
          bv = ov;
          bi = oi;
        }
      }
      if (bi == 0x7fffffff) bi = 0;  // 전부 NaN이면 직렬 스캔과 같이 0번
      if (lane == 0) {
        topk_idx[(size_t)row * (size_t)top_k + (size_t)k] = bi;
        topk_w[(size_t)row * (size_t)top_k + (size_t)k] = bv;
      }
      top_sum += bv;
      __syncwarp();
      if (lane == 0) probs[bi] = -3.402823466e+38F;
      __syncwarp();
    }
    if (lane == 0) {
      const float inv_top = 1.0f / top_sum;
      for (int k = 0; k < top_k; ++k) {
        const int e = topk_idx[(size_t)row * (size_t)top_k + (size_t)k];
        const float p = topk_w[(size_t)row * (size_t)top_k + (size_t)k] * inv_top;
        topk_w[(size_t)row * (size_t)top_k + (size_t)k] =
            p * g4_bf16_at(per_expert_scale_bf16, e);
      }
    }
  }
}

// 전문가 출력 누적: accum[m, h] = (is_first ? 0 : accum) + topk_w[m, slot] * expert_out[m, h].
// topk_w를 디바이스 포인터에서 직접 읽어 CUDA Graph 호환.
extern "C" __global__ void __launch_bounds__(256)
gemma4_moe_accum_slot_f32(const float* __restrict__ expert_out,
                          float* __restrict__ accum,
                          const float* __restrict__ topk_w, int slot_idx, int M,
                          int H, int top_k, int is_first) {
  const int m = blockIdx.y;
  if (m >= M) return;
  const int h = blockIdx.x * 256 + threadIdx.x;
  if (h >= H) return;
  const float w = topk_w[(size_t)m * (size_t)top_k + (size_t)slot_idx];
  const float v = expert_out[(size_t)m * (size_t)H + (size_t)h];
  float* dst = accum + (size_t)m * (size_t)H + (size_t)h;
  if (is_first)
    *dst = w * v;
  else
    *dst = fmaf(w, v, *dst);
}

extern "C" __global__ void __launch_bounds__(256)
gemma4_logit_softcap_f32(float* __restrict__ logits, int n, float cap) {
  const int i = blockIdx.x * 256 + threadIdx.x;
  if (i < n) logits[i] = cap * tanhf(logits[i] / cap);
}

// 범용 출력 역회전: y[r, b*rot + i] = sign_out[b*rot + i] * scale * H_rot(x[r, b*rot + ..])[i].
// FITQ 1.0은 rot_out을 N을 나누는 임의 2의 거듭제곱으로 허용한다(26B-A4B gate/up: rot_out=64).
// rot==128 고속 경로는 qwen4_rht_out_f32가 담당하고, 그 외 폭만 이 커널을 쓴다.
// grid(N/rot, M), block = clamp(rot/2, 32, 1024), 동적 smem 4*rot B(rot ≤ 8192 → ≤ 32 KiB).
extern "C" __global__ void __launch_bounds__(1024)
gemma4_rht_out_f32(const float* __restrict__ x, const uint32_t* __restrict__ sign_bits,
                   float* __restrict__ y, int N, int rot, float scale) {
  extern __shared__ float g4_rot_sm[];
  const int tid = threadIdx.x;
  const int nt = blockDim.x;
  const size_t off = (size_t)blockIdx.y * N + (size_t)blockIdx.x * rot;
  const int gbase = blockIdx.x * rot;
  for (int i = tid; i < rot; i += nt) g4_rot_sm[i] = x[off + i];
  __syncthreads();
  for (int h = 1; h < rot; h <<= 1) {
    for (int p = tid; p < (rot >> 1); p += nt) {
      const int i = ((p & ~(h - 1)) << 1) | (p & (h - 1));
      const float a = g4_rot_sm[i];
      const float b = g4_rot_sm[i + h];
      g4_rot_sm[i] = a + b;
      g4_rot_sm[i + h] = a - b;
    }
    __syncthreads();
  }
  for (int i = tid; i < rot; i += nt) {
    const int gi = gbase + i;
    const uint32_t neg = (__ldg(sign_bits + (gi >> 5)) >> (gi & 31)) & 1u;
    const float v = g4_rot_sm[i] * scale;
    y[off + i] = neg ? -v : v;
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

// gate_up 슬롯 후처리: y_gu[s][2I](회전 기저) → S_out·H_rot_out·scale_out → GeGLU → S_in·H_rot_in·scale_in → xdn[s][I].
// grid = top_k(슬롯), block = 256, 동적 smem = 3·I·4 B. 전문가 e = ids[s], 부호 비트는 포인터 테이블에서 간접 조회.
extern "C" __global__ void __launch_bounds__(256)
gemma4_moe_gu_post_f32(const float* __restrict__ y_gu, const int* __restrict__ ids,
                       const uint64_t* __restrict__ tb_gu_osign, const uint64_t* __restrict__ tb_dn_sin,
                       float* __restrict__ xdn, int inter, int rot_out, int rot_in, float scale_out,
                       float scale_in) {
  extern __shared__ float g4_moe_sm[];
  float* r = g4_moe_sm;              // [2I]
  float* a = g4_moe_sm + 2 * inter;  // [I]
  const int slot = blockIdx.x;
  const int e = ids[slot];
  const uint32_t* osg = reinterpret_cast<const uint32_t*>(tb_gu_osign[e]);
  const uint32_t* isg = reinterpret_cast<const uint32_t*>(tb_dn_sin[e]);
  const int n2 = 2 * inter;
  const float* src = y_gu + (size_t)slot * (size_t)n2;
  for (int i = threadIdx.x; i < n2; i += blockDim.x) r[i] = src[i];
  __syncthreads();
  g4_fwht_blocks(r, n2, rot_out);
  for (int i = threadIdx.x; i < n2; i += blockDim.x) {
    const float v = r[i] * scale_out;
    r[i] = g4_sign_bit(osg, i) ? -v : v;
  }
  __syncthreads();
  for (int i = threadIdx.x; i < inter; i += blockDim.x) {
    const float g = g4_gelu_tanh(r[i]) * r[inter + i];
    a[i] = g4_sign_bit(isg, i) ? -g : g;
  }
  __syncthreads();
  g4_fwht_blocks(a, inter, rot_in);
  float* dst = xdn + (size_t)slot * (size_t)inter;
  for (int i = threadIdx.x; i < inter; i += blockDim.x) dst[i] = a[i] * scale_in;
}

// 64점 FWHT(워프 1개, 레인 l이 원소 l·l+32 보유): 단계 h=1..16은 레인 xor 셔플, h=32는 레인 내.
// 각 나비는 g4_fwht_blocks와 같은 a+b / a−b(같은 h 오름차순) → 비트 동일.
__device__ __forceinline__ void g4_fwht64_warp(float& v0, float& v1, int lane) {
#pragma unroll
  for (int h = 1; h < 32; h <<= 1) {
    const float o0 = __shfl_xor_sync(0xffffffffu, v0, h);
    const float o1 = __shfl_xor_sync(0xffffffffu, v1, h);
    if (lane & h) {
      v0 = o0 - v0;
      v1 = o1 - v1;
    } else {
      v0 = v0 + o0;
      v1 = v1 + o1;
    }
  }
  const float a = v0, b = v1;
  v0 = a + b;
  v1 = a - b;
}

// HD-P3-B: gemma4_moe_gu_post_f32의 rot_out = rot_in = 64 특수화. 청크 b의 down 입력은 gate 청크 b와
// up 청크 I/64+b에만 의존하므로 (슬롯, 청크)당 워프 1개가 독립 처리한다(블록 배리어 0, 8블록 → 22블록).
// grid = ceil(top_k·I/64 / 4), block = 128. xq != null이면 down A8 입력(xq[slot·I], xs[slot·I/64 + b])도 기록.
extern "C" __global__ void __launch_bounds__(128)
gemma4_moe_gu_post_r64_f32(const float* __restrict__ y_gu, const int* __restrict__ ids,
                           const uint64_t* __restrict__ tb_gu_osign, const uint64_t* __restrict__ tb_dn_sin,
                           float* __restrict__ xdn, int8_t* __restrict__ xq, float2* __restrict__ xs, int inter,
                           int top_k, float scale_out, float scale_in) {
  const int nchunk = inter >> 6;
  const int gw = blockIdx.x * 4 + (threadIdx.x >> 5);
  if (gw >= top_k * nchunk) return;  // 워프 균일 가드
  const int lane = threadIdx.x & 31;
  const int slot = gw / nchunk;
  const int b = gw - slot * nchunk;
  const int e = ids[slot];
  const uint32_t* osg = reinterpret_cast<const uint32_t*>(tb_gu_osign[e]);
  const uint32_t* isg = reinterpret_cast<const uint32_t*>(tb_dn_sin[e]);
  const float* src = y_gu + (size_t)slot * (size_t)(2 * inter);
  const int i0 = b * 64 + lane, i1 = i0 + 32;
  float g0 = src[i0], g1 = src[i1];
  float u0 = src[inter + i0], u1 = src[inter + i1];
  g4_fwht64_warp(g0, g1, lane);
  g4_fwht64_warp(u0, u1, lane);
  g0 *= scale_out; g1 *= scale_out; u0 *= scale_out; u1 *= scale_out;
  if (g4_sign_bit(osg, i0)) g0 = -g0;
  if (g4_sign_bit(osg, i1)) g1 = -g1;
  if (g4_sign_bit(osg, inter + i0)) u0 = -u0;
  if (g4_sign_bit(osg, inter + i1)) u1 = -u1;
  float a0 = g4_gelu_tanh(g0) * u0;
  float a1 = g4_gelu_tanh(g1) * u1;
  if (g4_sign_bit(isg, i0)) a0 = -a0;
  if (g4_sign_bit(isg, i1)) a1 = -a1;
  g4_fwht64_warp(a0, a1, lane);
  float* dst = xdn + (size_t)slot * (size_t)inter;
  dst[i0] = a0 * scale_in;
  dst[i1] = a1 * scale_in;
  if (xq != nullptr) {  // HD-P3-B2: down 입력 A8 양자화 융합(청크 b = 64원소). 레인 원소 (i0, i1) → 짝/홀 재배치.
    __syncwarp();
    const float* src2 = dst + b * 64;
    g4_quant64_warp(src2[2 * lane], src2[2 * lane + 1], lane, xq + (size_t)slot * inter + b * 64,
                    xs + (size_t)gw);
  }
}

// down 슬롯 합산: y_dn[s][H](회전 기저, rot_out=128) → 슬롯별 S_out·H_128·scale → accum[H] = Σ_s w[s]·o_s
// (s=0은 w·o, 이후 fmaf(w, o, acc) — moe_accum_slot 직렬 호출과 같은 순서). grid = H/128, block = 256(워프 = 슬롯).
extern "C" __global__ void __launch_bounds__(256)
gemma4_moe_dn_reduce_f32(const float* __restrict__ y_dn, const int* __restrict__ ids,
                         const uint64_t* __restrict__ tb_dn_osign, const float* __restrict__ topk_w,
                         float* __restrict__ accum, int H, int top_k, float scale) {
  const int base = blockIdx.y * top_k;
  ids += base; topk_w += base;
  y_dn += (size_t)base * H; accum += (size_t)blockIdx.y * H;
  __shared__ float part[8][128];
  const int blk = blockIdx.x;
  const int slot = threadIdx.x >> 5;
  if (slot < top_k) {  // 워프 균일 가드
    const int e = ids[slot];
    const uint32_t* osg = reinterpret_cast<const uint32_t*>(tb_dn_osign[e]);
    float* v = part[slot];
    const float* src = y_dn + (size_t)slot * (size_t)H + (size_t)blk * 128;
    const int lane = threadIdx.x & 31;
    for (int i = lane; i < 128; i += 32) v[i] = src[i];
    __syncwarp();
    for (int h = 1; h < 128; h <<= 1) {
      for (int p = lane; p < 64; p += 32) {
        const int i = ((p & ~(h - 1)) << 1) | (p & (h - 1));
        const float a = v[i];
        const float b = v[i + h];
        v[i] = a + b;
        v[i + h] = a - b;
      }
      __syncwarp();
    }
    for (int i = lane; i < 128; i += 32) {
      const float o = v[i] * scale;
      v[i] = g4_sign_bit(osg, blk * 128 + i) ? -o : o;
    }
  }
  __syncthreads();
  if (threadIdx.x < 128) {
    const int j = threadIdx.x;
    float acc = topk_w[0] * part[0][j];
    for (int s = 1; s < top_k; ++s) acc = fmaf(topk_w[s], part[s][j], acc);
    accum[(size_t)blk * 128 + j] = acc;
  }
}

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
  for (int i = tid; i < rot; i += nt) y[off + i] = g4_rq_sm[i] * scale;
  const int lane = tid & 31;
  for (int sb = tid >> 5; sb < (rot >> 6); sb += nt >> 5) {  // 워프 균일 루프
    const float v0 = g4_rq_sm[sb * 64 + 2 * lane] * scale;
    const float v1 = g4_rq_sm[sb * 64 + 2 * lane + 1] * scale;
    g4_quant64_warp(v0, v1, lane, xq + off + (size_t)sb * 64, xs + ((off >> 6) + sb));
  }
}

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
#pragma unroll 4
    for (int c = sub * 32 + lane; c < chunks; c += 32 * WPR) {
      const uint4 w = __ldg(wrow + c);
      const uint4 xv = __ldg(xr + c);
      int ia = g4_dp4a((int)(w.x ^ 0x80808080u), (int)xv.x, 0);
      ia = g4_dp4a((int)(w.y ^ 0x80808080u), (int)xv.y, ia);
      ia = g4_dp4a((int)(w.z ^ 0x80808080u), (int)xv.z, ia);
      ia = g4_dp4a((int)(w.w ^ 0x80808080u), (int)xv.w, ia);
      acc = fmaf(__ldg(reinterpret_cast<const float*>(xs + (c >> 2))), (float)ia, acc);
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
  extern "C" __global__ void __launch_bounds__(256) gemma4_p8_plain8_w##WPR(                           \
      const int8_t* __restrict__ xq, const float2* __restrict__ xs, const uint8_t* __restrict__ u8,     \
      const __half* __restrict__ sr, float* __restrict__ y, int N, int K) {                            \
    const size_t off = (size_t)blockIdx.y * K;                                                       \
    g4p8_plain8_body<WPR>(xq + off, xs + off / 64, u8, sr, y + blockIdx.y * N, N, K);                                                    \
  }
G4P8_PLAIN8_KERNEL(1)
G4P8_PLAIN8_KERNEL(2)
G4P8_PLAIN8_KERNEL(4)
G4P8_PLAIN8_KERNEL(8)


// HD-P3-C. 한 CTA가 행 전체를 처리한다. 긴 행은 선행 RHT 출력을 두 번 읽는다.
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

// 질의 8개가 8행의 KV 타일을 공유한다. Global 원본 Wk의 정규화와 회전은 타일당 한 번.
// 물리 링은 미확정 행까지 수용하지만 각 질의의 논리 윈도우는 그대로 유지한다.
template<int D>
__device__ __forceinline__ void g4_tile(const float* q, const uint8_t* kv, const __nv_bfloat16* kn,
    const float* cs, const float* sn, const int* pos, float* out, int M, int nq, int nk, int window,
    int cap, int cell, int vo, int meta, float eps) {
  constexpr int V = D / 32;
  __shared__ float keys[8][D], vals[8][D];
  const int w = threadIdx.x / 32, l = threadIdx.x % 32;
  const int head = blockIdx.x, kh = head / (nq/nk);
  const int first = blockIdx.y * 8, r = first + w;
  const int end = pos[min(M-1, first+7)], here = pos[min(M-1,r)];
  const size_t off = ((size_t)min(r,M-1)*nq + head)*D + l;
  float query[V], acc[V] = {};
#pragma unroll
  for (int i=0;i<V;i++) query[i]=q[off+32*i];
  float mx=G4_NEG_BIG, den=0.f;
  for (int b = D==512 ? 0 : max(0,pos[first]+1-window); b<=end; b+=8) {
    const int t = min(b+w,end);
    const uint8_t* src=kv+(size_t)(D==512 ? t : t%cap)*cell;
    const __half* sc=reinterpret_cast<const __half*>(src+meta)+kh*(D/128);
    const int8_t* raw=reinterpret_cast<const int8_t*>(src)+kh*D+l;
    float z[V], sq=0.f;
#pragma unroll
    for (int i=0;i<V;i++) {
      z[i]=raw[i*32]*__half2float(sc[i/4]);
      sq=fmaf(z[i],z[i],sq);
    }
    if constexpr (D==512) {
      const float inv=rsqrtf(g4_warp_sum(sq)/D+eps);
#pragma unroll
      for(int i=0;i<8;i++) {
        int d=l+32*i;
        float a=z[i]*inv, u=z[i+8]*inv;
        vals[w][d]=a; vals[w][d+256]=u;
        a*=g4_bf16_at(kn,d); u*=g4_bf16_at(kn,d+256);
        if(i<2) {
          float co=cs[t*64+d], si=sn[t*64+d];
          keys[w][d]=a*co-u*si; keys[w][d+256]=u*co+a*si;
        } else { keys[w][d]=a; keys[w][d+256]=u; }
      }
    } else {
#pragma unroll
      for(int i=0;i<V;i++) {
        keys[w][l+32*i]=z[i];
        vals[w][l+32*i]=raw[vo+i*32]*__half2float(sc[nk*2+i/4]);
      }
    }
    __syncthreads();
#pragma unroll 1
    for (int j=0;j<8 && b+j<=here;j++) {
      if(D==256 && here-b-j>=window) continue;
      float dot=0;
#pragma unroll
      for(int i=0;i<V;i++) dot=fmaf(query[i],keys[j][l+32*i],dot);
      dot=g4_warp_sum(dot);
      float nm=fmaxf(mx,dot), a=__expf(mx-nm), p=__expf(dot-nm);
      den=den*a+p; mx=nm;
#pragma unroll
      for(int i=0;i<V;i++) acc[i]=acc[i]*a+p*vals[j][l+32*i];
    }
    __syncthreads();
  }
  if(r<M) {
#pragma unroll
    for(int i=0;i<V;i++) out[off+32*i]=acc[i]/den;
  }
}
#define G4_TILE(D) \
extern "C" __global__ void __launch_bounds__(256) gemma4_tile_##D( \
 const float* q, const uint8_t* kv, const __nv_bfloat16* kn, const float* cs, const float* sn, \
 const int* pos, float* out, int M, int nq, int nk, int window, int cap, int cell, int vo, int meta, float eps) { \
 g4_tile<D>(q,kv,kn,cs,sn,pos,out,M,nq,nk,window,cap,cell,vo,meta,eps); }
G4_TILE(256)
G4_TILE(512)


// 26B down K=704는 공용 K128 커널에서 끝 64열을 잃는다. 같은 작업 목록을 K32 IMMA로 소비한다.
#include "qwen4_pf_decode.cuh"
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

// 작은 N은 CTA 병렬성을 위해 기존 1행 블록을 유지한다.
// HD-P3-D: 검증 M≤8행을 블록 1개(R=8)가 처리해 가중치 타일을 한 번만 디코드·적재한다(이전 R=4·grid.y=2는
// 같은 타일을 두 번 읽었다). 행마다 fa/ia 누산·축소 순서는 R과 무관하므로 M=1 AR과 비트 동일하다.
#define G4_VERIFY4(T, NAME) \
extern "C" __global__ void __launch_bounds__(256) gemma4_verify4_##NAME( \
 const int8_t* xq,const float2* xs,const uint32_t* st,const __half* sr,float* y,int K,float unit,int M) { \
  __shared__ __align__(16) uint32_t ring[8*G4P8Ring<8>::WARP_WORDS]; \
  __shared__ float red[64][16]; \
  __shared__ float2 ssc[G4P8_MAX_CHUNKS]; \
  g4p8_gemv_body<T,8,8>(xq,xs,st,sr,y,K,unit,blockIdx.x,ring,red,ssc,M); \
}
G4_VERIFY4(0,t2) G4_VERIFY4(1,t2p5) G4_VERIFY4(2,t3) G4_VERIFY4(3,t3p5)
G4_VERIFY4(4,t4) G4_VERIFY4(5,t5) G4_VERIFY4(6,t6)

// HD-P3-B3: N이 작아 AR이 NW=16·32를 쓰는 packed(26B k_proj 2048·1024 등)도 검증 M≤8행을 블록 1개(R=8)로 처리한다.
// 이전에는 grid.y = M으로 같은 가중치를 M번 읽었다(26B 검증 t6_w16 29.9 µs × 26). NW는 AR과 같아 행별 결과 비트 동일.
#define G4_VERIFYW(T, NAME, NW) \
extern "C" __global__ void __launch_bounds__(NW * 32) gemma4_verify_w##NW##_##NAME( \
 const int8_t* xq,const float2* xs,const uint32_t* st,const __half* sr,float* y,int K,float unit,int M) { \
  __shared__ __align__(16) uint32_t ring[NW*G4P8Ring<NW>::WARP_WORDS]; \
  __shared__ float red[8*NW][16]; \
  __shared__ float2 ssc[G4P8_MAX_CHUNKS]; \
  g4p8_gemv_body<T,NW,8>(xq,xs,st,sr,y,K,unit,blockIdx.x,ring,red,ssc,M); \
}
G4_VERIFYW(0,t2,16) G4_VERIFYW(1,t2p5,16) G4_VERIFYW(2,t3,16) G4_VERIFYW(3,t3p5,16)
G4_VERIFYW(4,t4,16) G4_VERIFYW(5,t5,16) G4_VERIFYW(6,t6,16)
#undef G4_VERIFYW

extern "C" __global__ void __launch_bounds__(256)
gemma4_verify_plain(const int8_t* xq, const float2* xs, const uint8_t* u8,
                    const __half* sr, float* y, int N, int K, int M) {
  const int lane=threadIdx.x%32, n=blockIdx.x*8+threadIdx.x/32;
  if(n>=N) return;
  float acc[8]={};
  for(int c=lane;c<K/16;c+=32) {
    const uint4 w=*reinterpret_cast<const uint4*>(u8+(size_t)n*K+c*16);
#pragma unroll
    for(int j=0;j<8;j++) if(j<M) {
      const uint4 v=*reinterpret_cast<const uint4*>(xq+j*K+c*16);
      int a=g4_dp4a(w.x^0x80808080u,v.x,0);
      a=g4_dp4a(w.y^0x80808080u,v.y,a);
      a=g4_dp4a(w.z^0x80808080u,v.z,a);
      a=g4_dp4a(w.w^0x80808080u,v.w,a);
      acc[j]=fmaf(xs[j*(K/64)+c/4].x,(float)a,acc[j]);
    }
  }
#pragma unroll
  for(int j=0;j<8;j++) if(j<M) {
    const float val=g4_warp_sum(acc[j]);
    if(!lane) y[(size_t)j*N+n]=val*__half2float(sr[n]);
  }
}


// HD-P3-D: N≤2048 plain8 검증(M=2..8). 이전에는 `gemma4_p8_plain8_w{WPR}`를 grid.y = M으로 실행해 같은 가중치
// 행을 M번 읽었다. 여기서는 레인의 16B 가중치 청크를 한 번 읽고 M행에 곱한다. 레인 청크 배치(c = sub·32 + lane,
// 보폭 32·WPR)·행별 FMA 순서·워프 합·워프 간 합(0 + red[0] + … + red[WPR-1])이 `g4p8_plain8_body<WPR>`와 같아
// M=1 AR과 비트 동일하다.
template <int WPR>
__device__ __forceinline__ void g4_verify_plain_w(const int8_t* __restrict__ xq, const float2* __restrict__ xs,
                                                  const uint8_t* __restrict__ u8, const __half* __restrict__ s_row,
                                                  float* __restrict__ y, int N, int K, int M) {
  __shared__ float red[8][8];
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  const int rpb = 8 / WPR;
  const int row = blockIdx.x * rpb + warp / WPR;
  const int sub = warp % WPR;
  float acc[8] = {};
  if (row < N) {
    const uint4* wrow = reinterpret_cast<const uint4*>(u8 + (size_t)row * K);
    const int chunks = K >> 4;
    for (int c = sub * 32 + lane; c < chunks; c += 32 * WPR) {
      const uint4 w = __ldg(wrow + c);
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        if (j < M) {
          const uint4 xv = __ldg(reinterpret_cast<const uint4*>(xq + (size_t)j * K) + c);
          int ia = g4_dp4a((int)(w.x ^ 0x80808080u), (int)xv.x, 0);
          ia = g4_dp4a((int)(w.y ^ 0x80808080u), (int)xv.y, ia);
          ia = g4_dp4a((int)(w.z ^ 0x80808080u), (int)xv.z, ia);
          ia = g4_dp4a((int)(w.w ^ 0x80808080u), (int)xv.w, ia);
          acc[j] = fmaf(__ldg(reinterpret_cast<const float*>(xs + (size_t)j * (K >> 6) + (c >> 2))), (float)ia, acc[j]);
        }
      }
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
    g4_verify_plain_w<WPR>(xq, xs, u8, sr, y, N, K, M);                                                \
  }
G4_VERIFY_PLAIN_W(2)
G4_VERIFY_PLAIN_W(4)
G4_VERIFY_PLAIN_W(8)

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

// 청크 라우터(ExactBf16): y[M,N] = x[M,K]·W[N,K]ᵀ, f32 누산. 64행×32열 타일, BK=32,
// 스레드당 2행×4열. 행마다 GEMV를 반복하면 가중치를 M번 다시 읽는다. N%32==0, K%32==0.
extern "C" __global__ void __launch_bounds__(256)
gemma4_bf16_gemm(const float* __restrict__ x, const __nv_bfloat16* __restrict__ w,
                 float* __restrict__ y, int M, int N, int K) {
  __shared__ __align__(16) float xs[32][66];
  __shared__ __align__(16) float ws[32][36];
  const int tid = threadIdx.x, m0 = blockIdx.y * 64, n0 = blockIdx.x * 32;
  const int tm = (tid >> 3) * 2, tn = (tid & 7) * 4;
  float acc[2][4] = {};
  for (int k0 = 0; k0 < K; k0 += 32) {
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      const int i = tid + j * 256, r = i >> 5, c = i & 31;
      xs[c][r] = m0 + r < M ? x[(size_t)(m0 + r) * K + k0 + c] : 0.f;
    }
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const int i = tid + j * 256, r = i >> 5, c = i & 31;
      ws[c][r] = __bfloat162float(w[(size_t)(n0 + r) * K + k0 + c]);
    }
    __syncthreads();
#pragma unroll
    for (int k = 0; k < 32; ++k) {
      const float2 a = *reinterpret_cast<const float2*>(&xs[k][tm]);
      const float4 b = *reinterpret_cast<const float4*>(&ws[k][tn]);
      acc[0][0] = fmaf(a.x, b.x, acc[0][0]); acc[0][1] = fmaf(a.x, b.y, acc[0][1]);
      acc[0][2] = fmaf(a.x, b.z, acc[0][2]); acc[0][3] = fmaf(a.x, b.w, acc[0][3]);
      acc[1][0] = fmaf(a.y, b.x, acc[1][0]); acc[1][1] = fmaf(a.y, b.y, acc[1][1]);
      acc[1][2] = fmaf(a.y, b.z, acc[1][2]); acc[1][3] = fmaf(a.y, b.w, acc[1][3]);
    }
    __syncthreads();
  }
#pragma unroll
  for (int r = 0; r < 2; ++r)
    if (m0 + tm + r < M)
      *reinterpret_cast<float4*>(y + (size_t)(m0 + tm + r) * N + n0 + tn) =
          make_float4(acc[r][0], acc[r][1], acc[r][2], acc[r][3]);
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

template<int D>
struct G4Pack {
  uint32_t k[D/16][32][4];
  uint32_t v[D][8];
  float ks[D/128][32], vs[D/128][32];
};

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
    int cell,int vo,int meta,float eps,const uint8_t* kv2,int split,const int* tab,int ntab) {
  __shared__ unsigned vv[4][D/4];
  const int w=threadIdx.x/32, l=threadIdx.x%32, h=blockIdx.y;
  int i=blockIdx.x%8, r=i*4+w;
  const int base=TAB?tab[h*ntab+blockIdx.x/8]*32:first+blockIdx.x/8*32;
  int t=min(base+r,(unsigned)last);
  G4Pack<D>& tile=pack[(blockIdx.x/8)*nk+h];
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
 g4_prepare<D>(kv,kn,cs,sn,pack,first,last,nk,cap,cell,vo,meta,eps,kv2,split,nullptr,0); }
G4_PREP(256)
G4_PREP(512)
#define G4_PREP2(D) \
extern "C" __global__ void __launch_bounds__(128) gemma4_prepare2_##D( \
 const uint8_t* kv,const __nv_bfloat16* kn,const float* cs,const float* sn,G4Pack<D>* pack, \
 int first,int last,int nk,int cap,int cell,int vo,int meta,float eps,const uint8_t* kv2,int split) { \
 g4_prepare<D,true>(kv,kn,cs,sn,pack,first,last,nk,cap,cell,vo,meta,eps,kv2,split,nullptr,0); }
G4_PREP2(256)
G4_PREP2(512)
// HD-PF-2000 전역 희소 접두 팩: 타일 b(0..ntab) = tab[h*ntab+b]번째 32키 타일(KV 헤드별 선택).
extern "C" __global__ void __launch_bounds__(128) gemma4_prepare2t_512(
    const uint8_t* kv, const __nv_bfloat16* kn, const float* cs, const float* sn, G4Pack<512>* pack,
    int last, int nk, int cell, int meta, float eps, const int* tab, int ntab) {
  g4_prepare<512, true, true>(kv, kn, cs, sn, pack, 0, last, nk, 1, cell, 0, meta, eps, kv, 0x7fffffff, tab, ntab);
}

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
template <int D, bool SWA, bool ONE = false>
__device__ __forceinline__ void g4_softmax_pv(const G4Pack<D>& tile, float (&score)[4][4], float (&acc)[32][4],
                                              float (&mx)[2], float (&den)[2], int start, int row, int k0,
                                              bool pre, int end, int window, int col) {
  const int l = threadIdx.x % 32, g = l / 4, t = l % 4;
  const bool full = pre || (k0 + 31 <= start + row && (!SWA || start + row + 15 - k0 < window));
  float corr[2];
#pragma unroll
  for (int a = 0; a < 2; a++) {
    const int here = start + row + g + 8 * a;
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
          if (key > here || key > end || (SWA && here - key >= window)) s = G4_NEG_BIG;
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
template <bool ONE>
__device__ __forceinline__ void g4_imma2_256(const unsigned* q, const float* qs, const G4Pack<256>* __restrict__ pack,
                                             float* out, int start, int first, int M, int nq, int nk, int window) {
  constexpr int D = 256, PL = ONE ? 1 : 2;
  __shared__ uint4 qfs[4][PL * 8 * 32];
  const int l = threadIdx.x % 32, g = l / 4, w = threadIdx.x / 32;
  const int h = blockIdx.x, kh = h / (nq / nk), row = 16 * (blockIdx.y * 4 + w);
  if (row >= M) return;
  const int r0 = min(row + g, M - 1) * nq + h, r1 = min(row + g + 8, M - 1) * nq + h;
  g4_qfrag_fill<PL>(qfs[w], q, row, M, nq, h, D / 4, 0, (size_t)M * nq * (D / 4));
  const float qsr[2][2] = {{qs[r0 * 2], qs[r0 * 2 + 1]}, {qs[r1 * 2], qs[r1 * 2 + 1]}};
  float acc[32][4] = {}, mx[2] = {G4_NEG_BIG, G4_NEG_BIG}, den[2] = {};
  const int end = start + min(M - 1, row + 15);
  for (int b = max(0, (start + row - window + 1 - first) / 32); first + b * 32 <= end; b++) {
    const G4Pack<D>& tile = pack[b * nk + kh];
    float score[4][4] = {};
    g4_qk2<D, ONE>(qfs[w], tile, 0, qsr, score);
    g4_softmax_pv<D, true, ONE>(tile, score, acc, mx, den, start, row, first + b * 32, false, end, window, 0);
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

// D=512(Global): 워프 쌍이 질의 16행 공유, 각 워프는 QK 절반(블록 2hf, 2hf+1)과 자기 256열 PV.
// 부분 점수는 SMEM 이중 버퍼로 교환(p0+p1, gemma4_imma_512s와 같은 순서).
// HD-PF-2000: ONE = 1-pass(QK hi + P u8). SPARSE = 행 묶음(16행, 첫 위치 p0)마다 국소 시작 타일
// L0 = max(0, p0 - lw + 1) / 32를 두고, 팩 앞 npre개 접두(싱크 + 선택, tab 오름차순) 중 L0 앞 타일(마스크 없음)과
// 국소 타일 L0..마지막 키 타일(팩 인덱스 npre + ti - first/32, 인과 마스크)만 본다. 행당 키 ≈ 싱크 + 선택 + lw.
template <bool Stream, bool ONE = false, bool SPARSE = false>
__device__ __forceinline__ void g4_imma2_512s(const unsigned* q, const float* qs,
    const G4Pack<512>* __restrict__ pack, float* out, int start, int first, int M, int nq, int nk,
    int window, int last, float2* state, int npre = 0, const int* tab = nullptr, int lw = 0) {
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
  const int end = Stream ? min(row_end, last) : row_end;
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
  int np = 0, l0 = first >> 5, poff = 0;
  if constexpr (SPARSE) {
    l0 = max(0, start + row - lw + 1) >> 5;
    const int* tb = tab + kh * npre;
    while (np < npre && tb[np] < l0) np++;  // 워프 쌍 균일
    poff = npre + l0 - (first >> 5);
  }
  // 연속 경로: 타일 b의 첫 키 = first + 32b(기존과 같다). 희소: 접두 b < np, 국소 타일 l0 + (b - np).
  const int nb = SPARSE ? np + (end >> 5) - l0 + 1 : (end - first) / 32 + 1;  // end >= first(스트림은 위에서 반환)
  for (int b = 0; b < nb; b++) {
    const bool pre = SPARSE && b < np;
    const G4Pack<D>& tile = pack[(SPARSE ? (pre ? b : poff + b - np) : b) * nk + kh];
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
    g4_softmax_pv<D, false, ONE>(tile, score, acc, mx, den, start, row, k0, pre, end, window, col);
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

// 희소 후보 타일 요약: 정규화·p-RoPE 후 32키의 차원별 [중앙 (mx+mn)/2 | alpha·반경 (mx-mn)/2] 1024원소를
// 타일당 1스케일 int8로 낸다(질의 [q | |q|]와의 내적 = q·mid + alpha·|q|·rad, alpha=1이면 최대 점수 상한).
// K 재구성 식은 g4_prepare<512>와 같다. grid=(타일 수, nk), 128스레드(워프당 키 8개).
extern "C" __global__ void __launch_bounds__(128)
gemma4_tile_sum_512(const uint8_t* kv, const __nv_bfloat16* kn, const float* cs, const float* sn, int8_t* sum,
                    float* sscale, int t0, int ldt, int cell, int meta, float eps, float alpha) {
  __shared__ float pmn[4][16][32], pmx[4][16][32];
  const int w = threadIdx.x >> 5, l = threadIdx.x & 31, h = blockIdx.y, tile = t0 + blockIdx.x;
  float mn[16], mx[16];
#pragma unroll
  for (int j = 0; j < 16; j++) {
    mn[j] = 3.402823466e+38F;
    mx[j] = G4_NEG_BIG;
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
    }
  }
#pragma unroll
  for (int j = 0; j < 16; j++) {
    pmn[w][j][l] = mn[j];
    pmx[w][j][l] = mx[j];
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
template <int HD>
__device__ __forceinline__ void g4df_attn_body(const float* __restrict__ qo, const __half* __restrict__ ring_k,
                                               const __half* __restrict__ ring_vt, const int* __restrict__ meta,
                                               float* __restrict__ part_o, float* __restrict__ part_ml,
                                               int nq, int nkv, int cells, int window, int causal, float scale) {
  constexpr int DW = HD / 4, KS = DW / 16, NT = DW / 8;
  __shared__ float sS[2][4][16][17];
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, c = lane & 3;
  const int G = nq / nkv, MT = G >> 1;
  const int kvh = blockIdx.x / MT, mt = blockIdx.x - kvh * MT;
  const int sp = blockIdx.y, nsp = gridDim.y;
  const int h0 = kvh * G + mt * 2;  // 행 g → 헤드 h0, 행 g+8 → 헤드 h0+1, 블록 행 t = g
  const int s = meta[0];
  const int d0 = warp * DW;
  // Q A 조각(전 키 공통, 레지스터 상주).
  uint32_t qa[KS][4];
#pragma unroll
  for (int ks = 0; ks < KS; ++ks) {
    const int dd = d0 + ks * 16 + 2 * c;
    const float* q0 = qo + ((size_t)g * nq + h0) * HD + dd;
    const float* q1 = qo + ((size_t)g * nq + h0 + 1) * HD + dd;
    qa[ks][0] = g4df_h2(q0[0], q0[1]);
    qa[ks][1] = g4df_h2(q1[0], q1[1]);
    qa[ks][2] = g4df_h2(q0[8], q0[9]);
    qa[ks][3] = g4df_h2(q1[8], q1[9]);
  }
  const int cs0 = max(0, meta[4]);  // 문맥 시작(프리필 탭을 받지 못한 앞 위치는 가린다)
  const int lo_t = window > 0 ? max(cs0, s + g - window + 1) : cs0;
  const int hi_t = causal ? s + g + 1 : s + 8;
  const int lo_min = window > 0 ? max(cs0, s - window + 1) : cs0;
  const int t0 = lo_min & ~15;
  const int ntile = (s + 8 - t0 + 15) >> 4;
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
        const bool vis = kp >= lo_t && kp < hi_t;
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

#define G4DF_ATTN(HD)                                                                                       \
  extern "C" __global__ void __launch_bounds__(128) g4df_attn_##HD(                                         \
      const float* qo, const __half* ring_k, const __half* ring_vt, const int* meta, float* part_o,        \
      float* part_ml, int nq, int nkv, int cells, int window, int causal, float scale) {                   \
    g4df_attn_body<HD>(qo, ring_k, ring_vt, meta, part_o, part_ml, nq, nkv, cells, window, causal, scale); \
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

// ── 0 채우기(링 초기화: 마스크된 키의 V가 NaN이면 0·NaN이 PV를 오염시킨다) ──
extern "C" __global__ void __launch_bounds__(256) g4df_zero(uint4* __restrict__ p, long long n16) {
  for (long long i = (long long)blockIdx.x * 256 + threadIdx.x; i < n16; i += (long long)gridDim.x * 256)
    p[i] = make_uint4(0u, 0u, 0u, 0u);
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

namespace g4q {
using u32 = uint32_t;
constexpr float kNorm128 = 0.08838834764831844f;

__device__ __forceinline__ void bfly(float& a, float& b) {
  const float x = a;
  a = x + b;
  b = x - b;
}
__device__ __forceinline__ float fstep(float x, int d) {
  const float y = __shfl_xor_sync(0xffffffffu, x, d);
  return (threadIdx.x & d) ? y - x : x + y;
}
// fq2::fht128과 같은 연산 순서.
__device__ __forceinline__ float4 fht128(float4 x) {
  bfly(x.x, x.y); bfly(x.z, x.w);
  bfly(x.x, x.z); bfly(x.y, x.w);
#pragma unroll
  for (int d = 1; d < 32; d *= 2) {
    x.x = fstep(x.x, d); x.y = fstep(x.y, d);
    x.z = fstep(x.z, d); x.w = fstep(x.w, d);
  }
  return x;
}
__device__ __forceinline__ float4 signs4(float4 x, const u32* bits, u32 i) {
  if (bits) {
    const u32 s = bits[i >> 5] >> (i & 31);
    if (s & 1) x.x = -x.x;
    if (s & 2) x.y = -x.y;
    if (s & 4) x.z = -x.z;
    if (s & 8) x.w = -x.w;
  }
  return x;
}
__device__ __forceinline__ float accumulate(float y, int dot, float scale, float centre, int sum) {
  return fmaf(scale, float(dot) - centre * float(sum), y);
}
__device__ __forceinline__ void cp16_cg(void* dst, const void* src) {
  const u32 d = (u32)__cvta_generic_to_shared(dst);
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(d), "l"(src));
}
__device__ __forceinline__ void cp16_ca_z(void* dst, const void* src, u32 src_bytes) {
  const u32 d = (u32)__cvta_generic_to_shared(dst);
  asm volatile("cp.async.ca.shared.global [%0], [%1], 16, %2;" ::"r"(d), "l"(src), "r"(src_bytes));
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;"); }
template <int N>
__device__ __forceinline__ void cp_wait() { asm volatile("cp.async.wait_group %0;" ::"n"(N)); }
__device__ __forceinline__ void mma_act_w(int4& d, u32 a0, u32 a1, u32 a2, u32 a3, u32 b0, u32 b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
      : "+r"(d.x), "+r"(d.y), "+r"(d.z), "+r"(d.w)
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
// fq2::tile_row_m16과 같은 디코드(C=9·11 3워드 무분기, 그 밖은 공용 tile_row).
template <int C>
__device__ __forceinline__ uint4 tile_row_m16(const u32* w, int r) {
  using fq2::fold;
  if constexpr (C == 9) {
    constexpr u32 k00 = FQ2_K0[0], k01 = FQ2_K0[1], k02 = FQ2_K0[2], k03 = FQ2_K0[3];
    constexpr u32 pairs = 0x03030303u, mask24 = 0x00ffffffu;
    const int bit_end = 24 * (r + 1);
    const int i2 = (bit_end - 1) >> 5;
    const int i1 = i2 ? i2 - 1 : 11;
    const int i0 = i1 ? i1 - 1 : 11;
    const u32 sh = ((bit_end - 1) & 31) + 1;
    const u32 w2 = w[i2], w1 = w[i1], w0 = w[i0];
    const u32 hi = __funnelshift_lc(w2, w1, sh);
    const u32 lo = __funnelshift_lc(w1, w0, sh);
    const u32 q0 = fold((__funnelshift_rc(hi, lo, 18) & mask24) * k00);
    const u32 q1 = fold((__funnelshift_rc(hi, lo, 12) & mask24) * k01);
    const u32 q2 = fold((__funnelshift_rc(hi, lo, 6) & mask24) * k02);
    const u32 q3 = fold((hi & mask24) * k03);
    const u32 v = w[12 + r];
    return make_uint4(q0 + 4u * (v & pairs), q1 + 4u * ((v >> 2) & pairs), q2 + 4u * ((v >> 4) & pairs),
                      q3 + 4u * ((v >> 6) & pairs));
  } else if constexpr (C == 11) {
    constexpr u32 k00 = FQ2_K0[0], k01 = FQ2_K0[1], k02 = FQ2_K0[2], k03 = FQ2_K0[3];
    constexpr u32 k10 = FQ2_K1[0], k11 = FQ2_K1[1], k12 = FQ2_K1[2], k13 = FQ2_K1[3];
    constexpr u32 pairs = 0x03030303u, nib = 0x0f0f0f0fu;
    const int bit_end = 40 * (r + 1);
    const int i2 = (bit_end - 1) >> 5;
    const int i1 = i2 ? i2 - 1 : 19;
    const int i0 = i1 ? i1 - 1 : 19;
    const u32 sh = ((bit_end - 1) & 31) + 1;
    const u32 w2 = w[i2], w1 = w[i1], w0 = w[i0];
    const u32 hi = __funnelshift_lc(w2, w1, sh);
    const u32 lo = __funnelshift_lc(w1, w0, sh);
    const u32 s0 = __funnelshift_rc(hi, lo, 30);
    const u32 s1 = __funnelshift_rc(hi, lo, 20);
    const u32 s2 = __funnelshift_rc(hi, lo, 10);
    const u32 s3 = hi;
    const u32 q0 = fold(s0 * k00) + ((s0 * k10) & nib);
    const u32 q1 = fold(s1 * k01) + ((s1 * k11) & nib);
    const u32 q2 = fold(s2 * k02) + ((s2 * k12) & nib);
    const u32 q3 = fold(s3 * k03) + ((s3 * k13) & nib);
    const u32 v = w[20 + r];
    return make_uint4(q0 + 4u * (v & pairs), q1 + 4u * ((v >> 2) & pairs), q2 + 4u * ((v >> 4) & pairs),
                      q3 + 4u * ((v >> 6) & pairs));
  } else {
    return fq2::tile_row<C>(w, r);
  }
}

// 호스트 Fitq2GroupArgsC와 같은 배치(투영 1~4개 묶음, M=1..8 공용).
struct Desc {
  const void* streams;
  const float* rows;
  const u32* out_signs;
  float* y;
  u32 n, tile_begin, code_id;
  float unit;
  u32 rot_out, pad;
};
struct Args {
  const int8_t* a;
  const float* scales;
  const int* sums;
  float* part;
  u32* counters;
  u32 k, m, count, s;
  Desc d[4];
};

template <int C>
struct Cfg {
  static constexpr u32 W = fq2_words(C);
  static constexpr u32 KBS = 8 * W + 4;  // kb 한 줄 = CTA 8타일 연속 + 뱅크 패딩 4워드(공용과 같은 배치)
  static constexpr u32 WST = 8 * KBS;    // 단당 가중치 u32
  static constexpr u32 AST = 8 * 36;     // 단당 활성 int(8토큰 × 144 B)
  static constexpr u32 STAGE = WST + AST;
  // CTA 3개/SM(smem 102 KB 구성)을 지키는 최대 단 수: fq3 4단, fq3p5·fq4·fq4p5 3단.
  static constexpr u32 NST = 8192u / STAGE >= 4 ? 4u : 3u;
  static constexpr u32 SMEM = NST * STAGE > 1040 ? NST * STAGE : 1040;
};

__device__ __forceinline__ void cp16_cg_s(u32 dst, const void* src) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(dst), "l"(src));
}
__device__ __forceinline__ void cp16_ca_zs(u32 dst, const void* src, u32 src_bytes) {
  asm volatile("cp.async.ca.shared.global [%0], [%1], 16, %2;" ::"r"(dst), "l"(src), "r"(src_bytes));
}
__device__ __forceinline__ void cp4_ca_zs(u32 dst, const void* src, u32 src_bytes) {
  asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;" ::"r"(dst), "l"(src), "r"(src_bytes));
}

// 단 = [가중치 WST u32 | 활성 8토큰 × 36 u32]. 활성 행은 128 B + 패딩 16 B이고, 패딩의 u32 32·33에
// 그 토큰의 블록 스케일·합을 함께 싣는다(루프 안 전역 스케일 로드·주소 계산 제거).
template <int C>
__device__ __forceinline__ void body(const Args& A, u32* sm) {
  using G = Cfg<C>;
  constexpr u32 W = G::W, KBS = G::KBS, NST = G::NST, NQ = 2 * W, STB = G::STAGE * 4;
  constexpr float centre = fq2_centre_s8(C);
  const u32 gx = blockIdx.x;
  u32 p = A.count - 1;
  for (u32 i = 0; i + 1 < A.count; ++i) {
    if (gx < A.d[i + 1].tile_begin) { p = i; break; }
  }
  const Desc& D = A.d[p];
  const u32 local_bx = gx - D.tile_begin;
  const u32 tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  const u32 S = A.s, s = blockIdx.y, K = A.k, M = A.m, N = D.n, n0 = local_bx * 128;
  const u32 nb = K / 128, per = (nb + S - 1) / S, b0 = s * per, b1 = min(nb, b0 + per);
  const u32 sm_base = (u32)__cvta_generic_to_shared(sm);
  // 가중치 발행: 워프 w가 kb 8b+w 줄의 CTA 8타일 연속 구간(8W u32)을 복사. 블록마다 8·stride_kb 진행.
  const size_t wstep = size_t(8) * size_t(N >> 4) * W;  // u32
  const uint4* wsrc = reinterpret_cast<const uint4*>(static_cast<const u32*>(D.streams) + size_t(local_bx * 8) * W +
                                                     size_t(8 * b0 + warp) * size_t(N >> 4) * W) + lane;
  const u32 wdst = sm_base + (warp * KBS) * 4 + lane * 16;
  // 활성·스케일 발행: tid<64 → 토큰 tid/8의 16 B 조각, 64..71 → 스케일, 72..79 → 합(4 B). 비활성 토큰은 0.
  const u32 xr = tid < 64 ? (tid >> 3) : ((tid - 64) & 7);
  const bool xrole = tid < 80;
  const bool xvalid = xrole && xr < M;
  const char* xsrc;
  u32 xstep, xdst;
  if (tid < 64) {
    xsrc = reinterpret_cast<const char*>(A.a + size_t(xr) * K + size_t(b0) * 128 + (tid & 7) * 16);
    xstep = 128;
    xdst = sm_base + (G::WST + xr * 36 + (tid & 7) * 4) * 4;
  } else {
    const bool is_sum = tid >= 72;
    xsrc = is_sum ? reinterpret_cast<const char*>(A.sums + size_t(xr) * nb + b0)
                  : reinterpret_cast<const char*>(A.scales + size_t(xr) * nb + b0);
    xstep = 4;
    xdst = sm_base + (G::WST + xr * 36 + 32 + (is_sum ? 1 : 0)) * 4;
  }
  if (!xvalid) xsrc = reinterpret_cast<const char*>(A.a);
  const u32 xbytes = xvalid ? (tid < 64 ? 16u : 4u) : 0u;
  auto issue = [&](u32 slot) {
    const u32 so = slot * STB;
#pragma unroll
    for (u32 i = 0; i * 32 < NQ; ++i) {
      if (i * 32 + lane < NQ) cp16_cg_s(wdst + so + i * 512, wsrc + i * 32);
    }
    wsrc += wstep / 4;
    if (tid < 64) cp16_ca_zs(xdst + so, xsrc, xbytes);
    else if (xrole) cp4_ca_zs(xdst + so, xsrc, xbytes);
    if (xvalid) xsrc += xstep;
    cp_commit();
  };

#pragma unroll
  for (u32 i = 0; i + 1 < NST; ++i) {
    if (b0 + i < b1) issue(i);
    else cp_commit();
  }
  // 전치 MMA: A = 가중치 16행(행 g, g+8), B = 활성 8토큰(토큰 g). 스레드 (g,t)의 결과는 행 g·g+8 × 토큰 2t·2t+1.
  // 정수 내적은 배치와 무관하게 정확하고, (토큰, 행)마다 같은 accumulate 사슬을 같은 순서로 밟는다 → 비트 동일.
  // 비활성 토큰은 스케일·합이 0이라 누산해도 값이 그대로이고(fmaf(0, x, v) = v) 출력하지 않는다.
  const u32 tk0 = 2 * t, tk1 = 2 * t + 1;
  float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
  u32 slot = 0, wslot = NST - 1;
#pragma unroll 1
  for (u32 b = b0; b < b1; ++b) {
    cp_wait<NST - 2>();
    __syncthreads();  // 블록 b 전원 도착 + 블록 b-1 소비 완료 → 그 단에 b+NST-1 발행
    if (b + NST - 1 < b1) issue(wslot);
    else cp_commit();
    const u32* st = sm + slot * G::STAGE;
    const u32* xa = st + G::WST + g * 36;
    const float2 ss0 = *reinterpret_cast<const float2*>(st + G::WST + tk0 * 36 + 32);
    const float2 ss1 = *reinterpret_cast<const float2*>(st + G::WST + tk1 * 36 + 32);
    const u32* sp = st + warp * W;
    int4 d = make_int4(0, 0, 0, 0);
#pragma unroll
    for (u32 h = 0; h < 2; ++h) {
      const u32 kbl = 4 * h + t;
      const uint4 al = reinterpret_cast<const uint4*>(xa)[kbl];
      const u32* tw = sp + kbl * KBS;
      const uint4 w0 = tile_row_m16<C>(tw, int(g));
      const uint4 w1 = tile_row_m16<C>(tw, int(g + 8));
      mma_act_w(d, w0.x, w1.x, w0.y, w1.y, al.x, al.y);
      mma_act_w(d, w0.z, w1.z, w0.w, w1.w, al.z, al.w);
    }
    const int su0 = __float_as_int(ss0.y), su1 = __float_as_int(ss1.y);
    v.x = accumulate(v.x, d.x, ss0.x, centre, su0);
    v.z = accumulate(v.z, d.z, ss0.x, centre, su0);
    v.y = accumulate(v.y, d.y, ss1.x, centre, su1);
    v.w = accumulate(v.w, d.w, ss1.x, centre, su1);
    slot = slot + 1 == NST ? 0 : slot + 1;
    wslot = wslot + 1 == NST ? 0 : wslot + 1;
  }
  cp_wait<0>();

  const bool act0 = tk0 < M, act1 = tk1 < M;
  const u32 c = warp * 16 + g, col = lane * 4;
  float4 sr = *reinterpret_cast<const float4*>(D.rows + n0 + col);
  sr.x *= D.unit; sr.y *= D.unit; sr.z *= D.unit; sr.w *= D.unit;
  float* ep = reinterpret_cast<float*>(sm);  // [8][128], 단 영역 재사용
  __syncthreads();
  if (S == 1) {
    if (act0) { ep[tk0 * 128 + c] = v.x; ep[tk0 * 128 + c + 8] = v.z; }
    if (act1) { ep[tk1 * 128 + c] = v.y; ep[tk1 * 128 + c + 8] = v.w; }
    __syncthreads();
    if (warp < M) {
      float4 acc = *reinterpret_cast<const float4*>(ep + warp * 128 + col);
      acc.x *= sr.x; acc.y *= sr.y; acc.z *= sr.z; acc.w *= sr.w;
      if (D.rot_out == 128) {
        acc = signs4(fht128(acc), D.out_signs, n0 + col);
        acc = make_float4(acc.x * kNorm128, acc.y * kNorm128, acc.z * kNorm128, acc.w * kNorm128);
      }
      *reinterpret_cast<float4*>(D.y + size_t(warp) * N + n0 + col) = acc;
    }
    return;
  }
  // S >= 2: 타일별 [S, M, 128] 부분합 → 마지막 도착 CTA가 sp=0..S-1 고정 순서로 합산(공용과 같은 배치·순서).
  float* ws = A.part + size_t(gx) * S * M * 128;
  if (act0) { float* dst = ws + (s * M + tk0) * 128 + c; dst[0] = v.x; dst[8] = v.z; }
  if (act1) { float* dst = ws + (s * M + tk1) * 128 + c; dst[0] = v.y; dst[8] = v.w; }
  __syncthreads();
  u32* flag = sm + 1024;
  if (tid == 0) {
    u32 old;
    asm volatile("atom.acq_rel.gpu.global.inc.u32 %0, [%1], %2;" : "=r"(old) : "l"(A.counters + gx), "r"(S - 1) : "memory");
    *flag = (old == S - 1) ? 1u : 0u;
  }
  __syncthreads();
  if (!*flag) return;
  if (warp < M) {
    float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
    for (u32 q = 0; q < S; ++q) {
      const float4 pv = __ldcg(reinterpret_cast<const float4*>(ws + (q * M + warp) * 128 + col));
      acc.x += pv.x; acc.y += pv.y; acc.z += pv.z; acc.w += pv.w;
    }
    acc.x *= sr.x; acc.y *= sr.y; acc.z *= sr.z; acc.w *= sr.w;
    if (D.rot_out == 128) {
      acc = signs4(fht128(acc), D.out_signs, n0 + col);
      acc = make_float4(acc.x * kNorm128, acc.y * kNorm128, acc.z * kNorm128, acc.w * kNorm128);
    }
    *reinterpret_cast<float4*>(D.y + size_t(warp) * N + n0 + col) = acc;
  }
}
}  // namespace g4q

// grid(Σ N/128, S), block 256, M=1..8, K%128==0, 묶음 안 코드 동일. 코드별 커널(런타임 코드 분기 0).
#define G4Q_MMA(C)                                                                            \
  extern "C" __global__ void __launch_bounds__(256, 3) gemma4_fq2_mma_c##C(const g4q::Args args) { \
    __shared__ alignas(16) uint32_t sm[g4q::Cfg<C>::SMEM];                                    \
    g4q::body<C>(args, sm);                                                                   \
  }
G4Q_MMA(8)
G4Q_MMA(9)
G4Q_MMA(10)
G4Q_MMA(11)
#undef G4Q_MMA

// ───────────── HD-P3-B3: 단일 블록 norm·라우터 완전 전개(H = 256·NI, 비트 동일) ─────────────
// 1차 실측(ncu 31B): gemma4_residual_norm_f32는 1 CTA·issue 14%·10.5 µs. H가 런타임이라 루프가 4회씩만 전개돼
// 전역 로드가 여러 번 직렬 왕복한다(26B moe_pre·moe_tail 9.3 µs, router 6.9 µs도 같은 구조). 같은 스레드 매핑
// (i = tid + 256k)·같은 g4_block_sum 축약·같은 식을 컴파일타임 NI로 완전 전개해 전역 로드를 앞에서 한 번에 낸다.
// 독립한 두 축약(moe_pre의 inv1·inv)은 같은 트리로 한 번에 묶는다(값마다 축약 순서 동일 → 비트 동일).
template <int NI>
__device__ __forceinline__ float g4f_sumsq(const float (&v)[NI]) {
  float sq = 0.0f;
#pragma unroll
  for (int k = 0; k < NI; ++k) sq = fmaf(v[k], v[k], sq);
  return sq;
}

// g4_block_sum<256> 두 값 동시(같은 xor 트리·같은 워프 순서).
__device__ __forceinline__ float2 g4f_block_sum2(float a, float b, float* __restrict__ sm) {
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  a = g4_warp_sum(a);
  b = g4_warp_sum(b);
  if (lane == 0) { sm[warp] = a; sm[8 + warp] = b; }
  __syncthreads();
  float ra = 0.0f, rb = 0.0f;
#pragma unroll
  for (int w = 0; w < 8; ++w) { ra += sm[w]; rb += sm[8 + w]; }
  __syncthreads();
  return make_float2(ra, rb);
}

template <int NI>
__device__ __forceinline__ void g4f_residual_norm(const float* x, const __nv_bfloat16* __restrict__ w, const float* res,
                                                  const __nv_bfloat16* ls, float* out,
                                                  const __nv_bfloat16* __restrict__ w2, float* __restrict__ y2,
                                                  float eps) {
  constexpr int H = NI * 256;
  __shared__ float sm[8];
  const int tid = threadIdx.x;
  float xv[NI], rv[NI], wv[NI], w2v[NI];
#pragma unroll
  for (int k = 0; k < NI; ++k) {
    xv[k] = x[tid + 256 * k];
    rv[k] = res[tid + 256 * k];
    wv[k] = g4_bf16_at(w, tid + 256 * k);
    w2v[k] = w2 != nullptr ? g4_bf16_at(w2, tid + 256 * k) : 0.0f;
  }
  const float inv = rsqrtf(g4_block_sum<256>(g4f_sumsq<NI>(xv), sm) / (float)H + eps);
  const float scale = (ls != nullptr) ? __bfloat162float(*ls) : 1.0f;
#pragma unroll
  for (int k = 0; k < NI; ++k) {
    const float normed = (xv[k] * inv) * wv[k];
    xv[k] = (rv[k] + normed) * scale;
  }
#pragma unroll
  for (int k = 0; k < NI; ++k) out[tid + 256 * k] = xv[k];
  if (w2 == nullptr) return;  // 블록 균일
  const float inv2 = rsqrtf(g4_block_sum<256>(g4f_sumsq<NI>(xv), sm) / (float)H + eps);
#pragma unroll
  for (int k = 0; k < NI; ++k) y2[tid + 256 * k] = (xv[k] * inv2) * w2v[k];
}

template <int NI>
__device__ __forceinline__ void g4f_moe_pre(float* dense_out_expert_in, const float* __restrict__ x,
                                            const __nv_bfloat16* __restrict__ w_pf1,
                                            const __nv_bfloat16* __restrict__ router_scale,
                                            const __nv_bfloat16* __restrict__ w_pre2, float* __restrict__ branch,
                                            float* __restrict__ router_in, float eps) {
  constexpr int H = NI * 256;
  __shared__ float sm[16];
  const int tid = threadIdx.x;
  float dv[NI], xv[NI], a[NI], b[NI], c[NI];
#pragma unroll
  for (int k = 0; k < NI; ++k) {
    const int i = tid + 256 * k;
    dv[k] = dense_out_expert_in[i];
    xv[k] = x[i];
    a[k] = g4_bf16_at(w_pf1, i);
    b[k] = g4_bf16_at(router_scale, i);
    c[k] = g4_bf16_at(w_pre2, i);
  }
  const float2 sq = g4f_block_sum2(g4f_sumsq<NI>(dv), g4f_sumsq<NI>(xv), sm);
  const float inv1 = rsqrtf(sq.x / (float)H + eps);
  const float inv = rsqrtf(sq.y / (float)H + eps);
  const float root_size = rsqrtf((float)H);
#pragma unroll
  for (int k = 0; k < NI; ++k) {
    const int i = tid + 256 * k;
    branch[i] = (dv[k] * inv1) * a[k];
    router_in[i] = (xv[k] * inv) * b[k] * root_size;
    dense_out_expert_in[i] = (xv[k] * inv) * c[k];
  }
}

template <int NI>
__device__ __forceinline__ void g4f_moe_tail(const float* __restrict__ moe, const __nv_bfloat16* __restrict__ w_pf2,
                                             float* branch, const __nv_bfloat16* __restrict__ w_pf,
                                             const __nv_bfloat16* ls, float* x,
                                             const __nv_bfloat16* __restrict__ w_next, float* __restrict__ y_next,
                                             float eps) {
  constexpr int H = NI * 256;
  __shared__ float sm[8];
  const int tid = threadIdx.x;
  float mv[NI], bv[NI], xv[NI], a[NI], b[NI], c[NI];
#pragma unroll
  for (int k = 0; k < NI; ++k) {
    const int i = tid + 256 * k;
    mv[k] = moe[i];
    bv[k] = branch[i];
    xv[k] = x[i];
    a[k] = g4_bf16_at(w_pf2, i);
    b[k] = g4_bf16_at(w_pf, i);
    c[k] = w_next != nullptr ? g4_bf16_at(w_next, i) : 0.0f;
  }
  const float inv1 = rsqrtf(g4_block_sum<256>(g4f_sumsq<NI>(mv), sm) / (float)H + eps);
#pragma unroll
  for (int k = 0; k < NI; ++k) {
    const float t = (mv[k] * inv1) * a[k];
    bv[k] = __fadd_rn(bv[k], t);  // vec_add와 같은 단독 덧셈(FMA 축약 금지)
  }
  const float inv2 = rsqrtf(g4_block_sum<256>(g4f_sumsq<NI>(bv), sm) / (float)H + eps);
  const float scale = (ls != nullptr) ? __bfloat162float(*ls) : 1.0f;
#pragma unroll
  for (int k = 0; k < NI; ++k) {
    const float normed = (bv[k] * inv2) * b[k];
    xv[k] = (xv[k] + normed) * scale;
  }
#pragma unroll
  for (int k = 0; k < NI; ++k) {
    branch[tid + 256 * k] = bv[k];
    x[tid + 256 * k] = xv[k];
  }
  if (w_next == nullptr) return;
  const float inv3 = rsqrtf(g4_block_sum<256>(g4f_sumsq<NI>(xv), sm) / (float)H + eps);
#pragma unroll
  for (int k = 0; k < NI; ++k) y_next[tid + 256 * k] = (xv[k] * inv3) * c[k];
}

#define G4F_NORMS(NI)                                                                                          \
  extern "C" __global__ void __launch_bounds__(256) gemma4_residual_norm_n##NI(                               \
      const float* x, const __nv_bfloat16* w_bf16, const float* res, const __nv_bfloat16* ls, float* out,      \
      const __nv_bfloat16* w2_bf16_opt, float* y2, int H, float eps) {                                         \
    const size_t off = (size_t)blockIdx.x * (NI * 256);                                                        \
    (void)H;                                                                                                   \
    g4f_residual_norm<NI>(x + off, w_bf16, res + off, ls, out + off, w2_bf16_opt, y2 + off, eps);             \
  }                                                                                                            \
  extern "C" __global__ void __launch_bounds__(256) gemma4_moe_pre_n##NI(                                     \
      float* dense_out_expert_in, const float* x, const __nv_bfloat16* w_pf1, const __nv_bfloat16* router_scale, \
      const __nv_bfloat16* w_pre2, float* branch, float* router_in, int H, float eps) {                         \
    const size_t off = (size_t)blockIdx.x * (NI * 256);                                                        \
    (void)H;                                                                                                   \
    g4f_moe_pre<NI>(dense_out_expert_in + off, x + off, w_pf1, router_scale, w_pre2, branch + off,             \
                    router_in + off, eps);                                                                     \
  }                                                                                                            \
  extern "C" __global__ void __launch_bounds__(256) gemma4_moe_tail_n##NI(                                    \
      const float* moe, const __nv_bfloat16* w_pf2, float* branch, const __nv_bfloat16* w_pf,                  \
      const __nv_bfloat16* ls, float* x, const __nv_bfloat16* w_next_opt, float* y_next, int H, float eps) {   \
    const size_t off = (size_t)blockIdx.x * (NI * 256);                                                        \
    (void)H;                                                                                                   \
    g4f_moe_tail<NI>(moe + off, w_pf2, branch + off, w_pf, ls, x + off, w_next_opt, y_next + off, eps);        \
  }
G4F_NORMS(11)
G4F_NORMS(15)
G4F_NORMS(21)
#undef G4F_NORMS

// 라우터 softmax + top-k(gemma4_router_softmax_topk_f32와 같은 비교·같은 합산 순서 → 비트 동일).
// 워프 0의 각 레인이 자기 확률 4개를 레지스터에 두고 선택된 원소만 제외한다(smem 재독·syncwarp 제거).
// k번째 결과는 레인 k가 보유하고 마지막에 병렬로 정규화·전문가 스케일을 곱한다(lane 0 직렬 전역 재독 제거).
// num_experts == 128, top_k <= 32 전용(호스트가 확인). grid(M), block 128.
extern "C" __global__ void __launch_bounds__(128)
gemma4_router_topk_e128(const float* __restrict__ scores, const __nv_bfloat16* __restrict__ per_expert_scale_bf16,
                        int* __restrict__ topk_idx, float* __restrict__ topk_w, int M, int num_experts, int top_k) {
  const int row = blockIdx.x;
  if (row >= M) return;  // 블록 균일 가드
  __shared__ float probs[128];
  __shared__ float sm[4];
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  (void)num_experts;
  const float sv = scores[(size_t)row * 128 + tid];
  float lmax = g4_warp_max(fmaxf(-3.402823466e+38F, sv));
  if (lane == 0) sm[warp] = lmax;
  __syncthreads();
  const float bmax = fmaxf(fmaxf(sm[0], sm[1]), fmaxf(sm[2], sm[3]));
  __syncthreads();
  const float pe = expf(sv - bmax);
  float lsum = g4_warp_sum(0.0f + pe);
  if (lane == 0) sm[warp] = lsum;
  __syncthreads();
  const float bsum = sm[0] + sm[1] + sm[2] + sm[3];
  const float inv_sum = 1.0f / bsum;
  probs[tid] = pe * inv_sum;
  __syncthreads();
  if (warp != 0) return;  // 워프 균일
  float p[4];
#pragma unroll
  for (int j = 0; j < 4; ++j) p[j] = probs[lane + 32 * j];
  float top_sum = 0.0f, my_v = 0.0f;
  int my_i = 0;
  for (int k = 0; k < top_k; ++k) {
    float bv = -3.402823466e+38F;
    int bi = 0x7fffffff;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      if (p[j] > bv) { bv = p[j]; bi = lane + 32 * j; }
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
      const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
      const int oi = __shfl_xor_sync(0xffffffffu, bi, o);
      if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
    }
    if (bi == 0x7fffffff) bi = 0;  // 전부 NaN이면 직렬 스캔과 같이 0번
    top_sum += bv;
    if (lane == k) { my_v = bv; my_i = bi; }
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      if (lane + 32 * j == bi) p[j] = -3.402823466e+38F;
    }
  }
  if (lane < top_k) {
    const float inv_top = 1.0f / top_sum;
    const float pk = my_v * inv_top;
    topk_idx[(size_t)row * (size_t)top_k + (size_t)lane] = my_i;
    topk_w[(size_t)row * (size_t)top_k + (size_t)lane] = pk * g4_bf16_at(per_expert_scale_bf16, my_i);
  }
}

// ───────────── HD-P3-B3: 검증 M>1 MoE 토큰 그룹(고유 전문가 1회 디코드, M=1 AR과 비트 동일) ─────────────
// 1차 실측(nsys 26B 검증 M=8): p8_moe가 (토큰, 슬롯)마다 CTA(R=1)라 같은 전문가 타일을 토큰마다 다시 읽고 디코드한다
// (gate_up 162 µs = AR의 6.9배, down 99 µs). 8토큰의 top-8 합집합(고유 전문가)마다 CTA가 타일을 한 번 디코드하고
// 그 전문가를 고른 토큰 행(<= 8)을 함께 누산한다. 행별 ia/fa 누산·워프 간 축소 순서는 g4p8_gemv_body와 같고
// NW도 AR과 같게 호출한다 → 각 (토큰, 슬롯) 출력이 AR과 비트 동일.

// 행별 top-k 전문가 ids[M][top_k](전문가 < 128)의 합집합(오름차순)과 전문가별 슬롯 목록(토큰 오름차순).
// grid 1, block 64, M·top_k <= 64. glist[u][j] = slot(= token·top_k + k), gcnt[u] = 토큰 수(<= M).
extern "C" __global__ void __launch_bounds__(64)
gemma4_moe_group(const int* __restrict__ ids, int M, int top_k, int* __restrict__ uids, int* __restrict__ gcnt,
                 int* __restrict__ glist, int* __restrict__ n_uniq) {
  __shared__ int s_e[64];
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
        if (s_e[j] == e && c < 8) glist[rank * 8 + c++] = j;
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
    const int sl = glist[u * 8 + 4 * z + min((int)threadIdx.x, rows - 1)];
    syr[threadIdx.x] = sl;
    sxr[threadIdx.x] = SHARED_X ? sl / top_k : sl;
  }
  __syncthreads();
  const uint32_t* st = reinterpret_cast<const uint32_t*>(tb_streams[e]);
  const __half* sr = reinterpret_cast<const __half*>(tb_srow[e]);
  const float unit = tb_unit[e];
  const int blk = blockIdx.x;
  switch (tb_tier[e]) {
    case 0: g4p8_gemv_ind<0, NW, 4>(xq, xs, st, sr, y, N, K, unit, blk, ring, red, ssc, rows, sxr, syr, xbuf, sxs); break;
    case 1: g4p8_gemv_ind<1, NW, 4>(xq, xs, st, sr, y, N, K, unit, blk, ring, red, ssc, rows, sxr, syr, xbuf, sxs); break;
    case 2: g4p8_gemv_ind<2, NW, 4>(xq, xs, st, sr, y, N, K, unit, blk, ring, red, ssc, rows, sxr, syr, xbuf, sxs); break;
    case 3: g4p8_gemv_ind<3, NW, 4>(xq, xs, st, sr, y, N, K, unit, blk, ring, red, ssc, rows, sxr, syr, xbuf, sxs); break;
    case 4: g4p8_gemv_ind<4, NW, 4>(xq, xs, st, sr, y, N, K, unit, blk, ring, red, ssc, rows, sxr, syr, xbuf, sxs); break;
    case 5: g4p8_gemv_ind<5, NW, 4>(xq, xs, st, sr, y, N, K, unit, blk, ring, red, ssc, rows, sxr, syr, xbuf, sxs); break;
    default: g4p8_gemv_ind<6, NW, 4>(xq, xs, st, sr, y, N, K, unit, blk, ring, red, ssc, rows, sxr, syr, xbuf, sxs); break;
  }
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
#undef G4P8_MOEG_KERNEL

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
