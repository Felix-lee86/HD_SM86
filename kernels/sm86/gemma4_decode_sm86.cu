// Gemma 4 sm_86 커널 모듈 `gemma4_decode_sm86` — AR 디코드: RMSNorm·융합 norm(n11/15/21)·QK norm/RoPE·INT8 KV append·SWA/Global 디코드 어텐션·Split-KV 축약·GeGLU·router·MoE 보조·softcap.
// gemma4_sm86.cu 를 기능별로 분할한 파일(커널 본문·__launch_bounds__ 불변). 공용 정의는 gemma4_common.cuh.
// 호스트는 `Gemma4Kernels::load()`가 gemma4_*_sm86 cubin 전체를 로드하고 커널 이름으로 자동 라우팅한다.

#include "gemma4_common.cuh"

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

// FITQ2 전용 gu_post r64: down 입력 A8(블록64)을 gu_post 안에서 직접 양자화해
// 별도 fitq2_quant_g4(64블록) 런치와 xdn 전역 읽기·쓰기를 함께 제거한다.
// xs는 fitq2 레이아웃(스케일 top_k*nchunk float 뒤에 합 int top_k*nchunk)이며 xdn은 쓰지 않는다.
// 연산·반올림·부호·FWHT 단계는 기존 gu_post_r64 뒤 quant_g4와 동일해 비트 동일하다.
extern "C" __global__ void __launch_bounds__(128)
gemma4_moe_gu_post_r64_fq2_f32(const float* __restrict__ y_gu, const int* __restrict__ ids,
                           const uint64_t* __restrict__ tb_gu_osign, const uint64_t* __restrict__ tb_dn_sin,
                           float* __restrict__ xdn, int8_t* __restrict__ xq, float* __restrict__ xs, int inter,
                           int top_k, float scale_out, float scale_in) {
  (void)xdn;
  const int nchunk = inter >> 6;
  const int gw = blockIdx.x * 4 + (threadIdx.x >> 5);
  if (gw >= top_k * nchunk) return;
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
  const float v0 = a0 * scale_in, v1 = a1 * scale_in;
  // 레인 (i0,i1) → 짝/홀(2lane,2lane+1) 재배치 후 fitq2 block-64 양자화와 같은 식으로 기록.
  const int se = (2 * lane) & 31, so = (2 * lane + 1) & 31;
  const float e0 = __shfl_sync(0xffffffffu, v0, se), e1 = __shfl_sync(0xffffffffu, v1, se);
  const float o0 = __shfl_sync(0xffffffffu, v0, so), o1 = __shfl_sync(0xffffffffu, v1, so);
  const float w0 = (lane < 16) ? e0 : e1;
  const float w1 = (lane < 16) ? o0 : o1;
  float peak = fmaxf(fabsf(w0), fabsf(w1));
  peak = g4_warp_max(peak);
  peak = fmaxf(peak, 1e-8f);
  const float inv = __fdiv_rn(127.f, peak);
  const int q0 = max(-127, min(127, __float2int_rn(w0 * inv)));
  const int q1 = max(-127, min(127, __float2int_rn(w1 * inv)));
  reinterpret_cast<char2*>(xq + (size_t)slot * inter + b * 64)[lane] = make_char2(q0, q1);
  const int sum = __reduce_add_sync(0xffffffffu, q0 + q1);
  if (lane == 0) {
    const size_t idx = (size_t)slot * nchunk + b;
    xs[idx] = __fdiv_rn(peak, 127.f);
    reinterpret_cast<int*>(xs + (size_t)top_k * nchunk)[idx] = sum;
  }
}

// 128점 FWHT(레인 l이 원소 4l..4l+3 보유). h=1,2는 레인 내부, h=4..64는 레인 xor 셔플.
// g4_fwht_blocks / moe_dn_reduce의 h 오름차순과 같은 연산 순서여서 비트 동일하다.
__device__ __forceinline__ float4 g4_fwht128_warp(float4 x, int lane) {
  float a = x.x, b = x.y; x.x = a + b; x.y = a - b;
  a = x.z; b = x.w; x.z = a + b; x.w = a - b;
  a = x.x; b = x.z; x.x = a + b; x.z = a - b;
  a = x.y; b = x.w; x.y = a + b; x.w = a - b;
#pragma unroll
  for (int d = 1; d < 32; d <<= 1) {
    float y;
    y = __shfl_xor_sync(0xffffffffu, x.x, d); x.x = (lane & d) ? y - x.x : x.x + y;
    y = __shfl_xor_sync(0xffffffffu, x.y, d); x.y = (lane & d) ? y - x.y : x.y + y;
    y = __shfl_xor_sync(0xffffffffu, x.z, d); x.z = (lane & d) ? y - x.z : x.z + y;
    y = __shfl_xor_sync(0xffffffffu, x.w, d); x.w = (lane & d) ? y - x.w : x.w + y;
  }
  return x;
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
  __shared__ __align__(16) float part[8][128];
  const int blk = blockIdx.x;
  const int slot = threadIdx.x >> 5;
  if (slot < top_k) {  // 워프 균일 가드
    const int e = ids[slot];
    const uint32_t* osg = reinterpret_cast<const uint32_t*>(tb_dn_osign[e]);
    float4* v = reinterpret_cast<float4*>(part[slot]);
    const float* src = y_dn + (size_t)slot * (size_t)H + (size_t)blk * 128;
    const int lane = threadIdx.x & 31;
    float4 z = g4_fwht128_warp(*reinterpret_cast<const float4*>(src + 4 * lane), lane);
    z.x *= scale; z.y *= scale; z.z *= scale; z.w *= scale;
    const uint32_t nib = __ldg(osg + ((blk * 128 + 4 * lane) >> 5)) >> ((4 * lane) & 31);
    if (nib & 1u) z.x = -z.x;
    if (nib & 2u) z.y = -z.y;
    if (nib & 4u) z.z = -z.z;
    if (nib & 8u) z.w = -z.w;
    v[lane] = z;
  }
  __syncthreads();
  if (threadIdx.x < 128) {
    const int j = threadIdx.x;
    float acc = topk_w[0] * part[0][j];
    for (int s = 1; s < top_k; ++s) acc = fmaf(topk_w[s], part[s][j], acc);
    accum[(size_t)blk * 128 + j] = acc;
  }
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

// ───────────── HD-SURG-1: 3종 공통 디코드 파이프라인 근본 수술 커널(비트 동일) ─────────────

// 1) 다블록 2-Pass GPU argmax(64블록×256스레드 → 1블록×64스레드): NaN→-inf, 동점은 작은 ID 우선.
// vocab==0 또는 전부 -inf/NaN이면 0 기록(argmax_f32_kernel·argmax_first와 동일 규약).
__device__ __forceinline__ void g4d_argmax_upd(float v, uint32_t idx, float& bv, uint32_t& bi) {
  if (v > bv || (v == bv && idx < bi)) { bv = v; bi = idx; }
}

// The IDs are validated and uploaded once by the target executor.
extern "C" __global__ void __launch_bounds__(128)
gemma4_suppress_logits_f32(float* logits, uint32_t ld, const uint32_t* ids, uint32_t count) {
  const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < count) logits[(size_t)blockIdx.y * ld + ids[i]] = __int_as_float(0xff800000u);
}

extern "C" __global__ void __launch_bounds__(256)
gemma4_argmax_s1_f32(const float* __restrict__ logits, uint32_t ld, uint32_t vocab,
                     float* __restrict__ part_v, uint32_t* __restrict__ part_i, int rows) {
  __shared__ float sv[8];
  __shared__ uint32_t si[8];
  const int row = (int)blockIdx.y;
  if (row >= rows) return;
  const uint32_t n = vocab < ld ? vocab : ld;
  const uint32_t blk = blockIdx.x, nblk = gridDim.x, tid = threadIdx.x;
  const float neg_inf = __int_as_float(0xff800000u);
  float bv = neg_inf;
  uint32_t bi = 0xffffffffu;
  const float* base = logits + (size_t)row * (size_t)ld;
  const uint32_t n4 = n >> 2;
  const uint32_t chunk = (n4 + nblk - 1u) / nblk;
  const uint32_t c0 = blk * chunk;
  const uint32_t c1 = (c0 + chunk < n4) ? (c0 + chunk) : n4;
  for (uint32_t c = c0 + tid; c < c1; c += 256u) {
    const float4 f = reinterpret_cast<const float4*>(base)[c];
    const uint32_t i0 = c << 2;
    g4d_argmax_upd(f.x, i0, bv, bi);
    g4d_argmax_upd(f.y, i0 + 1u, bv, bi);
    g4d_argmax_upd(f.z, i0 + 2u, bv, bi);
    g4d_argmax_upd(f.w, i0 + 3u, bv, bi);
  }
  if (blk == nblk - 1u) {
    for (uint32_t i = (n4 << 2) + tid; i < n; i += 256u) {
      g4d_argmax_upd(base[i], i, bv, bi);
    }
  }
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) {
    const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
    const uint32_t oi = __shfl_xor_sync(0xffffffffu, bi, o);
    g4d_argmax_upd(ov, oi, bv, bi);
  }
  const uint32_t lane = tid & 31u, warp = tid >> 5;
  if (lane == 0u) { sv[warp] = bv; si[warp] = bi; }
  __syncthreads();
  if (tid < 32u) {
    bv = tid < 8u ? sv[tid] : neg_inf;
    bi = tid < 8u ? si[tid] : 0xffffffffu;
#pragma unroll
    for (int o = 4; o > 0; o >>= 1) {
      const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
      const uint32_t oi = __shfl_xor_sync(0xffffffffu, bi, o);
      g4d_argmax_upd(ov, oi, bv, bi);
    }
    if (tid == 0u) {
      part_v[(size_t)row * nblk + blk] = bv;
      part_i[(size_t)row * nblk + blk] = bi;
    }
  }
}

template <bool reject_empty>
__device__ __forceinline__ void g4d_argmax_s2(const float* __restrict__ part_v,
                                           const uint32_t* __restrict__ part_i,
                                           uint32_t* __restrict__ out_ids, int nblk, int rows) {
  __shared__ float sv[2];
  __shared__ uint32_t si[2];
  const int row = (int)blockIdx.x;
  if (row >= rows) return;
  const int tid = (int)threadIdx.x;
  const float neg_inf = __int_as_float(0xff800000u);
  float bv = tid < nblk ? part_v[(size_t)row * nblk + tid] : neg_inf;
  uint32_t bi = tid < nblk ? part_i[(size_t)row * nblk + tid] : 0xffffffffu;
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) {
    const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
    const uint32_t oi = __shfl_xor_sync(0xffffffffu, bi, o);
    g4d_argmax_upd(ov, oi, bv, bi);
  }
  const int lane = tid & 31, warp = tid >> 5;
  if (lane == 0) { sv[warp] = bv; si[warp] = bi; }
  __syncthreads();
  if (tid == 0) {
    bv = sv[0]; bi = si[0];
    g4d_argmax_upd(sv[1], si[1], bv, bi);
    if (reject_empty && bv == neg_inf) {
      out_ids[row] = 0xffffffffu;
    } else {
      out_ids[row] = (bi == 0xffffffffu) ? 0u : bi;
    }
  }
}

extern "C" __global__ void __launch_bounds__(64)
gemma4_argmax_s2_f32(const float* __restrict__ part_v, const uint32_t* __restrict__ part_i,
                     uint32_t* __restrict__ out_ids, int nblk, int rows) {
  g4d_argmax_s2<false>(part_v, part_i, out_ids, nblk, rows);
}

// Versioned policy entry point. An empty row yields UINT32_MAX instead of the legacy fallback.
extern "C" __global__ void __launch_bounds__(64)
gemma4_argmax_s2_suppressed_v1_f32(const float* __restrict__ part_v, const uint32_t* __restrict__ part_i,
                                   uint32_t* __restrict__ out_ids, int nblk, int rows) {
  g4d_argmax_s2<true>(part_v, part_i, out_ids, nblk, rows);
}

// 2) FITQ2 디코드(M=1..8) 1-Pass RHT-128 + A8 양자화 헬퍼(fq2::rht·quant128과 연산 순서·비트 동일).
__device__ __forceinline__ float4 g4d_fht128(float4 x) {
  float a = x.x; x.x = a + x.y; x.y = a - x.y;
  a = x.z; x.z = a + x.w; x.w = a - x.w;
  a = x.x; x.x = a + x.z; x.z = a - x.z;
  a = x.y; x.y = a + x.w; x.w = a - x.w;
#pragma unroll
  for (int d = 1; d < 32; d <<= 1) {
    const int neg = threadIdx.x & d;
    float y = __shfl_xor_sync(0xffffffffu, x.x, d); x.x = neg ? y - x.x : x.x + y;
    y = __shfl_xor_sync(0xffffffffu, x.y, d); x.y = neg ? y - x.y : x.y + y;
    y = __shfl_xor_sync(0xffffffffu, x.z, d); x.z = neg ? y - x.z : x.z + y;
    y = __shfl_xor_sync(0xffffffffu, x.w, d); x.w = neg ? y - x.w : x.w + y;
  }
  return x;
}

__device__ __forceinline__ float4 g4d_signs4(float4 x, const uint32_t* bits, uint32_t i) {
  if (bits) {
    const uint32_t s = bits[i >> 5] >> (i & 31u);
    if (s & 1u) x.x = -x.x;
    if (s & 2u) x.y = -x.y;
    if (s & 4u) x.z = -x.z;
    if (s & 8u) x.w = -x.w;
  }
  return x;
}

__device__ __forceinline__ void g4d_quant128(float4 x, float norm, int8_t* a, float* scales, int* sums, size_t i) {
  x.x *= norm; x.y *= norm; x.z *= norm; x.w *= norm;
  float peak = fmaxf(fmaxf(fabsf(x.x), fabsf(x.y)), fmaxf(fabsf(x.z), fabsf(x.w)));
#pragma unroll
  for (int d = 16; d > 0; d >>= 1) peak = fmaxf(peak, __shfl_xor_sync(0xffffffffu, peak, d));
  peak = fmaxf(peak, 1e-8f);
  const float inv = __fdiv_rn(127.0f, peak);
  const int p = max(-127, min(127, __float2int_rn(x.x * inv)));
  const int q = max(-127, min(127, __float2int_rn(x.y * inv)));
  const int r = max(-127, min(127, __float2int_rn(x.z * inv)));
  const int s = max(-127, min(127, __float2int_rn(x.w * inv)));
  *reinterpret_cast<char4*>(a + i) = make_char4((signed char)p, (signed char)q, (signed char)r, (signed char)s);
  const int sum = __reduce_add_sync(0xffffffffu, p + q + r + s);
  if (!(threadIdx.x & 31)) {
    scales[i >> 7] = __fdiv_rn(peak, 127.0f);
    sums[i >> 7] = sum;
  }
}

// 31B FITQ2 GeGLU + RHT-128 + A8(b128) 1-Pass: grid = (K/128, M), block = 32.
extern "C" __global__ void __launch_bounds__(32)
gemma4_geglu_q128_f32(const float* __restrict__ gate, const float* __restrict__ up,
                      const uint32_t* __restrict__ sign_in, int8_t* __restrict__ a,
                      float* __restrict__ scales, int* __restrict__ sums, int K, int rot_in) {
  constexpr float kNorm128 = 0.08838834764831844f;
  const size_t row = (size_t)blockIdx.y * (size_t)K;
  const uint32_t i = 128u * blockIdx.x + 4u * threadIdx.x;
  const float4 g = *reinterpret_cast<const float4*>(gate + row + i);
  const float4 u = *reinterpret_cast<const float4*>(up + row + i);
  float4 v = make_float4(g4_gelu_tanh(g.x) * u.x, g4_gelu_tanh(g.y) * u.y,
                         g4_gelu_tanh(g.z) * u.z, g4_gelu_tanh(g.w) * u.w);
  v = g4d_signs4(v, sign_in, i);
  if (rot_in == 128) v = g4d_fht128(v);
  g4d_quant128(v, rot_in == 128 ? kNorm128 : 1.0f, a, scales, sums, row + i);
}

// FITQ2 디코드(M=1..16) 잔차·norm 2단 + RHT-128 + A8(b128) 1-Pass. gemma4_residual_norm_n{NI}의 w2 경로
// (y2 = (x'·inv2)·w2)와 fitq2 rht 양자화(rot_in 1|128)를 같은 식·같은 순서로 잇는다(비트 동일).
// y2 f32 전역 왕복과 별도 양자화 런치를 없앤다. grid = M, block = 256, 정적 smem 4·H.
template <int NI>
__device__ __forceinline__ void g4f_res_norm_q128(const float* x, const __nv_bfloat16* __restrict__ w, const float* res,
                                                  const __nv_bfloat16* ls, float* out,
                                                  const __nv_bfloat16* __restrict__ w2,
                                                  const uint32_t* __restrict__ sign_in, int8_t* __restrict__ a,
                                                  float* __restrict__ scales, int* __restrict__ sums, size_t row,
                                                  int rot_in, float eps) {
  constexpr int H = NI * 256;
  constexpr float kNorm128 = 0.08838834764831844f;
  __shared__ float sm[8];
  __shared__ alignas(16) float y2[H];
  const int tid = threadIdx.x;
  float xv[NI], rv[NI], wv[NI], w2v[NI];
#pragma unroll
  for (int k = 0; k < NI; ++k) {
    xv[k] = x[tid + 256 * k];
    rv[k] = res[tid + 256 * k];
    wv[k] = g4_bf16_at(w, tid + 256 * k);
    w2v[k] = g4_bf16_at(w2, tid + 256 * k);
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
  const float inv2 = rsqrtf(g4_block_sum<256>(g4f_sumsq<NI>(xv), sm) / (float)H + eps);
#pragma unroll
  for (int k = 0; k < NI; ++k) y2[tid + 256 * k] = (xv[k] * inv2) * w2v[k];
  __syncthreads();
  // 워프 w가 128원소 블록 w, w+8, ...을 fq2 양자화 커널(grid(K/128, M), block 32)과 같은 레인 배치로 처리한다.
  const int warp = tid >> 5, lane = tid & 31;
  for (int b = warp; b < H / 128; b += 8) {
    const uint32_t i = 128u * (uint32_t)b + 4u * (uint32_t)lane;
    float4 v = g4d_signs4(*reinterpret_cast<const float4*>(y2 + i), sign_in, i);
    if (rot_in == 128) v = g4d_fht128(v);
    g4d_quant128(v, rot_in == 128 ? kNorm128 : 1.0f, a, scales, sums, row + i);
  }
}

#define G4F_RES_NORM_Q128(NI)                                                                                   \
  extern "C" __global__ void __launch_bounds__(256) gemma4_res_norm_q128_n##NI(                                \
      const float* x, const __nv_bfloat16* w_bf16, const float* res, const __nv_bfloat16* ls, float* out,      \
      const __nv_bfloat16* w2_bf16, const uint32_t* sign_in, int8_t* a, float* scales, int* sums, int rot_in,  \
      float eps) {                                                                                             \
    const size_t off = (size_t)blockIdx.x * (NI * 256);                                                        \
    g4f_res_norm_q128<NI>(x + off, w_bf16, res + off, ls, out + off, w2_bf16, sign_in, a, scales, sums, off,   \
                          rot_in, eps);                                                                        \
  }

G4F_RES_NORM_Q128(11)
G4F_RES_NORM_Q128(15)
G4F_RES_NORM_Q128(21)

// 12B FITQ1 Dense MLP 3커널→1커널: rht_out(gate,128) + rht_out(up,128) + GeGLU. grid=(inter/128, M), block=32.
extern "C" __global__ void __launch_bounds__(32)
gemma4_geglu_rht128_f32(const float* __restrict__ gate_rot, const float* __restrict__ up_rot,
                        const uint32_t* __restrict__ sg_g, const uint32_t* __restrict__ sg_u,
                        float* __restrict__ out, int inter) {
  constexpr float kNorm128 = 0.08838834764831844f;
  const size_t row = (size_t)blockIdx.y * (size_t)inter;
  const uint32_t i = 128u * blockIdx.x + 4u * threadIdx.x;
  float4 g = g4d_signs4(g4d_fht128(*reinterpret_cast<const float4*>(gate_rot + row + i)), sg_g, i);
  float4 u = g4d_signs4(g4d_fht128(*reinterpret_cast<const float4*>(up_rot + row + i)), sg_u, i);
  const float4 o = make_float4(
      g4_gelu_tanh(g.x * kNorm128) * (u.x * kNorm128),
      g4_gelu_tanh(g.y * kNorm128) * (u.y * kNorm128),
      g4_gelu_tanh(g.z * kNorm128) * (u.z * kNorm128),
      g4_gelu_tanh(g.w * kNorm128) * (u.w * kNorm128));
  *reinterpret_cast<float4*>(out + row + i) = o;
}

// 워프 64-point FWHT(1워프 = 64원소, 레인 l이 [2l, 2l+1] 보유, h=1,2,4,8,16,32 정확 순서, SMEM 0 B).
__device__ __forceinline__ float2 g4d_fht64(float2 v, int lane) {
  float a = v.x;
  v.x = a + v.y;
  v.y = a - v.y;
#pragma unroll
  for (int d = 1; d < 32; d <<= 1) {
    const int neg = lane & d;
    const float ox = __shfl_xor_sync(0xffffffffu, v.x, d);
    const float oy = __shfl_xor_sync(0xffffffffu, v.y, d);
    v.x = neg ? (ox - v.x) : (v.x + ox);
    v.y = neg ? (oy - v.y) : (v.y + oy);
  }
  return v;
}

__device__ __forceinline__ float2 g4d_signs2(float2 v, const uint32_t* bits, uint32_t i) {
  if (bits) {
    const uint32_t s = bits[i >> 5] >> (i & 31u);
    if (s & 1u) v.x = -v.x;
    if (s & 2u) v.y = -v.y;
  }
  return v;
}

// 26B FITQ1 Dense MLP 4커널→1커널: rht_out(gate,64)+rht_out(up,64)+GeGLU+rht_in_q8(down,64). grid=(inter/64, M), block=32.
extern "C" __global__ void __launch_bounds__(32)
gemma4_geglu_rht64_q8_f32(const float* __restrict__ gate_rot, const float* __restrict__ up_rot,
                          const uint32_t* __restrict__ sg_g, const uint32_t* __restrict__ sg_u,
                          const uint32_t* __restrict__ sg_dn, int8_t* __restrict__ xq,
                          float2* __restrict__ xs, int inter) {
  constexpr float kNorm64 = 0.125f;
  const int lane = (int)threadIdx.x;
  const size_t row = (size_t)blockIdx.y * (size_t)inter;
  const uint32_t i = 64u * blockIdx.x + 2u * (uint32_t)lane;
  float2 g = g4d_signs2(g4d_fht64(*reinterpret_cast<const float2*>(gate_rot + row + i), lane), sg_g, i);
  float2 u = g4d_signs2(g4d_fht64(*reinterpret_cast<const float2*>(up_rot + row + i), lane), sg_u, i);
  float2 a = make_float2(
      g4_gelu_tanh(g.x * kNorm64) * (u.x * kNorm64),
      g4_gelu_tanh(g.y * kNorm64) * (u.y * kNorm64));
  a = g4d_fht64(g4d_signs2(a, sg_dn, i), lane);
  const size_t sb = (row >> 6) + (size_t)blockIdx.x;
  g4_quant64_warp(a.x * kNorm64, a.y * kNorm64, lane, xq + row + (size_t)blockIdx.x * 64u, xs + sb);
}

// 12B FITQ1 Dense MLP 4커널→1커널: rht_out(gate,128) + rht_out(up,128) + GeGLU + rht_in_q8(down,1024).
// grid = (inter/1024, M), block = 256(8워프 = 8×128 = 1024원소), smem = 8*129*4 B(0-way 뱅크 충돌).
extern "C" __global__ void __launch_bounds__(256)
gemma4_geglu_rht128_in1024_q8(const float* __restrict__ gate_rot, const float* __restrict__ up_rot,
                              const uint32_t* __restrict__ sg_g, const uint32_t* __restrict__ sg_u,
                              const uint32_t* __restrict__ sg_dn, int8_t* __restrict__ xq,
                              float2* __restrict__ xs, int inter) {
  constexpr float kNorm128 = 0.08838834764831844f;
  constexpr float kNorm1024 = 0.03125f;
  constexpr int STR = 129;
  __shared__ float sm[8 * STR];
  const int tid = (int)threadIdx.x;
  const int warp = tid >> 5, lane = tid & 31;
  const size_t row = (size_t)blockIdx.y * (size_t)inter;
  const uint32_t b1024 = blockIdx.x * 1024u;
  const uint32_t i = b1024 + (uint32_t)warp * 128u + 4u * (uint32_t)lane;
  float4 g = g4d_signs4(g4d_fht128(*reinterpret_cast<const float4*>(gate_rot + row + i)), sg_g, i);
  float4 u = g4d_signs4(g4d_fht128(*reinterpret_cast<const float4*>(up_rot + row + i)), sg_u, i);
  float4 a = make_float4(
      g4_gelu_tanh(g.x * kNorm128) * (u.x * kNorm128),
      g4_gelu_tanh(g.y * kNorm128) * (u.y * kNorm128),
      g4_gelu_tanh(g.z * kNorm128) * (u.z * kNorm128),
      g4_gelu_tanh(g.w * kNorm128) * (u.w * kNorm128));
  a = g4d_fht128(g4d_signs4(a, sg_dn, i));
  float* dst = sm + warp * STR + lane * 4;
  dst[0] = a.x; dst[1] = a.y; dst[2] = a.z; dst[3] = a.w;
  __syncthreads();
  // 8-point FWHT across the 8 rows for each of the 128 columns (tid < 128).
  if (tid < 128) {
    float v0 = sm[0 * STR + tid], v1 = sm[1 * STR + tid], v2 = sm[2 * STR + tid], v3 = sm[3 * STR + tid];
    float v4 = sm[4 * STR + tid], v5 = sm[5 * STR + tid], v6 = sm[6 * STR + tid], v7 = sm[7 * STR + tid];
    float t;
    t = v0; v0 = t + v1; v1 = t - v1;  t = v2; v2 = t + v3; v3 = t - v3;
    t = v4; v4 = t + v5; v5 = t - v5;  t = v6; v6 = t + v7; v7 = t - v7;
    t = v0; v0 = t + v2; v2 = t - v2;  t = v1; v1 = t + v3; v3 = t - v3;
    t = v4; v4 = t + v6; v6 = t - v6;  t = v5; v5 = t + v7; v7 = t - v7;
    sm[0 * STR + tid] = v0 + v4; sm[4 * STR + tid] = v0 - v4;
    sm[1 * STR + tid] = v1 + v5; sm[5 * STR + tid] = v1 - v5;
    sm[2 * STR + tid] = v2 + v6; sm[6 * STR + tid] = v2 - v6;
    sm[3 * STR + tid] = v3 + v7; sm[7 * STR + tid] = v3 - v7;
  }
  __syncthreads();
  // 16개 64-블록(8워프 × 2블록) 양자화.
  const float* rptr = sm + warp * STR;
  const size_t qbase = row + (size_t)b1024 + (size_t)warp * 128u;
  g4_quant64_warp(rptr[2 * lane] * kNorm1024, rptr[2 * lane + 1] * kNorm1024, lane, xq + qbase, xs + (qbase >> 6));
  g4_quant64_warp(rptr[64 + 2 * lane] * kNorm1024, rptr[64 + 2 * lane + 1] * kNorm1024, lane,
                  xq + qbase + 64u, xs + ((qbase + 64u) >> 6));
}

// 4) HD-SURG-2: q_proj rht_out(128) + q_norm + RoPE 1-Pass(SMEM 0 B, head_dim = 256 또는 512).
// grid = (ceil(M * n_heads / 4), 1, 1), block = 128(4워프).
extern "C" __global__ void __launch_bounds__(128)
gemma4_qk_norm_rope_rht128_f32(float* __restrict__ qk, const uint32_t* __restrict__ out_signs,
                               const __nv_bfloat16* __restrict__ norm_w_bf16,
                               const float* __restrict__ cos_compact, const float* __restrict__ sin_compact,
                               const int* __restrict__ positions, int M, int n_heads, int head_dim,
                               int rot_pairs, float eps) {
  constexpr float kNorm128 = 0.08838834764831844f;
  const int lane = (int)(threadIdx.x & 31u);
  const int warp = (int)(threadIdx.x >> 5);
  const int head_idx = (int)blockIdx.x * 4 + warp;
  if (head_idx >= M * n_heads) return;
  const int m = head_idx / n_heads;
  const int h = head_idx - m * n_heads;
  const int pos = positions[m];
  float* base = qk + ((size_t)m * (size_t)n_heads + (size_t)h) * (size_t)head_dim;
  const uint32_t ghead = (uint32_t)(h * head_dim);
  const float* cp = cos_compact + (size_t)pos * (size_t)rot_pairs;
  const float* sp = sin_compact + (size_t)pos * (size_t)rot_pairs;

  if (head_dim == 256) {
    const uint32_t c0 = 4u * (uint32_t)lane;
    const uint32_t c1 = 128u + c0;
    float4 a = g4d_signs4(g4d_fht128(*reinterpret_cast<const float4*>(base + c0)), out_signs, ghead + c0);
    float4 b = g4d_signs4(g4d_fht128(*reinterpret_cast<const float4*>(base + c1)), out_signs, ghead + c1);
    a.x *= kNorm128; a.y *= kNorm128; a.z *= kNorm128; a.w *= kNorm128;
    b.x *= kNorm128; b.y *= kNorm128; b.z *= kNorm128; b.w *= kNorm128;
    float sq = a.x * a.x + a.y * a.y + a.z * a.z + a.w * a.w + b.x * b.x + b.y * b.y + b.z * b.z + b.w * b.w;
    const float inv = rsqrtf(g4_warp_sum(sq) / 256.0f + eps);
    float4 oa, ob;
    const float ax[4] = {a.x, a.y, a.z, a.w};
    const float bx[4] = {b.x, b.y, b.z, b.w};
    float ra[4], rb[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const int i = (int)c0 + j;
      const float y1 = (ax[j] * inv) * g4_bf16_at(norm_w_bf16, i);
      const float y2 = (bx[j] * inv) * g4_bf16_at(norm_w_bf16, i + 128);
      if (i < rot_pairs) {
        const float c = cp[i], s = sp[i];
        ra[j] = y1 * c - y2 * s;
        rb[j] = y2 * c + y1 * s;
      } else {
        ra[j] = y1; rb[j] = y2;
      }
    }
    oa = make_float4(ra[0], ra[1], ra[2], ra[3]);
    ob = make_float4(rb[0], rb[1], rb[2], rb[3]);
    *reinterpret_cast<float4*>(base + c0) = oa;
    *reinterpret_cast<float4*>(base + c1) = ob;
  } else {
    // head_dim == 512 (Global: half=256, rot_pairs=64 → b=0과 b=2만 회전)
    const uint32_t c0 = 4u * (uint32_t)lane;
    float4 v[4];
    float sq = 0.0f;
#pragma unroll
    for (int b = 0; b < 4; ++b) {
      const uint32_t off = (uint32_t)b * 128u + c0;
      float4 t = g4d_signs4(g4d_fht128(*reinterpret_cast<const float4*>(base + off)), out_signs, ghead + off);
      t.x *= kNorm128; t.y *= kNorm128; t.z *= kNorm128; t.w *= kNorm128;
      sq += t.x * t.x + t.y * t.y + t.z * t.z + t.w * t.w;
      v[b] = t;
    }
    const float inv = rsqrtf(g4_warp_sum(sq) / 512.0f + eps);
#pragma unroll
    for (int p = 0; p < 2; ++p) {
      const float ax[4] = {v[p].x, v[p].y, v[p].z, v[p].w};
      const float bx[4] = {v[p + 2].x, v[p + 2].y, v[p + 2].z, v[p + 2].w};
      float ra[4], rb[4];
      const int base_i = p * 128 + (int)c0;
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const int i = base_i + j;
        const float y1 = (ax[j] * inv) * g4_bf16_at(norm_w_bf16, i);
        const float y2 = (bx[j] * inv) * g4_bf16_at(norm_w_bf16, i + 256);
        if (i < rot_pairs) {
          const float c = cp[i], s = sp[i];
          ra[j] = y1 * c - y2 * s;
          rb[j] = y2 * c + y1 * s;
        } else {
          ra[j] = y1; rb[j] = y2;
        }
      }
      *reinterpret_cast<float4*>(base + base_i) = make_float4(ra[0], ra[1], ra[2], ra[3]);
      *reinterpret_cast<float4*>(base + base_i + 256) = make_float4(rb[0], rb[1], rb[2], rb[3]);
    }
  }
}

// 5) HD-SURG-2: SWA K/V rht_out(128) + K norm/RoPE + V unit norm + INT8 KV 셀 기록 1-Pass(SMEM 0 B).
// sg_k/sg_v가 null이면 역회전 없이 패스스루. grid = ceil(M*n_kv*2/4), block = 128.
extern "C" __global__ void __launch_bounds__(128)
gemma4_kv_swa_fused_rht128_i8(const float* __restrict__ k_f32, const float* __restrict__ v_f32,
                              const uint32_t* __restrict__ sg_k, const uint32_t* __restrict__ sg_v,
                              const __nv_bfloat16* __restrict__ kn, const float* __restrict__ cos_compact,
                              const float* __restrict__ sin_compact, uint8_t* __restrict__ kv_slot_base,
                              const int* __restrict__ positions, int M, int n_kv, int rot_pairs, int ring,
                              int64_t cell_bytes, int64_t v_offset, int64_t meta_offset, float eps) {
  constexpr int HD = 256;
  constexpr float kNorm128 = 0.08838834764831844f;
  const int lane = (int)(threadIdx.x & 31u);
  const int wid = (int)blockIdx.x * 4 + (int)(threadIdx.x >> 5);
  if (wid >= M * n_kv * 2) return;
  const int is_v = wid & 1, unit = wid >> 1, m = unit / n_kv, h = unit - m * n_kv;
  const int pos = positions[m];
  if (pos < 0) return;
  const float* base = (is_v ? v_f32 : k_f32) + ((size_t)m * (size_t)n_kv + (size_t)h) * HD;
  const uint32_t* sg = is_v ? sg_v : sg_k;
  const uint32_t ghead = (uint32_t)(h * HD);
  const uint32_t c0 = 4u * (uint32_t)lane;
  float4 a = *reinterpret_cast<const float4*>(base + c0);
  float4 b = *reinterpret_cast<const float4*>(base + 128u + c0);
  if (sg != nullptr) {
    a = g4d_signs4(g4d_fht128(a), sg, ghead + c0);
    b = g4d_signs4(g4d_fht128(b), sg, ghead + 128u + c0);
    a.x *= kNorm128; a.y *= kNorm128; a.z *= kNorm128; a.w *= kNorm128;
    b.x *= kNorm128; b.y *= kNorm128; b.z *= kNorm128; b.w *= kNorm128;
  }
  const float sq = a.x * a.x + a.y * a.y + a.z * a.z + a.w * a.w + b.x * b.x + b.y * b.y + b.z * b.z + b.w * b.w;
  const float inv = rsqrtf(g4_warp_sum(sq) / (float)HD + eps);
  float y0[4], y1[4];
  if (is_v) {
    y0[0] = a.x * inv; y0[1] = a.y * inv; y0[2] = a.z * inv; y0[3] = a.w * inv;
    y1[0] = b.x * inv; y1[1] = b.y * inv; y1[2] = b.z * inv; y1[3] = b.w * inv;
  } else {
    const float* cp = cos_compact + (size_t)pos * (size_t)rot_pairs;
    const float* sp = sin_compact + (size_t)pos * (size_t)rot_pairs;
    const float ax[4] = {a.x, a.y, a.z, a.w};
    const float bx[4] = {b.x, b.y, b.z, b.w};
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const int i = (int)c0 + j;
      const float t1 = (ax[j] * inv) * g4_bf16_at(kn, i);
      const float t2 = (bx[j] * inv) * g4_bf16_at(kn, i + 128);
      if (i < rot_pairs) {
        const float c = cp[i], s = sp[i];
        y0[j] = t1 * c - t2 * s;
        y1[j] = t2 * c + t1 * s;
      } else {
        y0[j] = t1; y1[j] = t2;
      }
    }
  }
  uint8_t* cell = kv_slot_base + (int64_t)(pos % ring) * cell_bytes;
  int8_t* dst = reinterpret_cast<int8_t*>(cell + (is_v ? v_offset : 0)) + h * HD;
  for (int half = 0; half < 2; ++half) {
    const float* yp = half == 0 ? y0 : y1;
    const float mx = fmaxf(fmaxf(fabsf(yp[0]), fabsf(yp[1])), fmaxf(fabsf(yp[2]), fabsf(yp[3])));
    const float scale = fmaxf(g4_warp_max(mx), 1e-8f) / 127.0f;
    const int q0 = max(-127, min(127, __float2int_rn(yp[0] / scale)));
    const int q1 = max(-127, min(127, __float2int_rn(yp[1] / scale)));
    const int q2 = max(-127, min(127, __float2int_rn(yp[2] / scale)));
    const int q3 = max(-127, min(127, __float2int_rn(yp[3] / scale)));
    *reinterpret_cast<char4*>(dst + half * 128 + (int)c0) =
        make_char4((signed char)q0, (signed char)q1, (signed char)q2, (signed char)q3);
    if (lane == 0) {
      const int chunk = (is_v ? n_kv * 2 : 0) + h * 2 + half;
      *reinterpret_cast<__half*>(cell + meta_offset + (int64_t)chunk * 2) = __float2half_rn(scale);
    }
  }
}

// 6) HD-SURG-2: Global raw Wk rht_out(128) + INT8 KV append 1-Pass(SMEM 0 B).
// grid = (n_kv * head_dim / 128, M), block = 32(1워프 = 128원소 블록 1개).
extern "C" __global__ void __launch_bounds__(32)
gemma4_kv_append_rawwk_rht128_i8(const float* __restrict__ raw_k_rot, const uint32_t* __restrict__ sg_k,
                                 uint8_t* __restrict__ kv_slot_base, const int* __restrict__ positions,
                                 int M, int n_kv, int head_dim, int capacity, int64_t cell_bytes,
                                 int64_t meta_offset) {
  constexpr float kNorm128 = 0.08838834764831844f;
  const int lane = (int)threadIdx.x;
  const int chunk = (int)blockIdx.x;
  const int m = (int)blockIdx.y;
  if (m >= M) return;
  const int pos = positions[m];
  if (pos < 0 || pos >= capacity) return;
  const int vec_elems = n_kv * head_dim;
  const uint32_t elem0 = (uint32_t)chunk * 128u + 4u * (uint32_t)lane;
  const float* src = raw_k_rot + (size_t)m * (size_t)vec_elems + elem0;
  float4 v = g4d_signs4(g4d_fht128(*reinterpret_cast<const float4*>(src)), sg_k, elem0);
  v.x *= kNorm128; v.y *= kNorm128; v.z *= kNorm128; v.w *= kNorm128;
  const float mx = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
  const float scale = fmaxf(g4_warp_max(mx), 1e-8f) / 127.0f;
  const int q0 = max(-127, min(127, __float2int_rn(v.x / scale)));
  const int q1 = max(-127, min(127, __float2int_rn(v.y / scale)));
  const int q2 = max(-127, min(127, __float2int_rn(v.z / scale)));
  const int q3 = max(-127, min(127, __float2int_rn(v.w / scale)));
  uint8_t* cell = kv_slot_base + (int64_t)pos * cell_bytes;
  *reinterpret_cast<char4*>(cell + elem0) =
      make_char4((signed char)q0, (signed char)q1, (signed char)q2, (signed char)q3);
  if (lane == 0) {
    *reinterpret_cast<__half*>(cell + meta_offset + (int64_t)chunk * 2) = __float2half_rn(scale);
  }
}

// 7) HD-SURG-2: o_proj/mlp.down rht_out(128) + residual_norm 1-Pass(SMEM 64 B, H = NB * 128, NB <= 32).
// 모든 전역 읽기(x_rot·res·w·w2)를 맨 앞 루프에서 한 번에 발행(ILP)해 메모리 지연 직렬화를 제거한다.
template <int NB>
__device__ __forceinline__ void g4f_res_norm_rht128(const float* __restrict__ x_rot,
                                                    const uint32_t* __restrict__ out_signs,
                                                    const __nv_bfloat16* __restrict__ w,
                                                    const float* res, const __nv_bfloat16* ls, float* out,
                                                    const __nv_bfloat16* __restrict__ w2, float* __restrict__ y2,
                                                    float eps) {
  constexpr int H = NB * 128;
  constexpr int B_PER_W = (NB + 7) / 8;
  constexpr float kNorm128 = 0.08838834764831844f;
  __shared__ float sm[8];
  const int tid = (int)threadIdx.x;
  const int warp = tid >> 5, lane = tid & 31;
  float4 xv[B_PER_W], rv[B_PER_W];
  uint2 w1b[B_PER_W], w2b[B_PER_W];
  uint32_t sw[B_PER_W];
  // 1) 전역 메모리 일괄 발행(ILP 극대화)
#pragma unroll
  for (int k = 0; k < B_PER_W; ++k) {
    const int b = warp + 8 * k;
    if (b < NB) {
      const uint32_t c = (uint32_t)b * 128u + 4u * (uint32_t)lane;
      xv[k] = *reinterpret_cast<const float4*>(x_rot + c);
      rv[k] = *reinterpret_cast<const float4*>(res + c);
      w1b[k] = *reinterpret_cast<const uint2*>(w + c);
      w2b[k] = (w2 != nullptr) ? *reinterpret_cast<const uint2*>(w2 + c) : make_uint2(0u, 0u);
      sw[k] = __ldg(out_signs + (c >> 5));
    }
  }
  const float scale = (ls != nullptr) ? __bfloat162float(*ls) : 1.0f;
  // 2) 워프 fht128 + out_signs + sq 합산
  float sq = 0.0f;
#pragma unroll
  for (int k = 0; k < B_PER_W; ++k) {
    const int b = warp + 8 * k;
    if (b < NB) {
      const uint32_t c = (uint32_t)b * 128u + 4u * (uint32_t)lane;
      float4 v = g4d_fht128(xv[k]);
      const uint32_t s = sw[k] >> (c & 31u);
      v.x = (s & 1u ? -v.x : v.x) * kNorm128;
      v.y = (s & 2u ? -v.y : v.y) * kNorm128;
      v.z = (s & 4u ? -v.z : v.z) * kNorm128;
      v.w = (s & 8u ? -v.w : v.w) * kNorm128;
      sq = fmaf(v.x, v.x, fmaf(v.y, v.y, fmaf(v.z, v.z, fmaf(v.w, v.w, sq))));
      xv[k] = v;
    }
  }
  const float inv = rsqrtf(g4_block_sum<256>(sq, sm) / (float)H + eps);
  float sq2 = 0.0f;
#pragma unroll
  for (int k = 0; k < B_PER_W; ++k) {
    const int b = warp + 8 * k;
    if (b < NB) {
      const uint32_t c = (uint32_t)b * 128u + 4u * (uint32_t)lane;
      const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&w1b[k].x));
      const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&w1b[k].y));
      xv[k].x = (rv[k].x + (xv[k].x * inv) * f0.x) * scale;
      xv[k].y = (rv[k].y + (xv[k].y * inv) * f0.y) * scale;
      xv[k].z = (rv[k].z + (xv[k].z * inv) * f1.x) * scale;
      xv[k].w = (rv[k].w + (xv[k].w * inv) * f1.y) * scale;
      *reinterpret_cast<float4*>(out + c) = xv[k];
      sq2 = fmaf(xv[k].x, xv[k].x, fmaf(xv[k].y, xv[k].y, fmaf(xv[k].z, xv[k].z, fmaf(xv[k].w, xv[k].w, sq2))));
    }
  }
  if (w2 == nullptr) return;
  const float inv2 = rsqrtf(g4_block_sum<256>(sq2, sm) / (float)H + eps);
#pragma unroll
  for (int k = 0; k < B_PER_W; ++k) {
    const int b = warp + 8 * k;
    if (b < NB) {
      const uint32_t c = (uint32_t)b * 128u + 4u * (uint32_t)lane;
      const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&w2b[k].x));
      const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&w2b[k].y));
      *reinterpret_cast<float4*>(y2 + c) = make_float4(
          (xv[k].x * inv2) * f0.x, (xv[k].y * inv2) * f0.y,
          (xv[k].z * inv2) * f1.x, (xv[k].w * inv2) * f1.y);
    }
  }
}

extern "C" __global__ void __launch_bounds__(256)
gemma4_res_norm_rht128_n11(const float* x_rot, const uint32_t* out_signs, const __nv_bfloat16* w,
                           const float* res, const __nv_bfloat16* ls, float* out,
                           const __nv_bfloat16* w2, float* y2, float eps) {
  const size_t off = (size_t)blockIdx.x * 2816u;
  g4f_res_norm_rht128<22>(x_rot + off, out_signs, w, res + off, ls, out + off, w2, y2 + off, eps);
}

extern "C" __global__ void __launch_bounds__(256)
gemma4_res_norm_rht128_n15(const float* x_rot, const uint32_t* out_signs, const __nv_bfloat16* w,
                           const float* res, const __nv_bfloat16* ls, float* out,
                           const __nv_bfloat16* w2, float* y2, float eps) {
  const size_t off = (size_t)blockIdx.x * 3840u;
  g4f_res_norm_rht128<30>(x_rot + off, out_signs, w, res + off, ls, out + off, w2, y2 + off, eps);
}

// 8) HD-SURG-2: 26B mlp.down rht_out(128) + moe_pre_n11 1-Pass(H = 2816 = 22*128, 전역 읽기 일괄 발행).
extern "C" __global__ void __launch_bounds__(256)
gemma4_moe_pre_rht128_n11(float* dense_rot_expert_in, const uint32_t* __restrict__ out_signs,
                          const float* __restrict__ x, const __nv_bfloat16* __restrict__ w_pf1,
                          const __nv_bfloat16* __restrict__ router_scale,
                          const __nv_bfloat16* __restrict__ w_pre2, float* __restrict__ branch,
                          float* __restrict__ router_in, float eps) {
  constexpr int NB = 22;
  constexpr int H = 2816;
  constexpr float kNorm128 = 0.08838834764831844f;
  __shared__ float sm[16];
  const size_t off = (size_t)blockIdx.x * H;
  dense_rot_expert_in += off; x += off; branch += off; router_in += off;
  const int tid = (int)threadIdx.x;
  const int warp = tid >> 5, lane = tid & 31;
  float4 dv[3], xv[3];
  uint2 wb1[3], wrs[3], wb2[3];
  uint32_t sw[3];
#pragma unroll
  for (int k = 0; k < 3; ++k) {
    const int b = warp + 8 * k;
    if (b < NB) {
      const uint32_t c = (uint32_t)b * 128u + 4u * (uint32_t)lane;
      dv[k] = *reinterpret_cast<const float4*>(dense_rot_expert_in + c);
      xv[k] = *reinterpret_cast<const float4*>(x + c);
      wb1[k] = *reinterpret_cast<const uint2*>(w_pf1 + c);
      wrs[k] = *reinterpret_cast<const uint2*>(router_scale + c);
      wb2[k] = *reinterpret_cast<const uint2*>(w_pre2 + c);
      sw[k] = __ldg(out_signs + (c >> 5));
    }
  }
  float sq1 = 0.0f, sq2 = 0.0f;
#pragma unroll
  for (int k = 0; k < 3; ++k) {
    const int b = warp + 8 * k;
    if (b < NB) {
      const uint32_t c = (uint32_t)b * 128u + 4u * (uint32_t)lane;
      float4 d = g4d_fht128(dv[k]);
      const uint32_t s = sw[k] >> (c & 31u);
      d.x = (s & 1u ? -d.x : d.x) * kNorm128;
      d.y = (s & 2u ? -d.y : d.y) * kNorm128;
      d.z = (s & 4u ? -d.z : d.z) * kNorm128;
      d.w = (s & 8u ? -d.w : d.w) * kNorm128;
      sq1 = fmaf(d.x, d.x, fmaf(d.y, d.y, fmaf(d.z, d.z, fmaf(d.w, d.w, sq1))));
      sq2 = fmaf(xv[k].x, xv[k].x, fmaf(xv[k].y, xv[k].y, fmaf(xv[k].z, xv[k].z, fmaf(xv[k].w, xv[k].w, sq2))));
      dv[k] = d;
    }
  }
  const float2 sq = g4f_block_sum2(sq1, sq2, sm);
  const float inv1 = rsqrtf(sq.x / (float)H + eps);
  const float inv2 = rsqrtf(sq.y / (float)H + eps);
  const float root_size = rsqrtf((float)H);
#pragma unroll
  for (int k = 0; k < 3; ++k) {
    const int b = warp + 8 * k;
    if (b < NB) {
      const uint32_t c = (uint32_t)b * 128u + 4u * (uint32_t)lane;
      const float2 p0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wb1[k].x));
      const float2 p1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wb1[k].y));
      const float2 r0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wrs[k].x));
      const float2 r1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wrs[k].y));
      const float2 e0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wb2[k].x));
      const float2 e1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wb2[k].y));
      *reinterpret_cast<float4*>(branch + c) = make_float4(
          (dv[k].x * inv1) * p0.x, (dv[k].y * inv1) * p0.y,
          (dv[k].z * inv1) * p1.x, (dv[k].w * inv1) * p1.y);
      *reinterpret_cast<float4*>(router_in + c) = make_float4(
          (xv[k].x * inv2) * r0.x * root_size, (xv[k].y * inv2) * r0.y * root_size,
          (xv[k].z * inv2) * r1.x * root_size, (xv[k].w * inv2) * r1.y * root_size);
      *reinterpret_cast<float4*>(dense_rot_expert_in + c) = make_float4(
          (xv[k].x * inv2) * e0.x, (xv[k].y * inv2) * e0.y,
          (xv[k].z * inv2) * e1.x, (xv[k].w * inv2) * e1.y);
    }
  }
}
