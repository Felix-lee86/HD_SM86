//! Gemma 4 Phase 0-2 순수 Rust FP32 단일층 참조 구현.
//!
//! 1차 수식 출처: HF `transformers` `modeling_gemma4.py`
//! (`Gemma4RMSNorm`, `Gemma4TextAttention`, `Gemma4TextMLP`, `Gemma4TextRouter`,
//! `Gemma4TextExperts`, `Gemma4TextDecoderLayer`, `Gemma4TextScaledWordEmbedding`,
//! `Gemma4ForCausalLM`) 및 `modeling_rope_utils.py`
//! (`_compute_proportional_rope_parameters`).
//!
//! 관습적 Gemma 2/3 수식(`1+w` RMSNorm, SwiGLU, 단일 head_dim, QK-norm 없음)을
//! 사용하지 않는다.
//!
//! ## Global proportional p-RoPE 주의점(1차 출처 확인)
//! HF 구현은 `head_dim/2` 길이의 `inv_freq`를 만들고 앞
//! `rope_angles = int(partial_rotary_factor * head_dim // 2)`개만 비영(非零)
//! 주파수를 채운 뒤, `emb = cat(freqs, freqs)`와 `rotate_half`(반쪽 분할)로
//! 적용한다. 따라서 `head_dim=512`, `partial_rotary_factor=0.25`이면
//! **쌍 `(i, i+256)` 중 `i < 64`인 64쌍(총 128차원)**만 회전하고,
//! `i=64..256`인 384차원(75%)은 정확히 pass-through다. 회전 차원이 연속된
//! 앞 128차원이 아니라는 점이 HF 코드의 실제 동작이다.

use super::weights::{Gemma4Linear, Gemma4LinearBackend};

/// 어텐션 스케일링. HF `Gemma4TextAttention.scaling = 1.0`(1/√d 아님).
pub const ATTENTION_SCALING: f32 = 1.0;
/// Gemma 4 기본 최종 로짓 소프트캡.
pub const LOGIT_SOFTCAP_NOMINAL: f32 = 30.0;

// ---------------------------------------------------------------------------
// 기본 수학
// ---------------------------------------------------------------------------

/// direct-scale RMSNorm: `y = x * rsqrt(mean(x^2) + eps) * w`.
///
/// HF `Gemma4RMSNorm`은 `1+w`가 아니라 `w`를 직접 곱한다.
pub fn rmsnorm_direct(x: &[f32], weight: &[f32], eps: f32) -> Vec<f32> {
    assert_eq!(
        x.len(),
        weight.len(),
        "rmsnorm_direct: 입력 {} != 가중치 {}",
        x.len(),
        weight.len()
    );
    if x.is_empty() {
        return Vec::new();
    }
    let mean_sq = x.iter().map(|v| v * v).sum::<f32>() / x.len() as f32;
    // HF는 torch.pow(mean_squared, -0.5)를 사용한다.
    let inv = (mean_sq + eps).powf(-0.5);
    x.iter()
        .zip(weight.iter())
        .map(|(&v, &w)| (v * inv) * w)
        .collect()
}

/// parameter-free RMSNorm(QK norm이 아닌 V norm, 라우터 norm에 사용).
pub fn rmsnorm_unit(x: &[f32], eps: f32) -> Vec<f32> {
    if x.is_empty() {
        return Vec::new();
    }
    let mean_sq = x.iter().map(|v| v * v).sum::<f32>() / x.len() as f32;
    let inv = (mean_sq + eps).powf(-0.5);
    x.iter().map(|&v| v * inv).collect()
}

/// HF `ACT2FN["gelu_pytorch_tanh"]` = `F.gelu(x, approximate="tanh")`.
pub fn gelu_pytorch_tanh(x: f32) -> f32 {
    const SQRT_2_OVER_PI: f32 = 0.797_884_6;
    0.5 * x * (1.0 + (SQRT_2_OVER_PI * (x + 0.044_715 * x * x * x)).tanh())
}

/// GeGLU: `gelu_pytorch_tanh(gate) * up`.
pub fn geglu_tanh(gate: &[f32], up: &[f32]) -> Vec<f32> {
    assert_eq!(
        gate.len(),
        up.len(),
        "geglu_tanh: gate {} != up {}",
        gate.len(),
        up.len()
    );
    gate.iter()
        .zip(up.iter())
        .map(|(&g, &u)| gelu_pytorch_tanh(g) * u)
        .collect()
}

/// 최종/어텐션 로짓 소프트캡: `cap * tanh(x / cap)` (in-place).
pub fn logit_softcap(logits: &mut [f32], cap: f32) {
    assert!(cap.is_finite() && cap > 0.0, "logit_softcap: cap={cap}");
    for v in logits.iter_mut() {
        *v = cap * (*v / cap).tanh();
    }
}

/// 임베딩 입력 배율 `sqrt(hidden_size)`.
pub fn embed_scale(hidden_size: usize) -> f32 {
    (hidden_size as f32).sqrt()
}

/// SWA full RoPE(전체 `head_dim`, `head_dim/2` 쌍).
pub fn apply_rope_swa(x: &mut [f32], pos: usize, head_dim: usize, theta: f32) {
    assert_eq!(x.len(), head_dim, "apply_rope_swa: 길이 != head_dim");
    assert_eq!(head_dim % 2, 0, "apply_rope_swa: head_dim 홀수");
    let half = head_dim / 2;
    for i in 0..half {
        let exp = (2 * i) as f32 / head_dim as f32;
        let inv_freq = 1.0 / theta.powf(exp);
        let angle = pos as f32 * inv_freq;
        let (sin, cos) = angle.sin_cos();
        let x1 = x[i];
        let x2 = x[i + half];
        x[i] = x1 * cos - x2 * sin;
        x[i + half] = x2 * cos + x1 * sin;
    }
}

/// Global proportional p-RoPE(denominator는 전체 `head_dim`).
///
/// HF `_compute_proportional_rope_parameters`와 동일하게
/// `inv_freq[i] = theta^(-2i/head_dim)` for `i < rope_angles`,
/// `0` for `i >= rope_angles`, `rope_angles = int(partial * head_dim // 2)`.
/// `rotate_half` 반쪽 분할이므로 회전 쌍은 `(i, i + head_dim/2)`이고,
/// `i >= rope_angles`인 쌍의 두 차원은 비트 단위로 그대로 유지된다.
pub fn apply_rope_global_proportional(
    x: &mut [f32],
    pos: usize,
    head_dim: usize,
    partial_rotary_factor: f32,
    theta: f32,
) {
    assert_eq!(
        x.len(),
        head_dim,
        "apply_rope_global_proportional: 길이 != head_dim"
    );
    assert_eq!(head_dim % 2, 0, "global p-RoPE: head_dim 홀수");
    assert!(
        partial_rotary_factor > 0.0 && partial_rotary_factor <= 1.0,
        "global p-RoPE: partial_rotary_factor={partial_rotary_factor}"
    );
    let half = head_dim / 2;
    let rope_angles = (((partial_rotary_factor as f64) * head_dim as f64).floor() as usize)
        / 2;
    let rope_angles = rope_angles.min(half);
    for i in 0..rope_angles {
        let exp = (2 * i) as f32 / head_dim as f32;
        let inv_freq = 1.0 / theta.powf(exp);
        let angle = pos as f32 * inv_freq;
        let (sin, cos) = angle.sin_cos();
        let x1 = x[i];
        let x2 = x[i + half];
        x[i] = x1 * cos - x2 * sin;
        x[i + half] = x2 * cos + x1 * sin;
    }
}

// ---------------------------------------------------------------------------
// 어텐션 + KV 캐시
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RopeMode {
    SwaFull,
    GlobalProportional,
}

#[derive(Debug, Clone, PartialEq)]
pub struct AttentionSpec {
    pub num_q_heads: usize,
    pub num_kv_heads: usize,
    pub head_dim: usize,
    pub rope_mode: RopeMode,
    pub rope_theta: f32,
    pub partial_rotary_factor: f32,
    pub eps: f32,
    pub k_eq_v: bool,
    pub sliding_window: Option<usize>,
}

impl AttentionSpec {
    fn group_size(&self) -> usize {
        assert!(
            self.num_kv_heads > 0
                && self.num_q_heads % self.num_kv_heads == 0
                && self.num_q_heads >= self.num_kv_heads,
            "attention head 구성 오류: q={} kv={}",
            self.num_q_heads,
            self.num_kv_heads
        );
        self.num_q_heads / self.num_kv_heads
    }

    fn kv_dim(&self) -> usize {
        self.num_kv_heads * self.head_dim
    }
}

/// 캐시 저장 방식.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum KvCacheMode {
    /// HF 표준: 토큰별 K(정규화+RoPE)와 V(단위 정규화)를 각각 저장.
    SeparateKv,
    /// Global `attention_k_eq_v` 최적화: raw `Wk x` 1벡터만 저장하고
    /// 어텐션 계산 시 `K=rope(k_norm(z))`, `V=v_norm(z)`를 재구성.
    RawWk,
}

/// 단일 층 KV 캐시(참조 구현).
#[derive(Debug, Clone)]
pub struct SingleLayerKvCache {
    mode: KvCacheMode,
    kv_dim: usize,
    positions: Vec<usize>,
    keys: Vec<f32>,
    values: Vec<f32>,
    raw_z: Vec<f32>,
}

impl SingleLayerKvCache {
    pub fn new(mode: KvCacheMode, k_eq_v: bool, kv_dim: usize) -> Self {
        assert!(kv_dim > 0, "SingleLayerKvCache: kv_dim=0");
        assert!(
            k_eq_v || mode == KvCacheMode::SeparateKv,
            "RawWk 캐시는 attention_k_eq_v=true 전역층에서만 사용할 수 있다"
        );
        Self {
            mode,
            kv_dim,
            positions: Vec::new(),
            keys: Vec::new(),
            values: Vec::new(),
            raw_z: Vec::new(),
        }
    }

    pub fn mode(&self) -> KvCacheMode {
        self.mode
    }

    pub fn len(&self) -> usize {
        self.positions.len()
    }

    pub fn is_empty(&self) -> bool {
        self.positions.is_empty()
    }

    pub fn positions(&self) -> &[usize] {
        &self.positions
    }

    /// 캐시를 비운다(모델 재실행용).
    pub fn clear(&mut self) {
        self.positions.clear();
        self.keys.clear();
        self.values.clear();
        self.raw_z.clear();
    }

    pub fn k_at(&self, token_index: usize) -> Option<&[f32]> {
        if self.mode != KvCacheMode::SeparateKv || token_index >= self.positions.len() {
            return None;
        }
        let start = token_index * self.kv_dim;
        Some(&self.keys[start..start + self.kv_dim])
    }

    pub fn v_at(&self, token_index: usize) -> Option<&[f32]> {
        if self.mode != KvCacheMode::SeparateKv || token_index >= self.positions.len() {
            return None;
        }
        let start = token_index * self.kv_dim;
        Some(&self.values[start..start + self.kv_dim])
    }

    /// Raw `Wk x` 1벡터(전역 k_eq_v 최적화 캐시).
    pub fn raw_z_at(&self, token_index: usize) -> Option<&[f32]> {
        if self.mode != KvCacheMode::RawWk || token_index >= self.positions.len() {
            return None;
        }
        let start = token_index * self.kv_dim;
        Some(&self.raw_z[start..start + self.kv_dim])
    }

    fn push_kv(&mut self, pos: usize, k: &[f32], v: &[f32]) {
        assert_eq!(self.mode, KvCacheMode::SeparateKv);
        assert_eq!(k.len(), self.kv_dim);
        assert_eq!(v.len(), self.kv_dim);
        self.positions.push(pos);
        self.keys.extend_from_slice(k);
        self.values.extend_from_slice(v);
    }

    fn push_raw(&mut self, pos: usize, raw_z: &[f32]) {
        assert_eq!(self.mode, KvCacheMode::RawWk);
        assert_eq!(raw_z.len(), self.kv_dim);
        self.positions.push(pos);
        self.raw_z.extend_from_slice(raw_z);
    }
}

#[derive(Debug, Clone)]
pub struct AttentionWeights {
    pub q_proj: Gemma4LinearBackend,
    pub k_proj: Gemma4LinearBackend,
    pub v_proj: Option<Gemma4LinearBackend>,
    pub o_proj: Gemma4LinearBackend,
    /// head별 direct-scale RMSNorm 가중치(모든 head 공유, 길이 `head_dim`).
    pub q_norm: Vec<f32>,
    pub k_norm: Vec<f32>,
    // v_norm은 parameter-free이므로 가중치가 없다.
}

fn linear_vec(linear: &Gemma4LinearBackend, x: &[f32]) -> Vec<f32> {
    let mut out = vec![0.0f32; linear.out_features()];
    linear.matvec_f32(x, &mut out);
    out
}

fn rope_for_spec(spec: &AttentionSpec, x: &mut [f32], pos: usize) {
    match spec.rope_mode {
        RopeMode::SwaFull => apply_rope_swa(x, pos, spec.head_dim, spec.rope_theta),
        RopeMode::GlobalProportional => apply_rope_global_proportional(
            x,
            pos,
            spec.head_dim,
            spec.partial_rotary_factor,
            spec.rope_theta,
        ),
    }
}

fn project_q(
    spec: &AttentionSpec,
    weights: &AttentionWeights,
    x: &[f32],
    pos: usize,
) -> Vec<f32> {
    let hd = spec.head_dim;
    let raw = linear_vec(&weights.q_proj, x);
    let mut out = vec![0.0f32; spec.num_q_heads * hd];
    for h in 0..spec.num_q_heads {
        let mut head = rmsnorm_direct(
            &raw[h * hd..(h + 1) * hd],
            &weights.q_norm,
            spec.eps,
        );
        rope_for_spec(spec, &mut head, pos);
        out[h * hd..(h + 1) * hd].copy_from_slice(&head);
    }
    out
}

fn project_k_from_raw(
    spec: &AttentionSpec,
    k_norm: &[f32],
    raw_k: &[f32],
    pos: usize,
) -> Vec<f32> {
    let hd = spec.head_dim;
    let mut out = vec![0.0f32; spec.num_kv_heads * hd];
    for h in 0..spec.num_kv_heads {
        let mut head = rmsnorm_direct(
            &raw_k[h * hd..(h + 1) * hd],
            k_norm,
            spec.eps,
        );
        rope_for_spec(spec, &mut head, pos);
        out[h * hd..(h + 1) * hd].copy_from_slice(&head);
    }
    out
}

fn project_v_unit(spec: &AttentionSpec, raw_v: &[f32]) -> Vec<f32> {
    let hd = spec.head_dim;
    let mut out = vec![0.0f32; spec.num_kv_heads * hd];
    for h in 0..spec.num_kv_heads {
        let head = rmsnorm_unit(&raw_v[h * hd..(h + 1) * hd], spec.eps);
        out[h * hd..(h + 1) * hd].copy_from_slice(&head);
    }
    out
}

fn attend_over(
    spec: &AttentionSpec,
    q: &[f32],
    k_list: &[Vec<f32>],
    v_list: &[Vec<f32>],
    positions: &[usize],
    query_pos: usize,
) -> Vec<f32> {
    assert_eq!(k_list.len(), v_list.len());
    assert_eq!(k_list.len(), positions.len());
    let hd = spec.head_dim;
    let group = spec.group_size();
    let mut out = vec![0.0f32; spec.num_q_heads * hd];

    for qh in 0..spec.num_q_heads {
        let kvh = qh / group;
        let q_head = &q[qh * hd..(qh + 1) * hd];

        let allowed: Vec<usize> = positions
            .iter()
            .enumerate()
            .filter_map(|(t, &pt)| {
                if pt > query_pos {
                    return None;
                }
                if let Some(window) = spec.sliding_window {
                    // HF: kv_idx > q_idx - sliding_window (차이 < window).
                    if query_pos - pt >= window {
                        return None;
                    }
                }
                Some(t)
            })
            .collect();
        assert!(
            !allowed.is_empty(),
            "attend_over: 허용된 KV 토큰이 없다(query_pos={query_pos})"
        );

        let mut scores = Vec::with_capacity(allowed.len());
        for &t in &allowed {
            let k_head = &k_list[t][kvh * hd..(kvh + 1) * hd];
            let mut dot = 0.0f32;
            for d in 0..hd {
                dot += q_head[d] * k_head[d];
            }
            scores.push(dot * ATTENTION_SCALING);
        }
        let max = scores
            .iter()
            .copied()
            .fold(f32::NEG_INFINITY, f32::max);
        let mut denom = 0.0f32;
        for s in &mut scores {
            *s = (*s - max).exp();
            denom += *s;
        }
        for (i, &t) in allowed.iter().enumerate() {
            let weight = scores[i] / denom;
            let v_head = &v_list[t][kvh * hd..(kvh + 1) * hd];
            for d in 0..hd {
                out[qh * hd + d] += weight * v_head[d];
            }
        }
    }
    out
}

/// 어텐션 1스텝의 KV 캐시 접근 방식.
pub enum AttentionKvAccess<'a> {
    /// 이 층의 KV 캐시에 현재 토큰을 기록하고 어텐션한다.
    Own(&'a mut SingleLayerKvCache),
    /// KV 공유 소비층: producer 층의 캐시를 읽기 전용으로 사용한다.
    /// 프로듀서 캐시는 현재 토큰까지 이미 기록된 상태여야 하며,
    /// `k_norm`은 producer 층의 가중치다(RawWk 재구성에만 사용).
    Shared {
        cache: &'a SingleLayerKvCache,
        k_norm: &'a [f32],
    },
}

/// 어텐션 1스텝(한 토큰)을 수행하고 `o_proj` 결과를 반환한다.
pub fn attention_step(
    spec: &AttentionSpec,
    weights: &AttentionWeights,
    x: &[f32],
    pos: usize,
    cache: &mut SingleLayerKvCache,
) -> Vec<f32> {
    attention_step_with_access(spec, weights, x, pos, AttentionKvAccess::Own(cache))
}

/// [`AttentionKvAccess`]로 캐시를 직접 소유하거나 공유하며 어텐션 1스텝을 수행한다.
pub fn attention_step_with_access(
    spec: &AttentionSpec,
    weights: &AttentionWeights,
    x: &[f32],
    pos: usize,
    access: AttentionKvAccess<'_>,
) -> Vec<f32> {
    assert_eq!(
        weights.q_norm.len(),
        spec.head_dim,
        "q_norm 길이 불일치"
    );
    assert_eq!(
        weights.q_proj.in_features(),
        x.len(),
        "q_proj 입력 차원 불일치"
    );

    let q = project_q(spec, weights, x, pos);
    let (k_list, v_list, positions) = match access {
        AttentionKvAccess::Own(cache) => {
            assert_eq!(
                cache.kv_dim,
                spec.kv_dim(),
                "attention_step: 캐시 kv_dim 불일치"
            );
            assert_eq!(
                weights.k_norm.len(),
                spec.head_dim,
                "k_norm 길이 불일치"
            );
            if spec.k_eq_v {
                assert!(
                    weights.v_proj.is_none(),
                    "attention_k_eq_v=true인데 v_proj가 존재한다"
                );
            } else {
                assert!(
                    weights.v_proj.is_some(),
                    "attention_k_eq_v=false인데 v_proj가 없다"
                );
            }
            let raw_k = linear_vec(&weights.k_proj, x);
            let raw_v = match &weights.v_proj {
                Some(v_proj) => linear_vec(v_proj, x),
                // HF: v_proj가 없으면 raw key_states(Wk x)를 V 원본으로 사용.
                None => raw_k.clone(),
            };
            match cache.mode {
                KvCacheMode::RawWk => {
                    assert!(spec.k_eq_v, "RawWk 캐시는 k_eq_v 전역층 전용");
                    cache.push_raw(pos, &raw_k);
                    let mut ks = Vec::with_capacity(cache.len());
                    let mut vs = Vec::with_capacity(cache.len());
                    let mut ps = Vec::with_capacity(cache.len());
                    for t in 0..cache.len() {
                        let z = cache
                            .raw_z_at(t)
                            .expect("RawWk 캐시 raw_z 슬라이스");
                        let p_t = cache.positions()[t];
                        ks.push(project_k_from_raw(spec, &weights.k_norm, z, p_t));
                        vs.push(project_v_unit(spec, z));
                        ps.push(p_t);
                    }
                    (ks, vs, ps)
                }
                KvCacheMode::SeparateKv => {
                    let k = project_k_from_raw(spec, &weights.k_norm, &raw_k, pos);
                    let v = project_v_unit(spec, &raw_v);
                    cache.push_kv(pos, &k, &v);
                    let mut ks = Vec::with_capacity(cache.len());
                    let mut vs = Vec::with_capacity(cache.len());
                    for t in 0..cache.len() {
                        ks.push(
                            cache
                                .k_at(t)
                                .expect("SeparateKv 캐시 K 슬라이스")
                                .to_vec(),
                        );
                        vs.push(
                            cache
                                .v_at(t)
                                .expect("SeparateKv 캐시 V 슬라이스")
                                .to_vec(),
                        );
                    }
                    (ks, vs, cache.positions().to_vec())
                }
            }
        }
        AttentionKvAccess::Shared { cache, k_norm } => {
            assert_eq!(
                cache.kv_dim,
                spec.kv_dim(),
                "attention_step(shared): 캐시 kv_dim 불일치"
            );
            assert_eq!(
                k_norm.len(),
                spec.head_dim,
                "attention_step(shared): k_norm 길이 불일치"
            );
            let mut ks = Vec::with_capacity(cache.len());
            let mut vs = Vec::with_capacity(cache.len());
            match cache.mode {
                KvCacheMode::RawWk => {
                    assert!(spec.k_eq_v, "RawWk 캐시는 k_eq_v 전역층 전용");
                    for t in 0..cache.len() {
                        let z = cache
                            .raw_z_at(t)
                            .expect("RawWk 캐시 raw_z 슬라이스");
                        let p_t = cache.positions()[t];
                        ks.push(project_k_from_raw(spec, k_norm, z, p_t));
                        vs.push(project_v_unit(spec, z));
                    }
                }
                KvCacheMode::SeparateKv => {
                    for t in 0..cache.len() {
                        ks.push(
                            cache
                                .k_at(t)
                                .expect("SeparateKv 캐시 K 슬라이스")
                                .to_vec(),
                        );
                        vs.push(
                            cache
                                .v_at(t)
                                .expect("SeparateKv 캐시 V 슬라이스")
                                .to_vec(),
                        );
                    }
                }
            }
            (ks, vs, cache.positions().to_vec())
        }
    };

    let attn_heads = attend_over(spec, &q, &k_list, &v_list, &positions, pos);
    let mut out = vec![0.0f32; weights.o_proj.out_features()];
    weights.o_proj.matvec_f32(&attn_heads, &mut out);
    out
}

// ---------------------------------------------------------------------------
// Dense 블록
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
pub struct DenseBlockWeights {
    pub input_layernorm: Vec<f32>,
    pub post_attention_layernorm: Vec<f32>,
    pub pre_feedforward_layernorm: Vec<f32>,
    pub post_feedforward_layernorm: Vec<f32>,
    pub layer_scalar: f32,
    pub attention: AttentionWeights,
    pub mlp_gate: Gemma4LinearBackend,
    pub mlp_up: Gemma4LinearBackend,
    pub mlp_down: Gemma4LinearBackend,
}

fn dense_mlp_forward(
    gate_proj: &Gemma4LinearBackend,
    up_proj: &Gemma4LinearBackend,
    down_proj: &Gemma4LinearBackend,
    x: &[f32],
) -> Vec<f32> {
    let gate = linear_vec(gate_proj, x);
    let up = linear_vec(up_proj, x);
    let act = geglu_tanh(&gate, &up);
    linear_vec(down_proj, &act)
}

/// Dense 블록 1스텝: pre/post 4-norm + SWA/Global Attention + GeGLU MLP.
pub fn dense_block_step(
    spec: &AttentionSpec,
    weights: &DenseBlockWeights,
    x: &[f32],
    pos: usize,
    cache: &mut SingleLayerKvCache,
) -> Vec<f32> {
    dense_block_step_with_access(spec, weights, x, pos, AttentionKvAccess::Own(cache))
}

/// [`AttentionKvAccess`]를 받는 Dense 블록 1스텝(KV Sharing 소비층 대응).
pub fn dense_block_step_with_access(
    spec: &AttentionSpec,
    weights: &DenseBlockWeights,
    x: &[f32],
    pos: usize,
    access: AttentionKvAccess<'_>,
) -> Vec<f32> {
    let residual = x;
    let h = rmsnorm_direct(residual, &weights.input_layernorm, spec.eps);
    let attn = attention_step_with_access(spec, &weights.attention, &h, pos, access);
    let attn = rmsnorm_direct(&attn, &weights.post_attention_layernorm, spec.eps);
    let hidden: Vec<f32> = residual
        .iter()
        .zip(attn.iter())
        .map(|(&a, &b)| a + b)
        .collect();

    let ff_in = rmsnorm_direct(&hidden, &weights.pre_feedforward_layernorm, spec.eps);
    let mlp = dense_mlp_forward(&weights.mlp_gate, &weights.mlp_up, &weights.mlp_down, &ff_in);
    let mlp = rmsnorm_direct(&mlp, &weights.post_feedforward_layernorm, spec.eps);
    let mut out: Vec<f32> = hidden.iter().zip(mlp.iter()).map(|(&a, &b)| a + b).collect();
    for v in &mut out {
        *v *= weights.layer_scalar;
    }
    out
}

/// Dense 블록을 입력 시퀀스 전체에 대해 배치-스타일로 1회 계산한다
/// (캐시 없이 인과/슬라이딩 마스크를 직접 적용; 자기회귀 캐시 경로와 대조용).
pub fn dense_block_full_sequence(
    spec: &AttentionSpec,
    weights: &DenseBlockWeights,
    xs: &[Vec<f32>],
) -> Vec<Vec<f32>> {
    let mut qs = Vec::with_capacity(xs.len());
    let mut ks = Vec::with_capacity(xs.len());
    let mut vs = Vec::with_capacity(xs.len());
    for (pos, x) in xs.iter().enumerate() {
        let x_norm = rmsnorm_direct(x, &weights.input_layernorm, spec.eps);
        let q = project_q(spec, &weights.attention, &x_norm, pos);
        let raw_k = linear_vec(&weights.attention.k_proj, &x_norm);
        let raw_v = match &weights.attention.v_proj {
            Some(v_proj) => linear_vec(v_proj, &x_norm),
            None => raw_k.clone(),
        };
        let k = project_k_from_raw(spec, &weights.attention.k_norm, &raw_k, pos);
        let v = project_v_unit(spec, &raw_v);
        qs.push(q);
        ks.push(k);
        vs.push(v);
    }
    let positions: Vec<usize> = (0..xs.len()).collect();
    let mut outs = Vec::with_capacity(xs.len());
    for pos in 0..xs.len() {
        let attn_heads = attend_over(spec, &qs[pos], &ks, &vs, &positions, pos);
        let mut attn = vec![0.0f32; weights.attention.o_proj.out_features()];
        weights.attention.o_proj.matvec_f32(&attn_heads, &mut attn);
        let attn = rmsnorm_direct(&attn, &weights.post_attention_layernorm, spec.eps);
        let hidden: Vec<f32> = xs[pos]
            .iter()
            .zip(attn.iter())
            .map(|(&a, &b)| a + b)
            .collect();
        let ff_in = rmsnorm_direct(&hidden, &weights.pre_feedforward_layernorm, spec.eps);
        let mlp = dense_mlp_forward(&weights.mlp_gate, &weights.mlp_up, &weights.mlp_down, &ff_in);
        let mlp = rmsnorm_direct(&mlp, &weights.post_feedforward_layernorm, spec.eps);
        let mut out: Vec<f32> = hidden.iter().zip(mlp.iter()).map(|(&a, &b)| a + b).collect();
        for v in &mut out {
            *v *= weights.layer_scalar;
        }
        outs.push(out);
    }
    outs
}

// ---------------------------------------------------------------------------
// 26B-A4B MoE 블록
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
pub struct RouterWeights {
    /// `router.scale`(길이 hidden_size).
    pub scale: Vec<f32>,
    /// `router.proj.weight` [num_experts, hidden_size].
    pub proj: Gemma4LinearBackend,
    /// `router.per_expert_scale`(길이 num_experts).
    pub per_expert_scale: Vec<f32>,
    // `router.norm`은 parameter-free RMSNorm이므로 가중치가 없다.
}

#[derive(Debug, Clone, PartialEq)]
pub struct RouterOutput {
    /// fp32 softmax 확률 전체.
    pub probabilities: Vec<f32>,
    /// top-k 전문가 인덱스(확률 내림차순, 동률 시 작은 인덱스 우선).
    pub top_indices: Vec<usize>,
    /// top-k 재정규화 후 `per_expert_scale`을 곱한 가중치.
    pub top_weights: Vec<f32>,
}

/// HF `Gemma4TextRouter.forward` 1차 수식 그대로 구현.
pub fn moe_router(
    hidden: &[f32],
    router: &RouterWeights,
    eps: f32,
    top_k: usize,
) -> RouterOutput {
    let hidden_size = hidden.len();
    assert_eq!(router.scale.len(), hidden_size, "router.scale 길이 불일치");
    assert_eq!(
        router.proj.in_features(),
        hidden_size,
        "router.proj 입력 차원 불일치"
    );
    let num_experts = router.proj.out_features();
    assert_eq!(
        router.per_expert_scale.len(),
        num_experts,
        "per_expert_scale 길이 불일치"
    );
    assert!(
        top_k > 0 && top_k <= num_experts,
        "top_k={top_k} > num_experts={num_experts}"
    );

    let normed = rmsnorm_unit(hidden, eps);
    let root_size = (hidden_size as f64).powf(-0.5) as f32;
    let scaled: Vec<f32> = normed
        .iter()
        .zip(router.scale.iter())
        .map(|(&v, &s)| v * s * root_size)
        .collect();
    let scores = linear_vec(&router.proj, &scaled);

    let max = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut probabilities: Vec<f32> = scores.iter().map(|&s| (s - max).exp()).collect();
    let sum: f32 = probabilities.iter().sum();
    for p in &mut probabilities {
        *p /= sum;
    }

    let mut order: Vec<usize> = (0..num_experts).collect();
    order.sort_by(|&a, &b| {
        probabilities[b]
            .partial_cmp(&probabilities[a])
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| a.cmp(&b))
    });
    let top_indices: Vec<usize> = order[..top_k].to_vec();
    let top_sum: f32 = top_indices.iter().map(|&i| probabilities[i]).sum();
    let top_weights: Vec<f32> = top_indices
        .iter()
        .map(|&i| (probabilities[i] / top_sum) * router.per_expert_scale[i])
        .collect();

    RouterOutput {
        probabilities,
        top_indices,
        top_weights,
    }
}

/// 선택된 전문가들의 가중합(전문가 출력에 top-k 가중치 곱).
///
/// HF `Gemma4TextExperts`는 `gate_up`을 앞 절반 gate, 뒤 절반 up으로
/// `chunk(2, -1)`하고 GeGLU 후 `down_proj`를 적용한다.
pub fn moe_experts_forward(
    x_normed: &[f32],
    top_indices: &[usize],
    top_weights: &[f32],
    experts_gate_up: &[Gemma4LinearBackend],
    experts_down: &[Gemma4LinearBackend],
) -> Vec<f32> {
    assert_eq!(top_indices.len(), top_weights.len(), "top-k 길이 불일치");
    assert_eq!(
        experts_gate_up.len(),
        experts_down.len(),
        "전문가 수 불일치"
    );
    let hidden = x_normed.len();
    let mut out = vec![0.0f32; hidden];
    for (&expert_idx, &weight) in top_indices.iter().zip(top_weights.iter()) {
        assert!(expert_idx < experts_gate_up.len(), "전문가 인덱스 범위 초과");
        let gate_up = linear_vec(&experts_gate_up[expert_idx], x_normed);
        assert_eq!(gate_up.len() % 2, 0, "gate_up 출력이 짝수 아님");
        let (gate, up) = gate_up.split_at(gate_up.len() / 2);
        let act = geglu_tanh(gate, up);
        let down = linear_vec(&experts_down[expert_idx], &act);
        assert_eq!(down.len(), hidden, "전문가 down 출력 차원 불일치");
        for i in 0..hidden {
            out[i] += weight * down[i];
        }
    }
    out
}

#[derive(Debug, Clone)]
pub struct MoeBlockWeights {
    /// Dense 분기와 어텐션, 공통 post-feedforward norm, layer_scalar를 포함.
    pub dense: DenseBlockWeights,
    /// `post_feedforward_layernorm_1`(Dense 분기 전용 post-norm).
    pub post_feedforward_layernorm_1: Vec<f32>,
    /// `pre_feedforward_layernorm_2`(MoE 분기 전용 pre-norm).
    pub pre_feedforward_layernorm_2: Vec<f32>,
    /// `post_feedforward_layernorm_2`(MoE 분기 전용 post-norm).
    pub post_feedforward_layernorm_2: Vec<f32>,
    pub router: RouterWeights,
    pub experts_gate_up: Vec<Gemma4LinearBackend>,
    pub experts_down: Vec<Gemma4LinearBackend>,
}

/// 26B-A4B MoE 블록 1스텝: 병렬 Dense MLP + Top-k MoE + 3중 post-norm.
///
/// HF `Gemma4TextDecoderLayer.forward` 순서:
/// 1. 어텐션 residual 후 `residual = hidden` 보관.
/// 2. Dense: `pre_feedforward_layernorm` → `mlp` →
///    `post_feedforward_layernorm_1`.
/// 3. MoE: 라우터는 **정규화 전 raw residual**에 적용, 전문가는
///    `pre_feedforward_layernorm_2`를 통과한 residual에 적용 →
///    `post_feedforward_layernorm_2`.
/// 4. 두 분기 합산 → 공통 `post_feedforward_layernorm` → residual add →
///    `layer_scalar`.
pub fn moe_block_step(
    spec: &AttentionSpec,
    weights: &MoeBlockWeights,
    x: &[f32],
    pos: usize,
    cache: &mut SingleLayerKvCache,
    top_k: usize,
) -> Vec<f32> {
    moe_block_step_with_access(
        spec,
        weights,
        x,
        pos,
        AttentionKvAccess::Own(cache),
        top_k,
    )
}

/// [`AttentionKvAccess`]를 받는 MoE 블록 1스텝(KV Sharing 소비층 대응).
pub fn moe_block_step_with_access(
    spec: &AttentionSpec,
    weights: &MoeBlockWeights,
    x: &[f32],
    pos: usize,
    access: AttentionKvAccess<'_>,
    top_k: usize,
) -> Vec<f32> {
    let h = rmsnorm_direct(x, &weights.dense.input_layernorm, spec.eps);
    let attn = attention_step_with_access(spec, &weights.dense.attention, &h, pos, access);
    let attn = rmsnorm_direct(
        &attn,
        &weights.dense.post_attention_layernorm,
        spec.eps,
    );
    let hidden: Vec<f32> = x.iter().zip(attn.iter()).map(|(&a, &b)| a + b).collect();

    // Dense 분기.
    let dense_in = rmsnorm_direct(
        &hidden,
        &weights.dense.pre_feedforward_layernorm,
        spec.eps,
    );
    let dense_mlp = dense_mlp_forward(
        &weights.dense.mlp_gate,
        &weights.dense.mlp_up,
        &weights.dense.mlp_down,
        &dense_in,
    );
    let dense_branch = rmsnorm_direct(
        &dense_mlp,
        &weights.post_feedforward_layernorm_1,
        spec.eps,
    );

    // MoE 분기.
    let routed = moe_router(&hidden, &weights.router, spec.eps, top_k);
    let moe_in = rmsnorm_direct(
        &hidden,
        &weights.pre_feedforward_layernorm_2,
        spec.eps,
    );
    let moe_out = moe_experts_forward(
        &moe_in,
        &routed.top_indices,
        &routed.top_weights,
        &weights.experts_gate_up,
        &weights.experts_down,
    );
    let moe_branch = rmsnorm_direct(
        &moe_out,
        &weights.post_feedforward_layernorm_2,
        spec.eps,
    );

    let combined: Vec<f32> = dense_branch
        .iter()
        .zip(moe_branch.iter())
        .map(|(&a, &b)| a + b)
        .collect();
    let combined = rmsnorm_direct(
        &combined,
        &weights.dense.post_feedforward_layernorm,
        spec.eps,
    );
    let mut out: Vec<f32> = hidden
        .iter()
        .zip(combined.iter())
        .map(|(&a, &b)| a + b)
        .collect();
    for v in &mut out {
        *v *= weights.dense.layer_scalar;
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::models::gemma4::weights::Gemma4LinearBackend;

    struct Rng(u64);

    impl Rng {
        fn new(seed: u64) -> Self {
            Self(seed)
        }

        fn next_u32(&mut self) -> u32 {
            self.0 = self
                .0
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            (self.0 >> 32) as u32
        }

        fn unit(&mut self) -> f32 {
            (self.next_u32() as f32) / (u32::MAX as f32)
        }

        fn symmetric(&mut self, scale: f32) -> f32 {
            (self.unit() * 2.0 - 1.0) * scale
        }

        fn vec(&mut self, n: usize, scale: f32) -> Vec<f32> {
            (0..n).map(|_| self.symmetric(scale)).collect()
        }

        fn norm_vec(&mut self, n: usize) -> Vec<f32> {
            (0..n).map(|_| 0.5 + self.unit()).collect()
        }

        fn linear(
            &mut self,
            rows: usize,
            cols: usize,
            scale: f32,
        ) -> Gemma4LinearBackend {
            let weight = self.vec(rows * cols, scale);
            Gemma4LinearBackend::from_dense_f32(rows, cols, weight).unwrap()
        }
    }

    fn attention_weights(
        spec: &AttentionSpec,
        hidden: usize,
        rng: &mut Rng,
    ) -> AttentionWeights {
        let hd = spec.head_dim;
        let q_out = spec.num_q_heads * hd;
        let kv_out = spec.num_kv_heads * hd;
        AttentionWeights {
            q_proj: rng.linear(q_out, hidden, 0.25),
            k_proj: rng.linear(kv_out, hidden, 0.25),
            v_proj: if spec.k_eq_v {
                None
            } else {
                Some(rng.linear(kv_out, hidden, 0.25))
            },
            o_proj: rng.linear(hidden, q_out, 0.25),
            q_norm: rng.norm_vec(hd),
            k_norm: rng.norm_vec(hd),
        }
    }

    fn dense_block(
        spec: &AttentionSpec,
        hidden: usize,
        mlp_inter: usize,
        rng: &mut Rng,
    ) -> DenseBlockWeights {
        DenseBlockWeights {
            input_layernorm: rng.norm_vec(hidden),
            post_attention_layernorm: rng.norm_vec(hidden),
            pre_feedforward_layernorm: rng.norm_vec(hidden),
            post_feedforward_layernorm: rng.norm_vec(hidden),
            layer_scalar: 0.9 + 0.2 * rng.unit(),
            attention: attention_weights(spec, hidden, rng),
            mlp_gate: rng.linear(mlp_inter, hidden, 0.25),
            mlp_up: rng.linear(mlp_inter, hidden, 0.25),
            mlp_down: rng.linear(hidden, mlp_inter, 0.25),
        }
    }

    fn swa_spec(window: Option<usize>) -> AttentionSpec {
        AttentionSpec {
            num_q_heads: 4,
            num_kv_heads: 2,
            head_dim: 8,
            rope_mode: RopeMode::SwaFull,
            rope_theta: 10_000.0,
            partial_rotary_factor: 1.0,
            eps: 1e-6,
            k_eq_v: false,
            sliding_window: window,
        }
    }

    fn global_spec() -> AttentionSpec {
        AttentionSpec {
            num_q_heads: 4,
            num_kv_heads: 2,
            head_dim: 16,
            rope_mode: RopeMode::GlobalProportional,
            rope_theta: 1_000_000.0,
            partial_rotary_factor: 0.25,
            eps: 1e-6,
            k_eq_v: true,
            sliding_window: None,
        }
    }

    fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
        assert_eq!(a.len(), b.len());
        a.iter()
            .zip(b.iter())
            .map(|(x, y)| (x - y).abs())
            .fold(0.0f32, f32::max)
    }

    fn max_seq_diff(a: &[Vec<f32>], b: &[Vec<f32>]) -> f32 {
        assert_eq!(a.len(), b.len());
        a.iter()
            .zip(b.iter())
            .map(|(x, y)| max_abs_diff(x, y))
            .fold(0.0f32, f32::max)
    }

    #[test]
    fn rmsnorm_direct_uses_weight_directly_not_one_plus_w_and_unit_norm() {
        let x = vec![0.5f32, -1.0, 2.0, 0.25, -0.75, 1.5, -0.125, 0.9];
        let w = vec![0.5f32, 1.0, 1.5, 0.25, 2.0, 0.75, 1.25, 0.8];
        let eps = 1e-6;

        let got = rmsnorm_direct(&x, &w, eps);
        let mean_sq = x.iter().map(|v| v * v).sum::<f32>() / x.len() as f32;
        let inv = (mean_sq + eps).powf(-0.5);
        let expected: Vec<f32> = x
            .iter()
            .zip(w.iter())
            .map(|(&v, &wi)| (v * inv) * wi)
            .collect();
        assert!(max_abs_diff(&got, &expected) <= 1e-6);

        // 관습적 1+w 수식과는 명확히 달라야 한다.
        let wrong: Vec<f32> = x
            .iter()
            .zip(w.iter())
            .map(|(&v, &wi)| (v * inv) * (1.0 + wi))
            .collect();
        assert!(max_abs_diff(&got, &wrong) > 1e-2);
        // w=2배이면 출력도 2배(선형 스케일).
        let w2: Vec<f32> = w.iter().map(|&v| v * 2.0).collect();
        let got2 = rmsnorm_direct(&x, &w2, eps);
        let doubled: Vec<f32> = got.iter().map(|&v| v * 2.0).collect();
        assert!(max_abs_diff(&got2, &doubled) <= 1e-6);

        // parameter-free unit RMSNorm: 출력 평균제곱 ≈ 1, 입력 스케일 불변.
        let unit = rmsnorm_unit(&x, eps);
        let rms_sq = unit.iter().map(|v| v * v).sum::<f32>() / unit.len() as f32;
        assert!((rms_sq - 1.0).abs() < 1e-4, "rms_sq={rms_sq}");
        let scaled_x: Vec<f32> = x.iter().map(|&v| v * 3.0).collect();
        let unit_scaled = rmsnorm_unit(&scaled_x, eps);
        assert!(max_abs_diff(&unit, &unit_scaled) < 1e-5);
    }

    #[test]
    fn rope_global_proportional_rotates_only_first_quarter_pairs() {
        let head_dim = 512usize;
        let pos = 7usize;
        let partial = 0.25f32;
        let theta = 1_000_000.0f32;
        let orig: Vec<f32> = (0..head_dim)
            .map(|i| (i as f32 * 0.137).sin() * 2.0 + (i as f32) * 0.001)
            .collect();
        let mut got = orig.clone();
        apply_rope_global_proportional(&mut got, pos, head_dim, partial, theta);

        let half = head_dim / 2;
        let rope_angles = 64usize; // int(0.25 * 512 // 2)
        let mut expected = orig.clone();
        for i in 0..rope_angles {
            let inv_freq = 1.0 / theta.powf((2 * i) as f32 / head_dim as f32);
            let angle = pos as f32 * inv_freq;
            let (sin, cos) = angle.sin_cos();
            let x1 = orig[i];
            let x2 = orig[i + half];
            expected[i] = x1 * cos - x2 * sin;
            expected[i + half] = x2 * cos + x1 * sin;
        }
        assert!(
            max_abs_diff(&got, &expected) <= 1e-5,
            "p-RoPE 회전 차원 불일치"
        );

        // 75% 차원(384개)은 비트 단위 pass-through.
        let mut pass_through_count = 0usize;
        for i in rope_angles..half {
            assert_eq!(got[i], orig[i], "dim {i}가 변했다");
            assert_eq!(got[i + half], orig[i + half], "dim {}가 변했다", i + half);
            pass_through_count += 2;
        }
        assert_eq!(pass_through_count, 384);

        // denominator가 전체 head_dim=512임을 확인: head_dim=128로 계산하면 달라진다.
        let wrong_denom: Vec<f32> = (0..rope_angles)
            .map(|i| {
                let inv = 1.0 / theta.powf((2 * i) as f32 / 128.0f32);
                let angle = pos as f32 * inv;
                let (s, c) = angle.sin_cos();
                orig[i] * c - orig[i + half] * s
            })
            .collect();
        let got_first: Vec<f32> = got[..rope_angles].to_vec();
        assert!(max_abs_diff(&got_first, &wrong_denom) > 1e-3);
        // i=0은 inv_freq=1이므로 정확히 pos=7 라디안 회전이다.
        let (s, c) = 7.0f32.sin_cos();
        assert!((got[0] - (orig[0] * c - orig[half] * s)).abs() <= 1e-5);
    }

    #[test]
    fn rope_swa_full_rotation_preserves_norm_and_pos0_identity() {
        let head_dim = 16usize;
        let theta = 10_000.0f32;
        let x: Vec<f32> = (0..head_dim)
            .map(|i| (i as f32 * 0.31).cos() + 0.2)
            .collect();
        let mut pos0 = x.clone();
        apply_rope_swa(&mut pos0, 0, head_dim, theta);
        assert!(max_abs_diff(&pos0, &x) <= 1e-7);

        let mut rotated = x.clone();
        apply_rope_swa(&mut rotated, 3, head_dim, theta);
        let n0: f32 = x.iter().map(|v| v * v).sum();
        let n1: f32 = rotated.iter().map(|v| v * v).sum();
        assert!((n0 - n1).abs() / n0 < 1e-5);
        assert!(max_abs_diff(&rotated, &x) > 1e-2);
    }

    #[test]
    fn global_k_eq_v_raw_wk_cache_matches_separate_kv_cache() {
        let spec = global_spec();
        let hidden = 24usize;
        let mut rng = Rng::new(0xC0FFEE);
        let weights = attention_weights(&spec, hidden, &mut rng);

        let kv_dim = spec.num_kv_heads * spec.head_dim;
        let mut raw_cache = SingleLayerKvCache::new(KvCacheMode::RawWk, true, kv_dim);
        let mut sep_cache = SingleLayerKvCache::new(KvCacheMode::SeparateKv, true, kv_dim);

        let mut max_diff = 0.0f32;
        for pos in 0..4usize {
            let x = rng.vec(hidden, 1.0);
            let out_raw = attention_step(&spec, &weights, &x, pos, &mut raw_cache);
            let out_sep = attention_step(&spec, &weights, &x, pos, &mut sep_cache);
            max_diff = max_diff.max(max_abs_diff(&out_raw, &out_sep));
        }
        assert!(
            max_diff <= 1e-6,
            "raw Wk 캐시 vs 별도 K/V 캐시 최대 오차 {max_diff}"
        );
        // 저장 구조 확인: RawWk는 raw 벡터 1개만, SeparateKv는 K/V 각각 저장.
        assert_eq!(raw_cache.mode(), KvCacheMode::RawWk);
        assert_eq!(sep_cache.mode(), KvCacheMode::SeparateKv);
        assert_eq!(raw_cache.len(), 4);
        assert_eq!(sep_cache.len(), 4);
        assert!(raw_cache.raw_z_at(3).is_some());
        assert!(raw_cache.k_at(3).is_none());
        assert!(raw_cache.v_at(3).is_none());
        assert!(sep_cache.raw_z_at(3).is_none());
        assert!(sep_cache.k_at(3).is_some());
        assert!(sep_cache.v_at(3).is_some());
        assert_eq!(raw_cache.raw_z_at(0).unwrap().len(), kv_dim);
        assert_eq!(sep_cache.k_at(0).unwrap().len(), kv_dim);
        assert_eq!(sep_cache.v_at(0).unwrap().len(), kv_dim);
    }

    #[test]
    fn attention_uses_scaling_one_with_qk_norm_and_v_unit_norm() {
        // 1 head, hidden=head_dim=4, identity 투영으로 수식을 직접 검증.
        let spec = AttentionSpec {
            num_q_heads: 1,
            num_kv_heads: 1,
            head_dim: 4,
            rope_mode: RopeMode::SwaFull,
            rope_theta: 10_000.0,
            partial_rotary_factor: 1.0,
            eps: 1e-6,
            k_eq_v: false,
            sliding_window: None,
        };
        let identity = || {
            Gemma4LinearBackend::from_dense_f32(
                4,
                4,
                vec![
                    1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0,
                    0.0, 1.0,
                ],
            )
            .unwrap()
        };
        let weights = AttentionWeights {
            q_proj: identity(),
            k_proj: identity(),
            v_proj: Some(identity()),
            o_proj: identity(),
            q_norm: vec![1.0; 4],
            k_norm: vec![1.0; 4],
        };
        let x0 = vec![1.0f32, -0.5, 0.25, 2.0];
        let x1 = vec![-0.75f32, 1.5, 0.5, -1.0];
        let kv_dim = 4;
        let mut cache = SingleLayerKvCache::new(KvCacheMode::SeparateKv, false, kv_dim);
        let _ = attention_step(&spec, &weights, &x0, 0, &mut cache);
        let got = attention_step(&spec, &weights, &x1, 1, &mut cache);

        // 수동 재계산(HF 수식).
        let q0 = {
            let mut v = rmsnorm_direct(&x0, &weights.q_norm, spec.eps);
            apply_rope_swa(&mut v, 0, 4, spec.rope_theta);
            v
        };
        let q1 = {
            let mut v = rmsnorm_direct(&x1, &weights.q_norm, spec.eps);
            apply_rope_swa(&mut v, 1, 4, spec.rope_theta);
            v
        };
        let k1 = {
            let mut v = rmsnorm_direct(&x1, &weights.k_norm, spec.eps);
            apply_rope_swa(&mut v, 1, 4, spec.rope_theta);
            v
        };
        let v0 = rmsnorm_unit(&x0, spec.eps);
        let v1 = rmsnorm_unit(&x1, spec.eps);
        // scaling=1: s_i = q·k.
        let s0 = (0..4).map(|i| q1[i] * q0[i]).sum::<f32>();
        let s1 = (0..4).map(|i| q1[i] * k1[i]).sum::<f32>();
        let m = s0.max(s1);
        let e0 = (s0 - m).exp();
        let e1 = (s1 - m).exp();
        let w0 = e0 / (e0 + e1);
        let w1 = e1 / (e0 + e1);
        let expected: Vec<f32> = (0..4).map(|i| w0 * v0[i] + w1 * v1[i]).collect();
        assert!(max_abs_diff(&got, &expected) <= 1e-5);

        // 1/sqrt(head_dim)를 곱하는 관습과는 결과가 달라야 한다.
        let s0_wrong = s0 * 0.5f32;
        let s1_wrong = s1 * 0.5f32;
        let m_wrong = s0_wrong.max(s1_wrong);
        let ew0 = (s0_wrong - m_wrong).exp();
        let ew1 = (s1_wrong - m_wrong).exp();
        let wrong: Vec<f32> = (0..4)
            .map(|i| {
                (ew0 / (ew0 + ew1)) * v0[i] + (ew1 / (ew0 + ew1)) * v1[i]
            })
            .collect();
        assert!(max_abs_diff(&got, &wrong) > 1e-3);
    }

    fn check_dense_autoregressive_vs_full(spec: &AttentionSpec) {
        let hidden = 24usize;
        let mlp_inter = 32usize;
        let mut rng = Rng::new(0x1234_5678);
        let weights = dense_block(spec, hidden, mlp_inter, &mut rng);
        let xs: Vec<Vec<f32>> = (0..4).map(|_| rng.vec(hidden, 1.0)).collect();

        let kv_dim = spec.num_kv_heads * spec.head_dim;
        let mode = if spec.k_eq_v {
            KvCacheMode::RawWk
        } else {
            KvCacheMode::SeparateKv
        };
        let mut cache = SingleLayerKvCache::new(mode, spec.k_eq_v, kv_dim);
        let mut step_outs = Vec::new();
        for (pos, x) in xs.iter().enumerate() {
            step_outs.push(dense_block_step(spec, &weights, x, pos, &mut cache));
        }
        let full_outs = dense_block_full_sequence(spec, &weights, &xs);
        let diff = max_seq_diff(&step_outs, &full_outs);
        assert!(
            diff <= 1e-5,
            "dense 자기회귀 vs 풀시퀀스 최대 오차 {diff}"
        );
    }

    #[test]
    fn dense_block_swa_autoregressive_matches_full_sequence() {
        check_dense_autoregressive_vs_full(&swa_spec(Some(3)));
        check_dense_autoregressive_vs_full(&swa_spec(None));
    }

    #[test]
    fn dense_block_global_autoregressive_matches_full_sequence() {
        check_dense_autoregressive_vs_full(&global_spec());
    }

    fn moe_block_weights(
        spec: &AttentionSpec,
        hidden: usize,
        dense_inter: usize,
        num_experts: usize,
        moe_inter: usize,
        rng: &mut Rng,
    ) -> MoeBlockWeights {
        let dense = dense_block(spec, hidden, dense_inter, rng);
        let mut experts_gate_up = Vec::with_capacity(num_experts);
        let mut experts_down = Vec::with_capacity(num_experts);
        for _ in 0..num_experts {
            experts_gate_up.push(rng.linear(2 * moe_inter, hidden, 0.2));
            experts_down.push(rng.linear(hidden, moe_inter, 0.2));
        }
        let per_expert_scale = (0..num_experts)
            .map(|_| 0.5 + rng.unit())
            .collect();
        MoeBlockWeights {
            dense,
            post_feedforward_layernorm_1: rng.norm_vec(hidden),
            pre_feedforward_layernorm_2: rng.norm_vec(hidden),
            post_feedforward_layernorm_2: rng.norm_vec(hidden),
            router: RouterWeights {
                scale: rng.norm_vec(hidden),
                proj: rng.linear(num_experts, hidden, 0.3),
                per_expert_scale,
            },
            experts_gate_up,
            experts_down,
        }
    }

    #[test]
    fn moe_router_renormalizes_topk_and_applies_per_expert_scale() {
        let hidden = 12usize;
        let num_experts = 8usize;
        let top_k = 2usize;
        let mut rng = Rng::new(0xABCD);
        let router = RouterWeights {
            scale: rng.norm_vec(hidden),
            proj: rng.linear(num_experts, hidden, 0.3),
            per_expert_scale: (0..num_experts).map(|i| 0.75 + i as f32 * 0.1).collect(),
        };
        let x = rng.vec(hidden, 1.0);
        let out = moe_router(&x, &router, 1e-6, top_k);

        assert_eq!(out.probabilities.len(), num_experts);
        let prob_sum: f32 = out.probabilities.iter().sum();
        assert!((prob_sum - 1.0).abs() <= 1e-5);
        assert_eq!(out.top_indices.len(), top_k);
        assert_eq!(out.top_weights.len(), top_k);
        // top-k는 확률 상위 2개.
        let mut sorted = out.probabilities.clone();
        sorted.sort_by(|a, b| b.partial_cmp(a).unwrap());
        for (k, &idx) in out.top_indices.iter().enumerate() {
            assert!((out.probabilities[idx] - sorted[k]).abs() <= 1e-6);
        }
        // top-k 합 1 재정규화 후 per_expert_scale 곱.
        let top_sum: f32 = out
            .top_indices
            .iter()
            .map(|&i| out.probabilities[i])
            .sum();
        for (k, &idx) in out.top_indices.iter().enumerate() {
            let expected =
                (out.probabilities[idx] / top_sum) * router.per_expert_scale[idx];
            assert!(
                (out.top_weights[k] - expected).abs() <= 1e-6,
                "top weight {k} 불일치"
            );
        }
    }

    #[test]
    fn moe_experts_weighted_sum_matches_manual() {
        let hidden = 12usize;
        let num_experts = 8usize;
        let moe_inter = 10usize;
        let mut rng = Rng::new(0xBEEF);
        let mut gate_up = Vec::new();
        let mut down = Vec::new();
        for _ in 0..num_experts {
            gate_up.push(rng.linear(2 * moe_inter, hidden, 0.2));
            down.push(rng.linear(hidden, moe_inter, 0.2));
        }
        let x = rng.vec(hidden, 1.0);
        let indices = vec![1usize, 6usize];
        let weights = vec![0.7f32, 0.3f32];
        let got = moe_experts_forward(&x, &indices, &weights, &gate_up, &down);
        assert_eq!(got.len(), hidden);

        let mut manual = vec![0.0f32; hidden];
        for (&e, &w) in indices.iter().zip(weights.iter()) {
            let gu = linear_vec(&gate_up[e], &x);
            let (g, u) = gu.split_at(moe_inter);
            let act = geglu_tanh(g, u);
            let d = linear_vec(&down[e], &act);
            for i in 0..hidden {
                manual[i] += w * d[i];
            }
        }
        assert!(max_abs_diff(&got, &manual) <= 1e-6);
    }

    #[test]
    fn moe_block_parallel_dense_and_three_post_norms() {
        let spec = swa_spec(Some(4));
        let hidden = 16usize;
        let dense_inter = 24usize;
        let num_experts = 8usize;
        let top_k = 2usize;
        let moe_inter = 12usize;
        let mut rng = Rng::new(0x7777);
        let weights = moe_block_weights(
            &spec,
            hidden,
            dense_inter,
            num_experts,
            moe_inter,
            &mut rng,
        );
        let x = rng.vec(hidden, 1.0);
        let kv_dim = spec.num_kv_heads * spec.head_dim;
        let mut cache = SingleLayerKvCache::new(KvCacheMode::SeparateKv, false, kv_dim);
        let got = moe_block_step(&spec, &weights, &x, 0, &mut cache, top_k);

        // 수동 1스텝 재계산(어텐션은 같은 단일층 함수를 사용, FFN/MoE 수식 대조).
        let h = rmsnorm_direct(&x, &weights.dense.input_layernorm, spec.eps);
        let mut manual_cache =
            SingleLayerKvCache::new(KvCacheMode::SeparateKv, false, kv_dim);
        let attn = attention_step(
            &spec,
            &weights.dense.attention,
            &h,
            0,
            &mut manual_cache,
        );
        let attn = rmsnorm_direct(
            &attn,
            &weights.dense.post_attention_layernorm,
            spec.eps,
        );
        let hidden_states: Vec<f32> = x.iter().zip(attn.iter()).map(|(&a, &b)| a + b).collect();

        let dense_in = rmsnorm_direct(
            &hidden_states,
            &weights.dense.pre_feedforward_layernorm,
            spec.eps,
        );
        let dense_mlp = dense_mlp_forward(
            &weights.dense.mlp_gate,
            &weights.dense.mlp_up,
            &weights.dense.mlp_down,
            &dense_in,
        );
        let dense_branch = rmsnorm_direct(
            &dense_mlp,
            &weights.post_feedforward_layernorm_1,
            spec.eps,
        );

        let routed = moe_router(&hidden_states, &weights.router, spec.eps, top_k);
        let moe_in = rmsnorm_direct(
            &hidden_states,
            &weights.pre_feedforward_layernorm_2,
            spec.eps,
        );
        let moe_out = moe_experts_forward(
            &moe_in,
            &routed.top_indices,
            &routed.top_weights,
            &weights.experts_gate_up,
            &weights.experts_down,
        );
        let moe_branch = rmsnorm_direct(
            &moe_out,
            &weights.post_feedforward_layernorm_2,
            spec.eps,
        );
        let combined: Vec<f32> = dense_branch
            .iter()
            .zip(moe_branch.iter())
            .map(|(&a, &b)| a + b)
            .collect();
        let combined = rmsnorm_direct(
            &combined,
            &weights.dense.post_feedforward_layernorm,
            spec.eps,
        );
        let expected: Vec<f32> = hidden_states
            .iter()
            .zip(combined.iter())
            .map(|(&a, &b)| (a + b) * weights.dense.layer_scalar)
            .collect();
        assert!(
            max_abs_diff(&got, &expected) <= 1e-5,
            "MoE 블록 수식 불일치: {}",
            max_abs_diff(&got, &expected)
        );

        // 3중 post-norm 각각이 실제로 결과에 영향을 주는지 검증.
        let base = got.clone();
        let mutations: [fn(&mut MoeBlockWeights); 4] = [
            |w: &mut MoeBlockWeights| {
                for v in &mut w.post_feedforward_layernorm_1 {
                    *v *= 2.0;
                }
            },
            |w: &mut MoeBlockWeights| {
                for v in &mut w.pre_feedforward_layernorm_2 {
                    *v *= 2.0;
                }
            },
            |w: &mut MoeBlockWeights| {
                for v in &mut w.post_feedforward_layernorm_2 {
                    *v *= 2.0;
                }
            },
            |w: &mut MoeBlockWeights| {
                for v in &mut w.dense.post_feedforward_layernorm {
                    *v *= 2.0;
                }
            },
        ];
        for mutate in mutations {
            let mut altered = weights.clone();
            mutate(&mut altered);
            let mut c = SingleLayerKvCache::new(KvCacheMode::SeparateKv, false, kv_dim);
            let out = moe_block_step(&spec, &altered, &x, 0, &mut c, top_k);
            assert!(
                max_abs_diff(&base, &out) > 1e-4,
                "post-norm 변경이 출력에 반영되지 않았다"
            );
        }
    }

    #[test]
    fn softcap_and_embed_scale_formulas() {
        let mut logits = vec![-100.0f32, -1.0, 0.0, 1.0, 100.0];
        logit_softcap(&mut logits, LOGIT_SOFTCAP_NOMINAL);
        for (i, &v) in logits.iter().enumerate() {
            let x = [-100.0f32, -1.0, 0.0, 1.0, 100.0][i];
            let expected = 30.0 * (x / 30.0).tanh();
            assert!((v - expected).abs() <= 1e-5);
            assert!(v.abs() <= 30.0);
        }
        assert_eq!(logits[2], 0.0);
        assert!((embed_scale(2816) - 2816f32.sqrt()).abs() <= 1e-6);
        assert!((embed_scale(5376) - 5376f32.sqrt()).abs() <= 1e-6);
        assert!(max_abs_diff(
            &geglu_tanh(&[0.5f32, -1.0], &[2.0f32, 3.0]),
            &[
                gelu_pytorch_tanh(0.5) * 2.0,
                gelu_pytorch_tanh(-1.0) * 3.0
            ]
        ) <= 1e-7);
    }
}
