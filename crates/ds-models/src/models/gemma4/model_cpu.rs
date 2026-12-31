//! Gemma 4 Phase 0-3: 전체 모델 CPU 추론 파이프라인 + KV 캐시/KV Sharing.
//!
//! [`cpu_ref`](super::cpu_ref)의 검증된 단일층(Dense/MoE, SWA/Global k_eq_v,
//! direct RMSNorm, GeGLU, p-RoPE)을 `0..num_hidden_layers` 전체로 조합한다.
//!
//! - 모든 선형 층은 [`Gemma4LinearBackend`]만 사용하므로 추후 FITQ 2.0/GPU
//!   백엔드 전환 시 이 파일은 0줄 수정으로 유지된다.
//! - [`Gemma4KvCache`]는 producer 층 수(`effective_kv_layers()` 합)만큼만
//!   실제 KV 버퍼를 할당하고, E4B/E2B의 KV 공유 소비층은 같은 타입
//!   (SWA/Global)의 마지막 producer 캐시를 읽기 전용으로 재사용한다.
//! - PLE(`hidden_size_per_layer_input > 0`, E4B/E2B)는 Phase 0-3 범위 밖이므로
//!   생성 시 명시적 에러로 거부한다.

use ds_core::{EngineError, Result};

use super::config::Gemma4Config;
use super::cpu_ref::{
    dense_block_step_with_access, embed_scale, logit_softcap, moe_block_step_with_access,
    rmsnorm_direct, AttentionKvAccess, AttentionSpec, AttentionWeights, DenseBlockWeights,
    KvCacheMode, MoeBlockWeights, RopeMode, SingleLayerKvCache,
};
use super::weights::{Gemma4Linear, Gemma4LinearBackend, Gemma4TensorNames};

fn invalid(msg: impl Into<String>) -> EngineError {
    EngineError::InvalidConfig(format!("gemma4 model: {}", msg.into()))
}

/// 층 1개의 어텐션 사양을 `Gemma4Config`에서 파생한다.
pub fn attention_spec_for_layer(cfg: &Gemma4Config, layer: usize) -> Result<AttentionSpec> {
    if layer >= cfg.num_hidden_layers {
        return Err(invalid(format!(
            "layer {layer} >= num_hidden_layers {}",
            cfg.num_hidden_layers
        )));
    }
    let names = Gemma4TensorNames::new(cfg);
    let is_global = cfg.is_global_layer(layer);
    let rope = if is_global {
        &cfg.rope_parameters.full_attention
    } else {
        &cfg.rope_parameters.sliding_attention
    };
    let head_dim = names.layer_head_dim(layer);
    let num_kv_heads = names.layer_kv_heads(layer);
    let rotary_dim = rope.rotary_dim(head_dim);
    if head_dim == 0 || head_dim % 2 != 0 {
        return Err(invalid(format!(
            "layer {layer}: head_dim {head_dim}는 양의 짝수여야 한다"
        )));
    }
    if rotary_dim % 2 != 0 {
        return Err(invalid(format!(
            "layer {layer}: rotary_dim {rotary_dim}가 홀수다"
        )));
    }
    if num_kv_heads == 0
        || cfg.num_attention_heads < num_kv_heads
        || cfg.num_attention_heads % num_kv_heads != 0
    {
        return Err(invalid(format!(
            "layer {layer}: attention head 구성 오류(q={}, kv={num_kv_heads})",
            cfg.num_attention_heads
        )));
    }
    Ok(AttentionSpec {
        num_q_heads: cfg.num_attention_heads,
        num_kv_heads,
        head_dim,
        rope_mode: if is_global {
            RopeMode::GlobalProportional
        } else {
            RopeMode::SwaFull
        },
        rope_theta: rope.rope_theta as f32,
        partial_rotary_factor: if is_global {
            rope.effective_partial_rotary_factor() as f32
        } else {
            1.0
        },
        eps: cfg.rms_norm_eps as f32,
        // Global + attention_k_eq_v 층만 V 투영이 없다(원본 HF/FITQ 규약).
        k_eq_v: is_global && cfg.attention_k_eq_v,
        sliding_window: if is_global {
            None
        } else {
            Some(cfg.sliding_window)
        },
    })
}

/// KV 캐시 1개층의 kv_dim(`kv_heads * head_dim`).
fn kv_dim_of(spec: &AttentionSpec) -> usize {
    spec.num_kv_heads * spec.head_dim
}

// ---------------------------------------------------------------------------
// KV 캐시 (producer 전용 할당 + KV Sharing)
// ---------------------------------------------------------------------------

/// Gemma 4 전체 층 KV 캐시.
///
/// `num_hidden_layers - num_kv_shared_layers`개의 producer 층만
/// [`SingleLayerKvCache`]를 소유하고, 소비층은 같은 타입(SWA/Global)의 마지막
/// producer 캐시를 읽기 전용으로 공유한다.
#[derive(Debug, Clone)]
pub struct Gemma4KvCache {
    layers: Vec<Option<SingleLayerKvCache>>,
    producer_of: Vec<Option<usize>>,
    pos: usize,
}

impl Gemma4KvCache {
    pub fn new(cfg: &Gemma4Config) -> Result<Self> {
        let n = cfg.num_hidden_layers;
        let producer_count = n.saturating_sub(cfg.num_kv_shared_layers);
        let mut layers = Vec::with_capacity(n);
        let mut producer_of = vec![None; n];
        for layer in 0..n {
            if layer < producer_count {
                let spec = attention_spec_for_layer(cfg, layer)?;
                let mode = if spec.k_eq_v {
                    KvCacheMode::RawWk
                } else {
                    KvCacheMode::SeparateKv
                };
                layers.push(Some(SingleLayerKvCache::new(
                    mode,
                    spec.k_eq_v,
                    kv_dim_of(&spec),
                )));
            } else {
                let is_global = cfg.is_global_layer(layer);
                let producer = (0..producer_count)
                    .rev()
                    .find(|&p| cfg.is_global_layer(p) == is_global)
                    .ok_or_else(|| {
                        invalid(format!(
                            "kv cache: 소비층 {layer}의 같은 타입({}) producer가 없다",
                            if is_global { "global" } else { "swa" }
                        ))
                    })?;
                producer_of[layer] = Some(producer);
                layers.push(None);
            }
        }
        Ok(Self {
            layers,
            producer_of,
            pos: 0,
        })
    }

    /// 실제로 KV 버퍼가 할당된 층 수(producer 수).
    pub fn allocated_layers(&self) -> usize {
        self.layers.iter().filter(|c| c.is_some()).count()
    }

    /// 다음 토큰의 위치(= 지금까지 처리한 토큰 수).
    pub fn pos(&self) -> usize {
        self.pos
    }

    /// 소비층이 공유하는 producer 층 인덱스(producer/일반 층이면 `None`).
    pub fn producer_of(&self, layer: usize) -> Option<usize> {
        self.producer_of
            .get(layer)
            .copied()
            .flatten()
    }

    /// 해당 층의 캐시에 저장된 토큰 수(소비층/범위 밖이면 `None`).
    pub fn cached_tokens(&self, layer: usize) -> Option<usize> {
        self.layers
            .get(layer)
            .and_then(|c| c.as_ref())
            .map(|c| c.len())
    }

    /// 모든 producer 캐시와 위치를 초기화한다.
    pub fn reset(&mut self) {
        for cache in self.layers.iter_mut().flatten() {
            cache.clear();
        }
        self.pos = 0;
    }
}

// ---------------------------------------------------------------------------
// 전체 모델
// ---------------------------------------------------------------------------

/// 층 1개의 가중치(Dense 또는 26B-A4B 병렬 Dense+MoE).
#[derive(Debug, Clone)]
pub enum Gemma4LayerWeights {
    Dense(DenseBlockWeights),
    Moe(MoeBlockWeights),
}

impl Gemma4LayerWeights {
    pub fn attention(&self) -> &AttentionWeights {
        match self {
            Self::Dense(w) => &w.attention,
            Self::Moe(w) => &w.dense.attention,
        }
    }
}

/// Gemma 4 전체 모델 CPU 순전파.
#[derive(Debug, Clone)]
pub struct Gemma4CpuModel {
    pub config: Gemma4Config,
    pub embed_tokens: Gemma4LinearBackend,
    pub final_norm: Vec<f32>,
    /// `None`이면 `embed_tokens`와 tied 공유.
    pub lm_head: Option<Gemma4LinearBackend>,
    pub layers: Vec<Gemma4LayerWeights>,
    specs: Vec<AttentionSpec>,
    top_k: usize,
}

impl Gemma4CpuModel {
    pub fn new(
        config: Gemma4Config,
        embed_tokens: Gemma4LinearBackend,
        final_norm: Vec<f32>,
        lm_head: Option<Gemma4LinearBackend>,
        layers: Vec<Gemma4LayerWeights>,
    ) -> Result<Self> {
        if config.hidden_size_per_layer_input > 0 {
            return Err(EngineError::NotImplemented(
                "gemma4 PLE(hidden_size_per_layer_input>0) CPU 추론은 Phase 0-4 후속 범위",
            ));
        }
        let h = config.hidden_size;
        if embed_tokens.in_features() != h || embed_tokens.out_features() != config.vocab_size {
            return Err(invalid(format!(
                "embed_tokens shape [{}, {}] != [{}, {}]",
                embed_tokens.out_features(),
                embed_tokens.in_features(),
                config.vocab_size,
                h
            )));
        }
        if final_norm.len() != h {
            return Err(invalid(format!(
                "final_norm 길이 {} != hidden_size {h}",
                final_norm.len()
            )));
        }
        match &lm_head {
            Some(head) => {
                if head.in_features() != h || head.out_features() != config.vocab_size {
                    return Err(invalid(format!(
                        "lm_head shape [{}, {}] != [{}, {h}]",
                        head.out_features(),
                        head.in_features(),
                        config.vocab_size
                    )));
                }
            }
            None => {
                if !config.tie_word_embeddings {
                    return Err(invalid(
                        "lm_head가 없는데 tie_word_embeddings=false이다",
                    ));
                }
            }
        }
        if layers.len() != config.num_hidden_layers {
            return Err(invalid(format!(
                "layers {} != num_hidden_layers {}",
                layers.len(),
                config.num_hidden_layers
            )));
        }
        let top_k = config.top_k_experts.unwrap_or(0);
        let mut specs = Vec::with_capacity(layers.len());
        for (layer, weights) in layers.iter().enumerate() {
            let spec = attention_spec_for_layer(&config, layer)?;
            specs.push(spec);
            match (weights, config.enable_moe_block) {
                (Gemma4LayerWeights::Dense(_), false) => {}
                (Gemma4LayerWeights::Moe(m), true) => {
                    let num_experts = config.num_experts.unwrap_or(0);
                    let moe_inter = config.moe_intermediate_size.unwrap_or(0);
                    if m.experts_gate_up.len() != num_experts
                        || m.experts_down.len() != num_experts
                    {
                        return Err(invalid(format!(
                            "layer {layer}: 전문가 수 {}/{} != num_experts {num_experts}",
                            m.experts_gate_up.len(),
                            m.experts_down.len()
                        )));
                    }
                    for (e, (gate_up, down)) in m
                        .experts_gate_up
                        .iter()
                        .zip(m.experts_down.iter())
                        .enumerate()
                    {
                        if gate_up.in_features() != h
                            || gate_up.out_features() != 2 * moe_inter
                            || down.in_features() != moe_inter
                            || down.out_features() != h
                        {
                            return Err(invalid(format!(
                                "layer {layer} expert {e}: gate_up/down 차원 불일치"
                            )));
                        }
                    }
                    if m.router.proj.in_features() != h
                        || m.router.proj.out_features() != num_experts
                        || m.router.scale.len() != h
                        || m.router.per_expert_scale.len() != num_experts
                    {
                        return Err(invalid(format!("layer {layer}: router 차원 불일치")));
                    }
                    if top_k == 0 || top_k > num_experts {
                        return Err(invalid(format!(
                            "layer {layer}: top_k {top_k}가 num_experts {num_experts} 범위 밖"
                        )));
                    }
                }
                (Gemma4LayerWeights::Dense(_), true) => {
                    return Err(invalid(format!(
                        "layer {layer}: enable_moe_block=true인데 Dense 층 가중치다"
                    )));
                }
                (Gemma4LayerWeights::Moe(_), false) => {
                    return Err(invalid(format!(
                        "layer {layer}: enable_moe_block=false인데 MoE 층 가중치다"
                    )));
                }
            }
        }
        Ok(Self {
            config,
            embed_tokens,
            final_norm,
            lm_head,
            layers,
            specs,
            top_k,
        })
    }

    /// `token`의 임베딩 행 × `sqrt(hidden_size)`.
    fn embed_lookup(&self, token: u32) -> Result<Vec<f32>> {
        let idx = token as usize;
        if idx >= self.config.vocab_size {
            return Err(invalid(format!(
                "token {idx} >= vocab_size {}",
                self.config.vocab_size
            )));
        }
        let mut v = vec![0.0f32; self.config.hidden_size];
        self.embed_tokens.row_f32(idx, &mut v);
        let scale = embed_scale(self.config.hidden_size);
        for x in &mut v {
            *x *= scale;
        }
        Ok(v)
    }

    /// 토큰 1개를 캐시에 이어 처리한다.
    ///
    /// `compute_logits=false`면 마지막 토큰이 아니라면 `final_norm` + `lm_head`
    /// (262K×H) + `softcap`을 생략한다. 프리필 앞선 토큰에서 로짓 계산을 없애는
    /// 핵심 경로다.
    fn forward_one(
        &self,
        cache: &mut Gemma4KvCache,
        token: u32,
        compute_logits: bool,
    ) -> Result<Option<Vec<f32>>> {
        if cache.layers.len() != self.layers.len() {
            return Err(invalid(format!(
                "캐시 층 수 {} != 모델 층 수 {}",
                cache.layers.len(),
                self.layers.len()
            )));
        }
        let pos = cache.pos();
        if pos >= self.config.max_position_embeddings {
            return Err(invalid(format!(
                "위치 {pos} >= max_position_embeddings {}",
                self.config.max_position_embeddings
            )));
        }
        let mut x = self.embed_lookup(token)?;
        for layer in 0..self.layers.len() {
            let spec = &self.specs[layer];
            let out = match cache.producer_of(layer) {
                None => {
                    let kv = cache.layers[layer].as_mut().ok_or_else(|| {
                        invalid(format!("layer {layer}: producer KV 캐시가 없다"))
                    })?;
                    let access = AttentionKvAccess::Own(kv);
                    self.layer_step(layer, spec, &x, pos, access)
                }
                Some(producer) => {
                    let kv = cache.layers[producer].as_ref().ok_or_else(|| {
                        invalid(format!(
                            "layer {layer}: 공유 producer {producer} KV 캐시가 없다"
                        ))
                    })?;
                    let k_norm = self.layers[producer].attention().k_norm.as_slice();
                    let access = AttentionKvAccess::Shared { cache: kv, k_norm };
                    self.layer_step(layer, spec, &x, pos, access)
                }
            };
            x = out;
        }
        cache.pos += 1;
        if !compute_logits {
            return Ok(None);
        }

        let normed = rmsnorm_direct(&x, &self.final_norm, self.config.rms_norm_eps as f32);
        let head = match &self.lm_head {
            Some(head) => head,
            None => &self.embed_tokens,
        };
        let mut logits = vec![0.0f32; self.config.vocab_size];
        head.matvec_f32(&normed, &mut logits);
        if let Some(cap) = self.config.final_logit_softcapping {
            logit_softcap(&mut logits, cap as f32);
        }
        Ok(Some(logits))
    }

    fn layer_step(
        &self,
        layer: usize,
        spec: &AttentionSpec,
        x: &[f32],
        pos: usize,
        access: AttentionKvAccess<'_>,
    ) -> Vec<f32> {
        match &self.layers[layer] {
            Gemma4LayerWeights::Dense(w) => {
                dense_block_step_with_access(spec, w, x, pos, access)
            }
            Gemma4LayerWeights::Moe(w) => {
                moe_block_step_with_access(spec, w, x, pos, access, self.top_k)
            }
        }
    }

    /// 프롬프트 토큰들을 순서대로 캐시에 넣고 마지막 토큰의 로짓을 반환한다.
    ///
    /// 앞의 `N-1` 토큰은 `compute_logits=false`로 처리해 `final_norm`/`lm_head`/
    /// `softcap`을 생략하고 마지막 토큰에서만 로짓을 계산한다.
    pub fn prefill_tokens(
        &self,
        cache: &mut Gemma4KvCache,
        tokens: &[u32],
    ) -> Result<Vec<f32>> {
        if tokens.is_empty() {
            return Err(invalid("prefill_tokens: 빈 토큰 시퀀스"));
        }
        let (last, prefix) = tokens.split_last().expect("비어 있지 않음");
        for &token in prefix {
            self.forward_one(cache, token, false)?;
        }
        self.forward_one(cache, *last, true)?
            .ok_or_else(|| invalid("prefill_tokens: 마지막 토큰 로짓 누락"))
    }

    /// 토큰 1개를 캐시에 이어 처리하고 로짓을 반환한다.
    pub fn decode_token(&self, cache: &mut Gemma4KvCache, token: u32) -> Result<Vec<f32>> {
        self.forward_one(cache, token, true)?
            .ok_or_else(|| invalid("decode_token: 로짓 누락"))
    }

    /// 그리디 디코딩(샘플링 0). `eos_ids`에 속한 토큰을 생성하면 그 토큰을
    /// 결과에 포함하고 즉시 중단한다. 반환값은 새로 생성된 토큰 목록이다.
    pub fn generate_greedy(
        &self,
        cache: &mut Gemma4KvCache,
        prompt: &[u32],
        max_new_tokens: usize,
        eos_ids: &[u32],
    ) -> Result<Vec<u32>> {
        let mut logits = self.prefill_tokens(cache, prompt)?;
        let mut out = Vec::new();
        for _ in 0..max_new_tokens {
            let next = argmax(&logits)?;
            out.push(next);
            if eos_ids.contains(&next) {
                break;
            }
            logits = self.decode_token(cache, next)?;
        }
        Ok(out)
    }
}

fn argmax(logits: &[f32]) -> Result<u32> {
    if logits.is_empty() {
        return Err(invalid("argmax: 빈 로짓"));
    }
    let mut best = 0usize;
    for (i, &v) in logits.iter().enumerate() {
        if v > logits[best] {
            best = i;
        }
    }
    Ok(best as u32)
}

#[cfg(test)]
pub(crate) mod test_support {
    use super::*;
    use std::collections::BTreeMap;
    use std::path::Path;
    use std::time::{SystemTime, UNIX_EPOCH};

    use super::super::cpu_ref::RouterWeights;
    use super::super::weights::TensorFormat;

    pub struct Rng(u64);

    impl Rng {
        pub fn new(seed: u64) -> Self {
            Self(seed)
        }

        fn next_u32(&mut self) -> u32 {
            self.0 = self
                .0
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            (self.0 >> 32) as u32
        }

        pub fn unit(&mut self) -> f32 {
            (self.next_u32() as f32) / (u32::MAX as f32)
        }

        pub fn symmetric(&mut self, scale: f32) -> f32 {
            (self.unit() * 2.0 - 1.0) * scale
        }

        pub fn vec(&mut self, n: usize, scale: f32) -> Vec<f32> {
            (0..n).map(|_| self.symmetric(scale)).collect()
        }

        pub fn norm_vec(&mut self, n: usize) -> Vec<f32> {
            (0..n).map(|_| 0.5 + self.unit()).collect()
        }

        pub fn linear(&mut self, rows: usize, cols: usize, scale: f32) -> Gemma4LinearBackend {
            let weight = self.vec(rows * cols, scale);
            Gemma4LinearBackend::from_dense_f32(rows, cols, weight).unwrap()
        }
    }

    #[derive(Clone, Copy)]
    pub enum SynthKind {
        /// 4층 Dense(SWA 2 + Global k_eq_v 2).
        Dense4,
        /// 2층 Dense(FITQ 로더 대조용).
        Dense2,
        /// 2층 26B-A4B형 MoE(SWA + Global, 8E top-2, 병렬 Dense+MoE).
        Moe2,
        /// 4층 KV-sharing(producer 2 + 소비 2, double-wide MLP).
        KvShare4,
    }

    pub fn synthetic_config_json(kind: SynthKind) -> String {
        let (
            layers,
            layer_types,
            intermediate,
            enable_moe,
            num_experts,
            top_k,
            moe_inter,
            shared,
            double_wide,
            k_eq_v,
        ) = match kind {
            SynthKind::Dense4 => (
                4,
                vec!["sliding_attention", "full_attention", "sliding_attention", "full_attention"],
                24,
                false,
                None,
                None,
                None,
                0,
                false,
                true,
            ),
            SynthKind::Dense2 => (
                2,
                vec!["sliding_attention", "full_attention"],
                24,
                false,
                None,
                None,
                None,
                0,
                false,
                true,
            ),
            SynthKind::Moe2 => (
                2,
                vec!["sliding_attention", "full_attention"],
                24,
                true,
                Some(8),
                Some(2),
                Some(8),
                0,
                false,
                true,
            ),
            SynthKind::KvShare4 => (
                4,
                vec!["sliding_attention", "full_attention", "sliding_attention", "full_attention"],
                24,
                false,
                None,
                None,
                None,
                2,
                true,
                false,
            ),
        };
        let num_experts_json = match num_experts {
            Some(n) => n.to_string(),
            None => "null".to_string(),
        };
        let top_k_json = match top_k {
            Some(n) => n.to_string(),
            None => "null".to_string(),
        };
        let moe_inter_json = match moe_inter {
            Some(n) => n.to_string(),
            None => "null".to_string(),
        };
        let layer_types_json = serde_json::to_string(&layer_types).unwrap();
        format!(
            concat!(
                "{{\"model_type\":\"gemma4\",\"text_config\":{{",
                "\"model_type\":\"gemma4_text\",",
                "\"hidden_size\":16,\"intermediate_size\":{intermediate},",
                "\"max_position_embeddings\":64,\"num_hidden_layers\":{layers},",
                "\"layer_types\":{layer_types_json},",
                "\"head_dim\":4,\"global_head_dim\":8,",
                "\"num_attention_heads\":2,\"num_key_value_heads\":1,",
                "\"num_global_key_value_heads\":1,\"attention_k_eq_v\":{k_eq_v},",
                "\"sliding_window\":4,",
                "\"rope_parameters\":{{",
                "\"sliding_attention\":{{\"rope_type\":\"default\",\"rope_theta\":10000.0}},",
                "\"full_attention\":{{\"rope_type\":\"proportional\",\"rope_theta\":1000000.0,\"partial_rotary_factor\":0.25}}",
                "}},",
                "\"rms_norm_eps\":1e-6,\"final_logit_softcapping\":30.0,",
                "\"vocab_size\":32,\"tie_word_embeddings\":true,",
                "\"enable_moe_block\":{enable_moe},",
                "\"num_experts\":{num_experts_json},\"top_k_experts\":{top_k_json},",
                "\"moe_intermediate_size\":{moe_inter_json},",
                "\"hidden_size_per_layer_input\":0,\"num_kv_shared_layers\":{shared},",
                "\"use_double_wide_mlp\":{double_wide}",
                "}}}}"
            ),
            intermediate = intermediate,
            layers = layers,
            layer_types_json = layer_types_json,
            k_eq_v = if k_eq_v { "true" } else { "false" },
            enable_moe = if enable_moe { "true" } else { "false" },
            num_experts_json = num_experts_json,
            top_k_json = top_k_json,
            moe_inter_json = moe_inter_json,
            shared = shared,
            double_wide = if double_wide { "true" } else { "false" },
        )
    }

    pub fn synthetic_config(kind: SynthKind) -> Gemma4Config {
        Gemma4Config::from_json_str(&synthetic_config_json(kind)).unwrap()
    }

    fn synthetic_attention(
        cfg: &Gemma4Config,
        layer: usize,
        rng: &mut Rng,
    ) -> AttentionWeights {
        let names = Gemma4TensorNames::new(cfg);
        let h = cfg.hidden_size;
        let hd = names.layer_head_dim(layer);
        let kv_heads = names.layer_kv_heads(layer);
        let q_dim = cfg.num_attention_heads * hd;
        let kv_dim = kv_heads * hd;
        let q_proj = rng.linear(q_dim, h, 0.2);
        let q_norm = rng.norm_vec(hd);
        let o_proj = rng.linear(h, q_dim, 0.2);
        if names.is_kv_shared_consumer(layer) {
            // 소비층: k/v/k_norm은 공유 경로에서 사용되지 않는다(더미).
            AttentionWeights {
                q_proj,
                k_proj: Gemma4LinearBackend::from_dense_f32(1, 1, vec![0.0]).unwrap(),
                v_proj: None,
                o_proj,
                q_norm,
                k_norm: Vec::new(),
            }
        } else {
            let k_proj = rng.linear(kv_dim, h, 0.2);
            let k_norm = rng.norm_vec(hd);
            let v_proj = names
                .layer_has_v_proj(layer)
                .then(|| rng.linear(kv_dim, h, 0.2));
            AttentionWeights {
                q_proj,
                k_proj,
                v_proj,
                o_proj,
                q_norm,
                k_norm,
            }
        }
    }

    fn synthetic_dense_block(
        cfg: &Gemma4Config,
        layer: usize,
        rng: &mut Rng,
    ) -> DenseBlockWeights {
        let names = Gemma4TensorNames::new(cfg);
        let h = cfg.hidden_size;
        let inter = names.layer_mlp_intermediate(layer);
        DenseBlockWeights {
            input_layernorm: rng.norm_vec(h),
            post_attention_layernorm: rng.norm_vec(h),
            pre_feedforward_layernorm: rng.norm_vec(h),
            post_feedforward_layernorm: rng.norm_vec(h),
            layer_scalar: 0.8 + 0.4 * rng.unit(),
            attention: synthetic_attention(cfg, layer, rng),
            mlp_gate: rng.linear(inter, h, 0.2),
            mlp_up: rng.linear(inter, h, 0.2),
            mlp_down: rng.linear(h, inter, 0.2),
        }
    }

    /// 합성 모델(Dense/MoE/KV-sharing)을 DenseF32 가중치로 직접 구성한다.
    pub fn synthetic_model(cfg: &Gemma4Config, seed: u64) -> Gemma4CpuModel {
        let mut rng = Rng::new(seed);
        let h = cfg.hidden_size;
        let embed_tokens = rng.linear(cfg.vocab_size, h, 0.2);
        let final_norm = rng.norm_vec(h);
        let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
        for layer in 0..cfg.num_hidden_layers {
            let dense = synthetic_dense_block(cfg, layer, &mut rng);
            if cfg.enable_moe_block {
                let num_experts = cfg.num_experts.unwrap();
                let moe_inter = cfg.moe_intermediate_size.unwrap();
                let router = RouterWeights {
                    scale: rng.norm_vec(h),
                    proj: rng.linear(num_experts, h, 0.2),
                    per_expert_scale: rng.norm_vec(num_experts),
                };
                let mut experts_gate_up = Vec::with_capacity(num_experts);
                let mut experts_down = Vec::with_capacity(num_experts);
                for _ in 0..num_experts {
                    experts_gate_up.push(rng.linear(2 * moe_inter, h, 0.2));
                    experts_down.push(rng.linear(h, moe_inter, 0.2));
                }
                layers.push(Gemma4LayerWeights::Moe(MoeBlockWeights {
                    dense,
                    post_feedforward_layernorm_1: rng.norm_vec(h),
                    pre_feedforward_layernorm_2: rng.norm_vec(h),
                    post_feedforward_layernorm_2: rng.norm_vec(h),
                    router,
                    experts_gate_up,
                    experts_down,
                }));
            } else {
                layers.push(Gemma4LayerWeights::Dense(dense));
            }
        }
        Gemma4CpuModel::new(cfg.clone(), embed_tokens, final_norm, None, layers).unwrap()
    }

    fn dense_backend_weight(backend: &Gemma4LinearBackend) -> Vec<f32> {
        match backend {
            Gemma4LinearBackend::DenseF32(d) => d.weight().to_vec(),
            _ => panic!("합성 모델 테스트는 DenseF32만 지원"),
        }
    }

    /// 합성 모델의 가중치를 FITQ 1.0 텐서 이름→(shape, 값) 맵으로 추출한다.
    ///
    /// KV 공유 소비층의 무시 대상 텐서(`k_proj`/`k_norm`/`v_proj`)는
    /// `fill_ignored_consumer_kv=true`일 때 파일에 존재하는 것으로 가장해
    /// 7.0 상수 더미를 채운다(로더 스킵 검증용).
    pub fn model_tensors(
        model: &Gemma4CpuModel,
        fill_ignored_consumer_kv: bool,
    ) -> BTreeMap<String, (Vec<usize>, Vec<f32>)> {
        let cfg = &model.config;
        let names = Gemma4TensorNames::new(cfg);
        let expected = names.expected_tensors(TensorFormat::Fitq1);
        let mut values: BTreeMap<String, Vec<f32>> = BTreeMap::new();
        values.insert(names.embedding(), dense_backend_weight(&model.embed_tokens));
        values.insert(names.final_norm(), model.final_norm.clone());
        let head = match &model.lm_head {
            Some(head) => dense_backend_weight(head),
            None => dense_backend_weight(&model.embed_tokens),
        };
        values.insert(names.lm_head(), head);

        for layer in 0..cfg.num_hidden_layers {
            let prefix = format!("model.language_model.layers.{layer}.");
            let consumer = names.is_kv_shared_consumer(layer);
            let attn = model.layers[layer].attention();
            values.insert(
                format!("{prefix}self_attn.q_proj.weight"),
                dense_backend_weight(&attn.q_proj),
            );
            values.insert(
                format!("{prefix}self_attn.q_norm.weight"),
                attn.q_norm.clone(),
            );
            values.insert(
                format!("{prefix}self_attn.o_proj.weight"),
                dense_backend_weight(&attn.o_proj),
            );
            if !consumer {
                values.insert(
                    format!("{prefix}self_attn.k_proj.weight"),
                    dense_backend_weight(&attn.k_proj),
                );
                values.insert(
                    format!("{prefix}self_attn.k_norm.weight"),
                    attn.k_norm.clone(),
                );
                if let Some(v) = &attn.v_proj {
                    values.insert(
                        format!("{prefix}self_attn.v_proj.weight"),
                        dense_backend_weight(v),
                    );
                }
            } else if fill_ignored_consumer_kv {
                for suffix in [
                    "self_attn.k_proj.weight",
                    "self_attn.k_norm.weight",
                    "self_attn.v_proj.weight",
                ] {
                    let name = format!("{prefix}{suffix}");
                    if let Some(shape) = expected.get(&name) {
                        let numel: usize = shape.iter().product();
                        values.insert(name, vec![7.0f32; numel]);
                    }
                }
            }

            let dense = match &model.layers[layer] {
                Gemma4LayerWeights::Dense(w) => w,
                Gemma4LayerWeights::Moe(w) => &w.dense,
            };
            values.insert(
                format!("{prefix}input_layernorm.weight"),
                dense.input_layernorm.clone(),
            );
            values.insert(
                format!("{prefix}post_attention_layernorm.weight"),
                dense.post_attention_layernorm.clone(),
            );
            values.insert(
                format!("{prefix}pre_feedforward_layernorm.weight"),
                dense.pre_feedforward_layernorm.clone(),
            );
            values.insert(
                format!("{prefix}post_feedforward_layernorm.weight"),
                dense.post_feedforward_layernorm.clone(),
            );
            values.insert(format!("{prefix}layer_scalar"), vec![dense.layer_scalar]);
            values.insert(
                format!("{prefix}mlp.gate_proj.weight"),
                dense_backend_weight(&dense.mlp_gate),
            );
            values.insert(
                format!("{prefix}mlp.up_proj.weight"),
                dense_backend_weight(&dense.mlp_up),
            );
            values.insert(
                format!("{prefix}mlp.down_proj.weight"),
                dense_backend_weight(&dense.mlp_down),
            );

            if let Gemma4LayerWeights::Moe(m) = &model.layers[layer] {
                values.insert(
                    format!("{prefix}pre_feedforward_layernorm_2.weight"),
                    m.pre_feedforward_layernorm_2.clone(),
                );
                values.insert(
                    format!("{prefix}post_feedforward_layernorm_1.weight"),
                    m.post_feedforward_layernorm_1.clone(),
                );
                values.insert(
                    format!("{prefix}post_feedforward_layernorm_2.weight"),
                    m.post_feedforward_layernorm_2.clone(),
                );
                values.insert(
                    format!("{prefix}router.scale"),
                    m.router.scale.clone(),
                );
                values.insert(
                    format!("{prefix}router.proj.weight"),
                    dense_backend_weight(&m.router.proj),
                );
                values.insert(
                    format!("{prefix}router.per_expert_scale"),
                    m.router.per_expert_scale.clone(),
                );
                for (e, (gate_up, down)) in m
                    .experts_gate_up
                    .iter()
                    .zip(m.experts_down.iter())
                    .enumerate()
                {
                    values.insert(
                        format!("{prefix}experts.{e}.gate_up"),
                        dense_backend_weight(gate_up),
                    );
                    values.insert(
                        format!("{prefix}experts.{e}.down"),
                        dense_backend_weight(down),
                    );
                }
            }
        }

        let mut out = BTreeMap::new();
        for (name, shape) in &expected {
            match values.remove(name) {
                Some(vals) => {
                    let numel: usize = shape.iter().product();
                    assert_eq!(vals.len(), numel, "텐서 {name} 값 개수 불일치");
                    out.insert(name.clone(), (shape.clone(), vals));
                }
                None => {
                    // KV 공유 소비층 무시 대상만 파일에 없을 수 있다.
                    let consumer_skip = (0..cfg.num_hidden_layers).any(|layer| {
                        if !names.is_kv_shared_consumer(layer) {
                            return false;
                        }
                        let prefix = format!("model.language_model.layers.{layer}.");
                        name == &format!("{prefix}self_attn.k_proj.weight")
                            || name == &format!("{prefix}self_attn.k_norm.weight")
                            || name == &format!("{prefix}self_attn.v_proj.weight")
                    });
                    assert!(consumer_skip, "직렬화 누락 텐서: {name}");
                }
            }
        }
        assert!(values.is_empty(), "기대하지 않은 텐서: {:?}", values.keys().collect::<Vec<_>>());
        out
    }

    /// 합성 FITQ 1.0 파일(exact F32)로 기록한다.
    pub fn write_fitq_file(
        tensors: &BTreeMap<String, (Vec<usize>, Vec<f32>)>,
        path: &Path,
    ) {
        let mut payload = Vec::new();
        let mut tensor_obj = serde_json::Map::new();
        for (name, (shape, vals)) in tensors {
            let offset = payload.len();
            for v in vals {
                payload.extend_from_slice(&v.to_le_bytes());
            }
            let nbytes = payload.len() - offset;
            tensor_obj.insert(
                name.clone(),
                serde_json::json!({
                    "kind": "exact",
                    "dtype": "F32",
                    "layer": -1,
                    "role": "test",
                    "shape": shape,
                    "parts": { "data": [offset, nbytes] }
                }),
            );
        }
        let header_json = serde_json::json!({
            "format": "FITQ",
            "version": 1,
            "meta": {
                "snapshot": "1.0",
                "weights_sha256": "0".repeat(64),
                "model": { "model_type": "gemma4" }
            },
            "tensors": tensor_obj
        })
        .to_string();
        let mut header = header_json.into_bytes();
        while (16 + header.len()) % 64 != 0 {
            header.push(b' ');
        }
        let mut bytes = Vec::with_capacity(16 + header.len() + payload.len());
        bytes.extend_from_slice(b"FITQ");
        bytes.extend_from_slice(&1u32.to_le_bytes());
        bytes.extend_from_slice(&(header.len() as u64).to_le_bytes());
        bytes.extend_from_slice(&header);
        bytes.extend_from_slice(&payload);
        std::fs::write(path, bytes).expect("합성 FITQ 파일 쓰기");
    }

    pub fn temp_path(tag: &str, ext: &str) -> std::path::PathBuf {
        let ns = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        std::env::temp_dir().join(format!(
            "gemma4_p03_{}_{}_{tag}.{}",
            std::process::id(),
            ns,
            ext
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::test_support::*;
    use super::*;

    fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
        assert_eq!(a.len(), b.len());
        a.iter()
            .zip(b.iter())
            .map(|(x, y)| (x - y).abs())
            .fold(0.0f32, f32::max)
    }

    #[test]
    fn dense4_prefill_matches_sequential_decode_and_reset_bitwise_identical() {
        let cfg = synthetic_config(SynthKind::Dense4);
        let model = synthetic_model(&cfg, 0xD3E5E4);
        let tokens = [3u32, 7, 1, 15, 9];

        let mut cache = Gemma4KvCache::new(&cfg).unwrap();
        assert_eq!(cache.allocated_layers(), 4);
        let prefill_logits = model.prefill_tokens(&mut cache, &tokens).unwrap();
        assert_eq!(cache.pos(), tokens.len());

        let mut seq_cache = Gemma4KvCache::new(&cfg).unwrap();
        let mut seq_logits = Vec::new();
        for &t in &tokens {
            seq_logits = model.decode_token(&mut seq_cache, t).unwrap();
        }
        let diff = max_abs_diff(&prefill_logits, &seq_logits);
        assert!(diff <= 1e-5, "prefill vs decode 최대 오차 {diff}");
        assert_eq!(prefill_logits.len(), cfg.vocab_size);
        assert!(prefill_logits.iter().all(|v| v.is_finite()));

        cache.reset();
        assert_eq!(cache.pos(), 0);
        for layer in 0..cfg.num_hidden_layers {
            assert_eq!(cache.cached_tokens(layer), Some(0));
        }
        let rerun = model.prefill_tokens(&mut cache, &tokens).unwrap();
        assert_eq!(prefill_logits, rerun, "reset 후 재실행은 비트 동일해야 한다");
    }

    #[test]
    fn moe2_prefill_matches_decode_and_generate_greedy_stops_on_eos() {
        let cfg = synthetic_config(SynthKind::Moe2);
        assert!(cfg.is_moe());
        let model = synthetic_model(&cfg, 0x260B);
        let prompt = [1u32, 12, 5, 27];

        let mut cache = Gemma4KvCache::new(&cfg).unwrap();
        let prefill_logits = model.prefill_tokens(&mut cache, &prompt).unwrap();
        let mut seq_cache = Gemma4KvCache::new(&cfg).unwrap();
        let mut seq_logits = Vec::new();
        for &t in &prompt {
            seq_logits = model.decode_token(&mut seq_cache, t).unwrap();
        }
        let diff = max_abs_diff(&prefill_logits, &seq_logits);
        assert!(diff <= 1e-5, "MoE prefill vs decode 최대 오차 {diff}");

        // EOS 첫 토큰: 첫 그리디 토큰을 EOS로 지정하면 길이 1로 즉시 중단.
        let first = argmax(&prefill_logits).unwrap();
        let mut cache_eos = Gemma4KvCache::new(&cfg).unwrap();
        let stopped = model
            .generate_greedy(&mut cache_eos, &prompt, 5, &[first])
            .unwrap();
        assert_eq!(stopped, vec![first]);

        // EOS 없이 max_new_tokens=3: 수동 그리디 체인과 일치.
        let mut cache_gen = Gemma4KvCache::new(&cfg).unwrap();
        let generated = model
            .generate_greedy(&mut cache_gen, &prompt, 3, &[])
            .unwrap();
        let mut ref_cache = Gemma4KvCache::new(&cfg).unwrap();
        let mut ref_logits = model.prefill_tokens(&mut ref_cache, &prompt).unwrap();
        let mut ref_tokens = Vec::new();
        for _ in 0..3 {
            let next = argmax(&ref_logits).unwrap();
            ref_tokens.push(next);
            ref_logits = model.decode_token(&mut ref_cache, next).unwrap();
        }
        assert_eq!(generated, ref_tokens);
        assert_eq!(generated.len(), 3);
    }

    #[test]
    fn kv_shared_consumers_allocate_only_producer_caches() {
        let cfg = synthetic_config(SynthKind::KvShare4);
        assert_eq!(cfg.num_kv_shared_layers, 2);
        assert_eq!(cfg.effective_kv_layers(), (1, 1));
        let expected_allocated = cfg.effective_kv_layers().0 + cfg.effective_kv_layers().1;

        let cache = Gemma4KvCache::new(&cfg).unwrap();
        assert_eq!(cache.allocated_layers(), expected_allocated);
        assert_eq!(cache.producer_of(0), None);
        assert_eq!(cache.producer_of(1), None);
        assert_eq!(cache.producer_of(2), Some(0), "SWA 소비층은 SWA producer 0 공유");
        assert_eq!(cache.producer_of(3), Some(1), "Global 소비층은 Global producer 1 공유");

        let model = synthetic_model(&cfg, 0xE4B);
        // E2B식 double-wide: 소비층 MLP만 2배 폭.
        let names = Gemma4TensorNames::new(&cfg);
        assert_eq!(names.layer_mlp_intermediate(0), 24);
        assert_eq!(names.layer_mlp_intermediate(2), 48);
        match &model.layers[2] {
            Gemma4LayerWeights::Dense(w) => assert_eq!(w.mlp_gate.out_features(), 48),
            _ => panic!("dense 기대"),
        }

        let prompt = [5u32, 6, 7, 8];
        let mut cache = Gemma4KvCache::new(&cfg).unwrap();
        let prefill = model.prefill_tokens(&mut cache, &prompt).unwrap();
        assert_eq!(cache.pos(), prompt.len());
        assert_eq!(cache.cached_tokens(0), Some(prompt.len()));
        assert_eq!(cache.cached_tokens(1), Some(prompt.len()));
        assert_eq!(cache.cached_tokens(2), None);
        assert_eq!(cache.cached_tokens(3), None);
        assert!(prefill.iter().all(|v| v.is_finite()));

        let mut seq_cache = Gemma4KvCache::new(&cfg).unwrap();
        let mut seq = Vec::new();
        for &t in &prompt {
            seq = model.decode_token(&mut seq_cache, t).unwrap();
        }
        let diff = max_abs_diff(&prefill, &seq);
        assert!(diff <= 1e-5, "KV 공유 prefill vs decode 최대 오차 {diff}");
    }
}
