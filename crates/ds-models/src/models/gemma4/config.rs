//! Gemma 4 (`google/gemma-4-*`) HuggingFace `config.json` 파서.
//!
//! 1차 출처: HF `google/gemma-4-{31B,26B-A4B,12B,E4B,E2B}-it/raw/main/config.json`.
//! 모든 모델은 텍스트 설정을 `text_config`에 중첩한다(12B는 `model_type=gemma4_unified`).
//! 여기서는 5종 실제 스키마를 그대로 역직렬화하고, 캐시 예산 계산에 필요한
//! 파생 메서드만 제공한다(KISS — 추론 커널/가중치 로더는 후속 Phase).

use ds_core::{EngineError, Result};
use serde_json::Value;

/// INT8 KV 스케일 메타 바이트 수(셀 원소 수 기준, 1차 원리 산식).
///
/// 128원소 블록마다 FP16 scale 2B를 저장하고 16B 정렬로 올린다.
/// `1,024원소 = 16B`, `4,096원소 = 64B`, `8,192원소 = 128B`.
/// 2-KV-head 관례(고정 32B)를 제거하고 SWA/Global/head_dim 차이를 산식 하나로 덮는다.
pub fn kv_int8_meta_bytes(elems: usize) -> usize {
    let blocks = elems.div_ceil(128);
    let raw = blocks * 2;
    (raw + 15) & !15
}

fn cfg_err(msg: impl Into<String>) -> EngineError {
    EngineError::InvalidConfig(format!("gemma4 config: {}", msg.into()))
}

/// 어텐션 레이어 종류(`layer_types`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LayerType {
    /// 슬라이딩 윈도우 어텐션(SWA): `head_dim=256`, full RoPE(theta=1e4), window 512/1024.
    SlidingAttention,
    /// 전역(full) 어텐션: `global_head_dim=512`, proportional p-RoPE(25%, theta=1e6).
    FullAttention,
}

impl LayerType {
    pub fn is_global(self) -> bool {
        matches!(self, Self::FullAttention)
    }

    pub fn from_hf_str(s: &str) -> Result<Self> {
        match s {
            "sliding_attention" => Ok(Self::SlidingAttention),
            "full_attention" => Ok(Self::FullAttention),
            other => Err(cfg_err(format!(
                "unsupported layer_types entry '{other}'"
            ))),
        }
    }

    pub fn as_hf_str(self) -> &'static str {
        match self {
            Self::SlidingAttention => "sliding_attention",
            Self::FullAttention => "full_attention",
        }
    }
}

/// HF `rope_parameters.<attention_type>` 1개 항목.
#[derive(Debug, Clone, PartialEq)]
pub struct RopeConfig {
    /// `"default"`(SWA) 또는 `"proportional"`(Global p-RoPE).
    pub rope_type: String,
    /// SWA 10_000.0, Global 1_000_000.0.
    pub rope_theta: f64,
    /// Global p-RoPE `partial_rotary_factor=0.25`, SWA는 미지정(full=1.0).
    pub partial_rotary_factor: Option<f64>,
}

impl RopeConfig {
    /// 지정되지 않으면 전체 head_dim 회전(1.0).
    pub fn effective_partial_rotary_factor(&self) -> f64 {
        self.partial_rotary_factor.unwrap_or(1.0)
    }

    /// 실제 회전 차원 수(`floor(head_dim * factor)`).
    pub fn rotary_dim(&self, head_dim: usize) -> usize {
        let f = self.effective_partial_rotary_factor();
        ((head_dim as f64) * f).floor() as usize
    }
}

/// HF `config.json`의 `rope_parameters`(어텐션 타입별 2종).
#[derive(Debug, Clone, PartialEq)]
pub struct RopeParameters {
    pub sliding_attention: RopeConfig,
    pub full_attention: RopeConfig,
}

/// Gemma 4 텍스트 설정(5종 variants 단일 구조).
#[derive(Debug, Clone, PartialEq)]
pub struct Gemma4Config {
    /// 루트 `model_type` (예: `"gemma4"`, `"gemma4_unified"`).
    pub model_type: String,
    /// `text_config.model_type` (예: `"gemma4_text"`, `"gemma4_unified_text"`).
    pub text_model_type: String,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub max_position_embeddings: usize,
    pub num_hidden_layers: usize,
    pub layer_types: Vec<LayerType>,
    /// SWA head dimension (256).
    pub head_dim: usize,
    /// Global head dimension (512).
    pub global_head_dim: usize,
    pub num_attention_heads: usize,
    /// SWA KV heads (GQA 2:1/4:1, E2B MQA 8:1).
    pub num_key_value_heads: usize,
    /// Global KV heads(원본 JSON에서 `null` 가능: E4B/E2B).
    pub num_global_key_value_heads: Option<usize>,
    /// Global 층에서 V 전용 투영이 없고 K 투영(`Wk x`)을 공유하는지 여부.
    pub attention_k_eq_v: bool,
    pub sliding_window: usize,
    pub rope_parameters: RopeParameters,
    pub rms_norm_eps: f64,
    pub final_logit_softcapping: Option<f64>,
    pub vocab_size: usize,
    pub vocab_size_per_layer_input: usize,
    pub tie_word_embeddings: bool,
    // MoE (26B-A4B)
    pub enable_moe_block: bool,
    pub num_experts: Option<usize>,
    pub top_k_experts: Option<usize>,
    pub moe_intermediate_size: Option<usize>,
    // PLE / KV sharing (E2B/E4B)
    pub hidden_size_per_layer_input: usize,
    pub num_kv_shared_layers: usize,
    pub use_double_wide_mlp: bool,
}

impl Gemma4Config {
    /// HF `config.json` 문자열에서 파싱한다(`text_config` 중첩/직접 텍스트 설정 모두 허용).
    pub fn from_json_str(json: &str) -> Result<Self> {
        let root: Value = serde_json::from_str(json)
            .map_err(|e| cfg_err(format!("invalid config.json: {e}")))?;
        if !root.is_object() {
            return Err(cfg_err("config.json root must be a JSON object"));
        }
        let text = match root.get("text_config") {
            Some(t) if t.is_object() => t,
            Some(_) => return Err(cfg_err("text_config must be an object")),
            None => &root,
        };
        let model_type = root
            .get("model_type")
            .and_then(Value::as_str)
            .or_else(|| text.get("model_type").and_then(Value::as_str))
            .unwrap_or_default()
            .to_string();
        let text_model_type = text
            .get("model_type")
            .and_then(Value::as_str)
            .unwrap_or_default()
            .to_string();
        if model_type.is_empty() && text_model_type.is_empty() {
            return Err(cfg_err("missing model_type"));
        }

        let hidden_size = req_usize(text, "hidden_size")?;
        let intermediate_size = req_usize(text, "intermediate_size")?;
        let max_position_embeddings = req_usize(text, "max_position_embeddings")?;
        let num_hidden_layers = req_usize(text, "num_hidden_layers")?;
        if num_hidden_layers == 0 {
            return Err(cfg_err("num_hidden_layers must be > 0"));
        }
        let layer_types = parse_layer_types(text, num_hidden_layers)?;
        let head_dim = req_usize(text, "head_dim")?;
        let global_head_dim = req_usize(text, "global_head_dim")?;
        let num_attention_heads = req_usize(text, "num_attention_heads")?;
        let num_key_value_heads = req_usize(text, "num_key_value_heads")?;
        let num_global_key_value_heads = opt_usize(text, "num_global_key_value_heads")?;
        let attention_k_eq_v = req_bool(text, "attention_k_eq_v")?;
        let sliding_window = req_usize(text, "sliding_window")?;
        let rope_parameters = parse_rope_parameters(text)?;
        let rms_norm_eps = req_f64(text, "rms_norm_eps")?;
        let final_logit_softcapping = opt_f64(text, "final_logit_softcapping")?;
        let vocab_size = req_usize(text, "vocab_size")?;
        let vocab_size_per_layer_input = opt_usize(text, "vocab_size_per_layer_input")?
            .unwrap_or(vocab_size);
        let tie_word_embeddings = req_bool(text, "tie_word_embeddings")?;
        let enable_moe_block = req_bool(text, "enable_moe_block")?;
        let num_experts = opt_usize(text, "num_experts")?;
        let top_k_experts = opt_usize(text, "top_k_experts")?;
        let moe_intermediate_size = opt_usize(text, "moe_intermediate_size")?;
        let hidden_size_per_layer_input =
            opt_usize(text, "hidden_size_per_layer_input")?.unwrap_or(0);
        let num_kv_shared_layers = opt_usize(text, "num_kv_shared_layers")?.unwrap_or(0);
        let use_double_wide_mlp = req_bool(text, "use_double_wide_mlp")?;

        if num_key_value_heads == 0 || num_attention_heads == 0 {
            return Err(cfg_err("attention head counts must be > 0"));
        }
        if enable_moe_block
            && (num_experts.is_none()
                || top_k_experts.is_none()
                || moe_intermediate_size.is_none())
        {
            return Err(cfg_err(
                "enable_moe_block=true requires num_experts/top_k_experts/moe_intermediate_size",
            ));
        }
        if num_kv_shared_layers > num_hidden_layers {
            return Err(cfg_err(format!(
                "num_kv_shared_layers {num_kv_shared_layers} exceeds num_hidden_layers {num_hidden_layers}"
            )));
        }

        Ok(Self {
            model_type,
            text_model_type,
            hidden_size,
            intermediate_size,
            max_position_embeddings,
            num_hidden_layers,
            layer_types,
            head_dim,
            global_head_dim,
            num_attention_heads,
            num_key_value_heads,
            num_global_key_value_heads,
            attention_k_eq_v,
            sliding_window,
            rope_parameters,
            rms_norm_eps,
            final_logit_softcapping,
            vocab_size,
            vocab_size_per_layer_input,
            tie_word_embeddings,
            enable_moe_block,
            num_experts,
            top_k_experts,
            moe_intermediate_size,
            hidden_size_per_layer_input,
            num_kv_shared_layers,
            use_double_wide_mlp,
        })
    }

    /// 파일 경로에서 로드한다.
    pub fn from_file(path: impl AsRef<std::path::Path>) -> Result<Self> {
        let path = path.as_ref();
        let text = std::fs::read_to_string(path)
            .map_err(|e| cfg_err(format!("failed to read {}: {e}", path.display())))?;
        Self::from_json_str(&text)
    }

    /// MoE 블록(24 experts 등) 사용 여부. 26B-A4B만 `true`.
    pub fn is_moe(&self) -> bool {
        self.enable_moe_block
    }

    /// `idx`가 전역(full) 어텐션 층인지. 범위 밖이면 `false`.
    pub fn is_global_layer(&self, idx: usize) -> bool {
        self.layer_types
            .get(idx)
            .is_some_and(|t| t.is_global())
    }

    /// `ds-cuda` GPU 레이아웃용 형상 설정으로 변환한다(`max_ctx` 지정, KV INT8 고정).
    pub fn to_gpu_config(&self, max_ctx: usize) -> ds_cuda::gemma4_layout::Gemma4GpuConfig {
        ds_cuda::gemma4_layout::Gemma4GpuConfig {
            hidden_size: self.hidden_size,
            num_layers: self.num_hidden_layers,
            layer_is_global: (0..self.num_hidden_layers)
                .map(|i| self.is_global_layer(i))
                .collect(),
            head_dim_swa: self.head_dim,
            head_dim_global: self.global_head_dim,
            n_heads: self.num_attention_heads,
            n_kv_swa: self.num_key_value_heads,
            n_kv_global: self.global_kv_heads(),
            attention_k_eq_v: self.attention_k_eq_v,
            sliding_window: self.sliding_window,
            num_kv_shared_layers: self.num_kv_shared_layers,
            is_moe: self.is_moe(),
            num_experts: self.num_experts.unwrap_or(0),
            top_k: self.top_k_experts.unwrap_or(0),
            moe_inter: self.moe_intermediate_size.unwrap_or(0),
            dense_inter: self.intermediate_size,
            vocab_size: self.vocab_size,
            max_ctx,
            kv_is_int8: true,
        }
    }

    /// Global 어텐션의 실효 KV 헤드 수.
    ///
    /// HF `Gemma4TextConfig.__post_init__`와 동일: `attention_k_eq_v=true`인 모델만
    /// `num_global_key_value_heads`로 full-attention KV 헤드를 덮어쓴다. E4B/E2B는
    /// `attention_k_eq_v=false`이고 원본 값이 `null`이므로 `num_key_value_heads`를 쓴다.
    pub fn global_kv_heads(&self) -> usize {
        if self.attention_k_eq_v {
            self.num_global_key_value_heads
                .unwrap_or(self.num_key_value_heads)
        } else {
            self.num_key_value_heads
        }
    }

    /// 실제 KV를 저장하는 (SWA 캐시 층 수, Global 캐시 층 수).
    ///
    /// E2B/E4B의 `num_kv_shared_layers`(20/18)는 뒤쪽 소비층이며, 앞쪽
    /// `num_hidden_layers - num_kv_shared_layers` 층만 타입별 producer로 캐시를 보관한다.
    pub fn effective_kv_layers(&self) -> (usize, usize) {
        let producer_layers = self
            .num_hidden_layers
            .saturating_sub(self.num_kv_shared_layers);
        let mut sliding = 0usize;
        let mut global = 0usize;
        for t in self.layer_types.iter().take(producer_layers) {
            if t.is_global() {
                global += 1;
            } else {
                sliding += 1;
            }
        }
        (sliding, global)
    }

    /// Global 어텐션 KV 캐시의 토큰당 INT8 바이트 수(컨텍스트 길이에 비례하는 부분).
    ///
    /// 셀 = payload 1B/elem + [`kv_int8_meta_bytes`] 메타/층/토큰.
    /// `attention_k_eq_v=true`(31B/26B/12B)이면 전역층은 V 투영이 없으므로
    /// `k_proj` raw `Wk x` 벡터 1개(`global_kv_heads * global_head_dim`)만 캐시하고
    /// 어텐션에서 `k = rope(k_norm(z))`, `v = v_norm(z)`를 재구성한다(추론 최적화 기준).
    /// `attention_k_eq_v=false`(E4B/E2B)이면 K/V를 각각 저장한다.
    ///
    /// SWA ring은 `sliding_window` 고정이므로 이 함수에 포함하지 않는다.
    pub fn kv_bytes_per_token_int8(&self) -> usize {
        let (_, global_layers) = self.effective_kv_layers();
        let kv_heads = self.global_kv_heads();
        let elems_per_layer = if self.attention_k_eq_v {
            kv_heads * self.global_head_dim
        } else {
            2 * kv_heads * self.global_head_dim
        };
        global_layers * (elems_per_layer + kv_int8_meta_bytes(elems_per_layer))
    }

    /// 5종 공식 variant 식별 이름.
    pub fn variant_name(&self) -> &'static str {
        if self.model_type.starts_with("gemma4_unified")
            || self.text_model_type.starts_with("gemma4_unified")
        {
            "gemma4-12b-unified"
        } else if self.enable_moe_block {
            "gemma4-26b-a4b"
        } else if self.hidden_size_per_layer_input > 0 {
            if self.hidden_size >= 2048 {
                "gemma4-e4b"
            } else {
                "gemma4-e2b"
            }
        } else if self.hidden_size >= 5376 {
            "gemma4-31b"
        } else {
            "gemma4-unknown"
        }
    }

    /// 이 variant가 `enable_thinking=false`일 때 생성 프롬프트 끝에 빈 thought 채널을
    /// 닫아 붙이는지 여부(31B/26B/12B 공식 템플릿 = true, E4B/E2B = false).
    pub fn empty_thought_channel_when_thinking_off(&self) -> bool {
        !matches!(self.variant_name(), "gemma4-e4b" | "gemma4-e2b")
    }
}

fn parse_layer_types(text: &Value, num_layers: usize) -> Result<Vec<LayerType>> {
    let arr = text
        .get("layer_types")
        .ok_or_else(|| cfg_err("missing layer_types"))?
        .as_array()
        .ok_or_else(|| cfg_err("layer_types must be an array"))?;
    if arr.len() != num_layers {
        return Err(cfg_err(format!(
            "layer_types length {} != num_hidden_layers {num_layers}",
            arr.len()
        )));
    }
    arr.iter()
        .enumerate()
        .map(|(i, v)| {
            let s = v
                .as_str()
                .ok_or_else(|| cfg_err(format!("layer_types[{i}] must be a string")))?;
            LayerType::from_hf_str(s)
        })
        .collect()
}

fn parse_rope_config(v: Option<&Value>, name: &str) -> Result<RopeConfig> {
    let obj = v
        .ok_or_else(|| cfg_err(format!("missing rope_parameters.{name}")))?
        .as_object()
        .ok_or_else(|| cfg_err(format!("rope_parameters.{name} must be an object")))?;
    let obj_val = Value::Object(obj.clone());
    let rope_type = obj_val
        .get("rope_type")
        .and_then(Value::as_str)
        .ok_or_else(|| cfg_err(format!("rope_parameters.{name}.rope_type missing")))?
        .to_string();
    let rope_theta = req_f64(&obj_val, "rope_theta")
        .map_err(|e| cfg_err(format!("rope_parameters.{name}: {e}")))?;
    let partial_rotary_factor = opt_f64(&obj_val, "partial_rotary_factor")?;
    Ok(RopeConfig {
        rope_type,
        rope_theta,
        partial_rotary_factor,
    })
}

fn parse_rope_parameters(text: &Value) -> Result<RopeParameters> {
    let rp = text
        .get("rope_parameters")
        .ok_or_else(|| cfg_err("missing rope_parameters"))?;
    if !rp.is_object() {
        return Err(cfg_err("rope_parameters must be an object"));
    }
    Ok(RopeParameters {
        sliding_attention: parse_rope_config(rp.get("sliding_attention"), "sliding_attention")?,
        full_attention: parse_rope_config(rp.get("full_attention"), "full_attention")?,
    })
}

fn req_usize(obj: &Value, key: &str) -> Result<usize> {
    let v = obj
        .get(key)
        .ok_or_else(|| cfg_err(format!("missing '{key}'")))?;
    let n = v
        .as_u64()
        .ok_or_else(|| cfg_err(format!("'{key}' must be a non-negative integer")))?;
    usize::try_from(n).map_err(|_| cfg_err(format!("'{key}' exceeds usize")))
}

fn opt_usize(obj: &Value, key: &str) -> Result<Option<usize>> {
    match obj.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(Value::Number(n)) => {
            let n = n
                .as_u64()
                .ok_or_else(|| cfg_err(format!("'{key}' must be a non-negative integer")))?;
            usize::try_from(n)
                .map(Some)
                .map_err(|_| cfg_err(format!("'{key}' exceeds usize")))
        }
        Some(_) => Err(cfg_err(format!("'{key}' must be an integer or null"))),
    }
}

fn req_f64(obj: &Value, key: &str) -> Result<f64> {
    let v = obj
        .get(key)
        .ok_or_else(|| cfg_err(format!("missing '{key}'")))?;
    v.as_f64()
        .filter(|f| f.is_finite())
        .ok_or_else(|| cfg_err(format!("'{key}' must be a finite number")))
}

fn opt_f64(obj: &Value, key: &str) -> Result<Option<f64>> {
    match obj.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(v) => v
            .as_f64()
            .filter(|f| f.is_finite())
            .map(Some)
            .ok_or_else(|| cfg_err(format!("'{key}' must be a finite number or null"))),
    }
}

fn req_bool(obj: &Value, key: &str) -> Result<bool> {
    obj.get(key)
        .ok_or_else(|| cfg_err(format!("missing '{key}'")))?
        .as_bool()
        .ok_or_else(|| cfg_err(format!("'{key}' must be a boolean")))
}

#[cfg(test)]
mod tests {
    use super::*;

    const CFG_31B: &str = include_str!("fixtures/gemma-4-31B-it.json");
    const CFG_26B: &str =
        include_str!("fixtures/gemma-4-26B-A4B-it.json");
    const CFG_12B: &str = include_str!("fixtures/gemma-4-12B-it.json");
    const CFG_E4B: &str = include_str!("fixtures/gemma-4-E4B-it.json");
    const CFG_E2B: &str = include_str!("fixtures/gemma-4-E2B-it.json");

    #[test]
    fn int8_kv_meta_bytes_formula_examples() {
        assert_eq!(kv_int8_meta_bytes(512), 16);
        assert_eq!(kv_int8_meta_bytes(1_024), 16);
        assert_eq!(kv_int8_meta_bytes(2_048), 32);
        assert_eq!(kv_int8_meta_bytes(4_096), 64);
        assert_eq!(kv_int8_meta_bytes(8_192), 128);
        // 정렬 경계: 8원소(2B)→16B, 129원소(3B)→16B, 1920원소(30B)→32B, 2048원소(32B)→32B.
        assert_eq!(kv_int8_meta_bytes(8), 16);
        assert_eq!(kv_int8_meta_bytes(129), 16);
        assert_eq!(kv_int8_meta_bytes(1_920), 32);
        assert_eq!(kv_int8_meta_bytes(2_048), 32);
    }

    fn global_indices(cfg: &Gemma4Config) -> Vec<usize> {
        (0..cfg.num_hidden_layers)
            .filter(|&i| cfg.is_global_layer(i))
            .collect()
    }

    #[test]
    fn parse_hf_gemma4_31b() {
        let c = Gemma4Config::from_json_str(CFG_31B).expect("31B config parse");
        assert_eq!(c.model_type, "gemma4");
        assert_eq!(c.text_model_type, "gemma4_text");
        assert_eq!(c.variant_name(), "gemma4-31b");
        assert_eq!(c.hidden_size, 5376);
        assert_eq!(c.intermediate_size, 21504);
        assert_eq!(c.max_position_embeddings, 262144);
        assert_eq!(c.num_hidden_layers, 60);
        assert_eq!(c.head_dim, 256);
        assert_eq!(c.global_head_dim, 512);
        assert_eq!(c.num_attention_heads, 32);
        assert_eq!(c.num_key_value_heads, 16);
        assert_eq!(c.num_global_key_value_heads, Some(4));
        assert_eq!(c.global_kv_heads(), 4);
        assert!(c.attention_k_eq_v);
        assert_eq!(c.sliding_window, 1024);
        assert_eq!(c.rope_parameters.sliding_attention.rope_type, "default");
        assert_eq!(c.rope_parameters.sliding_attention.rope_theta, 10_000.0);
        assert_eq!(
            c.rope_parameters.sliding_attention.rotary_dim(c.head_dim),
            256
        );
        assert_eq!(c.rope_parameters.full_attention.rope_type, "proportional");
        assert_eq!(c.rope_parameters.full_attention.rope_theta, 1_000_000.0);
        assert_eq!(
            c.rope_parameters.full_attention.partial_rotary_factor,
            Some(0.25)
        );
        assert_eq!(
            c.rope_parameters.full_attention.rotary_dim(c.global_head_dim),
            128
        );
        assert_eq!(c.rms_norm_eps, 1e-6);
        assert_eq!(c.final_logit_softcapping, Some(30.0));
        assert_eq!(c.vocab_size, 262144);
        assert!(c.tie_word_embeddings);
        assert!(!c.is_moe());
        assert_eq!(c.num_experts, None);
        assert_eq!(c.hidden_size_per_layer_input, 0);
        assert_eq!(c.num_kv_shared_layers, 0);
        assert!(!c.use_double_wide_mlp);
        assert_eq!(c.effective_kv_layers(), (50, 10));
        assert_eq!(c.kv_bytes_per_token_int8(), 20_800);
        assert_eq!(
            global_indices(&c),
            vec![5, 11, 17, 23, 29, 35, 41, 47, 53, 59]
        );
        assert!(c.empty_thought_channel_when_thinking_off());
    }

    #[test]
    fn parse_hf_gemma4_26b_a4b_moe() {
        let c = Gemma4Config::from_json_str(CFG_26B).expect("26B config parse");
        assert_eq!(c.variant_name(), "gemma4-26b-a4b");
        assert_eq!(c.hidden_size, 2816);
        assert_eq!(c.intermediate_size, 2112);
        assert_eq!(c.max_position_embeddings, 262144);
        assert_eq!(c.num_hidden_layers, 30);
        assert_eq!(c.num_attention_heads, 16);
        assert_eq!(c.num_key_value_heads, 8);
        assert_eq!(c.num_global_key_value_heads, Some(2));
        assert!(c.attention_k_eq_v);
        assert_eq!(c.sliding_window, 1024);
        assert!(c.is_moe());
        assert_eq!(c.num_experts, Some(128));
        assert_eq!(c.top_k_experts, Some(8));
        assert_eq!(c.moe_intermediate_size, Some(704));
        assert_eq!(c.effective_kv_layers(), (25, 5));
        assert_eq!(c.kv_bytes_per_token_int8(), 5_200);
        assert_eq!(global_indices(&c), vec![5, 11, 17, 23, 29]);
        assert_eq!(c.rope_parameters.full_attention.rotary_dim(512), 128);
    }

    #[test]
    fn parse_hf_gemma4_12b_unified() {
        let c = Gemma4Config::from_json_str(CFG_12B).expect("12B config parse");
        assert_eq!(c.model_type, "gemma4_unified");
        assert_eq!(c.text_model_type, "gemma4_unified_text");
        assert_eq!(c.variant_name(), "gemma4-12b-unified");
        assert_eq!(c.hidden_size, 3840);
        assert_eq!(c.intermediate_size, 15360);
        assert_eq!(c.max_position_embeddings, 262144);
        assert_eq!(c.num_hidden_layers, 48);
        assert_eq!(c.num_attention_heads, 16);
        assert_eq!(c.num_key_value_heads, 8);
        assert_eq!(c.num_global_key_value_heads, Some(1));
        assert_eq!(c.global_kv_heads(), 1);
        assert!(c.attention_k_eq_v);
        assert_eq!(c.sliding_window, 1024);
        assert!(!c.is_moe());
        assert_eq!(c.num_experts, None);
        assert_eq!(c.hidden_size_per_layer_input, 0);
        assert_eq!(c.num_kv_shared_layers, 0);
        assert!(!c.use_double_wide_mlp);
        assert_eq!(c.effective_kv_layers(), (40, 8));
        assert_eq!(c.kv_bytes_per_token_int8(), 4_224);
        assert_eq!(
            global_indices(&c),
            vec![5, 11, 17, 23, 29, 35, 41, 47]
        );
        assert!(c.empty_thought_channel_when_thinking_off());
    }

    #[test]
    fn parse_hf_gemma4_e4b_ple_kv_sharing() {
        let c = Gemma4Config::from_json_str(CFG_E4B).expect("E4B config parse");
        assert_eq!(c.variant_name(), "gemma4-e4b");
        assert_eq!(c.hidden_size, 2560);
        assert_eq!(c.intermediate_size, 10240);
        assert_eq!(c.max_position_embeddings, 131072);
        assert_eq!(c.num_hidden_layers, 42);
        assert_eq!(c.num_attention_heads, 8);
        assert_eq!(c.num_key_value_heads, 2);
        assert_eq!(c.num_global_key_value_heads, None);
        assert_eq!(c.global_kv_heads(), 2);
        assert!(!c.attention_k_eq_v);
        assert_eq!(c.sliding_window, 512);
        assert!(!c.is_moe());
        assert_eq!(c.hidden_size_per_layer_input, 256);
        assert_eq!(c.vocab_size_per_layer_input, 262144);
        assert_eq!(c.num_kv_shared_layers, 18);
        assert!(!c.use_double_wide_mlp);
        assert_eq!(c.effective_kv_layers(), (20, 4));
        assert_eq!(c.kv_bytes_per_token_int8(), 8_320);
        assert_eq!(global_indices(&c), vec![5, 11, 17, 23, 29, 35, 41]);
        assert!(!c.empty_thought_channel_when_thinking_off());
    }

    #[test]
    fn parse_hf_gemma4_e2b_double_wide_kv_sharing() {
        let c = Gemma4Config::from_json_str(CFG_E2B).expect("E2B config parse");
        assert_eq!(c.variant_name(), "gemma4-e2b");
        assert_eq!(c.hidden_size, 1536);
        assert_eq!(c.intermediate_size, 6144);
        assert_eq!(c.max_position_embeddings, 131072);
        assert_eq!(c.num_hidden_layers, 35);
        assert_eq!(c.num_attention_heads, 8);
        assert_eq!(c.num_key_value_heads, 1);
        assert_eq!(c.num_global_key_value_heads, None);
        assert_eq!(c.global_kv_heads(), 1);
        assert!(!c.attention_k_eq_v);
        assert_eq!(c.sliding_window, 512);
        assert_eq!(c.hidden_size_per_layer_input, 256);
        assert_eq!(c.num_kv_shared_layers, 20);
        assert!(c.use_double_wide_mlp);
        assert_eq!(c.effective_kv_layers(), (12, 3));
        assert_eq!(c.kv_bytes_per_token_int8(), 3_120);
        assert_eq!(global_indices(&c), vec![4, 9, 14, 19, 24, 29, 34]);
        assert!(!c.empty_thought_channel_when_thinking_off());
    }

    #[test]
    fn accepts_direct_text_config_without_wrapper() {
        let root: Value = serde_json::from_str(CFG_31B).unwrap();
        let text = root.get("text_config").unwrap();
        let direct = Gemma4Config::from_json_str(&text.to_string()).unwrap();
        assert_eq!(direct.hidden_size, 5376);
        assert_eq!(direct.num_hidden_layers, 60);
    }

    #[test]
    fn rejects_bad_configs() {
        assert!(Gemma4Config::from_json_str("not json").is_err());
        assert!(Gemma4Config::from_json_str("{}").is_err());
        let root: Value = serde_json::from_str(CFG_E2B).unwrap();
        let mut text = root.get("text_config").unwrap().clone();
        text["layer_types"][0] = Value::String("bogus".to_string());
        let mut wrapped = root.clone();
        wrapped["text_config"] = text;
        let err = Gemma4Config::from_json_str(&wrapped.to_string()).unwrap_err();
        assert!(format!("{err}").contains("layer_types"));
    }
}
