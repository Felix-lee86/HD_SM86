//! Gemma 4 Phase 0-3: FITQ 1.0 `.fitq` 파일 + `config.json` → [`Gemma4CpuModel`]
//! 직접 로더.
//!
//! - FITQ 1.0 실제 규약(`akamotaco/gemma-4-26B-A4B-it-FITQ-4.0bpw` 검증 기준):
//!   - 텍스트/언어모델 텐서 프리픽스 `model.language_model.`
//!   - 전문가 3D 텐서는 `layers.{l}.experts.{e}.gate_up` / `.down`으로 분해
//!   - tied 모델도 `lm_head.weight`를 별도 저장
//! - 디코더는 공통 [`FitqFileRef::decode_tensor_weight`]를 재사용한다.
//! - KV 공유 소비층(E4B/E2B)의 무시 대상 `k_proj`/`k_norm`/`v_proj` 텐서는
//!   파일에 있어도 디코드하지 않고 스킵하며, 검증 필수 목록에서도 제외한다.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use ds_core::{EngineError, Result};
use ds_cuda::qwen4_fitq_ref::FitqFileRef;
use serde_json::Value;

use super::config::Gemma4Config;
use super::cpu_ref::{
    AttentionWeights, DenseBlockWeights, MoeBlockWeights, RouterWeights,
};
use super::model_cpu::{Gemma4CpuModel, Gemma4LayerWeights};
use super::weights::{Gemma4Linear, Gemma4LinearBackend, Gemma4TensorNames, TensorFormat};

const LAYER_PREFIX: &str = "model.language_model.layers.";

fn pack_err(msg: impl Into<String>) -> EngineError {
    EngineError::InvalidPack(format!("gemma4 fitq loader: {}", msg.into()))
}

/// Gemma 4 FITQ 1.0 로더.
#[derive(Debug, Clone)]
pub struct Gemma4Fitq1Loader {
    fitq_path: PathBuf,
    config: Gemma4Config,
}

impl Gemma4Fitq1Loader {
    pub fn new(fitq_path: impl Into<PathBuf>, config: Gemma4Config) -> Result<Self> {
        if config.hidden_size_per_layer_input > 0 {
            return Err(EngineError::NotImplemented(
                "gemma4 fitq1 loader: PLE(hidden_size_per_layer_input>0)는 Phase 0-4 후속 범위",
            ));
        }
        Ok(Self {
            fitq_path: fitq_path.into(),
            config,
        })
    }

    /// `.fitq` 경로와 `config.json` 경로로 로더를 만든다.
    pub fn from_config_file(
        fitq_path: impl Into<PathBuf>,
        config_path: impl AsRef<Path>,
    ) -> Result<Self> {
        let config = Gemma4Config::from_file(config_path)?;
        Self::new(fitq_path, config)
    }

    pub fn config(&self) -> &Gemma4Config {
        &self.config
    }

    pub fn fitq_path(&self) -> &Path {
        &self.fitq_path
    }

    /// FITQ 1.0 파일과 config에서 전체 모델을 eager(전 텐서 FP32) 로드한다.
    pub fn load(&self) -> Result<Gemma4CpuModel> {
        self.load_impl(false)
    }

    /// FITQ 1.0 파일과 config에서 지연(온디맨드) 모델을 로드한다.
    ///
    /// 선형 텐서는 헤더만 읽고 [`Fitq1LazyLinear`](super::weights::Fitq1LazyLinear)로
    /// 참조하며, 추론 시 호출된 텐서만 디코드한다(26B-A4B 실물 RAM 피크 < 2 GiB).
    pub fn load_lazy(&self) -> Result<Gemma4CpuModel> {
        self.load_impl(true)
    }

    /// 파일 경로 2개에서 지연 모델을 바로 로드하는 편의 함수.
    pub fn load_lazy_from_files(
        fitq_path: impl Into<PathBuf>,
        config_path: impl AsRef<Path>,
    ) -> Result<Gemma4CpuModel> {
        Self::from_config_file(fitq_path, config_path)?.load_lazy()
    }

    fn load_impl(&self, lazy: bool) -> Result<Gemma4CpuModel> {
        let file = Arc::new(FitqFileRef::open(&self.fitq_path).map_err(|e| {
            pack_err(format!("FITQ 파일 열기 실패({}): {e}", self.fitq_path.display()))
        })?);
        validate_fitq_meta(&self.config, &file)?;

        let cfg = &self.config;
        let names = Gemma4TensorNames::new(cfg);
        let h = cfg.hidden_size;
        let load_linear = |name: &str, rows: usize, cols: usize| -> Result<Gemma4LinearBackend> {
            if lazy {
                let linear = Gemma4LinearBackend::from_fitq_lazy(Arc::clone(&file), name)?;
                if linear.out_features() != rows || linear.in_features() != cols {
                    return Err(pack_err(format!(
                        "텐서 {name} shape [{}, {}] != [{rows}, {cols}]",
                        linear.out_features(),
                        linear.in_features()
                    )));
                }
                Ok(linear)
            } else {
                decode_linear(&file, name, rows, cols)
            }
        };

        let embed_tokens = load_linear(&names.embedding(), cfg.vocab_size, h)?;
        let final_norm = decode_vec(&file, &names.final_norm(), h)?;
        // FITQ 1.0은 tied 모델도 lm_head.weight를 별도 저장한다.
        let lm_head = Some(load_linear(&names.lm_head(), cfg.vocab_size, h)?);

        let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
        for layer in 0..cfg.num_hidden_layers {
            let prefix = format!("{LAYER_PREFIX}{layer}.");
            let consumer = names.is_kv_shared_consumer(layer);
            let hd = names.layer_head_dim(layer);
            let kv_heads = names.layer_kv_heads(layer);
            let q_dim = cfg.num_attention_heads * hd;
            let kv_dim = kv_heads * hd;

            let input_layernorm =
                decode_vec(&file, &format!("{prefix}input_layernorm.weight"), h)?;
            let post_attention_layernorm =
                decode_vec(&file, &format!("{prefix}post_attention_layernorm.weight"), h)?;
            let pre_feedforward_layernorm =
                decode_vec(&file, &format!("{prefix}pre_feedforward_layernorm.weight"), h)?;
            let post_feedforward_layernorm =
                decode_vec(&file, &format!("{prefix}post_feedforward_layernorm.weight"), h)?;
            let layer_scalar = decode_vec(&file, &format!("{prefix}layer_scalar"), 1)?[0];

            let q_proj =
                load_linear(&format!("{prefix}self_attn.q_proj.weight"), q_dim, h)?;
            let q_norm =
                decode_vec(&file, &format!("{prefix}self_attn.q_norm.weight"), hd)?;
            let o_proj =
                load_linear(&format!("{prefix}self_attn.o_proj.weight"), h, q_dim)?;

            let attention = if consumer {
                // KV 공유 소비층: 파일에 있어도 k/v/k_norm은 사용하지 않으므로 스킵.
                AttentionWeights {
                    q_proj,
                    k_proj: Gemma4LinearBackend::from_dense_f32(1, 1, vec![0.0])?,
                    v_proj: None,
                    o_proj,
                    q_norm,
                    k_norm: Vec::new(),
                }
            } else {
                let k_proj =
                    load_linear(&format!("{prefix}self_attn.k_proj.weight"), kv_dim, h)?;
                let k_norm =
                    decode_vec(&file, &format!("{prefix}self_attn.k_norm.weight"), hd)?;
                let v_proj = if names.layer_has_v_proj(layer) {
                    Some(load_linear(
                        &format!("{prefix}self_attn.v_proj.weight"),
                        kv_dim,
                        h,
                    )?)
                } else {
                    None
                };
                AttentionWeights {
                    q_proj,
                    k_proj,
                    v_proj,
                    o_proj,
                    q_norm,
                    k_norm,
                }
            };

            let inter = names.layer_mlp_intermediate(layer);
            let mlp_gate =
                load_linear(&format!("{prefix}mlp.gate_proj.weight"), inter, h)?;
            let mlp_up =
                load_linear(&format!("{prefix}mlp.up_proj.weight"), inter, h)?;
            let mlp_down =
                load_linear(&format!("{prefix}mlp.down_proj.weight"), h, inter)?;

            let dense = DenseBlockWeights {
                input_layernorm,
                post_attention_layernorm,
                pre_feedforward_layernorm,
                post_feedforward_layernorm,
                layer_scalar,
                attention,
                mlp_gate,
                mlp_up,
                mlp_down,
            };

            if cfg.enable_moe_block {
                let num_experts = cfg.num_experts.unwrap_or(0);
                let moe_inter = cfg.moe_intermediate_size.unwrap_or(0);
                let post_feedforward_layernorm_1 = decode_vec(
                    &file,
                    &format!("{prefix}post_feedforward_layernorm_1.weight"),
                    h,
                )?;
                let pre_feedforward_layernorm_2 = decode_vec(
                    &file,
                    &format!("{prefix}pre_feedforward_layernorm_2.weight"),
                    h,
                )?;
                let post_feedforward_layernorm_2 = decode_vec(
                    &file,
                    &format!("{prefix}post_feedforward_layernorm_2.weight"),
                    h,
                )?;
                let router = RouterWeights {
                    scale: decode_vec(&file, &format!("{prefix}router.scale"), h)?,
                    proj: load_linear(
                        &format!("{prefix}router.proj.weight"),
                        num_experts,
                        h,
                    )?,
                    per_expert_scale: decode_vec(
                        &file,
                        &format!("{prefix}router.per_expert_scale"),
                        num_experts,
                    )?,
                };
                let mut experts_gate_up = Vec::with_capacity(num_experts);
                let mut experts_down = Vec::with_capacity(num_experts);
                for e in 0..num_experts {
                    experts_gate_up.push(load_linear(
                        &format!("{prefix}experts.{e}.gate_up"),
                        2 * moe_inter,
                        h,
                    )?);
                    experts_down.push(load_linear(
                        &format!("{prefix}experts.{e}.down"),
                        h,
                        moe_inter,
                    )?);
                }
                layers.push(Gemma4LayerWeights::Moe(MoeBlockWeights {
                    dense,
                    post_feedforward_layernorm_1,
                    pre_feedforward_layernorm_2,
                    post_feedforward_layernorm_2,
                    router,
                    experts_gate_up,
                    experts_down,
                }));
            } else {
                layers.push(Gemma4LayerWeights::Dense(dense));
            }
        }

        Gemma4CpuModel::new(cfg.clone(), embed_tokens, final_norm, lm_head, layers)
    }

    /// 파일 경로 2개에서 바로 모델을 로드하는 편의 함수.
    pub fn load_from_files(
        fitq_path: impl Into<PathBuf>,
        config_path: impl AsRef<Path>,
    ) -> Result<Gemma4CpuModel> {
        Self::from_config_file(fitq_path, config_path)?.load()
    }
}

/// 로드 전 메타/필수 텐서/형상 검증.
fn validate_fitq_meta(cfg: &Gemma4Config, file: &FitqFileRef) -> Result<()> {
    let header = file.header();
    let format = header.get("format").and_then(Value::as_str);
    if format != Some("FITQ") {
        return Err(pack_err(format!(
            "헤더 format 불일치: {format:?} (기대 \"FITQ\")"
        )));
    }
    let version = header.get("version").and_then(Value::as_u64);
    if version != Some(1) {
        return Err(pack_err(format!(
            "헤더 version 불일치: {version:?} (기대 1)"
        )));
    }
    let model_type = header
        .get("meta")
        .and_then(|m| m.get("model"))
        .and_then(|m| m.get("model_type"))
        .and_then(Value::as_str);
    if let Some(mt) = model_type {
        if !mt.to_ascii_lowercase().starts_with("gemma4") {
            return Err(pack_err(format!(
                "meta.model.model_type {mt:?}가 gemma4 계열이 아니다"
            )));
        }
    }

    let expected = required_tensors(cfg);
    let mut present: BTreeMap<String, Vec<usize>> = BTreeMap::new();
    for name in file.tensor_names() {
        present.insert(name.clone(), tensor_shape(file, &name)?);
    }

    let mut missing = Vec::new();
    let mut mismatches = Vec::new();
    for (name, exp_shape) in &expected {
        match present.get(name) {
            None => missing.push(name.clone()),
            Some(actual) if actual != exp_shape => {
                mismatches.push((name.clone(), exp_shape.clone(), actual.clone()));
            }
            Some(_) => {}
        }
    }
    if !missing.is_empty() || !mismatches.is_empty() {
        let missing_sample: Vec<&str> = missing
            .iter()
            .take(5)
            .map(String::as_str)
            .collect();
        let mismatch_sample: Vec<String> = mismatches
            .iter()
            .take(3)
            .map(|(n, exp, act)| format!("{n} expected={exp:?} actual={act:?}"))
            .collect();
        return Err(pack_err(format!(
            "텐서 검증 실패(missing={}, shape_mismatch={}) missing_sample={missing_sample:?} mismatches={mismatch_sample:?}",
            missing.len(),
            mismatches.len()
        )));
    }
    Ok(())
}

/// 로드에 필수인 텐서 이름→shape.
///
/// KV 공유 소비층의 `k_proj`/`k_norm`/`v_proj`는 무시 대상이므로 필수 목록에서
/// 제외한다(파일에 있어도 스킵).
fn required_tensors(cfg: &Gemma4Config) -> BTreeMap<String, Vec<usize>> {
    let names = Gemma4TensorNames::new(cfg);
    let mut expected = names.expected_tensors(TensorFormat::Fitq1);
    if cfg.num_kv_shared_layers > 0 {
        for layer in 0..cfg.num_hidden_layers {
            if names.is_kv_shared_consumer(layer) {
                let prefix = format!("{LAYER_PREFIX}{layer}.");
                expected.remove(&format!("{prefix}self_attn.k_proj.weight"));
                expected.remove(&format!("{prefix}self_attn.k_norm.weight"));
                expected.remove(&format!("{prefix}self_attn.v_proj.weight"));
            }
        }
    }
    expected
}

fn tensor_shape(file: &FitqFileRef, name: &str) -> Result<Vec<usize>> {
    let rec = file
        .tensor(name)
        .map_err(|e| pack_err(format!("헤더 레코드 조회 실패: {e}")))?;
    let arr = rec
        .get("shape")
        .and_then(Value::as_array)
        .ok_or_else(|| pack_err(format!("텐서 {name} shape 누락")))?;
    arr.iter()
        .map(|v| {
            v.as_u64()
                .map(|n| n as usize)
                .ok_or_else(|| pack_err(format!("텐서 {name} shape 원소가 정수가 아니다")))
        })
        .collect()
}

fn decode_tensor(file: &FitqFileRef, name: &str) -> Result<(Vec<usize>, Vec<f32>)> {
    file.decode_tensor_weight(name)
        .map_err(|e| pack_err(format!("텐서 {name} 복원 실패: {e}")))
}

fn decode_linear(
    file: &FitqFileRef,
    name: &str,
    rows: usize,
    cols: usize,
) -> Result<Gemma4LinearBackend> {
    let (shape, weight) = decode_tensor(file, name)?;
    if shape != [rows, cols] {
        return Err(pack_err(format!(
            "텐서 {name} shape {shape:?} != [{rows}, {cols}]"
        )));
    }
    if weight.len() != rows.checked_mul(cols).unwrap_or(usize::MAX) {
        return Err(pack_err(format!(
            "텐서 {name} 값 개수 {} != {rows}×{cols}",
            weight.len()
        )));
    }
    Gemma4LinearBackend::from_dense_f32(rows, cols, weight)
        .map_err(|e| pack_err(format!("텐서 {name}: {e}")))
}

fn decode_vec(file: &FitqFileRef, name: &str, expected_len: usize) -> Result<Vec<f32>> {
    let (shape, weight) = decode_tensor(file, name)?;
    let numel = shape
        .iter()
        .try_fold(1usize, |acc, &d| acc.checked_mul(d))
        .ok_or_else(|| pack_err(format!("텐서 {name} shape 곱 오버플로")))?;
    if numel != expected_len || weight.len() != expected_len {
        return Err(pack_err(format!(
            "텐서 {name} shape {shape:?}/값 {}개가 기대 길이 {expected_len}와 불일치",
            weight.len()
        )));
    }
    Ok(weight)
}

#[cfg(test)]
mod tests {
    use super::super::model_cpu::test_support::*;
    use super::super::model_cpu::{Gemma4KvCache, Gemma4LayerWeights};
    use super::super::weights::Gemma4Linear;
    use super::*;

    fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
        assert_eq!(a.len(), b.len());
        a.iter()
            .zip(b.iter())
            .map(|(x, y)| (x - y).abs())
            .fold(0.0f32, f32::max)
    }

    fn load_and_compare(kind: SynthKind, seed: u64, prompt: &[u32]) {
        let cfg_json = synthetic_config_json(kind);
        let cfg = Gemma4Config::from_json_str(&cfg_json).unwrap();
        let reference = synthetic_model(&cfg, seed);
        let tensors = model_tensors(&reference, false);

        let fitq_path = temp_path("model", "fitq");
        let cfg_path = temp_path("config", "json");
        std::fs::write(&cfg_path, &cfg_json).unwrap();
        write_fitq_file(&tensors, &fitq_path);

        let loaded =
            Gemma4Fitq1Loader::load_from_files(&fitq_path, &cfg_path).expect("FITQ 로드");
        let mut ref_cache = Gemma4KvCache::new(&cfg).unwrap();
        let mut loaded_cache = Gemma4KvCache::new(&loaded.config).unwrap();
        let ref_logits = reference.prefill_tokens(&mut ref_cache, prompt).unwrap();
        let loaded_logits = loaded.prefill_tokens(&mut loaded_cache, prompt).unwrap();
        let diff = max_abs_diff(&ref_logits, &loaded_logits);
        assert!(diff <= 1e-5, "FITQ 로드 vs 원본 최대 오차 {diff}");
        // 생성 스텝까지 이어서 비교.
        let next = loaded.generate_greedy(&mut loaded_cache, &[prompt[0]], 2, &[]).unwrap();
        let next_ref = reference.generate_greedy(&mut ref_cache, &[prompt[0]], 2, &[]).unwrap();
        assert_eq!(next, next_ref);

        let _ = std::fs::remove_file(&fitq_path);
        let _ = std::fs::remove_file(&cfg_path);
    }

    #[test]
    fn fitq1_lazy_loader_dense2_matches_eager_and_dense() {
        let cfg_json = synthetic_config_json(SynthKind::Dense2);
        let cfg = Gemma4Config::from_json_str(&cfg_json).unwrap();
        let reference = synthetic_model(&cfg, 0xD3E5_1A02);
        let tensors = model_tensors(&reference, false);
        let fitq_path = temp_path("lazy_dense", "fitq");
        let cfg_path = temp_path("lazy_dense_cfg", "json");
        std::fs::write(&cfg_path, &cfg_json).unwrap();
        write_fitq_file(&tensors, &fitq_path);

        let eager = Gemma4Fitq1Loader::load_from_files(&fitq_path, &cfg_path).unwrap();
        let lazy = Gemma4Fitq1Loader::load_lazy_from_files(&fitq_path, &cfg_path).unwrap();
        assert_eq!(eager.config, lazy.config);

        let prompt = [4u32, 11, 2, 19, 7];
        let mut ref_cache = Gemma4KvCache::new(&cfg).unwrap();
        let mut eager_cache = Gemma4KvCache::new(&eager.config).unwrap();
        let mut lazy_cache = Gemma4KvCache::new(&lazy.config).unwrap();
        let ref_logits = reference.prefill_tokens(&mut ref_cache, &prompt).unwrap();
        let eager_logits = eager.prefill_tokens(&mut eager_cache, &prompt).unwrap();
        let lazy_logits = lazy.prefill_tokens(&mut lazy_cache, &prompt).unwrap();
        let d_eager = max_abs_diff(&ref_logits, &eager_logits);
        let d_lazy = max_abs_diff(&ref_logits, &lazy_logits);
        let d_ab = max_abs_diff(&eager_logits, &lazy_logits);
        assert!(d_eager <= 1e-5, "eager vs dense 최대 오차 {d_eager}");
        assert!(d_lazy <= 1e-5, "lazy vs dense 최대 오차 {d_lazy}");
        assert!(d_ab <= 1e-6, "lazy vs eager 최대 오차 {d_ab}");

        // 임베딩 행 조회(row_f32)도 eager와 비트 동일해야 한다.
        let mut eager_row = vec![0.0f32; cfg.hidden_size];
        let mut lazy_row = vec![0.0f32; cfg.hidden_size];
        for row in [0usize, 7, cfg.vocab_size - 1] {
            eager.embed_tokens.row_f32(row, &mut eager_row);
            lazy.embed_tokens.row_f32(row, &mut lazy_row);
            assert_eq!(eager_row, lazy_row, "embed row {row}");
        }

        let next_eager = eager
            .generate_greedy(&mut eager_cache, &[prompt[0]], 2, &[])
            .unwrap();
        let next_lazy = lazy
            .generate_greedy(&mut lazy_cache, &[prompt[0]], 2, &[])
            .unwrap();
        assert_eq!(next_eager, next_lazy);

        let _ = std::fs::remove_file(&fitq_path);
        let _ = std::fs::remove_file(&cfg_path);
    }

    #[test]
    fn fitq1_lazy_loader_moe2_skips_unselected_experts_and_matches_dense() {
        let cfg_json = synthetic_config_json(SynthKind::Moe2);
        let cfg = Gemma4Config::from_json_str(&cfg_json).unwrap();
        let reference = synthetic_model(&cfg, 0x260B_1A02);
        let tensors = model_tensors(&reference, false);
        let fitq_path = temp_path("lazy_moe", "fitq");
        let cfg_path = temp_path("lazy_moe_cfg", "json");
        std::fs::write(&cfg_path, &cfg_json).unwrap();
        write_fitq_file(&tensors, &fitq_path);

        let eager = Gemma4Fitq1Loader::load_from_files(&fitq_path, &cfg_path).unwrap();
        let lazy = Gemma4Fitq1Loader::load_lazy_from_files(&fitq_path, &cfg_path).unwrap();
        let top_k = cfg.top_k_experts.unwrap();

        // 로드 직후에는 어떤 선형 텐서도 디코드하지 않아야 한다.
        for layer in 0..cfg.num_hidden_layers {
            match &lazy.layers[layer] {
                Gemma4LayerWeights::Moe(m) => {
                    for e in 0..m.experts_gate_up.len() {
                        assert_eq!(m.experts_gate_up[e].fitq_lazy_decode_count(), Some(0));
                        assert_eq!(m.experts_down[e].fitq_lazy_decode_count(), Some(0));
                    }
                }
                _ => panic!("MoE 층이 아니다"),
            }
        }
        let lm_head = lazy.lm_head.as_ref().unwrap();
        assert_eq!(lm_head.fitq_lazy_decode_count(), Some(0));
        assert_eq!(lazy.embed_tokens.fitq_lazy_decode_count(), Some(0));

        let prompt = [4u32, 11, 2];
        let mut ref_cache = Gemma4KvCache::new(&cfg).unwrap();
        let mut eager_cache = Gemma4KvCache::new(&eager.config).unwrap();
        let mut lazy_cache = Gemma4KvCache::new(&lazy.config).unwrap();
        let ref_logits = reference.prefill_tokens(&mut ref_cache, &prompt).unwrap();
        let eager_logits = eager.prefill_tokens(&mut eager_cache, &prompt).unwrap();
        let lazy_logits = lazy.prefill_tokens(&mut lazy_cache, &prompt).unwrap();
        assert!(max_abs_diff(&ref_logits, &eager_logits) <= 1e-5);
        let d_lazy = max_abs_diff(&eager_logits, &lazy_logits);
        assert!(d_lazy <= 1e-6, "lazy vs eager 최대 오차 {d_lazy}");

        // 전문가 디코드 횟수 = 토큰 수 × top_k(층마다). 미선택 전문가는 정확히 0회.
        let mut any_unselected = false;
        for layer in 0..cfg.num_hidden_layers {
            match &lazy.layers[layer] {
                Gemma4LayerWeights::Moe(m) => {
                    let expected = (prompt.len() * top_k) as u64;
                    let mut sum_gu = 0u64;
                    let mut sum_down = 0u64;
                    let mut zeros = 0usize;
                    for e in 0..m.experts_gate_up.len() {
                        let c_gu = m.experts_gate_up[e].fitq_lazy_decode_count().unwrap();
                        let c_down = m.experts_down[e].fitq_lazy_decode_count().unwrap();
                        if c_gu == 0 && c_down == 0 {
                            zeros += 1;
                        }
                        sum_gu += c_gu;
                        sum_down += c_down;
                    }
                    assert_eq!(sum_gu, expected, "layer {layer} gate_up 디코드 합");
                    assert_eq!(sum_down, expected, "layer {layer} down 디코드 합");
                    assert!(zeros > 0, "layer {layer}: 8E/top{top_k}×{}토큰이면 미선택 전문가가 있어야 한다", prompt.len());
                    any_unselected = true;
                }
                _ => panic!("MoE 층이 아니다"),
            }
        }
        assert!(any_unselected);
        // prefill은 마지막 토큰에서만 로짓을 계산하므로 lm_head 디코드는 정확히 1회다.
        assert_eq!(
            lazy.lm_head.as_ref().unwrap().fitq_lazy_decode_count(),
            Some(1)
        );

        let _ = std::fs::remove_file(&fitq_path);
        let _ = std::fs::remove_file(&cfg_path);
    }

    #[test]
    fn prefill_tokens_runs_lm_head_once_and_matches_sequential_decode_bitwise() {
        let cfg_json = synthetic_config_json(SynthKind::Dense2);
        let cfg = Gemma4Config::from_json_str(&cfg_json).unwrap();
        let reference = synthetic_model(&cfg, 0xD3E5_1A09);
        let tensors = model_tensors(&reference, false);
        let fitq_path = temp_path("prefill_lm_once", "fitq");
        let cfg_path = temp_path("prefill_lm_once_cfg", "json");
        std::fs::write(&cfg_path, &cfg_json).unwrap();
        write_fitq_file(&tensors, &fitq_path);

        let lazy = Gemma4Fitq1Loader::load_lazy_from_files(&fitq_path, &cfg_path).unwrap();
        let lm_head = lazy.lm_head.as_ref().expect("lm_head");
        assert_eq!(lm_head.fitq_lazy_decode_count(), Some(0));

        let prompt = [4u32, 11, 2, 19, 7];
        let mut prefill_cache = Gemma4KvCache::new(&cfg).unwrap();
        let prefill_logits = lazy
            .prefill_tokens(&mut prefill_cache, &prompt)
            .unwrap();
        assert_eq!(
            lm_head.fitq_lazy_decode_count(),
            Some(1),
            "prefill은 프롬프트 길이와 무관하게 lm_head를 1회만 디코드해야 한다"
        );

        let mut seq_cache = Gemma4KvCache::new(&cfg).unwrap();
        let mut seq_logits = Vec::new();
        for &t in &prompt {
            seq_logits = lazy.decode_token(&mut seq_cache, t).unwrap();
        }
        assert_eq!(prefill_logits, seq_logits, "prefill vs 순차 decode 비트 동일");
        assert_eq!(
            lm_head.fitq_lazy_decode_count(),
            Some(1 + prompt.len() as u64)
        );
        assert_eq!(prefill_cache.pos(), seq_cache.pos());

        let _ = std::fs::remove_file(&fitq_path);
        let _ = std::fs::remove_file(&cfg_path);
    }

    #[test]
    fn fitq1_loader_dense2_matches_dense_f32_original() {
        load_and_compare(SynthKind::Dense2, 0xD3E5_0002, &[4, 11, 2, 19, 7]);
    }

    #[test]
    fn fitq1_loader_moe2_matches_dense_f32_original() {
        load_and_compare(SynthKind::Moe2, 0x260B_0002, &[4, 11, 2, 19, 7]);
    }

    #[test]
    fn fitq1_loader_kv_shared_skips_ignored_consumer_kv_tensors() {
        let cfg_json = synthetic_config_json(SynthKind::KvShare4);
        let cfg = Gemma4Config::from_json_str(&cfg_json).unwrap();
        let reference = synthetic_model(&cfg, 0xE4B_0004);
        // 소비층 k_proj/k_norm/v_proj 텐서가 파일에 유효한 shape로 존재해도 스킵해야 한다.
        let tensors = model_tensors(&reference, true);
        let fitq_path = temp_path("kvshare", "fitq");
        let cfg_path = temp_path("kvshare_cfg", "json");
        std::fs::write(&cfg_path, &cfg_json).unwrap();
        write_fitq_file(&tensors, &fitq_path);

        let loaded = Gemma4Fitq1Loader::load_from_files(&fitq_path, &cfg_path)
            .expect("KV sharing FITQ 로드");
        let prompt = [5u32, 6, 7, 8];
        let mut ref_cache = Gemma4KvCache::new(&cfg).unwrap();
        let mut loaded_cache = Gemma4KvCache::new(&loaded.config).unwrap();
        let a = reference.prefill_tokens(&mut ref_cache, &prompt).unwrap();
        let b = loaded.prefill_tokens(&mut loaded_cache, &prompt).unwrap();
        let diff = max_abs_diff(&a, &b);
        assert!(diff <= 1e-5, "KV sharing 로더 대조 최대 오차 {diff}");
        assert_eq!(loaded_cache.allocated_layers(), 2);

        let _ = std::fs::remove_file(&fitq_path);
        let _ = std::fs::remove_file(&cfg_path);
    }

    #[test]
    fn fitq1_loader_rejects_missing_or_mismatched_tensors() {
        let cfg_json = synthetic_config_json(SynthKind::Dense2);
        let cfg = Gemma4Config::from_json_str(&cfg_json).unwrap();
        let reference = synthetic_model(&cfg, 0xBAD_0001);
        let cfg_path = temp_path("bad_cfg", "json");
        std::fs::write(&cfg_path, &cfg_json).unwrap();

        // 필수 텐서 누락.
        let mut missing = model_tensors(&reference, false);
        missing.remove("lm_head.weight");
        let missing_path = temp_path("missing", "fitq");
        write_fitq_file(&missing, &missing_path);
        let err = Gemma4Fitq1Loader::load_from_files(&missing_path, &cfg_path).unwrap_err();
        let msg = format!("{err}");
        assert!(
            msg.contains("lm_head.weight") && msg.contains("검증 실패"),
            "누락 에러 메시지 부실: {msg}"
        );
        let _ = std::fs::remove_file(&missing_path);

        // 형상 불일치.
        let mut mismatched = model_tensors(&reference, false);
        let norm = "model.language_model.norm.weight";
        let (_, vals) = mismatched.remove(norm).unwrap();
        mismatched.insert(norm.to_string(), (vec![cfg.hidden_size + 1], vals));
        let mismatch_path = temp_path("mismatch", "fitq");
        write_fitq_file(&mismatched, &mismatch_path);
        let err = Gemma4Fitq1Loader::load_from_files(&mismatch_path, &cfg_path).unwrap_err();
        let msg = format!("{err}");
        assert!(
            msg.contains("shape_mismatch") && msg.contains("norm.weight"),
            "형상 에러 메시지 부실: {msg}"
        );
        let _ = std::fs::remove_file(&mismatch_path);
        let _ = std::fs::remove_file(&cfg_path);
    }
}
