//! Gemma-4 드래프터(DFlash2 31B·12B / z-lab DFlash 26B-A4B) FITQ 2.0 `fq4` 통합 실행(HD-P3-D).
//!
//! - [`Gemma4DFlashConfig`]: 세 출처 스키마(`dflash_config`(z-lab) / `dflash2_config`(LEGOSpec) /
//!   `speculators_config + transformer_layer_config`(vLLM speculators))를 1개 구조체로 정규화한다.
//! - [`Gemma4Drafter`]: `fitq_manifest.json` 드래프터를 공용 FITQ2 아레나로 적재하고, 선형은 공용 `fitq2_sm86`
//!   (RHT-128 + A8 → `mma_m16_fused`)로, 선형 사이 원소·norm·RoPE·어텐션은 `gemma4_dflash_sm86`의 `g4df_*`로 실행한다.
//!   conv(`attention_conv`/`mlp_conv`)·선택기(`candidate_selector`)는 텐서 유무로 자동 판별한다(z-lab은 둘 다 없음 →
//!   타깃 `lm_head` 로짓 argmax). 선택기 코드북 2개(BF16 256 MiB)는 핀 호스트(UVA)에 둔다.
//! - [`gemma4_spec_generate`]: 공용 루프(검증 M=K+1 → 수락 → 컨텍스트 갱신 + 드래프트, ctx/draft CUDA Graph).
//! - [`resolve_drafter_dir`]: `<모델>/drafter/fitq_manifest.json` 자동 감지.
//! - [`Gemma4DFlashRef`]: CPU f64 참조(같은 fq4 가중치 복원, GPU 커널과 독립 코드).

use std::path::{Path, PathBuf};
use std::time::Instant;

use ds_core::fitq2_pack::{decode_fq_matrix, Fitq2Pack, Fitq2Storage, Fitq2TensorMeta};
use ds_core::{EngineError, Result};
use serde_json::Value;

use crate::driver::{CudaDriver, CudaGraphExec, DeviceBuf, PinnedBuf, StreamCaptureMode};
use crate::fitq2_exec::Fitq2Kernels;
use crate::fitq2_weights::{plan_gpu_slabs, Fitq2ArenaIndex, Fitq2GpuArena, Fitq2ProjBinding};
use crate::gemma4_gpu_exec::Gemma4GpuExec;
use crate::gemma4_kernels::{Gemma4Kernels, Gemma4LaunchPlan};
use crate::qwen4_gpu_exec::kargs;

/// 실행기 오류는 다른 GPU 실행기와 같이 문자열로 전달한다(`ds_core::Result`와 구별).
type R<T> = std::result::Result<T, String>;

/// 드래프트 최대 블록 행 수(앵커 1 + 드래프트 최대 15). 실제 실행 크기는 [`Gemma4DrafterOpts::run_block`](8 또는 16).
pub const G4DF_BLOCK: usize = 16;
/// 라운드당 최대 드래프트 수(Spec 최대 15).
pub const G4DF_DRAFTS: usize = G4DF_BLOCK - 1;
/// 타깃 탭 최대 개수(DFlash2 5, z-lab DFlash 6).
pub const G4DF_MAX_TAPS: usize = 8;
/// 창 없는(전체 어텐션) 층의 기본 문맥 상한(`HD_DF_WINDOW`). 링 셀 = 최대 창 + 64.
pub const G4DF_FULL_WINDOW_CAP: usize = 4096;
/// 프리필 꼬리 탭 캡처 기본 상한(행). 이보다 앞 위치는 드래프터 문맥에서 가린다(수락률에만 영향).
pub const G4DF_TAP_ROWS: usize = 2048;
/// 초장문(max_ctx > 64K)에서는 KV가 VRAM을 지배하므로 탭 버퍼를 256행으로 줄인다.
pub const G4DF_TAP_ROWS_LONG: usize = 256;
const TOPK_CHUNKS: usize = 32;
const TOPK_PART_STRIDE: usize = 34;
/// 메타 = {s, ctx_pos0, anchor, k_acc, ctx_start, 0, 0, 0}(i32). dflash2 선택기 커널은 `params[2]` = 앵커를 읽는다.
const META_INTS: usize = 8;
/// FITQ2 split-K 목표 CTA 수(타깃 `fitq2_linears`와 같은 값)와 타일 카운터 수.
const TARGET_CTAS: u32 = 126;
pub(crate) const COUNTER_TILES: u32 = 1024;
/// FITQ2 split-K 부분합 작업 공간.
pub(crate) const WORK_BYTES: usize = 16 << 20;
const PRED: &str = "candidate_selector.predecessor_codebook";
const SUCC: &str = "candidate_selector.successor_codebook";

fn cfg_err(msg: impl Into<String>) -> EngineError {
    EngineError::InvalidConfig(format!("gemma4 dflash: {}", msg.into()))
}

/// 드래프터 MLP 활성 함수.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Gemma4DFlashAct {
    SiLU,
    GeluTanh,
}

/// 정규화된 Gemma-4 드래프터 설정(3종 공통 1개 구조체).
#[derive(Debug, Clone, PartialEq)]
pub struct Gemma4DFlashConfig {
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub head_dim: usize,
    pub vocab_size: usize,
    /// 학습 블록 크기(z-lab 16, DFlash2 8). 실행은 기본적으로 이 값을 따르며 최대 [`G4DF_BLOCK`]행이다.
    pub block_size: usize,
    /// conv 그룹 크기(conv 없는 z-lab은 0).
    pub conv_group_size: usize,
    /// 선택기 랭크·후보 수(선택기 없는 z-lab은 0).
    pub selector_rank: usize,
    pub selector_top_k: usize,
    pub mask_token_id: usize,
    /// 타깃 탭 층(가변 개수, fc 입력 = 개수 × H).
    pub target_layer_ids: Vec<usize>,
    pub num_target_layers: Option<usize>,
    pub hidden_act: Gemma4DFlashAct,
    pub rope_theta: f64,
    pub partial_rotary_factor: f64,
    pub sliding_window: Option<usize>,
    /// 층별 창 사용(`layer_types`의 `sliding_attention`). 없으면 `sliding_window` 유무로 전 층 동일.
    pub layer_sliding: Vec<bool>,
    pub is_causal: bool,
    pub final_logit_softcapping: Option<f32>,
    /// `selector_softcap_mode == "after_correction"`: softcap을 선택기 보정 뒤에 적용(단조라 경로 선택 무관).
    pub selector_softcap_after: bool,
    /// speculators(vLLM 은닉 추출) 스키마: 탭 L = 층 L에 들어가는 잔차(= 층 L-1 출력), 임베딩 = 원시 `embed_tokens`
    /// (Gemma `sqrt(H)` 정규화 없음). dflash/dflash2(HF) 스키마는 층 L 출력 + 타깃 스케일 임베딩.
    pub vllm_hidden: bool,
    pub rms_norm_eps: f64,
}

/// 우선순위 순으로 여러 JSON 객체에서 키를 찾는다(`null`은 부재로 취급).
struct Lookup<'a>(Vec<&'a Value>);

impl<'a> Lookup<'a> {
    fn get(&self, key: &str) -> Option<&'a Value> {
        self.0.iter().find_map(|v| v.get(key).filter(|x| !x.is_null()))
    }
    fn usize_opt(&self, key: &str) -> Result<Option<usize>> {
        match self.get(key) {
            None => Ok(None),
            Some(v) => v
                .as_u64()
                .map(|n| Some(n as usize))
                .ok_or_else(|| cfg_err(format!("{key} 정수 아님: {v}"))),
        }
    }
    fn usize(&self, key: &str) -> Result<usize> {
        self.usize_opt(key)?.ok_or_else(|| cfg_err(format!("필수 키 누락: {key}")))
    }
    fn f64_opt(&self, key: &str) -> Option<f64> {
        self.get(key).and_then(Value::as_f64)
    }
}

impl Gemma4DFlashConfig {
    /// `config.json`(필수)과 선택 메타 JSON 값으로 정규화한다.
    pub fn from_values(config: &Value, meta: Option<&Value>) -> Result<Self> {
        let null = Value::Null;
        let mut objs = Vec::new();
        for root in std::iter::once(config).chain(meta) {
            for sub in ["dflash_config", "dflash2_config", "transformer_layer_config"] {
                if let Some(v) = root.get(sub) {
                    objs.push(v);
                }
            }
            objs.push(root);
        }
        let l = Lookup(objs);
        let rope = Lookup(
            l.0.iter()
                .map(|v| v.get("rope_parameters").unwrap_or(&null))
                .chain(l.0.iter().copied())
                .collect(),
        );
        let ids_v = l
            .get("target_layer_ids")
            .or_else(|| l.get("aux_hidden_state_layer_ids"))
            .and_then(Value::as_array)
            .ok_or_else(|| cfg_err("target_layer_ids 누락"))?;
        let target_layer_ids = ids_v
            .iter()
            .map(|v| v.as_u64().map(|n| n as usize).ok_or_else(|| cfg_err("target_layer_ids 원소 정수 아님")))
            .collect::<Result<Vec<_>>>()?;
        let hidden_act = match l.get("hidden_act").and_then(Value::as_str).unwrap_or("silu") {
            "silu" | "swish" => Gemma4DFlashAct::SiLU,
            "gelu_pytorch_tanh" | "gelu_tanh" => Gemma4DFlashAct::GeluTanh,
            other => return Err(cfg_err(format!("hidden_act 미지원: {other}"))),
        };
        // speculators는 `sliding_window_non_causal`, dflash는 `is_causal`. 둘 다 없으면 블록 확산 기본(비인과).
        let is_causal = match (
            l.get("is_causal").and_then(Value::as_bool),
            l.get("sliding_window_non_causal").and_then(Value::as_bool),
        ) {
            (Some(c), _) => c,
            (None, Some(nc)) => !nc,
            (None, None) => false,
        };
        let vocab_size = l.usize_opt("vocab_size")?.map_or_else(|| l.usize("draft_vocab_size"), Ok)?;
        let num_hidden_layers = l.usize("num_hidden_layers")?;
        let sliding_window = l.usize_opt("sliding_window")?;
        let layer_sliding = match l.get("layer_types").and_then(Value::as_array) {
            Some(t) if t.len() == num_hidden_layers => {
                t.iter().map(|x| x.as_str() == Some("sliding_attention") && sliding_window.is_some()).collect()
            }
            _ => vec![sliding_window.is_some(); num_hidden_layers],
        };
        if let Some(k) = l.usize_opt("conv_kernel_size")? {
            if k != 2 {
                return Err(cfg_err("conv_kernel_size != 2"));
            }
        }
        let c = Self {
            hidden_size: l.usize("hidden_size")?,
            intermediate_size: l.usize("intermediate_size")?,
            num_hidden_layers,
            num_attention_heads: l.usize("num_attention_heads")?,
            num_key_value_heads: l.usize("num_key_value_heads")?,
            head_dim: l.usize("head_dim")?,
            vocab_size,
            block_size: l.usize("block_size")?,
            conv_group_size: l.usize_opt("conv_group_size")?.unwrap_or(0),
            selector_rank: l.usize_opt("selector_rank")?.unwrap_or(0),
            selector_top_k: l.usize_opt("selector_top_k")?.unwrap_or(0),
            mask_token_id: l.usize("mask_token_id")?,
            target_layer_ids,
            num_target_layers: l.usize_opt("num_target_layers")?,
            hidden_act,
            rope_theta: rope.f64_opt("rope_theta").ok_or_else(|| cfg_err("rope_theta 누락"))?,
            partial_rotary_factor: rope.f64_opt("partial_rotary_factor").unwrap_or(1.0),
            sliding_window,
            layer_sliding,
            is_causal,
            final_logit_softcapping: l.f64_opt("final_logit_softcapping").map(|x| x as f32),
            selector_softcap_after: l.get("selector_softcap_mode").and_then(Value::as_str) == Some("after_correction"),
            vllm_hidden: config.get("speculators_config").is_some() || config.get("speculators_model_type").is_some(),
            rms_norm_eps: l.f64_opt("rms_norm_eps").unwrap_or(1e-6),
        };
        c.validate()?;
        Ok(c)
    }

    /// 디렉터리의 `config.json`을 읽어 정규화한다.
    pub fn from_dir(dir: &Path) -> Result<Self> {
        let p = dir.join("config.json");
        let s = std::fs::read_to_string(&p).map_err(|e| cfg_err(format!("{} 읽기 실패: {e}", p.display())))?;
        let v: Value = serde_json::from_str(&s).map_err(|e| cfg_err(format!("{} JSON 오류: {e}", p.display())))?;
        Self::from_values(&v, None)
    }

    /// 구조 불변식(GPU 커널 계약 포함).
    pub fn validate(&self) -> Result<()> {
        let chk = |ok: bool, msg: &str| if ok { Ok(()) } else { Err(cfg_err(msg)) };
        chk(self.num_hidden_layers > 0, "num_hidden_layers == 0")?;
        chk(matches!(self.head_dim, 128 | 256), "head_dim은 128|256")?;
        chk(
            self.num_key_value_heads > 0
                && self.num_attention_heads % self.num_key_value_heads == 0
                && (self.num_attention_heads / self.num_key_value_heads) % 2 == 0,
            "GQA 헤드 비율은 짝수 배여야 한다(어텐션 MMA m-타일 = 헤드 2 × 블록 8행)",
        )?;
        chk((8..=16).contains(&self.block_size), "block_size 범위(8..=16)")?;
        chk(self.mask_token_id < self.vocab_size, "mask_token_id >= vocab_size")?;
        chk((1..=G4DF_MAX_TAPS).contains(&self.target_layer_ids.len()), "탭 층 수 범위(1..=8)")?;
        chk(self.target_layer_ids.windows(2).all(|w| w[0] < w[1]), "target_layer_ids 단조 증가 아님")?;
        chk(self.conv_group_size == 0 || self.hidden_size % self.conv_group_size == 0, "hidden_size % conv_group_size != 0")?;
        chk(self.selector_top_k <= 16 && self.selector_top_k <= self.selector_rank.max(16), "selector_top_k 범위")?;
        chk(
            self.partial_rotary_factor > 0.0 && self.partial_rotary_factor <= 1.0,
            "partial_rotary_factor 범위",
        )?;
        if let Some(n) = self.num_target_layers {
            chk(self.target_layer_ids.iter().all(|&t| t < n), "target_layer_ids >= num_target_layers")?;
        }
        Ok(())
    }

    pub fn q_dim(&self) -> usize {
        self.num_attention_heads * self.head_dim
    }
    pub fn kv_dim(&self) -> usize {
        self.num_key_value_heads * self.head_dim
    }
    /// 동적 conv 커널 투영 출력 차원(`2 · K · H / G`, K = 2). conv 없으면 0.
    pub fn conv_dyn_dim(&self) -> usize {
        if self.conv_group_size == 0 {
            0
        } else {
            4 * self.hidden_size / self.conv_group_size
        }
    }
}

/// 페어링 검증에 필요한 타깃 Gemma-4 치수.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Gemma4TargetDims {
    pub hidden_size: usize,
    pub vocab_size: usize,
    pub num_hidden_layers: usize,
}

impl Gemma4DFlashConfig {
    /// 타깃 페어링 계약 검증.
    pub fn check_target(&self, t: &Gemma4TargetDims) -> R<()> {
        if self.hidden_size != t.hidden_size || self.vocab_size != t.vocab_size {
            return Err(format!(
                "페어링 불일치: drafter H {} V {} != target H {} V {}",
                self.hidden_size, self.vocab_size, t.hidden_size, t.vocab_size
            ));
        }
        if let Some(&bad) = self.target_layer_ids.iter().find(|&&id| id >= t.num_hidden_layers) {
            return Err(format!("페어링 불일치: target_layer_id {bad} >= 타깃 층 수 {}", t.num_hidden_layers));
        }
        if let Some(n) = self.num_target_layers.filter(|&n| n != t.num_hidden_layers) {
            return Err(format!("페어링 불일치: num_target_layers {n} != {}", t.num_hidden_layers));
        }
        Ok(())
    }
}

/// CPU 참조: BF16 비트 → f32.
#[inline]
pub fn bf16_to_f32(bits: u16) -> f32 {
    f32::from_bits(u32::from(bits) << 16)
}

/// CPU 참조: 드래프터 MLP 활성.
#[inline]
pub fn act_ref(act: Gemma4DFlashAct, x: f32) -> f32 {
    match act {
        Gemma4DFlashAct::SiLU => x / (1.0 + (-x).exp()),
        Gemma4DFlashAct::GeluTanh => {
            let c = (2.0f32 / std::f32::consts::PI).sqrt();
            0.5 * x * (1.0 + (c * (x + 0.044_715 * x * x * x)).tanh())
        }
    }
}

// ═════════════════════════════ 자동 감지 · 공용 판정 ═════════════════════════════

/// 드래프터 디렉터리 결정(대표 확정 HF 패키징 규칙): 명시 `--drafter-path`가 최우선, 아니면 비활성화
/// (`HD_DRAFTER=0`/`--no-drafter`)가 아닐 때 `<모델>/drafter/fitq_manifest.json`이 있으면 `<모델>/drafter`.
/// 모델 경로가 파일(`model.fitq`)이면 그 부모 디렉터리를 기준으로 한다.
pub fn resolve_drafter_dir(model: &Path, explicit: Option<&Path>, disabled: bool) -> Option<PathBuf> {
    if let Some(p) = explicit {
        return Some(p.to_path_buf());
    }
    if disabled {
        return None;
    }
    let base = if model.is_file() {
        match model.parent() {
            Some(p) if !p.as_os_str().is_empty() => p.to_path_buf(),
            _ => PathBuf::from("."),
        }
    } else {
        model.to_path_buf()
    };
    let dir = base.join("drafter");
    dir.join("fitq_manifest.json").is_file().then_some(dir)
}

/// `HD_DRAFTER` 환경 변수: `0`/`off`/`false`면 자동 감지를 끈다.
pub fn drafter_env_disabled(v: Option<&str>) -> bool {
    matches!(v.map(str::trim), Some("0") | Some("off") | Some("false") | Some("OFF") | Some("FALSE"))
}

/// 검증 창 `[root, d1..]`과 타깃 argmax `g`로 수락 길이 k(1..=창 길이)를 구한다. 보너스 = `g[k-1]`.
pub fn accept_len(window: &[u32], g: &[u32]) -> usize {
    let mut a = 0usize;
    while a + 1 < window.len() && a < g.len() && g[a] == window[a + 1] {
        a += 1;
    }
    a + 1
}

/// 호스트 argmax(첫 최댓값): `argmax_f32_kernel`과 같은 규칙. 엄격 `>`와 초기값 -inf라 NaN은 비교가 거짓이 되어
/// -inf처럼 건너뛰고, 전부 -inf/NaN이면 0이다(원소별 NaN 분기 없이 같은 결과).
pub fn argmax_first(v: &[f32]) -> u32 {
    let mut best = 0usize;
    let mut bv = f32::NEG_INFINITY;
    for (i, &x) in v.iter().enumerate() {
        if x > bv {
            bv = x;
            best = i;
        }
    }
    best as u32
}

/// 프리필 탭 행 기본값(max_ctx 기준).
pub fn default_tap_rows(max_ctx: usize) -> usize {
    if max_ctx > 65_536 {
        G4DF_TAP_ROWS_LONG
    } else {
        G4DF_TAP_ROWS
    }
}

fn env_flag(name: &str) -> Option<bool> {
    std::env::var(name).ok().and_then(|v| match v.trim() {
        "1" | "on" | "true" => Some(true),
        "0" | "off" | "false" => Some(false),
        _ => None,
    })
}

fn env_usize(name: &str) -> Option<usize> {
    std::env::var(name).ok().and_then(|v| v.trim().parse().ok())
}

/// 드래프터 수치 계약(설정 + 수락률 실험용 환경 변수 덮어쓰기).
#[derive(Clone, Debug, PartialEq)]
pub struct Gemma4DrafterOpts {
    /// 블록 내부 인과 여부(`HD_DF_CAUSAL`).
    pub causal: bool,
    /// 층별 어텐션 창(위치 수). 창 층 = `sliding_window`, 전체 층 = min(max_ctx, `HD_DF_WINDOW`=4096).
    pub windows: Vec<usize>,
    /// 선택기 전에 로짓에 적용할 softcap(`HD_DF_SOFTCAP`, 선택기 있을 때만 의미).
    pub softcap: Option<f32>,
    /// 타깃 탭 층(`target_layer_ids - HD_DF_TAP_SHIFT`).
    pub tap_layers: Vec<usize>,
    /// 임베딩에 타깃과 같은 `sqrt(H)`를 곱하는가(`HD_DF_EMB_SCALE`).
    pub emb_scale: bool,
    /// 프리필 꼬리 탭 행(`HD_DF_TAP_ROWS`).
    pub tap_rows: usize,
    /// 실행 블록 크기(`8` 또는 `16`, 기본 `c.block_size` 기준, `HD_DF_BLOCK=8|16`으로 덮어씀).
    pub run_block: usize,
}

impl Gemma4DrafterOpts {
    /// 설정 기본값: 인과 = `is_causal`, 창 = `layer_types`·`sliding_window`, softcap = 설정값이 있고
    /// `after_correction`이 아닐 때, 탭·임베딩 = 스키마 규약([`Gemma4DFlashConfig::vllm_hidden`]).
    pub fn from_config(c: &Gemma4DFlashConfig, max_ctx: usize) -> R<Self> {
        let full = env_usize("HD_DF_WINDOW").unwrap_or(G4DF_FULL_WINDOW_CAP).min(max_ctx.max(1));
        let windows = c.layer_sliding.iter().map(|&sl| if sl { c.sliding_window.unwrap_or(full) } else { full }).collect();
        let cap_default = c.final_logit_softcapping.filter(|_| !c.selector_softcap_after);
        let softcap = match env_flag("HD_DF_SOFTCAP") {
            Some(true) => Some(c.final_logit_softcapping.unwrap_or(30.0)),
            Some(false) => None,
            None => cap_default,
        };
        let shift = env_usize("HD_DF_TAP_SHIFT").unwrap_or(usize::from(c.vllm_hidden));
        let tap_layers = c
            .target_layer_ids
            .iter()
            .map(|t| t.checked_sub(shift).ok_or("HD_DF_TAP_SHIFT가 탭 층보다 크다"))
            .collect::<std::result::Result<Vec<_>, _>>()?;
        // 설정 파일의 블록 크기를 따르며 명시한 실행 크기는 모델 한도 안에서만 적용한다.
        let run_block = env_usize("HD_DF_BLOCK")
            .filter(|&b| b == 8 || b == 16)
            .unwrap_or(c.block_size)
            .min(c.block_size);
        let run_block = if run_block >= 16 { 16 } else { 8 };
        Ok(Self {
            causal: env_flag("HD_DF_CAUSAL").unwrap_or(c.is_causal),
            windows,
            softcap,
            tap_layers,
            emb_scale: env_flag("HD_DF_EMB_SCALE").unwrap_or(!c.vllm_hidden),
            tap_rows: env_usize("HD_DF_TAP_ROWS").unwrap_or(default_tap_rows(max_ctx)).clamp(run_block, 65536),
            run_block,
        })
    }

    /// 링 셀 수: 최대 창 + 64(블록 최대 16행이 가시 문맥을 덮어쓰지 않음), 16의 배수(V 전치 링의 MMA 2원소 연속).
    pub fn ring_cells(&self) -> usize {
        (self.windows.iter().copied().max().unwrap_or(0) + 64).next_multiple_of(16)
    }

    /// 어텐션 키 분할 수(그리드 y, 그래프 고정): 최대 창 256위치당 1, 4..=16.
    pub fn attn_splits(&self) -> usize {
        ((self.windows.iter().copied().max().unwrap_or(0) + self.run_block) / 256).clamp(4, 16)
    }
}

/// RoPE `inv_freq[i] = 1 / theta^(2i/HD)`(f32, 타깃 `gemma4_rope`·HF와 같은 식)와 회전 쌍 수
/// (`floor(partial·HD)/2`, proportional은 나머지 쌍 항등).
pub fn rope_inv_freq(c: &Gemma4DFlashConfig) -> (Vec<f32>, usize) {
    let hd = c.head_dim;
    let theta = c.rope_theta as f32;
    let inv: Vec<f32> = (0..hd / 2).map(|i| 1.0 / theta.powf((2 * i) as f32 / hd as f32)).collect();
    let pairs = (((c.partial_rotary_factor * hd as f64).floor() as usize) / 2).min(hd / 2);
    (inv, pairs)
}

// ═════════════════════════════ FITQ2 텐서 바인딩 ═════════════════════════════

/// conv 텐서(DFlash2만): 층별 base 커널 BF16 [2,2,H] 2개와 kernel projection 2개.
struct DfConv {
    attn_base: u64,
    mlp_base: u64,
    attn_kproj: Fitq2ProjBinding,
    mlp_kproj: Fitq2ProjBinding,
}

struct DfLayer {
    input_ln: u64,
    post_ln: u64,
    q_norm: u64,
    k_norm: u64,
    conv: Option<DfConv>,
    q: Fitq2ProjBinding,
    k: Fitq2ProjBinding,
    v: Fitq2ProjBinding,
    o: Fitq2ProjBinding,
    gate: Fitq2ProjBinding,
    up: Fitq2ProjBinding,
    down: Fitq2ProjBinding,
}

/// 선택기(DFlash2만): hidden projection + 코드북 2개(핀 호스트 또는 VRAM 주소).
struct DfSelector {
    hproj: Fitq2ProjBinding,
    pred: u64,
    succ: u64,
}

fn is_codebook(name: &str) -> bool {
    name == PRED || name == SUCC
}

/// HD-P3-B3 하이브리드 SVD 드래프트 헤드(`lmhead_svd512.bin` DS86SVD2 + FITQ2 plain8 타깃 lm_head).
/// core(0..core)·special(spec_start..vocab)은 원본 헤드 정확, tail은 U·(Vt·x) 근사 → 청크별 상위 16 후보만 정확 재평가.
struct DfSvd<'d> {
    core: Fitq2ProjBinding,
    spec: Fitq2ProjBinding,
    vt: Fitq2ProjBinding,
    u: Fitq2ProjBinding,
    lm_streams: u64,
    lm_srow: u64,
    spec_start: u32,
    tail: u32,
    core_out: u64,
    spec_out: u64,
    z: u64,
    approx: u64,
    cand_ids: u64,
    cand_v: u64,
    chunks: usize,
    _keep: Vec<DeviceBuf<'d>>,
}

/// 스크리닝 청크 수 기본값(청크당 상위 16 → 행당 후보 16·청크). `HD_SVD_CHUNKS`로 덮어쓴다(실측용).
const SVD_CHUNKS: usize = 32;

fn svd_chunks() -> usize {
    std::env::var("HD_SVD_CHUNKS").ok().and_then(|v| v.parse().ok()).filter(|&n: &usize| (1..=256).contains(&n)).unwrap_or(SVD_CHUNKS)
}
/// SVD 적재 뒤에도 남겨 둘 여유 VRAM(256K + 2048행처럼 빠듯하면 원본 헤드로 둔다 — VRAM 비회귀).
const SVD_FREE_RESERVE: u64 = 1 << 30;

/// 기본 OFF(`HD_DRAFT_SVD=1`일 때만). 31B 실물에서 rank-512 근사가 tail 행 코사인 0.49에 그쳐 참 상위 토큰을
/// 후보 4096/행으로도 놓쳤다(τ 5.93 → 4.98~5.19, 드래프트 −1.25 ms보다 손실이 커 Spec 순감). 후보 재평가·병합은
/// 정확 스크리닝 진단에서 τ가 원본과 같았다. 파일·타깃 헤드 규격이 맞고 여유 VRAM이 충분할 때만 적재한다.
fn load_svd_head<'d>(drv: &'d CudaDriver, ex: &Gemma4GpuExec<'d>, vocab: usize, nd: usize) -> R<Option<DfSvd<'d>>> {
    if !matches!(std::env::var("HD_DRAFT_SVD").ok().as_deref().map(str::trim), Some("1") | Some("on") | Some("true")) {
        return Ok(None);
    }
    let dir = ex.model_path();
    let path = dir.join("lmhead_svd512.bin");
    if !dir.is_dir() || !path.is_file() {
        return Ok(None);
    }
    let Some(lm) = ex.lm_head().binding() else { return Ok(None) };
    if lm.code_id != ds_core::fitq2_pack::FQ2_CODE_PLAIN8 || lm.rot_out != 1 || lm.n as usize != vocab {
        return Ok(None);
    }
    let bytes = std::fs::read(&path).map_err(|e| format!("{} 읽기 실패: {e}", path.display()))?;
    let u = |o: usize| u32::from_le_bytes([bytes[o], bytes[o + 1], bytes[o + 2], bytes[o + 3]]);
    if bytes.len() < 64 || &bytes[0..8] != b"DS86SVD2" {
        eprintln!("[g4-svd] DS86SVD2 형식이 아니어서 원본 헤드를 쓴다: {}", path.display());
        return Ok(None);
    }
    let (fv, padded, k, rank, core, spec_start) = (u(8), u(12), u(16), u(20), u(56), u(60));
    let tail = spec_start.wrapping_sub(core);
    let ok = fv as usize == vocab && k == lm.k && rank > 0 && rank % 128 == 0 && core % 128 == 0 && core > 0
        && spec_start > core && spec_start % 128 == 0 && (fv - spec_start) % 128 == 0 && padded == tail && padded % 128 == 0;
    if !ok {
        eprintln!("[g4-svd] 규격 불일치(k={k} core={core} spec={spec_start} tail={padded} rank={rank}) → 원본 헤드");
        return Ok(None);
    }
    let a64 = |n: usize| (n + 63) & !63;
    let (rk, pt) = (rank as usize, padded as usize);
    let off_vt = 64usize;
    let off_vts = off_vt + a64(rk * k as usize);
    let off_u = off_vts + a64(rk * 2);
    let off_us = off_u + a64(pt * rk);
    if bytes.len() < off_us + a64(pt * 2) {
        eprintln!("[g4-svd] 파일 길이 부족 → 원본 헤드");
        return Ok(None);
    }
    let spec_n = fv - spec_start;
    let n_cand = svd_chunks() * 16;
    let f32s = |o: usize, n: usize| -> Vec<u8> {
        (0..n).flat_map(|i| ds_core::fitq2_pack::f16_to_f32(u16::from_le_bytes([bytes[o + 2 * i], bytes[o + 2 * i + 1]])).to_le_bytes()).collect()
    };
    let need = (rk * k as usize + pt * rk + (rk + pt) * 4
        + 4 * nd * (core as usize + spec_n as usize + rk + pt + 2 * n_cand)) as u64;
    let (free, _) = drv.mem_get_info().map_err(s)?;
    if free < need + SVD_FREE_RESERVE {
        eprintln!("[g4-svd] 여유 VRAM {:.2} GiB < 필요 {:.2} + 예약 1 GiB → 원본 헤드", free as f64 / (1u64 << 30) as f64, need as f64 / (1u64 << 30) as f64);
        return Ok(None);
    }
    let st = ex.stream();
    let mut keep = Vec::new();
    let mut up = |data: &[u8]| -> R<u64> {
        let b = drv.mem_alloc(data.len().max(256)).map_err(|e| format!("SVD 헤드 할당 실패: {e}"))?;
        drv.memcpy_h2d_async_at(b.as_raw(), data, st).map_err(s)?;
        st.synchronize().map_err(s)?;
        let p = b.as_raw();
        keep.push(b);
        Ok(p)
    };
    let vt_u8 = up(&bytes[off_vt..off_vt + rk * k as usize])?;
    let vt_sr = up(&f32s(off_vts, rk))?;
    let u_u8 = up(&bytes[off_u..off_u + pt * rk])?;
    let u_sr = up(&f32s(off_us, pt))?;
    let mut alloc = |n: usize| -> R<u64> {
        let b = drv.mem_alloc(n.max(256)).map_err(|e| format!("SVD 헤드 버퍼 할당 실패: {e}"))?;
        let p = b.as_raw();
        keep.push(b);
        Ok(p)
    };
    let core_out = alloc(4 * nd * core as usize)?;
    let spec_out = alloc(4 * nd * spec_n as usize)?;
    let z = alloc(4 * nd * rk)?;
    let approx = alloc(4 * nd * pt)?;
    let cand_ids = alloc(4 * nd * n_cand)?;
    let cand_v = alloc(4 * nd * n_cand)?;
    let core_b = Fitq2ProjBinding { n: core, ..lm };
    let spec_b = Fitq2ProjBinding {
        n: spec_n,
        streams: lm.streams + spec_start as u64 * lm.k as u64,
        s_row: lm.s_row + spec_start as u64 * 4,
        ..lm
    };
    let vt = Fitq2ProjBinding { n: rank, streams: vt_u8, s_row: vt_sr, ..lm };
    let ub = Fitq2ProjBinding { n: padded, k: rank, streams: u_u8, s_row: u_sr, sign_in: 0, rot_in: 1, ..lm };
    eprintln!(
        "[g4-svd] 하이브리드 드래프트 헤드: core {core} + special {spec_n}(정확) + tail {padded}(rank {rank}, 후보 {n_cand}/행), VRAM {:.1} MiB",
        need as f64 / (1u64 << 20) as f64
    );
    Ok(Some(DfSvd {
        core: core_b, spec: spec_b, vt, u: ub, lm_streams: lm.streams, lm_srow: lm.s_row, spec_start, tail: padded,
        core_out, spec_out, z, approx, cand_ids, cand_v, chunks: n_cand / 16, _keep: keep,
    }))
}

/// 코드북 핀 호스트(UVA) 분리 여부(`HD_DF_CB_HOST`, 기본 켬).
/// `HD_DRAFT_LMHEAD_FQ4=<폴더>`(기본 OFF): 드래프트 헤드용 FITQ2 `lm_head.weight`(packed fq, `[V, H]`, rot_out 1)를
/// 별도 아레나에 적재한다. 드래프트 로짓만 바뀌고 타깃 검증 `lm_head`는 그대로라 출력 토큰은 AR과 같다.
fn load_lmhead_fq4<'d>(drv: &'d CudaDriver, vocab: usize, h: usize) -> R<Option<(Fitq2GpuArena<'d>, Fitq2ProjBinding)>> {
    let Some(dir) = std::env::var_os("HD_DRAFT_LMHEAD_FQ4").filter(|v| !v.is_empty()) else { return Ok(None) };
    let name = "lm_head.weight";
    let pack = Fitq2Pack::open(Path::new(&dir)).map_err(s)?;
    if !matches!(pack.tensor(name).map(|t| &t.storage), Some(Fitq2Storage::Packed { .. })) {
        return Err(format!("HD_DRAFT_LMHEAD_FQ4: {name}이 FITQ2 packed(fq)가 아니다"));
    }
    let all = |_: &str, _: &Fitq2TensorMeta| true;
    pack.populate_read();
    let arena = Fitq2GpuArena::load_on_current_ctx(drv, &pack, &all)?;
    let plans = plan_gpu_slabs(&pack, &all)?;
    let bases: Vec<u64> = arena.slab_summaries().iter().map(|x| x.base_ptr).collect();
    let p = Fitq2ArenaIndex::build(&pack, &plans, &bases)?.proj_binding(name)?;
    if (p.n as usize, p.k as usize) != (vocab, h) || p.rot_out != 1 || !matches!(p.rot_in, 1 | 128) || p.k % 128 != 0 {
        return Err(format!("HD_DRAFT_LMHEAD_FQ4: [{}, {}] rot {}/{} ≠ [{vocab}, {h}] rot_out 1", p.n, p.k, p.rot_in, p.rot_out));
    }
    Ok(Some((arena, p)))
}

fn codebook_on_host() -> bool {
    env_flag("HD_DF_CB_HOST").unwrap_or(true)
}

fn resident_pred(cb_host: bool) -> impl Fn(&str, &Fitq2TensorMeta) -> bool {
    move |name, _| !(cb_host && is_codebook(name))
}

struct DfBufs {
    inb: u64,
    pmeta: u64,
    mask_emb: u64,
    h: u64,
    xn: u64,
    x2: u64,
    tmp: u64,
    tapx: u64,
    fcout: u64,
    dyn_: u64,
    qb: u64,
    kb: u64,
    vb: u64,
    qo: u64,
    gb: u64,
    ub: u64,
    a_q: u64,
    a_s: u64,
    work: u64,
    counters: u64,
    part_o: u64,
    part_ml: u64,
    logits: u64,
    tpart: u64,
    top_ids: u64,
    top_lp: u64,
    sel: u64,
    compat: u64,
    drafts: u64,
    conf: u64,
    inv_freq: u64,
    ring_k: u64,
    ring_v: u64,
}

fn s(e: impl ToString) -> String {
    e.to_string()
}

fn lp(grid: [usize; 3], block: u32, smem: u32) -> Gemma4LaunchPlan {
    Gemma4LaunchPlan { grid: [grid[0] as u32, grid[1] as u32, grid[2] as u32], block, smem }
}

/// DFlash와 EAGLE-3 공용 FITQ2 B128 선형. 작업 주소는 A8, scale/sum, 부분합, 카운터 순이다.
pub(crate) fn draft_linear(
    ex: &Gemma4GpuExec<'_>, fq: &Fitq2Kernels<'_>, p: &Fitq2ProjBinding,
    x: u64, y: u64, m: usize, [q, sx, w, c]: [u64; 4],
) -> R<()> {
    let st = ex.stream();
    let m32 = m as u32;
    let sum = sx + (m * (p.k as usize / 128) * 4) as u64;
    fq.quant_a8_b128_f32(st, x, p.sign_in, q, sx, sum, m32, p.k, p.rot_in)?;
    // HD-P3-B3: 공용 m16_fused와 같은 S·같은 산술의 심층 cp.async 커널(비트 동일 → 드래프트·τ 불변).
    if let Some(s) = crate::fitq2_exec::fitq2_m16_fused_plan(p.n, p.k, m32, p.code_id, p.rot_out, TARGET_CTAS, true) {
        if ex.g4q_enabled() && ex.kernels().fq2_mma(st, &[(*p, y)], q, sx, sum, m32, s, w, WORK_BYTES, c, COUNTER_TILES)? {
            return Ok(());
        }
    }
    if !fq.mma_m16_fused(st, p, q, sx, sum, y, m32, w, WORK_BYTES, c, COUNTER_TILES, TARGET_CTAS, true)? {
        fq.mma_s8_b128_f32(st, p, q, sx, sum, y, m32)?;
    }
    Ok(())
}

/// Gemma-4 드래프터 GPU 실행기. 타깃 실행기의 스트림·`lm_head`·임베딩·탭 버퍼를 공유한다.
pub struct Gemma4Drafter<'d> {
    drv: &'d CudaDriver,
    pub cfg: Gemma4DFlashConfig,
    pub opts: Gemma4DrafterOpts,
    _arena: Fitq2GpuArena<'d>,
    _cb_host: Option<PinnedBuf<'d>>,
    keep: Vec<DeviceBuf<'d>>,
    fq: Fitq2Kernels<'d>,
    df: Gemma4Kernels<'d>,
    am: Gemma4Kernels<'d>,
    fc: Fitq2ProjBinding,
    hidden_norm: u64,
    norm: u64,
    selector: Option<DfSelector>,
    /// HD-P3-B3 하이브리드 SVD 헤드(타깃 폴더 `lmhead_svd512.bin` + FITQ2 plain8 lm_head + 선택기일 때만).
    svd: Option<DfSvd<'d>>,
    /// 선택 드래프트 헤드(`HD_DRAFT_LMHEAD_FQ4=<폴더>`, 기본 OFF): 타깃 `lm_head` 대신 쓰는 fq4 `lm_head.weight`.
    lm_fq4: Option<(Fitq2GpuArena<'d>, Fitq2ProjBinding)>,
    layers: Vec<DfLayer>,
    b: DfBufs,
    cells: usize,
    nsp: usize,
    rot_pairs: usize,
    max_k: usize,
    /// 프리필 탭을 받은 첫 위치(앞은 어텐션에서 가린다).
    ctx_start: usize,
    pin_in: PinnedBuf<'d>,
    pin_meta: PinnedBuf<'d>,
    pin_out: PinnedBuf<'d>,
    ctx_graph: Option<(CudaGraphExec<'d>, u64)>,
    draft_graph: Option<CudaGraphExec<'d>>,
    pub use_graph: bool,
    /// 가중치 VRAM 바이트(코드북 핀 호스트 분리 후)와 핀 호스트 바이트.
    pub weight_bytes: u64,
    pub host_bytes: u64,
}

impl<'d> Gemma4Drafter<'d> {
    /// `dir`(`config.json` + `fitq_manifest.json` + 샤드)를 계약 검증 후 공용 FITQ2 아레나로 적재한다.
    pub fn load(ex: &mut Gemma4GpuExec<'d>, dir: &Path) -> R<Self> {
        let cfg = Gemma4DFlashConfig::from_dir(dir).map_err(s)?;
        let tc = ex.config().clone();
        cfg.check_target(&Gemma4TargetDims {
            hidden_size: tc.hidden_size,
            vocab_size: tc.vocab_size,
            num_hidden_layers: tc.num_layers,
        })?;
        let opts = Gemma4DrafterOpts::from_config(&cfg, tc.max_ctx)?;
        if opts.tap_layers.iter().any(|&t| t >= tc.num_layers) {
            return Err("탭 층이 타깃 층 수를 넘는다".into());
        }
        let pack = Fitq2Pack::open(dir).map_err(s)?;
        let has_conv = pack.tensor("layers.0.attention_conv.base_kernel").is_some();
        let has_sel = pack.tensor("candidate_selector.hidden_projection.weight").is_some();
        if has_conv != (cfg.conv_group_size > 0) || (has_sel && (cfg.selector_rank == 0 || cfg.selector_top_k != 16)) {
            return Err(format!(
                "드래프터 config/텐서 불일치: conv {has_conv} group {} selector {has_sel} rank {} top_k {}",
                cfg.conv_group_size, cfg.selector_rank, cfg.selector_top_k
            ));
        }
        let drv = ex.driver();
        let cb_host = has_sel && codebook_on_host();
        let resident = resident_pred(cb_host);
        pack.populate_read();
        let arena = Fitq2GpuArena::load_on_current_ctx(drv, &pack, &resident)?;
        let plans = plan_gpu_slabs(&pack, &resident)?;
        let bases: Vec<u64> = arena.slab_summaries().iter().map(|x| x.base_ptr).collect();
        let index = Fitq2ArenaIndex::build(&pack, &plans, &bases)?;
        let (h, i, qd, kvd, nt) = (cfg.hidden_size, cfg.intermediate_size, cfg.q_dim(), cfg.kv_dim(), cfg.target_layer_ids.len());
        let proj = |n: &str, rows: usize, cols: usize| -> R<Fitq2ProjBinding> {
            if !matches!(pack.tensor(n).map(|t| &t.storage), Some(Fitq2Storage::Packed { .. })) {
                return Err(format!("{n}: FITQ2 packed(fq) 선형이 아니다"));
            }
            let p = index.proj_binding(n)?;
            if (p.n as usize, p.k as usize) != (rows, cols) || p.rot_out != 1 || !matches!(p.rot_in, 1 | 128) || p.k % 128 != 0 {
                return Err(format!("{n}: [{}, {}] rot {}/{} ≠ 계약 [{rows}, {cols}] rot_out 1", p.n, p.k, p.rot_in, p.rot_out));
            }
            Ok(p)
        };
        let exact = |n: &str, want: &[usize]| -> R<u64> {
            let t = pack.tensor(n).ok_or_else(|| format!("텐서 누락: {n}"))?;
            if !matches!(&t.storage, Fitq2Storage::Exact { dtype } if dtype == "BF16")
                || !t.shape.iter().copied().eq(want.iter().map(|&x| x as u64))
            {
                return Err(format!("{n}: BF16 {want:?} 필요(실제 {:?})", t.shape));
            }
            index.exact_ptr(n)
        };
        let dyn_dim = cfg.conv_dyn_dim();
        let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
        for l in 0..cfg.num_hidden_layers {
            let n = |sfx: &str| format!("layers.{l}.{sfx}");
            let conv = if has_conv {
                Some(DfConv {
                    attn_base: exact(&n("attention_conv.base_kernel"), &[2, 2, h])?,
                    mlp_base: exact(&n("mlp_conv.base_kernel"), &[2, 2, h])?,
                    attn_kproj: proj(&n("attention_conv.kernel_projection.weight"), dyn_dim, h)?,
                    mlp_kproj: proj(&n("mlp_conv.kernel_projection.weight"), dyn_dim, h)?,
                })
            } else {
                None
            };
            layers.push(DfLayer {
                input_ln: exact(&n("input_layernorm.weight"), &[h])?,
                post_ln: exact(&n("post_attention_layernorm.weight"), &[h])?,
                q_norm: exact(&n("self_attn.q_norm.weight"), &[cfg.head_dim])?,
                k_norm: exact(&n("self_attn.k_norm.weight"), &[cfg.head_dim])?,
                conv,
                q: proj(&n("self_attn.q_proj.weight"), qd, h)?,
                k: proj(&n("self_attn.k_proj.weight"), kvd, h)?,
                v: proj(&n("self_attn.v_proj.weight"), kvd, h)?,
                o: proj(&n("self_attn.o_proj.weight"), h, qd)?,
                gate: proj(&n("mlp.gate_proj.weight"), i, h)?,
                up: proj(&n("mlp.up_proj.weight"), i, h)?,
                down: proj(&n("mlp.down_proj.weight"), h, i)?,
            });
        }
        let fc = proj("fc.weight", h, nt * h)?;
        let (hidden_norm, norm) = (exact("hidden_norm.weight", &[h])?, exact("norm.weight", &[h])?);
        // 선택기 코드북: 라운드당 약 33행(512 B)만 읽으므로 핀 호스트(UVA, 장치가 같은 주소로 직접 읽음)에 둔다.
        let mut cb_buf = None;
        let selector = if has_sel {
            let r = cfg.selector_rank;
            let (pred, succ) = if cb_host {
                let pb = pack.part_bytes(PRED, "data").map_err(s)?;
                let sb = pack.part_bytes(SUCC, "data").map_err(s)?;
                if pb.len() != cfg.vocab_size * r * 2 || sb.len() != pb.len() {
                    return Err("선택기 코드북 크기 불일치".into());
                }
                let mut hb = drv
                    .mem_host_alloc_with_flags(
                        2 * pb.len(),
                        crate::driver::CU_MEMHOSTALLOC_PORTABLE | crate::driver::CU_MEMHOSTALLOC_DEVICEMAP,
                    )
                    .map_err(|e| format!("코드북 핀 메모리 할당 실패: {e}"))?;
                hb.as_mut_slice()[..pb.len()].copy_from_slice(pb);
                hb.as_mut_slice()[pb.len()..].copy_from_slice(sb);
                let base = hb.as_slice().as_ptr() as u64;
                cb_buf = Some(hb);
                (base, base + pb.len() as u64)
            } else {
                (exact(PRED, &[cfg.vocab_size, r])?, exact(SUCC, &[cfg.vocab_size, r])?)
            };
            Some(DfSelector { hproj: proj("candidate_selector.hidden_projection.weight", r, h)?, pred, succ })
        } else {
            None
        };
        let weight_bytes = index.total_vram_bytes();
        let host_bytes = cb_buf.as_ref().map_or(0, |b| b.len() as u64);
        drop(pack);

        let (nq, nkv, hd) = (cfg.num_attention_heads, cfg.num_key_value_heads, cfg.head_dim);
        let rows = opts.run_block;
        let nd = rows - 1;
        let (cells, nsp, mt) = (opts.ring_cells(), opts.attn_splits(), if rows == 16 { nq / nkv } else { nq / nkv / 2 });
        let max_k = (nt * h).max(i).max(qd).max(h);
        let mut keep: Vec<DeviceBuf<'d>> = Vec::new();
        let mut alloc = |bytes: usize| -> R<u64> {
            let b = drv.mem_alloc(bytes.max(256)).map_err(|e| format!("드래프터 버퍼 {bytes} B 할당 실패: {e}"))?;
            let p = b.as_raw();
            keep.push(b);
            Ok(p)
        };
        let f = |n: usize| n * 4;
        let ring = cfg.num_hidden_layers * cells * kvd * 2;
        let slices = (opts.tap_rows + rows).div_ceil(rows) + 1;
        let rank = cfg.selector_rank.max(1);
        let b = DfBufs {
            inb: alloc(f(h) + 4 * META_INTS)?,
            pmeta: alloc(slices * 4 * META_INTS)?,
            mask_emb: alloc(f(nd * h))?,
            h: alloc(f(rows * h))?,
            xn: alloc(f(rows * h))?,
            x2: alloc(f(rows * h))?,
            tmp: alloc(f(rows * h))?,
            tapx: alloc(f(rows * nt * h))?,
            fcout: alloc(f(rows * h))?,
            dyn_: alloc(f(rows * dyn_dim.max(1)))?,
            qb: alloc(f(rows * qd))?,
            kb: alloc(f(rows * kvd))?,
            vb: alloc(f(rows * kvd))?,
            qo: alloc(f(rows * qd))?,
            gb: alloc(f(rows * i))?,
            ub: alloc(f(rows * i))?,
            a_q: alloc(rows * max_k)?,
            a_s: alloc(rows * (max_k / 128) * 8)?,
            work: alloc(WORK_BYTES)?,
            counters: alloc(4 * COUNTER_TILES as usize)?,
            part_o: alloc(f(nsp * nkv * mt * 16 * hd))?,
            part_ml: alloc(f(nsp * nkv * mt * 32))?,
            logits: alloc(f(nd * cfg.vocab_size))?,
            tpart: alloc(f(nd * TOPK_CHUNKS * TOPK_PART_STRIDE))?,
            top_ids: alloc(4 * nd * 16)?,
            top_lp: alloc(4 * nd * 16)?,
            sel: alloc(f(nd * rank))?,
            compat: alloc(f(nd * 17 * 16))?,
            drafts: alloc(4 * rows)?,
            conf: alloc(4 * rows)?,
            inv_freq: alloc(f(hd / 2))?,
            ring_k: alloc(ring)?,
            ring_v: alloc(ring)?,
        };
        let svd = if selector.is_some() { load_svd_head(drv, ex, cfg.vocab_size, nd)? } else { None };
        let lm_fq4 = load_lmhead_fq4(drv, cfg.vocab_size, h)?;
        let fq = Fitq2Kernels::load(drv)?;
        let df = Gemma4Kernels::load_module(drv, "dflash2")?;
        let am = Gemma4Kernels::load_module(drv, "embed_lmhead")?;
        let (inv, rot_pairs) = rope_inv_freq(&cfg);
        // 마스크 임베딩 nd행(타깃 임베딩, 1회).
        let mut me = vec![0f32; h];
        ex.embed_scaled(cfg.mask_token_id as u32, &mut me)?;
        if !opts.emb_scale {
            let r = (h as f32).sqrt();
            me.iter_mut().for_each(|v| *v /= r);
        }
        let mut raw = Vec::with_capacity(nd * h * 4);
        for _ in 0..nd {
            raw.extend(me.iter().flat_map(|v| v.to_le_bytes()));
        }
        let st = ex.stream();
        let inv_bytes: Vec<u8> = inv.iter().flat_map(|v| v.to_le_bytes()).collect();
        drv.memcpy_h2d_async_at(b.inv_freq, &inv_bytes, st).map_err(s)?;
        drv.memcpy_h2d_async_at(b.counters, &vec![0u8; 4 * COUNTER_TILES as usize], st).map_err(s)?;
        // 링 0 초기화(마스크된 키의 V가 NaN이면 0·NaN이 PV를 오염시킨다).
        for p in [b.ring_k, b.ring_v] {
            let n16 = (ring / 16) as i64;
            unsafe { ex.kernels().launch("g4df_zero", lp([1024, 1, 1], 256, 0), st, &mut kargs![p, n16])? };
        }
        drv.memcpy_h2d_async_at(b.mask_emb, &raw, st).map_err(s)?;
        st.synchronize().map_err(s)?;
        // 탭 버퍼: 프리필 꼬리 + 마지막 슬라이스 rows행 여유(주소는 그래프 캡처 전에 확정).
        ex.reserve_taps(opts.tap_rows + rows, nt)?;
        let pin_in = drv.mem_host_alloc(f(h) + 4 * META_INTS).map_err(s)?;
        let pin_meta = drv.mem_host_alloc(slices * 4 * META_INTS).map_err(s)?;
        let pin_out = drv.mem_host_alloc(64).map_err(s)?;
        let use_graph = crate::gemma4_gpu_exec::parse_cuda_graph_env(std::env::var("HD_CUDA_GRAPH").ok().as_deref())?;
        Ok(Self {
            drv,
            cfg,
            opts,
            _arena: arena,
            _cb_host: cb_buf,
            keep,
            fq,
            df,
            am,
            fc,
            hidden_norm,
            norm,
            svd,
            lm_fq4,
            selector,
            layers,
            b,
            cells,
            nsp,
            rot_pairs,
            max_k,
            ctx_start: 0,
            pin_in,
            pin_meta,
            pin_out,
            ctx_graph: None,
            draft_graph: None,
            use_graph,
            weight_bytes,
            host_bytes,
        })
    }

    /// 실행기 생성 전 예약용 드래프터 VRAM 수요(상주 슬랩 + 링 + 탭 버퍼 + 작업 버퍼 + 16 MiB 여유).
    pub fn vram_estimate(dir: &Path, hidden: usize, max_ctx: usize) -> R<u64> {
        let c = Gemma4DFlashConfig::from_dir(dir).map_err(s)?;
        let opts = Gemma4DrafterOpts::from_config(&c, max_ctx)?;
        let pack = Fitq2Pack::open(dir).map_err(s)?;
        let cb_host = pack.tensor(PRED).is_some() && codebook_on_host();
        let slab: u64 = plan_gpu_slabs(&pack, resident_pred(cb_host))?.iter().map(|p| p.total_bytes).sum();
        let ring = (c.num_hidden_layers * opts.ring_cells() * c.kv_dim() * 4) as u64;
        let rb = opts.run_block;
        let nd = rb - 1;
        let taps = (c.target_layer_ids.len() * (opts.tap_rows + rb) * hidden * 4) as u64;
        let work = (nd * c.vocab_size * 4 + 2 * rb * c.intermediate_size * 4 + WORK_BYTES) as u64;
        Ok(slab + ring + taps + work + (16 << 20))
    }

    /// 라운드당 드래프트 토큰 수(`run_block - 1`, 7 또는 15).
    pub fn draft_steps(&self) -> usize {
        self.opts.run_block - 1
    }

    /// 가중치 제외 상태·스크래치 VRAM 바이트(링 포함).
    pub fn state_bytes(&self) -> usize {
        self.keep.iter().map(|b| b.len()).sum()
    }

    /// 타깃 탭 층(검증·프리필 캡처에 그대로 넘긴다).
    pub fn tap_layers(&self) -> &[usize] {
        &self.opts.tap_layers
    }

    /// 선택기·conv 유무(z-lab DFlash는 둘 다 없음).
    pub fn has_selector(&self) -> bool {
        self.selector.is_some()
    }

    /// HD-P3-B3 하이브리드 SVD 드래프트 헤드 적재 여부(`/health` `draft_svd`).
    pub fn has_svd(&self) -> bool {
        self.svd.is_some()
    }

    // ───────────────────────── 커널 런치 ─────────────────────────

    /// FITQ2 선형 1개: 입력 `x`([m][K] f32) → 행렬별 RHT-128 부호 + 128원소 A8 → `mma_m16_fused`(가중치 1회 적재,
    /// 4워드 배수 타일이 아니거나 N이 128 배수가 아니면 `mma_s8_b128`).
    fn lin(&self, ex: &Gemma4GpuExec<'d>, x: u64, p: &Fitq2ProjBinding, y: u64, m: usize) -> R<()> {
        if p.k as usize > self.max_k || !(1..=self.opts.run_block).contains(&m) {
            return Err(format!("드래프터 선형 K {} / m {m} 범위 초과", p.k));
        }
        draft_linear(ex, &self.fq, p, x, y, m, [self.b.a_q, self.b.a_s, self.b.work, self.b.counters])
    }

    /// RMSNorm → `xn`. `o`가 있으면 먼저 h += a(conv면 finish conv, 아니면 o 그대로).
    fn res_rms(&self, ex: &Gemma4GpuExec<'d>, h: u64, o: u64, conv: Option<u64>, w: u64, xn: u64, rows: usize) -> R<()> {
        let c = &self.cfg;
        let groups = if c.conv_group_size > 0 { c.hidden_size / c.conv_group_size } else { 0 };
        let (dyn_, base) = match conv {
            Some(base) => (self.b.dyn_ + (2 * groups * 4) as u64, base + (2 * c.hidden_size * 2) as u64),
            None => (0, 0),
        };
        let (ld, hi, grp, eps) = (c.conv_dyn_dim() as i32, c.hidden_size as i32, c.conv_group_size.max(1) as i32, c.rms_norm_eps as f32);
        unsafe {
            ex.kernels().launch(
                "g4df_res_rms",
                lp([rows, 1, 1], 256, (c.hidden_size * 4) as u32),
                ex.stream(),
                &mut kargs![h, o, dyn_, ld, base, w, xn, hi, grp, eps],
            )
        }
    }

    /// prepare conv(x, dyn, base) → `x2`.
    fn conv(&self, ex: &Gemma4GpuExec<'d>, x: u64, base: u64) -> R<()> {
        let c = &self.cfg;
        let rows = self.opts.run_block;
        let (dyn_, ld, out, hi, grp) =
            (self.b.dyn_, c.conv_dyn_dim() as i32, self.b.x2, c.hidden_size as i32, c.conv_group_size as i32);
        unsafe {
            ex.kernels().launch(
                "g4df_conv",
                lp([c.hidden_size.div_ceil(256), rows, 1], 256, 0),
                ex.stream(),
                &mut kargs![x, dyn_, ld, base, out, hi, grp],
            )
        }
    }

    fn qkv_prep(&self, ex: &Gemma4GpuExec<'d>, l: usize, mode: i32, meta: u64) -> R<()> {
        let c = &self.cfg;
        let ly = &self.layers[l];
        let b = &self.b;
        let rows = self.opts.run_block;
        let (nq, nkv, hd) = (c.num_attention_heads, c.num_key_value_heads, c.head_dim);
        let ring_off = (l * self.cells * nkv * hd * 2) as u64;
        let (rk, rv) = (b.ring_k + ring_off, b.ring_v + ring_off);
        let (qb, kb, vb, qn, kn, inv) = (b.qb, b.kb, b.vb, ly.q_norm, ly.k_norm, b.inv_freq);
        let (rp, qo) = (self.rot_pairs as i32, b.qo);
        let (nqi, nkvi, hdi, cells, eps) = (nq as i32, nkv as i32, hd as i32, self.cells as i32, c.rms_norm_eps as f32);
        let gy = if mode == 0 { nq + 2 * nkv } else { 2 * nkv };
        unsafe {
            ex.kernels().launch(
                "g4df_qkv_prep",
                lp([rows, gy, 1], hd as u32, 0),
                ex.stream(),
                &mut kargs![qb, kb, vb, qn, kn, inv, rp, meta, mode, qo, rk, rv, nqi, nkvi, hdi, cells, eps],
            )
        }
    }

    /// 블록 어텐션(층별 창) → `qo` 자리에 병합 출력 [run_block][q_dim] f32(어텐션이 qo를 다 읽은 뒤 덮어쓴다).
    fn attention(&self, ex: &Gemma4GpuExec<'d>, l: usize, meta: u64) -> R<()> {
        let c = &self.cfg;
        let b = &self.b;
        let rows = self.opts.run_block;
        let b16 = rows == 16;
        let (nq, nkv, hd) = (c.num_attention_heads, c.num_key_value_heads, c.head_dim);
        let mt = if b16 { nq / nkv } else { nq / nkv / 2 };
        let ring_off = (l * self.cells * nkv * hd * 2) as u64;
        let (rk, rv) = (b.ring_k + ring_off, b.ring_v + ring_off);
        let (qo, po, pm) = (b.qo, b.part_o, b.part_ml);
        let (nqi, nkvi, cells) = (nq as i32, nkv as i32, self.cells as i32);
        let (window, causal, scale) = (self.opts.windows[l] as i32, i32::from(self.opts.causal), 1.0f32 / (hd as f32).sqrt());
        let name = match (hd, b16) {
            (128, false) => "g4df_attn_128",
            (128, true) => "g4df_attn_128_b16",
            (_, false) => "g4df_attn_256",
            (_, true) => "g4df_attn_256_b16",
        };
        unsafe {
            ex.kernels().launch(
                name,
                lp([nkv * mt, self.nsp, 1], 128, 0),
                ex.stream(),
                &mut kargs![qo, rk, rv, meta, po, pm, nqi, nkvi, cells, window, causal, scale],
            )?;
        }
        let (hdi, nsp) = (hd as i32, self.nsp as i32);
        let mname = if b16 { "g4df_attn_merge_b16" } else { "g4df_attn_merge" };
        unsafe {
            ex.kernels().launch(
                mname,
                lp([(c.q_dim() / 2).div_ceil(256), rows, 1], 256, 0),
                ex.stream(),
                &mut kargs![po, pm, nqi, nkvi, hdi, nsp, qo],
            )
        }
    }

    /// 컨텍스트 갱신: 탭(`taps` 기준 행 0..rows, 행 간격 `tm`) → fc → hidden_norm → 층별 K/V 링(행 < k_acc).
    fn enqueue_ctx(&self, ex: &Gemma4GpuExec<'d>, taps: u64, tm: usize, meta: u64) -> R<()> {
        let c = &self.cfg;
        let b = &self.b;
        let rows = self.opts.run_block;
        let (h, nt) = (c.hidden_size, c.target_layer_ids.len());
        let (tmi, out, hi, nti) = (tm as i32, b.tapx, h as i32, nt as i32);
        unsafe {
            ex.kernels().launch(
                "g4df_tap",
                lp([(nt * h).div_ceil(256), rows, 1], 256, 0),
                ex.stream(),
                &mut kargs![taps, tmi, out, hi, nti],
            )?;
        }
        self.lin(ex, b.tapx, &self.fc, b.fcout, rows)?;
        self.res_rms(ex, b.fcout, 0, None, self.hidden_norm, b.xn, rows)?;
        for (l, ly) in self.layers.iter().enumerate() {
            self.lin(ex, b.xn, &ly.k, b.kb, rows)?;
            self.lin(ex, b.xn, &ly.v, b.vb, rows)?;
            self.qkv_prep(ex, l, 1, meta)?;
        }
        Ok(())
    }

    /// 드래프트 1회: 블록 rows행(앵커 + 마스크 nd) 층별 → 타깃 헤드 → (선택기 경로 | argmax) nd토큰(`b.drafts`).
    fn enqueue_draft(&self, ex: &Gemma4GpuExec<'d>) -> R<()> {
        let c = &self.cfg;
        let b = &self.b;
        let st = ex.stream();
        let (h, i) = (c.hidden_size, c.intermediate_size);
        let meta = b.inb + (h * 4) as u64;
        let rows = self.opts.run_block;
        let nd = rows - 1;
        self.drv.memcpy_dtod_async_at(b.h, b.inb, h * 4, st).map_err(s)?;
        self.drv.memcpy_dtod_async_at(b.h + (h * 4) as u64, b.mask_emb, nd * h * 4, st).map_err(s)?;
        self.res_rms(ex, b.h, 0, None, self.layers[0].input_ln, b.xn, rows)?;
        let act = i32::from(c.hidden_act == Gemma4DFlashAct::GeluTanh);
        for (l, ly) in self.layers.iter().enumerate() {
            // 어텐션 절반(conv면 prepare conv 출력 x2를 q/k/v 입력으로)
            let src = match &ly.conv {
                Some(cv) => {
                    self.lin(ex, b.xn, &cv.attn_kproj, b.dyn_, rows)?;
                    self.conv(ex, b.xn, cv.attn_base)?;
                    b.x2
                }
                None => b.xn,
            };
            self.lin(ex, src, &ly.q, b.qb, rows)?;
            self.lin(ex, src, &ly.k, b.kb, rows)?;
            self.lin(ex, src, &ly.v, b.vb, rows)?;
            self.qkv_prep(ex, l, 0, meta)?;
            self.attention(ex, l, meta)?;
            self.lin(ex, b.qo, &ly.o, b.tmp, rows)?;
            self.res_rms(ex, b.h, b.tmp, ly.conv.as_ref().map(|cv| cv.attn_base), ly.post_ln, b.xn, rows)?;
            // MLP 절반
            let src = match &ly.conv {
                Some(cv) => {
                    self.lin(ex, b.xn, &cv.mlp_kproj, b.dyn_, rows)?;
                    self.conv(ex, b.xn, cv.mlp_base)?;
                    b.x2
                }
                None => b.xn,
            };
            self.lin(ex, src, &ly.gate, b.gb, rows)?;
            self.lin(ex, src, &ly.up, b.ub, rows)?;
            let (g, u, n) = (b.gb, b.ub, (rows * i) as i32);
            unsafe { ex.kernels().launch("g4df_act", lp([(rows * i).div_ceil(256), 1, 1], 256, 0), st, &mut kargs![g, u, n, act])? };
            self.lin(ex, b.gb, &ly.down, b.tmp, rows)?;
            let next_w = self.layers.get(l + 1).map_or(self.norm, |n| n.input_ln);
            self.res_rms(ex, b.h, b.tmp, ly.conv.as_ref().map(|cv| cv.mlp_base), next_w, b.xn, rows)?;
        }
        // 헤드: 블록 행 1..rows(최종 norm) → 타깃 lm_head 로짓 [nd][V](FITQ1/FITQ2 타깃 공용 실행기 경로)
        let x1 = b.xn + (h * 4) as u64;
        if let (Some(sv), Some(sel)) = (&self.svd, &self.selector) {
            self.svd_head(ex, sv, x1)?;
            return self.select_path(ex, sel, x1, meta);
        }
        match &self.lm_fq4 {
            Some((_, p)) => self.lin(ex, x1, p, b.logits, nd)?,
            None => ex.run_linear(&ex.lm_head().clone(), x1, b.logits, nd)?,
        }
        let (lg, nr, voc) = (b.logits, nd as i32, c.vocab_size as i32);
        let Some(sel) = &self.selector else {
            // z-lab DFlash: 선택기 없음 → 행별 argmax(타깃 Verify와 같은 규칙의 커널)
            let (vu, dr) = (c.vocab_size as u32, b.drafts);
            return unsafe { self.am.launch("argmax_f32_kernel", lp([nd, 1, 1], 256, 0), st, &mut kargs![lg, vu, vu, dr, nr]) };
        };
        if let Some(cap) = self.opts.softcap {
            ex.kernels().logit_softcap(st, b.logits, nd * c.vocab_size, cap)?;
        }
        let tp = b.tpart;
        unsafe {
            self.df.launch("dflash_selector_topk_partial_kernel", lp([nd, TOPK_CHUNKS, 1], 256, 0), st, &mut kargs![lg, nr, voc, voc, tp])?;
        }
        let (nch, tk, ti, tl) = (TOPK_CHUNKS as i32, 16i32, b.top_ids, b.top_lp);
        unsafe {
            self.df.launch("dflash_selector_topk_merge_kernel", lp([nd, 1, 1], 32, 0), st, &mut kargs![tp, nr, nch, voc, tk, ti, tl])?;
        }
        self.select_path(ex, sel, x1, meta)
    }

    /// 선택기: top-16(`top_ids`·`top_lp`) + 은닉 투영 → 호환 행렬 → 경로(드래프트 nd개).
    fn select_path(&self, ex: &Gemma4GpuExec<'d>, sel: &DfSelector, x1: u64, meta: u64) -> R<()> {
        let (c, b, st) = (&self.cfg, &self.b, ex.stream());
        let nd = self.draft_steps();
        let (nr, tk, ti, tl) = (nd as i32, 16i32, b.top_ids, b.top_lp);
        self.lin(ex, x1, &sel.hproj, b.sel, nd)?;
        let (sl, pr, su, rank, cm) = (b.sel, sel.pred, sel.succ, c.selector_rank as i32, b.compat);
        unsafe {
            self.df.launch(
                "dflash_selector_compat_kernel",
                lp([nd, 17, 1], 256, 0),
                st,
                &mut kargs![sl, pr, su, rank, ti, nr, tk, meta, cm],
            )?;
        }
        let (dr, cf) = (b.drafts, b.conf);
        unsafe {
            self.df.launch(
                "dflash_selector_path_from_compat_kernel",
                lp([1, 1, 1], 32, 0),
                st,
                &mut kargs![cm, ti, tl, nr, tk, dr, cf],
            )
        }
    }

    /// HD-P3-B3 하이브리드 SVD 헤드 → `top_ids`·`top_lp`(선택기 입력). 전 과정이 그래프 안에서 돈다.
    fn svd_head(&self, ex: &Gemma4GpuExec<'d>, sv: &DfSvd<'d>, x1: u64) -> R<()> {
        let (b, st) = (&self.b, ex.stream());
        let nd = self.draft_steps();
        let m = nd as u32;
        let k = sv.core.k;
        // 원본 헤드 A8(블록 128, lm_head 입력 부호·H128): core·special·Vt가 공유하고 후보 정확 재평가도 쓴다.
        let (q, sx) = (b.a_q, b.a_s);
        let sum = sx + (nd * (k as usize / 128) * 4) as u64;
        self.fq.quant_a8_b128_f32(st, x1, sv.core.sign_in, q, sx, sum, m, k, sv.core.rot_in)?;
        self.fq.plain8_lmhead_m16(st, &sv.core, q, sx, sv.core_out, m, 1.0, 0.0)?;
        self.fq.plain8_lmhead_m16(st, &sv.spec, q, sx, sv.spec_out, m, 1.0, 0.0)?;
        self.fq.plain8_lmhead_m16(st, &sv.vt, q, sx, sv.z, m, 1.0, 0.0)?;
        // z [7][rank] → A8(무회전) → U 근사 로짓. z A8은 원본 A8 뒤 영역에 둔다(원본 A8은 후보 재평가까지 유지).
        let rank = sv.vt.n;
        let zq = q + (nd * k as usize) as u64;
        let zs = sum + (nd * (k as usize / 128) * 4) as u64;
        let zsum = zs + (nd * (rank as usize / 128) * 4) as u64;
        self.fq.quant_a8_b128_f32(st, sv.z, 0, zq, zs, zsum, m, rank, 1)?;
        self.fq.plain8_lmhead_m16(st, &sv.u, zq, zs, sv.approx, m, 1.0, 0.0)?;
        let (ap, rows, ld, tail, off, ci) = (sv.approx, nd as i32, sv.tail as i32, sv.tail as i32, sv.core.n as i32, sv.cand_ids);
        unsafe {
            self.df.launch("dflash_shortlist_screen_kernel", lp([nd, sv.chunks, 1], 256, 0), st,
                &mut kargs![ap, rows, ld, tail, off, ci])?;
        }
        let n_cand = (sv.chunks * 16) as i32;
        let (ki, lw, lr, cv) = (k as i32, sv.lm_streams, sv.lm_srow, sv.cand_v);
        unsafe {
            ex.kernels().launch("gemma4_svd_cand", lp([nd, sv.chunks * 2, 1], 256, k), st,
                &mut kargs![q, sx, lw, lr, ci, cv, ki, n_cand])?;
        }
        let cap = self.opts.softcap.unwrap_or(0.0);
        let (co, nc, so, ns, ss, tk) = (sv.core_out, sv.core.n as i32, sv.spec_out, sv.spec.n as i32, sv.spec_start as i32, 16i32);
        let (tid, tlp) = (b.top_ids, b.top_lp);
        unsafe {
            ex.kernels().launch("gemma4_svd_topk", lp([nd, 1, 1], 256, 0), st,
                &mut kargs![co, nc, so, ns, ss, ci, cv, n_cand, cap, tk, tid, tlp])
        }
    }

    pub(crate) fn capture(ex: &Gemma4GpuExec<'d>, f: impl FnOnce() -> R<()>) -> R<CudaGraphExec<'d>> {
        let st = ex.stream();
        st.synchronize().map_err(s)?;
        st.begin_capture(StreamCaptureMode::ThreadLocal).map_err(|e| format!("드래프터 그래프 캡처 시작 실패: {e}"))?;
        let r = f();
        let g = st.end_capture().map_err(|e| format!("드래프터 그래프 캡처 종료 실패: {e}"))?;
        r?;
        g.instantiate(0).map_err(|e| format!("드래프터 그래프 인스턴스화 실패: {e}"))
    }

    /// 앵커 임베딩 + 메타 H2D(핀 버퍼; 직전 라운드는 D2H 동기화로 끝났다).
    fn upload(&mut self, ex: &Gemma4GpuExec<'d>, emb: &[f32], meta: [i32; META_INTS]) -> R<()> {
        let h = emb.len();
        let sl = self.pin_in.as_mut_slice();
        for (d, v) in sl[..h * 4].chunks_exact_mut(4).zip(emb) {
            d.copy_from_slice(&v.to_le_bytes());
        }
        for (k, v) in meta.iter().enumerate() {
            sl[h * 4 + 4 * k..h * 4 + 4 * k + 4].copy_from_slice(&v.to_le_bytes());
        }
        self.drv
            .memcpy_h2d_async_at(self.b.inb, &self.pin_in.as_slice()[..h * 4 + 4 * META_INTS], ex.stream())
            .map_err(s)
    }

    /// 새 시퀀스: 그래프·링은 위치로만 접근하므로 상태 초기화는 문맥 시작만 바꾼다.
    pub fn reset(&mut self) {
        self.ctx_start = 0;
    }

    /// 프리필이 탭을 준 첫 위치(앞 위치는 어텐션에서 가린다).
    pub fn set_ctx_start(&mut self, pos: usize) {
        self.ctx_start = pos;
    }

    /// 프리필 탭(타깃 탭 버퍼 [nt][rows][H], 위치 pos0..)을 `run_block`행 슬라이스로 컨텍스트에 기록한다(eager, 끝에 동기화).
    pub fn ctx_from_taps(&mut self, ex: &Gemma4GpuExec<'d>, rows: usize, pos0: usize) -> R<()> {
        let (taps, _) = ex.taps_buffer().ok_or("타깃 탭 버퍼 없음")?;
        let h = self.cfg.hidden_size;
        let rb = self.opts.run_block;
        let ns = rows.div_ceil(rb);
        if ns * 4 * META_INTS > self.pin_meta.len() {
            return Err(format!("프리필 탭 {rows}행 > 슬라이스 버퍼"));
        }
        {
            let sl = self.pin_meta.as_mut_slice();
            for j in 0..ns {
                let k = (rows - j * rb).min(rb);
                let m = [0i32, (pos0 + j * rb) as i32, 0, k as i32, 0, 0, 0, 0];
                for (e, v) in m.iter().enumerate() {
                    let o = (j * META_INTS + e) * 4;
                    sl[o..o + 4].copy_from_slice(&v.to_le_bytes());
                }
            }
        }
        self.drv
            .memcpy_h2d_async_at(self.b.pmeta, &self.pin_meta.as_slice()[..ns * 4 * META_INTS], ex.stream())
            .map_err(s)?;
        for j in 0..ns {
            let src = taps + (j * rb * h * 4) as u64;
            self.enqueue_ctx(ex, src, rows, self.b.pmeta + (j * 4 * META_INTS) as u64)?;
        }
        ex.stream().synchronize().map_err(s)
    }

    /// 1라운드: (k_acc > 0이면) 검증 탭 행 0..k_acc를 위치 ctx_pos0..에 기록 → 앵커 `anchor`(위치 `s`) 드래프트 nd개.
    pub fn round(
        &mut self,
        ex: &mut Gemma4GpuExec<'d>,
        k_acc: usize,
        ctx_pos0: usize,
        anchor: u32,
        s_pos: usize,
    ) -> R<[u32; G4DF_DRAFTS]> {
        let h = self.cfg.hidden_size;
        let rb = self.opts.run_block;
        let nd = rb - 1;
        let mut emb = vec![0f32; h];
        ex.embed_scaled(anchor, &mut emb)?;
        if !self.opts.emb_scale {
            let r = (h as f32).sqrt();
            emb.iter_mut().for_each(|v| *v /= r);
        }
        let meta = [s_pos as i32, ctx_pos0 as i32, anchor as i32, k_acc as i32, self.ctx_start as i32, 0, 0, 0];
        self.upload(ex, &emb, meta)?;
        let ex: &Gemma4GpuExec<'d> = ex;
        let (taps, _) = ex.taps_buffer().ok_or("타깃 탭 버퍼 없음")?;
        let meta_dev = self.b.inb + (h * 4) as u64;
        if k_acc > 0 {
            if self.use_graph {
                if self.ctx_graph.as_ref().map_or(true, |(_, t)| *t != taps) {
                    let g = Self::capture(ex, || self.enqueue_ctx(ex, taps, rb, meta_dev))?;
                    self.ctx_graph = Some((g, taps));
                }
                self.ctx_graph.as_ref().ok_or("ctx 그래프 없음")?.0.launch(ex.stream()).map_err(s)?;
            } else {
                self.enqueue_ctx(ex, taps, rb, meta_dev)?;
            }
        }
        if self.use_graph {
            if self.draft_graph.is_none() {
                let g = Self::capture(ex, || self.enqueue_draft(ex))?;
                self.draft_graph = Some(g);
            }
            self.draft_graph.as_ref().ok_or("draft 그래프 없음")?.launch(ex.stream()).map_err(s)?;
        } else {
            self.enqueue_draft(ex)?;
        }
        let out = self.pin_out.as_mut_slice();
        self.drv.memcpy_d2h_async_at(&mut out[..4 * nd], self.b.drafts, ex.stream()).map_err(s)?;
        ex.stream().synchronize().map_err(s)?;
        let mut d = [0u32; G4DF_DRAFTS];
        for (k, x) in d[..nd].iter_mut().enumerate() {
            *x = u32::from_le_bytes([out[4 * k], out[4 * k + 1], out[4 * k + 2], out[4 * k + 3]]);
        }
        Ok(d)
    }

    /// 디버그·참조 대조: 최종 norm `[run_block][H]`(드래프트 직후).
    pub fn read_hidden(&self, ex: &Gemma4GpuExec<'d>) -> R<Vec<f32>> {
        let n = self.opts.run_block * self.cfg.hidden_size;
        let mut raw = vec![0u8; n * 4];
        self.drv.memcpy_d2h_async_at(&mut raw, self.b.xn, ex.stream()).map_err(s)?;
        ex.stream().synchronize().map_err(s)?;
        Ok(raw.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect())
    }
}

/// 투기 디코드 통계(호스트 벽시계, 단계마다 스트림 동기화 지점에서 측정).
#[derive(Default, Debug, Clone)]
pub struct Gemma4SpecStats {
    pub rounds: usize,
    pub proposed: usize,
    pub prefill_s: f64,
    pub decode_s: f64,
    /// 드래프트(입력·타깃 탭 갱신, 드래프트 실행 및 ID 회수).
    pub draft_s: f64,
    /// 검증(입력 H2D + 검증 그래프 + argmax M개 D2H).
    pub verify_s: f64,
    /// 수락 길이 k(1..=16) 히스토그램.
    pub k_hist: [usize; G4DF_BLOCK + 1],
}

impl Gemma4SpecStats {
    /// 평균 수락 길이 τ = 라운드당 진행 토큰(보너스 포함).
    pub fn tau(&self) -> f64 {
        let tot: usize = (1..=G4DF_BLOCK).map(|k| self.k_hist[k] * k).sum();
        tot as f64 / self.rounds.max(1) as f64
    }

    /// 드래프트 수락률(수락 드래프트 / 실제 검증한 제안 수).
    pub fn accept_rate(&self) -> f64 {
        let acc: usize = (1..=G4DF_BLOCK).map(|k| self.k_hist[k] * (k - 1)).sum();
        acc as f64 / self.proposed.max(1) as f64
    }
}

/// Excludes model-declared output IDs from the existing host selectors.
pub fn mask_suppressed_logits(logits: &mut [f32], ids: &[u32]) {
    for &id in ids {
        logits[id as usize] = f32::NEG_INFINITY;
    }
}

/// Rejects the selectors' legacy token-0 fallback when suppression is active.
pub fn check_suppressed_selection(logits: &[f32], token: u32, ids: &[u32]) -> R<u32> {
    if !ids.is_empty() && !logits.get(token as usize).is_some_and(|&x| x > f32::NEG_INFINITY) {
        return Err("no selectable output token after applying suppress_tokens".into());
    }
    Ok(token)
}

pub fn select_suppressed_greedy(logits: &mut [f32], ids: &[u32]) -> R<u32> {
    mask_suppressed_logits(logits, ids);
    check_suppressed_selection(logits, argmax_first(logits), ids)
}

/// 탐욕 생성: 탭 캡처 프리필 → (검증 M=K+1 → 수락 → 컨텍스트 갱신 + 드래프트) 반복.
/// 결과 토큰은 AR(M=1, 같은 프리필)과 같다. `eos`를 만나면 그 토큰까지(포함), 최대 `n_gen`개.
pub fn gemma4_spec_generate<'d>(
    ex: &mut Gemma4GpuExec<'d>,
    dr: &mut crate::gemma4_eagle3::Gemma4Draft<'d>,
    prompt: &[u32],
    n_gen: usize,
    eos: &[u32],
) -> R<(Vec<u32>, Gemma4SpecStats)> {
    let mut st = Gemma4SpecStats::default();
    let debug = std::env::var("HD_DF_DEBUG").is_ok_and(|v| v == "1");
    if prompt.is_empty() {
        return Err("빈 프롬프트".into());
    }
    ex.reset_kv();
    dr.reset();
    let taps = dr.tap_layers().to_vec();
    let p = prompt.len();
    let tap_from = p.saturating_sub(dr.tap_rows());
    let t0 = Instant::now();
    let mut logits = ex.prefill_tokens_tapped(prompt, 0, &taps, tap_from, |e, rows, pos0| dr.ctx_from_taps(e, rows, pos0, prompt))?;
    dr.set_ctx_start(tap_from);
    let mut root = select_suppressed_greedy(&mut logits, ex.suppressed_tokens())?;
    st.prefill_s = t0.elapsed().as_secs_f64();
    let t1 = Instant::now();
    let max_ctx = ex.config().max_ctx;
    let mut out = vec![root];
    let mut pos = p;
    let done = |out: &[u32], from: usize| out.len() >= n_gen || out[from..].iter().any(|t| eos.contains(t));
    if !done(&out, 0) {
        let td = Instant::now();
        let mut drafts = dr.round(ex, 0, 0, root, pos)?;
        st.draft_s += td.elapsed().as_secs_f64();
        loop {
            let m = (dr.steps() + 1).min(max_ctx.saturating_sub(pos));
            if m == 0 {
                break;
            }
            let mut window = [0u32; G4DF_BLOCK];
            window[0] = root;
            window[1..m].copy_from_slice(&drafts[..m - 1]);
            let tv = Instant::now();
            let g = ex.verify_greedy(&window[..m], pos, Some(&taps))?;
            st.verify_s += tv.elapsed().as_secs_f64();
            let k = accept_len(&window[..m], &g);
            let bonus = g[k - 1];
            if debug {
                eprintln!("[dflash-dbg] pos {pos} window {:?} target {:?} k {k}", &window[..m], g);
            }
            ex.rewind_verified(pos + k)?;
            st.k_hist[k] += 1;
            st.proposed += m - 1;
            st.rounds += 1;
            let from = out.len();
            out.extend_from_slice(&window[1..k]);
            out.push(bonus);
            pos += k;
            root = bonus;
            if done(&out, from) || pos >= max_ctx {
                break;
            }
            let td = Instant::now();
            drafts = dr.round(ex, k, pos - k, bonus, pos)?;
            st.draft_s += td.elapsed().as_secs_f64();
        }
    }
    st.decode_s = t1.elapsed().as_secs_f64();
    if let Some(i) = out.iter().position(|t| eos.contains(t)) {
        out.truncate(i + 1);
    }
    out.truncate(n_gen);
    Ok((out, st))
}

/// 실물 검수: 프롬프트를 탭 캡처 프리필 → 1라운드 드래프트 후 GPU 최종 norm `[8][H]`를 CPU 참조
/// ([`Gemma4DFlashRef`], 같은 탭·앵커·fq4 가중치)와 행별 코사인으로 대조한다. 반환 = (행별 cos, GPU 드래프트 7개).
pub fn gemma4_drafter_check<'d>(
    ex: &mut Gemma4GpuExec<'d>,
    dr: &mut Gemma4Drafter<'d>,
    dir: &Path,
    prompt: &[u32],
) -> R<(Vec<f64>, [u32; G4DF_DRAFTS])> {
    let h = dr.cfg.hidden_size;
    let nt = dr.tap_layers().len();
    let p = prompt.len();
    if p > dr.opts.tap_rows {
        return Err("검수 프롬프트는 탭 행 수 이하여야 한다".into());
    }
    ex.reset_kv();
    dr.reset();
    let taps_ids = dr.tap_layers().to_vec();
    let mut host = vec![0f64; p * nt * h];
    let logits = ex.prefill_tokens_tapped(prompt, 0, &taps_ids, 0, |e, rows, pos0| {
        dr.ctx_from_taps(e, rows, pos0)?;
        let (ptr, _) = e.taps_buffer().ok_or("탭 버퍼 없음")?;
        let mut raw = vec![0u8; nt * rows * h * 4];
        e.driver().memcpy_d2h_async_at(&mut raw, ptr, e.stream()).map_err(s)?;
        e.stream().synchronize().map_err(s)?;
        let v: Vec<f32> = raw.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
        for r in 0..rows {
            for i in 0..nt {
                for c in 0..h {
                    host[(pos0 + r) * nt * h + i * h + c] = v[(i * rows + r) * h + c] as f64;
                }
            }
        }
        Ok(())
    })?;
    let root = argmax_first(&logits);
    let drafts = dr.round(ex, 0, 0, root, p)?;
    let gpu = dr.read_hidden(ex)?;
    let mut rf = Gemma4DFlashRef::open(dir)?;
    rf.ctx_update(&host, p, 0);
    let emb = |ex: &mut Gemma4GpuExec<'d>, t: u32, scale: bool| -> R<Vec<f64>> {
        let mut e = vec![0f32; h];
        ex.embed_scaled(t, &mut e)?;
        let r = if scale { 1.0 } else { 1.0 / (h as f64).sqrt() };
        Ok(e.iter().map(|&v| v as f64 * r).collect())
    };
    let a = emb(ex, root, dr.opts.emb_scale)?;
    let m = emb(ex, dr.cfg.mask_token_id as u32, dr.opts.emb_scale)?;
    let want = rf.block_hidden(p, &a, &m, &dr.opts, 0);
    let cos = (0..dr.opts.run_block)
        .map(|r| {
            let (x, y) = (&gpu[r * h..(r + 1) * h], &want[r * h..(r + 1) * h]);
            let d: f64 = x.iter().zip(y).map(|(&a, &b)| a as f64 * b).sum();
            let na: f64 = x.iter().map(|&a| (a as f64).powi(2)).sum();
            let nb: f64 = y.iter().map(|b| b * b).sum();
            d / (na.sqrt() * nb.sqrt())
        })
        .collect();
    Ok((cos, drafts))
}

// ═════════════════════════════ CPU 참조(f64, GPU 커널과 독립) ═════════════════════════════
//
// 수식 출처: z-lab `DFlashDraftModel`·speculators `DFlash2DraftModel`(Strata `dflash2_ref.py` 포트) — 컨텍스트 =
// fc(탭 연결) → hidden_norm → 층별 K(norm+RoPE)·V, 블록 = [앵커, 마스크×7] → 층(input norm → [prepare conv] →
// q/k/v → norm+RoPE → 어텐션 → o → [finish conv] 잔차 → post norm → [prepare conv] → act(gate)·up → down →
// [finish conv] 잔차) → norm. fq4 가중치는 `decode_fq_matrix`로 복원하고 입력은 부호 + 정규 H128로 회전한다.

/// fq 선형(복원 q + 중심·unit·행 스케일 + 입력 부호, rot_in = 1|128).
struct RefLin {
    n: usize,
    k: usize,
    q: Vec<u8>,
    centre: f64,
    unit: f64,
    s_row: Vec<f64>,
    sign: Vec<bool>,
    rot: usize,
}

fn le_u32(b: &[u8]) -> Vec<u32> {
    b.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect()
}

impl RefLin {
    fn open(pack: &Fitq2Pack, name: &str) -> R<Self> {
        let t = pack.tensor(name).ok_or_else(|| format!("참조: {name} 없음"))?;
        let Fitq2Storage::Packed { code, rot_in, sign_in, unit, .. } = &t.storage else {
            return Err(format!("참조: {name} packed 아님"));
        };
        let (n, k) = (t.shape[0] as usize, t.shape[1] as usize);
        let words = le_u32(pack.part_bytes(name, "streams").map_err(s)?);
        let q = decode_fq_matrix(*code, &words, n, k).map_err(s)?;
        let s_row = pack
            .part_bytes(name, "s_row")
            .map_err(s)?
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]) as f64)
            .collect();
        let sign = match (rot_in, sign_in) {
            (1, _) => Vec::new(),
            (_, Some(sn)) => {
                let w = le_u32(pack.part_bytes(sn, "bits").map_err(s)?);
                (0..k).map(|i| (w[i / 32] >> (i % 32)) & 1 == 1).collect()
            }
            _ => return Err(format!("참조: {name} 입력 부호 누락")),
        };
        Ok(Self { n, k, q, centre: code.centre() as f64, unit: *unit as f64, s_row, sign, rot: *rot_in as usize })
    }

    /// 입력 회전: 부호 → 블록별 정규 FWHT(1/√rot).
    fn rotate(&self, x: &[f64]) -> Vec<f64> {
        let mut v: Vec<f64> = if self.sign.is_empty() {
            x.to_vec()
        } else {
            x.iter().zip(&self.sign).map(|(&a, &n)| if n { -a } else { a }).collect()
        };
        if self.rot > 1 {
            for blk in v.chunks_mut(self.rot) {
                let mut hh = 1;
                while hh < blk.len() {
                    for i in (0..blk.len()).step_by(2 * hh) {
                        for j in i..i + hh {
                            let (a, b) = (blk[j], blk[j + hh]);
                            blk[j] = a + b;
                            blk[j + hh] = a - b;
                        }
                    }
                    hh *= 2;
                }
                let sc = 1.0 / (self.rot as f64).sqrt();
                blk.iter_mut().for_each(|x| *x *= sc);
            }
        }
        v
    }

    /// `x [m][k] → [m][n]`(f64 누산, 출력 행을 스레드로 나눔).
    fn apply(&self, x: &[f64], m: usize) -> Vec<f64> {
        let xr: Vec<f64> = x.chunks(self.k).take(m).flat_map(|r| self.rotate(r)).collect();
        let threads = std::thread::available_parallelism().map_or(1, |n| n.get()).min(32).min(self.n.max(1));
        let per = self.n.div_ceil(threads);
        let mut y = vec![0f64; m * self.n];
        let parts: Vec<(usize, Vec<f64>)> = std::thread::scope(|sc| {
            let hs: Vec<_> = (0..threads)
                .map(|t| {
                    let xr = &xr;
                    sc.spawn(move || {
                        let (lo, hi) = (t * per, ((t + 1) * per).min(self.n));
                        let mut out = vec![0f64; m * hi.saturating_sub(lo)];
                        for n in lo..hi {
                            let w = &self.q[n * self.k..(n + 1) * self.k];
                            for r in 0..m {
                                let xrow = &xr[r * self.k..(r + 1) * self.k];
                                let a: f64 = w.iter().zip(xrow).map(|(&q, &v)| (q as f64 - self.centre) * v).sum();
                                out[r * (hi - lo) + (n - lo)] = a * self.unit * self.s_row[n];
                            }
                        }
                        (lo, out)
                    })
                })
                .collect();
            hs.into_iter().map(|h| h.join().unwrap()).collect()
        });
        for (lo, out) in parts {
            let w = out.len() / m.max(1);
            for r in 0..m {
                y[r * self.n + lo..r * self.n + lo + w].copy_from_slice(&out[r * w..(r + 1) * w]);
            }
        }
        y
    }
}

fn ref_exact(pack: &Fitq2Pack, name: &str) -> R<Vec<f64>> {
    let b = pack.part_bytes(name, "data").map_err(s)?;
    Ok(b.chunks_exact(2).map(|c| bf16_to_f32(u16::from_le_bytes([c[0], c[1]])) as f64).collect())
}

fn ref_rms(x: &[f64], w: &[f64], eps: f64) -> Vec<f64> {
    let ss: f64 = x.iter().map(|v| v * v).sum();
    let r = 1.0 / (ss / x.len() as f64 + eps).sqrt();
    x.iter().zip(w).map(|(v, g)| v * r * g).collect()
}

struct RefLayer {
    input_ln: Vec<f64>,
    post_ln: Vec<f64>,
    q_norm: Vec<f64>,
    k_norm: Vec<f64>,
    conv: Option<(Vec<f64>, Vec<f64>, RefLin, RefLin)>,
    q: RefLin,
    k: RefLin,
    v: RefLin,
    o: RefLin,
    gate: RefLin,
    up: RefLin,
    down: RefLin,
}

/// 드래프터 CPU 참조. `ctx_k/ctx_v[l][pos]` = 컨텍스트 K(norm+RoPE)·V.
pub struct Gemma4DFlashRef {
    pub cfg: Gemma4DFlashConfig,
    fc: RefLin,
    hidden_norm: Vec<f64>,
    norm: Vec<f64>,
    layers: Vec<RefLayer>,
    inv_freq: Vec<f32>,
    rot_pairs: usize,
    ctx_k: Vec<Vec<Vec<f64>>>,
    ctx_v: Vec<Vec<Vec<f64>>>,
}

impl Gemma4DFlashRef {
    pub fn open(dir: &Path) -> R<Self> {
        let cfg = Gemma4DFlashConfig::from_dir(dir).map_err(s)?;
        let pack = Fitq2Pack::open(dir).map_err(s)?;
        let mut layers = Vec::new();
        for l in 0..cfg.num_hidden_layers {
            let n = |sfx: &str| format!("layers.{l}.{sfx}");
            let conv = if cfg.conv_group_size > 0 {
                Some((
                    ref_exact(&pack, &n("attention_conv.base_kernel"))?,
                    ref_exact(&pack, &n("mlp_conv.base_kernel"))?,
                    RefLin::open(&pack, &n("attention_conv.kernel_projection.weight"))?,
                    RefLin::open(&pack, &n("mlp_conv.kernel_projection.weight"))?,
                ))
            } else {
                None
            };
            layers.push(RefLayer {
                input_ln: ref_exact(&pack, &n("input_layernorm.weight"))?,
                post_ln: ref_exact(&pack, &n("post_attention_layernorm.weight"))?,
                q_norm: ref_exact(&pack, &n("self_attn.q_norm.weight"))?,
                k_norm: ref_exact(&pack, &n("self_attn.k_norm.weight"))?,
                conv,
                q: RefLin::open(&pack, &n("self_attn.q_proj.weight"))?,
                k: RefLin::open(&pack, &n("self_attn.k_proj.weight"))?,
                v: RefLin::open(&pack, &n("self_attn.v_proj.weight"))?,
                o: RefLin::open(&pack, &n("self_attn.o_proj.weight"))?,
                gate: RefLin::open(&pack, &n("mlp.gate_proj.weight"))?,
                up: RefLin::open(&pack, &n("mlp.up_proj.weight"))?,
                down: RefLin::open(&pack, &n("mlp.down_proj.weight"))?,
            });
        }
        let (inv_freq, rot_pairs) = rope_inv_freq(&cfg);
        Ok(Self {
            fc: RefLin::open(&pack, "fc.weight")?,
            hidden_norm: ref_exact(&pack, "hidden_norm.weight")?,
            norm: ref_exact(&pack, "norm.weight")?,
            layers,
            inv_freq,
            rot_pairs,
            ctx_k: vec![Vec::new(); cfg.num_hidden_layers],
            ctx_v: vec![Vec::new(); cfg.num_hidden_layers],
            cfg,
        })
    }

    fn rope(&self, v: &mut [f64], pos: usize) {
        let half = v.len() / 2;
        for i in 0..self.rot_pairs {
            let a = (pos as f32 * self.inv_freq[i]) as f64;
            let (sn, cs) = a.sin_cos();
            let (x, y) = (v[i], v[i + half]);
            v[i] = x * cs - y * sn;
            v[i + half] = y * cs + x * sn;
        }
    }

    fn heads(&self, raw: &[f64], nh: usize, w: &[f64], pos: usize) -> Vec<f64> {
        let hd = self.cfg.head_dim;
        let mut out = Vec::with_capacity(nh * hd);
        for h in 0..nh {
            let mut v = ref_rms(&raw[h * hd..(h + 1) * hd], w, self.cfg.rms_norm_eps);
            self.rope(&mut v, pos);
            out.extend(v);
        }
        out
    }

    /// 컨텍스트 위치 `pos0..`에 탭 행(`taps[rows][nt·H]`)을 기록한다.
    pub fn ctx_update(&mut self, taps: &[f64], rows: usize, pos0: usize) {
        let c = self.cfg.clone();
        let f = self.fc.apply(taps, rows);
        for r in 0..rows {
            let hn = ref_rms(&f[r * c.hidden_size..(r + 1) * c.hidden_size], &self.hidden_norm, c.rms_norm_eps);
            let pos = pos0 + r;
            for l in 0..c.num_hidden_layers {
                let kk = self.layers[l].k.apply(&hn, 1);
                let vv = self.layers[l].v.apply(&hn, 1);
                let k = self.heads(&kk, c.num_key_value_heads, &self.layers[l].k_norm, pos);
                if self.ctx_k[l].len() <= pos {
                    self.ctx_k[l].resize(pos + 1, Vec::new());
                    self.ctx_v[l].resize(pos + 1, Vec::new());
                }
                self.ctx_k[l][pos] = k;
                self.ctx_v[l][pos] = vv;
            }
        }
    }

    fn conv(&self, x: &[f64], dyn_: &[f64], fin: bool, base: &[f64]) -> Vec<f64> {
        let c = &self.cfg;
        let (h, grp) = (c.hidden_size, c.conv_group_size);
        let (groups, ld) = (h / grp, c.conv_dyn_dim());
        let (doff, boff) = if fin { (2 * groups, 2 * h) } else { (0, 0) };
        let rows = x.len() / h;
        let mut out = vec![0f64; x.len()];
        for t in 0..rows {
            for ch in 0..h {
                let g = ch / grp;
                let mut a = (base[boff + ch] + dyn_[t * ld + doff + g]) * x[t * h + ch];
                if t > 0 {
                    a += (base[boff + h + ch] + dyn_[t * ld + doff + groups + g]) * x[(t - 1) * h + ch];
                }
                out[t * h + ch] = a;
            }
        }
        out
    }

    /// 블록 8행(앵커 위치 `s`)의 최종 norm `[8][H]`. `opts`의 층별 창·인과·문맥 시작(`cs`)을 쓴다.
    pub fn block_hidden(&self, s: usize, anchor_emb: &[f64], mask_emb: &[f64], opts: &Gemma4DrafterOpts, cs: usize) -> Vec<f64> {
        let c = &self.cfg;
        let (h, b) = (c.hidden_size, opts.run_block);
        let (nq, nkv, hd) = (c.num_attention_heads, c.num_key_value_heads, c.head_dim);
        let (qd, kvd, gq) = (nq * hd, nkv * hd, nq / nkv);
        let mut x = Vec::with_capacity(b * h);
        x.extend_from_slice(anchor_emb);
        for _ in 1..b {
            x.extend_from_slice(mask_emb);
        }
        let rms_rows = |v: &[f64], w: &[f64]| -> Vec<f64> { v.chunks(h).flat_map(|r| ref_rms(r, w, c.rms_norm_eps)).collect() };
        for (l, ly) in self.layers.iter().enumerate() {
            let xn = rms_rows(&x, &ly.input_ln);
            let dy = ly.conv.as_ref().map(|cv| cv.2.apply(&xn, b));
            let x2 = match (&ly.conv, &dy) {
                (Some(cv), Some(d)) => self.conv(&xn, d, false, &cv.0),
                _ => xn.clone(),
            };
            let (qr, kr, vr) = (ly.q.apply(&x2, b), ly.k.apply(&x2, b), ly.v.apply(&x2, b));
            let bq: Vec<Vec<f64>> = (0..b).map(|t| self.heads(&qr[t * qd..(t + 1) * qd], nq, &ly.q_norm, s + t)).collect();
            let bk: Vec<Vec<f64>> = (0..b).map(|t| self.heads(&kr[t * kvd..(t + 1) * kvd], nkv, &ly.k_norm, s + t)).collect();
            let mut ao = vec![0f64; b * qd];
            let scale = 1.0 / (hd as f64).sqrt();
            let w = opts.windows[l];
            for t in 0..b {
                let q = s + t;
                let lo = if w > 0 { cs.max((q + 1).saturating_sub(w)) } else { cs };
                let hi = if opts.causal { q + 1 } else { s + b };
                for hh in 0..nq {
                    let kvh = hh / gq;
                    let qv = &bq[t][hh * hd..(hh + 1) * hd];
                    let mut keys: Vec<(f64, &[f64])> = Vec::new();
                    for p in lo..hi {
                        let (kv, vv): (&[f64], &[f64]) = if p < s {
                            (&self.ctx_k[l][p][kvh * hd..(kvh + 1) * hd], &self.ctx_v[l][p][kvh * hd..(kvh + 1) * hd])
                        } else {
                            let j = p - s;
                            (&bk[j][kvh * hd..(kvh + 1) * hd], &vr[j * kvd + kvh * hd..j * kvd + (kvh + 1) * hd])
                        };
                        let sc: f64 = qv.iter().zip(kv).map(|(a, b)| a * b).sum::<f64>() * scale;
                        keys.push((sc, vv));
                    }
                    let mx = keys.iter().map(|k| k.0).fold(f64::NEG_INFINITY, f64::max);
                    let den: f64 = keys.iter().map(|k| (k.0 - mx).exp()).sum();
                    for d in 0..hd {
                        let num: f64 = keys.iter().map(|k| (k.0 - mx).exp() * k.1[d]).sum();
                        ao[t * qd + hh * hd + d] = num / den;
                    }
                }
            }
            let o = ly.o.apply(&ao, b);
            let oc = match (&ly.conv, &dy) {
                (Some(cv), Some(d)) => self.conv(&o, d, true, &cv.0),
                _ => o,
            };
            x.iter_mut().zip(&oc).for_each(|(a, v)| *a += v);
            let xn = rms_rows(&x, &ly.post_ln);
            let dm = ly.conv.as_ref().map(|cv| cv.3.apply(&xn, b));
            let x2 = match (&ly.conv, &dm) {
                (Some(cv), Some(d)) => self.conv(&xn, d, false, &cv.1),
                _ => xn.clone(),
            };
            let (g, u) = (ly.gate.apply(&x2, b), ly.up.apply(&x2, b));
            let a: Vec<f64> = g.iter().zip(&u).map(|(&gv, &uv)| act_ref(c.hidden_act, gv as f32) as f64 * uv).collect();
            let m = ly.down.apply(&a, b);
            let mc = match (&ly.conv, &dm) {
                (Some(cv), Some(d)) => self.conv(&m, d, true, &cv.1),
                _ => m,
            };
            x.iter_mut().zip(&mc).for_each(|(a, v)| *a += v);
        }
        rms_rows(&x, &self.norm)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    /// z-lab DFlash(26B-A4B): conv·선택기 없음, 6탭, block 16, 층별 창.
    fn cfg_26b() -> Value {
        json!({"architectures":["DFlashDraftModel"],"block_size":16,"dflash_config":{"mask_token_id":4,
        "target_layer_ids":[1,6,11,17,22,27]},"final_logit_softcapping":30.0,"head_dim":128,"hidden_act":"silu",
        "hidden_size":2816,"intermediate_size":5632,"layer_types":["sliding_attention","sliding_attention",
        "sliding_attention","sliding_attention","full_attention"],"num_attention_heads":32,"num_hidden_layers":5,
        "num_key_value_heads":8,"num_target_layers":30,"rms_norm_eps":1e-6,"sliding_window":2048,"vocab_size":262144,
        "rope_theta":1000000,"rope_scaling":null})
    }
    fn cfg_12b() -> Value {
        json!({"architectures":["DFlash2DraftModel"],"block_size":8,"dflash2_config":{"block_size":8,
        "conv_group_size":16,"conv_kernel_size":2,"mask_token_id":4,"selector_rank":256,"selector_top_k":16,
        "target_layer_ids":[1,5,17,29,41]},"final_logit_softcapping":30.0,"head_dim":256,
        "hidden_act":"gelu_pytorch_tanh","hidden_size":3840,"intermediate_size":15360,"num_attention_heads":16,
        "num_hidden_layers":5,"num_key_value_heads":8,"num_target_layers":48,"rms_norm_eps":1e-6,
        "rope_parameters":{"partial_rotary_factor":0.25,"rope_theta":1000000.0,"rope_type":"proportional"},
        "sliding_window":null,"vocab_size":262144})
    }
    fn cfg_31b() -> Value {
        json!({"architectures":["DFlash2DraftModel"],"aux_hidden_state_layer_ids":[1,17,29,47,59],"block_size":8,
        "conv_group_size":16,"conv_kernel_size":2,"draft_vocab_size":262144,"mask_token_id":4,"selector_rank":256,
        "selector_top_k":16,"sliding_window_non_causal":true,"speculators_config":{"algorithm":"dflash2"},
        "transformer_layer_config":{"head_dim":256,"hidden_act":"silu","hidden_size":5376,"intermediate_size":21504,
        "num_attention_heads":32,"num_hidden_layers":5,"num_key_value_heads":16,"rms_norm_eps":1e-6,
        "layer_types":["sliding_attention","sliding_attention","sliding_attention","sliding_attention","sliding_attention"],
        "rope_parameters":{"rope_theta":10000.0,"rope_type":"default"},"sliding_window":2048,"vocab_size":262144}})
    }

    #[test]
    fn gemma4_dflash_parse_three_schemas() {
        let a = Gemma4DFlashConfig::from_values(&cfg_26b(), None).unwrap();
        assert_eq!((a.hidden_size, a.head_dim, a.num_key_value_heads, a.block_size), (2816, 128, 8, 16));
        assert_eq!(a.target_layer_ids, vec![1, 6, 11, 17, 22, 27]);
        assert_eq!((a.conv_group_size, a.selector_rank, a.conv_dyn_dim()), (0, 0, 0));
        assert_eq!(a.layer_sliding, vec![true, true, true, true, false]);
        assert_eq!((a.rope_theta, a.is_causal, a.vllm_hidden), (1.0e6, false, false));

        let b = Gemma4DFlashConfig::from_values(&cfg_12b(), None).unwrap();
        assert_eq!((b.hidden_size, b.head_dim, b.mask_token_id, b.conv_dyn_dim()), (3840, 256, 4, 960));
        assert_eq!(b.hidden_act, Gemma4DFlashAct::GeluTanh);
        assert_eq!((b.partial_rotary_factor, b.sliding_window, b.layer_sliding.clone()), (0.25, None, vec![false; 5]));
        assert_eq!(b.target_layer_ids, vec![1, 5, 17, 29, 41]);

        let c = Gemma4DFlashConfig::from_values(&cfg_31b(), None).unwrap();
        assert!(c.vllm_hidden && !a.vllm_hidden && !b.vllm_hidden);
        assert_eq!((c.hidden_size, c.num_attention_heads, c.vocab_size), (5376, 32, 262144));
        assert_eq!((c.rope_theta, c.is_causal, c.final_logit_softcapping), (10000.0, false, None));
        assert_eq!((c.target_layer_ids.clone(), c.num_target_layers, c.selector_top_k), (vec![1, 17, 29, 47, 59], None, 16));
        // 층 수·홀수 GQA·conv 커널 2 위반은 거부
        let mut bad = cfg_26b();
        bad["num_key_value_heads"] = json!(32);
        assert!(Gemma4DFlashConfig::from_values(&bad, None).is_err());
        let mut bad = cfg_12b();
        bad["dflash2_config"]["conv_kernel_size"] = json!(3);
        assert!(Gemma4DFlashConfig::from_values(&bad, None).is_err());
    }

    #[test]
    fn gemma4_dflash_pairing() {
        let c = Gemma4DFlashConfig::from_values(&cfg_26b(), None).unwrap();
        let ok = Gemma4TargetDims { hidden_size: 2816, vocab_size: 262_144, num_hidden_layers: 30 };
        c.check_target(&ok).unwrap();
        assert!(c.check_target(&Gemma4TargetDims { hidden_size: 3840, ..ok }).is_err());
        assert!(c.check_target(&Gemma4TargetDims { vocab_size: 262_143, ..ok }).is_err());
        assert!(c.check_target(&Gemma4TargetDims { num_hidden_layers: 28, ..ok }).is_err());
    }

    #[test]
    fn gemma4_dflash_spec_helpers() {
        assert_eq!(argmax_first(&[1.0, 3.0, 3.0, 2.0]), 1);
        assert_eq!(argmax_first(&[f32::NAN, 0.5, f32::NAN, 0.7]), 3);
        assert_eq!(argmax_first(&[f32::NEG_INFINITY, f32::NAN]), 0);
        let w = [10u32, 11, 12, 13, 14, 15, 16, 17];
        assert_eq!(accept_len(&w, &[99, 0, 0, 0, 0, 0, 0, 0]), 1);
        assert_eq!(accept_len(&w, &[11, 12, 99, 0, 0, 0, 0, 0]), 3);
        assert_eq!(accept_len(&w, &[11, 12, 13, 14, 15, 16, 17, 55]), 8);
        assert_eq!(accept_len(&w, &[11, 99, 13, 14, 15, 16, 17, 55]), 2);
        assert_eq!(accept_len(&w[..3], &[11, 12, 13]), 3);
        assert!(drafter_env_disabled(Some("0")) && drafter_env_disabled(Some(" off ")) && !drafter_env_disabled(Some("1")));
        assert!(!drafter_env_disabled(None));
        assert_eq!((default_tap_rows(4096), default_tap_rows(262_144)), (G4DF_TAP_ROWS, G4DF_TAP_ROWS_LONG));
        let mut st = Gemma4SpecStats::default();
        st.rounds = 4;
        st.proposed = st.rounds * 7;
        st.k_hist[1] = 1;
        st.k_hist[3] = 2;
        st.k_hist[8] = 1;
        assert!((st.tau() - 3.75).abs() < 1e-12);
        assert!((st.accept_rate() - 11.0 / 28.0).abs() < 1e-12);
        let mut st16 = Gemma4SpecStats::default();
        st16.rounds = 2;
        st16.proposed = 30;
        st16.k_hist[16] = 1;
        st16.k_hist[4] = 1;
        assert!((st16.tau() - 10.0).abs() < 1e-12);
        assert!((st16.accept_rate() - 18.0 / 30.0).abs() < 1e-12);
        // K=3 두 라운드와 컨텍스트 끝에서 제안 1개만 검증한 라운드.
        let mut short = Gemma4SpecStats::default();
        short.rounds = 3;
        short.proposed = 3 + 3 + 1;
        short.k_hist[4] = 1;
        short.k_hist[2] = 2;
        assert!((short.accept_rate() - 5.0 / 7.0).abs() < 1e-12);
    }

    #[test]
    fn gemma4_dflash_resolve_drafter_dir() {
        let base = std::env::temp_dir().join(format!("g4df_resolve_{}", std::process::id()));
        let model = base.join("model");
        std::fs::create_dir_all(model.join("drafter")).unwrap();
        assert_eq!(resolve_drafter_dir(&model, None, false), None);
        std::fs::write(model.join("drafter").join("fitq_manifest.json"), b"{}").unwrap();
        assert_eq!(resolve_drafter_dir(&model, None, false), Some(model.join("drafter")));
        assert_eq!(resolve_drafter_dir(&model, None, true), None);
        let other = base.join("other");
        assert_eq!(resolve_drafter_dir(&model, Some(&other), true), Some(other.clone()));
        let file = model.join("model.fitq");
        std::fs::write(&file, b"x").unwrap();
        assert_eq!(resolve_drafter_dir(&file, None, false), Some(model.join("drafter")));
        std::fs::remove_dir_all(&base).unwrap();
    }

    #[test]
    fn gemma4_dflash_opts_and_rope() {
        let a = Gemma4DFlashConfig::from_values(&cfg_26b(), None).unwrap();
        let o = Gemma4DrafterOpts::from_config(&a, 4096).unwrap();
        assert_eq!((o.windows.clone(), o.causal, o.emb_scale), (vec![2048, 2048, 2048, 2048, 4096], false, true));
        assert_eq!((o.tap_layers.clone(), o.ring_cells(), o.attn_splits()), (vec![1, 6, 11, 17, 22, 27], 4160, 16));
        let b = Gemma4DFlashConfig::from_values(&cfg_12b(), None).unwrap();
        let o = Gemma4DrafterOpts::from_config(&b, 4096).unwrap();
        assert_eq!((o.windows.clone(), o.ring_cells() % 16, o.softcap), (vec![4096; 5], 0, Some(30.0)));
        let (inv, pairs) = rope_inv_freq(&b);
        assert_eq!((inv.len(), pairs, inv[0]), (128, 32, 1.0));
        assert!((inv[1] - 1.0 / 1.0e6f32.powf(2.0 / 256.0)).abs() < 1e-12);
        let c = Gemma4DFlashConfig::from_values(&cfg_31b(), None).unwrap();
        let o = Gemma4DrafterOpts::from_config(&c, 262_144).unwrap();
        // speculators: 탭 = 층 입력(L-1 출력), 원시 임베딩, softcap 없음, 초장문 탭 256행
        assert_eq!((o.tap_layers.clone(), o.emb_scale, o.softcap, o.tap_rows), (vec![0, 16, 28, 46, 58], false, None, 256));
        assert_eq!((o.ring_cells(), o.attn_splits(), rope_inv_freq(&c).1), (2112, 8, 128));
    }

    #[test]
    fn gemma4_dflash_cpu_ref() {
        assert_eq!(bf16_to_f32(0x3f80), 1.0);
        assert!((act_ref(Gemma4DFlashAct::SiLU, 1.0) - 0.731_058_6).abs() < 1e-6);
        assert!((act_ref(Gemma4DFlashAct::GeluTanh, 1.0) - 0.841_192).abs() < 1e-5);
    }

    // ───────────────────────── GPU 합성 대조(SM86 필요, --ignored) ─────────────────────────

    struct Rng(u64);
    impl Rng {
        fn next(&mut self) -> u64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            self.0
        }
        fn f(&mut self) -> f32 {
            ((self.next() >> 11) as f64 / (1u64 << 53) as f64 * 2.0 - 1.0) as f32
        }
    }

    fn bytes_f32(v: &[f32]) -> Vec<u8> {
        v.iter().flat_map(|x| x.to_le_bytes()).collect()
    }

    fn f32s(b: &[u8]) -> Vec<f32> {
        b.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect()
    }

    struct Gpu {
        drv: &'static CudaDriver,
        st: &'static crate::driver::CudaStream<'static>,
        k4: Gemma4Kernels<'static>,
    }

    impl Gpu {
        fn new() -> Self {
            let drv: &'static CudaDriver = Box::leak(Box::new(CudaDriver::load().unwrap()));
            drv.init().unwrap();
            let ctx = drv.primary_ctx_retain(0).unwrap();
            drv.ctx_set_current(ctx).unwrap();
            let st = Box::leak(Box::new(drv.stream_create(crate::driver::CU_STREAM_NON_BLOCKING).unwrap()));
            Self { drv, st, k4: Gemma4Kernels::load(drv).unwrap() }
        }
        fn up(&self, b: &[u8], keep: &mut Vec<DeviceBuf<'static>>) -> u64 {
            let d = self.drv.mem_alloc(b.len().max(256)).unwrap();
            self.drv.memcpy_h2d_async_at(d.as_raw(), b, self.st).unwrap();
            let p = d.as_raw();
            keep.push(d);
            p
        }
        fn down(&self, p: u64, n: usize) -> Vec<u8> {
            let mut v = vec![0u8; n];
            self.drv.memcpy_d2h_async_at(&mut v, p, self.st).unwrap();
            self.st.synchronize().unwrap();
            v
        }
    }

    /// `g4df_attn_{128,256}` + 병합을 f64 참조(Q·P FP16 반올림 반영)와 대조한다(창·인과·문맥 시작·링 순환).
    #[test]
    #[ignore = "SM86 GPU 필요"]
    fn gpu_g4df_attention_matches_reference() {
        use crate::ops_ref::{f16_to_f32, f32_to_f16_rne};
        let g = Gpu::new();
        let mut rng = Rng(0x0bad_cafe_dead_beef);
        for (nq, nkv, hd, window, causal, s0, cs, nsp) in [
            (32usize, 8usize, 128usize, 2048usize, 0i32, 100usize, 0usize, 8usize),
            (16, 4, 128, 2048, 1, 5000, 0, 8),
            (32, 16, 256, 2048, 0, 2500, 0, 8),
            (16, 8, 256, 0, 0, 300, 40, 4),
            (32, 8, 128, 4096, 0, 9000, 0, 16),
        ] {
            let mut keep = Vec::new();
            let cells = (window.max(4096) + 64).next_multiple_of(16);
            let qo: Vec<f32> = (0..8 * nq * hd).map(|_| rng.f() * 2.0).collect();
            let kr: Vec<u16> = (0..cells * nkv * hd).map(|_| f32_to_f16_rne(rng.f() * 2.0)).collect();
            let vr: Vec<u16> = (0..cells * nkv * hd).map(|_| f32_to_f16_rne(rng.f() * 2.0)).collect();
            let meta = [s0 as i32, 0, 0, 0, cs as i32, 0, 0, 0];
            let h16 = |v: &[u16]| -> Vec<u8> { v.iter().flat_map(|x| x.to_le_bytes()).collect() };
            let (dq, dk, dv) = (g.up(&bytes_f32(&qo), &mut keep), g.up(&h16(&kr), &mut keep), g.up(&h16(&vr), &mut keep));
            let dm = g.up(&meta.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>(), &mut keep);
            let mt = nq / nkv / 2;
            let po = g.up(&vec![0u8; nsp * nkv * mt * 16 * hd * 4], &mut keep);
            let pm = g.up(&vec![0u8; nsp * nkv * mt * 32 * 4], &mut keep);
            let (nqi, nkvi, ci, wi, sc) = (nq as i32, nkv as i32, cells as i32, window as i32, 1.0f32 / (hd as f32).sqrt());
            let name = if hd == 128 { "g4df_attn_128" } else { "g4df_attn_256" };
            unsafe {
                g.k4.launch(name, lp([nkv * mt, nsp, 1], 128, 0), g.st, &mut kargs![dq, dk, dv, dm, po, pm, nqi, nkvi, ci, wi, causal, sc])
                    .unwrap();
                let (hdi, nspi) = (hd as i32, nsp as i32);
                // 병합은 qo 자리에 덮어쓴다(실행기와 같은 배치).
                g.k4.launch("g4df_attn_merge", lp([(nq * hd / 2).div_ceil(256), 8, 1], 256, 0), g.st, &mut kargs![po, pm, nqi, nkvi, hdi, nspi, dq])
                    .unwrap();
            }
            let got = f32s(&g.down(dq, 8 * nq * hd * 4));
            let g_ = nq / nkv;
            let (mut dot, mut na, mut nb, mut worst) = (0f64, 0f64, 0f64, 0f64);
            for t in 0..8 {
                let q = s0 + t;
                let lo = if window > 0 { cs.max((q + 1).saturating_sub(window)) } else { cs };
                let hi = if causal != 0 { q + 1 } else { s0 + 8 };
                for h in 0..nq {
                    let kvh = h / g_;
                    let qv: Vec<f64> = (0..hd).map(|d| f16_to_f32(f32_to_f16_rne(qo[(t * nq + h) * hd + d])) as f64).collect();
                    let mut sco = Vec::new();
                    for p in lo..hi {
                        let c = p % cells;
                        let s: f64 = (0..hd).map(|d| qv[d] * f16_to_f32(kr[(c * nkv + kvh) * hd + d]) as f64).sum();
                        sco.push((p, s * sc as f64));
                    }
                    let m = sco.iter().map(|x| x.1).fold(f64::NEG_INFINITY, f64::max);
                    let den: f64 = sco.iter().map(|x| (x.1 - m).exp()).sum();
                    for d in 0..hd {
                        let num: f64 = sco.iter().map(|&(p, s)| (s - m).exp() * f16_to_f32(vr[(kvh * hd + d) * cells + p % cells]) as f64).sum();
                        let (want, have) = (num / den, got[(t * nq + h) * hd + d] as f64);
                        worst = worst.max((have - want).abs());
                        dot += have * want;
                        na += have * have;
                        nb += want * want;
                    }
                }
            }
            let cos = dot / (na.sqrt() * nb.sqrt());
            eprintln!("{name} nq={nq} nkv={nkv} W={window} causal={causal} s={s0} cs={cs}: cos {cos:.7} 최대 오차 {worst:.2e}");
            assert!(cos > 0.99999 && worst < 5e-3, "어텐션 불일치 cos {cos} worst {worst}");
        }
    }

    /// `g4df_qkv_prep`(블록·컨텍스트 모드, 부분 RoPE)·`g4df_conv`·`g4df_res_rms`(conv 잔차·일반 잔차)·`g4df_act`·
    /// `g4df_tap`을 f64 참조와 대조한다.
    #[test]
    #[ignore = "SM86 GPU 필요"]
    fn gpu_g4df_elementwise_match_reference() {
        use crate::ops_ref::{f16_to_f32, f32_to_f16_rne};
        let g = Gpu::new();
        let mut rng = Rng(0x5eed_1234_abcd_0001);
        let bf = |x: f32| (x.to_bits() >> 16) as u16;
        let bfv = |v: &[u16]| -> Vec<u8> { v.iter().flat_map(|x| x.to_le_bytes()).collect() };
        for (nq, nkv, hd, pairs, theta, mode) in [(16usize, 8usize, 256usize, 32usize, 1.0e6f32, 0i32), (32, 8, 128, 64, 1.0e6, 0), (16, 8, 256, 32, 1.0e6, 1)] {
            let mut keep = Vec::new();
            let cells = 4160usize;
            let (s0, cp0, kacc) = (4100usize, 777usize, 5usize);
            let qb: Vec<f32> = (0..8 * nq * hd).map(|_| rng.f()).collect();
            let kb: Vec<f32> = (0..8 * nkv * hd).map(|_| rng.f()).collect();
            let vb: Vec<f32> = (0..8 * nkv * hd).map(|_| rng.f()).collect();
            let qn: Vec<u16> = (0..hd).map(|_| bf(1.0 + 0.5 * rng.f())).collect();
            let kn: Vec<u16> = (0..hd).map(|_| bf(1.0 + 0.5 * rng.f())).collect();
            let inv: Vec<f32> = (0..hd / 2).map(|i| 1.0 / theta.powf((2 * i) as f32 / hd as f32)).collect();
            let meta = [s0 as i32, cp0 as i32, 0, kacc as i32, 0, 0, 0, 0];
            let (dqb, dkb, dvb) = (g.up(&bytes_f32(&qb), &mut keep), g.up(&bytes_f32(&kb), &mut keep), g.up(&bytes_f32(&vb), &mut keep));
            let (dqn, dkn, dinv) = (g.up(&bfv(&qn), &mut keep), g.up(&bfv(&kn), &mut keep), g.up(&bytes_f32(&inv), &mut keep));
            let dm = g.up(&meta.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>(), &mut keep);
            let dqo = g.up(&vec![0u8; 8 * nq * hd * 4], &mut keep);
            let drk = g.up(&vec![0u8; cells * nkv * hd * 2], &mut keep);
            let drv_ = g.up(&vec![0u8; cells * nkv * hd * 2], &mut keep);
            let (rp, nqi, nkvi, hdi, ci, eps) = (pairs as i32, nq as i32, nkv as i32, hd as i32, cells as i32, 1e-6f32);
            let gy = if mode == 0 { nq + 2 * nkv } else { 2 * nkv };
            unsafe {
                g.k4.launch(
                    "g4df_qkv_prep",
                    lp([8, gy, 1], hd as u32, 0),
                    g.st,
                    &mut kargs![dqb, dkb, dvb, dqn, dkn, dinv, rp, dm, mode, dqo, drk, drv_, nqi, nkvi, hdi, ci, eps],
                )
                .unwrap();
            }
            let qo = f32s(&g.down(dqo, 8 * nq * hd * 4));
            let rk = g.down(drk, cells * nkv * hd * 2);
            let rv = g.down(drv_, cells * nkv * hd * 2);
            let h16 = |b: &[u8], i: usize| f16_to_f32(u16::from_le_bytes([b[2 * i], b[2 * i + 1]])) as f64;
            let normrope = |x: &[f32], w: &[u16], pos: usize| -> Vec<f64> {
                let ss: f64 = x.iter().map(|&v| (v as f64).powi(2)).sum();
                let r = 1.0 / (ss / hd as f64 + 1e-6).sqrt();
                let y: Vec<f64> = x.iter().zip(w).map(|(&v, &gw)| v as f64 * r * bf16_to_f32(gw) as f64).collect();
                let half = hd / 2;
                let mut o = y.clone();
                for i in 0..pairs {
                    let (sn, cs) = ((pos as f32 * inv[i]) as f64).sin_cos();
                    o[i] = y[i] * cs - y[i + half] * sn;
                    o[i + half] = y[i + half] * cs + y[i] * sn;
                }
                o
            };
            let mut worst = 0f64;
            for t in 0..8 {
                let (pos, valid) = if mode == 0 { (s0 + t, true) } else { (cp0 + t, t < kacc) };
                let cell = pos % cells;
                if mode == 0 {
                    for h in 0..nq {
                        let want = normrope(&qb[(t * nq + h) * hd..(t * nq + h + 1) * hd], &qn, pos);
                        for d in 0..hd {
                            worst = worst.max((qo[(t * nq + h) * hd + d] as f64 - want[d]).abs());
                        }
                    }
                }
                for h in 0..nkv {
                    let want = normrope(&kb[(t * nkv + h) * hd..(t * nkv + h + 1) * hd], &kn, pos);
                    for d in 0..hd {
                        let (k, v) = (h16(&rk, (cell * nkv + h) * hd + d), h16(&rv, (h * hd + d) * cells + cell));
                        if valid {
                            worst = worst.max(((k - want[d]).abs() - 2e-3 * want[d].abs()).max(0.0));
                            assert_eq!(v, f16_to_f32(f32_to_f16_rne(vb[(t * nkv + h) * hd + d])) as f64, "V 링 값");
                        } else {
                            assert_eq!((k, v), (0.0, 0.0), "k_acc 밖 행은 링에 쓰지 않는다");
                        }
                    }
                }
            }
            eprintln!("g4df_qkv_prep nq={nq} nkv={nkv} hd={hd} pairs={pairs} mode={mode}: 최대 오차 {worst:.2e}");
            assert!(worst < 2e-4, "qkv_prep 오차 {worst}");
        }
        let (h, grp, i_) = (3840usize, 16usize, 15360usize);
        let groups = h / grp;
        let ld = 4 * groups;
        let mut keep = Vec::new();
        let x: Vec<f32> = (0..8 * h).map(|_| rng.f()).collect();
        let dy: Vec<f32> = (0..8 * ld).map(|_| 0.3 * rng.f()).collect();
        let base: Vec<u16> = (0..4 * h).map(|_| bf(0.5 * rng.f())).collect();
        let w: Vec<u16> = (0..h).map(|_| bf(1.0 + 0.3 * rng.f())).collect();
        let (dx, ddy, dbase, dw) = (g.up(&bytes_f32(&x), &mut keep), g.up(&bytes_f32(&dy), &mut keep), g.up(&bfv(&base), &mut keep), g.up(&bfv(&w), &mut keep));
        let dout = g.up(&vec![0u8; 8 * h * 4], &mut keep);
        let (hi, gi, ldi, eps) = (h as i32, grp as i32, ld as i32, 1e-6f32);
        let bf2 = |i: usize| bf16_to_f32(base[i]) as f64;
        let conv_ref = |t: usize, c: usize, off: usize, boff: usize| -> f64 {
            let gg = c / grp;
            let mut a = (bf2(boff + c) + dy[t * ld + off + gg] as f64) * x[t * h + c] as f64;
            if t > 0 {
                a += (bf2(boff + h + c) + dy[t * ld + off + groups + gg] as f64) * x[(t - 1) * h + c] as f64;
            }
            a
        };
        unsafe {
            g.k4.launch("g4df_conv", lp([h.div_ceil(256), 8, 1], 256, 0), g.st, &mut kargs![dx, ddy, ldi, dbase, dout, hi, gi]).unwrap();
        }
        let got = f32s(&g.down(dout, 8 * h * 4));
        let worst = (0..8 * h).map(|j| (got[j] as f64 - conv_ref(j / h, j % h, 0, 0)).abs()).fold(0f64, f64::max);
        eprintln!("g4df_conv: 최대 오차 {worst:.2e}");
        assert!(worst < 1e-5);
        // res_rms: conv 잔차와 일반 잔차(z-lab)
        for with_conv in [true, false] {
            let hres: Vec<f32> = (0..8 * h).map(|_| 4.0 * rng.f()).collect();
            let dh = g.up(&bytes_f32(&hres), &mut keep);
            let (dyf, basef) = if with_conv { (ddy + (2 * groups * 4) as u64, dbase + (2 * h * 2) as u64) } else { (0u64, 0u64) };
            unsafe {
                g.k4.launch("g4df_res_rms", lp([8, 1, 1], 256, (h * 4) as u32), g.st, &mut kargs![dh, dx, dyf, ldi, basef, dw, dout, hi, gi, eps])
                    .unwrap();
            }
            let (hn, xn) = (f32s(&g.down(dh, 8 * h * 4)), f32s(&g.down(dout, 8 * h * 4)));
            let mut worst = 0f64;
            for t in 0..8 {
                let row: Vec<f64> = (0..h)
                    .map(|c| hres[t * h + c] as f64 + if with_conv { conv_ref(t, c, 2 * groups, 2 * h) } else { x[t * h + c] as f64 })
                    .collect();
                let r = 1.0 / (row.iter().map(|v| v * v).sum::<f64>() / h as f64 + 1e-6).sqrt();
                for c in 0..h {
                    worst = worst.max((hn[t * h + c] as f64 - row[c]).abs());
                    worst = worst.max((xn[t * h + c] as f64 - row[c] * r * bf16_to_f32(w[c]) as f64).abs());
                }
            }
            eprintln!("g4df_res_rms conv={with_conv}: h·xn 최대 오차 {worst:.2e}");
            assert!(worst < 1e-4);
        }
        for act in [0i32, 1] {
            let gt: Vec<f32> = (0..8 * i_).map(|_| 4.0 * rng.f()).collect();
            let ut: Vec<f32> = (0..8 * i_).map(|_| rng.f()).collect();
            let (dg, du) = (g.up(&bytes_f32(&gt), &mut keep), g.up(&bytes_f32(&ut), &mut keep));
            let n = (8 * i_) as i32;
            unsafe { g.k4.launch("g4df_act", lp([(8 * i_).div_ceil(256), 1, 1], 256, 0), g.st, &mut kargs![dg, du, n, act]).unwrap() };
            let got = f32s(&g.down(dg, 8 * i_ * 4));
            let a = if act == 1 { Gemma4DFlashAct::GeluTanh } else { Gemma4DFlashAct::SiLU };
            let worst = (0..8 * i_)
                .map(|j| (got[j] as f64 - act_ref(a, gt[j]) as f64 * ut[j] as f64).abs())
                .fold(0f64, f64::max);
            eprintln!("g4df_act act={act}: 최대 오차 {worst:.2e}");
            assert!(worst < 1e-5);
        }
        // tap: [nt][tm][H] → [rows][nt·H], 6탭·행 오프셋 2
        let (tm, nt) = (11usize, 6usize);
        let taps: Vec<f32> = (0..nt * tm * h).map(|_| rng.f()).collect();
        let dt = g.up(&bytes_f32(&taps), &mut keep);
        let dto = g.up(&vec![0u8; 8 * nt * h * 4], &mut keep);
        let (tmi, nti, dt2) = (tm as i32, nt as i32, dt + (2 * h * 4) as u64);
        unsafe { g.k4.launch("g4df_tap", lp([(nt * h).div_ceil(256), 8, 1], 256, 0), g.st, &mut kargs![dt2, tmi, dto, hi, nti]).unwrap() };
        let got = f32s(&g.down(dto, 8 * nt * h * 4));
        for j in 0..8 * nt * h {
            let (r, c) = (j / (nt * h), j % (nt * h));
            assert_eq!(got[j], taps[((c / h) * tm + 2 + r) * h + c % h], "g4df_tap 위치 {j}");
        }
        eprintln!("g4df_tap 6탭: 비트 동일");
    }
}
