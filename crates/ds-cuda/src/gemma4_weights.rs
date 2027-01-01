//! Gemma 4 확정 3종(`26B-A4B MoE` / `12B Dense` / `31B Dense`) FITQ 1.0 GPU 가중치 로더와 Dense FITQ 2.0 자동 분기.
//!
//! FITQ 2.0은 `gemma4_fitq2.rs`에서 공용 샤드 아레나와 호스트 mmap을 연결한다.
//! FITQ 1.0은 `qwen4_weights.rs`의 FITQ 1.0 슬랩 적재 패턴을 그대로 재사용한다:
//! - 상주 파트들의 파일 구간을 [`merge_spans`]로 소수의 연속 슬랩으로 합치고,
//!   슬랩마다 `cuMemAlloc` 1회 + 순차 H2D(핀드 스테이징 2중 버퍼)로 적재한다.
//! - 텐서별 디바이스 주소는 `슬랩 기준주소 + (파일 오프셋 − 슬랩 시작)`이다.
//! - `embed_tokens`는 `int8row` 호스트 테이블로 파일 오프셋만 보관한다(VRAM 0).
//! - `lm_head`는 `plain8(rot_out=1)`, 층별 4-norm + `q_norm`/`k_norm` + `layer_scalar`는
//!   `BF16`, 어텐션/MLP는 FITQ 1.0 선형(`packed`/`plain8`)이다.
//! - Global 층(`attention_k_eq_v=true`)에는 `v_proj`가 없다.
//! - `26B-A4B` MoE 전문가(`experts.{e}.gate_up`/`.down`, 128E)는 `Vec<FitqMatDesc>`로
//!   배치 인덱싱 가능하게 구성한다.
//!
//! [`Gemma4WeightPlan::from_fitq_file`]은 GPU 없이 헤더만으로 전체 텐서 해석·형상 검증·
//! 슬랩 배치(64B 텐서 / 256B 슬랩 정렬, 비겹침)를 수행하는 순수 계획 단계다.
//! [`Gemma4GpuWeights::load_from_fitq`]는 이 계획을 실제 CUDA 컨텍스트에 업로드한다.

use std::collections::BTreeMap;
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};
use std::time::Instant;

use serde_json::Value;

use crate::driver::{CudaDriver, DeviceBuf, CU_STREAM_NON_BLOCKING};
use crate::gemma4_layout::Gemma4GpuConfig;
use ds_core::fitq2_pack::Fitq2Pack;
use std::sync::Arc;

#[path = "gemma4_fitq2.rs"]
mod v2;
use crate::qwen4_fitq_ref::{FitqFileRef, FitqTier};
use crate::qwen4_weights::merge_spans;

/// 슬랩 할당 정렬(bytes).
pub const GEMMA4_SLAB_ALIGN: u64 = 256;
/// 텐서 파트 디바이스 주소 정렬(bytes).
pub const GEMMA4_PART_ALIGN: u64 = 64;
/// 가상 디바이스 주소 기준(0은 "없음" 센티널이므로 유효 주소는 256부터 시작).
const GEMMA4_VIRTUAL_BASE: u64 = GEMMA4_SLAB_ALIGN;
/// 이 간격 이하로 떨어진 상주 파트는 같은 슬랩으로 합친다.
const SPAN_MERGE_GAP: u64 = 4096;
/// 호스트→디바이스 스테이징 청크 크기.
const STAGING_CHUNK: usize = 128 << 20;

const TEXT_PREFIX: &str = "model.language_model.";
const LAYER_PREFIX: &str = "model.language_model.layers.";
const EMBED_NAME: &str = "model.language_model.embed_tokens.weight";
const LM_HEAD_NAME: &str = "lm_head.weight";

// ───────────────────────────── 서술자 ─────────────────────────────

/// Gemma 4 선형 가중치 저장 방식.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Gemma4LinearKind {
    /// FITQ 1.0 `packed`(t2..t6 코덱).
    Packed(FitqTier),
    /// FITQ 2.0 공용 코드 ID(0..14 packed, 15 plain8). 행 스케일은 f32.
    Fitq2(u32),
    /// FITQ 1.0 `plain8`(u8 + fp16 행 스케일).
    Plain8,
    /// FITQ 1.0 `exact` BF16 원본(`parts.data`, 행 스케일/회전 없음).
    ExactBf16,
}

/// Gemma 4 선형 1건의 디바이스 바인딩(계획 단계에서는 가상 디바이스 오프셋).
///
/// 주소 0은 "없음"이다(회전 없음 또는 부호 없음).
#[derive(Debug, Clone, PartialEq)]
pub struct FitqMatDesc {
    pub name: String,
    pub kind: Gemma4LinearKind,
    pub n: usize,
    pub k: usize,
    /// packed: 타일 스트림(u32), plain8: `u8` 행렬.
    pub data: u64,
    /// FITQ1 fp16 / FITQ2 fp32 `[N]` 행 스케일.
    pub s_row: u64,
    /// `rot_out > 1`일 때 `[N]` 부호 비트(LSB-first u32), 아니면 0.
    pub out_signs: u64,
    /// `rot_in > 1`일 때 `[K]` 부호 비트, 아니면 0.
    pub sign_in: u64,
    pub unit: f32,
    pub rot_in: usize,
    pub rot_out: usize,
}

impl FitqMatDesc {
    fn remap(&mut self, f: &impl Fn(u64) -> Result<u64, String>) -> Result<(), String> {
        self.data = f(self.data)?;
        self.s_row = f(self.s_row)?;
        self.out_signs = f(self.out_signs)?;
        self.sign_in = f(self.sign_in)?;
        Ok(())
    }

    fn verify_pointers(&self) -> Result<(), String> {
        let check = |name: &str, p: u64, required: bool| -> Result<(), String> {
            if p == 0 {
                if required {
                    return Err(format!("{}: {name} 주소가 0이다", self.name));
                }
            } else if p % GEMMA4_PART_ALIGN != 0 {
                return Err(format!(
                    "{}: {name} 주소 {p}가 {GEMMA4_PART_ALIGN}B 정렬이 아니다",
                    self.name
                ));
            }
            Ok(())
        };
        check("data", self.data, true)?;
        let required_s_row = !matches!(self.kind, Gemma4LinearKind::ExactBf16);
        check("s_row", self.s_row, required_s_row)?;
        check("out_signs", self.out_signs, self.rot_out > 1)?;
        check("sign_in", self.sign_in, self.rot_in > 1)?;
        Ok(())
    }
}

/// FITQ 1.0 `exact` 텐서 dtype.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Gemma4ExactDtype {
    Bf16,
    F32,
    F16,
    I64,
}

impl Gemma4ExactDtype {
    fn parse(s: &str) -> Result<Self, String> {
        match s {
            "BF16" => Ok(Self::Bf16),
            "F32" => Ok(Self::F32),
            "F16" => Ok(Self::F16),
            "I64" => Ok(Self::I64),
            other => Err(format!("지원하지 않는 exact dtype {other:?}")),
        }
    }

    pub fn bytes_per_elem(self) -> usize {
        match self {
            Self::Bf16 | Self::F16 => 2,
            Self::F32 => 4,
            Self::I64 => 8,
        }
    }
}

/// FITQ 1.0 `exact` 텐서(BF16 norm 등).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Gemma4ExactDesc {
    pub name: String,
    pub dtype: Gemma4ExactDtype,
    pub shape: Vec<usize>,
    pub ptr: u64,
}

impl Gemma4ExactDesc {
    pub fn numel(&self) -> usize {
        self.shape.iter().product()
    }

    fn remap(&mut self, f: &impl Fn(u64) -> Result<u64, String>) -> Result<(), String> {
        self.ptr = f(self.ptr)?;
        Ok(())
    }

    fn verify_pointers(&self) -> Result<(), String> {
        if self.ptr == 0 {
            return Err(format!("{}: exact 주소가 0이다", self.name));
        }
        if self.ptr % GEMMA4_PART_ALIGN != 0 {
            return Err(format!(
                "{}: 주소 {}가 {GEMMA4_PART_ALIGN}B 정렬이 아니다",
                self.name, self.ptr
            ));
        }
        Ok(())
    }
}

/// FITQ 1.0 `signs` 텐서(회전 부호 비트).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Gemma4SignsDesc {
    pub name: String,
    pub n: usize,
    pub bits: u64,
}

impl Gemma4SignsDesc {
    fn remap(&mut self, f: &impl Fn(u64) -> Result<u64, String>) -> Result<(), String> {
        self.bits = f(self.bits)?;
        Ok(())
    }

    fn verify_pointers(&self) -> Result<(), String> {
        if self.bits == 0 {
            return Err(format!("{}: signs 주소가 0이다", self.name));
        }
        if self.bits % GEMMA4_PART_ALIGN != 0 {
            return Err(format!(
                "{}: signs 주소 {}가 {GEMMA4_PART_ALIGN}B 정렬이 아니다",
                self.name, self.bits
            ));
        }
        Ok(())
    }
}

/// 호스트 상주 `embed_tokens`(`int8row`) 테이블의 절대 파일 오프셋.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Gemma4EmbedTable {
    pub name: String,
    pub rows: usize,
    pub cols: usize,
    /// fp16 행 스케일 `[rows]` 절대 파일 오프셋.
    pub scale_abs: u64,
    /// int8 행렬 `[rows, cols]` 절대 파일 오프셋.
    pub u8_abs: u64,
}

/// 어텐션 층 가중치. Global + `attention_k_eq_v` 층은 `v_proj=None`.
#[derive(Debug, Clone, PartialEq)]
pub struct Gemma4AttentionGpu {
    pub q_proj: FitqMatDesc,
    pub k_proj: FitqMatDesc,
    pub v_proj: Option<FitqMatDesc>,
    pub o_proj: FitqMatDesc,
    pub q_norm: Gemma4ExactDesc,
    pub k_norm: Gemma4ExactDesc,
}

/// 조밀 GeGLU MLP.
#[derive(Debug, Clone, PartialEq)]
pub struct Gemma4MlpGpu {
    pub gate_proj: FitqMatDesc,
    pub up_proj: FitqMatDesc,
    pub down_proj: FitqMatDesc,
}

/// 26B-A4B 라우터.
#[derive(Debug, Clone, PartialEq)]
pub struct Gemma4RouterGpu {
    pub proj: FitqMatDesc,
    pub scale: Gemma4ExactDesc,
    pub per_expert_scale: Gemma4ExactDesc,
}

/// 26B-A4B 병렬 MoE 블록.
///
/// 전문가는 `Vec<FitqMatDesc>`로 배치 인덱싱 가능하게 유지한다.
#[derive(Debug, Clone, PartialEq)]
pub struct Gemma4MoeGpu {
    pub pre_feedforward_layernorm_2: Gemma4ExactDesc,
    pub post_feedforward_layernorm_1: Gemma4ExactDesc,
    pub post_feedforward_layernorm_2: Gemma4ExactDesc,
    pub router: Gemma4RouterGpu,
    pub experts_gate_up: Vec<FitqMatDesc>,
    pub experts_down: Vec<FitqMatDesc>,
}

/// Gemma 4 층 1개.
///
/// 계획 단계([`Gemma4WeightPlan`])에서는 주소가 가상 디바이스 오프셋이고,
/// GPU 적재 후([`Gemma4GpuWeights`])에는 실제 디바이스 주소다.
#[derive(Debug, Clone, PartialEq)]
pub struct Gemma4LayerGpu {
    pub index: usize,
    pub input_layernorm: Gemma4ExactDesc,
    pub post_attention_layernorm: Gemma4ExactDesc,
    pub pre_feedforward_layernorm: Gemma4ExactDesc,
    pub post_feedforward_layernorm: Gemma4ExactDesc,
    pub layer_scalar: Gemma4ExactDesc,
    pub attention: Gemma4AttentionGpu,
    pub mlp: Gemma4MlpGpu,
    pub moe: Option<Gemma4MoeGpu>,
}

impl Gemma4LayerGpu {
    fn remap(&mut self, f: &impl Fn(u64) -> Result<u64, String>) -> Result<(), String> {
        self.input_layernorm.remap(f)?;
        self.post_attention_layernorm.remap(f)?;
        self.pre_feedforward_layernorm.remap(f)?;
        self.post_feedforward_layernorm.remap(f)?;
        self.layer_scalar.remap(f)?;
        self.attention.q_proj.remap(f)?;
        self.attention.k_proj.remap(f)?;
        if let Some(v) = &mut self.attention.v_proj {
            v.remap(f)?;
        }
        self.attention.o_proj.remap(f)?;
        self.attention.q_norm.remap(f)?;
        self.attention.k_norm.remap(f)?;
        self.mlp.gate_proj.remap(f)?;
        self.mlp.up_proj.remap(f)?;
        self.mlp.down_proj.remap(f)?;
        if let Some(m) = &mut self.moe {
            m.pre_feedforward_layernorm_2.remap(f)?;
            m.post_feedforward_layernorm_1.remap(f)?;
            m.post_feedforward_layernorm_2.remap(f)?;
            m.router.proj.remap(f)?;
            m.router.scale.remap(f)?;
            m.router.per_expert_scale.remap(f)?;
            for e in &mut m.experts_gate_up {
                e.remap(f)?;
            }
            for e in &mut m.experts_down {
                e.remap(f)?;
            }
        }
        Ok(())
    }

    fn verify(&self, experts: &mut usize) -> Result<(), String> {
        self.input_layernorm.verify_pointers()?;
        self.post_attention_layernorm.verify_pointers()?;
        self.pre_feedforward_layernorm.verify_pointers()?;
        self.post_feedforward_layernorm.verify_pointers()?;
        self.layer_scalar.verify_pointers()?;
        self.attention.q_proj.verify_pointers()?;
        self.attention.k_proj.verify_pointers()?;
        if let Some(v) = &self.attention.v_proj {
            v.verify_pointers()?;
        }
        self.attention.o_proj.verify_pointers()?;
        self.attention.q_norm.verify_pointers()?;
        self.attention.k_norm.verify_pointers()?;
        self.mlp.gate_proj.verify_pointers()?;
        self.mlp.up_proj.verify_pointers()?;
        self.mlp.down_proj.verify_pointers()?;
        if let Some(m) = &self.moe {
            m.pre_feedforward_layernorm_2.verify_pointers()?;
            m.post_feedforward_layernorm_1.verify_pointers()?;
            m.post_feedforward_layernorm_2.verify_pointers()?;
            m.router.proj.verify_pointers()?;
            m.router.scale.verify_pointers()?;
            m.router.per_expert_scale.verify_pointers()?;
            if m.experts_gate_up.len() != m.experts_down.len() {
                return Err(format!(
                    "layer {}: experts_gate_up {} != experts_down {}",
                    self.index,
                    m.experts_gate_up.len(),
                    m.experts_down.len()
                ));
            }
            for e in &m.experts_gate_up {
                e.verify_pointers()?;
            }
            for e in &m.experts_down {
                e.verify_pointers()?;
            }
            *experts += m.experts_gate_up.len();
        }
        Ok(())
    }
}

/// 슬랩 1개 배치 계획. `device_offset`은 256부터 시작하는 가상 아레나 오프셋이다.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Gemma4SlabPlan {
    pub file_start: u64,
    pub file_end: u64,
    /// 가상 디바이스 기준 오프셋(256B 정렬).
    pub device_offset: u64,
    /// 할당 바이트(256B 정렬, `file_end-file_start` 이상).
    pub alloc_bytes: u64,
}

/// GPU 없이 `.fitq` 헤더와 설정으로 만드는 가중치 배치 계획.
#[derive(Debug, Clone, PartialEq)]
pub struct Gemma4WeightPlan {
    pub slabs: Vec<Gemma4SlabPlan>,
    pub total_slab_bytes: u64,
    /// 모든 상주 파트의 실제 바이트 합(슬랩 패딩/갭 제외).
    pub resident_part_bytes: u64,
    pub embed_tokens: Gemma4EmbedTable,
    pub lm_head: FitqMatDesc,
    pub final_norm: Gemma4ExactDesc,
    pub layers: Vec<Gemma4LayerGpu>,
    pub signs: BTreeMap<String, Gemma4SignsDesc>,
}

/// 로딩 실측 통계.
#[derive(Debug, Clone, Default)]
pub struct Gemma4LoadStats {
    pub slab_count: usize,
    pub total_slab_bytes: u64,
    pub resident_part_bytes: u64,
    pub layer_count: usize,
    pub expert_count: usize,
    pub signs_count: usize,
    pub host_tables: usize,
    pub seconds: f64,
}

/// GPU에 적재된 Gemma 4 가중치 묶음. `_slabs` 소유권 = 디바이스 슬랩(드롭 시 VRAM 반납).
pub struct Gemma4GpuWeights<'d> {
    pub fitq_path: PathBuf,
    _slabs: Vec<DeviceBuf<'d>>,
    _arena: Option<crate::fitq2_weights::Fitq2GpuArena<'d>>,
    pub(super) mapped_embed: Option<(Arc<Fitq2Pack>, usize)>,
    pub embed_tokens: Gemma4EmbedTable,
    pub lm_head: FitqMatDesc,
    pub final_norm: Gemma4ExactDesc,
    pub layers: Vec<Gemma4LayerGpu>,
    pub signs: BTreeMap<String, Gemma4SignsDesc>,
    pub stats: Gemma4LoadStats,
}

/// 단위 테스트용 빈 가중치 묶음(층 없음 — 작업 공간 계산 검증 전용).
#[cfg(test)]
pub(crate) fn test_empty_weights() -> Gemma4GpuWeights<'static> {
    Gemma4GpuWeights {
        fitq_path: PathBuf::new(),
        _slabs: Vec::new(),
        _arena: None,
        mapped_embed: None,
        embed_tokens: Gemma4EmbedTable {
            name: String::new(),
            rows: 0,
            cols: 0,
            scale_abs: 0,
            u8_abs: 0,
        },
        lm_head: FitqMatDesc {
            name: String::new(),
            kind: Gemma4LinearKind::Plain8,
            n: 0,
            k: 0,
            data: 0,
            s_row: 0,
            out_signs: 0,
            sign_in: 0,
            unit: 0.0,
            rot_in: 1,
            rot_out: 1,
        },
        final_norm: Gemma4ExactDesc {
            name: String::new(),
            dtype: Gemma4ExactDtype::F32,
            shape: Vec::new(),
            ptr: 0,
        },
        layers: Vec::new(),
        signs: BTreeMap::new(),
        stats: Gemma4LoadStats::default(),
    }
}

// ───────────────────────────── 헤더 파싱 ─────────────────────────────

fn invalid(msg: impl Into<String>) -> String {
    format!("gemma4 weights: {}", msg.into())
}

fn rec_str<'a>(rec: &'a Value, key: &str) -> Option<&'a str> {
    rec.get(key).and_then(Value::as_str)
}

fn rec_usize(rec: &Value, key: &str) -> Result<usize, String> {
    rec.get(key)
        .and_then(Value::as_u64)
        .map(|v| v as usize)
        .ok_or_else(|| format!("키 {key:?}가 정수가 아니다"))
}

fn rec_shape(rec: &Value) -> Result<Vec<usize>, String> {
    rec.get("shape")
        .and_then(Value::as_array)
        .ok_or_else(|| "shape가 배열이 아니다".to_string())?
        .iter()
        .map(|v| {
            v.as_u64()
                .map(|x| x as usize)
                .ok_or_else(|| "shape 원소 오류".to_string())
        })
        .collect()
}

fn part_range(rec: &Value, part: &str) -> Option<(u64, u64)> {
    let a = rec.get("parts")?.get(part)?.as_array()?;
    Some((a.first()?.as_u64()?, a.get(1)?.as_u64()?))
}

fn part_abs(
    fq: &FitqFileRef,
    name: &str,
    rec: &Value,
    part: &str,
) -> Result<(u64, u64), String> {
    let (off, len) = part_range(rec, part)
        .ok_or_else(|| format!("{name}.{part}: 파트가 없다"))?;
    if len == 0 {
        return Err(format!("{name}.{part}: 길이 0"));
    }
    Ok((fq.payload_base() + off, len))
}

fn record_part(
    fq: &FitqFileRef,
    ranges: &mut Vec<(u64, u64)>,
    name: &str,
    rec: &Value,
    part: &str,
) -> Result<(u64, u64), String> {
    let (abs, len) = part_abs(fq, name, rec, part)?;
    if abs % GEMMA4_PART_ALIGN != 0 {
        return Err(format!(
            "{name}.{part}: 파일 오프셋 {abs}가 {GEMMA4_PART_ALIGN}B 정렬이 아니다"
        ));
    }
    ranges.push((abs, abs + len));
    Ok((abs, len))
}

fn expect_len(name: &str, part: &str, actual: u64, expected: usize) -> Result<(), String> {
    if actual as usize != expected {
        return Err(format!(
            "{name}.{part}: 길이 {actual} != 기대 {expected}"
        ));
    }
    Ok(())
}

fn header_tensor<'a>(fq: &'a FitqFileRef, name: &str) -> Result<&'a Value, String> {
    fq.tensor(name)
        .map_err(|_| format!("{name}: 텐서 누락 ({})", "헤더에 없음"))
}

fn check_shape(name: &str, actual: &[usize], expected: &[usize]) -> Result<(), String> {
    if actual != expected {
        return Err(format!(
            "{name}: shape {actual:?} != 기대 {expected:?}"
        ));
    }
    Ok(())
}

fn validate_header(fq: &FitqFileRef) -> Result<(), String> {
    let header = fq.header();
    let format = header.get("format").and_then(Value::as_str);
    if format != Some("FITQ") {
        return Err(invalid(format!(
            "헤더 format 불일치: {format:?} (기대 \"FITQ\")"
        )));
    }
    let version = header.get("version").and_then(Value::as_u64);
    if version != Some(1) {
        return Err(invalid(format!(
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
            return Err(invalid(format!(
                "meta.model.model_type {mt:?}가 gemma4 계열이 아니다"
            )));
        }
    }
    Ok(())
}

fn parse_embed(
    fq: &FitqFileRef,
    cfg: &Gemma4GpuConfig,
) -> Result<Gemma4EmbedTable, String> {
    let rec = header_tensor(fq, EMBED_NAME)?;
    let expected_shape = [cfg.vocab_size, cfg.hidden_size];
    check_shape(EMBED_NAME, &rec_shape(rec)?, &expected_shape)?;
    let kind = rec_str(rec, "kind")
        .ok_or_else(|| format!("{EMBED_NAME}: kind 누락"))?;
    if kind != "int8row" {
        return Err(format!(
            "{EMBED_NAME}: kind {kind:?} != 기대 \"int8row\""
        ));
    }
    let (scale_abs, scale_len) = part_abs(fq, EMBED_NAME, rec, "scale")?;
    let (u8_abs, u8_len) = part_abs(fq, EMBED_NAME, rec, "u8")?;
    expect_len(EMBED_NAME, "scale", scale_len, cfg.vocab_size * 2)?;
    expect_len(
        EMBED_NAME,
        "u8",
        u8_len,
        cfg.vocab_size * cfg.hidden_size,
    )?;
    Ok(Gemma4EmbedTable {
        name: EMBED_NAME.to_string(),
        rows: cfg.vocab_size,
        cols: cfg.hidden_size,
        scale_abs,
        u8_abs,
    })
}

fn ensure_signs<'a>(
    fq: &FitqFileRef,
    ranges: &mut Vec<(u64, u64)>,
    signs: &'a mut BTreeMap<String, Gemma4SignsDesc>,
    name: &str,
    expected_n: usize,
) -> Result<u64, String> {
    if let Some(existing) = signs.get(name) {
        if existing.n != expected_n {
            return Err(format!(
                "{name}: signs n {} != 기대 {expected_n}",
                existing.n
            ));
        }
        return Ok(existing.bits);
    }
    let rec = header_tensor(fq, name)?;
    let kind = rec_str(rec, "kind")
        .ok_or_else(|| format!("{name}: kind 누락"))?;
    if kind != "signs" {
        return Err(format!("{name}: kind {kind:?} != 기대 \"signs\""));
    }
    let n = rec_usize(rec, "n").map_err(|e| format!("{name}: {e}"))?;
    if n != expected_n {
        return Err(format!("{name}: signs n {n} != 기대 {expected_n}"));
    }
    let (bits, len) = record_part(fq, ranges, name, rec, "bits")?;
    expect_len(name, "bits", len, (n + 31) / 32 * 4)?;
    signs.insert(
        name.to_string(),
        Gemma4SignsDesc {
            name: name.to_string(),
            n,
            bits,
        },
    );
    Ok(bits)
}

fn parse_linear(
    fq: &FitqFileRef,
    ranges: &mut Vec<(u64, u64)>,
    signs: &mut BTreeMap<String, Gemma4SignsDesc>,
    name: &str,
    expected_shape: &[usize],
) -> Result<FitqMatDesc, String> {
    let rec = header_tensor(fq, name)?;
    let shape = rec_shape(rec)?;
    check_shape(name, &shape, expected_shape)?;
    if shape.len() != 2 {
        return Err(format!("{name}: 2차원이 아니다"));
    }
    let (n, k) = (shape[0], shape[1]);
    let kind = rec_str(rec, "kind").ok_or_else(|| format!("{name}: kind 누락"))?;
    let parse_rot = |key: &str| -> Result<usize, String> {
        match rec.get(key) {
            Some(v) => v
                .as_u64()
                .map(|x| x as usize)
                .ok_or_else(|| format!("{name}: {key}가 정수가 아니다")),
            None if kind == "exact" => Ok(1),
            None => Err(format!("{name}: {key} 누락")),
        }
    };
    let rot_in = parse_rot("rot_in")?;
    let rot_out = parse_rot("rot_out")?;

    let (kind_v, data, s_row, unit) = match kind {
        "packed" => {
            let code = rec_str(rec, "code")
                .ok_or_else(|| format!("{name}: code 누락"))?;
            let tier = FitqTier::from_code(code)
                .ok_or_else(|| format!("{name}: 알 수 없는 코덱 {code:?}"))?;
            let unit = rec
                .get("unit")
                .and_then(Value::as_f64)
                .ok_or_else(|| format!("{name}: unit 누락"))? as f32;
            let (data, _) = record_part(fq, ranges, name, rec, "streams")?;
            let (s_row, s_len) = record_part(fq, ranges, name, rec, "s_row")?;
            expect_len(name, "s_row", s_len, n * 2)?;
            (Gemma4LinearKind::Packed(tier), data, s_row, unit)
        }
        "plain8" => {
            let (data, d_len) = record_part(fq, ranges, name, rec, "u8")?;
            expect_len(name, "u8", d_len, n * k)?;
            let (s_row, s_len) = record_part(fq, ranges, name, rec, "s_row")?;
            expect_len(name, "s_row", s_len, n * 2)?;
            (Gemma4LinearKind::Plain8, data, s_row, 1.0)
        }
        "exact" => {
            let dtype_str =
                rec_str(rec, "dtype").ok_or_else(|| format!("{name}: dtype 누락"))?;
            if dtype_str != "BF16" {
                return Err(format!(
                    "{name}: exact 선형 dtype {dtype_str:?} != 기대 \"BF16\""
                ));
            }
            if rot_in != 1 || rot_out != 1 {
                return Err(format!(
                    "{name}: exact BF16 선형은 rot_in/rot_out이 1이어야 한다 ({rot_in}/{rot_out})"
                ));
            }
            let (data, d_len) = record_part(fq, ranges, name, rec, "data")?;
            let expected = n
                .checked_mul(k)
                .and_then(|v| v.checked_mul(2))
                .ok_or_else(|| format!("{name}: exact BF16 바이트 오버플로"))?;
            expect_len(name, "data", d_len, expected)?;
            (Gemma4LinearKind::ExactBf16, data, 0, 1.0)
        }
        other => {
            return Err(format!(
                "{name}: 선형 kind {other:?}가 packed/plain8/exact가 아니다"
            ));
        }
    };

    let out_signs = if rot_out > 1 {
        let (p, len) = record_part(fq, ranges, name, rec, "out_signs")?;
        expect_len(name, "out_signs", len, (n + 31) / 32 * 4)?;
        p
    } else {
        0
    };
    let sign_in = if rot_in > 1 {
        let sname = rec_str(rec, "sign_in")
            .ok_or_else(|| format!("{name}: sign_in 누락"))?;
        ensure_signs(fq, ranges, signs, sname, k)?
    } else {
        0
    };

    Ok(FitqMatDesc {
        name: name.to_string(),
        kind: kind_v,
        n,
        k,
        data,
        s_row,
        out_signs,
        sign_in,
        unit,
        rot_in,
        rot_out,
    })
}

fn parse_lm_head(
    fq: &FitqFileRef,
    ranges: &mut Vec<(u64, u64)>,
    signs: &mut BTreeMap<String, Gemma4SignsDesc>,
    cfg: &Gemma4GpuConfig,
) -> Result<FitqMatDesc, String> {
    let rec = header_tensor(fq, LM_HEAD_NAME)?;
    let expected_shape = [cfg.vocab_size, cfg.hidden_size];
    check_shape(LM_HEAD_NAME, &rec_shape(rec)?, &expected_shape)?;
    let kind = rec_str(rec, "kind").ok_or_else(|| format!("{LM_HEAD_NAME}: kind 누락"))?;
    if kind != "plain8" {
        return Err(format!(
            "{LM_HEAD_NAME}: kind {kind:?} != 기대 \"plain8\""
        ));
    }
    let rot_out = rec_usize(rec, "rot_out").map_err(|e| format!("{LM_HEAD_NAME}: {e}"))?;
    if rot_out != 1 {
        return Err(format!(
            "{LM_HEAD_NAME}: rot_out {rot_out} != 1 (plain8 스트리밍 계약)"
        ));
    }
    let desc = parse_linear(fq, ranges, signs, LM_HEAD_NAME, &expected_shape)?;
    if !matches!(desc.kind, Gemma4LinearKind::Plain8) {
        return Err(format!("{LM_HEAD_NAME}: plain8이 아니다"));
    }
    Ok(desc)
}

fn parse_linear_named(
    fq: &FitqFileRef,
    ranges: &mut Vec<(u64, u64)>,
    signs: &mut BTreeMap<String, Gemma4SignsDesc>,
    name: &str,
    shape: &[usize],
) -> Result<FitqMatDesc, String> {
    parse_linear(fq, ranges, signs, name, shape)
}

fn parse_exact_bf16(
    fq: &FitqFileRef,
    ranges: &mut Vec<(u64, u64)>,
    name: &str,
    expected_shape: &[usize],
) -> Result<Gemma4ExactDesc, String> {
    let rec = header_tensor(fq, name)?;
    let shape = rec_shape(rec)?;
    check_shape(name, &shape, expected_shape)?;
    let kind = rec_str(rec, "kind").ok_or_else(|| format!("{name}: kind 누락"))?;
    if kind != "exact" {
        return Err(format!("{name}: kind {kind:?} != 기대 \"exact\""));
    }
    let dtype_str = rec_str(rec, "dtype").ok_or_else(|| format!("{name}: dtype 누락"))?;
    let dtype = Gemma4ExactDtype::parse(dtype_str).map_err(|e| format!("{name}: {e}"))?;
    if dtype != Gemma4ExactDtype::Bf16 {
        return Err(format!(
            "{name}: dtype {dtype_str:?} != 기대 \"BF16\""
        ));
    }
    let numel: usize = shape
        .iter()
        .try_fold(1usize, |acc, &d| acc.checked_mul(d))
        .ok_or_else(|| format!("{name}: shape 곱 오버플로"))?;
    let (ptr, len) = record_part(fq, ranges, name, rec, "data")?;
    expect_len(name, "data", len, numel * dtype.bytes_per_elem())?;
    Ok(Gemma4ExactDesc {
        name: name.to_string(),
        dtype,
        shape,
        ptr,
    })
}

fn validate_supported_config(cfg: &Gemma4GpuConfig) -> Result<(), String> {
    if cfg.hidden_size == 0 || cfg.num_layers == 0 || cfg.vocab_size == 0 {
        return Err(invalid("hidden_size/num_layers/vocab_size는 0이 아니어야 한다"));
    }
    if cfg.layer_is_global.len() != cfg.num_layers {
        return Err(invalid("layer_is_global 길이가 num_layers와 다르다"));
    }
    if cfg.num_kv_shared_layers != 0 {
        return Err(invalid(format!(
            "KV Sharing(num_kv_shared_layers={})은 확정 3종(26B-A4B/12B/31B) 범위 밖이다",
            cfg.num_kv_shared_layers
        )));
    }
    if cfg.n_heads == 0 || cfg.n_kv_swa == 0 || cfg.n_kv_global == 0 {
        return Err(invalid("attention head 수는 0보다 커야 한다"));
    }
    if cfg.dense_inter == 0 {
        return Err(invalid("dense_inter=0"));
    }
    if cfg.is_moe {
        if cfg.num_experts == 0 || cfg.top_k == 0 || cfg.moe_inter == 0 {
            return Err(invalid("MoE 설정 오류(num_experts/top_k/moe_inter)"));
        }
        if cfg.top_k > cfg.num_experts {
            return Err(invalid("top_k > num_experts"));
        }
    }
    Ok(())
}

fn resolve_ptr(slabs: &[Gemma4SlabPlan], off: u64) -> Result<u64, String> {
    if off == 0 {
        return Ok(0);
    }
    let i = slabs.partition_point(|s| s.file_start <= off);
    if i == 0 {
        return Err(format!("파일 오프셋 {off}가 어떤 슬랩에도 속하지 않는다"));
    }
    let s = &slabs[i - 1];
    if off >= s.file_end {
        return Err(format!(
            "파일 오프셋 {off}가 슬랩 [{}, {}) 범위 밖이다",
            s.file_start, s.file_end
        ));
    }
    Ok(s.device_offset + (off - s.file_start))
}

impl Gemma4WeightPlan {
    /// 모델 디렉터리 또는 단일 `.fitq` 파일과 형상 설정에서 전체 가중치 배치 계획을 만든다(GPU 불필요).
    pub fn from_fitq_file(
        path: impl AsRef<Path>,
        cfg: &Gemma4GpuConfig,
    ) -> Result<Self, String> {
        validate_supported_config(cfg)?;
        let path = path.as_ref();
        if path.is_dir() {
            if path.join("fitq_manifest.json").is_file() {
                return v2::plan(&Fitq2Pack::open(path).map_err(|e| e.to_string())?, cfg);
            }
            return Self::from_fitq_file(path.join("model.fitq"), cfg);
        }
        let fq = FitqFileRef::open(path)?;
        validate_header(&fq)?;

        let mut ranges: Vec<(u64, u64)> = Vec::new();
        let mut signs: BTreeMap<String, Gemma4SignsDesc> = BTreeMap::new();

        let embed_tokens = parse_embed(&fq, cfg)?;
        let mut final_norm = parse_exact_bf16(
            &fq,
            &mut ranges,
            &format!("{TEXT_PREFIX}norm.weight"),
            &[cfg.hidden_size],
        )?;
        let lm_head = parse_lm_head(&fq, &mut ranges, &mut signs, cfg)?;

        let mut layers = Vec::with_capacity(cfg.num_layers);
        for layer in 0..cfg.num_layers {
            let prefix = format!("{LAYER_PREFIX}{layer}.");
            let is_global = cfg.layer_is_global[layer];
            let head_dim = if is_global {
                cfg.head_dim_global
            } else {
                cfg.head_dim_swa
            };
            let kv_heads = if is_global {
                cfg.n_kv_global
            } else {
                cfg.n_kv_swa
            };
            let q_dim = cfg.n_heads * head_dim;
            let kv_dim = kv_heads * head_dim;

            let input_layernorm = parse_exact_bf16(
                &fq,
                &mut ranges,
                &format!("{prefix}input_layernorm.weight"),
                &[cfg.hidden_size],
            )?;
            let post_attention_layernorm = parse_exact_bf16(
                &fq,
                &mut ranges,
                &format!("{prefix}post_attention_layernorm.weight"),
                &[cfg.hidden_size],
            )?;
            let pre_feedforward_layernorm = parse_exact_bf16(
                &fq,
                &mut ranges,
                &format!("{prefix}pre_feedforward_layernorm.weight"),
                &[cfg.hidden_size],
            )?;
            let post_feedforward_layernorm = parse_exact_bf16(
                &fq,
                &mut ranges,
                &format!("{prefix}post_feedforward_layernorm.weight"),
                &[cfg.hidden_size],
            )?;
            let layer_scalar =
                parse_exact_bf16(&fq, &mut ranges, &format!("{prefix}layer_scalar"), &[1])?;

            let q_proj = parse_linear_named(
                &fq,
                &mut ranges,
                &mut signs,
                &format!("{prefix}self_attn.q_proj.weight"),
                &[q_dim, cfg.hidden_size],
            )?;
            let k_proj = parse_linear_named(
                &fq,
                &mut ranges,
                &mut signs,
                &format!("{prefix}self_attn.k_proj.weight"),
                &[kv_dim, cfg.hidden_size],
            )?;
            let v_proj = if is_global && cfg.attention_k_eq_v {
                None
            } else {
                Some(parse_linear_named(
                    &fq,
                    &mut ranges,
                    &mut signs,
                    &format!("{prefix}self_attn.v_proj.weight"),
                    &[kv_dim, cfg.hidden_size],
                )?)
            };
            let o_proj = parse_linear_named(
                &fq,
                &mut ranges,
                &mut signs,
                &format!("{prefix}self_attn.o_proj.weight"),
                &[cfg.hidden_size, q_dim],
            )?;
            let q_norm = parse_exact_bf16(
                &fq,
                &mut ranges,
                &format!("{prefix}self_attn.q_norm.weight"),
                &[head_dim],
            )?;
            let k_norm = parse_exact_bf16(
                &fq,
                &mut ranges,
                &format!("{prefix}self_attn.k_norm.weight"),
                &[head_dim],
            )?;
            let attention = Gemma4AttentionGpu {
                q_proj,
                k_proj,
                v_proj,
                o_proj,
                q_norm,
                k_norm,
            };

            let mlp = Gemma4MlpGpu {
                gate_proj: parse_linear_named(
                    &fq,
                    &mut ranges,
                    &mut signs,
                    &format!("{prefix}mlp.gate_proj.weight"),
                    &[cfg.dense_inter, cfg.hidden_size],
                )?,
                up_proj: parse_linear_named(
                    &fq,
                    &mut ranges,
                    &mut signs,
                    &format!("{prefix}mlp.up_proj.weight"),
                    &[cfg.dense_inter, cfg.hidden_size],
                )?,
                down_proj: parse_linear_named(
                    &fq,
                    &mut ranges,
                    &mut signs,
                    &format!("{prefix}mlp.down_proj.weight"),
                    &[cfg.hidden_size, cfg.dense_inter],
                )?,
            };

            let moe = if cfg.is_moe {
                let num_experts = cfg.num_experts;
                let moe_inter = cfg.moe_inter;
                let pre_feedforward_layernorm_2 = parse_exact_bf16(
                    &fq,
                    &mut ranges,
                    &format!("{prefix}pre_feedforward_layernorm_2.weight"),
                    &[cfg.hidden_size],
                )?;
                let post_feedforward_layernorm_1 = parse_exact_bf16(
                    &fq,
                    &mut ranges,
                    &format!("{prefix}post_feedforward_layernorm_1.weight"),
                    &[cfg.hidden_size],
                )?;
                let post_feedforward_layernorm_2 = parse_exact_bf16(
                    &fq,
                    &mut ranges,
                    &format!("{prefix}post_feedforward_layernorm_2.weight"),
                    &[cfg.hidden_size],
                )?;
                let router = Gemma4RouterGpu {
                    proj: parse_linear_named(
                        &fq,
                        &mut ranges,
                        &mut signs,
                        &format!("{prefix}router.proj.weight"),
                        &[num_experts, cfg.hidden_size],
                    )?,
                    scale: parse_exact_bf16(
                        &fq,
                        &mut ranges,
                        &format!("{prefix}router.scale"),
                        &[cfg.hidden_size],
                    )?,
                    per_expert_scale: parse_exact_bf16(
                        &fq,
                        &mut ranges,
                        &format!("{prefix}router.per_expert_scale"),
                        &[num_experts],
                    )?,
                };
                let mut experts_gate_up = Vec::with_capacity(num_experts);
                let mut experts_down = Vec::with_capacity(num_experts);
                for e in 0..num_experts {
                    experts_gate_up.push(parse_linear_named(
                        &fq,
                        &mut ranges,
                        &mut signs,
                        &format!("{prefix}experts.{e}.gate_up"),
                        &[2 * moe_inter, cfg.hidden_size],
                    )?);
                    experts_down.push(parse_linear_named(
                        &fq,
                        &mut ranges,
                        &mut signs,
                        &format!("{prefix}experts.{e}.down"),
                        &[cfg.hidden_size, moe_inter],
                    )?);
                }
                Some(Gemma4MoeGpu {
                    pre_feedforward_layernorm_2,
                    post_feedforward_layernorm_1,
                    post_feedforward_layernorm_2,
                    router,
                    experts_gate_up,
                    experts_down,
                })
            } else {
                None
            };

            layers.push(Gemma4LayerGpu {
                index: layer,
                input_layernorm,
                post_attention_layernorm,
                pre_feedforward_layernorm,
                post_feedforward_layernorm,
                layer_scalar,
                attention,
                mlp,
                moe,
            });
        }

        let resident_part_bytes = ranges
            .iter()
            .map(|&(s, e)| e - s)
            .sum::<u64>();
        let spans = merge_spans(ranges, SPAN_MERGE_GAP);
        let mut slabs = Vec::with_capacity(spans.len());
        let mut cursor = GEMMA4_VIRTUAL_BASE;
        let mut total_slab_bytes = 0u64;
        for (file_start, file_end) in spans {
            let len = file_end - file_start;
            let alloc_bytes = len
                .checked_add(GEMMA4_SLAB_ALIGN - 1)
                .map(|v| v & !(GEMMA4_SLAB_ALIGN - 1))
                .ok_or_else(|| invalid("슬랩 할당 크기 오버플로"))?;
            let device_offset = cursor;
            cursor = cursor
                .checked_add(alloc_bytes)
                .ok_or_else(|| invalid("슬랩 아레나 오프셋 오버플로"))?;
            total_slab_bytes = total_slab_bytes
                .checked_add(alloc_bytes)
                .ok_or_else(|| invalid("슬랩 총 바이트 오버플로"))?;
            slabs.push(Gemma4SlabPlan {
                file_start,
                file_end,
                device_offset,
                alloc_bytes,
            });
        }

        // 파일 오프셋 → 가상 디바이스 오프셋으로 모든 서술자 주소를 확정한다.
        let resolve = |off: u64| resolve_ptr(&slabs, off);
        final_norm.remap(&resolve)?;
        let mut lm_head = lm_head;
        lm_head.remap(&resolve)?;
        for layer in &mut layers {
            layer.remap(&resolve)?;
        }
        for desc in signs.values_mut() {
            desc.remap(&resolve)?;
        }

        let plan = Self {
            slabs,
            total_slab_bytes,
            resident_part_bytes,
            embed_tokens,
            lm_head,
            final_norm,
            layers,
            signs,
        };
        plan.verify()?;
        Ok(plan)
    }

    /// 슬랩 정렬·비겹침·서술자 주소 정렬 불변량 검증.
    pub fn verify(&self) -> Result<(), String> {
        if self.slabs.is_empty() {
            return Err(invalid("상주 슬랩이 없다"));
        }
        let mut prev_file_end = 0u64;
        let mut cursor = GEMMA4_VIRTUAL_BASE;
        let mut alloc_sum = 0u64;
        for (i, slab) in self.slabs.iter().enumerate() {
            if slab.file_end <= slab.file_start {
                return Err(invalid(format!("슬랩 {i}: 빈 파일 구간")));
            }
            if slab.file_start % GEMMA4_PART_ALIGN != 0 {
                return Err(invalid(format!(
                    "슬랩 {i}: 파일 시작 {}가 {GEMMA4_PART_ALIGN}B 정렬이 아니다",
                    slab.file_start
                )));
            }
            if slab.device_offset != cursor || slab.device_offset % GEMMA4_SLAB_ALIGN != 0 {
                return Err(invalid(format!(
                    "슬랩 {i}: device_offset {}가 정렬/연속 커서 {}와 다르다",
                    slab.device_offset, cursor
                )));
            }
            if slab.alloc_bytes % GEMMA4_SLAB_ALIGN != 0
                || slab.alloc_bytes < slab.file_end - slab.file_start
            {
                return Err(invalid(format!(
                    "슬랩 {i}: alloc_bytes {}가 256B 정렬 또는 길이 조건 위반",
                    slab.alloc_bytes
                )));
            }
            if i > 0 && slab.file_start < prev_file_end {
                return Err(invalid(format!(
                    "슬랩 {i}: 파일 구간 [{}, {})가 이전 슬랩 끝 {prev_file_end}와 겹친다",
                    slab.file_start, slab.file_end
                )));
            }
            prev_file_end = slab.file_end;
            cursor = slab
                .device_offset
                .checked_add(slab.alloc_bytes)
                .ok_or_else(|| invalid("슬랩 커서 오버플로"))?;
            alloc_sum += slab.alloc_bytes;
        }
        let span = cursor.saturating_sub(GEMMA4_VIRTUAL_BASE);
        if span != self.total_slab_bytes || alloc_sum != self.total_slab_bytes {
            return Err(invalid(format!(
                "total_slab_bytes {}가 슬랩 합 {span}/{alloc_sum}와 다르다",
                self.total_slab_bytes
            )));
        }
        if self.resident_part_bytes > self.total_slab_bytes {
            return Err(invalid("resident_part_bytes > total_slab_bytes"));
        }
        self.final_norm.verify_pointers()?;
        self.lm_head.verify_pointers()?;
        for desc in self.signs.values() {
            desc.verify_pointers()?;
        }
        let mut experts = 0usize;
        for layer in &self.layers {
            layer.verify(&mut experts)?;
        }
        Ok(())
    }

    /// 모든 서술자 주소를 가상 오프셋에서 실제 디바이스 주소로 치환한다.
    fn remap_to_slab_bases(&mut self, slab_bases: &[u64]) -> Result<(), String> {
        if slab_bases.len() != self.slabs.len() {
            return Err(invalid(format!(
                "슬랩 베이스 수 {} != 계획 {}",
                slab_bases.len(),
                self.slabs.len()
            )));
        }
        let slabs = self.slabs.clone();
        let bases = slab_bases.to_vec();
        let remap = |v: u64| -> Result<u64, String> {
            if v == 0 {
                return Ok(0);
            }
            let i = slabs.partition_point(|s| s.device_offset <= v);
            if i == 0 {
                return Err(format!("가상 주소 {v}가 어떤 슬랩에도 속하지 않는다"));
            }
            let s = &slabs[i - 1];
            let end = s
                .device_offset
                .checked_add(s.alloc_bytes)
                .ok_or_else(|| invalid("슬랩 끝 오프셋 오버플로"))?;
            if v >= end {
                return Err(format!(
                    "가상 주소 {v}가 슬랩 [{}, {end}) 범위 밖이다",
                    s.device_offset
                ));
            }
            Ok(bases[i - 1] + (v - s.device_offset))
        };
        self.final_norm.remap(&remap)?;
        self.lm_head.remap(&remap)?;
        for layer in &mut self.layers {
            layer.remap(&remap)?;
        }
        for desc in self.signs.values_mut() {
            desc.remap(&remap)?;
        }
        Ok(())
    }
}

impl<'d> Gemma4GpuWeights<'d> {
    /// 모델 디렉터리 또는 단일 `.fitq` 파일을 현재 CUDA 컨텍스트에 적재한다.
    ///
    /// 호출 전에 `driver.ctx_set_current(ctx)`가 되어 있어야 한다.
    /// 슬랩마다 1회 `cuMemAlloc` + 순차 H2D(핀드 스테이징 2중 버퍼)를 수행한다.
    pub fn load_from_fitq(
        driver: &'d CudaDriver,
        fitq_path: impl AsRef<Path>,
        cfg: &Gemma4GpuConfig,
    ) -> Result<Self, String> {
        let t0 = Instant::now();
        let path = fitq_path.as_ref().to_path_buf();
        if path.is_dir() {
            if path.join("fitq_manifest.json").is_file() {
                validate_supported_config(cfg)?;
                return v2::load(driver, &path, cfg);
            }
            return Self::load_from_fitq(driver, path.join("model.fitq"), cfg);
        }
        let plan = Gemma4WeightPlan::from_fitq_file(&path, cfg)?;

        let mut file = File::open(&path)
            .map_err(|e| format!("{} 열기 실패: {e}", path.display()))?;
        let max_slab_len = plan
            .slabs
            .iter()
            .map(|s| (s.file_end - s.file_start) as usize)
            .max()
            .unwrap_or(0);
        if max_slab_len == 0 {
            return Err(invalid("상주 슬랩 길이가 0이다"));
        }
        let staging_chunk = STAGING_CHUNK.min(max_slab_len);

        let stream = driver
            .stream_create(CU_STREAM_NON_BLOCKING)
            .map_err(|e| e.to_string())?;
        let mut staging = [
            driver
                .mem_host_alloc(staging_chunk)
                .map_err(|e| e.to_string())?,
            driver
                .mem_host_alloc(staging_chunk)
                .map_err(|e| e.to_string())?,
        ];
        let events = [
            driver.event_create(0).map_err(|e| e.to_string())?,
            driver.event_create(0).map_err(|e| e.to_string())?,
        ];

        let mut bufs = Vec::with_capacity(plan.slabs.len());
        let mut chunk_idx = 0usize;
        for slab in &plan.slabs {
            let len = (slab.file_end - slab.file_start) as usize;
            let alloc = usize::try_from(slab.alloc_bytes)
                .map_err(|_| invalid("슬랩 크기가 usize 범위를 넘는다"))?;
            let buf = driver
                .mem_alloc(alloc)
                .map_err(|e| format!("슬랩 {alloc} B 할당 실패: {e}"))?;
            let base = buf.as_raw();
            let mut done = 0usize;
            while done < len {
                let n = staging_chunk.min(len - done);
                let b = chunk_idx % 2;
                if chunk_idx >= 2 {
                    events[b].synchronize().map_err(|e| e.to_string())?;
                }
                file.seek(SeekFrom::Start(slab.file_start + done as u64))
                    .map_err(|e| e.to_string())?;
                file.read_exact(&mut staging[b].as_mut_slice()[..n])
                    .map_err(|e| format!("모델 읽기 실패: {e}"))?;
                driver
                    .memcpy_h2d_async_at(base + done as u64, &staging[b].as_slice()[..n], &stream)
                    .map_err(|e| e.to_string())?;
                events[b].record(&stream).map_err(|e| e.to_string())?;
                chunk_idx += 1;
                done += n;
            }
            bufs.push(buf);
        }
        stream.synchronize().map_err(|e| e.to_string())?;
        drop(staging);

        let slab_bases: Vec<u64> = bufs.iter().map(|b| b.as_raw()).collect();
        let mut plan = plan;
        plan.remap_to_slab_bases(&slab_bases)?;
        plan.verify()?;

        Self::finish(path, plan, bufs, None, None, t0)
    }

    fn finish(path: PathBuf, plan: Gemma4WeightPlan, bufs: Vec<DeviceBuf<'d>>,
              arena: Option<crate::fitq2_weights::Fitq2GpuArena<'d>>,
              mapped_embed: Option<(Arc<Fitq2Pack>, usize)>, t0: std::time::Instant) -> Result<Self, String> {
        let stats = Gemma4LoadStats {
            slab_count: plan.slabs.len(),
            total_slab_bytes: plan.total_slab_bytes,
            resident_part_bytes: plan.resident_part_bytes,
            layer_count: plan.layers.len(),
            expert_count: plan
                .layers
                .iter()
                .filter_map(|l| l.moe.as_ref())
                .map(|m| m.experts_gate_up.len())
                .sum(),
            signs_count: plan.signs.len(),
            host_tables: 1,
            seconds: t0.elapsed().as_secs_f64(),
        };

        Ok(Self {
            fitq_path: path,
            _slabs: bufs,
            _arena: arena,
            mapped_embed,
            embed_tokens: plan.embed_tokens,
            lm_head: plan.lm_head,
            final_norm: plan.final_norm,
            layers: plan.layers,
            signs: plan.signs,
            stats,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::{json, Map};
    use std::time::{SystemTime, UNIX_EPOCH};

    fn dense2_cfg() -> Gemma4GpuConfig {
        Gemma4GpuConfig {
            hidden_size: 16,
            num_layers: 2,
            layer_is_global: vec![false, true],
            head_dim_swa: 4,
            head_dim_global: 8,
            n_heads: 2,
            n_kv_swa: 1,
            n_kv_global: 1,
            attention_k_eq_v: true,
            sliding_window: 4,
            num_kv_shared_layers: 0,
            is_moe: false,
            num_experts: 0,
            top_k: 0,
            moe_inter: 0,
            dense_inter: 24,
            vocab_size: 32,
            max_ctx: 64,
            kv_is_int8: true,
        }
    }

    fn moe2_cfg() -> Gemma4GpuConfig {
        Gemma4GpuConfig {
            is_moe: true,
            num_experts: 8,
            top_k: 2,
            moe_inter: 8,
            ..dense2_cfg()
        }
    }

    fn temp_path(tag: &str) -> PathBuf {
        let ns = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        std::env::temp_dir().join(format!(
            "gemma4_weights_{}_{}_{tag}.fitq",
            std::process::id(),
            ns
        ))
    }

    fn add_tensor(
        tensors: &mut Map<String, Value>,
        payload: &mut Vec<u8>,
        name: &str,
        kind: &str,
        shape: Vec<usize>,
        parts: &[(&str, usize)],
        extra: Value,
    ) {
        let mut parts_obj = Map::new();
        for (part_name, len) in parts {
            while payload.len() % GEMMA4_PART_ALIGN as usize != 0 {
                payload.push(0);
            }
            let off = payload.len();
            payload.resize(off + *len, 0);
            parts_obj.insert(part_name.to_string(), json!([off, len]));
        }
        let mut rec = json!({
            "kind": kind,
            "shape": shape,
            "parts": parts_obj,
        });
        if let Value::Object(extra_map) = extra {
            for (k, v) in extra_map {
                rec[k] = v;
            }
        }
        tensors.insert(name.to_string(), rec);
    }

    fn add_linear(
        tensors: &mut Map<String, Value>,
        payload: &mut Vec<u8>,
        name: &str,
        n: usize,
        k: usize,
        packed_code: Option<&str>,
    ) {
        match packed_code {
            Some(code) => add_tensor(
                tensors,
                payload,
                name,
                "packed",
                vec![n, k],
                &[("streams", 64), ("s_row", n * 2)],
                json!({"code": code, "unit": 0.5, "rot_in": 1, "rot_out": 1}),
            ),
            None => add_tensor(
                tensors,
                payload,
                name,
                "plain8",
                vec![n, k],
                &[("u8", n * k), ("s_row", n * 2)],
                json!({"rot_in": 1, "rot_out": 1}),
            ),
        }
    }

    fn add_bf16(
        tensors: &mut Map<String, Value>,
        payload: &mut Vec<u8>,
        name: &str,
        shape: Vec<usize>,
    ) {
        let numel: usize = shape.iter().product();
        add_tensor(
            tensors,
            payload,
            name,
            "exact",
            shape,
            &[("data", numel * 2)],
            json!({"dtype": "BF16"}),
        );
    }

    fn build_tensors(cfg: &Gemma4GpuConfig) -> (Map<String, Value>, Vec<u8>) {
        let mut tensors = Map::new();
        let mut payload = Vec::new();
        let h = cfg.hidden_size;
        let vocab = cfg.vocab_size;

        add_tensor(
            &mut tensors,
            &mut payload,
            EMBED_NAME,
            "int8row",
            vec![vocab, h],
            &[("scale", vocab * 2), ("u8", vocab * h)],
            json!({}),
        );
        add_bf16(
            &mut tensors,
            &mut payload,
            &format!("{TEXT_PREFIX}norm.weight"),
            vec![h],
        );
        add_tensor(
            &mut tensors,
            &mut payload,
            LM_HEAD_NAME,
            "plain8",
            vec![vocab, h],
            &[("u8", vocab * h), ("s_row", vocab * 2)],
            json!({"rot_in": 1, "rot_out": 1}),
        );

        for layer in 0..cfg.num_layers {
            let p = format!("{LAYER_PREFIX}{layer}.");
            let is_global = cfg.layer_is_global[layer];
            let hd = if is_global {
                cfg.head_dim_global
            } else {
                cfg.head_dim_swa
            };
            let kv_heads = if is_global {
                cfg.n_kv_global
            } else {
                cfg.n_kv_swa
            };
            let q_dim = cfg.n_heads * hd;
            let kv_dim = kv_heads * hd;

            for norm in [
                "input_layernorm.weight",
                "post_attention_layernorm.weight",
                "pre_feedforward_layernorm.weight",
                "post_feedforward_layernorm.weight",
            ] {
                add_bf16(
                    &mut tensors,
                    &mut payload,
                    &format!("{p}{norm}"),
                    vec![h],
                );
            }
            add_bf16(&mut tensors, &mut payload, &format!("{p}layer_scalar"), vec![1]);
            add_linear(
                &mut tensors,
                &mut payload,
                &format!("{p}self_attn.q_proj.weight"),
                q_dim,
                h,
                None,
            );
            add_linear(
                &mut tensors,
                &mut payload,
                &format!("{p}self_attn.k_proj.weight"),
                kv_dim,
                h,
                None,
            );
            if !(is_global && cfg.attention_k_eq_v) {
                add_linear(
                    &mut tensors,
                    &mut payload,
                    &format!("{p}self_attn.v_proj.weight"),
                    kv_dim,
                    h,
                    None,
                );
            }
            add_linear(
                &mut tensors,
                &mut payload,
                &format!("{p}self_attn.o_proj.weight"),
                h,
                q_dim,
                None,
            );
            add_bf16(
                &mut tensors,
                &mut payload,
                &format!("{p}self_attn.q_norm.weight"),
                vec![hd],
            );
            add_bf16(
                &mut tensors,
                &mut payload,
                &format!("{p}self_attn.k_norm.weight"),
                vec![hd],
            );
            add_linear(
                &mut tensors,
                &mut payload,
                &format!("{p}mlp.gate_proj.weight"),
                cfg.dense_inter,
                h,
                None,
            );
            add_linear(
                &mut tensors,
                &mut payload,
                &format!("{p}mlp.up_proj.weight"),
                cfg.dense_inter,
                h,
                None,
            );
            add_linear(
                &mut tensors,
                &mut payload,
                &format!("{p}mlp.down_proj.weight"),
                h,
                cfg.dense_inter,
                None,
            );

            if cfg.is_moe {
                for norm in [
                    "pre_feedforward_layernorm_2.weight",
                    "post_feedforward_layernorm_1.weight",
                    "post_feedforward_layernorm_2.weight",
                ] {
                    add_bf16(
                        &mut tensors,
                        &mut payload,
                        &format!("{p}{norm}"),
                        vec![h],
                    );
                }
                add_linear(
                    &mut tensors,
                    &mut payload,
                    &format!("{p}router.proj.weight"),
                    cfg.num_experts,
                    h,
                    None,
                );
                add_bf16(
                    &mut tensors,
                    &mut payload,
                    &format!("{p}router.scale"),
                    vec![h],
                );
                add_bf16(
                    &mut tensors,
                    &mut payload,
                    &format!("{p}router.per_expert_scale"),
                    vec![cfg.num_experts],
                );
                for e in 0..cfg.num_experts {
                    add_linear(
                        &mut tensors,
                        &mut payload,
                        &format!("{p}experts.{e}.gate_up"),
                        2 * cfg.moe_inter,
                        h,
                        Some("t4"),
                    );
                    add_linear(
                        &mut tensors,
                        &mut payload,
                        &format!("{p}experts.{e}.down"),
                        h,
                        cfg.moe_inter,
                        Some("t5"),
                    );
                }
            }
        }
        (tensors, payload)
    }

    fn write_fitq(
        path: &Path,
        cfg: &Gemma4GpuConfig,
        mutate: impl FnOnce(&mut Map<String, Value>),
    ) {
        let (mut tensors, payload) = build_tensors(cfg);
        mutate(&mut tensors);
        write_fitq_raw(path, &tensors, &payload);
    }

    fn write_fitq_raw(path: &Path, tensors: &Map<String, Value>, payload: &[u8]) {
        let header_json = json!({
            "format": "FITQ",
            "version": 1,
            "meta": {
                "snapshot": "1.0",
                "weights_sha256": "0".repeat(64),
                "model": { "model_type": "gemma4" }
            },
            "tensors": Value::Object(tensors.clone()),
        })
        .to_string();
        let mut header = header_json.into_bytes();
        while (16 + header.len()) % GEMMA4_PART_ALIGN as usize != 0 {
            header.push(b' ');
        }
        let mut bytes = Vec::with_capacity(16 + header.len() + payload.len());
        bytes.extend_from_slice(b"FITQ");
        bytes.extend_from_slice(&1u32.to_le_bytes());
        bytes.extend_from_slice(&(header.len() as u64).to_le_bytes());
        bytes.extend_from_slice(&header);
        bytes.extend_from_slice(&payload);
        std::fs::write(path, bytes).expect("합성 FITQ 쓰기");
    }

    #[test]
    fn plan_moe2_router_proj_accepts_exact_bf16_without_rotation_keys() {
        let cfg = moe2_cfg();
        let (mut tensors, mut payload) = build_tensors(&cfg);
        for layer in 0..cfg.num_layers {
            let name = format!("{LAYER_PREFIX}{layer}.router.proj.weight");
            let n = cfg.num_experts;
            let k = cfg.hidden_size;
            add_tensor(
                &mut tensors,
                &mut payload,
                &name,
                "exact",
                vec![n, k],
                &[("data", n * k * 2)],
                json!({"dtype": "BF16"}),
            );
        }
        let path = temp_path("moe2_exact_router");
        write_fitq_raw(&path, &tensors, &payload);
        let plan = Gemma4WeightPlan::from_fitq_file(&path, &cfg).expect("exact BF16 router 계획");
        plan.verify().expect("plan 불변량");
        let _ = std::fs::remove_file(&path);

        for layer in &plan.layers {
            let router = &layer.moe.as_ref().expect("MoE 블록").router.proj;
            assert_eq!(router.kind, Gemma4LinearKind::ExactBf16);
            assert_eq!((router.n, router.k), (cfg.num_experts, cfg.hidden_size));
            assert_eq!(router.s_row, 0);
            assert_eq!(router.out_signs, 0);
            assert_eq!(router.sign_in, 0);
            assert_eq!(router.unit, 1.0);
            assert_eq!(router.rot_in, 1);
            assert_eq!(router.rot_out, 1);
            assert_ne!(router.data, 0);
            assert_eq!(router.data % GEMMA4_PART_ALIGN, 0);
        }
        assert!(plan.signs.is_empty());
    }

    #[test]
    fn plan_dense2_interpret_all_tensors_and_slab_alignment() {
        let cfg = dense2_cfg();
        let path = temp_path("dense2");
        write_fitq(&path, &cfg, |_| {});
        let plan = Gemma4WeightPlan::from_fitq_file(&path, &cfg).expect("Dense2 계획");
        plan.verify().expect("plan 불변량");
        let _ = std::fs::remove_file(&path);

        assert_eq!(plan.embed_tokens.name, EMBED_NAME);
        assert_eq!(plan.embed_tokens.rows, cfg.vocab_size);
        assert_eq!(plan.embed_tokens.cols, cfg.hidden_size);
        assert_eq!(plan.lm_head.kind, Gemma4LinearKind::Plain8);
        assert_eq!(plan.lm_head.rot_out, 1);
        assert_eq!(plan.lm_head.rot_in, 1);
        assert_eq!((plan.lm_head.n, plan.lm_head.k), (32, 16));
        assert_eq!(plan.final_norm.dtype, Gemma4ExactDtype::Bf16);
        assert_eq!(plan.final_norm.shape, vec![16]);
        assert_eq!(plan.layers.len(), 2);
        assert!(plan.signs.is_empty());

        // Global 층(layer 1, k_eq_v=true)만 v_proj가 없다.
        assert!(plan.layers[0].attention.v_proj.is_some());
        assert!(plan.layers[1].attention.v_proj.is_none());
        assert_eq!(
            (
                plan.layers[0].attention.q_proj.n,
                plan.layers[0].attention.q_proj.k
            ),
            (8, 16)
        );
        assert_eq!(
            (
                plan.layers[1].attention.q_proj.n,
                plan.layers[1].attention.q_proj.k
            ),
            (16, 16)
        );
        assert_eq!(plan.layers[0].mlp.gate_proj.n, 24);
        assert_eq!(plan.layers[0].mlp.down_proj.k, 24);
        assert_eq!(plan.layers[0].layer_scalar.shape, vec![1]);
        assert!(plan.layers.iter().all(|l| l.moe.is_none()));

        // 슬랩 256B 정렬·비겹침·총 바이트 정합.
        assert!(!plan.slabs.is_empty());
        let mut sum = 0u64;
        for (i, slab) in plan.slabs.iter().enumerate() {
            assert_eq!(slab.device_offset % GEMMA4_SLAB_ALIGN, 0);
            assert_eq!(slab.alloc_bytes % GEMMA4_SLAB_ALIGN, 0);
            assert!(slab.alloc_bytes >= slab.file_end - slab.file_start);
            if i > 0 {
                assert!(slab.file_start >= plan.slabs[i - 1].file_end);
            }
            sum += slab.alloc_bytes;
        }
        assert_eq!(sum, plan.total_slab_bytes);
        let last = plan.slabs.last().unwrap();
        assert_eq!(
            last.device_offset + last.alloc_bytes,
            GEMMA4_SLAB_ALIGN + plan.total_slab_bytes
        );
        assert!(plan.resident_part_bytes > 0);
        assert!(plan.resident_part_bytes <= plan.total_slab_bytes);
    }

    #[test]
    fn plan_moe2_experts_descriptor_arrays_and_shapes() {
        let cfg = moe2_cfg();
        let path = temp_path("moe2");
        write_fitq(&path, &cfg, |_| {});
        let plan = Gemma4WeightPlan::from_fitq_file(&path, &cfg).expect("MoE2 계획");
        plan.verify().expect("plan 불변량");
        let _ = std::fs::remove_file(&path);

        assert_eq!(plan.layers.len(), 2);
        for layer in &plan.layers {
            let moe = layer.moe.as_ref().expect("MoE 블록");
            assert_eq!(moe.experts_gate_up.len(), 8);
            assert_eq!(moe.experts_down.len(), 8);
            assert_eq!(moe.router.proj.n, 8);
            assert_eq!(moe.router.proj.k, 16);
            assert_eq!(moe.router.scale.shape, vec![16]);
            assert_eq!(moe.router.per_expert_scale.shape, vec![8]);
            assert_eq!(
                moe.pre_feedforward_layernorm_2.name,
                format!("{LAYER_PREFIX}{}.pre_feedforward_layernorm_2.weight", layer.index)
            );
            for (e, (gate_up, down)) in moe
                .experts_gate_up
                .iter()
                .zip(moe.experts_down.iter())
                .enumerate()
            {
                assert_eq!(gate_up.name, format!("{LAYER_PREFIX}{}.experts.{e}.gate_up", layer.index));
                assert_eq!(down.name, format!("{LAYER_PREFIX}{}.experts.{e}.down", layer.index));
                assert_eq!(gate_up.kind, Gemma4LinearKind::Packed(FitqTier::T4));
                assert_eq!(down.kind, Gemma4LinearKind::Packed(FitqTier::T5));
                assert_eq!((gate_up.n, gate_up.k), (16, 16));
                assert_eq!((down.n, down.k), (16, 8));
                assert_eq!(gate_up.data % GEMMA4_PART_ALIGN, 0);
                assert_eq!(down.data % GEMMA4_PART_ALIGN, 0);
            }
        }
    }

    #[test]
    fn plan_rejects_missing_and_shape_mismatched_tensors() {
        let cfg = dense2_cfg();

        // 필수 텐서 누락.
        let missing_path = temp_path("missing");
        write_fitq(&missing_path, &cfg, |tensors| {
            tensors.remove("model.language_model.layers.1.self_attn.q_proj.weight");
        });
        let err = Gemma4WeightPlan::from_fitq_file(&missing_path, &cfg).unwrap_err();
        assert!(
            err.contains("layers.1.self_attn.q_proj.weight") && err.contains("누락"),
            "누락 에러 메시지 부실: {err}"
        );
        let _ = std::fs::remove_file(&missing_path);

        // 형상 불일치.
        let bad_shape_path = temp_path("bad_shape");
        write_fitq(&bad_shape_path, &cfg, |tensors| {
            let rec = tensors
                .get_mut("lm_head.weight")
                .expect("lm_head 레코드");
            rec["shape"] = json!([32, 17]);
        });
        let err = Gemma4WeightPlan::from_fitq_file(&bad_shape_path, &cfg).unwrap_err();
        assert!(
            err.contains("lm_head.weight") && err.contains("shape"),
            "형상 에러 메시지 부실: {err}"
        );
        let _ = std::fs::remove_file(&bad_shape_path);

        // 확정 3종 범위 밖(KV Sharing) 거부.
        let kv_share_cfg = Gemma4GpuConfig {
            num_kv_shared_layers: 1,
            ..cfg
        };
        let err = Gemma4WeightPlan::from_fitq_file(&missing_path, &kv_share_cfg).unwrap_err();
        assert!(err.contains("KV Sharing"), "범위 밖 설정 에러: {err}");
    }

    #[test]
    fn plan_rejects_exact_router_with_bad_dtype_or_length() {
        let cfg = moe2_cfg();
        for (tag, dtype, len_delta) in [("dtype", "F32", 0i64), ("len", "BF16", -2i64)] {
            let (mut tensors, mut payload) = build_tensors(&cfg);
            let name = format!("{LAYER_PREFIX}0.router.proj.weight");
            let n = cfg.num_experts;
            let k = cfg.hidden_size;
            let len = (n * k * 2) as i64 + len_delta;
            add_tensor(
                &mut tensors,
                &mut payload,
                &name,
                "exact",
                vec![n, k],
                &[("data", len as usize)],
                json!({"dtype": dtype}),
            );
            let path = temp_path(&format!("exact_router_bad_{tag}"));
            write_fitq_raw(&path, &tensors, &payload);
            let err = Gemma4WeightPlan::from_fitq_file(&path, &cfg).unwrap_err();
            let _ = std::fs::remove_file(&path);
            assert!(err.contains("router.proj.weight"), "에러 메시지: {err}");
        }
    }

    #[test]
    fn manifest_takes_priority_over_v1_and_never_falls_back_on_error() {
        let dir = temp_path("format");
        std::fs::create_dir(&dir).unwrap();
        let cfg = dense2_cfg();
        let path = dir.join("model.fitq");
        write_fitq(&path, &cfg, |_| {});
        assert!(Gemma4WeightPlan::from_fitq_file(&dir, &cfg).is_ok());
        std::fs::write(dir.join("fitq_manifest.json"), "{}").unwrap();
        assert!(Gemma4WeightPlan::from_fitq_file(&dir, &cfg).is_err());
        std::fs::remove_file(dir.join("fitq_manifest.json")).unwrap();
        std::fs::remove_file(path).unwrap();
        std::fs::remove_dir(dir).unwrap();
    }
}
