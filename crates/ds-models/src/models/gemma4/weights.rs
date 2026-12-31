//! Gemma 4 Phase 0-2: FITQ 1.0 텐서 이름 매핑과 선형 가중치 백엔드 추상화.
//!
//! ## 1차 확인 근거
//! - HF 공개 체크포인트 `google/gemma-4-{31B,26B-A4B,12B,E4B,E2B}-it`의
//!   `model.safetensors` 헤더(텐서명·shape)와 `model.safetensors.index.json`.
//! - FITQ 1.0 공개 체크포인트 `akamotaco/gemma-4-26B-A4B-it-FITQ-4.0bpw/model.fitq`
//!   헤더(HTTP Range 앞 5,979,392 B만 읽음): 매직 `FITQ`, 컨테이너 버전 1,
//!   헤더 `{"format":"FITQ","version":1,...}`, `meta.names`,
//!   `meta.model.model_type="gemma4"`, 12,625 텐서.
//!   - 논리 텍스트 텐서 수 8,278개(비전 356 + 내부 부호 `signs` 3,991 제외)가
//!     이 모듈의 `TensorFormat::Fitq1` 기대치와 정확히 일치한다.
//!   - 전문가 3D 텐서(`experts.gate_up_proj`, `experts.down_proj`)는
//!     FITQ 1.0에서 `experts.{e}.gate_up`, `experts.{e}.down`으로 분해된다.
//!   - `lm_head.weight`는 tied 모델이지만 FITQ 1.0 파일에는 별도 저장된다.
//! - `karwin7664/AX-Gemma-4-{12B,31B}-it-FITQ`는 이름과 달리 `.fitq`가 아니라
//!   GGUF(AmpereXceed-Dense) 포맷이다(파일 목록: `*.gguf`).
//!
//! ## 백엔드 분리
//! 상위 어텐션/MoE/블록 코드는 [`Gemma4Linear`]의
//! `matvec_f32(&self, x, out)`만 호출한다. 추후 FITQ 2.0 전환 시
//! [`Gemma4LinearBackend`]에 `Fitq2` variant만 추가하면 상위 코드는 0줄 수정으로
//! 전환된다.

use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

use ds_core::{EngineError, Result};
use ds_cuda::qwen4_fitq_ref::FitqFileRef;

use super::config::Gemma4Config;

/// 지연 FITQ 1.0 선형이 한 번에 호스트에 올리는 디코드 결과 상한(행 구간 스트리밍).
///
/// 26B-A4B의 `lm_head`(262144×2816)처럼 수 GiB 행렬도 64 MiB 이하 창으로만
/// 디코드해 RAM 피크를 모델 크기와 무관하게 묶는다.
pub const FITQ_LAZY_CHUNK_TARGET_BYTES: usize = 64 * 1024 * 1024;

const TEXT_PREFIX: &str = "model.language_model.";
const LAYER_PREFIX: &str = "model.language_model.layers.";

fn invalid(msg: impl Into<String>) -> EngineError {
    EngineError::InvalidConfig(format!("gemma4 weights: {}", msg.into()))
}

/// 텍스트/멀티모달 체크포인트의 직렬화 포맷.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TensorFormat {
    /// HF 원본 safetensors(공통 형식).
    HfSafetensors,
    /// FITQ 1.0 `.fitq` 컨테이너.
    Fitq1,
}

// ---------------------------------------------------------------------------
// 선형 가중치 백엔드
// ---------------------------------------------------------------------------

/// 선형 투영 1개(`y = W x`, bias 없음)의 공통 인터페이스.
pub trait Gemma4Linear {
    fn in_features(&self) -> usize;
    fn out_features(&self) -> usize;
    /// `x`(길이 `in_features`)를 `out`(길이 `out_features`)에 기록한다.
    fn matvec_f32(&self, x: &[f32], out: &mut [f32]);
    /// 행 `row`(길이 `in_features`)을 `out`(길이 `in_features`)에 복사한다.
    ///
    /// 임베딩 테이블(`embed_tokens`/`lm_head`)의 행 조회 전용이다.
    fn row_f32(&self, row: usize, out: &mut [f32]);
}

fn matvec_row_major(weight: &[f32], rows: usize, cols: usize, x: &[f32], out: &mut [f32]) {
    assert_eq!(
        x.len(),
        cols,
        "Gemma4Linear matvec: 입력 길이 {} != in_features {}",
        x.len(),
        cols
    );
    assert_eq!(
        out.len(),
        rows,
        "Gemma4Linear matvec: 출력 길이 {} != out_features {}",
        out.len(),
        rows
    );
    for (r, out_r) in out.iter_mut().enumerate() {
        let row = &weight[r * cols..(r + 1) * cols];
        let mut sum = 0.0f32;
        for (&w, &v) in row.iter().zip(x.iter()) {
            sum += w * v;
        }
        *out_r = sum;
    }
}

/// 조밀 FP32 행렬 백엔드(행 우선 `[rows, cols]`).
#[derive(Debug, Clone)]
pub struct DenseF32Linear {
    rows: usize,
    cols: usize,
    weight: Vec<f32>,
}

impl DenseF32Linear {
    pub fn new(rows: usize, cols: usize, weight: Vec<f32>) -> Result<Self> {
        let expected = rows
            .checked_mul(cols)
            .ok_or_else(|| invalid("DenseF32Linear shape 곱 오버플로"))?;
        if rows == 0 || cols == 0 {
            return Err(invalid("DenseF32Linear shape가 0을 포함한다"));
        }
        if weight.len() != expected {
            return Err(invalid(format!(
                "DenseF32Linear weight 길이 {} != {rows}×{cols}",
                weight.len()
            )));
        }
        Ok(Self { rows, cols, weight })
    }

    pub fn weight(&self) -> &[f32] {
        &self.weight
    }
}

impl Gemma4Linear for DenseF32Linear {
    fn in_features(&self) -> usize {
        self.cols
    }

    fn out_features(&self) -> usize {
        self.rows
    }

    fn matvec_f32(&self, x: &[f32], out: &mut [f32]) {
        matvec_row_major(&self.weight, self.rows, self.cols, x, out);
    }

    fn row_f32(&self, row: usize, out: &mut [f32]) {
        assert!(
            row < self.rows,
            "DenseF32Linear row {row} >= rows {}",
            self.rows
        );
        assert_eq!(
            out.len(),
            self.cols,
            "DenseF32Linear row_f32: 출력 길이 {} != cols {}",
            out.len(),
            self.cols
        );
        let start = row * self.cols;
        out.copy_from_slice(&self.weight[start..start + self.cols]);
    }
}

/// FITQ 1.0 텐서 1개를 CPU 참조 디코더로 복원해 보관하는 선형 백엔드.
///
/// GPU 런타임의 FITQ 1.0 백엔드는 `.fitq` 파트를 직접 스트리밍하지만,
/// Phase 0-2 CPU 참조 구현은 공통 FITQ 1.0 디코더
/// (`ds_cuda::qwen4_fitq_ref::FitqFileRef`)로 원본 기저 fp32를 복원한
/// 호스트 상주 행렬을 사용한다. 수치와 이름 매핑은 동일하다.
#[derive(Debug, Clone)]
pub struct Fitq1Linear {
    rows: usize,
    cols: usize,
    tensor_name: String,
    weight: Vec<f32>,
}

impl Fitq1Linear {
    /// `.fitq` 파일에서 텐서 1개를 복원한다.
    pub fn from_fitq_file(path: impl AsRef<Path>, tensor_name: &str) -> Result<Self> {
        let file = ds_cuda::qwen4_fitq_ref::FitqFileRef::open(path)
            .map_err(EngineError::InvalidPack)?;
        let (shape, weight) = file
            .decode_tensor_weight(tensor_name)
            .map_err(EngineError::InvalidPack)?;
        if shape.len() != 2 {
            return Err(invalid(format!(
                "FITQ 텐서 {tensor_name}가 2차원이 아니다: {shape:?}"
            )));
        }
        let rows = shape[0];
        let cols = shape[1];
        if rows == 0 || cols == 0 || rows.checked_mul(cols) != Some(weight.len()) {
            return Err(invalid(format!(
                "FITQ 텐서 {tensor_name} shape/데이터 불일치: {shape:?}, len={}",
                weight.len()
            )));
        }
        Ok(Self {
            rows,
            cols,
            tensor_name: tensor_name.to_string(),
            weight,
        })
    }

    pub fn tensor_name(&self) -> &str {
        &self.tensor_name
    }
}

impl Gemma4Linear for Fitq1Linear {
    fn in_features(&self) -> usize {
        self.cols
    }

    fn out_features(&self) -> usize {
        self.rows
    }

    fn matvec_f32(&self, x: &[f32], out: &mut [f32]) {
        matvec_row_major(&self.weight, self.rows, self.cols, x, out);
    }

    fn row_f32(&self, row: usize, out: &mut [f32]) {
        assert!(
            row < self.rows,
            "Fitq1Linear row {row} >= rows {}",
            self.rows
        );
        assert_eq!(
            out.len(),
            self.cols,
            "Fitq1Linear row_f32: 출력 길이 {} != cols {}",
            out.len(),
            self.cols
        );
        let start = row * self.cols;
        out.copy_from_slice(&self.weight[start..start + self.cols]);
    }
}

/// FITQ 1.0 텐서를 로드 시점에 풀지 않고 호출 시점에 1개씩 온디맨드 디코드하는 선형 백엔드.
///
/// `Fitq1Linear`(eager)와 수치적으로 동일하지만 `.fitq` 헤더(텐서명·shape)만 보관하고
/// `matvec_f32`/`row_f32`가 필요할 때만 파일에서 디코드한 뒤 즉시 버린다.
///
/// - 행 단위 추출이 가능한 `int8row`/`plain8(rot_out<=1)`는 [`FITQ_LAZY_CHUNK_TARGET_BYTES`]
///   행 창으로 스트리밍해 거대한 `embed_tokens`/`lm_head`도 RAM 피크를 묶는다.
/// - 26B-A4B MoE는 토큰당 선택된 Top-k 전문가의 선형만 호출되므로 미선택 전문가는
///   헤더조차 읽지 않고 디코드 0회가 된다.
#[derive(Debug, Clone)]
pub struct Fitq1LazyLinear {
    file: Arc<FitqFileRef>,
    tensor_name: String,
    rows: usize,
    cols: usize,
    decodes: Arc<AtomicU64>,
}

impl Fitq1LazyLinear {
    /// 헤더에서 텐서 shape를 읽어 지연 선형을 만든다(텐서 본문 디코드 0회).
    pub fn from_file_ref(
        file: Arc<FitqFileRef>,
        tensor_name: impl Into<String>,
    ) -> Result<Self> {
        let tensor_name = tensor_name.into();
        let rec = file
            .tensor(&tensor_name)
            .map_err(|e| invalid(format!("FITQ 텐서 {tensor_name} 헤더 조회 실패: {e}")))?;
        let shape = rec
            .get("shape")
            .and_then(|v| v.as_array())
            .ok_or_else(|| invalid(format!("FITQ 텐서 {tensor_name} shape 누락")))?;
        if shape.len() != 2 {
            return Err(invalid(format!(
                "FITQ 텐서 {tensor_name}가 2차원이 아니다: shape 원소 {}개",
                shape.len()
            )));
        }
        let rows = shape[0]
            .as_u64()
            .ok_or_else(|| invalid(format!("FITQ 텐서 {tensor_name} shape[0]이 정수가 아니다")))?
            as usize;
        let cols = shape[1]
            .as_u64()
            .ok_or_else(|| invalid(format!("FITQ 텐서 {tensor_name} shape[1]이 정수가 아니다")))?
            as usize;
        if rows == 0 || cols == 0 {
            return Err(invalid(format!(
                "FITQ 텐서 {tensor_name} shape에 0이 있다: [{rows}, {cols}]"
            )));
        }
        Ok(Self {
            file,
            tensor_name,
            rows,
            cols,
            decodes: Arc::new(AtomicU64::new(0)),
        })
    }

    /// `.fitq` 파일 경로에서 지연 선형을 만든다(헤더만 RAM).
    pub fn from_fitq_file(path: impl AsRef<Path>, tensor_name: &str) -> Result<Self> {
        let file = FitqFileRef::open(path).map_err(EngineError::InvalidPack)?;
        Self::from_file_ref(Arc::new(file), tensor_name)
    }

    pub fn tensor_name(&self) -> &str {
        &self.tensor_name
    }

    /// 실제 파일 디코드 호출 횟수(행 창 스트리밍은 창 1회씩 센다).
    pub fn decode_count(&self) -> u64 {
        self.decodes.load(Ordering::Relaxed)
    }

    fn record_decode(&self) {
        self.decodes.fetch_add(1, Ordering::Relaxed);
    }

    fn tensor_rec(&self) -> Result<&serde_json::Value> {
        self.file
            .tensor(&self.tensor_name)
            .map_err(|e| invalid(format!("FITQ 텐서 {} 헤더 조회 실패: {e}", self.tensor_name)))
    }

    fn tensor_kind(&self) -> Result<&str> {
        self.tensor_rec()?
            .get("kind")
            .and_then(|v| v.as_str())
            .ok_or_else(|| invalid(format!("FITQ 텐서 {} kind 누락", self.tensor_name)))
    }

    fn plain8_streamable(&self) -> bool {
        let Ok(rec) = self.tensor_rec() else {
            return false;
        };
        let kind = rec.get("kind").and_then(|v| v.as_str()).unwrap_or("");
        if kind == "int8row" {
            return true;
        }
        if kind == "plain8" {
            // 행 구간 복원은 rot_out<=1(출력측 회전 없음)일 때만 성립한다.
            let rot_out = rec
                .get("rot_out")
                .and_then(|v| v.as_u64())
                .unwrap_or(1);
            return rot_out <= 1;
        }
        false
    }

    fn decode_all(&self) -> Result<Vec<f32>> {
        let (shape, weight) = self
            .file
            .decode_tensor_weight(&self.tensor_name)
            .map_err(|e| invalid(format!("FITQ 텐서 {} 복원 실패: {e}", self.tensor_name)))?;
        self.record_decode();
        if shape != [self.rows, self.cols] {
            return Err(invalid(format!(
                "FITQ 텐서 {} shape {shape:?} != [{}, {}]",
                self.tensor_name, self.rows, self.cols
            )));
        }
        if weight.len() != self.rows * self.cols {
            return Err(invalid(format!(
                "FITQ 텐서 {} 값 개수 {} != {}×{}",
                self.tensor_name,
                weight.len(),
                self.rows,
                self.cols
            )));
        }
        Ok(weight)
    }

    /// 행 구간 `[lo, hi)`를 디코드해 길이 `(hi-lo)*cols`의 행 우선 fp32로 돌려준다.
    fn decode_rows(&self, lo: usize, hi: usize) -> Result<Vec<f32>> {
        if lo >= hi || hi > self.rows {
            return Err(invalid(format!(
                "FITQ 텐서 {} 행 구간 [{lo}, {hi})가 rows {} 범위를 벗어난다",
                self.tensor_name, self.rows
            )));
        }
        match self.tensor_kind()? {
            "int8row" => {
                let rows: Vec<usize> = (lo..hi).collect();
                let (d, vals) = self
                    .file
                    .decode_int8row_rows_seek(&self.tensor_name, &rows)
                    .map_err(|e| invalid(format!("FITQ 텐서 {} int8row 복원 실패: {e}", self.tensor_name)))?;
                self.record_decode();
                if d != self.cols || vals.len() != (hi - lo) * self.cols {
                    return Err(invalid(format!(
                        "FITQ 텐서 {} int8row 행 구간 차원 불일치(d={d}, len={})",
                        self.tensor_name,
                        vals.len()
                    )));
                }
                Ok(vals)
            }
            "plain8" if self.plain8_streamable() => {
                let vals = self
                    .file
                    .decode_plain8_rows(&self.tensor_name, lo, hi)
                    .map_err(|e| invalid(format!("FITQ 텐서 {} plain8 행 구간 복원 실패: {e}", self.tensor_name)))?;
                self.record_decode();
                if vals.len() != (hi - lo) * self.cols {
                    return Err(invalid(format!(
                        "FITQ 텐서 {} plain8 행 구간 길이 {} != {}",
                        self.tensor_name,
                        vals.len(),
                        (hi - lo) * self.cols
                    )));
                }
                Ok(vals)
            }
            _ => {
                let all = self.decode_all()?;
                Ok(all[lo * self.cols..hi * self.cols].to_vec())
            }
        }
    }
}

impl Gemma4Linear for Fitq1LazyLinear {
    fn in_features(&self) -> usize {
        self.cols
    }

    fn out_features(&self) -> usize {
        self.rows
    }

    fn matvec_f32(&self, x: &[f32], out: &mut [f32]) {
        assert_eq!(
            x.len(),
            self.cols,
            "Fitq1LazyLinear({}) matvec: 입력 길이 {} != in_features {}",
            self.tensor_name,
            x.len(),
            self.cols
        );
        assert_eq!(
            out.len(),
            self.rows,
            "Fitq1LazyLinear({}) matvec: 출력 길이 {} != out_features {}",
            self.tensor_name,
            out.len(),
            self.rows
        );
        if self.plain8_streamable() {
            let row_bytes = self.cols.saturating_mul(4).max(1);
            let chunk_rows = (FITQ_LAZY_CHUNK_TARGET_BYTES / row_bytes).max(1);
            let mut lo = 0usize;
            while lo < self.rows {
                let hi = (lo + chunk_rows).min(self.rows);
                let w = self
                    .decode_rows(lo, hi)
                    .unwrap_or_else(|e| panic!("Fitq1LazyLinear({}) matvec: {e}", self.tensor_name));
                for r in 0..(hi - lo) {
                    let row = &w[r * self.cols..(r + 1) * self.cols];
                    let mut sum = 0.0f32;
                    for (&weight, &v) in row.iter().zip(x.iter()) {
                        sum += weight * v;
                    }
                    out[lo + r] = sum;
                }
                lo = hi;
            }
        } else {
            let w = self
                .decode_all()
                .unwrap_or_else(|e| panic!("Fitq1LazyLinear({}) matvec: {e}", self.tensor_name));
            matvec_row_major(&w, self.rows, self.cols, x, out);
        }
    }

    fn row_f32(&self, row: usize, out: &mut [f32]) {
        assert!(
            row < self.rows,
            "Fitq1LazyLinear({}) row {row} >= rows {}",
            self.tensor_name,
            self.rows
        );
        assert_eq!(
            out.len(),
            self.cols,
            "Fitq1LazyLinear({}) row_f32: 출력 길이 {} != cols {}",
            self.tensor_name,
            out.len(),
            self.cols
        );
        let w = self
            .decode_rows(row, row + 1)
            .unwrap_or_else(|e| panic!("Fitq1LazyLinear({}) row_f32: {e}", self.tensor_name));
        out.copy_from_slice(&w[..self.cols]);
    }
}

/// 런타임 가중치 포맷 백엔드(정적 enum, 상위 코드는 이 타입만 사용).
#[derive(Debug, Clone)]
pub enum Gemma4LinearBackend {
    DenseF32(DenseF32Linear),
    Fitq1(Fitq1Linear),
    Fitq1Lazy(Fitq1LazyLinear),
    // 후속 Phase에서 Fitq2(...) variant만 추가하면 상위 코드 0줄 수정으로 전환된다.
}

impl Gemma4LinearBackend {
    pub fn from_dense_f32(rows: usize, cols: usize, weight: Vec<f32>) -> Result<Self> {
        Ok(Self::DenseF32(DenseF32Linear::new(rows, cols, weight)?))
    }

    pub fn from_fitq_file(path: impl AsRef<Path>, tensor_name: &str) -> Result<Self> {
        Ok(Self::Fitq1(Fitq1Linear::from_fitq_file(path, tensor_name)?))
    }

    pub fn from_fitq_lazy(
        file: Arc<FitqFileRef>,
        tensor_name: &str,
    ) -> Result<Self> {
        Ok(Self::Fitq1Lazy(Fitq1LazyLinear::from_file_ref(
            file,
            tensor_name,
        )?))
    }

    /// 지연 FITQ 1.0 백엔드의 디코드 횟수(다른 variant면 `None`).
    pub fn fitq_lazy_decode_count(&self) -> Option<u64> {
        match self {
            Self::Fitq1Lazy(l) => Some(l.decode_count()),
            _ => None,
        }
    }
}

impl Gemma4Linear for Gemma4LinearBackend {
    fn in_features(&self) -> usize {
        match self {
            Self::DenseF32(l) => l.in_features(),
            Self::Fitq1(l) => l.in_features(),
            Self::Fitq1Lazy(l) => l.in_features(),
        }
    }

    fn out_features(&self) -> usize {
        match self {
            Self::DenseF32(l) => l.out_features(),
            Self::Fitq1(l) => l.out_features(),
            Self::Fitq1Lazy(l) => l.out_features(),
        }
    }

    fn matvec_f32(&self, x: &[f32], out: &mut [f32]) {
        match self {
            Self::DenseF32(l) => l.matvec_f32(x, out),
            Self::Fitq1(l) => l.matvec_f32(x, out),
            Self::Fitq1Lazy(l) => l.matvec_f32(x, out),
        }
    }

    fn row_f32(&self, row: usize, out: &mut [f32]) {
        match self {
            Self::DenseF32(l) => l.row_f32(row, out),
            Self::Fitq1(l) => l.row_f32(row, out),
            Self::Fitq1Lazy(l) => l.row_f32(row, out),
        }
    }
}

// ---------------------------------------------------------------------------
// 텐서 이름 매핑 + 검증기
// ---------------------------------------------------------------------------

/// 텐서 이름·shape 검증 결과.
#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub struct TensorNameCheck {
    pub missing: Vec<String>,
    pub shape_mismatches: Vec<(String, Vec<usize>, Vec<usize>)>,
}

impl TensorNameCheck {
    pub fn is_ok(&self) -> bool {
        self.missing.is_empty() && self.shape_mismatches.is_empty()
    }
}

/// `Gemma4Config`에서 모든 텍스트/언어모델 텐서 이름과 기대 shape를 생성한다.
#[derive(Debug, Clone, Copy)]
pub struct Gemma4TensorNames<'a> {
    cfg: &'a Gemma4Config,
}

impl<'a> Gemma4TensorNames<'a> {
    pub fn new(cfg: &'a Gemma4Config) -> Self {
        Self { cfg }
    }

    pub fn embedding(&self) -> String {
        format!("{TEXT_PREFIX}embed_tokens.weight")
    }

    pub fn embedding_per_layer(&self) -> Option<String> {
        (self.cfg.hidden_size_per_layer_input > 0)
            .then(|| format!("{TEXT_PREFIX}embed_tokens_per_layer.weight"))
    }

    pub fn per_layer_model_projection(&self) -> Option<String> {
        (self.cfg.hidden_size_per_layer_input > 0)
            .then(|| format!("{TEXT_PREFIX}per_layer_model_projection.weight"))
    }

    pub fn per_layer_projection_norm(&self) -> Option<String> {
        (self.cfg.hidden_size_per_layer_input > 0)
            .then(|| format!("{TEXT_PREFIX}per_layer_projection_norm.weight"))
    }

    pub fn final_norm(&self) -> String {
        format!("{TEXT_PREFIX}norm.weight")
    }

    pub fn lm_head(&self) -> String {
        "lm_head.weight".to_string()
    }

    /// 해당 층이 KV 공유 소비층인지(E2B/E4B 뒤쪽 층).
    pub fn is_kv_shared_consumer(&self, layer: usize) -> bool {
        self.cfg.num_kv_shared_layers > 0
            && layer >= self.cfg.num_hidden_layers.saturating_sub(self.cfg.num_kv_shared_layers)
    }

    pub fn layer_head_dim(&self, layer: usize) -> usize {
        if self.cfg.is_global_layer(layer) {
            self.cfg.global_head_dim
        } else {
            self.cfg.head_dim
        }
    }

    pub fn layer_kv_heads(&self, layer: usize) -> usize {
        if self.cfg.is_global_layer(layer) {
            self.cfg.global_kv_heads()
        } else {
            self.cfg.num_key_value_heads
        }
    }

    /// 소비층은 `use_double_wide_mlp`가 켜진 variant에서 MLP 폭이 2배다.
    pub fn layer_mlp_intermediate(&self, layer: usize) -> usize {
        if self.cfg.use_double_wide_mlp && self.is_kv_shared_consumer(layer) {
            self.cfg.intermediate_size * 2
        } else {
            self.cfg.intermediate_size
        }
    }

    /// Global + `attention_k_eq_v` 층은 V 투영 가중치가 없다(원본 HF/FITQ 모두).
    pub fn layer_has_v_proj(&self, layer: usize) -> bool {
        !(self.cfg.is_global_layer(layer) && self.cfg.attention_k_eq_v)
    }

    /// 전체 기대 텐서 이름→shape 맵을 생성한다.
    pub fn expected_tensors(&self, format: TensorFormat) -> BTreeMap<String, Vec<usize>> {
        let mut out = BTreeMap::new();
        let h = self.cfg.hidden_size;

        out.insert(
            self.embedding(),
            vec![self.cfg.vocab_size, h],
        );
        if let Some(name) = self.embedding_per_layer() {
            out.insert(
                name,
                vec![
                    self.cfg.vocab_size_per_layer_input,
                    self.cfg.num_hidden_layers * self.cfg.hidden_size_per_layer_input,
                ],
            );
        }
        if let Some(name) = self.per_layer_model_projection() {
            out.insert(
                name,
                vec![
                    self.cfg.num_hidden_layers * self.cfg.hidden_size_per_layer_input,
                    h,
                ],
            );
        }
        if let Some(name) = self.per_layer_projection_norm() {
            out.insert(
                name,
                vec![self.cfg.hidden_size_per_layer_input],
            );
        }
        out.insert(self.final_norm(), vec![h]);
        if !self.cfg.tie_word_embeddings || format == TensorFormat::Fitq1 {
            out.insert(self.lm_head(), vec![self.cfg.vocab_size, h]);
        }

        for layer in 0..self.cfg.num_hidden_layers {
            self.push_layer_tensors(&mut out, layer, format);
        }
        out
    }

    /// 특정 층의 기대 텐서 map만 생성한다(범위 밖이면 에러).
    pub fn layer_tensors(
        &self,
        layer: usize,
        format: TensorFormat,
    ) -> Result<BTreeMap<String, Vec<usize>>> {
        if layer >= self.cfg.num_hidden_layers {
            return Err(invalid(format!(
                "layer {layer} >= num_hidden_layers {}",
                self.cfg.num_hidden_layers
            )));
        }
        let mut out = BTreeMap::new();
        self.push_layer_tensors(&mut out, layer, format);
        Ok(out)
    }

    fn push_layer_tensors(
        &self,
        out: &mut BTreeMap<String, Vec<usize>>,
        layer: usize,
        format: TensorFormat,
    ) {
        let h = self.cfg.hidden_size;
        let prefix = format!("{LAYER_PREFIX}{layer}.");
        let head_dim = self.layer_head_dim(layer);
        let kv_heads = self.layer_kv_heads(layer);
        let q_dim = self.cfg.num_attention_heads * head_dim;
        let kv_dim = kv_heads * head_dim;
        let inter = self.layer_mlp_intermediate(layer);

        // 4중 pre/post norm + layer_scalar.
        out.insert(format!("{prefix}input_layernorm.weight"), vec![h]);
        out.insert(format!("{prefix}post_attention_layernorm.weight"), vec![h]);
        out.insert(
            format!("{prefix}pre_feedforward_layernorm.weight"),
            vec![h],
        );
        out.insert(
            format!("{prefix}post_feedforward_layernorm.weight"),
            vec![h],
        );
        out.insert(format!("{prefix}layer_scalar"), vec![1]);

        // 어텐션(QK norm 가중치, V norm은 parameter-free라 텐서 없음).
        out.insert(format!("{prefix}self_attn.q_proj.weight"), vec![q_dim, h]);
        out.insert(
            format!("{prefix}self_attn.q_norm.weight"),
            vec![head_dim],
        );
        // KV 공유 소비층은 원본 HF 체크포인트에도 k/v 가중치가 존재하지만
        // (`_keys_to_ignore_on_load_unexpected`) 실효 모델은 producer KV를 재사용한다.
        // 원본 텐서명 완전성을 위해 여기서는 파일에 존재하는 이름을 생성한다.
        out.insert(format!("{prefix}self_attn.k_proj.weight"), vec![kv_dim, h]);
        out.insert(
            format!("{prefix}self_attn.k_norm.weight"),
            vec![head_dim],
        );
        if self.layer_has_v_proj(layer) {
            out.insert(format!("{prefix}self_attn.v_proj.weight"), vec![kv_dim, h]);
        }
        out.insert(format!("{prefix}self_attn.o_proj.weight"), vec![h, q_dim]);

        // 조밀 GeGLU MLP.
        out.insert(
            format!("{prefix}mlp.gate_proj.weight"),
            vec![inter, h],
        );
        out.insert(format!("{prefix}mlp.up_proj.weight"), vec![inter, h]);
        out.insert(
            format!("{prefix}mlp.down_proj.weight"),
            vec![h, inter],
        );

        // PLE(E4B/E2B).
        if self.cfg.hidden_size_per_layer_input > 0 {
            let ple = self.cfg.hidden_size_per_layer_input;
            out.insert(
                format!("{prefix}per_layer_input_gate.weight"),
                vec![ple, h],
            );
            out.insert(
                format!("{prefix}per_layer_projection.weight"),
                vec![h, ple],
            );
            out.insert(format!("{prefix}post_per_layer_input_norm.weight"), vec![h]);
        }

        // 26B-A4B 병렬 Dense+MoE 블록.
        if self.cfg.enable_moe_block {
            let num_experts = self.cfg.num_experts.unwrap_or(0);
            let moe_inter = self.cfg.moe_intermediate_size.unwrap_or(0);
            out.insert(
                format!("{prefix}pre_feedforward_layernorm_2.weight"),
                vec![h],
            );
            out.insert(
                format!("{prefix}post_feedforward_layernorm_1.weight"),
                vec![h],
            );
            out.insert(
                format!("{prefix}post_feedforward_layernorm_2.weight"),
                vec![h],
            );
            out.insert(
                format!("{prefix}router.proj.weight"),
                vec![num_experts, h],
            );
            out.insert(format!("{prefix}router.scale"), vec![h]);
            out.insert(
                format!("{prefix}router.per_expert_scale"),
                vec![num_experts],
            );
            match format {
                TensorFormat::HfSafetensors => {
                    out.insert(
                        format!("{prefix}experts.gate_up_proj"),
                        vec![num_experts, 2 * moe_inter, h],
                    );
                    out.insert(
                        format!("{prefix}experts.down_proj"),
                        vec![num_experts, h, moe_inter],
                    );
                }
                TensorFormat::Fitq1 => {
                    for e in 0..num_experts {
                        out.insert(
                            format!("{prefix}experts.{e}.gate_up"),
                            vec![2 * moe_inter, h],
                        );
                        out.insert(
                            format!("{prefix}experts.{e}.down"),
                            vec![h, moe_inter],
                        );
                    }
                }
            }
        }
    }

    /// 텐서 이름 집합에 기대 텐서가 모두 있는지 검사한다(누락만 반환).
    pub fn missing_names<'b, I>(&self, format: TensorFormat, present: I) -> Vec<String>
    where
        I: IntoIterator<Item = &'b str>,
    {
        let present: BTreeSet<&str> = present.into_iter().collect();
        self.expected_tensors(format)
            .into_keys()
            .filter(|name| !present.contains(name.as_str()))
            .collect()
    }

    /// 이름+shape 맵을 검증한다.
    pub fn validate(
        &self,
        format: TensorFormat,
        present: &BTreeMap<String, Vec<usize>>,
    ) -> TensorNameCheck {
        let mut check = TensorNameCheck::default();
        for (name, expected_shape) in self.expected_tensors(format) {
            match present.get(&name) {
                None => check.missing.push(name),
                Some(actual) if *actual != expected_shape => {
                    check.shape_mismatches.push((name, expected_shape, actual.clone()));
                }
                Some(_) => {}
            }
        }
        check
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;
    use std::time::{SystemTime, UNIX_EPOCH};

    const CFG_31B: &str = include_str!("fixtures/gemma-4-31B-it.json");
    const CFG_26B: &str = include_str!("fixtures/gemma-4-26B-A4B-it.json");
    const CFG_12B: &str = include_str!("fixtures/gemma-4-12B-it.json");
    const CFG_E4B: &str = include_str!("fixtures/gemma-4-E4B-it.json");
    const CFG_E2B: &str = include_str!("fixtures/gemma-4-E2B-it.json");

    fn parse(json: &str) -> Gemma4Config {
        Gemma4Config::from_json_str(json).expect("gemma4 config parse")
    }

    /// 최소 FITQ 1.0 컨테이너(exact F32 텐서 1개)를 임시 파일로 만든다.
    fn write_tiny_fitq_f32(rows: usize, cols: usize, weight: &[f32]) -> std::path::PathBuf {
        let mut payload = Vec::with_capacity(weight.len() * 4);
        for v in weight {
            payload.extend_from_slice(&v.to_le_bytes());
        }
        let header_json = format!(
            concat!(
                "{{\"format\":\"FITQ\",\"version\":1,",
                "\"meta\":{{\"snapshot\":\"1.0\",\"weights_sha256\":\"{}\"}},",
                "\"tensors\":{{\"test.linear.weight\":{{",
                "\"kind\":\"exact\",\"dtype\":\"F32\",\"layer\":-1,\"role\":\"test\",",
                "\"shape\":[{},{}],\"parts\":{{\"data\":[0,{}]}}",
                "}}}}}}"
            ),
            "0".repeat(64),
            rows,
            cols,
            payload.len()
        );
        let mut header = header_json.into_bytes();
        while (16 + header.len()) % 64 != 0 {
            header.push(b' ');
        }
        let mut bytes = Vec::new();
        bytes.extend_from_slice(b"FITQ");
        bytes.extend_from_slice(&1u32.to_le_bytes());
        bytes.extend_from_slice(&(header.len() as u64).to_le_bytes());
        bytes.extend_from_slice(&header);
        bytes.extend_from_slice(&payload);

        let ns = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let path = std::env::temp_dir().join(format!(
            "gemma4_weights_test_{}_{}.fitq",
            std::process::id(),
            ns
        ));
        fs::write(&path, bytes).expect("write tiny fitq");
        path
    }

    #[test]
    fn tensor_names_match_official_hf_counts_and_key_tensors() {
        // 각 기대 개수는 공개 HF safetensors 헤더의 언어모델 텐서 수와 정확히 일치한다.
        // FITQ 1.0은 tied lm_head를 별도 저장(+1)하고 26B는 전문가 3D를 128쌍으로 분해한다.
        let cases: [(&str, usize, usize); 5] = [
            (CFG_31B, 832, 833),
            (CFG_26B, 657, 8278),
            (CFG_12B, 666, 667),
            (CFG_E4B, 719, 720),
            (CFG_E2B, 600, 601),
        ];
        for (idx, (json, expected_count, expected_fitq_count)) in cases.iter().enumerate() {
            let cfg = parse(json);
            let names = Gemma4TensorNames::new(&cfg);
            let hf = names.expected_tensors(TensorFormat::HfSafetensors);
            assert_eq!(hf.len(), *expected_count, "variant idx {idx} HF count");
            // tied lm_head는 HF 원본에 없고 FITQ 1.0에는 있다.
            assert!(!hf.contains_key("lm_head.weight"));
            let fitq = names.expected_tensors(TensorFormat::Fitq1);
            assert!(fitq.contains_key("lm_head.weight"));
            assert_eq!(
                fitq.len(),
                *expected_fitq_count,
                "variant idx {idx} FITQ count"
            );
            // 생성 맵 자체를 그대로 검증기에 통과시킨다.
            assert!(names.validate(TensorFormat::HfSafetensors, &hf).is_ok());
            assert!(names.validate(TensorFormat::Fitq1, &fitq).is_ok());
        }
    }

    #[test]
    fn tensor_names_encode_gemma4_architecture_specialties() {
        // 31B: SWA 50 + Global 10, Global k_eq_v => v_proj 없음, per-layer norm 4종.
        let cfg31 = parse(CFG_31B);
        let n31 = Gemma4TensorNames::new(&cfg31);
        let t31 = n31.expected_tensors(TensorFormat::HfSafetensors);
        assert!(!t31.contains_key("model.language_model.layers.5.self_attn.v_proj.weight"));
        assert!(t31.contains_key("model.language_model.layers.5.self_attn.k_proj.weight"));
        assert_eq!(
            t31["model.language_model.layers.5.self_attn.k_proj.weight"],
            vec![4 * 512, 5376]
        );
        assert_eq!(
            t31["model.language_model.layers.5.self_attn.q_norm.weight"],
            vec![512]
        );
        assert!(t31.contains_key("model.language_model.layers.5.layer_scalar"));
        assert!(t31.contains_key("model.language_model.layers.0.self_attn.v_proj.weight"));
        assert_eq!(
            t31["model.language_model.layers.0.mlp.down_proj.weight"],
            vec![5376, 21504]
        );

        // 26B-A4B: 병렬 Dense + 128E MoE, 3중 post-norm, FITQ 전문가 분해.
        let cfg26 = parse(CFG_26B);
        let n26 = Gemma4TensorNames::new(&cfg26);
        let hf26 = n26.expected_tensors(TensorFormat::HfSafetensors);
        for suffix in [
            "pre_feedforward_layernorm_2.weight",
            "post_feedforward_layernorm_1.weight",
            "post_feedforward_layernorm_2.weight",
            "router.proj.weight",
            "router.scale",
            "router.per_expert_scale",
        ] {
            assert!(
                hf26.contains_key(&format!("model.language_model.layers.0.{suffix}")),
                "missing {suffix}"
            );
        }
        assert_eq!(
            hf26["model.language_model.layers.0.experts.gate_up_proj"],
            vec![128, 2 * 704, 2816]
        );
        assert_eq!(
            hf26["model.language_model.layers.0.experts.down_proj"],
            vec![128, 2816, 704]
        );
        let fitq26 = n26.expected_tensors(TensorFormat::Fitq1);
        assert_eq!(
            fitq26["model.language_model.layers.0.experts.7.gate_up"],
            vec![1408, 2816]
        );
        assert_eq!(
            fitq26["model.language_model.layers.0.experts.7.down"],
            vec![2816, 704]
        );
        // 공개 FITQ 1.0 26B 논리 텐서 수(비전/signs 제외)와 정확히 일치.
        assert_eq!(fitq26.len(), 8278);
        // Global 층은 k_proj만 있고 v_proj가 없다.
        assert!(!fitq26.contains_key("model.language_model.layers.5.self_attn.v_proj.weight"));
        assert_eq!(
            fitq26["model.language_model.layers.5.self_attn.q_proj.weight"],
            vec![16 * 512, 2816]
        );
        assert_eq!(
            fitq26["model.language_model.layers.5.self_attn.k_proj.weight"],
            vec![2 * 512, 2816]
        );

        // 12B Unified: Dense, attention_k_eq_v=true => Global v_proj 없음.
        let cfg12 = parse(CFG_12B);
        let n12 = Gemma4TensorNames::new(&cfg12);
        let t12 = n12.expected_tensors(TensorFormat::Fitq1);
        assert!(!t12.contains_key("model.language_model.layers.5.self_attn.v_proj.weight"));
        assert_eq!(
            t12["model.language_model.layers.5.self_attn.k_proj.weight"],
            vec![512, 3840]
        );
        assert_eq!(t12["model.language_model.layers.0.mlp.up_proj.weight"], vec![15360, 3840]);

        // E4B: PLE 3종 per-layer + top-level, attention_k_eq_v=false => Global v_proj 있음.
        let cfg_e4 = parse(CFG_E4B);
        let n_e4 = Gemma4TensorNames::new(&cfg_e4);
        let t_e4 = n_e4.expected_tensors(TensorFormat::HfSafetensors);
        assert!(t_e4.contains_key("model.language_model.embed_tokens_per_layer.weight"));
        assert!(t_e4.contains_key("model.language_model.per_layer_model_projection.weight"));
        assert!(t_e4.contains_key("model.language_model.per_layer_projection_norm.weight"));
        assert!(t_e4.contains_key("model.language_model.layers.0.per_layer_input_gate.weight"));
        assert_eq!(
            t_e4["model.language_model.layers.0.per_layer_input_gate.weight"],
            vec![256, 2560]
        );
        assert!(t_e4.contains_key("model.language_model.layers.5.self_attn.v_proj.weight"));
        assert!(n_e4.is_kv_shared_consumer(24));
        assert!(!n_e4.is_kv_shared_consumer(23));

        // E2B: double-wide MLP는 KV 공유 소비층(>=15)에서 intermediate 2배.
        let cfg_e2 = parse(CFG_E2B);
        let n_e2 = Gemma4TensorNames::new(&cfg_e2);
        let t_e2 = n_e2.expected_tensors(TensorFormat::HfSafetensors);
        assert_eq!(
            t_e2["model.language_model.layers.14.mlp.up_proj.weight"],
            vec![6144, 1536]
        );
        assert_eq!(
            t_e2["model.language_model.layers.15.mlp.up_proj.weight"],
            vec![12288, 1536]
        );
        assert_eq!(
            t_e2["model.language_model.layers.34.mlp.down_proj.weight"],
            vec![1536, 12288]
        );
        assert_eq!(
            t_e2["model.language_model.layers.14.self_attn.k_proj.weight"],
            vec![512, 1536]
        );
        assert!(t_e2.contains_key("model.language_model.layers.14.self_attn.v_proj.weight"));
    }

    #[test]
    fn validator_reports_missing_and_shape_mismatch() {
        let cfg = parse(CFG_31B);
        let names = Gemma4TensorNames::new(&cfg);
        let mut present = names.expected_tensors(TensorFormat::HfSafetensors);
        let removed = "model.language_model.layers.0.self_attn.q_proj.weight".to_string();
        present.remove(&removed);
        present.insert(
            "model.language_model.layers.0.mlp.up_proj.weight".to_string(),
            vec![1, 2],
        );
        let check = names.validate(TensorFormat::HfSafetensors, &present);
        assert!(!check.is_ok());
        assert!(check.missing.contains(&removed));
        assert!(check
            .shape_mismatches
            .iter()
            .any(|(n, _, _)| n == "model.language_model.layers.0.mlp.up_proj.weight"));

        let expected = names.expected_tensors(TensorFormat::HfSafetensors);
        let names_only: Vec<&str> = expected
            .keys()
            .map(String::as_str)
            .filter(|n| *n != removed)
            .collect();
        let missing = names.missing_names(TensorFormat::HfSafetensors, names_only);
        assert_eq!(missing, vec![removed]);
        assert!(names.layer_tensors(60, TensorFormat::HfSafetensors).is_err());
    }

    /// 임의의 텐서 레코드/페이로드로 FITQ 1.0 컨테이너를 쓴다(테스트 전용).
    fn write_tiny_fitq_tensors(
        tensors: serde_json::Map<String, serde_json::Value>,
        payload: &[u8],
    ) -> std::path::PathBuf {
        let header_json = serde_json::json!({
            "format": "FITQ",
            "version": 1,
            "meta": {"snapshot": "1.0", "model": {"model_type": "gemma4"}},
            "tensors": tensors
        })
        .to_string();
        let mut header = header_json.into_bytes();
        while (16 + header.len()) % 64 != 0 {
            header.push(b' ');
        }
        let mut bytes = Vec::new();
        bytes.extend_from_slice(b"FITQ");
        bytes.extend_from_slice(&1u32.to_le_bytes());
        bytes.extend_from_slice(&(header.len() as u64).to_le_bytes());
        bytes.extend_from_slice(&header);
        bytes.extend_from_slice(payload);
        let ns = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let path = std::env::temp_dir().join(format!(
            "gemma4_weights_multi_{}_{}.fitq",
            std::process::id(),
            ns
        ));
        fs::write(&path, bytes).expect("write multi fitq");
        path
    }

    #[test]
    fn gemma4_linear_backend_dense_vs_fitq1_lazy_swap() {
        let rows = 3;
        let cols = 4;
        let weight = vec![
            0.5f32, -1.0, 2.0, 0.25, 1.5, 0.75, -0.5, 0.0, -2.0, 0.125, 3.0, 1.0,
        ];
        let x = vec![0.2f32, -0.4, 1.1, 0.7];

        let dense = Gemma4LinearBackend::from_dense_f32(rows, cols, weight.clone()).unwrap();
        let path = write_tiny_fitq_f32(rows, cols, &weight);
        let eager = Gemma4LinearBackend::from_fitq_file(&path, "test.linear.weight").unwrap();
        let lazy = Gemma4LinearBackend::from_fitq_lazy(
            Arc::new(FitqFileRef::open(&path).unwrap()),
            "test.linear.weight",
        )
        .unwrap();

        assert_eq!(lazy.fitq_lazy_decode_count(), Some(0));
        let mut y_dense = vec![0.0f32; rows];
        let mut y_eager = vec![0.0f32; rows];
        let mut y_lazy = vec![0.0f32; rows];
        dense.matvec_f32(&x, &mut y_dense);
        eager.matvec_f32(&x, &mut y_eager);
        lazy.matvec_f32(&x, &mut y_lazy);
        assert_eq!(y_dense, y_eager);
        assert_eq!(y_dense, y_lazy, "lazy matvec은 dense와 비트 동일");
        assert!(lazy.fitq_lazy_decode_count().unwrap() >= 1);

        let mut r_dense = vec![0.0f32; cols];
        let mut r_eager = vec![0.0f32; cols];
        let mut r_lazy = vec![0.0f32; cols];
        dense.row_f32(1, &mut r_dense);
        eager.row_f32(1, &mut r_eager);
        lazy.row_f32(1, &mut r_lazy);
        assert_eq!(r_dense, r_eager);
        assert_eq!(r_dense, r_lazy, "lazy row_f32는 dense와 비트 동일");
        let _ = fs::remove_file(&path);
    }

    #[test]
    fn gemma4_linear_lazy_streams_plain8_and_int8row_rows() {
        use ds_cuda::ops_ref::f32_to_f16_rne;

        let mut payload = Vec::new();
        let mut tensors = serde_json::Map::new();

        // plain8 [3,4], rot_out=1(행 구간 스트리밍 지원).
        let s_row_off = payload.len();
        for s in [0.5f32, 0.25, 1.0] {
            payload.extend_from_slice(&f32_to_f16_rne(s).to_le_bytes());
        }
        let plain8_srow_len = payload.len() - s_row_off;
        let u8_off = payload.len();
        payload.extend_from_slice(&[128u8, 132, 124, 130, 120, 140, 128, 122, 136, 126, 134, 118]);
        let plain8_u8_len = payload.len() - u8_off;
        tensors.insert(
            "test.plain8".to_string(),
            serde_json::json!({
                "kind": "plain8",
                "shape": [3, 4],
                "rot_in": 1,
                "rot_out": 1,
                "parts": {"s_row": [s_row_off, plain8_srow_len], "u8": [u8_off, plain8_u8_len]}
            }),
        );

        // int8row [2,3](행 시크 조회).
        let scale_off = payload.len();
        for s in [0.125f32, 0.5] {
            payload.extend_from_slice(&f32_to_f16_rne(s).to_le_bytes());
        }
        let int8_scale_len = payload.len() - scale_off;
        let int8_u8_off = payload.len();
        payload.extend_from_slice(&[128u8, 136, 120, 124, 132, 128]);
        let int8_u8_len = payload.len() - int8_u8_off;
        tensors.insert(
            "test.int8row".to_string(),
            serde_json::json!({
                "kind": "int8row",
                "shape": [2, 3],
                "parts": {"scale": [scale_off, int8_scale_len], "u8": [int8_u8_off, int8_u8_len]}
            }),
        );

        let path = write_tiny_fitq_tensors(tensors, &payload);
        let file = Arc::new(FitqFileRef::open(&path).unwrap());

        for (name, rows, cols) in [("test.plain8", 3, 4), ("test.int8row", 2, 3)] {
            let eager = Fitq1Linear::from_fitq_file(&path, name).unwrap();
            let lazy = Fitq1LazyLinear::from_file_ref(Arc::clone(&file), name).unwrap();
            assert_eq!(lazy.decode_count(), 0, "{name}: 헤더만 읽고 디코드 0회");
            let x: Vec<f32> = (0..cols).map(|i| 0.1 * (i as f32 + 1.0)).collect();
            let mut y_eager = vec![0.0f32; rows];
            let mut y_lazy = vec![0.0f32; rows];
            eager.matvec_f32(&x, &mut y_eager);
            lazy.matvec_f32(&x, &mut y_lazy);
            assert_eq!(y_eager, y_lazy, "{name}: lazy vs eager matvec 비트 동일");
            assert!(lazy.decode_count() >= 1);
            for r in 0..rows {
                let mut re = vec![0.0f32; cols];
                let mut rl = vec![0.0f32; cols];
                eager.row_f32(r, &mut re);
                lazy.row_f32(r, &mut rl);
                assert_eq!(re, rl, "{name}: row {r} lazy vs eager 비트 동일");
            }
        }
        let _ = fs::remove_file(&path);
    }

    #[test]
    fn gemma4_linear_backend_dense_vs_fitq1_swap() {
        // 3x4 행렬을 같은 값으로 DenseF32와 FITQ 1.0(exact F32) 백엔드에 넣고
        // matvec이 일치하는지 확인한다(상위 코드는 Gemma4Linear trait만 사용).
        let rows = 3;
        let cols = 4;
        let weight = vec![
            0.5f32, -1.0, 2.0, 0.25, 1.5, 0.75, -0.5, 0.0, -2.0, 0.125, 3.0, 1.0,
        ];
        let x = vec![0.2f32, -0.4, 1.1, 0.7];

        let dense = Gemma4LinearBackend::from_dense_f32(rows, cols, weight.clone()).unwrap();
        let path = write_tiny_fitq_f32(rows, cols, &weight);
        let fitq = Gemma4LinearBackend::from_fitq_file(&path, "test.linear.weight").unwrap();
        let _ = fs::remove_file(&path);

        assert_eq!(dense.in_features(), cols);
        assert_eq!(fitq.in_features(), cols);
        assert_eq!(dense.out_features(), rows);
        assert_eq!(fitq.out_features(), rows);

        let mut y_dense = vec![0.0f32; rows];
        let mut y_fitq = vec![0.0f32; rows];
        dense.matvec_f32(&x, &mut y_dense);
        fitq.matvec_f32(&x, &mut y_fitq);
        assert_eq!(y_dense, y_fitq);

        let mut expected = vec![0.0f32; rows];
        for r in 0..rows {
            for c in 0..cols {
                expected[r] += weight[r * cols + c] * x[c];
            }
        }
        for (a, b) in y_dense.iter().zip(expected.iter()) {
            assert!((a - b).abs() <= 1e-6);
        }
    }
}
