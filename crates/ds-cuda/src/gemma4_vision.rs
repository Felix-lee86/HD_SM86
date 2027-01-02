//! Gemma-4 27층 ViT Zero-VRAM 비전 인코더(GPU 스트리밍 실행기).
//!
//! `vision.safetensors`(BF16 356텐서, 26B/31B 공용)를 호스트 RAM에 보유하고,
//! 인코딩 1회 동안만 GPU 임시 워크스페이스를 RAII로 할당해 레이어별 가중치를
//! H2D→cuBLAS FP16 Tensor Core GEMM→전용 커널로 처리한 뒤 함수 종료 시 전부 해제한다
//! (상주 VRAM `+0 B`).
//!
//! 공식 수학은 `transformers.models.gemma4.modeling_gemma4.Gemma4VisionModel`과 100% 일치한다:
//! - patch_embed: `2*(x-0.5)` → `input_proj`(no bias) + `pos_table[0,x] + pos_table[1,y]`
//! - 27층: Gemma4RMSNorm ×4(input/post_attn/pre_ff/post_ff), q/k/v_norm(weight/v는 무가중),
//!   2D RoPE(각 축 독립 18주파수, theta=100), attention scaling=1.0, gelu_pytorch_tanh MLP
//! - pooler: 3×3 위치 평균 × `sqrt(1152)` → standardize `(h - std_bias) * std_scale`
//! - embed_vision: 무가중 RMSNorm → `embedding_projection`(text_hidden 자동 감지)

use std::collections::HashMap;
use std::ffi::c_void;
use std::fs;
use std::path::Path;
use std::time::Instant;

use crate::cubin_registry::{embedded_cubin, validate_cubin};
use crate::cublas_bf16::CublasBf16;
use crate::driver::{CudaDriver, CudaStream, DeviceBuf, CU_STREAM_NON_BLOCKING};
use crate::gemma4_kernels::kargs;
use crate::ops_ref::{bf16_to_f32, f32_to_bf16_rne};

/// Gemma-4 비전 cubin stem.
pub const GEMMA4_VISION_STEM: &str = "gemma4_vision_sm86";
pub const G4V_DEPTH: usize = 27;
pub const G4V_HIDDEN: usize = 1152;
pub const G4V_INTER: usize = 4304;
pub const G4V_HEADS: usize = 16;
pub const G4V_HD: usize = 72;
pub const G4V_PATCH: usize = 16;
pub const G4V_POOL: usize = 3;
pub const G4V_POS_SIZE: usize = 10240;
pub const G4V_EPS: f32 = 1e-6;
pub const G4V_ROPE_THETA: f64 = 100.0;

/// Gemma-4 12B Unified Vision(`gemma4_unified_vision`, encoder-free) 상수.
pub const G4U_PATCH: usize = 48;
pub const G4U_PATCH_DIM: usize = G4U_PATCH * G4U_PATCH * 3; // 6912
pub const G4U_MM_DIM: usize = 3840;
pub const G4U_TEXT_HIDDEN: usize = 3840;
pub const G4U_POS_SIZE: usize = 1120;
/// `nn.LayerNorm` 기본값(PyTorch): `patch_ln1/patch_ln2/pos_norm`에 사용.
pub const G4U_LN_EPS: f32 = 1e-5;
/// `Gemma4UnifiedRMSNorm(with_scale=False)`의 `rms_norm_eps`.
pub const G4U_RMS_EPS: f32 = 1e-6;

/// ViT 어텐션 커널 선택(`DS_VISION_ATTN_MODE=fp16|scalar`, 기본 fp16).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Gemma4VisionAttnMode {
    Fp16,
    Scalar,
}

impl Gemma4VisionAttnMode {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Fp16 => "fp16",
            Self::Scalar => "scalar",
        }
    }
}

pub fn parse_gemma4_vision_attn_mode(v: Option<&str>) -> Gemma4VisionAttnMode {
    match v.map(|s| s.trim().to_ascii_lowercase()).as_deref() {
        Some("scalar") => Gemma4VisionAttnMode::Scalar,
        _ => Gemma4VisionAttnMode::Fp16,
    }
}

pub fn gemma4_vision_attn_mode() -> Gemma4VisionAttnMode {
    parse_gemma4_vision_attn_mode(std::env::var("DS_VISION_ATTN_MODE").ok().as_deref())
}

/// `vision.safetensors` 헤더로 자동 판별하는 비전 인코더 종류.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Gemma4VisionKind {
    /// 26B-A4B / 31B: 27층 SigLIP형 ViT + pooler + embed_vision.
    Vit27L,
    /// 12B Unified: 10텐서 encoder-free patch embedder + embedding_projection.
    Unified12B,
}

/// ViT 인코딩 결과.
#[derive(Clone, Debug)]
pub struct Gemma4VisionOutput {
    /// ViT27L: standardize 후 `[n_soft, 1152]`; Unified12B: pos_norm 후 `[n_soft, 3840]`.
    pub vision_tower_out: Vec<f32>,
    /// 임베딩 프로젝션 후 `[n_soft, text_hidden]`.
    pub embed_vision_out: Vec<f32>,
    pub n_soft: usize,
    pub text_hidden: usize,
    pub vit_ms: f64,
    pub attn_mode: &'static str,
}

/// Zero-VRAM Gemma-4 비전 실행기(호스트 RAM 가중치 보유, GPU 상주 0 B).
pub struct Gemma4VisionEncoder {
    data: Vec<u8>,
    spans: HashMap<String, (usize, usize)>,
    text_hidden: usize,
    depth: usize,
    kind: Gemma4VisionKind,
}

fn bf16_bytes_to_f32(bytes: &[u8]) -> Result<Vec<f32>, String> {
    if bytes.len() % 2 != 0 {
        return Err(format!("BF16 바이트 길이 홀수: {}", bytes.len()));
    }
    Ok(bytes
        .chunks_exact(2)
        .map(|c| bf16_to_f32(u16::from_le_bytes([c[0], c[1]])))
        .collect())
}

fn f32_to_bf16_bytes(values: &[f32], dst: &mut [u8]) -> Result<(), String> {
    if dst.len() != values.len() * 2 {
        return Err("BF16 출력 버퍼 길이 불일치".into());
    }
    for (i, &v) in values.iter().enumerate() {
        let b = f32_to_bf16_rne(v).to_le_bytes();
        dst[2 * i] = b[0];
        dst[2 * i + 1] = b[1];
    }
    Ok(())
}

/// PyTorch `nn.LayerNorm` FP32 row(편향 분산, eps).
fn layer_norm_row_f32(x: &[f32], w: &[f32], b: &[f32], eps: f32, out: &mut [f32]) {
    let n = x.len();
    let mean = x.iter().sum::<f32>() / n as f32;
    let var = x.iter().map(|&v| (v - mean) * (v - mean)).sum::<f32>() / n as f32;
    let inv = 1.0f32 / (var + eps).sqrt();
    for i in 0..n {
        out[i] = (x[i] - mean) * inv * w[i] + b[i];
    }
}

/// `Gemma4UnifiedRMSNorm(with_scale=False)` FP32 row.
fn rms_norm_noscale_row_f32(x: &[f32], eps: f32, out: &mut [f32]) {
    let n = x.len();
    let ms = x.iter().map(|&v| v * v).sum::<f32>() / n as f32;
    let inv = 1.0f32 / (ms + eps).sqrt();
    for i in 0..n {
        out[i] = x[i] * inv;
    }
}

/// 12B Unified 멀티모달 임베딩 출력용 3×3 교사 패치 병합.
/// `patches [S16,768]`(패치 내부 `[ph,pw,c]`)와 `(x,y)` 좌표 → `[S48,6912]`(48×48×3) + 병합 좌표.
fn merge_3x3_to_unified(
    patches: &[f32],
    pos_xy: &[(i32, i32)],
) -> Result<(Vec<f32>, Vec<(i32, i32)>), String> {
    if pos_xy.is_empty() || patches.len() != pos_xy.len() * 768 {
        return Err(format!(
            "패치 길이 불일치: {} != {}×768",
            patches.len(),
            pos_xy.len()
        ));
    }
    let mut max_x = 0usize;
    let mut max_y = 0usize;
    for &(x, y) in pos_xy {
        if x < 0 || y < 0 {
            return Err(format!("음수 패치 좌표({x},{y})는 지원하지 않습니다"));
        }
        max_x = max_x.max(x as usize);
        max_y = max_y.max(y as usize);
    }
    let cols = (max_x + 1) / 3;
    let rows = (max_y + 1) / 3;
    if cols == 0
        || rows == 0
        || (max_x + 1) % 3 != 0
        || (max_y + 1) % 3 != 0
        || pos_xy.len() != cols * rows * 9
    {
        return Err(format!(
            "3×3 병합 격자가 직사각형이 아닙니다: max=({max_x},{max_y}) n={}",
            pos_xy.len()
        ));
    }
    let n_soft = cols * rows;
    let mut merged = vec![0.0f32; n_soft * G4U_PATCH_DIM];
    let mut seen = vec![false; n_soft * 9];
    let mut merged_pos = Vec::with_capacity(n_soft);
    for my in 0..rows {
        for mx in 0..cols {
            merged_pos.push((mx as i32, my as i32));
        }
    }
    for (i, &(x, y)) in pos_xy.iter().enumerate() {
        let (x, y) = (x as usize, y as usize);
        let (mx, my) = (x / 3, y / 3);
        let cell = my * cols + mx;
        let slot = cell * 9 + (y % 3) * 3 + (x % 3);
        if seen[slot] {
            return Err(format!("중복 패치 좌표({x},{y})"));
        }
        seen[slot] = true;
        let src_patch = &patches[i * 768..(i + 1) * 768];
        let dst_patch = &mut merged[cell * G4U_PATCH_DIM..(cell + 1) * G4U_PATCH_DIM];
        let (rx, ry) = (x % 3, y % 3);
        for py in 0..16usize {
            for px in 0..16usize {
                let s = (py * 16 + px) * 3;
                let dr = ry * 16 + py;
                let dc = rx * 16 + px;
                let d = (dr * G4U_PATCH + dc) * 3;
                dst_patch[d..d + 3].copy_from_slice(&src_patch[s..s + 3]);
            }
        }
    }
    if seen.iter().any(|&v| !v) {
        return Err("3×3 병합에 누락된 교사 패치가 있습니다".into());
    }
    Ok((merged, merged_pos))
}

fn div_up(a: usize, b: usize) -> usize {
    a.div_ceil(b)
}

fn as_bytes<T>(s: &[T]) -> &[u8] {
    unsafe { std::slice::from_raw_parts(s.as_ptr().cast::<u8>(), std::mem::size_of_val(s)) }
}

fn as_bytes_mut<T>(s: &mut [T]) -> &mut [u8] {
    unsafe {
        std::slice::from_raw_parts_mut(s.as_mut_ptr().cast::<u8>(), std::mem::size_of_val(s))
    }
}

fn alloc<'a>(ctx: &'a CudaDriver, bytes: usize, what: &str) -> Result<DeviceBuf<'a>, String> {
    ctx.mem_alloc(bytes.max(1))
        .map_err(|e| format!("GPU 임시 버퍼 할당 실패({what}, {bytes} B): {e}"))
}

fn h2d(
    ctx: &CudaDriver,
    dst: u64,
    src: &[u8],
    stream: &CudaStream<'_>,
    what: &str,
) -> Result<(), String> {
    ctx.memcpy_h2d_async_at(dst, src, stream)
        .map_err(|e| format!("H2D 복사 실패({what}, {} B): {e}", src.len()))
}

/// 공식 2D RoPE `cos/sin`(각 `[S, 36]`: 앞 18 = x축, 뒤 18 = y축 주파수).
/// `inv_freq[i] = 100^(-2i/36)` (i=0..17).
fn vision_rope_cos_sin(pos_xy: &[(i32, i32)]) -> (Vec<f32>, Vec<f32>) {
    let mut inv_freq = [0.0f64; 18];
    for (i, v) in inv_freq.iter_mut().enumerate() {
        *v = 1.0 / G4V_ROPE_THETA.powf((2 * i) as f64 / 36.0);
    }
    let s = pos_xy.len();
    let mut cos_t = vec![0.0f32; s * 36];
    let mut sin_t = vec![0.0f32; s * 36];
    for (i, &(x, y)) in pos_xy.iter().enumerate() {
        let base = i * 36;
        for d in 0..18 {
            let ax = x as f64 * inv_freq[d];
            let ay = y as f64 * inv_freq[d];
            cos_t[base + d] = ax.cos() as f32;
            sin_t[base + d] = ax.sin() as f32;
            cos_t[base + 18 + d] = ay.cos() as f32;
            sin_t[base + 18 + d] = ay.sin() as f32;
        }
    }
    (cos_t, sin_t)
}

/// 공식 pooler의 `kernel_idx = floor(x/3) + (max_x//3 + 1? 공식 max_x=(max+1))` 매핑.
/// 반환: (`pmap[n_soft*9]` = 각 soft 토큰의 9개 패치 인덱스, `n_soft`).
fn pool_map_from_positions(pos_xy: &[(i32, i32)]) -> Result<(Vec<i32>, usize), String> {
    if pos_xy.is_empty() {
        return Err("빈 패치 목록".into());
    }
    let mut max_x = 0i32;
    let mut max_y = 0i32;
    for &(x, y) in pos_xy {
        if x < 0 || y < 0 {
            return Err(format!("음수 패치 좌표({x},{y})는 단일 이미지 모드에서 지원하지 않습니다"));
        }
        max_x = max_x.max(x);
        max_y = max_y.max(y);
    }
    let k = G4V_POOL as i32;
    let cols = (max_x + 1) / k;
    let rows = (max_y + 1) / k;
    if cols <= 0 || rows <= 0 || (max_x + 1) % k != 0 || (max_y + 1) % k != 0 {
        return Err(format!(
            "pooler 좌표 범위가 {k}의 배수가 아닙니다: max_x={max_x}, max_y={max_y}"
        ));
    }
    let n_soft = (cols * rows) as usize;
    let mut slots: Vec<Vec<i32>> = vec![Vec::with_capacity(9); n_soft];
    for (i, &(x, y)) in pos_xy.iter().enumerate() {
        let idx = (x / k + cols * (y / k)) as usize;
        slots[idx].push(i as i32);
    }
    let mut pmap = Vec::with_capacity(n_soft * 9);
    for (o, slot) in slots.iter().enumerate() {
        if slot.len() != 9 {
            return Err(format!(
                "pooler 그룹 {o}의 패치 수가 9가 아닙니다: {}",
                slot.len()
            ));
        }
        pmap.extend_from_slice(slot);
    }
    Ok((pmap, n_soft))
}

impl Gemma4VisionEncoder {
    /// `<model_dir>/vision.safetensors`가 있으면 호스트 RAM으로 적재한다(없으면 `Ok(None)`).
    pub fn load(model_dir: &Path) -> Result<Option<Self>, String> {
        let path = model_dir.join("vision.safetensors");
        if !path.is_file() {
            return Ok(None);
        }
        let data = fs::read(&path).map_err(|e| format!("{} 읽기 실패: {e}", path.display()))?;
        if data.len() < 8 {
            return Err(format!("{} 헤더가 너무 짧습니다", path.display()));
        }
        let header_len = u64::from_le_bytes(data[0..8].try_into().unwrap()) as usize;
        let header_end = 8usize
            .checked_add(header_len)
            .filter(|&e| e <= data.len())
            .ok_or_else(|| format!("{} safetensors 헤더 길이 초과", path.display()))?;
        let header: serde_json::Value = serde_json::from_slice(&data[8..header_end])
            .map_err(|e| format!("{} 헤더 JSON 오류: {e}", path.display()))?;
        let obj = header
            .as_object()
            .ok_or_else(|| "safetensors 헤더가 객체가 아닙니다".to_string())?;
        let mut spans: HashMap<String, (usize, usize)> = HashMap::with_capacity(obj.len());
        for (k, v) in obj {
            if k == "__metadata__" {
                continue;
            }
            let dtype = v.get("dtype").and_then(|d| d.as_str()).unwrap_or("");
            if dtype != "BF16" {
                return Err(format!("{k}: BF16이 아닌 텐서({dtype})는 지원하지 않습니다"));
            }
            let offs = v
                .get("data_offsets")
                .and_then(|a| a.as_array())
                .filter(|a| a.len() == 2)
                .ok_or_else(|| format!("{k}: data_offsets 누락"))?;
            let (s, e) = (
                offs[0].as_u64().ok_or_else(|| format!("{k}: offset[0]"))? as usize,
                offs[1].as_u64().ok_or_else(|| format!("{k}: offset[1]"))? as usize,
            );
            if e < s || header_end + e > data.len() {
                return Err(format!("{k}: 텐서 범위 초과({s}..{e})"));
            }
            spans.insert(k.clone(), (header_end + s, e - s));
        }
        let is_unified = spans.contains_key("model.vision_embedder.patch_dense.weight")
            || spans.contains_key("model.vision_embedder.patch_ln1.weight");
        let (kind, text_hidden, depth) = if is_unified {
            (Gemma4VisionKind::Unified12B, G4U_TEXT_HIDDEN, 0)
        } else {
            let emb = spans
                .get("model.embed_vision.embedding_projection.weight")
                .ok_or_else(|| "embedding_projection.weight 누락".to_string())?;
            if emb.1 % (G4V_HIDDEN * 2) != 0 {
                return Err(format!(
                    "embedding_projection.weight 크기({})가 1152*b2의 배수가 아닙니다",
                    emb.1
                ));
            }
            (Gemma4VisionKind::Vit27L, emb.1 / (G4V_HIDDEN * 2), G4V_DEPTH)
        };
        let enc = Self {
            data,
            spans,
            text_hidden,
            depth,
            kind,
        };
        enc.validate_tensors()?;
        Ok(Some(enc))
    }

    fn validate_tensors(&self) -> Result<(), String> {
        let need = |name: &str, elems: usize| -> Result<(), String> {
            let (_, len) = self
                .spans
                .get(name)
                .ok_or_else(|| format!("vision.safetensors 텐서 누락: {name}"))?;
            if *len != elems * 2 {
                return Err(format!("{name}: 크기 {} != {} (BF16)", *len, elems * 2));
            }
            Ok(())
        };
        match self.kind {
            Gemma4VisionKind::Vit27L => {
                need("model.vision_tower.patch_embedder.input_proj.weight", G4V_HIDDEN * 768)?;
                need(
                    "model.vision_tower.patch_embedder.position_embedding_table",
                    2 * G4V_POS_SIZE * G4V_HIDDEN,
                )?;
                need("model.vision_tower.std_bias", G4V_HIDDEN)?;
                need("model.vision_tower.std_scale", G4V_HIDDEN)?;
                need(
                    "model.embed_vision.embedding_projection.weight",
                    self.text_hidden * G4V_HIDDEN,
                )?;
                for l in 0..self.depth {
                    let p = format!("model.vision_tower.encoder.layers.{l}");
                    need(&format!("{p}.input_layernorm.weight"), G4V_HIDDEN)?;
                    need(&format!("{p}.post_attention_layernorm.weight"), G4V_HIDDEN)?;
                    need(&format!("{p}.pre_feedforward_layernorm.weight"), G4V_HIDDEN)?;
                    need(&format!("{p}.post_feedforward_layernorm.weight"), G4V_HIDDEN)?;
                    need(&format!("{p}.self_attn.q_norm.weight"), G4V_HD)?;
                    need(&format!("{p}.self_attn.k_norm.weight"), G4V_HD)?;
                    need(&format!("{p}.self_attn.q_proj.linear.weight"), G4V_HIDDEN * G4V_HIDDEN)?;
                    need(&format!("{p}.self_attn.k_proj.linear.weight"), G4V_HIDDEN * G4V_HIDDEN)?;
                    need(&format!("{p}.self_attn.v_proj.linear.weight"), G4V_HIDDEN * G4V_HIDDEN)?;
                    need(&format!("{p}.self_attn.o_proj.linear.weight"), G4V_HIDDEN * G4V_HIDDEN)?;
                    need(&format!("{p}.mlp.gate_proj.linear.weight"), G4V_INTER * G4V_HIDDEN)?;
                    need(&format!("{p}.mlp.up_proj.linear.weight"), G4V_INTER * G4V_HIDDEN)?;
                    need(&format!("{p}.mlp.down_proj.linear.weight"), G4V_HIDDEN * G4V_INTER)?;
                }
            }
            Gemma4VisionKind::Unified12B => {
                need("model.vision_embedder.patch_ln1.weight", G4U_PATCH_DIM)?;
                need("model.vision_embedder.patch_ln1.bias", G4U_PATCH_DIM)?;
                need(
                    "model.vision_embedder.patch_dense.weight",
                    G4U_MM_DIM * G4U_PATCH_DIM,
                )?;
                need("model.vision_embedder.patch_dense.bias", G4U_MM_DIM)?;
                need("model.vision_embedder.patch_ln2.weight", G4U_MM_DIM)?;
                need("model.vision_embedder.patch_ln2.bias", G4U_MM_DIM)?;
                need(
                    "model.vision_embedder.pos_embedding",
                    G4U_POS_SIZE * 2 * G4U_MM_DIM,
                )?;
                need("model.vision_embedder.pos_norm.weight", G4U_MM_DIM)?;
                need("model.vision_embedder.pos_norm.bias", G4U_MM_DIM)?;
                need(
                    "model.embed_vision.embedding_projection.weight",
                    self.text_hidden * G4U_MM_DIM,
                )?;
            }
        }
        Ok(())
    }

    pub fn kind(&self) -> Gemma4VisionKind {
        self.kind
    }

    pub fn text_hidden(&self) -> usize {
        self.text_hidden
    }

    pub fn depth(&self) -> usize {
        self.depth
    }

    fn tensor(&self, name: &str) -> Result<&[u8], String> {
        let (off, len) = self
            .spans
            .get(name)
            .ok_or_else(|| format!("vision 텐서 누락: {name}"))?;
        Ok(&self.data[*off..*off + *len])
    }

    /// RGB f32(0..255) 이미지(`rgb_w × rgb_h × 3`, HWC) → 패치 추출 후 인코딩.
    pub fn encode_rgb_f32(
        &self,
        ctx: &CudaDriver,
        cublas: &CublasBf16,
        rgb_w: usize,
        rgb_h: usize,
        rgb_f32_0_255: &[f32],
    ) -> Result<Gemma4VisionOutput, String> {
        if rgb_w == 0 || rgb_h == 0 {
            return Err("RGB 크기가 0입니다".into());
        }
        if rgb_f32_0_255.len() != rgb_w * rgb_h * 3 {
            return Err(format!(
                "RGB 길이 불일치: {} != {}",
                rgb_f32_0_255.len(),
                rgb_w * rgb_h * 3
            ));
        }
        if self.kind == Gemma4VisionKind::Unified12B {
            if rgb_w % G4U_PATCH != 0 || rgb_h % G4U_PATCH != 0 {
                return Err(format!(
                    "RGB 크기는 48의 배수여야 합니다: {rgb_w}x{rgb_h}"
                ));
            }
            let gw = rgb_w / G4U_PATCH;
            let gh = rgb_h / G4U_PATCH;
            let s = gw * gh;
            let mut patches = vec![0.0f32; s * G4U_PATCH_DIM];
            let mut pos_xy = Vec::with_capacity(s);
            for gy in 0..gh {
                for gx in 0..gw {
                    let pidx = gy * gw + gx;
                    let dst = &mut patches[pidx * G4U_PATCH_DIM..(pidx + 1) * G4U_PATCH_DIM];
                    for py in 0..G4U_PATCH {
                        let y = gy * G4U_PATCH + py;
                        for px in 0..G4U_PATCH {
                            let x = gx * G4U_PATCH + px;
                            let src = (y * rgb_w + x) * 3;
                            let o = (py * G4U_PATCH + px) * 3;
                            dst[o] = rgb_f32_0_255[src] / 255.0;
                            dst[o + 1] = rgb_f32_0_255[src + 1] / 255.0;
                            dst[o + 2] = rgb_f32_0_255[src + 2] / 255.0;
                        }
                    }
                    pos_xy.push((gx as i32, gy as i32));
                }
            }
            return self.encode_unified_patches_f32(ctx, cublas, &patches, &pos_xy);
        }
        if rgb_w % G4V_PATCH != 0 || rgb_h % G4V_PATCH != 0 {
            return Err(format!(
                "RGB 크기는 16의 배수여야 합니다: {rgb_w}x{rgb_h}"
            ));
        }
        let gw = rgb_w / G4V_PATCH;
        let gh = rgb_h / G4V_PATCH;
        let s = gw * gh;
        let mut patches = vec![0.0f32; s * 768];
        let mut pos_xy = Vec::with_capacity(s);
        for gy in 0..gh {
            for gx in 0..gw {
                let pidx = gy * gw + gx;
                let dst = &mut patches[pidx * 768..(pidx + 1) * 768];
                for py in 0..G4V_PATCH {
                    let y = gy * G4V_PATCH + py;
                    for px in 0..G4V_PATCH {
                        let x = gx * G4V_PATCH + px;
                        let src = (y * rgb_w + x) * 3;
                        let o = (py * G4V_PATCH + px) * 3;
                        dst[o] = rgb_f32_0_255[src] / 255.0;
                        dst[o + 1] = rgb_f32_0_255[src + 1] / 255.0;
                        dst[o + 2] = rgb_f32_0_255[src + 2] / 255.0;
                    }
                }
                pos_xy.push((gx as i32, gy as i32));
            }
        }
        self.encode_patches_f32(ctx, cublas, &patches, &pos_xy)
    }

    /// 패치 `[S, 768]` f32(`[0,1]`) 및 `(x,y)` 좌표 목록 → ViT + embed_vision 인코딩.
    pub fn encode_patches_f32(
        &self,
        ctx: &CudaDriver,
        cublas: &CublasBf16,
        patches_0_1: &[f32],
        pos_xy: &[(i32, i32)],
    ) -> Result<Gemma4VisionOutput, String> {
        if self.kind == Gemma4VisionKind::Unified12B {
            let (merged, merged_pos) = merge_3x3_to_unified(patches_0_1, pos_xy)?;
            return self.encode_unified_patches_f32(ctx, cublas, &merged, &merged_pos);
        }
        let s = pos_xy.len();
        if s == 0 || patches_0_1.len() != s * 768 {
            return Err(format!(
                "패치 길이 불일치: {} != {}×768",
                patches_0_1.len(),
                s
            ));
        }
        let (pmap, n_soft) = pool_map_from_positions(pos_xy)?;
        let (cos_h, sin_h) = vision_rope_cos_sin(pos_xy);
        let pos_flat: Vec<i32> = pos_xy.iter().flat_map(|&(x, y)| [x, y]).collect();
        let mode = gemma4_vision_attn_mode();
        let text_hidden = self.text_hidden;

        let cubin = embedded_cubin(GEMMA4_VISION_STEM)
            .ok_or_else(|| format!("cubin 누락: {GEMMA4_VISION_STEM}"))?;
        validate_cubin(cubin).map_err(|e| format!("cubin 검증 실패: {e}"))?;
        let module = ctx
            .module_load_data(cubin)
            .map_err(|e| format!("모듈 로드 실패: {e}"))?;
        let stream = ctx
            .stream_create(CU_STREAM_NON_BLOCKING)
            .map_err(|e| format!("스트림 생성 실패: {e}"))?;

        let t0 = Instant::now();

        // ── GPU 임시 워크스페이스(RAII: 함수 종료 시 전부 해제 → 상주 VRAM +0) ──
        let d_hidden = alloc(ctx, s * G4V_HIDDEN * 4, "hidden_f32")?;
        let d_x = alloc(ctx, s * G4V_HIDDEN * 2, "x_f16")?;
        let d_a = alloc(ctx, s * G4V_HIDDEN * 2, "attn_out_f16")?;
        let d_tmp = alloc(ctx, s * G4V_INTER * 4, "tmp_f32")?;
        let d_up = alloc(ctx, s * G4V_INTER * 4, "up_f32")?;
        let d_act = alloc(ctx, s * G4V_INTER * 2, "act_f16")?;
        let d_q = alloc(ctx, s * G4V_HIDDEN * 2, "Q_f16")?;
        let d_k = alloc(ctx, s * G4V_HIDDEN * 2, "K_f16")?;
        let d_v = alloc(ctx, s * G4V_HIDDEN * 2, "V_f16")?;
        let d_cos = alloc(ctx, s * 36 * 4, "cos")?;
        let d_sin = alloc(ctx, s * 36 * 4, "sin")?;
        let d_posxy = alloc(ctx, s * 2 * 4, "pos_xy")?;
        let d_pos_table = alloc(ctx, 2 * G4V_POS_SIZE * G4V_HIDDEN * 2, "pos_table")?;
        let d_pmap = alloc(ctx, pmap.len() * 4, "pool_map")?;
        let w_bytes_max = text_hidden.max(G4V_INTER) * G4V_HIDDEN * 2;
        let d_wbf = alloc(ctx, w_bytes_max, "w_bf16")?;
        let d_wf16 = alloc(ctx, w_bytes_max, "w_f16")?;
        let d_qnw = alloc(ctx, G4V_HD * 2, "q_norm_w")?;
        let d_knw = alloc(ctx, G4V_HD * 2, "k_norm_w")?;
        let d_normw = alloc(ctx, G4V_HIDDEN * 2, "norm_w")?;
        let d_bias = alloc(ctx, G4V_HIDDEN * 2, "std_bias")?;
        let d_scale = alloc(ctx, G4V_HIDDEN * 2, "std_scale")?;
        let d_vt = alloc(ctx, n_soft * G4V_HIDDEN * 4, "vision_tower_out")?;
        let d_emb = alloc(ctx, n_soft * text_hidden * 4, "embed_vision_out")?;

        let launch = |name: &str,
                      grid: [u32; 3],
                      block: u32,
                      p: &mut [*mut std::ffi::c_void]|
         -> Result<(), String> {
            let f = module
                .function(name)
                .map_err(|e| format!("커널 조회 실패({name}): {e}"))?;
            // SAFETY: 인자 배열은 커널 ABI에 맞는 유효한 스택 변수 주소들이다.
            unsafe {
                f.launch_raw(grid, [block, 1, 1], 0, &stream, p.as_mut_ptr(), std::ptr::null_mut())
            }
            .map_err(|e| format!("커널 실행 실패({name}): {e}"))
        };

        let load_f16_weight = |name: &str, rows: usize, cols: usize| -> Result<(), String> {
            let bytes = self.tensor(name)?;
            let elems = rows * cols;
            if bytes.len() != elems * 2 {
                return Err(format!("{name}: 크기 {} != {}", bytes.len(), elems * 2));
            }
            h2d(ctx, d_wbf.as_raw(), bytes, &stream, name)?;
            let mut src = d_wbf.as_raw();
            let mut dst = d_wf16.as_raw();
            let mut total = elems as i32;
            let mut p = kargs![src, dst, total];
            launch(
                "g4v_bf16_to_f16",
                [div_up(elems, 256) as u32, 1, 1],
                256,
                &mut p,
            )?;
            let _ = (&mut src, &mut dst, &mut total);
            Ok(())
        };

        // 0) PatchEmbed
        let patches_bytes = as_bytes(patches_0_1);
        h2d(ctx, d_tmp.as_raw(), patches_bytes, &stream, "patches")?;
        {
            let mut src = d_tmp.as_raw();
            let mut dst = d_x.as_raw();
            let mut total = (s * 768) as i32;
            let mut p = kargs![src, dst, total];
            launch("g4v_patch_scale_f16", [div_up(s * 768, 256) as u32, 1, 1], 256, &mut p)?;
            let _ = (&mut src, &mut dst, &mut total);
        }
        load_f16_weight(
            "model.vision_tower.patch_embedder.input_proj.weight",
            G4V_HIDDEN,
            768,
        )?;
        unsafe {
            cublas
                .gemm_f16_row_nt(
                    s,
                    G4V_HIDDEN,
                    768,
                    d_x.as_raw() as *const u8,
                    d_wf16.as_raw() as *const u8,
                    d_hidden.as_raw() as *mut u8,
                    stream.handle(),
                )
                .map_err(|e| format!("patch_embed GEMM: {e}"))?;
        }
        h2d(
            ctx,
            d_pos_table.as_raw(),
            self.tensor("model.vision_tower.patch_embedder.position_embedding_table")?,
            &stream,
            "pos_table",
        )?;
        h2d(ctx, d_posxy.as_raw(), as_bytes(&pos_flat), &stream, "pos_xy")?;
        h2d(ctx, d_cos.as_raw(), as_bytes(&cos_h), &stream, "cos")?;
        h2d(ctx, d_sin.as_raw(), as_bytes(&sin_h), &stream, "sin")?;
        {
            let mut hid = d_hidden.as_raw();
            let mut tab = d_pos_table.as_raw();
            let mut xy = d_posxy.as_raw();
            let (mut si, mut di, mut psi) = (s as i32, G4V_HIDDEN as i32, G4V_POS_SIZE as i32);
            let mut p = kargs![hid, tab, xy, si, di, psi];
            launch(
                "g4v_add_pos_f32",
                [div_up(s * G4V_HIDDEN, 256) as u32, 1, 1],
                256,
                &mut p,
            )?;
            let _ = (&mut hid, &mut tab, &mut xy, &mut si, &mut di, &mut psi);
        }

        // 1) 27층 ViT
        let eps = G4V_EPS;
        let qkv_stride_bytes = s * G4V_HIDDEN * 4;
        let q_in_ptr = d_tmp.as_raw();
        let k_in_ptr = d_tmp.as_raw() + qkv_stride_bytes as u64;
        let v_in_ptr = d_tmp.as_raw() + 2 * qkv_stride_bytes as u64;
        for l in 0..self.depth {
            let pre = format!("model.vision_tower.encoder.layers.{l}");
            let rmsnorm = |stem: &str, input: u64, out: u64| -> Result<(), String> {
                let name = format!("{pre}.{stem}.weight");
                h2d(ctx, d_normw.as_raw(), self.tensor(&name)?, &stream, &name)?;
                let mut x = input;
                let mut w = d_normw.as_raw();
                let mut y = out;
                let (mut di, mut epsv) = (G4V_HIDDEN as i32, eps);
                let mut p = kargs![x, w, y, di, epsv];
                launch("g4v_rmsnorm_w_f16", [s as u32, 1, 1], 256, &mut p)?;
                let _ = (&mut x, &mut w, &mut y, &mut di, &mut epsv);
                Ok(())
            };

            // (a) input_layernorm → x_f16
            rmsnorm("input_layernorm", d_hidden.as_raw(), d_x.as_raw())?;

            // (b) Q/K/V 프로젝션 (각 [S,1152]) → tmp 3구간
            for (proj, dst_ptr) in [
                ("self_attn.q_proj.linear.weight", q_in_ptr),
                ("self_attn.k_proj.linear.weight", k_in_ptr),
                ("self_attn.v_proj.linear.weight", v_in_ptr),
            ] {
                load_f16_weight(&format!("{pre}.{proj}"), G4V_HIDDEN, G4V_HIDDEN)?;
                unsafe {
                    cublas
                        .gemm_f16_row_nt(
                            s,
                            G4V_HIDDEN,
                            G4V_HIDDEN,
                            d_x.as_raw() as *const u8,
                            d_wf16.as_raw() as *const u8,
                            dst_ptr as *mut u8,
                            stream.handle(),
                        )
                        .map_err(|e| format!("layer {l} {proj} GEMM: {e}"))?;
                }
            }
            for (name, dst) in [
                (format!("{pre}.self_attn.q_norm.weight"), d_qnw.as_raw()),
                (format!("{pre}.self_attn.k_norm.weight"), d_knw.as_raw()),
            ] {
                h2d(ctx, dst, self.tensor(&name)?, &stream, &name)?;
            }

            // (c) head별 RMSNorm + 2D RoPE → Q/K/V [16,S,72]
            {
                let mut qi = q_in_ptr;
                let mut ki = k_in_ptr;
                let mut vi = v_in_ptr;
                let mut wq = d_qnw.as_raw();
                let mut wk = d_knw.as_raw();
                let mut ct = d_cos.as_raw();
                let mut st = d_sin.as_raw();
                let mut oq = d_q.as_raw();
                let mut ok = d_k.as_raw();
                let mut ov = d_v.as_raw();
                let mut si = s as i32;
                let mut p = kargs![qi, ki, vi, wq, wk, ct, st, oq, ok, ov, si];
                launch(
                    "g4v_qkv_norm_rope_f16",
                    [G4V_HEADS as u32, s as u32, 1],
                    32,
                    &mut p,
                )?;
                let _ = (&mut qi, &mut ki, &mut vi, &mut wq, &mut wk, &mut ct, &mut st, &mut oq, &mut ok, &mut ov, &mut si);
            }

            // (d) Full bidirectional FlashAttention → a_f16 [S,1152]
            {
                let mut q = d_q.as_raw();
                let mut k = d_k.as_raw();
                let mut v = d_v.as_raw();
                let mut o = d_a.as_raw();
                let mut si = s as i32;
                let mut p = kargs![q, k, v, o, si];
                match mode {
                    Gemma4VisionAttnMode::Fp16 => launch(
                        "g4v_attn_hd72_tc_f16",
                        [div_up(s, 64) as u32, G4V_HEADS as u32, 1],
                        128,
                        &mut p,
                    )?,
                    Gemma4VisionAttnMode::Scalar => launch(
                        "g4v_attn_hd72_f16",
                        [G4V_HEADS as u32, div_up(s, 32) as u32, 1],
                        128,
                        &mut p,
                    )?,
                }
                let _ = (&mut q, &mut k, &mut v, &mut o, &mut si);
            }

            // (e) o_proj → tmp_f32 [S,1152], post_attention_layernorm → x_f16, hidden += x
            load_f16_weight(&format!("{pre}.self_attn.o_proj.linear.weight"), G4V_HIDDEN, G4V_HIDDEN)?;
            unsafe {
                cublas
                    .gemm_f16_row_nt(
                        s,
                        G4V_HIDDEN,
                        G4V_HIDDEN,
                        d_a.as_raw() as *const u8,
                        d_wf16.as_raw() as *const u8,
                        d_tmp.as_raw() as *mut u8,
                        stream.handle(),
                    )
                    .map_err(|e| format!("layer {l} o_proj GEMM: {e}"))?;
            }
            rmsnorm("post_attention_layernorm", d_tmp.as_raw(), d_x.as_raw())?;
            {
                let mut hid = d_hidden.as_raw();
                let mut y = d_x.as_raw();
                let mut total = (s * G4V_HIDDEN) as i32;
                let mut p = kargs![hid, y, total];
                launch(
                    "g4v_res_add_f16_f32",
                    [div_up(s * G4V_HIDDEN, 256) as u32, 1, 1],
                    256,
                    &mut p,
                )?;
                let _ = (&mut hid, &mut y, &mut total);
            }

            // (f) pre_feedforward_layernorm → x_f16
            rmsnorm("pre_feedforward_layernorm", d_hidden.as_raw(), d_x.as_raw())?;

            // (g) gate/up GEMM → tmp_f32 / up_f32
            load_f16_weight(&format!("{pre}.mlp.gate_proj.linear.weight"), G4V_INTER, G4V_HIDDEN)?;
            unsafe {
                cublas
                    .gemm_f16_row_nt(
                        s,
                        G4V_INTER,
                        G4V_HIDDEN,
                        d_x.as_raw() as *const u8,
                        d_wf16.as_raw() as *const u8,
                        d_tmp.as_raw() as *mut u8,
                        stream.handle(),
                    )
                    .map_err(|e| format!("layer {l} gate_proj GEMM: {e}"))?;
            }
            load_f16_weight(&format!("{pre}.mlp.up_proj.linear.weight"), G4V_INTER, G4V_HIDDEN)?;
            unsafe {
                cublas
                    .gemm_f16_row_nt(
                        s,
                        G4V_INTER,
                        G4V_HIDDEN,
                        d_x.as_raw() as *const u8,
                        d_wf16.as_raw() as *const u8,
                        d_up.as_raw() as *mut u8,
                        stream.handle(),
                    )
                    .map_err(|e| format!("layer {l} up_proj GEMM: {e}"))?;
            }
            // (h) gelu_tanh(gate) * up → act_f16
            {
                let mut g = d_tmp.as_raw();
                let mut u = d_up.as_raw();
                let mut o = d_act.as_raw();
                let mut total = (s * G4V_INTER) as i32;
                let mut p = kargs![g, u, o, total];
                launch(
                    "g4v_geglu_f16",
                    [div_up(s * G4V_INTER, 256) as u32, 1, 1],
                    256,
                    &mut p,
                )?;
                let _ = (&mut g, &mut u, &mut o, &mut total);
            }
            // (i) down_proj → tmp_f32 [S,1152]
            load_f16_weight(&format!("{pre}.mlp.down_proj.linear.weight"), G4V_HIDDEN, G4V_INTER)?;
            unsafe {
                cublas
                    .gemm_f16_row_nt(
                        s,
                        G4V_HIDDEN,
                        G4V_INTER,
                        d_act.as_raw() as *const u8,
                        d_wf16.as_raw() as *const u8,
                        d_tmp.as_raw() as *mut u8,
                        stream.handle(),
                    )
                    .map_err(|e| format!("layer {l} down_proj GEMM: {e}"))?;
            }
            // (j) post_feedforward_layernorm → x_f16, hidden += x
            rmsnorm("post_feedforward_layernorm", d_tmp.as_raw(), d_x.as_raw())?;
            {
                let mut hid = d_hidden.as_raw();
                let mut y = d_x.as_raw();
                let mut total = (s * G4V_HIDDEN) as i32;
                let mut p = kargs![hid, y, total];
                launch(
                    "g4v_res_add_f16_f32",
                    [div_up(s * G4V_HIDDEN, 256) as u32, 1, 1],
                    256,
                    &mut p,
                )?;
                let _ = (&mut hid, &mut y, &mut total);
            }
        }

        // 2) Pooler(3×3 평균 × sqrt(1152)) + Standardize → vision_tower_out
        h2d(ctx, d_bias.as_raw(), self.tensor("model.vision_tower.std_bias")?, &stream, "std_bias")?;
        h2d(ctx, d_scale.as_raw(), self.tensor("model.vision_tower.std_scale")?, &stream, "std_scale")?;
        h2d(ctx, d_pmap.as_raw(), as_bytes(&pmap), &stream, "pool_map")?;
        {
            let mut hid = d_hidden.as_raw();
            let mut map = d_pmap.as_raw();
            let mut sb = d_bias.as_raw();
            let mut ss = d_scale.as_raw();
            let mut out = d_vt.as_raw();
            let mut di = G4V_HIDDEN as i32;
            let mut inv_k2 = 1.0f32 / 9.0f32;
            let mut root = (G4V_HIDDEN as f32).sqrt();
            let mut p = kargs![hid, map, sb, ss, out, di, inv_k2, root];
            launch("g4v_pool_std_f32", [n_soft as u32, 1, 1], 256, &mut p)?;
            let _ = (&mut hid, &mut map, &mut sb, &mut ss, &mut out, &mut di, &mut inv_k2, &mut root);
        }

        // 3) EmbedVision: 무가중 RMSNorm(1152) → embedding_projection [text_hidden,1152]
        {
            let mut x = d_vt.as_raw();
            let mut y = d_x.as_raw();
            let (mut di, mut epsv) = (G4V_HIDDEN as i32, eps);
            let mut p = kargs![x, y, di, epsv];
            launch("g4v_rmsnorm_nw_f16", [n_soft as u32, 1, 1], 256, &mut p)?;
            let _ = (&mut x, &mut y, &mut di, &mut epsv);
        }
        load_f16_weight(
            "model.embed_vision.embedding_projection.weight",
            text_hidden,
            G4V_HIDDEN,
        )?;
        unsafe {
            cublas
                .gemm_f16_row_nt(
                    n_soft,
                    text_hidden,
                    G4V_HIDDEN,
                    d_x.as_raw() as *const u8,
                    d_wf16.as_raw() as *const u8,
                    d_emb.as_raw() as *mut u8,
                    stream.handle(),
                )
                .map_err(|e| format!("embedding_projection GEMM: {e}"))?;
        }

        // 4) D2H + 동기화
        let mut vision_tower_out = vec![0.0f32; n_soft * G4V_HIDDEN];
        let mut embed_vision_out = vec![0.0f32; n_soft * text_hidden];
        ctx.memcpy_d2h_async_at(as_bytes_mut(&mut vision_tower_out), d_vt.as_raw(), &stream)
            .map_err(|e| format!("D2H vision_tower: {e}"))?;
        ctx.memcpy_d2h_async_at(as_bytes_mut(&mut embed_vision_out), d_emb.as_raw(), &stream)
            .map_err(|e| format!("D2H embed_vision: {e}"))?;
        stream
            .synchronize()
            .map_err(|e| format!("스트림 동기화: {e}"))?;
        let vit_ms = t0.elapsed().as_secs_f64() * 1e3;
        Ok(Gemma4VisionOutput {
            vision_tower_out,
            embed_vision_out,
            n_soft,
            text_hidden,
            vit_ms,
            attn_mode: mode.as_str(),
        })
    }

    /// 12B Unified(patch `[S,6912]`, 위치 `(x,y)`)의 encoder-free 비전 임베딩.
    /// 공식 `Gemma4UnifiedVisionEmbedder`와 동일: LN1→Dense→LN2→+pos[x,0]+pos[y,1]→LN→RMSNorm→Linear.
    fn encode_unified_patches_f32(
        &self,
        ctx: &CudaDriver,
        cublas: &CublasBf16,
        patches_0_1: &[f32],
        pos_xy: &[(i32, i32)],
    ) -> Result<Gemma4VisionOutput, String> {
        let t0 = Instant::now();
        let s = pos_xy.len();
        if s == 0 || patches_0_1.len() != s * G4U_PATCH_DIM {
            return Err(format!(
                "Unified 패치 길이 불일치: {} != {}×{G4U_PATCH_DIM}",
                patches_0_1.len(),
                s
            ));
        }
        let mm = G4U_MM_DIM;
        let text_hidden = self.text_hidden;
        let ln1_w = bf16_bytes_to_f32(self.tensor("model.vision_embedder.patch_ln1.weight")?)?;
        let ln1_b = bf16_bytes_to_f32(self.tensor("model.vision_embedder.patch_ln1.bias")?)?;
        let dense_b = bf16_bytes_to_f32(self.tensor("model.vision_embedder.patch_dense.bias")?)?;
        let ln2_w = bf16_bytes_to_f32(self.tensor("model.vision_embedder.patch_ln2.weight")?)?;
        let ln2_b = bf16_bytes_to_f32(self.tensor("model.vision_embedder.patch_ln2.bias")?)?;
        let pos_norm_w = bf16_bytes_to_f32(self.tensor("model.vision_embedder.pos_norm.weight")?)?;
        let pos_norm_b = bf16_bytes_to_f32(self.tensor("model.vision_embedder.pos_norm.bias")?)?;
        for &(x, y) in pos_xy {
            if x < 0 || y < 0 || x as usize >= G4U_POS_SIZE || y as usize >= G4U_POS_SIZE {
                return Err(format!("Unified 위치({x},{y})가 pos_embedding 범위를 벗어남"));
            }
        }
        // 1) patch_ln1(host FP32) → BF16 (공식 module dtype과 동일)
        let mut row_ln1 = vec![0.0f32; G4U_PATCH_DIM];
        let mut a1 = vec![0u8; s * G4U_PATCH_DIM * 2];
        for r in 0..s {
            let x = &patches_0_1[r * G4U_PATCH_DIM..(r + 1) * G4U_PATCH_DIM];
            layer_norm_row_f32(x, &ln1_w, &ln1_b, G4U_LN_EPS, &mut row_ln1);
            f32_to_bf16_bytes(&row_ln1, &mut a1[r * G4U_PATCH_DIM * 2..(r + 1) * G4U_PATCH_DIM * 2])?;
        }
        let stream = ctx
            .stream_create(CU_STREAM_NON_BLOCKING)
            .map_err(|e| format!("Unified 스트림 생성 실패: {e}"))?;
        // 2) GPU 임시 버퍼(RAII; 영구 VRAM 0 B) — 가중치는 요청 동안만 H2D.
        let w_dense_bytes = G4U_MM_DIM * G4U_PATCH_DIM * 2;
        let w_proj_bytes = text_hidden * mm * 2;
        let d_w = alloc(ctx, w_dense_bytes.max(w_proj_bytes), "u12_weight")?;
        let a_bytes = s * G4U_PATCH_DIM * 2;
        let d_a = alloc(ctx, a_bytes.max(s * mm * 2), "u12_act_bf16")?;
        let d_c = alloc(ctx, s * mm * 4, "u12_out_f32")?;
        h2d(
            ctx,
            d_w.as_raw(),
            self.tensor("model.vision_embedder.patch_dense.weight")?,
            &stream,
            "u12_patch_dense",
        )?;
        h2d(ctx, d_a.as_raw(), &a1, &stream, "u12_a1")?;
        unsafe {
            cublas
                .gemm_bf16_row_nt(
                    s,
                    mm,
                    G4U_PATCH_DIM,
                    d_a.as_raw() as *const u8,
                    d_w.as_raw() as *const u8,
                    d_c.as_raw() as *mut u8,
                    true,
                    stream.handle(),
                )
                .map_err(|e| format!("Unified patch_dense GEMM: {e}"))?;
        }
        let mut dense_out = vec![0.0f32; s * mm];
        ctx.memcpy_d2h_async_at(as_bytes_mut(&mut dense_out), d_c.as_raw(), &stream)
            .map_err(|e| format!("Unified patch_dense D2H: {e}"))?;
        stream
            .synchronize()
            .map_err(|e| format!("Unified 스트림 동기화: {e}"))?;
        // 3) bias + patch_ln2 + factorized pos + pos_norm
        let pos_bytes = self.tensor("model.vision_embedder.pos_embedding")?;
        let pos_stride = G4U_MM_DIM * 2;
        let mut row_tmp = vec![0.0f32; mm];
        let mut vision_tower_out = vec![0.0f32; s * mm];
        for r in 0..s {
            for d in 0..mm {
                dense_out[r * mm + d] += dense_b[d];
            }
            let ln_in = &dense_out[r * mm..(r + 1) * mm];
            layer_norm_row_f32(ln_in, &ln2_w, &ln2_b, G4U_LN_EPS, &mut row_tmp);
            let (px, py) = pos_xy[r];
            let bx = (px as usize * 2) * pos_stride; // axis 0 = x
            let by = (py as usize * 2 + 1) * pos_stride; // axis 1 = y
            for d in 0..mm {
                let vx = u16::from_le_bytes([pos_bytes[bx + 2 * d], pos_bytes[bx + 2 * d + 1]]);
                let vy = u16::from_le_bytes([pos_bytes[by + 2 * d], pos_bytes[by + 2 * d + 1]]);
                row_tmp[d] += bf16_to_f32(vx) + bf16_to_f32(vy);
            }
            layer_norm_row_f32(
                &row_tmp,
                &pos_norm_w,
                &pos_norm_b,
                G4U_LN_EPS,
                &mut vision_tower_out[r * mm..(r + 1) * mm],
            );
        }
        // 4) RMSNorm(with_scale=False) → embedding_projection
        let mut a2 = vec![0u8; s * mm * 2];
        let mut norm_row = vec![0.0f32; mm];
        for r in 0..s {
            rms_norm_noscale_row_f32(&vision_tower_out[r * mm..(r + 1) * mm], G4U_RMS_EPS, &mut norm_row);
            f32_to_bf16_bytes(&norm_row, &mut a2[r * mm * 2..(r + 1) * mm * 2])?;
        }
        h2d(
            ctx,
            d_w.as_raw(),
            self.tensor("model.embed_vision.embedding_projection.weight")?,
            &stream,
            "u12_embedding_projection",
        )?;
        h2d(ctx, d_a.as_raw(), &a2, &stream, "u12_a2")?;
        unsafe {
            cublas
                .gemm_bf16_row_nt(
                    s,
                    text_hidden,
                    mm,
                    d_a.as_raw() as *const u8,
                    d_w.as_raw() as *const u8,
                    d_c.as_raw() as *mut u8,
                    true,
                    stream.handle(),
                )
                .map_err(|e| format!("Unified embedding_projection GEMM: {e}"))?;
        }
        let mut embed_vision_out = vec![0.0f32; s * text_hidden];
        ctx.memcpy_d2h_async_at(as_bytes_mut(&mut embed_vision_out), d_c.as_raw(), &stream)
            .map_err(|e| format!("Unified projection D2H: {e}"))?;
        stream
            .synchronize()
            .map_err(|e| format!("Unified 최종 동기화: {e}"))?;
        let vit_ms = t0.elapsed().as_secs_f64() * 1e3;
        Ok(Gemma4VisionOutput {
            vision_tower_out,
            embed_vision_out,
            n_soft: s,
            text_hidden,
            vit_ms,
            attn_mode: "unified",
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn attn_mode_parse_defaults_fp16() {
        assert_eq!(parse_gemma4_vision_attn_mode(None), Gemma4VisionAttnMode::Fp16);
        assert_eq!(
            parse_gemma4_vision_attn_mode(Some(" FP16 ")),
            Gemma4VisionAttnMode::Fp16
        );
        assert_eq!(
            parse_gemma4_vision_attn_mode(Some("scalar")),
            Gemma4VisionAttnMode::Scalar
        );
        assert_eq!(
            parse_gemma4_vision_attn_mode(Some("bogus")),
            Gemma4VisionAttnMode::Fp16
        );
    }

    #[test]
    fn rope_uses_two_independent_spatial_axes() {
        let (c, s) = vision_rope_cos_sin(&[(0, 0), (1, 0), (0, 1)]);
        assert_eq!(c.len(), 3 * 36);
        // (0,0) → cos=1, sin=0
        assert!(c[0..36].iter().all(|&v| (v - 1.0).abs() < 1e-6));
        assert!(s[0..36].iter().all(|&v| v.abs() < 1e-6));
        // (1,0): x축 18만 회전, y축 18은 그대로 1/0
        assert!((c[36] - 1.0f64.cos() as f32).abs() < 1e-5);
        assert!((s[36] - 1.0f64.sin() as f32).abs() < 1e-5);
        assert!(c[36 + 18..36 + 36].iter().all(|&v| (v - 1.0).abs() < 1e-6));
        // (0,1): x축 그대로, y축 회전
        assert!(c[72..72 + 18].iter().all(|&v| (v - 1.0).abs() < 1e-6));
        assert!((c[72 + 18] - 1.0f64.cos() as f32).abs() < 1e-5);
    }

    #[test]
    fn pool_map_groups_3x3_by_positions() {
        let mut pos = Vec::new();
        for y in 0..6 {
            for x in 0..9 {
                pos.push((x, y));
            }
        }
        // 9x6 패치 = 3x2 = 6 soft 토큰, 각 9개
        let (pmap, n_soft) = pool_map_from_positions(&pos).unwrap();
        assert_eq!(n_soft, 6);
        assert_eq!(pmap.len(), 54);
        // soft 0 = (x 0..3, y 0..3)
        let mut g0: Vec<i32> = pmap[0..9].to_vec();
        g0.sort();
        let want: Vec<i32> = (0..3)
            .flat_map(|y| (0..3).map(move |x| y * 9 + x))
            .collect();
        assert_eq!(g0, want);
        // soft 1 = x 3..6, y 0..3
        let mut g1: Vec<i32> = pmap[9..18].to_vec();
        g1.sort();
        let want1: Vec<i32> = (0..3)
            .flat_map(|y| (3..6).map(move |x| y * 9 + x))
            .collect();
        assert_eq!(g1, want1);
    }

    #[test]
    fn pool_map_rejects_non_multiple_grid() {
        let pos = vec![(0, 0), (1, 0), (2, 0)];
        assert!(pool_map_from_positions(&pos).is_err());
    }

    #[test]
    fn load_returns_none_without_vision_safetensors() {
        let dir = std::env::temp_dir().join(format!("g4v_empty_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        assert!(Gemma4VisionEncoder::load(&dir).unwrap().is_none());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn unified_layer_norm_and_rms_norm_match_reference() {
        let x = [1.0f32, 2.0, 3.0, 4.0];
        let w = [1.0f32; 4];
        let b = [0.0f32; 4];
        let mut out = [0.0f32; 4];
        layer_norm_row_f32(&x, &w, &b, 1e-5, &mut out);
        let mean = 2.5f32;
        let var = ((1.5f32 * 1.5) * 2.0 + (0.5f32 * 0.5) * 2.0) / 4.0;
        let inv = 1.0 / (var + 1e-5).sqrt();
        for (o, v) in out.iter().zip([1.0f32, 2.0, 3.0, 4.0]) {
            assert!((*o - (v - mean) * inv).abs() < 1e-6);
        }
        // 무가중 RMSNorm: 평균 제곱의 역제곱근만 곱한다.
        let mut rms = [0.0f32; 4];
        rms_norm_noscale_row_f32(&x, 1e-6, &mut rms);
        let ms = (1.0f32 + 4.0 + 9.0 + 16.0) / 4.0;
        let rinv = 1.0 / (ms + 1e-6).sqrt();
        for (o, v) in rms.iter().zip(x) {
            assert!((*o - v * rinv).abs() < 1e-6);
        }
    }

    #[test]
    fn unified_merge_3x3_preserves_48x48_raster_layout() {
        // 3x3 교사 패치(16px): 각 패치 값은 좌표를 채널0에 인코딩.
        let mut patches = vec![0.0f32; 9 * 768];
        let mut pos = Vec::new();
        for y in 0..3i32 {
            for x in 0..3i32 {
                let i = (y * 3 + x) as usize;
                pos.push((x, y));
                for k in 0..768 {
                    patches[i * 768 + k] = (i * 1000 + k) as f32;
                }
            }
        }
        let (merged, mpos) = merge_3x3_to_unified(&patches, &pos).unwrap();
        assert_eq!(mpos, vec![(0, 0)]);
        assert_eq!(merged.len(), 6912);
        // 교사 패치 (x=2,y=1)은 48x48에서 열 32..48, 행 16..32에 놓인다.
        let src = (1 * 3 + 2) * 768;
        let py = 16usize;
        let px = 32usize;
        for c in 0..3 {
            let d = (py * 48 + px) * 3 + c;
            assert_eq!(merged[d], patches[src + c]);
        }
        // 위치 (0,0)은 48x48의 (0,0).
        assert_eq!(merged[0], patches[0]);
    }
}
