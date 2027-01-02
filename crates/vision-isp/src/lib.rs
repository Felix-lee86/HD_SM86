//! Shared pure-Rust vision ISP, zero-resample padding, and high-frequency adaptive
//! remosaic tile planner. No engine/model-runtime dependencies: DS_SM86 and
//! HD_SM86 (Gemma-4) can both depend on this crate.
//!
//! Pipeline:
//! 1. decode to RGB f32 (0..255) — no intermediate u8 round-trips afterwards;
//! 2. hybrid router ([`VisionRoute`]): 1:1 zero-resample padding when the source fits
//!    the budget (or BicubicAa patch-density upscale for small charts/documents),
//!    a single global view when only a mild downscale is needed, and Global +
//!    overlap-local 1:1 tiles (high-frequency Sobel energy) for UHD/ultra-wide sources;
//! 3. downscaling uses the profile's official filter by default (stage-5 model A/B:
//!    DPID gave no consistent gain and hurt l/1/I at strong downscale), DPID stays
//!    opt-in (`DS_VISION_BINNING=official|bicubic|dpid`), all in f32;
//! 4. optional low-contrast stretch (no synthetic detail / no hallucination).

pub mod attn_zoom;
pub mod calc;
mod profile;

pub use profile::{
    gemma4_snap_soft_tokens, PadMode, PatchLayout, RemosaicPolicy, ResampleFilter, ResizeRule,
    VisionProfile, GEMMA4_SOFT_TOKEN_TIERS,
};

use std::f64::consts::PI;

/// Maximum source pixels accepted by the decoder (128 MP; covers 10995x8548
/// metropolitan subway maps ~94 MP and 67.5 MP panoramas).
pub const MAX_SRC_PIXELS: u64 = 128_000_000;

/// Error contract shared by all callers.
#[derive(Debug, Clone, PartialEq)]
pub enum VisionIspError {
    Decode(String),
    InvalidDimensions { width: usize, height: usize },
    TooLarge { width: usize, height: usize, pixels: u64, limit: u64 },
    AspectExceeded { ratio: f64, limit: f64 },
    BudgetExceeded { required_tokens: usize, budget_tokens: usize },
    InvalidProfile(String),
}

impl std::fmt::Display for VisionIspError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Decode(e) => write!(f, "이미지 디코드 실패: {e}"),
            Self::InvalidDimensions { width, height } => {
                write!(f, "잘못된 이미지 크기 {width}x{height}")
            }
            Self::TooLarge { width, height, pixels, limit } => write!(
                f,
                "지원하지 않는 이미지 크기 {width}x{height} ({pixels} px > {limit} px)"
            ),
            Self::AspectExceeded { ratio, limit } => {
                write!(f, "이미지 종횡비 초과({ratio:.1} > {limit:.1})")
            }
            Self::BudgetExceeded { required_tokens, budget_tokens } => write!(
                f,
                "이미지 토큰 예산 초과({required_tokens} > {budget_tokens})"
            ),
            Self::InvalidProfile(e) => write!(f, "비전 프로파일 오류: {e}"),
        }
    }
}

impl std::error::Error for VisionIspError {}

/// Shared engine-facing name for decoded original images kept in request RAM for active zoom.
pub type ImageF32 = RgbF32;

/// RGB f32 image in the **0..=255** pixel domain (decoded source precision is
/// preserved in f32 through every resize/crop/pad step; quantization happens
/// only once at the legacy `ChatImage` boundary via [`RgbF32::to_rgb8`]).
#[derive(Debug, Clone, PartialEq)]
pub struct RgbF32 {
    pub width: usize,
    pub height: usize,
    pub data: Vec<f32>,
}

impl RgbF32 {
    pub fn new(width: usize, height: usize, data: Vec<f32>) -> Result<Self, VisionIspError> {
        if width == 0 || height == 0 || data.len() != width.saturating_mul(height).saturating_mul(3) {
            return Err(VisionIspError::InvalidDimensions { width, height });
        }
        Ok(Self { width, height, data })
    }

    /// Convert decoded RGB8 bytes into f32 without any resampling/rounding.
    pub fn from_rgb8(width: usize, height: usize, rgb: &[u8]) -> Result<Self, VisionIspError> {
        if width == 0 || height == 0 || rgb.len() != width.saturating_mul(height).saturating_mul(3) {
            return Err(VisionIspError::InvalidDimensions { width, height });
        }
        let data = rgb.iter().map(|&v| v as f32).collect();
        Ok(Self { width, height, data })
    }

    /// Single final rounding step (used only when bridging to `ChatImage` u8).
    pub fn to_rgb8(&self) -> Vec<u8> {
        self.data
            .iter()
            .map(|&v| v.round().clamp(0.0, 255.0) as u8)
            .collect()
    }

    #[inline]
    pub fn pixel(&self, x: usize, y: usize) -> [f32; 3] {
        let i = (y * self.width + x) * 3;
        [self.data[i], self.data[i + 1], self.data[i + 2]]
    }

    #[inline]
    fn set_pixel(&mut self, x: usize, y: usize, p: [f32; 3]) {
        let i = (y * self.width + x) * 3;
        self.data[i] = p[0];
        self.data[i + 1] = p[1];
        self.data[i + 2] = p[2];
    }

    /// Normalize in f32: `(v * rescale - mean) / std`.
    pub fn normalized(&self, profile: &VisionProfile) -> Vec<f32> {
        let mut out = Vec::with_capacity(self.data.len());
        for (i, &v) in self.data.iter().enumerate() {
            let c = i % 3;
            out.push((v * profile.rescale - profile.norm_mean[c]) / profile.norm_std[c]);
        }
        out
    }
}

/// Axis-aligned rectangle in original-image pixel coordinates.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Rect {
    pub x: usize,
    pub y: usize,
    pub width: usize,
    pub height: usize,
}

/// Target plan for one global view.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ResizePlan {
    pub width: usize,
    pub height: usize,
    /// True means target is just right/bottom aligned padding of the original
    /// (no scaling; source pixels stay 1:1).
    pub zero_resample_pad: bool,
    /// Small chart/document upscaled with BicubicAa for patch density ([`plan_density_upscale`]).
    pub density_upscaled: bool,
    pub tokens: usize,
    pub scale_x: f32,
    pub scale_y: f32,
}

/// One view handed to the model encoder.
#[derive(Debug, Clone)]
pub struct ProcessedTile {
    pub image: RgbF32,
    pub is_global: bool,
    pub resized: bool,
    pub zero_resample_pad: bool,
    /// Region of the source image actually represented by this tile.
    pub source_rect: Rect,
    pub source_width: usize,
    pub source_height: usize,
    pub tokens: usize,
}

impl ProcessedTile {
    /// Prompt metadata for multi-tile remosaic injection (empty for single view).
    pub fn meta_label(&self, tile_index: usize, total_tiles: usize, overlap_px: usize) -> String {
        if total_tiles <= 1 {
            return String::new();
        }
        if self.is_global {
            format!(
                "[이미지 전체 뷰: 원본 {}x{} -> {}x{} ({}토큰)]",
                self.source_width, self.source_height, self.image.width, self.image.height, self.tokens
            )
        } else {
            format!(
                "[이미지 영역 {}/{}: 원본 x={}, y={}, {}x{} (1:1 원본 해상도, 패치 오버랩 {}px)]",
                tile_index, total_tiles - 1,
                self.source_rect.x, self.source_rect.y,
                self.source_rect.width, self.source_rect.height, overlap_px
            )
        }
    }
}

/// Hybrid route chosen by [`preprocess_image`] for one source image.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VisionRoute {
    /// Source fits the budget: original pixels 1:1 + right/bottom patch padding.
    ZeroResamplePad,
    /// Small chart/document (short < 960, long < 1600, text-like): BicubicAa upscale
    /// 1.25–2× inside the budget so 8–10 px glyphs are not merged into one 32 px token.
    DensityUpscale,
    /// Exceeds the budget but only needs a mild downscale (linear scale >= 0.75):
    /// one global view (DPID binning by default).
    GlobalDownscale,
    /// UHD-class (linear scale < 0.75, e.g. 4K table at 4096 tokens) or ultra-wide
    /// (aspect >= 4): adaptive global view + overlap-local 1:1 tiles.
    Remosaic,
}

/// Result of preprocessing one request image (global view, optionally + local tiles).
#[derive(Debug, Clone)]
pub struct PreparedImage {
    pub source_width: usize,
    pub source_height: usize,
    pub tiles: Vec<ProcessedTile>,
    pub remosaic_used: bool,
    pub overlap_px: usize,
    pub route: VisionRoute,
    /// Downscale filter actually used for the global view (None when not downscaled).
    pub global_filter: Option<ResampleFilter>,
}

/// Downscaling binning switch (`DS_VISION_BINNING`, default `official`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BinningMode {
    /// DPID detail-preserving binning ([`dpid_downsample_f32`]).
    DpidSimilarity,
    /// Force BicubicAa (torchvision/PIL antialias) for every profile.
    BicubicAa,
    /// The profile's declared official filter (Muse Lanczos3, Qwen4/Hy4.1 BicubicAa).
    Official,
}

/// Runtime preprocessing options (env-backed defaults).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PreprocessOptions {
    pub remosaic: bool,
    pub max_tiles: usize,
    pub highfreq_threshold: f32,
    pub low_contrast_enhance: bool,
    pub binning: BinningMode,
    /// Small chart/document patch-density upscale ([`VisionRoute::DensityUpscale`]).
    pub upscale_small: bool,
}

impl Default for PreprocessOptions {
    fn default() -> Self {
        Self {
            remosaic: true,
            max_tiles: 5,
            highfreq_threshold: 0.06,
            low_contrast_enhance: false,
            binning: BinningMode::Official,
            upscale_small: false,
        }
    }
}

impl PreprocessOptions {
    /// `DS_VISION_REMOSAIC` (default ON; 0/false/off/no disables),
    /// `DS_VISION_MAX_TILES` (default 5, clamp 1..=12),
    /// `DS_VISION_HIGHFREQ_THRESHOLD` (default 0.06),
    /// `DS_VISION_LOW_CONTRAST` (default OFF),
    /// `DS_VISION_BINNING=official|bicubic|dpid` (default official),
    /// `DS_VISION_UPSCALE_SMALL` (default OFF; 1/true/on/yes enables).
    pub fn from_env() -> Self {
        Self::from_env_with_remosaic_default(None)
    }

    /// 모델 프로파일의 `remosaic_tile_policy.enabled_by_default`를
    /// `DS_VISION_REMOSAIC` 미설정 시 기본값으로 적용한다(명시 환경변수는 항상 우선).
    pub fn from_env_for(profile: &VisionProfile) -> Self {
        Self::from_env_with_remosaic_default(Some(profile.remosaic_tile_policy.enabled_by_default))
    }

    fn from_env_with_remosaic_default(profile_default: Option<bool>) -> Self {
        let raw_remosaic = std::env::var("DS_VISION_REMOSAIC").ok();
        let mut o = Self::from_raw_for(
            raw_remosaic.as_deref(),
            std::env::var("DS_VISION_MAX_TILES").ok().as_deref(),
            std::env::var("DS_VISION_HIGHFREQ_THRESHOLD").ok().as_deref(),
            std::env::var("DS_VISION_LOW_CONTRAST").ok().as_deref(),
            profile_default,
        );
        o.binning = parse_binning_mode(std::env::var("DS_VISION_BINNING").ok().as_deref());
        o.upscale_small = parse_flag_default_off(std::env::var("DS_VISION_UPSCALE_SMALL").ok().as_deref());
        o
    }

    /// [`Self::from_raw`] + 프로파일 기본값(환경변수 미설정 시에만).
    pub fn from_raw_for(
        remosaic: Option<&str>,
        max_tiles: Option<&str>,
        threshold: Option<&str>,
        low_contrast: Option<&str>,
        profile_default_remosaic: Option<bool>,
    ) -> Self {
        let mut o = Self::from_raw(remosaic, max_tiles, threshold, low_contrast);
        if remosaic.is_none() {
            if let Some(default) = profile_default_remosaic {
                o.remosaic = default;
            }
        }
        o
    }

    pub fn from_raw(
        remosaic: Option<&str>,
        max_tiles: Option<&str>,
        threshold: Option<&str>,
        low_contrast: Option<&str>,
    ) -> Self {
        let mut o = Self::default();
        if let Some(raw) = remosaic {
            let t = raw.trim().to_ascii_lowercase();
            o.remosaic = !matches!(t.as_str(), "0" | "false" | "off" | "no");
        }
        if let Some(raw) = max_tiles {
            if let Ok(n) = raw.trim().parse::<usize>() {
                o.max_tiles = n.clamp(1, 12);
            }
        }
        if let Some(raw) = threshold {
            if let Ok(v) = raw.trim().parse::<f32>() {
                if v.is_finite() {
                    o.highfreq_threshold = v.clamp(0.0, 1.0);
                }
            }
        }
        if let Some(raw) = low_contrast {
            let t = raw.trim().to_ascii_lowercase();
            o.low_contrast_enhance = matches!(t.as_str(), "1" | "true" | "on" | "yes");
        }
        o
    }

    pub fn with_binning(mut self, binning: BinningMode) -> Self {
        self.binning = binning;
        self
    }

    pub fn with_upscale_small(mut self, enabled: bool) -> Self {
        self.upscale_small = enabled;
        self
    }
}

/// `DS_VISION_BINNING` parser: `dpid` → DPID (opt-in), `bicubic` → BicubicAa,
/// anything else (incl. unset/`official`) → the profile's official filter.
pub fn parse_binning_mode(raw: Option<&str>) -> BinningMode {
    match raw.map(|s| s.trim().to_ascii_lowercase()).as_deref() {
        Some("bicubic" | "bicubic_aa" | "bicubic-aa") => BinningMode::BicubicAa,
        Some("dpid" | "dpid_similarity") => BinningMode::DpidSimilarity,
        _ => BinningMode::Official,
    }
}

/// Default-OFF flag parser (`1/true/on/yes` enable).
pub fn parse_flag_default_off(raw: Option<&str>) -> bool {
    matches!(
        raw.map(|s| s.trim().to_ascii_lowercase()).as_deref(),
        Some("1") | Some("true") | Some("on") | Some("yes")
    )
}

/// Default-ON flag parser (`0/false/off/no` disable).
pub fn parse_flag_default_on(raw: Option<&str>) -> bool {
    match raw.map(|s| s.trim().to_ascii_lowercase()).as_deref() {
        Some("0") | Some("false") | Some("off") | Some("no") => false,
        _ => true,
    }
}

/// Save an RGB f32 image as PNG (for active zoom crop evidence / shared tools).
pub fn save_png(img: &RgbF32, path: &std::path::Path) -> Result<(), VisionIspError> {
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent).map_err(|e| VisionIspError::Decode(format!("pNG dir: {e}")))?;
    }
    let rgb = img.to_rgb8();
    image::save_buffer(path, &rgb, img.width as u32, img.height as u32, image::ColorType::Rgb8)
        .map_err(|e| VisionIspError::Decode(format!("PNG 저장 실패: {e}")))
}

/// Validate source dimensions against the 128 MP limit (and non-zero size).
pub fn validate_source_size(width: usize, height: usize) -> Result<(), VisionIspError> {
    if width == 0 || height == 0 {
        return Err(VisionIspError::InvalidDimensions { width, height });
    }
    let pixels = (width as u64).saturating_mul(height as u64);
    if pixels > MAX_SRC_PIXELS {
        return Err(VisionIspError::TooLarge { width, height, pixels, limit: MAX_SRC_PIXELS });
    }
    Ok(())
}

/// Decode PNG/JPEG/WebP/BMP into f32 RGB (0..255) immediately after source decode.
pub fn decode_f32(bytes: &[u8]) -> Result<RgbF32, VisionIspError> {
    let img = image::load_from_memory(bytes).map_err(|e| VisionIspError::Decode(e.to_string()))?;
    let (w, h) = (img.width() as usize, img.height() as usize);
    validate_source_size(w, h)?;
    let rgb = img.to_rgb8();
    RgbF32::from_rgb8(w, h, rgb.as_raw())
}

// ---------------------------------------------------------------------------
// Official antialiased separable filters in f32
// ---------------------------------------------------------------------------

fn cubic_aa(x: f64) -> f64 {
    const A: f64 = -0.5;
    let x = x.abs();
    if x < 1.0 {
        ((A + 2.0) * x - (A + 3.0)) * x * x + 1.0
    } else if x < 2.0 {
        (((x - 5.0) * x + 8.0) * x - 4.0) * A
    } else {
        0.0
    }
}

fn sinc(x: f64) -> f64 {
    if x.abs() < 1e-12 {
        1.0
    } else {
        let p = PI * x;
        p.sin() / p
    }
}

fn lanczos3(x: f64) -> f64 {
    let x = x.abs();
    if x < 3.0 {
        sinc(x) * sinc(x / 3.0)
    } else {
        0.0
    }
}

/// One-dimensional antialiased resampling taps `(start_index, normalized weights)`.
pub fn build_taps(in_len: usize, out_len: usize, filter: ResampleFilter) -> Vec<(usize, Vec<f32>)> {
    if in_len == 0 || out_len == 0 {
        return Vec::new();
    }
    if in_len == out_len {
        return (0..out_len).map(|i| (i, vec![1.0])).collect();
    }
    let scale = in_len as f64 / out_len as f64;
    let ss = scale.max(1.0);
    let radius = match filter {
        ResampleFilter::BicubicAa | ResampleFilter::DpidSimilarity => 2.0,
        ResampleFilter::Lanczos3 => 3.0,
    };
    let support = radius * ss;
    let mut taps = Vec::with_capacity(out_len);
    for o in 0..out_len {
        let center = (o as f64 + 0.5) * scale;
        let lo_f = (center - support + 0.5).floor();
        let hi_f = (center + support + 0.5).floor();
        let lo = lo_f.max(0.0) as usize;
        let hi = (hi_f.max(0.0) as usize).min(in_len);
        let lo = lo.min(in_len.saturating_sub(1));
        let hi = hi.max(lo + 1).min(in_len);
        let mut ws: Vec<f64> = (lo..hi)
            .map(|j| {
                let x = (j as f64 - center + 0.5) / ss;
                match filter {
                    ResampleFilter::BicubicAa | ResampleFilter::DpidSimilarity => cubic_aa(x),
                    ResampleFilter::Lanczos3 => lanczos3(x),
                }
            })
            .collect();
        let sum: f64 = ws.iter().sum();
        if sum.abs() > 1e-12 {
            ws.iter_mut().for_each(|w| *w /= sum);
        } else {
            // Degenerate tap; fall back to nearest sample.
            ws.clear();
            let nearest = center.floor().clamp(0.0, (in_len - 1) as f64) as usize;
            taps.push((nearest, vec![1.0]));
            continue;
        }
        taps.push((lo, ws.into_iter().map(|w| w as f32).collect()));
    }
    taps
}

/// Separable antialiased resample in f32 (horizontal then vertical).
pub fn resample_f32(src: &RgbF32, dst_w: usize, dst_h: usize, filter: ResampleFilter) -> RgbF32 {
    if dst_w == src.width && dst_h == src.height {
        return src.clone();
    }
    if filter == ResampleFilter::DpidSimilarity {
        // DPID is a downscaling (binning) filter; any upscaled axis uses BicubicAa taps.
        return dpid_downsample_f32(src, dst_w, dst_h);
    }
    let h_taps = build_taps(src.width, dst_w, filter);
    let mut tmp = vec![0.0f32; src.height * dst_w * 3];
    for y in 0..src.height {
        let src_row = y * src.width * 3;
        let dst_row = y * dst_w * 3;
        for (ox, (start, ws)) in h_taps.iter().enumerate() {
            let mut acc = [0.0f32; 3];
            for (k, w) in ws.iter().enumerate() {
                let sx = start + k;
                let base = src_row + sx * 3;
                acc[0] += src.data[base] * *w;
                acc[1] += src.data[base + 1] * *w;
                acc[2] += src.data[base + 2] * *w;
            }
            let out = dst_row + ox * 3;
            tmp[out] = acc[0];
            tmp[out + 1] = acc[1];
            tmp[out + 2] = acc[2];
        }
    }
    let v_taps = build_taps(src.height, dst_h, filter);
    let mut out = vec![0.0f32; dst_h * dst_w * 3];
    for (oy, (start, ws)) in v_taps.iter().enumerate() {
        for x in 0..dst_w {
            let mut acc = [0.0f32; 3];
            for (k, w) in ws.iter().enumerate() {
                let sy = start + k;
                let base = (sy * dst_w + x) * 3;
                acc[0] += tmp[base] * *w;
                acc[1] += tmp[base + 1] * *w;
                acc[2] += tmp[base + 2] * *w;
            }
            let o = (oy * dst_w + x) * 3;
            out[o] = acc[0];
            out[o + 1] = acc[1];
            out[o + 2] = acc[2];
        }
    }
    RgbF32 { width: dst_w, height: dst_h, data: out }
}

/// Box (area) footprint of each output sample along one axis: output `o` covers the
/// source interval `[o*s, (o+1)*s)`, `s = in_len / out_len >= 1`, with fractional
/// coverage weights for the boundary pixels (non-integer scale factors).
fn box_footprints(in_len: usize, out_len: usize) -> Vec<(usize, Vec<f32>)> {
    let s = in_len as f64 / out_len as f64;
    (0..out_len)
        .map(|o| {
            let lo = o as f64 * s;
            let hi = ((o + 1) as f64 * s).min(in_len as f64);
            let j0 = (lo.floor() as usize).min(in_len - 1);
            let j1 = (hi.ceil() as usize).clamp(j0 + 1, in_len);
            let ws = (j0..j1)
                .map(|j| ((j as f64 + 1.0).min(hi) - (j as f64).max(lo)).max(0.0) as f32)
                .collect();
            (j0, ws)
        })
        .collect()
}

/// 3×3 binomial smoothing `[1 2 1]ᵀ[1 2 1] / 16` with edge clamp (DPID guidance kernel).
fn smooth3x3_binomial(data: &[f32], w: usize, h: usize) -> Vec<f32> {
    const K: [f32; 3] = [0.25, 0.5, 0.25];
    let mut tmp = vec![0.0f32; data.len()];
    for y in 0..h {
        for x in 0..w {
            for c in 0..3 {
                let mut acc = 0.0f32;
                for (k, &kw) in K.iter().enumerate() {
                    let sx = (x + k).saturating_sub(1).min(w - 1);
                    acc += data[(y * w + sx) * 3 + c] * kw;
                }
                tmp[(y * w + x) * 3 + c] = acc;
            }
        }
    }
    let mut out = vec![0.0f32; data.len()];
    for y in 0..h {
        for x in 0..w {
            for c in 0..3 {
                let mut acc = 0.0f32;
                for (k, &kw) in K.iter().enumerate() {
                    let sy = (y + k).saturating_sub(1).min(h - 1);
                    acc += tmp[(sy * w + x) * 3 + c] * kw;
                }
                out[(y * w + x) * 3 + c] = acc;
            }
        }
    }
    out
}

/// DPID detail-preserving downscaling in f32 (Weber et al., SIGGRAPH 2016,
/// "Rapid, Detail-Preserving Image Downscaling"), λ = 1 (paper default).
///
/// 1. `avg` = area (box) downscale of `src` to `dst_w × dst_h`;
/// 2. guidance `G` = `avg` smoothed by the 3×3 binomial kernel;
/// 3. each output pixel is the footprint-weighted mean of its source pixels with weight
///    `area · ‖I(q) − G(p)‖ / (255·√3)`: pixels that *differ* from the local mean
///    (1 px strokes, decimal points, minus signs, 한글 자모 획) dominate instead of
///    being averaged into background gray. Independent of the stroke's sub-pixel phase.
///
/// The output is a convex combination of footprint pixels, so it never rings or
/// overshoots; uniform footprints fall back to the box average. Any upscaled axis
/// falls back to BicubicAa (DPID is a binning filter).
pub fn dpid_downsample_f32(src: &RgbF32, dst_w: usize, dst_h: usize) -> RgbF32 {
    if dst_w == 0 || dst_h == 0 || dst_w > src.width || dst_h > src.height {
        return resample_f32(src, dst_w.max(1), dst_h.max(1), ResampleFilter::BicubicAa);
    }
    if dst_w == src.width && dst_h == src.height {
        return src.clone();
    }
    let fx = box_footprints(src.width, dst_w);
    let fy = box_footprints(src.height, dst_h);

    // 1) Area average, separable (horizontal then vertical).
    let mut tmp = vec![0.0f32; src.height * dst_w * 3];
    for y in 0..src.height {
        let row = y * src.width;
        for (ox, (start, ws)) in fx.iter().enumerate() {
            let (mut acc, mut wsum) = ([0.0f32; 3], 0.0f32);
            for (k, &w) in ws.iter().enumerate() {
                let q = (row + start + k) * 3;
                acc[0] += src.data[q] * w;
                acc[1] += src.data[q + 1] * w;
                acc[2] += src.data[q + 2] * w;
                wsum += w;
            }
            let o = (y * dst_w + ox) * 3;
            let inv = 1.0 / wsum.max(1e-12);
            tmp[o..o + 3].copy_from_slice(&[acc[0] * inv, acc[1] * inv, acc[2] * inv]);
        }
    }
    let mut avg = vec![0.0f32; dst_h * dst_w * 3];
    for (oy, (start, ws)) in fy.iter().enumerate() {
        let inv = 1.0 / ws.iter().sum::<f32>().max(1e-12);
        for x in 0..dst_w {
            let mut acc = [0.0f32; 3];
            for (k, &w) in ws.iter().enumerate() {
                let q = ((start + k) * dst_w + x) * 3;
                acc[0] += tmp[q] * w;
                acc[1] += tmp[q + 1] * w;
                acc[2] += tmp[q + 2] * w;
            }
            let o = (oy * dst_w + x) * 3;
            avg[o..o + 3].copy_from_slice(&[acc[0] * inv, acc[1] * inv, acc[2] * inv]);
        }
    }
    drop(tmp);

    // 2) Guidance image.
    let guide = smooth3x3_binomial(&avg, dst_w, dst_h);

    // 3) Detail-weighted footprint mean.
    let inv_vmax = 1.0 / (255.0 * 3f32.sqrt());
    let mut out = vec![0.0f32; dst_w * dst_h * 3];
    for (oy, (sy, wys)) in fy.iter().enumerate() {
        for (ox, (sx, wxs)) in fx.iter().enumerate() {
            let p = (oy * dst_w + ox) * 3;
            let g = [guide[p], guide[p + 1], guide[p + 2]];
            let (mut acc, mut wsum, mut area) = ([0.0f32; 3], 0.0f32, 0.0f32);
            for (ky, &wy) in wys.iter().enumerate() {
                let row = (sy + ky) * src.width + sx;
                for (kx, &wx) in wxs.iter().enumerate() {
                    let q = (row + kx) * 3;
                    let (r, gr, b) = (src.data[q], src.data[q + 1], src.data[q + 2]);
                    let (d0, d1, d2) = (r - g[0], gr - g[1], b - g[2]);
                    let a = wx * wy;
                    let wt = a * (d0 * d0 + d1 * d1 + d2 * d2).sqrt() * inv_vmax;
                    acc[0] += r * wt;
                    acc[1] += gr * wt;
                    acc[2] += b * wt;
                    wsum += wt;
                    area += a;
                }
            }
            if wsum > 1e-6 * area {
                let inv = 1.0 / wsum;
                out[p..p + 3].copy_from_slice(&[acc[0] * inv, acc[1] * inv, acc[2] * inv]);
            } else {
                out[p..p + 3].copy_from_slice(&avg[p..p + 3]);
            }
        }
    }
    RgbF32 { width: dst_w, height: dst_h, data: out }
}

// ---------------------------------------------------------------------------
// Resize planning: zero-resample padding + official smart_resize
// ---------------------------------------------------------------------------

fn muse_grid_size(width: usize, height: usize, factor: usize, max_tokens: usize) -> (usize, usize) {
    let (h, w) = (height as f64, width as f64);
    let ps = factor as f64;
    let mut iph = h / ps;
    let mut ipw = w / ps;
    let ratio = if iph > 0.0 { ipw / iph } else { 1.0 };
    let maxt = max_tokens.max(1) as f64;
    if iph * ipw > maxt {
        iph = (maxt / ratio).sqrt();
        ipw = iph * ratio;
    }
    let mut cands: Vec<(usize, usize)> = Vec::new();
    for a in [iph.floor() as usize, iph.ceil() as usize] {
        for b in [ipw.floor() as usize, ipw.ceil() as usize] {
            if a >= 1 && b >= 1 && a * b <= max_tokens.max(1) && !cands.contains(&(a, b)) {
                cands.push((a, b));
            }
        }
    }
    if cands.is_empty() {
        cands.push((
            (iph.round_ties_even() as usize).max(1),
            (ipw.round_ties_even() as usize).max(1),
        ));
    }
    let target = h / w;
    let mut best = cands[0];
    let mut best_d = f64::MAX;
    for &(a, b) in &cands {
        let d = (a as f64 / b as f64 - target).abs();
        if d < best_d {
            best_d = d;
            best = (a, b);
        }
    }
    (best.1 * factor, best.0 * factor)
}

fn aspect_budget_size(
    width: usize,
    height: usize,
    factor: usize,
    min_pixels: usize,
    max_pixels: usize,
    budget_tokens: usize,
) -> Result<(usize, usize), VisionIspError> {
    if factor == 0 {
        return Err(VisionIspError::InvalidProfile("factor must be > 0".into()));
    }
    let (h, w) = (height as f64, width as f64);
    let f = factor as f64;
    let ratio = h.max(w) / h.min(w);
    if ratio > 200.0 {
        return Err(VisionIspError::AspectExceeded { ratio, limit: 200.0 });
    }
    let mut h_bar = (h / f).round_ties_even() * f;
    let mut w_bar = (w / f).round_ties_even() * f;
    if h_bar * w_bar > max_pixels as f64 {
        let beta = ((h * w) / max_pixels as f64).sqrt();
        h_bar = ((h / beta / f).floor() * f).max(f);
        w_bar = ((w / beta / f).floor() * f).max(f);
    } else if h_bar * w_bar < min_pixels as f64 {
        let beta = (min_pixels as f64 / (h * w)).sqrt();
        h_bar = (h * beta / f).ceil() * f;
        w_bar = (w * beta / f).ceil() * f;
    }
    let mut hb = (h_bar as usize).max(factor);
    let mut wb = (w_bar as usize).max(factor);
    // Safety reduction if min_pixels upscaling or rounding exceeded the token budget.
    while (hb / factor).saturating_mul(wb / factor) > budget_tokens.max(1) {
        if hb >= wb && hb > factor {
            hb -= factor;
        } else if wb > factor {
            wb -= factor;
        } else {
            break;
        }
    }
    Ok((wb, hb))
}

/// Plan the global view target dimensions under a token budget.
pub fn plan_resize(
    width: usize,
    height: usize,
    profile: &VisionProfile,
    max_tokens: usize,
) -> Result<ResizePlan, VisionIspError> {
    validate_source_size(width, height)?;
    if profile.factor == 0 || profile.patch_size == 0 || profile.merge_size == 0 {
        return Err(VisionIspError::InvalidProfile("factor/patch/merge must be > 0".into()));
    }
    let ratio = width.max(height) as f64 / width.min(height) as f64;
    if ratio > profile.aspect_max {
        return Err(VisionIspError::AspectExceeded { ratio, limit: profile.aspect_max });
    }
    let budget_tokens = max_tokens.max(1);
    let budget_pixels = budget_tokens.saturating_mul(profile.factor).saturating_mul(profile.factor);
    let max_pixels = profile.max_pixels.min(budget_pixels).max(profile.min_pixels.min(profile.max_pixels));

    if profile.zero_resample_pad {
        let pw = profile.align_up(width);
        let ph = profile.align_up(height);
        let tokens = profile.tokens_for_dims(pw, ph);
        let pixels_ok = (pw as u64).saturating_mul(ph as u64) <= max_pixels as u64;
        if pixels_ok && tokens <= budget_tokens {
            return Ok(ResizePlan {
                width: pw,
                height: ph,
                zero_resample_pad: true,
                density_upscaled: false,
                tokens,
                scale_x: 1.0,
                scale_y: 1.0,
            });
        }
    }

    let (tw, th) = match profile.resize_rule {
        ResizeRule::MuseGrid => muse_grid_size(width, height, profile.factor, budget_tokens),
        ResizeRule::AspectBudget => {
            aspect_budget_size(width, height, profile.factor, profile.min_pixels, max_pixels, budget_tokens)?
        }
    };
    let tokens = profile.tokens_for_dims(tw, th);
    if tokens > budget_tokens {
        return Err(VisionIspError::BudgetExceeded { required_tokens: tokens, budget_tokens });
    }
    Ok(ResizePlan {
        width: tw,
        height: th,
        zero_resample_pad: false,
        density_upscaled: false,
        tokens,
        scale_x: tw as f32 / width as f32,
        scale_y: th as f32 / height as f32,
    })
}

/// Density upscale gate: only small charts/documents (96 <= short < 960, long < 1600;
/// below 96 px there is no chart/document text to resolve).
pub const UPSCALE_SMALL_MIN_SHORT: usize = 96;
pub const UPSCALE_SMALL_MAX_SHORT: usize = 960;
pub const UPSCALE_SMALL_MAX_LONG: usize = 1600;
/// Density upscale linear scale range (BicubicAa interpolation only, no synthetic detail).
pub const UPSCALE_SMALL_MAX_SCALE: f32 = 2.0;
pub const UPSCALE_SMALL_MIN_SCALE: f32 = 1.25;

/// Small chart/document patch-density upscale planner ([`VisionRoute::DensityUpscale`]).
///
/// One Qwen4 token is a 2×2 merge of 16 px patches (32×32 px). In a 620×1058
/// ChartQA image the 8–10 px axis digits fall inside a single token; scaling by
/// `min(2.0, budget limit)` gives each glyph ~2× the patch coverage. Returns `None`
/// for large sources, scales below 1.25×, or sources without text-like Sobel energy.
pub fn plan_density_upscale(
    width: usize,
    height: usize,
    profile: &VisionProfile,
    max_tokens: usize,
    energy: &EnergyGrid,
) -> Option<ResizePlan> {
    let short = width.min(height);
    let long = width.max(height);
    if short < UPSCALE_SMALL_MIN_SHORT
        || short >= UPSCALE_SMALL_MAX_SHORT
        || long >= UPSCALE_SMALL_MAX_LONG
        || profile.factor == 0
    {
        return None;
    }
    if highfreq_fraction(energy, 0.05) < 0.05 {
        return None;
    }
    let budget = max_tokens.max(1);
    let budget_px = (budget * profile.factor * profile.factor).min(profile.max_pixels.max(1)) as f64;
    let scale = (budget_px / (width as f64 * height as f64))
        .sqrt()
        .min(UPSCALE_SMALL_MAX_SCALE as f64) as f32;
    if scale < UPSCALE_SMALL_MIN_SCALE {
        return None;
    }
    let f = profile.factor;
    let mut tw = ((((width as f32) * scale) / f as f32).round() as usize).max(1) * f;
    let mut th = ((((height as f32) * scale) / f as f32).round() as usize).max(1) * f;
    while profile.tokens_for_dims(tw, th) > budget {
        if tw >= th && tw > f {
            tw -= f;
        } else if th > f {
            th -= f;
        } else {
            return None;
        }
    }
    if tw <= width || th <= height {
        return None;
    }
    Some(ResizePlan {
        width: tw,
        height: th,
        zero_resample_pad: false,
        density_upscaled: true,
        tokens: profile.tokens_for_dims(tw, th),
        scale_x: tw as f32 / width as f32,
        scale_y: th as f32 / height as f32,
    })
}

/// Render a right/bottom aligned padded copy; top-left `src` pixels are bit-identical.
pub fn pad_right_bottom(src: &RgbF32, dst_w: usize, dst_h: usize, mode: PadMode) -> RgbF32 {
    let mut out = RgbF32 {
        width: dst_w.max(src.width),
        height: dst_h.max(src.height),
        data: vec![0.0; dst_w.max(src.width) * dst_h.max(src.height) * 3],
    };
    let mean = if matches!(mode, PadMode::Mean) {
        let n = src.data.len().max(1) as f32;
        let mut s = [0.0f32; 3];
        for i in 0..src.data.len() {
            s[i % 3] += src.data[i];
        }
        [s[0] / n, s[1] / n, s[2] / n]
    } else {
        [0.0; 3]
    };
    // copy original pixels bit-for-bit
    for y in 0..src.height.min(out.height) {
        let s = y * src.width * 3;
        let d = y * out.width * 3;
        out.data[d..d + src.width * 3].copy_from_slice(&src.data[s..s + src.width * 3]);
    }
    // right padding
    for y in 0..src.height.min(out.height) {
        for x in src.width..out.width {
            let p = match mode {
                PadMode::Edge => src.pixel(src.width - 1, y),
                PadMode::Mean => mean,
                PadMode::White => [255.0; 3],
            };
            out.set_pixel(x, y, p);
        }
    }
    // bottom padding (edge replicates last padded row)
    for y in src.height.min(out.height)..out.height {
        for x in 0..out.width {
            let p = match mode {
                PadMode::Edge => {
                    if y > 0 {
                        out.pixel(x, y - 1)
                    } else {
                        [0.0; 3]
                    }
                }
                PadMode::Mean => mean,
                PadMode::White => [255.0; 3],
            };
            out.set_pixel(x, y, p);
        }
    }
    out
}

/// Effective resample filter from the binning switch: DPID only for downscaling,
/// BicubicAa for upscaling; `Official` always uses the profile's declared filter.
pub fn resolve_resample_filter(
    profile: &VisionProfile,
    options: &PreprocessOptions,
    downscaling: bool,
) -> ResampleFilter {
    match options.binning {
        BinningMode::Official => profile.resample_filter,
        BinningMode::BicubicAa => ResampleFilter::BicubicAa,
        BinningMode::DpidSimilarity if downscaling => ResampleFilter::DpidSimilarity,
        BinningMode::DpidSimilarity => ResampleFilter::BicubicAa,
    }
}

/// Fit an image (e.g. an oversized `vision_zoom` crop) into `max_tokens` using the
/// options' binning filter. Returns the original image unchanged when it already fits.
pub fn fit_to_token_budget(
    img: &RgbF32,
    profile: &VisionProfile,
    max_tokens: usize,
    options: &PreprocessOptions,
) -> Result<(RgbF32, ResizePlan), VisionIspError> {
    let plan = plan_resize(img.width, img.height, profile, max_tokens)?;
    let filter = resolve_resample_filter(profile, options, plan.width < img.width || plan.height < img.height);
    Ok((render_plan_with_filter(img, &plan, profile, filter), plan))
}

/// Render the global view from an original image and explicit filter.
pub fn render_plan_with_filter(
    src: &RgbF32,
    plan: &ResizePlan,
    profile: &VisionProfile,
    filter: ResampleFilter,
) -> RgbF32 {
    if plan.width == src.width && plan.height == src.height {
        return src.clone();
    }
    if plan.zero_resample_pad {
        return pad_right_bottom(src, plan.width, plan.height, profile.pad_mode);
    }
    resample_f32(src, plan.width, plan.height, filter)
}

/// Render the global view from an original image and resize plan (profile filter).
pub fn render_plan(src: &RgbF32, plan: &ResizePlan, profile: &VisionProfile) -> RgbF32 {
    render_plan_with_filter(src, plan, profile, profile.resample_filter)
}

// ---------------------------------------------------------------------------
// High-frequency energy map + adaptive remosaic tile planner
// ---------------------------------------------------------------------------

/// Downsampled Sobel energy grid over the source image.
#[derive(Debug, Clone, PartialEq)]
pub struct EnergyGrid {
    pub cols: usize,
    pub rows: usize,
    pub cell_w: usize,
    pub cell_h: usize,
    pub image_w: usize,
    pub image_h: usize,
    pub values: Vec<f32>, // normalized [0,1], row-major cols
}

impl EnergyGrid {
    /// Build an energy grid from explicit per-cell values (used by planners/tests).
    pub fn from_cells(
        image_w: usize,
        image_h: usize,
        cell_w: usize,
        cell_h: usize,
        cols: usize,
        rows: usize,
        values: Vec<f32>,
    ) -> Result<Self, VisionIspError> {
        if cols == 0 || rows == 0 || cell_w == 0 || cell_h == 0 || values.len() != cols * rows {
            return Err(VisionIspError::InvalidProfile("invalid energy grid".into()));
        }
        Ok(Self { cols, rows, cell_w, cell_h, image_w, image_h, values })
    }

    #[inline]
    pub fn at(&self, cx: usize, cy: usize) -> f32 {
        self.values[cy.min(self.rows - 1) * self.cols + cx.min(self.cols - 1)]
    }

    /// Maximum/average energy over a pixel-space rectangle.
    pub fn score_rect(&self, rect: Rect) -> (f32, f32) {
        let x1 = rect.x + rect.width;
        let y1 = rect.y + rect.height;
        let cx0 = rect.x / self.cell_w;
        let cx1 = ((x1.saturating_sub(1)) / self.cell_w).min(self.cols - 1);
        let cy0 = rect.y / self.cell_h;
        let cy1 = ((y1.saturating_sub(1)) / self.cell_h).min(self.rows - 1);
        let mut max_v = 0.0f32;
        let mut sum = 0.0f32;
        let mut n = 0usize;
        for cy in cy0..=cy1 {
            for cx in cx0..=cx1 {
                let v = self.at(cx, cy);
                max_v = max_v.max(v);
                sum += v;
                n += 1;
            }
        }
        (max_v, if n > 0 { sum / n as f32 } else { 0.0 })
    }
}

/// Compute a 3x3 Sobel energy grid in f32 (subsampled for very large images).
pub fn compute_energy_grid(img: &RgbF32, profile: &VisionProfile) -> EnergyGrid {
    let cell = (profile.factor * 4).max(16);
    let cols = img.width.div_ceil(cell).max(1);
    let rows = img.height.div_ceil(cell).max(1);
    let step = ((img.width.min(img.height) / 1024).max(1)) as usize;
    let mut values = vec![0.0f32; cols * rows];
    let mut counts = vec![0u32; cols * rows];
    let luma = |x: usize, y: usize| -> f32 {
        let p = img.pixel(x.min(img.width - 1), y.min(img.height - 1));
        0.299 * p[0] + 0.587 * p[1] + 0.114 * p[2]
    };
    let x_end = img.width.saturating_sub(1).max(1);
    let y_end = img.height.saturating_sub(1).max(1);
    let mut y = 0usize;
    while y < y_end {
        let cy = (y / cell).min(rows - 1);
        let mut x = 0usize;
        while x < x_end {
            let cx = (x / cell).min(cols - 1);
            let xm = x.saturating_sub(1);
            let ym = y.saturating_sub(1);
            let xp = (x + 1).min(img.width - 1);
            let yp = (y + 1).min(img.height - 1);
            let tl = luma(xm, ym);
            let tc = luma(x, ym);
            let tr = luma(xp, ym);
            let ml = luma(xm, y);
            let mr = luma(xp, y);
            let bl = luma(xm, yp);
            let bc = luma(x, yp);
            let br = luma(xp, yp);
            let gx = (tr + 2.0 * mr + br) - (tl + 2.0 * ml + bl);
            let gy = (bl + 2.0 * bc + br) - (tl + 2.0 * tc + tr);
            let mag = ((gx * gx + gy * gy).sqrt() / 1020.0).clamp(0.0, 1.0);
            values[cy * cols + cx] += mag;
            counts[cy * cols + cx] += 1;
            x += step;
        }
        y += step;
    }
    for (v, &c) in values.iter_mut().zip(counts.iter()) {
        if c > 0 {
            *v /= c as f32;
        }
    }
    EnergyGrid { cols, rows, cell_w: cell, cell_h: cell, image_w: img.width, image_h: img.height, values }
}

/// Local tile plan derived from an energy grid.
#[derive(Debug, Clone, PartialEq)]
pub struct LocalTilePlan {
    pub rects: Vec<Rect>,
    pub tile_w: usize,
    pub tile_h: usize,
    pub overlap: usize,
    pub per_tile_tokens: usize,
}

fn floor_sqrt(n: usize) -> usize {
    if n == 0 {
        return 0;
    }
    let mut x = (n as f64).sqrt().floor() as usize;
    while x > 0 && x.saturating_mul(x) > n {
        x -= 1;
    }
    x.max(1)
}

/// Plan up to `max_tiles - 1` local high-frequency tiles under a token budget.
///
/// Tile rectangles are aligned to `profile.factor`, stride `tile - overlap`
/// (overlap >= one factor cell), and each tile keeps original 1:1 pixels.
pub fn plan_local_tiles(
    width: usize,
    height: usize,
    profile: &VisionProfile,
    global_tokens: usize,
    total_budget_tokens: usize,
    options: &PreprocessOptions,
    energy: &EnergyGrid,
) -> LocalTilePlan {
    let factor = profile.factor.max(1);
    let max_local = options.max_tiles.saturating_sub(1);
    let local_budget = total_budget_tokens.saturating_sub(global_tokens);
    let empty = LocalTilePlan {
        rects: Vec::new(),
        tile_w: factor,
        tile_h: factor,
        overlap: factor,
        per_tile_tokens: 0,
    };
    if max_local == 0 || local_budget == 0 {
        return empty;
    }
    let per_tile_tokens = local_budget / max_local;
    if per_tile_tokens == 0 {
        return empty;
    }
    let cells = floor_sqrt(per_tile_tokens);
    let tile_w = (cells * factor).max(factor);
    let tile_h = tile_w;
    let overlap = factor.saturating_mul(profile.remosaic_tile_policy.overlap_cells.max(1));
    let overlap = overlap.min(tile_w.saturating_sub(factor)).max(factor);
    let step_x = tile_w.saturating_sub(overlap).max(factor);
    let step_y = tile_h.saturating_sub(overlap).max(factor);

    let mut centers_x: Vec<usize> = Vec::new();
    let mut x = 0usize;
    loop {
        centers_x.push(x);
        if x + tile_w >= width {
            break;
        }
        let next = (x + step_x).min(width.saturating_sub(tile_w));
        let next = (next / factor) * factor;
        if next <= x {
            break;
        }
        x = next;
    }
    let mut centers_y: Vec<usize> = Vec::new();
    let mut y = 0usize;
    loop {
        centers_y.push(y);
        if y + tile_h >= height {
            break;
        }
        let next = (y + step_y).min(height.saturating_sub(tile_h));
        let next = (next / factor) * factor;
        if next <= y {
            break;
        }
        y = next;
    }
    let mut scored: Vec<(f32, Rect)> = Vec::new();
    let threshold = options.highfreq_threshold.max(profile.remosaic_tile_policy.highfreq_threshold);
    for &ty in &centers_y {
        for &tx in &centers_x {
            let rect = Rect {
                x: tx,
                y: ty,
                width: tile_w.min(width.saturating_sub(tx)).max(1),
                height: tile_h.min(height.saturating_sub(ty)).max(1),
            };
            let (max_v, mean_v) = energy.score_rect(rect);
            if max_v > 0.0 && (max_v >= threshold || mean_v >= threshold) {
                scored.push((0.5 * max_v + 0.5 * mean_v, rect));
            }
        }
    }
    scored.sort_by(|a, b| {
        b.0.partial_cmp(&a.0)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| a.1.y.cmp(&b.1.y))
            .then_with(|| a.1.x.cmp(&b.1.x))
    });
    let rects: Vec<Rect> = scored.into_iter().take(max_local).map(|(_, r)| r).collect();
    LocalTilePlan { rects, tile_w, tile_h, overlap, per_tile_tokens }
}

/// Render a local tile from the original source at 1:1 resolution.
/// The visible source pixels are bit-identical; only right/bottom edge padding
/// fills the remainder to a `factor` multiple.
pub fn render_local_tile(
    src: &RgbF32,
    rect: Rect,
    tile_w: usize,
    tile_h: usize,
    profile: &VisionProfile,
) -> ProcessedTile {
    let sx = rect.x.min(src.width.saturating_sub(1));
    let sy = rect.y.min(src.height.saturating_sub(1));
    let sw = rect.width.min(src.width.saturating_sub(sx)).max(1);
    let sh = rect.height.min(src.height.saturating_sub(sy)).max(1);
    let crop = RgbF32 {
        width: sw,
        height: sh,
        data: {
            let mut data = Vec::with_capacity(sw * sh * 3);
            for y in 0..sh {
                let base = ((sy + y) * src.width + sx) * 3;
                data.extend_from_slice(&src.data[base..base + sw * 3]);
            }
            data
        },
    };
    let image = pad_right_bottom(&crop, tile_w, tile_h, profile.pad_mode);
    ProcessedTile {
        image,
        is_global: false,
        resized: false,
        zero_resample_pad: true,
        source_rect: Rect { x: sx, y: sy, width: sw, height: sh },
        source_width: src.width,
        source_height: src.height,
        tokens: profile.tokens_for_dims(tile_w, tile_h),
    }
}

/// Optional low-contrast document enhancement (linear luma stretch, no upscaling).
pub fn enhance_low_contrast(img: &mut RgbF32, amount: f32) {
    let amount = amount.clamp(0.0, 1.0);
    if amount <= 0.0 || img.data.is_empty() {
        return;
    }
    let mut hist = [0u32; 256];
    let total = (img.width * img.height) as u32;
    for y in 0..img.height {
        for x in 0..img.width {
            let p = img.pixel(x, y);
            let l = (0.299 * p[0] + 0.587 * p[1] + 0.114 * p[2]).round().clamp(0.0, 255.0) as usize;
            hist[l] += 1;
        }
    }
    let pct = |frac: f32| -> f32 {
        let target = ((total as f32) * frac) as u32;
        let mut acc = 0u32;
        for (v, &c) in hist.iter().enumerate() {
            acc += c;
            if acc >= target {
                return v as f32;
            }
        }
        255.0
    };
    let lo = pct(0.01);
    let hi = pct(0.99);
    if hi - lo < 8.0 || hi - lo > 220.0 {
        return;
    }
    let scale = 1.0 + amount * ((235.0 / (hi - lo)) - 1.0);
    let center = (lo + hi) * 0.5;
    for v in img.data.iter_mut() {
        *v = ((*v - center) * scale + center).clamp(0.0, 255.0);
    }
}

// ---------------------------------------------------------------------------
// End-to-end preprocessing
// ---------------------------------------------------------------------------

pub fn preprocess_bytes(
    bytes: &[u8],
    profile: &VisionProfile,
    max_tokens: usize,
    options: PreprocessOptions,
) -> Result<PreparedImage, VisionIspError> {
    let mut src = decode_f32(bytes)?;
    if options.low_contrast_enhance {
        enhance_low_contrast(&mut src, 0.6);
    }
    preprocess_image(&src, profile, max_tokens, options)
}

/// Remosaic only when a single global view would shrink the source below this
/// linear scale (Qwen4 @4096 tokens ⇒ > 7.46 MP: the 8.3 MP 4K table is remosaiced,
/// the 5.7 MP A4 scan keeps one 0.86× DPID view) ...
pub const REMOSAIC_MAX_GLOBAL_SCALE: f32 = 0.75;
/// ... or when the source is ultra-wide (67.5 MP panoramas, 3200×480 banners over budget).
pub const REMOSAIC_MIN_ASPECT: f32 = 4.0;

fn fits_budget(width: usize, height: usize, full: &ResizePlan) -> bool {
    full.zero_resample_pad || (full.width >= width && full.height >= height)
}

/// Hybrid router rule shared by [`preprocess_image`] and [`plan_remosaic_for_size`].
fn wants_remosaic(
    width: usize,
    height: usize,
    full: &ResizePlan,
    budget: usize,
    options: &PreprocessOptions,
) -> bool {
    if fits_budget(width, height, full) || !options.remosaic || options.max_tiles <= 1 || budget < 16 {
        return false;
    }
    let aspect = width.max(height) as f32 / width.min(height).max(1) as f32;
    let global_scale = ((full.width * full.height) as f64 / (width as f64 * height as f64)).sqrt() as f32;
    global_scale < REMOSAIC_MAX_GLOBAL_SCALE || aspect >= REMOSAIC_MIN_ASPECT
}

fn global_tile(src: &RgbF32, image: RgbF32, plan: &ResizePlan) -> ProcessedTile {
    ProcessedTile {
        image,
        is_global: true,
        resized: !plan.zero_resample_pad && (plan.width != src.width || plan.height != src.height),
        zero_resample_pad: plan.zero_resample_pad,
        source_rect: Rect { x: 0, y: 0, width: src.width, height: src.height },
        source_width: src.width,
        source_height: src.height,
        tokens: plan.tokens,
    }
}

/// Preprocess an already-decoded f32 image (exposed for tests and HD_SM86).
///
/// Hybrid router ([`VisionRoute`]):
/// - fits the budget → 1:1 zero-resample padding, or BicubicAa density upscale for
///   small text-like charts/documents (`upscale_small`);
/// - exceeds the budget, global scale >= 0.75 and aspect < 4 → one global view;
/// - otherwise → adaptive global ([`adaptive_global_fraction`]: 55 %, or 25 % for
///   ≥64 MP / aspect ≥ 4 / dense / 4K table) + overlap-local 1:1 tiles.
///
/// Every downscale uses the binning filter from `options` (DPID by default).
pub fn preprocess_image(
    src: &RgbF32,
    profile: &VisionProfile,
    max_tokens: usize,
    options: PreprocessOptions,
) -> Result<PreparedImage, VisionIspError> {
    validate_source_size(src.width, src.height)?;
    let (w, h) = (src.width, src.height);
    let budget = max_tokens.max(1);
    let full = plan_resize(w, h, profile, budget)?;
    let single = |plan: ResizePlan, route: VisionRoute| -> PreparedImage {
        let downscaling = plan.width < w || plan.height < h;
        let filter = resolve_resample_filter(profile, &options, downscaling);
        let image = render_plan_with_filter(src, &plan, profile, filter);
        PreparedImage {
            source_width: w,
            source_height: h,
            tiles: vec![global_tile(src, image, &plan)],
            remosaic_used: false,
            overlap_px: profile.factor,
            route,
            global_filter: downscaling.then_some(filter),
        }
    };
    if fits_budget(w, h, &full) {
        let small = (UPSCALE_SMALL_MIN_SHORT..UPSCALE_SMALL_MAX_SHORT).contains(&w.min(h))
            && w.max(h) < UPSCALE_SMALL_MAX_LONG;
        if options.upscale_small && profile.zero_resample_pad && small {
            let energy = compute_energy_grid(src, profile);
            if let Some(up) = plan_density_upscale(w, h, profile, budget, &energy) {
                return Ok(single(up, VisionRoute::DensityUpscale));
            }
        }
        return Ok(single(full, VisionRoute::ZeroResamplePad));
    }
    if !wants_remosaic(w, h, &full, budget, &options) {
        return Ok(single(full, VisionRoute::GlobalDownscale));
    }

    let energy = compute_energy_grid(src, profile);
    let global_fraction = adaptive_global_fraction(w, h, profile, &options, &energy);
    let global_budget = (((budget as f32) * global_fraction).round() as usize).clamp(1, budget);
    let global_plan = plan_resize(w, h, profile, global_budget)?;
    let local = plan_local_tiles(w, h, profile, global_plan.tokens, budget, &options, &energy);
    if budget.saturating_sub(global_plan.tokens) < 4 || local.rects.is_empty() {
        return Ok(single(full, VisionRoute::GlobalDownscale));
    }
    let downscaling = global_plan.width < w || global_plan.height < h;
    let global_filter = resolve_resample_filter(profile, &options, downscaling);
    let global_img = render_plan_with_filter(src, &global_plan, profile, global_filter);
    let mut tiles = Vec::with_capacity(1 + local.rects.len());
    tiles.push(global_tile(src, global_img, &global_plan));
    for rect in local.rects.iter().take(options.max_tiles.saturating_sub(1)) {
        tiles.push(render_local_tile(src, *rect, local.tile_w, local.tile_h, profile));
    }
    Ok(PreparedImage {
        source_width: w,
        source_height: h,
        remosaic_used: tiles.len() > 1,
        tiles,
        overlap_px: local.overlap,
        route: VisionRoute::Remosaic,
        global_filter: downscaling.then_some(global_filter),
    })
}

/// Plan-only counterpart of [`preprocess_image`]'s global/remosaic decision
/// (no pixel work): returns the global plan and the local tiles (empty unless routed
/// to [`VisionRoute::Remosaic`]). Density upscale is not planned here.
pub fn plan_remosaic_for_size(
    width: usize,
    height: usize,
    profile: &VisionProfile,
    max_tokens: usize,
    options: PreprocessOptions,
    energy: &EnergyGrid,
) -> Result<(ResizePlan, LocalTilePlan), VisionIspError> {
    validate_source_size(width, height)?;
    let budget = max_tokens.max(1);
    let full = plan_resize(width, height, profile, budget)?;
    if !wants_remosaic(width, height, &full, budget, &options) {
        let f = profile.factor;
        let empty = LocalTilePlan { rects: Vec::new(), tile_w: f, tile_h: f, overlap: f, per_tile_tokens: 0 };
        return Ok((full, empty));
    }
    let frac = adaptive_global_fraction(width, height, profile, &options, energy);
    let global_budget = (((budget as f32) * frac).round() as usize).clamp(1, budget);
    let global = plan_resize(width, height, profile, global_budget)?;
    let local = plan_local_tiles(width, height, profile, global.tokens, budget, &options, energy);
    Ok((global, local))
}


/// 고주파 셀 비율(정규화 에너지가 `threshold` 이상인 셀 / 전체 셀).
pub fn highfreq_fraction(energy: &EnergyGrid, threshold: f32) -> f32 {
    if energy.values.is_empty() {
        return 0.0;
    }
    let n = energy.values.iter().filter(|&&v| v >= threshold).count();
    n as f32 / energy.values.len() as f32
}

/// 적응형 리모자익 Global 예산 비율.
///
/// - 일반/중밀도: 0.55 (최소 50% 보존)
/// - 초광폭(aspect >= 4.0) 또는 초고밀도(고주파 셀 비율 >= 0.25): 0.25 (로컬 1:1 타일 적극 확대)
pub fn adaptive_global_fraction(
    width: usize,
    height: usize,
    profile: &VisionProfile,
    options: &PreprocessOptions,
    energy: &EnergyGrid,
) -> f32 {
    let aspect = width.max(height) as f32 / width.min(height).max(1) as f32;
    let th = (options
        .highfreq_threshold
        .max(profile.remosaic_tile_policy.highfreq_threshold)
        * 2.0)
        .max(0.10);
    let dense = highfreq_fraction(energy, th) >= 0.25;
    let pixels = (width as u64).saturating_mul(height as u64);
    // 타이포그래피가 촘촘한 4K급 표(예: 3840x2160, f03≈0.64)는 로컬 1:1 타일을 적극 유지한다.
    let table_like = pixels >= 8_000_000 && highfreq_fraction(energy, 0.03) >= 0.62;
    // 64MP 이상 초대형(94MP 지도)과 aspect>=4 초광폭(67MP 파노라마)도 로컬 우선.
    if aspect >= 4.0 || pixels >= 64_000_000 || dense || table_like {
        0.25
    } else {
        0.55
    }
}

// ---------------------------------------------------------------------------
// Active lossless zoom crop (vision_zoom server tool / HD_SM86 shared API)
// ---------------------------------------------------------------------------

/// Minimum short side for a zoom crop before Bicubic AA enlargement (no fake detail).
pub const MIN_ZOOM_SIDE: usize = 384;

#[derive(Debug, Clone)]
pub struct ZoomResult {
    pub image: RgbF32,
    /// Original-image pixel rectangle extracted (before rotation/limit scaling).
    pub source_rect: Rect,
    pub bbox_norm: [f32; 4],
    pub margin: f32,
    pub rotate_deg: i16,
    /// True when a small crop was enlarged with BicubicAa to reach MIN_ZOOM_SIDE.
    pub scaled: bool,
    /// True when 1:1 pixels were kept and only right/bottom patch padding was added.
    pub zero_resample_pad: bool,
    pub enhanced: bool,
    pub scale_x: f32,
    pub scale_y: f32,
    pub tokens: usize,
}

fn rotate_f32(src: &RgbF32, rotate_deg: i16) -> Result<RgbF32, VisionIspError> {
    let deg = rotate_deg.rem_euclid(360);
    if !matches!(deg, 0 | 90 | 180 | 270) {
        return Err(VisionIspError::InvalidProfile(format!(
            "rotate_deg는 0/90/180/270만 지원합니다: {rotate_deg}"
        )));
    }
    if deg == 0 {
        return Ok(src.clone());
    }
    let (w, h) = (src.width, src.height);
    match deg {
        90 => {
            let mut out = RgbF32 { width: h, height: w, data: vec![0.0; w * h * 3] };
            for y in 0..h {
                for x in 0..w {
                    let p = src.pixel(x, y);
                    // clockwise: dst(h-1-y, x) = src(x, y)
                    out.set_pixel(h - 1 - y, x, p);
                }
            }
            Ok(out)
        }
        180 => {
            let mut out = RgbF32 { width: w, height: h, data: vec![0.0; w * h * 3] };
            for y in 0..h {
                for x in 0..w {
                    out.set_pixel(w - 1 - x, h - 1 - y, src.pixel(x, y));
                }
            }
            Ok(out)
        }
        _ => {
            // 270 clockwise = 90 counter-clockwise: dst(y, w-1-x) = src(x, y)
            let mut out = RgbF32 { width: h, height: w, data: vec![0.0; w * h * 3] };
            for y in 0..h {
                for x in 0..w {
                    out.set_pixel(y, w - 1 - x, src.pixel(x, y));
                }
            }
            Ok(out)
        }
    }
}

/// Lossless active zoom: normalize bbox, add margin, crop original f32 pixels,
/// optional 90-degree rotation/contrast stretch, then either keep 1:1 with
/// patch-aligned right/bottom padding or (only when short side < 384px)
/// upscale cleanly with Bicubic AA. Never generates synthetic detail.
pub fn crop_zoom_region(
    orig_f32: &RgbF32,
    bbox_norm: [f32; 4],
    profile: &VisionProfile,
    margin: f32,
    rotate_deg: i16,
    enhance_contrast: bool,
) -> Result<ZoomResult, VisionIspError> {
    if profile.factor == 0 {
        return Err(VisionIspError::InvalidProfile("factor must be > 0".into()));
    }
    if bbox_norm.iter().any(|v| !v.is_finite()) {
        return Err(VisionIspError::InvalidProfile(format!(
            "bbox_norm 유한값 아님: {bbox_norm:?}"
        )));
    }
    let mut x1 = bbox_norm[0].clamp(0.0, 1.0);
    let mut y1 = bbox_norm[1].clamp(0.0, 1.0);
    let mut x2 = bbox_norm[2].clamp(0.0, 1.0);
    let mut y2 = bbox_norm[3].clamp(0.0, 1.0);
    if x2 < x1 { std::mem::swap(&mut x1, &mut x2); }
    if y2 < y1 { std::mem::swap(&mut y1, &mut y2); }
    if x2 <= x1 || y2 <= y1 {
        return Err(VisionIspError::InvalidProfile(format!(
            "bbox_norm 폭/높이가 0입니다: {bbox_norm:?}"
        )));
    }
    let margin = if margin.is_finite() { margin.clamp(0.0, 1.0) } else { 0.05 };
    let dx = (x2 - x1) * margin;
    let dy = (y2 - y1) * margin;
    x1 = (x1 - dx).clamp(0.0, 1.0);
    y1 = (y1 - dy).clamp(0.0, 1.0);
    x2 = (x2 + dx).clamp(0.0, 1.0);
    y2 = (y2 + dy).clamp(0.0, 1.0);

    let w = orig_f32.width;
    let h = orig_f32.height;
    let px1 = (x1 * w as f32).floor().clamp(0.0, (w - 1) as f32) as usize;
    let py1 = (y1 * h as f32).floor().clamp(0.0, (h - 1) as f32) as usize;
    let mut px2 = (x2 * w as f32).ceil().clamp((px1 + 1) as f32, w as f32) as usize;
    let mut py2 = (y2 * h as f32).ceil().clamp((py1 + 1) as f32, h as f32) as usize;
    if px2 <= px1 { px2 = (px1 + 1).min(w); }
    if py2 <= py1 { py2 = (py1 + 1).min(h); }

    let cw = px2 - px1;
    let ch = py2 - py1;
    let mut data = Vec::with_capacity(cw * ch * 3);
    for y in py1..py2 {
        let base = (y * w + px1) * 3;
        data.extend_from_slice(&orig_f32.data[base..base + cw * 3]);
    }
    let crop = RgbF32 { width: cw, height: ch, data };
    let rotated = rotate_f32(&crop, rotate_deg)?;

    let short = rotated.width.min(rotated.height);
    let (mut out, scaled, zero_pad) = if short < MIN_ZOOM_SIDE {
        let s = MIN_ZOOM_SIDE as f32 / short as f32;
        let tw = profile.align_up(((rotated.width as f32) * s).ceil() as usize);
        let th = profile.align_up(((rotated.height as f32) * s).ceil() as usize);
        (
            resample_f32(&rotated, tw.max(profile.factor), th.max(profile.factor), ResampleFilter::BicubicAa),
            true,
            false,
        )
    } else {
        let tw = profile.align_up(rotated.width);
        let th = profile.align_up(rotated.height);
        let out = if tw == rotated.width && th == rotated.height {
            rotated.clone()
        } else {
            pad_right_bottom(&rotated, tw, th, profile.pad_mode)
        };
        let zpad = tw != rotated.width || th != rotated.height || rotated.width % profile.factor != 0 || rotated.height % profile.factor != 0;
        (out, false, zpad)
    };
    if enhance_contrast {
        enhance_low_contrast(&mut out, 0.8);
    }
    let tokens = profile.tokens_for_dims(out.width, out.height);
    let scale_x = out.width as f32 / cw.max(1) as f32;
    let scale_y = out.height as f32 / ch.max(1) as f32;
    let result = ZoomResult {
        image: out,
        source_rect: Rect { x: px1, y: py1, width: cw, height: ch },
        bbox_norm: [x1, y1, x2, y2],
        margin,
        rotate_deg: rotate_deg.rem_euclid(360) as i16,
        scaled,
        zero_resample_pad: zero_pad,
        enhanced: enhance_contrast,
        scale_x,
        scale_y,
        tokens,
    };
    Ok(result)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn pattern_rgb8() -> (usize, usize, Vec<u8>) {
        let (w, h) = (8usize, 7usize);
        let mut rgb = Vec::with_capacity(w * h * 3);
        for y in 0..h {
            for x in 0..w {
                rgb.push(((x * 37 + y * 19) % 256) as u8);
                rgb.push(((x * x * 13 + y * 7 * 5) % 256) as u8);
                rgb.push((((x + y) * 53 + (x * y) * 3) % 256) as u8);
            }
        }
        (w, h, rgb)
    }

    #[test]
    fn five_official_profiles_are_available() {
        let mus = VisionProfile::muse();
        let q = VisionProfile::qwen4();
        let hy = VisionProfile::hy41();
        let mist = VisionProfile::mistral5();
        let gem = VisionProfile::gemma4();
        assert_eq!((mus.factor, mus.patch_size, mus.merge_size), (28, 14, 2));
        assert_eq!(mus.resample_filter, ResampleFilter::Lanczos3);
        assert_eq!(mus.max_pixels, 4096 * 28 * 28);
        assert_eq!((q.factor, q.patch_size, q.merge_size), (32, 16, 2));
        assert_eq!(q.resample_filter, ResampleFilter::BicubicAa);
        assert_eq!(q.max_pixels, 16_777_216);
        assert_eq!(q.native_max_tokens, 16_384);
        assert_eq!((hy.factor, hy.min_pixels, hy.max_pixels), (32, 4096, 4_194_304));
        assert_eq!(hy.patch_layout, PatchLayout::Hy41RasterNewline);
        assert_eq!((mist.factor, mist.max_pixels), (14, 1540 * 1540));
        assert_eq!((gem.factor, gem.patch_size, gem.merge_size), (48, 16, 3));
        assert_eq!(gem.native_max_tokens, 1120);
        assert_eq!(gem.max_pixels, 1120 * 48 * 48);
        assert_eq!(gemma4_snap_soft_tokens(0), 70);
        assert_eq!(gemma4_snap_soft_tokens(69), 70);
        assert_eq!(gemma4_snap_soft_tokens(70), 70);
        assert_eq!(gemma4_snap_soft_tokens(139), 70);
        assert_eq!(gemma4_snap_soft_tokens(140), 140);
        assert_eq!(gemma4_snap_soft_tokens(559), 280);
        assert_eq!(gemma4_snap_soft_tokens(560), 560);
        assert_eq!(gemma4_snap_soft_tokens(1119), 560);
        assert_eq!(gemma4_snap_soft_tokens(1120), 1120);
        assert_eq!(gemma4_snap_soft_tokens(4096), 1120);
        assert_eq!(gem.norm_mean, [0.0; 3]);
        assert!(!gem.remosaic_tile_policy.enabled_by_default);
        assert!(mus.remosaic_tile_policy.enabled_by_default);
        assert!(q.remosaic_tile_policy.enabled_by_default);
        assert!(hy.remosaic_tile_policy.enabled_by_default);
        assert!(mist.remosaic_tile_policy.enabled_by_default);
        // Gemma-4는 env 미설정 시 OFF, DS_VISION_REMOSAIC=1 명시 옵트인 시 ON 유지.
        let gem_off = PreprocessOptions::from_raw_for(None, None, None, None, Some(gem.remosaic_tile_policy.enabled_by_default));
        assert!(!gem_off.remosaic);
        let gem_on = PreprocessOptions::from_raw_for(Some("1"), None, None, None, Some(gem.remosaic_tile_policy.enabled_by_default));
        assert!(gem_on.remosaic);
        let q_on = PreprocessOptions::from_raw_for(None, None, None, None, Some(q.remosaic_tile_policy.enabled_by_default));
        assert!(q_on.remosaic);
        let q_off = PreprocessOptions::from_raw_for(Some("0"), None, None, None, Some(q.remosaic_tile_policy.enabled_by_default));
        assert!(!q_off.remosaic);
        assert!(VisionProfile::by_id("qwen4").is_some());
        assert!(VisionProfile::by_id("gemma4").is_some());
        assert!(VisionProfile::by_id("unknown").is_none());
    }

    #[test]
    fn zero_resample_pad_is_bit_identical_and_axis_aligned() {
        let (w, h, rgb) = pattern_rgb8();
        let src = RgbF32::from_rgb8(w, h, &rgb).unwrap();
        for profile in [VisionProfile::muse(), VisionProfile::qwen4(), VisionProfile::hy41()] {
            let opts = PreprocessOptions { remosaic: false, ..Default::default() };
            let prep = preprocess_image(&src, &profile, profile.native_max_tokens, opts).unwrap();
            assert_eq!(prep.tiles.len(), 1);
            let tile = &prep.tiles[0];
            assert!(tile.zero_resample_pad);
            assert!(!tile.resized);
            assert_eq!(tile.image.width % profile.factor, 0);
            assert_eq!(tile.image.height % profile.factor, 0);
            assert!(tile.image.width >= w && tile.image.height >= h);
            // Original top-left region is bit-identical (f32 bits, no rounding).
            for y in 0..h {
                for x in 0..w {
                    assert_eq!(tile.image.pixel(x, y), src.pixel(x, y));
                }
            }
            // Right/bottom padding replicates the edge.
            for y in 0..h {
                assert_eq!(tile.image.pixel(w, y), src.pixel(w - 1, y));
            }
            assert_eq!(tile.image.pixel(0, h), src.pixel(0, h - 1));
        }
    }

    #[test]
    fn bicubic_aa_matches_official_torchvision_reference() {
        let (w, h, rgb) = pattern_rgb8();
        let src = RgbF32::from_rgb8(w, h, &rgb).unwrap();
        let out = resample_f32(&src, 5, 4, ResampleFilter::BicubicAa);
        // Reference: torchvision 0.23 `tvF.resize(..., BICUBIC, antialias=True)` float output.
        let expected: [f32; 60] = [
            19.6553, 16.022, 38.6175, 77.0802, 61.5798, 134.8926, 137.0055, 176.1763, 156.0973, 207.5886,
            147.6442, 59.9776, 99.1788, 176.5915, 129.6337, 51.6061, 74.6487, 143.6982, 109.0195, 132.1105,
            153.7192, 176.5892, 137.8058, 79.904, 183.0336, 102.5436, 148.6945, 38.4292, 154.0563, 89.1224,
            86.5095, 143.1267, 133.3848, 143.7117, 167.7796, 82.3661, 213.2099, 79.5604, 160.096, 86.8853,
            165.4212, 94.8596, 55.663, 78.6166, 119.6181, 118.4603, 206.5188, 60.8476, 182.5594, 120.1864,
            154.7166, 166.1938, 92.8029, 83.9027, 43.6119, 142.6512, 135.7568, 94.9666, 93.4233, 164.6074,
        ];
        let mut max_err = 0.0f32;
        for (i, &e) in expected.iter().enumerate() {
            max_err = max_err.max((out.data[i] - e).abs());
        }
        assert!(max_err < 1.5, "Bicubic AA max_err={max_err}");
    }

    #[test]
    fn lanczos3_is_close_to_pil_lanczos() {
        let (w, h, rgb) = pattern_rgb8();
        let src = RgbF32::from_rgb8(w, h, &rgb).unwrap();
        let out = resample_f32(&src, 5, 4, ResampleFilter::Lanczos3);
        let expected: [u8; 60] = [
            18, 16, 30, 77, 57, 142, 132, 174, 158, 214, 155, 51, 100, 174, 136, 50, 70, 152, 106, 136,
            158, 180, 146, 70, 188, 88, 158, 33, 161, 86, 86, 143, 134, 141, 173, 73, 223, 78, 170, 85,
            170, 90, 50, 74, 116, 115, 213, 54, 188, 116, 163, 168, 85, 80, 34, 154, 133, 99, 88, 173,
        ];
        let mut max_err = 0.0f32;
        for (i, &e) in expected.iter().enumerate() {
            max_err = max_err.max((out.data[i] - e as f32).abs());
        }
        assert!(max_err <= 2.5, "Lanczos3 max_err={max_err}");
    }

    #[test]
    fn high_frequency_remosaic_covers_text_with_overlap_and_1to1_pixels() {
        let (w, h) = (1024usize, 256usize);
        let mut rgb = vec![255u8; w * h * 3];
        // Dense checkerboard high-frequency strip across the whole width.
        for y in 0..h {
            for x in 0..w {
                let on = ((x / 4) + (y / 4)) % 2 == 0;
                if on {
                    let i = (y * w + x) * 3;
                    rgb[i] = 0;
                    rgb[i + 1] = 0;
                    rgb[i + 2] = 0;
                }
            }
        }
        let src = RgbF32::from_rgb8(w, h, &rgb).unwrap();
        let profile = VisionProfile::qwen4();
        let opts = PreprocessOptions { remosaic: true, max_tiles: 5, ..Default::default() };
        let prep = preprocess_image(&src, &profile, 64, opts).unwrap();
        assert!(prep.remosaic_used);
        assert!(prep.tiles.len() >= 2 && prep.tiles.len() <= 5);
        let locals: Vec<&ProcessedTile> = prep.tiles.iter().filter(|t| !t.is_global).collect();
        assert!(!locals.is_empty());
        for tile in &locals {
            assert!(!tile.resized);
            assert!(tile.zero_resample_pad);
            assert_eq!(tile.image.width % profile.factor, 0);
            assert_eq!(tile.image.height % profile.factor, 0);
            assert_eq!(tile.source_rect.x % profile.factor, 0);
            assert_eq!(tile.source_rect.y % profile.factor, 0);
            // 1:1 original pixels preserved bit-exactly.
            for y in 0..tile.source_rect.height.min(tile.image.height) {
                for x in 0..tile.source_rect.width.min(tile.image.width) {
                    assert_eq!(
                        tile.image.pixel(x, y),
                        src.pixel(tile.source_rect.x + x, tile.source_rect.y + y)
                    );
                }
            }
        }
        // Adjacent planned tiles overlap by at least one factor cell.
        if locals.len() >= 2 {
            let a = locals[0].source_rect;
            let b = locals[1].source_rect;
            let overlap_x = (a.x + a.width).min(b.x + b.width).saturating_sub(a.x.max(b.x));
            let overlap_y = (a.y + a.height).min(b.y + b.height).saturating_sub(a.y.max(b.y));
            assert!(overlap_x >= profile.factor || overlap_y >= profile.factor);
        }
        // Total planned tokens stay inside the requested budget.
        let total_tokens: usize = prep.tiles.iter().map(|t| t.tokens).sum();
        assert!(total_tokens <= 64, "total_tokens={total_tokens}");
    }

    #[test]
    fn remosaic_disabled_matches_global_only() {
        let (w, h, rgb) = pattern_rgb8();
        let src = RgbF32::from_rgb8(w, h, &rgb).unwrap();
        let profile = VisionProfile::qwen4();
        let on = preprocess_image(&src, &profile, 1, PreprocessOptions { remosaic: true, max_tiles: 5, ..Default::default() }).unwrap();
        let off = preprocess_image(&src, &profile, 1, PreprocessOptions { remosaic: false, max_tiles: 5, ..Default::default() }).unwrap();
        assert_eq!(on.tiles.len(), 1);
        assert_eq!(off.tiles.len(), 1);
        assert_eq!(on.tiles[0].image, off.tiles[0].image);
    }

    #[test]
    fn low_contrast_stretch_preserves_resolution_and_dimensions() {
        let mut img = RgbF32::new(4, 2, (0..24).map(|i| 100.0 + (i % 24) as f32).collect()).unwrap();
        let before = img.clone();
        enhance_low_contrast(&mut img, 0.8);
        assert_eq!((img.width, img.height), (4, 2));
        let min_b = before.data.iter().cloned().fold(f32::INFINITY, f32::min);
        let max_b = before.data.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
        let min_a = img.data.iter().cloned().fold(f32::INFINITY, f32::min);
        let max_a = img.data.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
        assert!(max_a - min_a >= max_b - min_b);
    }

    #[test]
    fn env_parser_defaults_and_clamps() {
        let d = PreprocessOptions::from_raw(None, None, None, None);
        assert!(d.remosaic);
        assert_eq!(d.max_tiles, 5);
        let off = PreprocessOptions::from_raw(Some("0"), Some("99"), Some("0.2"), Some("1"));
        assert!(!off.remosaic);
        assert_eq!(off.max_tiles, 12);
        assert_eq!(off.highfreq_threshold, 0.2);
        assert!(off.low_contrast_enhance);
    }

    #[test]
    fn accepts_94mp_subway_map_and_plans_bounded_tiles() {
        // 10995 x 8548 = 93,985,260 px (~94 MP)
        let (w, h) = (10_995usize, 8_548usize);
        assert_eq!((w * h) as u64, 93_985_260);
        validate_source_size(w, h).unwrap();
        assert!(validate_source_size(20_000, 20_000).is_err());
        let profile = VisionProfile::qwen4();
        let cell = (profile.factor * 4).max(16);
        let cols = w.div_ceil(cell);
        let rows = h.div_ceil(cell);
        // Top-left high-frequency map block, rest blank.
        let mut values = vec![0.0f32; cols * rows];
        for y in 0..rows.min(8) {
            for x in 0..cols.min(8) {
                values[y * cols + x] = 0.8;
            }
        }
        let energy = EnergyGrid::from_cells(w, h, cell, cell, cols, rows, values).unwrap();
        let opts = PreprocessOptions { remosaic: true, max_tiles: 5, ..Default::default() };
        let (global, local) = plan_remosaic_for_size(w, h, &profile, 4096, opts, &energy).unwrap();
        assert_eq!(global.width % profile.factor, 0);
        assert!(global.tokens <= 2300);
        assert!(!local.rects.is_empty());
        assert!(local.rects.len() <= 4);
        for r in &local.rects {
            assert_eq!(r.x % profile.factor, 0);
            assert_eq!(r.y % profile.factor, 0);
            assert_eq!(local.tile_w % profile.factor, 0);
            assert!(r.width > 0 && r.height > 0);
        }
        let local_tokens = local.rects.len() * profile.tokens_for_dims(local.tile_w, local.tile_h);
        assert!(global.tokens + local_tokens <= 4096);
    }

    #[test]
    fn crop_zoom_region_lossless_margin_rotation_and_small_upscale() {
        let (w, h) = (200usize, 120usize);
        let mut rgb = Vec::with_capacity(w * h * 3);
        for y in 0..h {
            for x in 0..w {
                rgb.push((x % 256) as u8);
                rgb.push((y % 256) as u8);
                rgb.push(((x + y) % 256) as u8);
            }
        }
        let src = RgbF32::from_rgb8(w, h, &rgb).unwrap();
        let profile = VisionProfile::qwen4();
        // Large area >=384? Here crop 100x60 with margin .05 -> still <384 so it upscales.
        let z = crop_zoom_region(&src, [0.1, 0.1, 0.5, 0.5], &profile, 0.05, 0, false).unwrap();
        assert_eq!(z.image.width % profile.factor, 0);
        assert_eq!(z.image.height % profile.factor, 0);
        assert!(z.scaled);
        assert!(z.image.width >= MIN_ZOOM_SIDE / 2);
        assert_eq!(z.rotate_deg, 0);
        // 1:1 no-resample path: bbox covering most of a large image
        let (lw, lh) = (800usize, 600usize);
        let mut large = vec![0f32; lw * lh * 3];
        for y in 0..lh {
            for x in 0..lw {
                let i = (y * lw + x) * 3;
                large[i] = (x % 200) as f32;
                large[i + 1] = (y % 300) as f32;
                large[i + 2] = 77.0;
            }
        }
        let big = RgbF32::new(lw, lh, large).unwrap();
        let z1 = crop_zoom_region(&big, [0.05, 0.05, 0.95, 0.95], &profile, 0.0, 0, false).unwrap();
        assert!(!z1.scaled && z1.zero_resample_pad);
        assert_eq!(z1.image.width % profile.factor, 0);
        assert_eq!(z1.image.height % profile.factor, 0);
        // original crop pixels bit-identical
        for y in 0..z1.source_rect.height {
            for x in 0..z1.source_rect.width {
                assert_eq!(
                    z1.image.pixel(x, y),
                    big.pixel(z1.source_rect.x + x, z1.source_rect.y + y)
                );
            }
        }
        // 90/180/270 rotation dimensions and pixel mapping
        let z90 = crop_zoom_region(&big, [0.2, 0.2, 0.5, 0.5], &profile, 0.0, 90, true).unwrap();
        assert_eq!(z90.rotate_deg, 90);
        assert!(z90.enhanced);
        let z180 = crop_zoom_region(&big, [0.2, 0.2, 0.5, 0.5], &profile, 0.0, 180, false).unwrap();
        let zbase = crop_zoom_region(&big, [0.2, 0.2, 0.5, 0.5], &profile, 0.0, 0, false).unwrap();
        assert_eq!(z180.image.width, zbase.image.width);
        assert_eq!(z180.image.height, zbase.image.height);
        assert_eq!(z90.image.width, zbase.image.height);
        assert_eq!(z90.image.height, zbase.image.width);
        let z270 = crop_zoom_region(&big, [0.2, 0.2, 0.5, 0.5], &profile, 0.0, 270, false).unwrap();
        assert_eq!(z270.image.width, zbase.image.height);
        assert_eq!(z270.image.height, zbase.image.width);
        assert_eq!(z90.rotate_deg, 90);
        assert!(crop_zoom_region(&big, [0.2, 0.2, 0.2, 0.5], &profile, 0.0, 0, false).is_err());
        assert!(crop_zoom_region(&big, [0.0, 0.0, 0.5, 0.5], &profile, 0.0, 45, false).is_err());
    }

    #[test]
    fn adaptive_budget_preserves_global_half_for_moderate_and_uses_local_for_extreme() {
        let profile = VisionProfile::qwen4();
        let opts = PreprocessOptions { remosaic: true, max_tiles: 5, ..Default::default() };
        // moderate: normal aspect, sparse high-frequency -> global >= 50%
        let cell = 128;
        let cols = 32; let rows = 16;
        let mut vals = vec![0.0f32; cols * rows];
        vals[0] = 0.5; vals[1] = 0.4;
        let e_mod = EnergyGrid::from_cells(4096, 2048, cell, cell, cols, rows, vals).unwrap();
        let frac_mod = adaptive_global_fraction(4096, 2048, &profile, &opts, &e_mod);
        assert!(frac_mod >= 0.5, "frac_mod={frac_mod}");
        // extreme aspect
        let frac_wide = adaptive_global_fraction(8000, 1000, &profile, &opts, &e_mod);
        assert!(frac_wide <= 0.3, "frac_wide={frac_wide}");
        // dense high-frequency
        let e_dense = EnergyGrid::from_cells(4096, 2048, cell, cell, cols, rows, vec![0.8; cols * rows]).unwrap();
        let frac_dense = adaptive_global_fraction(4096, 2048, &profile, &opts, &e_dense);
        assert!(frac_dense <= 0.3, "frac_dense={frac_dense}");
        // end-to-end: moderate image that exceeds budget still gives global >= 50% budget
        let (w, h) = (1024usize, 512usize);
        let mut rgb = vec![255u8; w * h * 3];
        for y in 100..260 {
            for x in 20..180 {
                if ((x / 3) + (y / 3)) % 2 == 0 {
                    let i = (y * w + x) * 3; rgb[i] = 0; rgb[i+1] = 0; rgb[i+2] = 0;
                }
            }
        }
        let src = RgbF32::from_rgb8(w, h, &rgb).unwrap();
        let prep = preprocess_image(&src, &profile, 64, opts).unwrap();
        assert!(prep.tiles[0].tokens >= 32, "global tokens={}", prep.tiles[0].tokens);
        assert!(prep.tiles[0].tokens < 64);
        assert!(prep.tiles.len() > 1);
    }

    fn luma(p: [f32; 3]) -> f32 {
        0.299 * p[0] + 0.587 * p[1] + 0.114 * p[2]
    }

    fn min_luma(img: &RgbF32) -> f32 {
        (0..img.height)
            .flat_map(|y| (0..img.width).map(move |x| (x, y)))
            .map(|(x, y)| luma(img.pixel(x, y)))
            .fold(f32::INFINITY, f32::min)
    }

    fn white(w: usize, h: usize) -> Vec<f32> {
        vec![255.0f32; w * h * 3]
    }

    fn ink(data: &mut [f32], w: usize, x: usize, y: usize) {
        let i = (y * w + x) * 3;
        data[i..i + 3].copy_from_slice(&[0.0, 0.0, 0.0]);
    }

    #[test]
    fn dpid_keeps_1px_strokes_decimal_points_and_minus_signs_at_every_phase() {
        // 4x binning (64 -> 16). Each glyph element is drawn at all 4 sub-pixel phases:
        // a nearest/center-reference filter would drop 3 of 4 phases entirely.
        let (w, h) = (64usize, 64usize);
        for phase in 0..4usize {
            let mut stroke = white(w, h); // '|' / 'l' / 1 px 자모 획
            for y in 0..h {
                ink(&mut stroke, w, 32 + phase, y);
            }
            let mut minus = white(w, h); // '-' (1 px horizontal)
            for x in 16..48 {
                ink(&mut minus, w, x, 20 + phase);
            }
            let mut dot = white(w, h); // '.' (2x2 px)
            for (dx, dy) in [(0, 0), (1, 0), (0, 1), (1, 1)] {
                ink(&mut dot, w, 40 + phase + dx, 40 + phase + dy);
            }
            for data in [stroke, minus, dot] {
                let src = RgbF32::new(w, h, data).unwrap();
                let bic = resample_f32(&src, 16, 16, ResampleFilter::BicubicAa);
                let dpid = resample_f32(&src, 16, 16, ResampleFilter::DpidSimilarity);
                let (lb, ld) = (min_luma(&bic), min_luma(&dpid));
                // Bicubic melts the element into light gray; DPID keeps it dark.
                assert!(ld < 150.0, "phase {phase}: dpid darkest {ld:.1}");
                assert!(ld < lb - 40.0, "phase {phase}: dpid {ld:.1} vs bicubic {lb:.1}");
            }
        }
    }

    #[test]
    fn dpid_is_convex_without_overshoot_and_keeps_flat_regions() {
        // Flat color stays exactly flat.
        let flat = RgbF32::new(32, 32, vec![117.0; 32 * 32 * 3]).unwrap();
        let out = dpid_downsample_f32(&flat, 8, 8);
        assert!(out.data.iter().all(|&v| (v - 117.0).abs() < 1e-3));
        // Non-integer scale on a hard step + texture: output within input range per channel.
        let (w, h) = (100usize, 70usize);
        let mut data = Vec::with_capacity(w * h * 3);
        for y in 0..h {
            for x in 0..w {
                let base = if x < 47 { 20.0 } else { 235.0 };
                data.push(base);
                data.push(((x * 7 + y * 3) % 200) as f32 + 30.0);
                data.push(if (x + y) % 5 == 0 { 250.0 } else { 90.0 });
            }
        }
        let src = RgbF32::new(w, h, data).unwrap();
        let d = dpid_downsample_f32(&src, 37, 23);
        assert_eq!((d.width, d.height, d.data.len()), (37, 23, 37 * 23 * 3));
        for c in 0..3 {
            let lo = src.data.iter().skip(c).step_by(3).cloned().fold(f32::INFINITY, f32::min);
            let hi = src.data.iter().skip(c).step_by(3).cloned().fold(f32::NEG_INFINITY, f32::max);
            assert!(d.data.iter().skip(c).step_by(3).all(|&v| v >= lo - 1e-3 && v <= hi + 1e-3));
        }
        // Upscaled axis falls back to BicubicAa.
        let up = dpid_downsample_f32(&src, 120, 60);
        assert_eq!(up, resample_f32(&src, 120, 60, ResampleFilter::BicubicAa));
    }

    #[test]
    fn binning_switch_resolves_filters() {
        assert_eq!(parse_binning_mode(None), BinningMode::Official);
        assert_eq!(parse_binning_mode(Some("dpid")), BinningMode::DpidSimilarity);
        assert_eq!(parse_binning_mode(Some(" Bicubic ")), BinningMode::BicubicAa);
        assert_eq!(parse_binning_mode(Some("official")), BinningMode::Official);
        assert!(parse_flag_default_on(None));
        assert!(!parse_flag_default_on(Some("0")));
        assert!(!parse_flag_default_off(None));
        assert!(parse_flag_default_off(Some(" On ")));
        let def = PreprocessOptions::default();
        assert_eq!(def.binning, BinningMode::Official);
        assert!(!def.upscale_small);
        let d = def.with_binning(BinningMode::DpidSimilarity);
        let q = VisionProfile::qwen4();
        let m = VisionProfile::muse();
        assert_eq!(resolve_resample_filter(&q, &d, true), ResampleFilter::DpidSimilarity);
        assert_eq!(resolve_resample_filter(&q, &d, false), ResampleFilter::BicubicAa);
        let b = d.with_binning(BinningMode::BicubicAa);
        assert_eq!(resolve_resample_filter(&m, &b, true), ResampleFilter::BicubicAa);
        let o = d.with_binning(BinningMode::Official);
        assert_eq!(resolve_resample_filter(&m, &o, true), ResampleFilter::Lanczos3);
    }

    /// 620x1058 ChartQA-like page: dark 8 px "digits" on white in a grid.
    fn chart_like(w: usize, h: usize) -> RgbF32 {
        let mut data = white(w, h);
        for y in 0..h {
            for x in 0..w {
                let (cx, cy) = (x % 40, y % 30);
                if (cx < 6 && cy < 8 && (cx == 0 || cx == 5 || cy == 0 || cy == 7)) || y % 150 == 0 {
                    ink(&mut data, w, x, y);
                }
            }
        }
        RgbF32::new(w, h, data).unwrap()
    }

    #[test]
    fn density_upscale_routes_small_charts_within_budget() {
        let q = VisionProfile::qwen4();
        let src = chart_like(620, 1058);
        let e = compute_energy_grid(&src, &q);
        let plan = plan_density_upscale(620, 1058, &q, 4096, &e).unwrap();
        assert!(plan.density_upscaled && !plan.zero_resample_pad);
        assert_eq!((plan.width % 32, plan.height % 32), (0, 0));
        assert!((1.9..=2.05).contains(&plan.scale_x), "scale {}", plan.scale_x);
        assert!(plan.tokens <= 4096);
        // Budget-limited: 1024 tokens still allow >= 1.25x; 900 tokens do not.
        let p1024 = plan_density_upscale(620, 1058, &q, 1024, &e).unwrap();
        assert!(p1024.tokens <= 1024 && p1024.scale_x >= 1.2);
        assert!(plan_density_upscale(620, 1058, &q, 900, &e).is_none());
        // Blank page / large / tiny sources are never upscaled.
        let blank = RgbF32::new(620, 1058, white(620, 1058)).unwrap();
        let eb = compute_energy_grid(&blank, &q);
        assert!(plan_density_upscale(620, 1058, &q, 4096, &eb).is_none());
        assert!(plan_density_upscale(1200, 1600, &q, 4096, &e).is_none());
        assert!(plan_density_upscale(80, 90, &q, 4096, &e).is_none());
        // End-to-end route + A/B switch (OFF keeps bit-identical 1:1 padding).
        let on = preprocess_image(&src, &q, 4096, PreprocessOptions::default().with_upscale_small(true)).unwrap();
        assert_eq!(on.route, VisionRoute::DensityUpscale);
        assert!(on.tiles[0].resized && on.global_filter.is_none());
        // Default is OFF since stage 6 (ChartQA gain 0, latency 4~7x on 3090).
        let off_opts = PreprocessOptions::default();
        let off = preprocess_image(&src, &q, 4096, off_opts).unwrap();
        assert_eq!(off.route, VisionRoute::ZeroResamplePad);
        assert!(off.tiles[0].zero_resample_pad && !off.tiles[0].resized);
        assert_eq!(off.tiles[0].image.pixel(100, 100), src.pixel(100, 100));
    }

    #[test]
    fn hybrid_router_by_global_scale_and_aspect() {
        let q = VisionProfile::qwen4();
        let opts = PreprocessOptions::default().with_binning(BinningMode::DpidSimilarity);
        // Mild overflow (global scale ~0.92): one DPID global view, no tiles.
        let mild = chart_like(640, 480);
        let p = preprocess_image(&mild, &q, 256, opts).unwrap();
        assert_eq!(p.route, VisionRoute::GlobalDownscale);
        assert_eq!(p.tiles.len(), 1);
        assert_eq!(p.global_filter, Some(ResampleFilter::DpidSimilarity));
        let pb = preprocess_image(&mild, &q, 256, opts.with_binning(BinningMode::BicubicAa)).unwrap();
        assert_eq!(pb.global_filter, Some(ResampleFilter::BicubicAa));
        assert_eq!(pb.tiles[0].image.width, p.tiles[0].image.width);
        assert_ne!(pb.tiles[0].image, p.tiles[0].image);
        // Heavy overflow (global scale ~0.58): remosaic with 1:1 local tiles.
        let heavy = chart_like(1024, 768);
        let r = preprocess_image(&heavy, &q, 256, opts).unwrap();
        assert_eq!(r.route, VisionRoute::Remosaic);
        assert!(r.remosaic_used && r.tiles.len() > 1);
        assert!(r.tiles.iter().map(|t| t.tokens).sum::<usize>() <= 256);
        // Ultra-wide (aspect 5.1) is remosaiced even at a moderate global scale.
        let wide = chart_like(1024, 200);
        let rw = preprocess_image(&wide, &q, 160, opts).unwrap();
        assert_eq!(rw.route, VisionRoute::Remosaic);
        // Remosaic OFF degrades to a single global view.
        let off = PreprocessOptions { remosaic: false, ..opts };
        assert_eq!(preprocess_image(&heavy, &q, 256, off).unwrap().route, VisionRoute::GlobalDownscale);
        // Fits: 1:1 padding.
        let fit = preprocess_image(&heavy, &q, 4096, opts.with_upscale_small(false)).unwrap();
        assert_eq!(fit.route, VisionRoute::ZeroResamplePad);
    }

    #[test]
    fn fit_to_token_budget_uses_binning_filter() {
        let q = VisionProfile::qwen4();
        let src = chart_like(640, 480);
        let dpid = PreprocessOptions::default().with_binning(BinningMode::DpidSimilarity);
        let (img, plan) = fit_to_token_budget(&src, &q, 64, &dpid).unwrap();
        assert!(plan.tokens <= 64);
        assert_eq!((img.width, img.height), (plan.width, plan.height));
        assert_eq!(img, dpid_downsample_f32(&src, plan.width, plan.height));
        // Default (official) = the profile's BicubicAa for Qwen4.
        let (img_o, _) = fit_to_token_budget(&src, &q, 64, &PreprocessOptions::default()).unwrap();
        assert_eq!(img_o, resample_f32(&src, plan.width, plan.height, ResampleFilter::BicubicAa));
        let (same, p2) = fit_to_token_budget(&src, &q, 4096, &PreprocessOptions::default()).unwrap();
        assert!(p2.zero_resample_pad);
        assert_eq!(same.pixel(639, 479), src.pixel(639, 479));
    }
}
