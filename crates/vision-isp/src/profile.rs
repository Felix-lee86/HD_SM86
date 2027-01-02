//! Declarative per-model vision premises.
//!
//! Model crates inject one of these profiles into [`crate::preprocess_bytes`] /
//! [`crate::plan_remosaic`] instead of branching on model ids inside the ISP.

/// Resampling filter, evaluated in f32 (BicubicAa/Lanczos3 separable antialiased taps).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ResampleFilter {
    /// Torchvision/PIL BICUBIC with antialias=true (cubic a = -0.5).
    BicubicAa,
    /// PIL LANCZOS (support 3, antialias=true).
    Lanczos3,
    /// DPID detail-preserving binning (Weber et al., SIGGRAPH 2016): footprint pixels are
    /// weighted by their distance from the local mean, so thin strokes/'.'/'-' stay dark.
    /// Downscale only (upscaled axes fall back to BicubicAa); see `dpid_downsample_f32`.
    DpidSimilarity,
}

/// How target dimensions are chosen from the token/pixel budget.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ResizeRule {
    /// Official Qwen2VL/Hy4.1 style `smart_resize(height, width, factor, min_pixels, max_pixels)`.
    AspectBudget,
    /// Official Muse-Glimmer grid selection under `max_image_tokens`.
    MuseGrid,
}

/// Value used for right/bottom patch alignment padding.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PadMode {
    /// Replicate the last row/column (no synthetic content).
    Edge,
    /// Fill with the image mean per channel.
    Mean,
    /// Fill with white (255).
    White,
}

/// Model patch/pixel packing convention. The ISP keeps the model-neutral f32
/// tensor and tags its layout so model encoders can pack without re-deciding
/// preprocessing policy.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PatchLayout {
    Qwen4Merged2x2,
    MuseWindowed,
    Hy41RasterNewline,
    Mistral5Raster,
    Gemma4Pool3x3,
}

/// High-frequency adaptive remosaic tile policy.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RemosaicPolicy {
    /// Default when `DS_VISION_REMOSAIC` is unset.
    pub enabled_by_default: bool,
    /// Maximum total tiles including the global view (>= 1).
    pub max_tiles: usize,
    /// Sobel-energy threshold in [0, 1] (normalized by 1020 = 4 * 255).
    pub highfreq_threshold: f32,
    /// Overlap between adjacent local tiles, measured in `factor` cells.
    pub overlap_cells: usize,
}

/// One model's complete, declarative vision input profile.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct VisionProfile {
    pub id: &'static str,
    pub patch_size: usize,
    pub merge_size: usize,
    pub temporal_patch_size: usize,
    /// Spatial alignment unit = patch_size * merge_size (48 for Gemma-4 3x3 pool).
    pub factor: usize,
    pub resample_filter: ResampleFilter,
    pub resize_rule: ResizeRule,
    /// Keep original pixels 1:1 and pad right/bottom to `factor` when the source
    /// fits inside the token budget.
    pub zero_resample_pad: bool,
    pub pad_mode: PadMode,
    pub norm_mean: [f32; 3],
    pub norm_std: [f32; 3],
    pub rescale: f32,
    pub min_pixels: usize,
    pub max_pixels: usize,
    pub native_max_tokens: usize,
    pub aspect_max: f64,
    pub patch_layout: PatchLayout,
    pub remosaic_tile_policy: RemosaicPolicy,
}

const DEFAULT_REMOSAIC: RemosaicPolicy = RemosaicPolicy {
    enabled_by_default: true,
    max_tiles: 5,
    highfreq_threshold: 0.06,
    overlap_cells: 1,
};

/// Gemma-4 공식 학습 soft-token 티어 (`transformers 5.5.3`
/// `image_processing_pil_gemma4.py`). 최대 1120토큰 = 10,080패치 <= position_embedding_size 10,240.
pub const GEMMA4_SOFT_TOKEN_TIERS: [usize; 5] = [70, 140, 280, 560, 1120];

/// 예산 이하의 가장 큰 Gemma-4 공식 지원 티어로 스냅한다(최소 70, 최대 1120, 초과 외삽 금지).
pub fn gemma4_snap_soft_tokens(budget: usize) -> usize {
    GEMMA4_SOFT_TOKEN_TIERS
        .iter()
        .copied()
        .rev()
        .find(|&t| t <= budget)
        .unwrap_or(GEMMA4_SOFT_TOKEN_TIERS[0])
}

impl VisionProfile {
    /// Official Muse-Glimmer-1.5 (`processor_config.json`): patch14 merge2 -> 28,
    /// resample=1 (LANCZOS), max_image_tokens=4096, mean/std 0.5.
    pub fn muse() -> Self {
        Self {
            id: "muse",
            patch_size: 14,
            merge_size: 2,
            temporal_patch_size: 2,
            factor: 28,
            resample_filter: ResampleFilter::Lanczos3,
            resize_rule: ResizeRule::MuseGrid,
            zero_resample_pad: true,
            pad_mode: PadMode::Edge,
            norm_mean: [0.5; 3],
            norm_std: [0.5; 3],
            rescale: 1.0 / 255.0,
            min_pixels: 0,
            max_pixels: 4096 * 28 * 28,
            native_max_tokens: 4096,
            aspect_max: 200.0,
            patch_layout: PatchLayout::MuseWindowed,
            remosaic_tile_policy: DEFAULT_REMOSAIC,
        }
    }

    /// Official Qwen4-35B-A3B (`preprocessor_config.json`): patch16 merge2 -> 32,
    /// longest_edge=16,777,216 px (16,384 tokens), shortest_edge=65,536,
    /// BICUBIC antialias=True, mean/std 0.5.
    pub fn qwen4() -> Self {
        Self {
            id: "qwen4",
            patch_size: 16,
            merge_size: 2,
            temporal_patch_size: 2,
            factor: 32,
            resample_filter: ResampleFilter::BicubicAa,
            resize_rule: ResizeRule::AspectBudget,
            zero_resample_pad: true,
            pad_mode: PadMode::Edge,
            norm_mean: [0.5; 3],
            norm_std: [0.5; 3],
            rescale: 1.0 / 255.0,
            min_pixels: 65_536,
            max_pixels: 16_777_216,
            native_max_tokens: 16_384,
            aspect_max: 200.0,
            patch_layout: PatchLayout::Qwen4Merged2x2,
            remosaic_tile_policy: DEFAULT_REMOSAIC,
        }
    }

    /// Official Hy4.1-flash SigLIP2 (`HYV4VLImageProcessor`): factor=32,
    /// min_pixels=4096, max_pixels=4,194,304 (4096 tokens), BICUBIC hardcoded.
    pub fn hy41() -> Self {
        Self {
            id: "hy41",
            patch_size: 16,
            merge_size: 2,
            temporal_patch_size: 1,
            factor: 32,
            resample_filter: ResampleFilter::BicubicAa,
            resize_rule: ResizeRule::AspectBudget,
            zero_resample_pad: true,
            pad_mode: PadMode::Edge,
            norm_mean: [0.5; 3],
            norm_std: [0.5; 3],
            rescale: 1.0 / 255.0,
            min_pixels: 4096,
            max_pixels: 4_194_304,
            native_max_tokens: 4096,
            aspect_max: 200.0,
            patch_layout: PatchLayout::Hy41RasterNewline,
            remosaic_tile_policy: DEFAULT_REMOSAIC,
        }
    }

    /// Mistral5-Nemochonk-Nano (`nemochonk_vision`): patch14, image_size=1540
    /// (= 110 patches), no spatial merge; normalized to [0,1] (mean=0/std=1).
    pub fn mistral5() -> Self {
        let side = 1540usize;
        Self {
            id: "mistral5",
            patch_size: 14,
            merge_size: 1,
            temporal_patch_size: 1,
            factor: 14,
            resample_filter: ResampleFilter::BicubicAa,
            resize_rule: ResizeRule::AspectBudget,
            zero_resample_pad: true,
            pad_mode: PadMode::Edge,
            norm_mean: [0.0; 3],
            norm_std: [1.0; 3],
            rescale: 1.0 / 255.0,
            min_pixels: 14 * 14,
            max_pixels: side * side,
            native_max_tokens: (side / 14) * (side / 14),
            aspect_max: 200.0,
            patch_layout: PatchLayout::Mistral5Raster,
            remosaic_tile_policy: DEFAULT_REMOSAIC,
        }
    }

    /// Gemma-4 (`Gemma4ImageProcessor` shared with 1팀 HD_SM86): patch16,
    /// pooling_kernel_size=3 -> factor 48, BICUBIC, 공식 학습 티어
    /// (70/140/280/560/1120 soft tokens, 최대 1120 = 10,080패치 <= 10,240),
    /// rescale 1/255 only (mean=0, std=1 after do_normalize=false).
    pub fn gemma4() -> Self {
        let factor = 48usize;
        let max_tokens = GEMMA4_SOFT_TOKEN_TIERS[4];
        // 12B/26B 실측(#797~800): 1,120 Global이 Remosaic보다 CER·표 판독 모두 우세.
        // DS_VISION_REMOSAIC=1로 명시 옵트인할 때만 고주파 로컬 타일을 사용한다.
        let remosaic = RemosaicPolicy {
            enabled_by_default: false,
            ..DEFAULT_REMOSAIC
        };
        Self {
            id: "gemma4",
            patch_size: 16,
            merge_size: 3,
            temporal_patch_size: 1,
            factor,
            resample_filter: ResampleFilter::BicubicAa,
            resize_rule: ResizeRule::AspectBudget,
            zero_resample_pad: true,
            pad_mode: PadMode::Edge,
            norm_mean: [0.0; 3],
            norm_std: [1.0; 3],
            rescale: 1.0 / 255.0,
            min_pixels: 0,
            max_pixels: max_tokens * factor * factor,
            native_max_tokens: max_tokens,
            aspect_max: 200.0,
            patch_layout: PatchLayout::Gemma4Pool3x3,
            remosaic_tile_policy: remosaic,
        }
    }

    /// Resolve a profile by its short id (case-insensitive).
    pub fn by_id(id: &str) -> Option<Self> {
        match id.trim().to_ascii_lowercase().as_str() {
            "muse" | "muse-glimmer" => Some(Self::muse()),
            "qwen4" | "qwen4-moe" => Some(Self::qwen4()),
            "hy41" | "hy4.1" | "hy41-flash" => Some(Self::hy41()),
            "mistral5" | "mistral" | "nemochonk" => Some(Self::mistral5()),
            "gemma4" | "gemma" | "gemma-4" => Some(Self::gemma4()),
            _ => None,
        }
    }

    /// Spatial alignment in pixels to apply after edge padding.
    pub fn align_up(&self, v: usize) -> usize {
        if self.factor == 0 {
            return v;
        }
        v.div_ceil(self.factor) * self.factor
    }

    /// Grid tokens for already-aligned dimensions.
    pub fn tokens_for_dims(&self, w: usize, h: usize) -> usize {
        if self.factor == 0 {
            return 0;
        }
        (w / self.factor).saturating_mul(h / self.factor)
    }
}
