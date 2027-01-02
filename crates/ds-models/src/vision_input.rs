//! 비전 입력 전처리: data URI/Base64 디코드 → `vision-isp` f32 ISP.
//!
//! 하이브리드 리모자익이 여러 타일을 반환하면 각 타일에 원본 좌표 메타 라벨을 붙여
//! 기존 다중 이미지 파이프라인에 주입한다.

use ds_core::ChatImage;
use std::sync::Arc;
use vision_isp::{
    self, PreprocessOptions, PreparedImage as IspPreparedImage, VisionProfile,
};

/// 요청 이미지 1장의 디코드 후 최대 원본 픽셀 수.
pub const MAX_SRC_PIXELS: u64 = vision_isp::MAX_SRC_PIXELS;

/// 요청 원본 이미지를 디코드해 f32로 RAM에 보관한다.
pub fn decode_uploaded_image_f32(url: &str) -> Result<Arc<vision_isp::ImageF32>, String> {
    let bytes = decode_data_uri(url)?;
    let img = vision_isp::decode_f32(&bytes).map_err(|e| e.to_string())?;
    Ok(Arc::new(img))
}

/// `ModelKind` → 선언적 [`VisionProfile`].
pub fn profile_for_kind(kind: crate::models::ModelKind) -> VisionProfile {
    match kind {
        crate::models::ModelKind::Gemma4 => VisionProfile::gemma4(),
    }
}

/// f32 RGB → `ChatImage` 경계(최종 1회 반올림).
pub fn rgb_f32_to_chat_image(img: &vision_isp::RgbF32) -> ChatImage {
    ChatImage {
        width: img.width,
        height: img.height,
        rgb: img.to_rgb8(),
    }
}

/// 서버/엔진에 넘기는 전처리 결과(전역 1장 + 선택적 고주파 로컬 타일들).
#[derive(Debug, Clone)]
pub struct PreparedImage {
    pub images: Vec<ChatImage>,
    /// 다중 타일일 때 각 타일의 위치 메타 라벨(단일 타일이면 비어 있음).
    pub labels: Vec<String>,
    pub remosaic_used: bool,
    pub source_width: usize,
    pub source_height: usize,
}

/// 표준 Base64 디코더(공백/개행/패딩 허용, URL-safe 알파벳도 수용).
pub fn base64_decode(input: &str) -> Result<Vec<u8>, String> {
    let mut out = Vec::with_capacity(input.len() / 4 * 3);
    let (mut acc, mut bits) = (0u32, 0u32);
    for c in input.bytes() {
        let v = match c {
            b'A'..=b'Z' => c - b'A',
            b'a'..=b'z' => c - b'a' + 26,
            b'0'..=b'9' => c - b'0' + 52,
            b'+' | b'-' => 62,
            b'/' | b'_' => 63,
            b'=' => break,
            b' ' | b'\n' | b'\r' | b'\t' => continue,
            _ => return Err(format!("Base64 문자 오류: 0x{c:02x}")),
        };
        acc = (acc << 6) | u32::from(v);
        bits += 6;
        if bits >= 8 {
            bits -= 8;
            out.push((acc >> bits) as u8);
            acc &= (1 << bits) - 1;
        }
    }
    Ok(out)
}

/// `data:image/...;base64,XXXX` → 바이트. data URI가 아니면 오류(원격 URL 미지원).
pub fn decode_data_uri(url: &str) -> Result<Vec<u8>, String> {
    let rest = url
        .strip_prefix("data:")
        .ok_or("image_url은 data URI(base64)만 지원합니다")?;
    let (meta, data) = rest
        .split_once(',')
        .ok_or("data URI에 ',' 구분자가 없습니다")?;
    if !meta.contains("base64") {
        return Err("data URI는 ;base64 인코딩만 지원합니다".into());
    }
    base64_decode(data)
}

fn to_chat_image(tile: &vision_isp::ProcessedTile) -> ChatImage {
    ChatImage {
        width: tile.image.width,
        height: tile.image.height,
        rgb: tile.image.to_rgb8(),
    }
}

fn convert(isp: IspPreparedImage) -> PreparedImage {
    let multi = isp.tiles.len() > 1;
    let labels = if multi {
        (0..isp.tiles.len())
            .map(|i| isp.tiles[i].meta_label(i, isp.tiles.len(), isp.overlap_px))
            .collect()
    } else {
        Vec::new()
    };
    let images = isp.tiles.iter().map(to_chat_image).collect();
    PreparedImage {
        images,
        labels,
        remosaic_used: isp.remosaic_used,
        source_width: isp.source_width,
        source_height: isp.source_height,
    }
}

/// 모델 프로파일 + 환경 옵션으로 이미지 1장을 하이브리드 라우팅 전처리.
pub fn load_image_url_profile(
    url: &str,
    max_tokens: usize,
    profile: VisionProfile,
) -> Result<PreparedImage, String> {
    let bytes = decode_data_uri(url)?;
    preprocess_bytes_with_options(
        &bytes,
        max_tokens,
        profile,
        PreprocessOptions::from_env_for(&profile),
    )
}

pub fn preprocess_bytes_with_options(
    bytes: &[u8],
    max_tokens: usize,
    profile: VisionProfile,
    options: PreprocessOptions,
) -> Result<PreparedImage, String> {
    let isp = vision_isp::preprocess_bytes(bytes, &profile, max_tokens, options)
        .map_err(|e| e.to_string())?;
    log_route(&isp, &profile, max_tokens);
    Ok(convert(isp))
}

/// 하이브리드 라우팅 결과 1줄 로그(벤치마크 감사용: 경로·필터·타일·토큰).
fn log_route(isp: &IspPreparedImage, profile: &VisionProfile, max_tokens: usize) {
    let g = &isp.tiles[0].image;
    let tokens: usize = isp.tiles.iter().map(|t| t.tokens).sum();
    eprintln!(
        "[vision-isp] {} {}x{} route={:?} filter={:?} global={}x{} views={} tokens={}/{}",
        profile.id,
        isp.source_width,
        isp.source_height,
        isp.route,
        isp.global_filter,
        g.width,
        g.height,
        isp.tiles.len(),
        tokens,
        max_tokens
    );
}

/// 전처리된 f32 픽셀까지 필요한 호출자용.
pub fn preprocess_bytes_f32(
    bytes: &[u8],
    max_tokens: usize,
    profile: &VisionProfile,
    options: PreprocessOptions,
) -> Result<IspPreparedImage, String> {
    vision_isp::preprocess_bytes(bytes, profile, max_tokens, options).map_err(|e| e.to_string())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::models::ModelKind;

    #[test]
    fn base64_roundtrip_cases() {
        assert_eq!(base64_decode("").unwrap(), b"");
        assert_eq!(base64_decode("Zg==").unwrap(), b"f");
        assert_eq!(base64_decode("Zm8=").unwrap(), b"fo");
        assert_eq!(base64_decode("Zm9v").unwrap(), b"foo");
        assert_eq!(base64_decode("Zm9v\nYmFy").unwrap(), b"foobar");
        assert_eq!(base64_decode("Zm9vYg").unwrap(), b"foob");
        assert!(base64_decode("Zm9v*").is_err());
    }

    #[test]
    fn data_uri_requires_base64() {
        assert_eq!(decode_data_uri("data:image/png;base64,Zm9v").unwrap(), b"foo");
        assert!(decode_data_uri("http://x/y.png").is_err());
        assert!(decode_data_uri("data:image/png,abc").is_err());
    }

    fn red_bmp(w: u32, h: u32) -> Vec<u8> {
        let row = (w * 3).div_ceil(4) * 4;
        let size = 54 + row * h;
        let mut bmp = Vec::with_capacity(size as usize);
        bmp.extend_from_slice(b"BM");
        bmp.extend_from_slice(&size.to_le_bytes());
        bmp.extend_from_slice(&[0; 4]);
        bmp.extend_from_slice(&54u32.to_le_bytes());
        bmp.extend_from_slice(&40u32.to_le_bytes());
        bmp.extend_from_slice(&w.to_le_bytes());
        bmp.extend_from_slice(&h.to_le_bytes());
        bmp.extend_from_slice(&1u16.to_le_bytes());
        bmp.extend_from_slice(&24u16.to_le_bytes());
        bmp.extend_from_slice(&[0; 24]);
        for _ in 0..h {
            for _ in 0..w {
                bmp.extend_from_slice(&[0, 0, 255]);
            }
            bmp.extend(std::iter::repeat_n(0u8, (row - w * 3) as usize));
        }
        bmp
    }

    #[test]
    fn gemma4_profile_is_48_aligned() {
        let bmp = red_bmp(40, 30);
        let profile = profile_for_kind(ModelKind::Gemma4);
        assert_eq!(profile.id, "gemma4");
        let prepared = preprocess_bytes_with_options(
            &bmp,
            profile.native_max_tokens,
            profile,
            vision_isp::PreprocessOptions { remosaic: false, ..Default::default() },
        )
        .unwrap();
        let img = &prepared.images[0];
        assert_eq!(img.width % 48, 0);
        assert_eq!(img.height % 48, 0);
        assert_eq!(img.rgb.len(), img.width * img.height * 3);
        assert!(&img.rgb[..3] == [255, 0, 0]);
    }
}
