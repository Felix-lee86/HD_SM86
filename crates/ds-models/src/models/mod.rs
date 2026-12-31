//! `registry!` 매크로 기반 정적 enum 디스패치.
//!
//! 런타임 `.so`/`dyn` vtable 및 힙 할당 없이 `match` 1회로 단형화 루프에 진입한다.
//! 신규 모델 등록은 아래 `registry!` 호출에 1줄만 추가한다.

pub mod gemma4;

#[macro_export]
macro_rules! registry {
    ($( $variant:ident => $module:ident ),* $(,)?) => {
        /// 등록된 모델 아키텍처 목록(컴파일 타임 고정).
        #[derive(Debug, Clone, Copy, PartialEq, Eq)]
        pub enum ModelKind {
            $( $variant ),*
        }

        /// 로드된 모델 인스턴스(정적 enum, vtable 0개).
        #[derive(Debug)]
        pub enum LoadedModel {
            $(
                $variant(
                    <$crate::models::$module::Plugin as $crate::contract::ModelArch>::Weights
                ),
            )*
        }

        impl ModelKind {
            /// 아키텍처 식별자 문자열로 1회 분기.
            pub fn from_arch_id(arch_id: &str) -> Option<Self> {
                match arch_id {
                    $( stringify!($variant) => Some(Self::$variant), )*
                    _ => None,
                }
            }

            /// 아키텍처 식별자 반환.
            pub fn arch_id(self) -> &'static str {
                match self {
                    $( Self::$variant => stringify!($variant), )*
                }
            }

            /// 등록된 플러그인 폴더 이름 목록.
            pub const PLUGIN_MODULES: &'static [&'static str] = &[ $( stringify!($module) ),* ];

            /// 정적 단형화 디스패치: 할당 전 메모리 예산 산출.
            pub fn plan_memory(
                self,
                pack: &::ds_core::PackHeader,
                cfg: &$crate::contract::RuntimeConfig,
            ) -> ::ds_core::Result<::ds_core::MemoryBudget> {
                match self {
                    $(
                        Self::$variant => <$crate::models::$module::Plugin as $crate::contract::ModelArch>::plan_memory(pack, cfg),
                    )*
                }
            }

            /// 정적 단형화 디스패치: 모델 로드 1회.
            pub fn load(
                self,
                pack: &::ds_core::PackHeader,
                cfg: &$crate::contract::RuntimeConfig,
            ) -> ::ds_core::Result<LoadedModel> {
                match self {
                    $(
                        Self::$variant => <$crate::models::$module::Plugin as $crate::contract::ModelArch>::load(pack, cfg)
                            .map(|(weights, _plan, _state)| LoadedModel::$variant(weights)),
                    )*
                }
            }
        }
    };
}

crate::registry! {
    Gemma4 => gemma4,
}

use std::path::{Path, PathBuf};

use ds_core::fitq2_pack::{detect_fitq_format, Fitq2Manifest, FitqFormatVersion};

/// `model_type` 문자열을 [`ModelKind`]로 매핑한다(`gemma4*`만 지원).
pub fn model_kind_from_model_type(model_type: &str) -> Option<ModelKind> {
    let lower = model_type.trim().to_ascii_lowercase();
    lower.starts_with("gemma4").then_some(ModelKind::Gemma4)
}

/// 경로가 FITQ 2.0 체크포인트 디렉토리(`fitq_manifest.json` 포함) 또는
/// `fitq_manifest.json` 파일 직접 지정이면 체크포인트 디렉토리를 반환한다.
pub fn resolve_fitq2_dir(path: &Path) -> Option<PathBuf> {
    if path.is_file()
        && path
            .file_name()
            .and_then(|n| n.to_str())
            .is_some_and(|n| n.eq_ignore_ascii_case("fitq_manifest.json"))
    {
        return ds_core::paths::parent_or_cwd(path).map(Path::to_path_buf);
    }
    if path.is_dir() && detect_fitq_format(path) == FitqFormatVersion::V2 {
        return Some(path.to_path_buf());
    }
    None
}

/// 경로의 FITQ 포맷 버전을 감지한다(`fitq_manifest.json` 존재 → `2`, 그 외 `1`).
pub fn detect_fitq_version(path: &Path) -> u32 {
    if resolve_fitq2_dir(path).is_some() {
        return 2;
    }
    if path.is_dir() && detect_fitq_format(path) == FitqFormatVersion::V2 {
        return 2;
    }
    1
}

/// FITQ 2.0 `fitq_manifest.json`의 `Fitq2Manifest::model_type()`으로 아키텍처를 판별한다.
pub fn detect_model_kind_from_fitq2_manifest(path: &Path) -> Option<ModelKind> {
    let dir = resolve_fitq2_dir(path)?;
    let manifest_path = dir.join("fitq_manifest.json");
    let raw_bytes = std::fs::read(&manifest_path).ok()?;
    let val: serde_json::Value = serde_json::from_slice(&raw_bytes).ok()?;
    if let Ok(manifest) = Fitq2Manifest::parse(&val) {
        if let Some(mt) = manifest.model_type() {
            if let Some(kind) = model_kind_from_model_type(mt) {
                return Some(kind);
            }
        }
    }
    // 경량 매니페스트(샤드 미기재 등) 폴백: meta.model.model_type / meta.model_type
    let meta = val.get("meta")?.as_object()?;
    let mt = meta
        .get("model")
        .and_then(|m| m.get("model_type"))
        .and_then(serde_json::Value::as_str)
        .or_else(|| meta.get("model_type").and_then(serde_json::Value::as_str))?;
    model_kind_from_model_type(mt)
}

/// `.fitq` 파일 경로이거나 `default_name`(`model.fitq`/`drafter.fitq`)을 담은 디렉토리면
/// 실제 FITQ 1.0 `.fitq` 파일 경로를 돌려준다.
pub fn resolve_fitq1_file(path: &Path, default_name: &str) -> Option<PathBuf> {
    if path
        .extension()
        .and_then(|e| e.to_str())
        .is_some_and(|e| e.eq_ignore_ascii_case("fitq"))
    {
        return Some(path.to_path_buf());
    }
    if path.is_dir() {
        let candidate = path.join(default_name);
        if candidate.is_file() {
            return Some(candidate);
        }
    }
    None
}

/// FITQ 1.0 컨테이너 헤더 앞부분의 `"model_type"` 필드로 모델 아키텍처를 판별한다.
pub fn detect_model_kind_from_fitq1_header(fitq_path: &Path) -> Option<ModelKind> {
    use std::io::Read;
    let mut f = std::fs::File::open(fitq_path).ok()?;
    let mut prefix = [0u8; 16];
    f.read_exact(&mut prefix).ok()?;
    if &prefix[0..4] != b"FITQ" {
        return None;
    }
    let header_len = u64::from_le_bytes(prefix[8..16].try_into().ok()?);
    let read_len = header_len.min(65_536) as usize;
    let mut buf = vec![0u8; read_len];
    f.read_exact(&mut buf).ok()?;
    let text = std::str::from_utf8(&buf).ok()?;
    let idx = text.find("\"model_type\"")?;
    let after = text[idx + "\"model_type\"".len()..].trim_start();
    let after = after.strip_prefix(':')?.trim_start();
    let after = after.strip_prefix('"')?;
    let end = after.find('"')?;
    model_kind_from_model_type(&after[..end])
}

/// 모델 경로에서 `(ModelKind, fitq_version)`을 100% 자동 판별한다.
pub fn detect_model_kind_and_fitq_version(model_path: Option<&str>) -> (ModelKind, u32) {
    let Some(raw) = model_path.filter(|s| !s.trim().is_empty()) else {
        return (ModelKind::Gemma4, 1);
    };
    let path = Path::new(raw);
    let fitq_version = detect_fitq_version(path);

    if fitq_version == 2 {
        if let Some(kind) = detect_model_kind_from_fitq2_manifest(path) {
            return (kind, 2);
        }
    }

    if let Some(fitq1) = resolve_fitq1_file(path, "model.fitq") {
        if let Some(kind) = detect_model_kind_from_fitq1_header(&fitq1) {
            return (kind, fitq_version);
        }
    }

    let dir = if path.is_file() {
        ds_core::paths::parent_or_cwd(path).unwrap_or(path)
    } else {
        path
    };
    let config_kind = std::fs::read_to_string(dir.join("config.json"))
        .ok()
        .and_then(|t| serde_json::from_str::<serde_json::Value>(&t).ok())
        .and_then(|v| {
            v.get("model_type")
                .and_then(serde_json::Value::as_str)
                .map(str::to_string)
        })
        .and_then(|mt| model_kind_from_model_type(&mt));
    if config_kind == Some(ModelKind::Gemma4) {
        return (ModelKind::Gemma4, fitq_version);
    }
    (ModelKind::Gemma4, fitq_version)
}

#[cfg(test)]
mod format_detect_tests {
    use super::*;
    use ds_core::fitq2_pack::compute_weights_sha256;
    use serde_json::json;
    use std::collections::BTreeMap;
    use std::time::{SystemTime, UNIX_EPOCH};

    fn make_temp_dir(tag: &str) -> PathBuf {
        let ns = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir = std::env::temp_dir().join(format!(
            "ds_models_fmt_{}_{}_{tag}",
            std::process::id(),
            ns
        ));
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn write_valid_fitq2_manifest(dir: &Path, model_type: &str) {
        let zero_sha = "0000000000000000000000000000000000000000000000000000000000000000";
        let mut tensors = serde_json::Map::new();
        tensors.insert(
            "model.norm.weight".to_string(),
            json!({
                "kind": "exact",
                "layer": -1,
                "dtype": "BF16",
                "parts": { "data": "model.norm.weight" },
                "role": "norm",
                "shape": [16],
                "shard": 0
            }),
        );
        let mut sha_map = BTreeMap::new();
        sha_map.insert("model.norm.weight".to_string(), zero_sha.to_string());
        let wsha = compute_weights_sha256(&tensors, &sha_map).unwrap();
        let manifest = json!({
            "format": "FITQ",
            "version": 2,
            "tile_order": "input_major",
            "meta": {
                "snapshot": "2.0",
                "partial": null,
                "a8_block_size": 128,
                "names": {
                    "layers": "model.layers.",
                    "embedding": "model.embed_tokens.weight",
                    "head": "lm_head.weight",
                    "experts": "mlp.experts."
                },
                "model": {
                    "model_type": model_type,
                    "config_sha256": zero_sha
                },
                "shards": [
                    {
                        "file": "model-00001-of-00001.safetensors",
                        "bytes": 512,
                        "data_offset": 256,
                        "sha256": zero_sha
                    }
                ],
                "weights_sha256": wsha,
                "signature": zero_sha,
                "tensor_sha256": sha_map
            },
            "tensors": tensors
        });
        assert!(
            Fitq2Manifest::parse(&manifest).is_ok(),
            "테스트 매니페스트는 규범 Fitq2Manifest::parse를 통과해야 함"
        );
        std::fs::write(
            dir.join("fitq_manifest.json"),
            serde_json::to_vec_pretty(&manifest).unwrap(),
        )
        .unwrap();
    }

    #[test]
    fn detects_fitq2_gemma4_regardless_of_dir_name() {
        let dir = make_temp_dir("neutral_g4");
        write_valid_fitq2_manifest(&dir, "gemma4");
        let (kind, ver) = detect_model_kind_and_fitq_version(dir.to_str());
        assert_eq!(kind, ModelKind::Gemma4);
        assert_eq!(ver, 2);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn detects_fitq1_version_and_none_default() {
        let (kind_none, ver_none) = detect_model_kind_and_fitq_version(None);
        assert_eq!(kind_none, ModelKind::Gemma4);
        assert_eq!(ver_none, 1);

        let dir_v1 = make_temp_dir("v1_model");
        std::fs::write(dir_v1.join("model.fitq"), b"FITQ\x00\x00\x00\x00").unwrap();
        assert_eq!(detect_fitq_version(&dir_v1), 1);
        assert!(resolve_fitq2_dir(&dir_v1).is_none());
        let _ = std::fs::remove_dir_all(&dir_v1);
    }

    #[test]
    fn registry_has_only_gemma4() {
        assert_eq!(ModelKind::from_arch_id("Gemma4"), Some(ModelKind::Gemma4));
        assert_eq!(ModelKind::from_arch_id("Unknown"), None);
        assert_eq!(ModelKind::PLUGIN_MODULES, &["gemma4"]);
    }
}
