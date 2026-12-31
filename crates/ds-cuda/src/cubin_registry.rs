//! 오프라인 `sm_86.cubin` 레지스트리.
//!
//! `kernels/sm86/*.cu`를 `nvcc -O3 -arch=sm_86 -cubin`으로 미리 컴파일한
//! cubin 바이트를 [`KernelId`] → 커널 심볼명으로 고정 매핑한다.
//! 런타임에는 `cuModuleLoadData`에 바이트를 그대로 넘기기 전에
//! [`validate_cubin`]으로 ELF64/EM_CUDA 헤더를 검증한다.
//!
//! 빌드 산출물 경로는 `crates/ds-cuda/build.rs`가
//! `HD_SM86_CUBIN_MANIFEST`(`stem=path;stem=path`) 환경 변수로 전달한다.
//! 로컬에 `nvcc`가 없는 mock 모드에서는 매니페스트가 비어 있으며,
//! [`CubinRegistry::load_build_manifest`]는 빈 레지스트리를 반환한다.

use std::fmt;

/// ELF 파일 매직(0x7f 'E' 'L' 'F').
pub const ELF_MAGIC: [u8; 4] = [0x7f, b'E', b'L', b'F'];
/// ELF64 헤더 최소 길이.
pub const ELF_HEADER_MIN_LEN: usize = 64;
/// ELF `e_machine` 값: NVIDIA CUDA (`EM_CUDA`).
pub const EM_CUDA: u16 = 190;
/// ELF64 `EI_CLASS` 값.
pub const ELFCLASS64: u8 = 2;
/// ELF `EI_DATA` 값: little-endian.
pub const ELFDATA2LSB: u8 = 1;
/// `HD_SM86_CUBIN_MANIFEST` 빌드 매니페스트(로컬 mock 빌드에서는 빈 문자열).
pub const BUILD_MANIFEST: &str = env!("HD_SM86_CUBIN_MANIFEST");

// `build.rs`가 생성한 내장 cubin 테이블(`EMBEDDED_CUBINS`, mock 빌드는 빈 배열).
include!(concat!(env!("OUT_DIR"), "/embedded_cubins.rs"));

/// 런타임 cubin 오버라이드 디렉터리 환경 변수(개발용). 미설정이면 내장 cubin만 쓴다.
pub const CUBIN_DIR_ENV: &str = "HD_CUBIN_DIR";

/// `HD_CUBIN_DIR` 값 `dir`에 `<stem>.cubin` 파일이 있으면 그 경로(없거나 디렉터리가 비면 `None`).
pub fn runtime_cubin_path(dir: Option<&std::ffi::OsStr>, stem: &str) -> Option<std::path::PathBuf> {
    let path = std::path::Path::new(dir.filter(|d| !d.is_empty())?).join(format!("{stem}.cubin"));
    path.is_file().then_some(path)
}

/// 디스크 cubin을 읽어 프로세스 수명 동안 보관한다(경로당 1회 읽기, stem 수만큼만 누수).
fn leak_cubin_file(path: &std::path::Path) -> Option<&'static [u8]> {
    use std::sync::{Mutex, OnceLock};
    static CACHE: OnceLock<Mutex<std::collections::HashMap<std::path::PathBuf, &'static [u8]>>> =
        OnceLock::new();
    let mut cache = CACHE.get_or_init(Default::default).lock().ok()?;
    if let Some(&bytes) = cache.get(path) {
        return Some(bytes);
    }
    let bytes: &'static [u8] = match std::fs::read(path) {
        Ok(v) => Box::leak(v.into_boxed_slice()),
        Err(e) => {
            eprintln!("[{CUBIN_DIR_ENV}] {} 읽기 실패 → 내장 cubin 사용: {e}", path.display());
            return None;
        }
    };
    eprintln!("[{CUBIN_DIR_ENV}] {} 사용(내장 cubin 무시)", path.display());
    cache.insert(path.to_path_buf(), bytes);
    Some(bytes)
}

/// cubin 바이트(stem 기준). `HD_CUBIN_DIR/<stem>.cubin`이 있으면 디스크 파일을(Rust 재컴파일 없이
/// `.cu`만 `nvcc`로 다시 빌드해 실행), 아니면 빌드 시 바이너리에 내장된 바이트를 돌려준다
/// (미설정 시 기존 `include_bytes!` 동작 그대로 — 단일 바이너리 배포 무손실).
pub fn embedded_cubin(stem: &str) -> Option<&'static [u8]> {
    if let Some(dir) = std::env::var_os(CUBIN_DIR_ENV) {
        if let Some(bytes) = runtime_cubin_path(Some(&dir), stem).and_then(|p| leak_cubin_file(&p)) {
            return Some(bytes);
        }
    }
    EMBEDDED_CUBINS
        .iter()
        .find(|(s, _)| *s == stem)
        .map(|(_, bytes)| *bytes)
}

/// cubin ELF 검증 오류.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CubinError {
    /// 바이트가 비어 있음.
    Empty,
    /// ELF64 헤더보다 짧음.
    TooShort { len: usize },
    /// ELF 매직(`\x7fELF`) 불일치.
    BadMagic { found: [u8; 4] },
    /// ELF64가 아닌 클래스.
    UnsupportedClass { found: u8 },
    /// 리틀 엔디언이 아닌 데이터 인코딩.
    UnsupportedEndianness { found: u8 },
    /// `e_machine`이 `EM_CUDA`(190)가 아님.
    MachineMismatch { found: u16 },
}

impl fmt::Display for CubinError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Empty => write!(f, "cubin 바이트가 비어 있음"),
            Self::TooShort { len } => {
                write!(f, "cubin ELF 헤더보다 짧음: {len} < {ELF_HEADER_MIN_LEN}")
            }
            Self::BadMagic { found } => write!(f, "ELF 매직 불일치: {found:02x?}"),
            Self::UnsupportedClass { found } => write!(f, "ELF64가 아님: EI_CLASS={found}"),
            Self::UnsupportedEndianness { found } => {
                write!(f, "리틀 엔디언이 아님: EI_DATA={found}")
            }
            Self::MachineMismatch { found } => {
                write!(f, "EM_CUDA({EM_CUDA})가 아님: e_machine={found}")
            }
        }
    }
}

impl std::error::Error for CubinError {}

/// 바이트가 오프라인 `sm_86` cubin(ELF64/LE/EM_CUDA) 형식인지 검증한다.
pub fn validate_cubin(bytes: &[u8]) -> Result<(), CubinError> {
    if bytes.is_empty() {
        return Err(CubinError::Empty);
    }
    if bytes.len() < ELF_HEADER_MIN_LEN {
        return Err(CubinError::TooShort { len: bytes.len() });
    }
    if bytes[0..4] != ELF_MAGIC {
        return Err(CubinError::BadMagic {
            found: [bytes[0], bytes[1], bytes[2], bytes[3]],
        });
    }
    if bytes[4] != ELFCLASS64 {
        return Err(CubinError::UnsupportedClass { found: bytes[4] });
    }
    if bytes[5] != ELFDATA2LSB {
        return Err(CubinError::UnsupportedEndianness { found: bytes[5] });
    }
    let machine = u16::from_le_bytes([bytes[18], bytes[19]]);
    if machine != EM_CUDA {
        return Err(CubinError::MachineMismatch { found: machine });
    }
    Ok(())
}

/// `stem=path;stem=path` 빌드 매니페스트에서 `(stem, path)` 목록을 파싱한다.
pub fn parse_build_manifest(manifest: &str) -> Vec<(&str, &str)> {
    manifest
        .split(';')
        .filter_map(|entry| {
            let entry = entry.trim();
            if entry.is_empty() {
                return None;
            }
            let (stem, path) = entry.split_once('=')?;
            let stem = stem.trim();
            let path = path.trim();
            if stem.is_empty() || path.is_empty() {
                return None;
            }
            Some((stem, path))
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// 최소 유효 ELF64/EM_CUDA 헤더를 가진 합성 cubin.
    fn synthetic_cubin() -> Vec<u8> {
        let mut bytes = vec![0u8; ELF_HEADER_MIN_LEN];
        bytes[0..4].copy_from_slice(&ELF_MAGIC);
        bytes[4] = ELFCLASS64;
        bytes[5] = ELFDATA2LSB;
        bytes[18..20].copy_from_slice(&EM_CUDA.to_le_bytes());
        bytes
    }

    #[test]
    fn validates_synthetic_sm86_cubin() {
        assert_eq!(validate_cubin(&synthetic_cubin()), Ok(()));
    }

    #[test]
    fn rejects_invalid_cubin_headers() {
        assert_eq!(validate_cubin(&[]), Err(CubinError::Empty));
        assert_eq!(
            validate_cubin(&[0u8; 8]),
            Err(CubinError::TooShort { len: 8 })
        );

        let mut bad_magic = synthetic_cubin();
        bad_magic[0] = 0x00;
        assert_eq!(
            validate_cubin(&bad_magic),
            Err(CubinError::BadMagic {
                found: [0x00, b'E', b'L', b'F']
            })
        );

        let mut bad_class = synthetic_cubin();
        bad_class[4] = 1;
        assert_eq!(
            validate_cubin(&bad_class),
            Err(CubinError::UnsupportedClass { found: 1 })
        );

        let mut bad_endian = synthetic_cubin();
        bad_endian[5] = 2;
        assert_eq!(
            validate_cubin(&bad_endian),
            Err(CubinError::UnsupportedEndianness { found: 2 })
        );

        let mut bad_machine = synthetic_cubin();
        bad_machine[18..20].copy_from_slice(&0x00b7u16.to_le_bytes());
        assert_eq!(
            validate_cubin(&bad_machine),
            Err(CubinError::MachineMismatch { found: 0x00b7 })
        );
    }

    #[test]
    fn runtime_cubin_path_branches() {
        let dir = std::env::temp_dir().join(format!("hd_cubin_dir_branch_{}", std::process::id()));
        std::fs::create_dir_all(dir.join("dir_stem.cubin")).unwrap();
        std::fs::write(dir.join("gemma4_x_sm86.cubin"), synthetic_cubin()).unwrap();

        let d = Some(dir.as_os_str());
        assert_eq!(runtime_cubin_path(d, "gemma4_x_sm86"), Some(dir.join("gemma4_x_sm86.cubin")));
        assert_eq!(runtime_cubin_path(d, "missing"), None);
        assert_eq!(runtime_cubin_path(d, "dir_stem"), None, "디렉터리는 cubin 파일이 아니다");
        assert_eq!(runtime_cubin_path(None, "gemma4_x_sm86"), None);
        assert_eq!(runtime_cubin_path(Some(std::ffi::OsStr::new("")), "gemma4_x_sm86"), None);
        assert_eq!(runtime_cubin_path(Some(dir.join("nope").as_os_str()), "gemma4_x_sm86"), None);
        std::fs::remove_dir_all(&dir).unwrap();
    }

    /// 디스크 cubin은 경로당 1회만 읽어 같은 `'static` 바이트를 돌려준다(없으면 `None`).
    #[test]
    fn leak_cubin_file_reads_once_and_caches() {
        let dir = std::env::temp_dir().join(format!("hd_cubin_dir_leak_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("a_sm86.cubin");
        std::fs::write(&path, synthetic_cubin()).unwrap();

        let first = leak_cubin_file(&path).expect("읽기");
        assert_eq!(first, synthetic_cubin().as_slice());
        assert_eq!(validate_cubin(first), Ok(()));
        // 파일이 바뀌어도 프로세스 수명 동안 첫 바이트를 유지한다(포인터 동일).
        std::fs::write(&path, [0u8; 4]).unwrap();
        let second = leak_cubin_file(&path).expect("캐시");
        assert!(std::ptr::eq(first, second));
        assert!(leak_cubin_file(&dir.join("absent.cubin")).is_none());
        std::fs::remove_dir_all(&dir).unwrap();
    }

    /// 환경 변수 경로 끝단: `HD_CUBIN_DIR/<stem>.cubin`이 있으면 `embedded_cubin`이 그 바이트를 돌려주고,
    /// 변수를 해제하면 다시 내장 테이블만 본다(고유 stem이라 다른 테스트와 간섭하지 않는다).
    #[test]
    fn embedded_cubin_prefers_hd_cubin_dir_file() {
        let pid = std::process::id();
        let stem = format!("hd_env_probe_{pid}");
        let dir = std::env::temp_dir().join(format!("hd_cubin_dir_env_{pid}"));
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join(format!("{stem}.cubin")), synthetic_cubin()).unwrap();

        std::env::remove_var(CUBIN_DIR_ENV);
        assert!(embedded_cubin(&stem).is_none(), "미설정이면 내장 cubin만");
        std::env::set_var(CUBIN_DIR_ENV, &dir);
        let got = embedded_cubin(&stem);
        std::env::remove_var(CUBIN_DIR_ENV);
        assert_eq!(got, Some(synthetic_cubin().as_slice()));
        assert!(embedded_cubin(&stem).is_none(), "해제 후엔 다시 내장만");
        std::fs::remove_dir_all(&dir).unwrap();
    }

}
