//! 토크나이저 래퍼·채팅 템플릿·UTF-8 스트리밍 디코더.
//!
//! - HuggingFace `tokenizer.json`(BPE)을 순수 Rust + `serde_json`으로 직접 로드한다.
//!   (`tokenizers` 크레이트의 네이티브 onig 의존성 없이 Windows에서 빌드 가능)
//! - ByteLevel BPE(GPT-2/Tekken 계열)와 일반 BPE를 지원한다.
//! - 특수 토큰은 문자열이 아닌 정수 토큰 ID 테이블로 고정한다.
//! - 멀티바이트 한국어가 토큰 경계에서 쪼개져도 깨지지 않도록
//!   `Utf8StreamDecoder`/`TokenStreamDecoder`가 완성된 코드포인트만 방출한다.

use std::collections::{HashMap, HashSet};
use std::path::Path;

use serde_json::Value;

use crate::chat_template::ReasoningEffort;
use crate::error::{EngineError, Result};

fn tok_err(msg: impl Into<String>) -> EngineError {
    EngineError::InvalidConfig(format!("tokenizer: {}", msg.into()))
}

/// Qwen4 `tokenizer.json`의 `pre_tokenizer.Split` 정규식(검출 키).
const QWEN4_SPLIT_PATTERN: &str = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";

/// 전방 탐색 `\s+(?!\S)|\s+`을 제외한 Qwen4 패턴 앞부분(Rust `regex`가 직접 지원).
/// 공백 연속 구간의 마지막 두 대안은 [`qwen4_pretokenize`]가 수동으로 처리한다.
const QWEN4_SPLIT_HEAD: &str = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+";

/// 사전 토큰화(pre-tokenizer) 종류.
///
/// Qwen4 Split 패턴이 검출되면 [`PreTokenizerKind::Qwen4`], 그 외는 기존 경로(`Default`)를 쓴다.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PreTokenizerKind {
    Default,
    Qwen4,
}

/// `tokenizer.json` 기반 BPE 토크나이저.
#[derive(Debug, Clone)]
pub struct Tokenizer {
    vocab: HashMap<String, u32>,
    id_to_token: Vec<Option<String>>,
    /// `special: true`로 등록된 added token ID (디코드 시 스킵 가능).
    special_ids: HashSet<u32>,
    /// added token ID (문자열 그대로 디코드).
    literal_ids: HashSet<u32>,
    /// 길이 내림차순 정렬된 added token 목록.
    added_tokens: Vec<(String, u32)>,
    /// `"a b"` 형태의 병합 규칙 → 우선순위(낮을수록 먼저).
    merge_ranks: HashMap<String, usize>,
    /// 고속 정수 BPE 병합 테이블: `(left_id << 32 | right_id) -> (rank, merged_id)`.
    pair_merges: HashMap<u64, (usize, u32)>,
    /// 단일 문자 → 토큰 ID 테이블(고속 정수 BPE용).
    char_to_id: HashMap<char, u32>,
    /// 모든 `added_tokens`가 `"<|"`로 시작하는지 여부(O(N) 고속 스캔 최적화).
    added_all_angle: bool,
    /// 모든 `added_tokens`가 `'<'`로 시작하는지 여부(O(N) 고속 스캔 최적화).
    added_all_lt: bool,
    byte_level: bool,
    split_pattern: Option<regex::Regex>,
    pre_kind: PreTokenizerKind,
    qwen4_pattern: Option<regex::Regex>,
    byte_encoder: Vec<char>,
    byte_decoder: HashMap<char, u8>,
    /// `tiktoken.model` 네이티브 직로드 시 원시 바이트 → rank(토큰 ID) 테이블.
    tiktoken_ranks: Option<HashMap<Vec<u8>, u32>>,
    /// `tiktoken.model` 네이티브 직로드 시 토큰 ID → 원시 바이트 테이블.
    tiktoken_bytes: Option<Vec<Option<Vec<u8>>>>,
    unk_token: Option<u32>,
    /// 설정(`special_ids` / `eos_token`)에 등록된 EOS 토큰 ID.
    eos_id: Option<u32>,
}

impl Tokenizer {
    /// `tokenizer.json` 파일 경로에서 로드한다.
    pub fn from_file(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref();
        let text = std::fs::read_to_string(path).map_err(|e| {
            tok_err(format!("failed to read {}: {e}", path.display()))
        })?;
        let mut tok = Self::from_json_str(&text)?;
        if tok.pre_kind == PreTokenizerKind::Qwen4 {
            // Qwen4: 같은 디렉터리 config.json의 vocab_size까지 reserved 특수 토큰을 등록한다.
            let cfg_path = path.with_file_name("config.json");
            if let Ok(cfg_text) = std::fs::read_to_string(&cfg_path) {
                let cfg: Value = serde_json::from_str(&cfg_text).map_err(|e| {
                    tok_err(format!("invalid {}: {e}", cfg_path.display()))
                })?;
                let vocab_size = cfg
                    .get("text_config")
                    .and_then(|t| t.get("vocab_size"))
                    .or_else(|| cfg.get("vocab_size"))
                    .and_then(Value::as_u64);
                if let Some(vocab_size) = vocab_size {
                    tok.register_reserved_tokens(vocab_size)?;
                }
            }
        }
        Ok(tok)
    }

    /// `max_added_id+1 .. vocab_size` 구간(및 빈 슬롯)을 `<|reserved_token_{id}|>` 특수 토큰으로 등록한다.
    fn register_reserved_tokens(&mut self, vocab_size: u64) -> Result<()> {
        let vocab_size = usize::try_from(vocab_size)
            .ok()
            .filter(|&n| u32::try_from(n).is_ok())
            .ok_or_else(|| tok_err(format!("vocab_size {vocab_size} exceeds u32")))?;
        if self.id_to_token.len() < vocab_size {
            self.id_to_token.resize(vocab_size, None);
        }
        for id in 0..vocab_size {
            let has_tiktoken = self
                .tiktoken_bytes
                .as_ref()
                .and_then(|t| t.get(id))
                .is_some_and(Option::is_some);
            if self.id_to_token[id].is_some() || has_tiktoken {
                continue;
            }
            let content = format!("<|reserved_token_{id}|>");
            let id = id as u32;
            self.id_to_token[id as usize] = Some(content.clone());
            self.literal_ids.insert(id);
            self.special_ids.insert(id);
            self.added_tokens.push((content, id));
        }
        self.added_tokens
            .sort_by(|a, b| b.0.len().cmp(&a.0.len()).then_with(|| a.0.cmp(&b.0)));
        self.added_all_angle = !self.added_tokens.is_empty()
            && self.added_tokens.iter().all(|(s, _)| s.starts_with("<|"));
        self.added_all_lt = !self.added_tokens.is_empty()
            && self.added_tokens.iter().all(|(s, _)| s.starts_with('<'));
        Ok(())
    }

    /// `tiktoken.model`(+ `tokenizer_config.json`, `config.json`) 디렉터리에서
    /// 외부 크레이트 없이 네이티브로 로드한다.
    pub fn from_tiktoken_dir(dir: impl AsRef<Path>) -> Result<Self> {
        let dir = dir.as_ref();
        let model_path = dir.join("tiktoken.model");
        Self::from_tiktoken_file_in_dir(&model_path, dir)
    }

    /// `tiktoken.model` 파일 경로에서 직접 로드한다(같은 디렉터리의
    /// `tokenizer_config.json`/`config.json`을 함께 읽는다).
    pub fn from_tiktoken_file(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref();
        let dir = path.parent().unwrap_or_else(|| Path::new("."));
        Self::from_tiktoken_file_in_dir(path, dir)
    }

    fn from_tiktoken_file_in_dir(model_path: &Path, dir: &Path) -> Result<Self> {
        let raw = std::fs::read_to_string(model_path).map_err(|e| {
            tok_err(format!("failed to read {}: {e}", model_path.display()))
        })?;
        let mut tiktoken_ranks: HashMap<Vec<u8>, u32> = HashMap::with_capacity(262_144);
        let mut tiktoken_bytes: Vec<Option<Vec<u8>>> = Vec::with_capacity(262_144);
        for (line_no, line) in raw.lines().enumerate() {
            let line = line.trim();
            if line.is_empty() {
                continue;
            }
            let mut parts = line.split_ascii_whitespace();
            let Some(b64) = parts.next() else {
                continue;
            };
            let Some(rank_str) = parts.next() else {
                return Err(tok_err(format!(
                    "{} line {} missing rank",
                    model_path.display(),
                    line_no + 1
                )));
            };
            if parts.next().is_some() {
                return Err(tok_err(format!(
                    "{} line {} has unexpected extra fields",
                    model_path.display(),
                    line_no + 1
                )));
            }
            let bytes = decode_base64(b64).map_err(|e| {
                tok_err(format!(
                    "{} line {} invalid base64: {e}",
                    model_path.display(),
                    line_no + 1
                ))
            })?;
            let rank: u32 = rank_str.parse().map_err(|e| {
                tok_err(format!(
                    "{} line {} invalid rank '{rank_str}': {e}",
                    model_path.display(),
                    line_no + 1
                ))
            })?;
            let idx = rank as usize;
            if tiktoken_bytes.len() <= idx {
                tiktoken_bytes.resize(idx + 1, None);
            }
            if tiktoken_bytes[idx].is_some() {
                return Err(tok_err(format!(
                    "{} line {} duplicate rank {rank}",
                    model_path.display(),
                    line_no + 1
                )));
            }
            tiktoken_bytes[idx] = Some(bytes.clone());
            if tiktoken_ranks.insert(bytes, rank).is_some() {
                return Err(tok_err(format!(
                    "{} line {} duplicate token bytes for rank {rank}",
                    model_path.display(),
                    line_no + 1
                )));
            }
        }
        if tiktoken_ranks.is_empty() {
            return Err(tok_err(format!("{} is empty", model_path.display())));
        }
        let num_base_tokens = tiktoken_ranks.len();

        let mut id_to_token: Vec<Option<String>> = vec![None; tiktoken_bytes.len()];
        let mut added_tokens: Vec<(String, u32)> = Vec::new();
        let mut special_ids: HashSet<u32> = HashSet::new();
        let mut literal_ids: HashSet<u32> = HashSet::new();
        let mut pre_kind = PreTokenizerKind::Default;
        let mut qwen4_pattern = None;
        let mut split_pattern = None;
        let mut eos_token_str: Option<String> = None;
        let mut unk_token_str: Option<String> = None;
        let mut is_qwen4_class = false;

        let tok_cfg_path = dir.join("tokenizer_config.json");
        if tok_cfg_path.is_file() {
            let cfg_text = std::fs::read_to_string(&tok_cfg_path).map_err(|e| {
                tok_err(format!("failed to read {}: {e}", tok_cfg_path.display()))
            })?;
            let cfg: Value = serde_json::from_str(&cfg_text).map_err(|e| {
                tok_err(format!("invalid {}: {e}", tok_cfg_path.display()))
            })?;

            if let Some(decoder_map) = cfg.get("added_tokens_decoder").and_then(Value::as_object) {
                for (id_key, entry) in decoder_map {
                    let id: u32 = id_key.parse().map_err(|e| {
                        tok_err(format!(
                            "added_tokens_decoder key '{id_key}' is not u32: {e}"
                        ))
                    })?;
                    let content = entry
                        .get("content")
                        .and_then(Value::as_str)
                        .ok_or_else(|| {
                            tok_err(format!(
                                "added_tokens_decoder[{id_key}] missing string 'content'"
                            ))
                        })?;
                    if content.is_empty() {
                        return Err(tok_err(format!(
                            "added_tokens_decoder[{id_key}] content must not be empty"
                        )));
                    }
                    let special = entry
                        .get("special")
                        .and_then(Value::as_bool)
                        .unwrap_or(true);
                    let idx = id as usize;
                    if id_to_token.len() <= idx {
                        id_to_token.resize(idx + 1, None);
                    }
                    id_to_token[idx] = Some(content.to_string());
                    literal_ids.insert(id);
                    if special {
                        special_ids.insert(id);
                    }
                    added_tokens.push((content.to_string(), id));
                }
            }

            eos_token_str = extract_config_token_str(cfg.get("eos_token"));
            unk_token_str = extract_config_token_str(cfg.get("unk_token"));

            let pre_regex = cfg.get("pretokenize_regex").and_then(Value::as_str);
            let tok_class = cfg.get("tokenizer_class").and_then(Value::as_str);
            is_qwen4_class = tok_class.is_some_and(|c| c.contains("Qwen4"));
            if pre_regex == Some(QWEN4_SPLIT_PATTERN) || is_qwen4_class {
                let pattern = regex::Regex::new(&format!("^(?:{QWEN4_SPLIT_HEAD})"))
                    .map_err(|e| tok_err(format!("Qwen4 사전 토큰화 패턴 오류: {e}")))?;
                pre_kind = PreTokenizerKind::Qwen4;
                qwen4_pattern = Some(pattern);
            } else if let Some(pat) = pre_regex {
                let compiled = if pat.contains(r"\s+(?!\S)|\s+") {
                    regex::Regex::new(&format!(
                        "^(?:{})",
                        pat.replace(r"\s+(?!\S)|\s+", r"\s+")
                    ))
                } else {
                    regex::Regex::new(&format!("^(?:{pat})"))
                }
                .map_err(|e| tok_err(format!("tiktoken 사전 토큰화 패턴 오류: {e}")))?;
                split_pattern = Some(compiled);
            }
        }

        added_tokens.sort_by(|a, b| b.0.len().cmp(&a.0.len()).then_with(|| a.0.cmp(&b.0)));
        let added_all_angle = !added_tokens.is_empty()
            && added_tokens.iter().all(|(s, _)| s.starts_with("<|"));
        let added_all_lt = !added_tokens.is_empty()
            && added_tokens.iter().all(|(s, _)| s.starts_with('<'));

        let lookup_tok = |name: &str| -> Option<u32> {
            added_tokens
                .iter()
                .find_map(|(content, id)| (content == name).then_some(*id))
                .or_else(|| tiktoken_ranks.get(name.as_bytes()).copied())
        };
        let eos_id = eos_token_str.as_deref().and_then(lookup_tok);
        let unk_token = unk_token_str.as_deref().and_then(lookup_tok);

        let mut tok = Self {
            vocab: HashMap::new(),
            id_to_token,
            special_ids,
            literal_ids,
            added_tokens,
            merge_ranks: HashMap::new(),
            pair_merges: HashMap::new(),
            char_to_id: HashMap::new(),
            added_all_angle,
            added_all_lt,
            byte_level: true,
            split_pattern,
            pre_kind,
            qwen4_pattern,
            byte_encoder: Vec::new(),
            byte_decoder: HashMap::new(),
            tiktoken_ranks: Some(tiktoken_ranks),
            tiktoken_bytes: Some(tiktoken_bytes),
            unk_token,
            eos_id,
        };

        if tok.pre_kind == PreTokenizerKind::Qwen4 {
            let cfg_path = dir.join("config.json");
            let vocab_size = if let Ok(cfg_text) = std::fs::read_to_string(&cfg_path) {
                let cfg: Value = serde_json::from_str(&cfg_text).map_err(|e| {
                    tok_err(format!("invalid {}: {e}", cfg_path.display()))
                })?;
                cfg.get("text_config")
                    .and_then(|t| t.get("vocab_size"))
                    .or_else(|| cfg.get("vocab_size"))
                    .and_then(Value::as_u64)
            } else if is_qwen4_class && num_base_tokens == 248_044 {
                // Qwen4Tokenizer 기본 예약 슬롯: 248044 + 276 = 248320.
                Some(248_320)
            } else {
                None
            };
            if let Some(vocab_size) = vocab_size {
                tok.register_reserved_tokens(vocab_size)?;
            }
        }

        Ok(tok)
    }

    /// `tokenizer.json` 문자열에서 로드한다.
    pub fn from_json_str(json: &str) -> Result<Self> {
        let root: Value = serde_json::from_str(json)
            .map_err(|e| tok_err(format!("invalid tokenizer.json: {e}")))?;
        let model = root
            .get("model")
            .ok_or_else(|| tok_err("missing 'model' section"))?;

        if let Some(model_type) = model.get("type").and_then(Value::as_str) {
            if !model_type.eq_ignore_ascii_case("BPE") {
                return Err(tok_err(format!(
                    "unsupported model type '{model_type}' (only BPE is supported)"
                )));
            }
        }

        let vocab_obj = model
            .get("vocab")
            .and_then(Value::as_object)
            .ok_or_else(|| tok_err("missing model.vocab object"))?;
        if vocab_obj.is_empty() {
            return Err(tok_err("model.vocab is empty"));
        }

        let (vocab, mut id_to_token) = collect_vocab(vocab_obj)?;

        let mut merge_ranks = HashMap::new();
        if let Some(merges) = model.get("merges") {
            let arr = merges
                .as_array()
                .ok_or_else(|| tok_err("model.merges must be an array"))?;
            for (rank, entry) in arr.iter().enumerate() {
                let (a, b) = parse_merge_entry(entry, rank)?;
                merge_ranks.entry(format!("{a} {b}")).or_insert(rank);
            }
        }

        let mut added_tokens = Vec::new();
        let mut special_ids = HashSet::new();
        let mut literal_ids = HashSet::new();
        if let Some(added) = root.get("added_tokens") {
            let arr = added
                .as_array()
                .ok_or_else(|| tok_err("added_tokens must be an array"))?;
            for entry in arr {
                let content = entry
                    .get("content")
                    .and_then(Value::as_str)
                    .ok_or_else(|| tok_err("added_tokens entry missing string 'content'"))?;
                if content.is_empty() {
                    return Err(tok_err("added token content must not be empty"));
                }
                let id_u64 = entry
                    .get("id")
                    .and_then(Value::as_u64)
                    .ok_or_else(|| tok_err(format!("added token '{content}' missing integer 'id'")))?;
                let id = u32::try_from(id_u64).map_err(|_| {
                    tok_err(format!("added token id {id_u64} exceeds u32"))
                })?;
                let special = entry
                    .get("special")
                    .and_then(Value::as_bool)
                    .unwrap_or(true);
                let idx = id as usize;
                if id_to_token.len() <= idx {
                    id_to_token.resize(idx + 1, None);
                }
                // added token은 원문 그대로가 정본이므로 vocab/이전 항목을 덮어쓴다.
                id_to_token[idx] = Some(content.to_string());
                literal_ids.insert(id);
                if special {
                    special_ids.insert(id);
                }
                added_tokens.push((content.to_string(), id));
            }
        }
        // 최장 일치 우선.
        added_tokens.sort_by(|a, b| b.0.len().cmp(&a.0.len()).then_with(|| a.0.cmp(&b.0)));

        let byte_level = contains_type(root.get("decoder"), "ByteLevel")
            || contains_type(root.get("pre_tokenizer"), "ByteLevel");
        let (byte_encoder, byte_decoder) = if byte_level {
            let enc = bytes_to_unicode();
            let dec = enc
                .iter()
                .enumerate()
                .map(|(b, &ch)| (ch, b as u8))
                .collect();
            (enc.to_vec(), dec)
        } else {
            (Vec::new(), HashMap::new())
        };

        // tokenizer.json의 Split 정규식을 읽어 사전 토큰화에 사용한다.
        // 마지막 공백 전방 탐색(\s+(?!\S)|\s+)은 Rust regex가 지원하지 않으므로
        // split_pretokenize의 꼬리 공백 분리 로직으로 동등하게 처리한다.
        let split_pattern = extract_split_regex(root.get("pre_tokenizer"))
            .filter(|pattern| pattern.contains(r"\s+(?!\S)|\s+"))
            .map(|pattern| {
                regex::Regex::new(&format!(
                    "^(?:{})",
                    pattern.replace(r"\s+(?!\S)|\s+", r"\s+")
                ))
                .map_err(|e| tok_err(format!("사전 토큰화 패턴 오류: {e}")))
            })
            .transpose()?;

        let unk_token = model
            .get("unk_token")
            .and_then(Value::as_str)
            .and_then(|t| vocab.get(t).copied());

        let (pair_merges, char_to_id) = build_fast_bpe_tables(&vocab, &merge_ranks);
        let added_all_angle = !added_tokens.is_empty()
            && added_tokens.iter().all(|(s, _)| s.starts_with("<|"));
        let added_all_lt = !added_tokens.is_empty()
            && added_tokens.iter().all(|(s, _)| s.starts_with('<'));

        let (pre_kind, qwen4_pattern) = if byte_level && has_split_regex(root.get("pre_tokenizer"), QWEN4_SPLIT_PATTERN) {
            let pattern = regex::Regex::new(&format!("^(?:{QWEN4_SPLIT_HEAD})"))
                .map_err(|e| tok_err(format!("Qwen4 사전 토큰화 패턴 오류: {e}")))?;
            (PreTokenizerKind::Qwen4, Some(pattern))
        } else {
            (PreTokenizerKind::Default, None)
        };
        // Qwen4 Split 패턴도 꼬리 공백 전방 탐색을 포함하지만 전용 경로를 쓴다.
        let split_pattern = if matches!(pre_kind, PreTokenizerKind::Qwen4) {
            None
        } else {
            split_pattern
        };

        Ok(Self {
            vocab,
            id_to_token,
            special_ids,
            literal_ids,
            added_tokens,
            merge_ranks,
            pair_merges,
            char_to_id,
            added_all_angle,
            added_all_lt,
            byte_level,
            split_pattern,
            pre_kind,
            qwen4_pattern,
            byte_encoder,
            byte_decoder,
            tiktoken_ranks: None,
            tiktoken_bytes: None,
            unk_token,
            eos_id: None,
        })
    }

    /// 토크나이저 설정에 등록된 EOS 토큰 ID.
    pub fn eos_id(&self) -> Option<u32> {
        self.eos_id
    }

    /// 토크나이저 어휘 테이블 크기(최대 토큰 ID + 1).
    pub fn vocab_size(&self) -> usize {
        self.id_to_token
            .len()
            .max(self.tiktoken_bytes.as_ref().map_or(0, Vec::len))
    }

    /// 토큰 문자열에 해당하는 정수 ID를 찾는다.
    pub fn token_id(&self, token: &str) -> Option<u32> {
        self.vocab
            .get(token)
            .copied()
            .or_else(|| {
                self.added_tokens
                    .iter()
                    .find_map(|(content, id)| (content == token).then_some(*id))
            })
            .or_else(|| {
                self.tiktoken_ranks
                    .as_ref()
                    .and_then(|ranks| ranks.get(token.as_bytes()).copied())
            })
    }

    /// 사전 토큰화 종류(Qwen4 Split 패턴 검출 여부).
    pub fn pre_tokenizer_kind(&self) -> PreTokenizerKind {
        self.pre_kind
    }

    /// 텍스트를 토큰 ID 열로 인코딩한다(added/special 토큰 문자열을 인식한다).
    pub fn encode(&self, text: &str) -> Result<Vec<u32>> {
        self.encode_with_special(text, true)
    }

    /// 텍스트를 토큰 ID 열로 인코딩한다.
    ///
    /// `parse_special=false`이면 added/special 토큰 문자열을 매칭하지 않고
    /// 전체를 리터럴 BPE로 인코딩한다(사용자 입력이 제어 토큰이 되지 않게 할 때).
    pub fn encode_with_special(&self, text: &str, parse_special: bool) -> Result<Vec<u32>> {
        let mut out = Vec::with_capacity(text.len() / 3 + 16);
        let mut piece_cache: HashMap<&str, (usize, usize)> = HashMap::new();
        if !parse_special || self.added_tokens.is_empty() {
            self.encode_segment(text, &mut out, &mut piece_cache)?;
            return Ok(out);
        }
        let mut segment_start = 0usize;
        let mut i = 0usize;
        if self.added_all_angle {
            while let Some(rel) = text[i..].find("<|") {
                let pos = i + rel;
                if let Some((content, id)) = self.match_added(&text[pos..]) {
                    if segment_start < pos {
                        self.encode_segment(&text[segment_start..pos], &mut out, &mut piece_cache)?;
                    }
                    out.push(id);
                    i = pos + content.len();
                    segment_start = i;
                } else {
                    i = pos + 2;
                }
            }
        } else {
            while i < text.len() {
                if self.added_all_lt {
                    // added token이 모두 '<'로 시작하므로 다음 '<'까지 건너뛴다.
                    match text[i..].find('<') {
                        Some(rel) => i += rel,
                        None => break,
                    }
                }
                if let Some((content, id)) = self.match_added(&text[i..]) {
                    if segment_start < i {
                        self.encode_segment(&text[segment_start..i], &mut out, &mut piece_cache)?;
                    }
                    out.push(id);
                    i += content.len();
                    segment_start = i;
                } else {
                    let len = text[i..]
                        .chars()
                        .next()
                        .map(|c| c.len_utf8())
                        .unwrap_or(1);
                    i += len;
                }
            }
        }
        if segment_start < text.len() {
            self.encode_segment(&text[segment_start..], &mut out, &mut piece_cache)?;
        }
        Ok(out)
    }

    fn match_added(&self, rest: &str) -> Option<(&str, u32)> {
        if self.split_pattern.is_some() && !rest.starts_with("<|") {
            return None;
        }
        self.added_tokens
            .iter()
            .find(|(content, _)| rest.starts_with(content.as_str()))
            .map(|(content, id)| (content.as_str(), *id))
    }

    fn encode_segment<'a>(
        &self,
        segment: &'a str,
        out: &mut Vec<u32>,
        piece_cache: &mut HashMap<&'a str, (usize, usize)>,
    ) -> Result<()> {
        if segment.is_empty() {
            return Ok(());
        }
        if let Some(ranks) = self.tiktoken_ranks.as_ref() {
            let pieces = match (&self.split_pattern, &self.qwen4_pattern) {
                (Some(pattern), _) => split_pretokenize(segment, pattern)?,
                (None, Some(pattern)) => qwen4_pretokenize(segment, pattern)?,
                (None, None) => pretokenize(segment),
            };
            let mut parts_scratch = Vec::new();
            for piece in pieces {
                if let Some(&(start, end)) = piece_cache.get(piece) {
                    out.extend_from_within(start..end);
                    continue;
                }
                let out_start = out.len();
                tiktoken_bpe_encode(
                    piece.as_bytes(),
                    ranks,
                    self.unk_token,
                    &mut parts_scratch,
                    out,
                )?;
                let out_end = out.len();
                if piece_cache.len() < 65_536 {
                    piece_cache.insert(piece, (out_start, out_end));
                }
            }
            return Ok(());
        }
        if self.byte_level {
            let pieces = match (&self.split_pattern, &self.qwen4_pattern) {
                (Some(pattern), _) => split_pretokenize(segment, pattern)?,
                (None, Some(pattern)) => qwen4_pretokenize(segment, pattern)?,
                (None, None) => pretokenize(segment),
            };
            let mut encoded = String::new();
            let mut ids_scratch = Vec::new();
            for piece in pieces {
                if let Some(&(start, end)) = piece_cache.get(piece) {
                    out.extend_from_within(start..end);
                    continue;
                }
                let out_start = out.len();
                encoded.clear();
                for &b in piece.as_bytes() {
                    encoded.push(self.byte_encoder[b as usize]);
                }
                // Basalt의 ignore_merges 옵션은 완전 일치하는 일반 토큰을 우선한다.
                // Qwen4(`ignore_merges: true`)도 동일하게 완전 일치 vocab 토큰을 우선한다.
                let mut matched_whole = false;
                if self.split_pattern.is_some() || self.qwen4_pattern.is_some() {
                    if let Some(&id) = self.vocab.get(&encoded) {
                        if !self.special_ids.contains(&id) {
                            out.push(id);
                            matched_whole = true;
                        }
                    }
                }
                if !matched_whole {
                    self.bpe_fast(&encoded, out, &mut ids_scratch)?;
                }
                let out_end = out.len();
                if piece_cache.len() < 65_536 {
                    piece_cache.insert(piece, (out_start, out_end));
                }
            }
        } else {
            let mut ids_scratch = Vec::new();
            for piece in pretokenize(segment) {
                if let Some(&(start, end)) = piece_cache.get(piece) {
                    out.extend_from_within(start..end);
                    continue;
                }
                let out_start = out.len();
                self.bpe_fast(piece, out, &mut ids_scratch)?;
                let out_end = out.len();
                if piece_cache.len() < 65_536 {
                    piece_cache.insert(piece, (out_start, out_end));
                }
            }
        }
        Ok(())
    }

    fn bpe_fast(&self, word: &str, out: &mut Vec<u32>, ids: &mut Vec<u32>) -> Result<()> {
        if word.is_empty() {
            return Ok(());
        }
        // 고속 정수 BPE 경로: 모든 문자가 vocab에 있고 모든 병합 규칙이 정수 테이블에 매핑된 경우.
        if self.pair_merges.len() == self.merge_ranks.len() {
            ids.clear();
            let mut all_mapped = true;
            for ch in word.chars() {
                if let Some(&id) = self.char_to_id.get(&ch) {
                    ids.push(id);
                } else {
                    all_mapped = false;
                    break;
                }
            }
            if all_mapped {
                while ids.len() > 1 {
                    let mut best_rank = usize::MAX;
                    let mut best_pos = 0usize;
                    let mut best_merged = 0u32;
                    for i in 0..ids.len() - 1 {
                        let key = (u64::from(ids[i]) << 32) | u64::from(ids[i + 1]);
                        if let Some(&(rank, merged)) = self.pair_merges.get(&key) {
                            if rank < best_rank {
                                best_rank = rank;
                                best_pos = i;
                                best_merged = merged;
                            }
                        }
                    }
                    if best_rank == usize::MAX {
                        break;
                    }
                    ids[best_pos] = best_merged;
                    ids.remove(best_pos + 1);
                }
                out.extend_from_slice(ids);
                return Ok(());
            }
        }
        self.bpe(word, out)
    }

    fn bpe(&self, word: &str, out: &mut Vec<u32>) -> Result<()> {
        if word.is_empty() {
            return Ok(());
        }
        let mut symbols: Vec<String> = word.chars().map(|c| c.to_string()).collect();
        while symbols.len() > 1 {
            let mut best: Option<(usize, usize)> = None;
            for i in 0..symbols.len() - 1 {
                let key = format!("{} {}", symbols[i], symbols[i + 1]);
                if let Some(&rank) = self.merge_ranks.get(&key) {
                    if best.map_or(true, |(best_rank, _)| rank < best_rank) {
                        best = Some((rank, i));
                    }
                }
            }
            let Some((_, pos)) = best else { break };
            let merged = format!("{}{}", symbols[pos], symbols[pos + 1]);
            symbols[pos] = merged;
            symbols.remove(pos + 1);
        }
        for sym in symbols {
            match self.vocab.get(&sym) {
                Some(&id) => out.push(id),
                None => {
                    if let Some(unk) = self.unk_token {
                        out.push(unk);
                    } else {
                        return Err(tok_err(format!("symbol '{sym}' not found in vocab")));
                    }
                }
            }
        }
        Ok(())
    }

    /// 토큰 ID 열을 문자열로 디코딩한다.
    pub fn decode(&self, ids: &[u32], skip_special_tokens: bool) -> Result<String> {
        let mut bytes = Vec::new();
        for &id in ids {
            if let Some(chunk) = self.token_bytes(id, skip_special_tokens)? {
                bytes.extend_from_slice(&chunk);
            }
        }
        Ok(String::from_utf8_lossy(&bytes).into_owned())
    }

    /// 단일 토큰 ID를 원시 바이트열로 변환한다. 스킵 대상이면 `None`.
    pub fn token_bytes(&self, id: u32, skip_special_tokens: bool) -> Result<Option<Vec<u8>>> {
        let idx = id as usize;
        if skip_special_tokens && self.special_ids.contains(&id) {
            let exists = self.id_to_token.get(idx).is_some_and(Option::is_some)
                || self
                    .tiktoken_bytes
                    .as_ref()
                    .and_then(|t| t.get(idx))
                    .is_some_and(Option::is_some);
            if !exists {
                return Err(tok_err(format!("unknown token id {id}")));
            }
            return Ok(None);
        }
        if let Some(content) = self.id_to_token.get(idx).and_then(|t| t.as_ref()) {
            if self.literal_ids.contains(&id) {
                return Ok(Some(content.as_bytes().to_vec()));
            }
            if self.byte_level {
                let mut bytes = Vec::with_capacity(content.len());
                for ch in content.chars() {
                    let b = self.byte_decoder.get(&ch).ok_or_else(|| {
                        tok_err(format!("token id {id} contains non-byte-level char '{ch}'"))
                    })?;
                    bytes.push(*b);
                }
                return Ok(Some(bytes));
            }
            return Ok(Some(content.as_bytes().to_vec()));
        }
        if let Some(raw) = self
            .tiktoken_bytes
            .as_ref()
            .and_then(|t| t.get(idx))
            .and_then(|b| b.as_ref())
        {
            return Ok(Some(raw.clone()));
        }
        Err(tok_err(format!("unknown token id {id}")))
    }

    /// 증분 스트리밍 디코더를 생성한다.
    pub fn stream_decoder(&self, skip_special_tokens: bool) -> TokenStreamDecoder<'_> {
        TokenStreamDecoder::new(self, skip_special_tokens)
    }
}

/// `tokenizer_config.json`의 토큰 필드(문자열 또는 `{"content": ...}` 객체)에서 문자열을 추출한다.
fn extract_config_token_str(value: Option<&Value>) -> Option<String> {
    let v = value?;
    if let Some(s) = v.as_str() {
        return (!s.is_empty()).then(|| s.to_string());
    }
    v.get("content")
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
        .map(str::to_string)
}

/// 표준 Base64(RFC 4648) 문자열을 외부 크레이트 없이 원시 바이트열로 디코딩한다.
fn decode_base64(input: &str) -> Result<Vec<u8>> {
    let bytes = input.as_bytes();
    if bytes.is_empty() || bytes.len() % 4 != 0 {
        return Err(tok_err(format!("base64 length {} is invalid", bytes.len())));
    }
    let val = |b: u8| -> Option<u8> {
        match b {
            b'A'..=b'Z' => Some(b - b'A'),
            b'a'..=b'z' => Some(b - b'a' + 26),
            b'0'..=b'9' => Some(b - b'0' + 52),
            b'+' => Some(62),
            b'/' => Some(63),
            _ => None,
        }
    };
    let mut out = Vec::with_capacity((bytes.len() / 4) * 3);
    for (chunk_idx, chunk) in bytes.chunks_exact(4).enumerate() {
        let is_last = (chunk_idx + 1) * 4 == bytes.len();
        let a = val(chunk[0]).ok_or_else(|| tok_err("invalid base64 char"))?;
        let b = val(chunk[1]).ok_or_else(|| tok_err("invalid base64 char"))?;
        let pad2 = chunk[2] == b'=';
        let pad3 = chunk[3] == b'=';
        if (pad2 || pad3) && !is_last {
            return Err(tok_err("base64 padding before end"));
        }
        if pad2 && !pad3 {
            return Err(tok_err("invalid base64 padding"));
        }
        if pad2 {
            out.push((a << 2) | (b >> 4));
        } else if pad3 {
            let c = val(chunk[2]).ok_or_else(|| tok_err("invalid base64 char"))?;
            out.push((a << 2) | (b >> 4));
            out.push((b << 4) | (c >> 2));
        } else {
            let c = val(chunk[2]).ok_or_else(|| tok_err("invalid base64 char"))?;
            let d = val(chunk[3]).ok_or_else(|| tok_err("invalid base64 char"))?;
            out.push((a << 2) | (b >> 4));
            out.push((b << 4) | (c >> 2));
            out.push((c << 6) | d);
        }
    }
    Ok(out)
}

/// `tiktoken` 방식의 rank 기반 byte-pair BPE 인코딩(할당 최소화를 위해 `parts` 버퍼 재사용).
fn tiktoken_bpe_encode(
    bytes: &[u8],
    ranks: &HashMap<Vec<u8>, u32>,
    unk_token: Option<u32>,
    parts: &mut Vec<(usize, u32)>,
    out: &mut Vec<u32>,
) -> Result<()> {
    if bytes.is_empty() {
        return Ok(());
    }
    if let Some(&id) = ranks.get(bytes) {
        out.push(id);
        return Ok(());
    }
    if bytes.len() == 1 {
        return match unk_token {
            Some(unk) => {
                out.push(unk);
                Ok(())
            }
            None => Err(tok_err(format!(
                "tiktoken byte 0x{:02x} not found in vocab",
                bytes[0]
            ))),
        };
    }

    parts.clear();
    parts.reserve(bytes.len() + 1);
    for i in 0..bytes.len() - 1 {
        let rank = ranks.get(&bytes[i..i + 2]).copied().unwrap_or(u32::MAX);
        parts.push((i, rank));
    }
    parts.push((bytes.len() - 1, u32::MAX));
    parts.push((bytes.len(), u32::MAX));

    while parts.len() > 2 {
        let mut min_rank = u32::MAX;
        let mut min_idx = 0usize;
        for (i, &(_, rank)) in parts[..parts.len() - 2].iter().enumerate() {
            if rank < min_rank {
                min_rank = rank;
                min_idx = i;
            }
        }
        if min_rank == u32::MAX {
            break;
        }
        parts.remove(min_idx + 1);
        parts[min_idx].1 = if min_idx + 2 < parts.len() {
            let start = parts[min_idx].0;
            let end = parts[min_idx + 2].0;
            ranks.get(&bytes[start..end]).copied().unwrap_or(u32::MAX)
        } else {
            u32::MAX
        };
        if min_idx > 0 {
            let start = parts[min_idx - 1].0;
            let end = parts[min_idx + 1].0;
            parts[min_idx - 1].1 = ranks.get(&bytes[start..end]).copied().unwrap_or(u32::MAX);
        }
    }

    for w in parts.windows(2) {
        let slice = &bytes[w[0].0..w[1].0];
        match ranks.get(slice) {
            Some(&id) => out.push(id),
            None => match unk_token {
                Some(unk) => out.push(unk),
                None => {
                    return Err(tok_err(format!(
                        "tiktoken slice {slice:?} not found in vocab"
                    )))
                }
            },
        }
    }
    Ok(())
}

fn collect_vocab(
    vocab_obj: &serde_json::Map<String, Value>,
) -> Result<(HashMap<String, u32>, Vec<Option<String>>)> {
    let mut vocab = HashMap::with_capacity(vocab_obj.len());
    let mut id_to_token: Vec<Option<String>> = Vec::new();
    for (token, id_value) in vocab_obj {
        let id_u64 = id_value.as_u64().ok_or_else(|| {
            tok_err(format!("vocab id for '{token}' is not an unsigned integer"))
        })?;
        let id = u32::try_from(id_u64)
            .map_err(|_| tok_err(format!("vocab id {id_u64} exceeds u32")))?;
        let idx = id as usize;
        if id_to_token.len() <= idx {
            id_to_token.resize(idx + 1, None);
        }
        if id_to_token[idx].is_some() {
            return Err(tok_err(format!("duplicate vocab id {id}")));
        }
        id_to_token[idx] = Some(token.clone());
        vocab.insert(token.clone(), id);
    }
    Ok((vocab, id_to_token))
}

fn parse_merge_entry(entry: &Value, rank: usize) -> Result<(String, String)> {
    match entry {
        Value::String(s) => {
            let (a, b) = s
                .split_once(' ')
                .ok_or_else(|| tok_err(format!("merge entry #{rank} '{s}' must contain a space")))?;
            if a.is_empty() || b.is_empty() {
                return Err(tok_err(format!("merge entry #{rank} '{s}' has empty side")));
            }
            Ok((a.to_string(), b.to_string()))
        }
        Value::Array(arr) if arr.len() == 2 => {
            let a = arr[0].as_str().ok_or_else(|| {
                tok_err(format!("merge entry #{rank}[0] must be a string"))
            })?;
            let b = arr[1].as_str().ok_or_else(|| {
                tok_err(format!("merge entry #{rank}[1] must be a string"))
            })?;
            if a.is_empty() || b.is_empty() {
                return Err(tok_err(format!("merge entry #{rank} has empty side")));
            }
            Ok((a.to_string(), b.to_string()))
        }
        _ => Err(tok_err(format!(
            "merge entry #{rank} must be a 'a b' string or [a, b] array"
        ))),
    }
}

fn build_fast_bpe_tables(
    vocab: &HashMap<String, u32>,
    merge_ranks: &HashMap<String, usize>,
) -> (HashMap<u64, (usize, u32)>, HashMap<char, u32>) {
    let mut char_to_id = HashMap::with_capacity(512);
    for (tok, &id) in vocab {
        let mut chars = tok.chars();
        if let (Some(ch), None) = (chars.next(), chars.next()) {
            char_to_id.insert(ch, id);
        }
    }
    let mut pair_merges = HashMap::with_capacity(merge_ranks.len());
    let mut merged_buf = String::with_capacity(64);
    for (pair, &rank) in merge_ranks {
        if let Some((a, b)) = pair.split_once(' ') {
            if let (Some(&a_id), Some(&b_id)) = (vocab.get(a), vocab.get(b)) {
                merged_buf.clear();
                merged_buf.push_str(a);
                merged_buf.push_str(b);
                if let Some(&m_id) = vocab.get(&merged_buf) {
                    let key = (u64::from(a_id) << 32) | u64::from(b_id);
                    pair_merges.insert(key, (rank, m_id));
                }
            }
        }
    }
    (pair_merges, char_to_id)
}

/// `pre_tokenizer`에서 첫 `Split`의 정규식 패턴을 추출한다.
/// `Sequence`면 `pretokenizers` 배열을 순회하고, 단일 `Split`이면 그대로 읽는다.
fn extract_split_regex(pre_tokenizer: Option<&Value>) -> Option<&str> {
    let pre = pre_tokenizer?;
    let split = match pre.get("type").and_then(Value::as_str) {
        Some("Sequence") => pre
            .get("pretokenizers")
            .and_then(Value::as_array)?
            .iter()
            .find(|p| p.get("type").and_then(Value::as_str) == Some("Split"))?,
        Some("Split") => pre,
        _ => return None,
    };
    split.get("pattern")?.get("Regex")?.as_str()
}

/// JSON 트리 어디에든 `"type": target` 객체가 있는지 검사한다.
fn contains_type(value: Option<&Value>, target: &str) -> bool {
    match value {
        Some(Value::Object(map)) => {
            if map.get("type").and_then(Value::as_str) == Some(target) {
                return true;
            }
            map.values().any(|v| contains_type(Some(v), target))
        }
        Some(Value::Array(arr)) => arr.iter().any(|v| contains_type(Some(v), target)),
        _ => false,
    }
}

/// GPT-2/Tekken byte-level 알파벳(바이트 → 유니코드 문자) 테이블.
/// 인덱스는 원본 바이트 값(0..=255)이다.
fn bytes_to_unicode() -> [char; 256] {
    let mut table = ['\0'; 256];
    let mut used = [false; 256];
    for b in (b'!'..=b'~').chain(0xA1..=0xAC).chain(0xAE..=0xFF) {
        table[b as usize] = char::from(b);
        used[b as usize] = true;
    }
    let mut n = 0u32;
    for b in 0..=255usize {
        if !used[b] {
            table[b] = char::from_u32(256 + n).expect("valid unicode scalar");
            n += 1;
        }
    }
    table
}

fn split_pretokenize<'a>(mut text: &'a str, pattern: &regex::Regex) -> Result<Vec<&'a str>> {
    let mut pieces = Vec::new();
    while !text.is_empty() {
        let mut piece = pattern.find(text).filter(|m| !m.is_empty())
            .ok_or_else(|| tok_err("사전 토큰화 실패"))?.as_str();
        // 뒤에 단어가 오면 마지막 공백을 다음 조각의 접두사로 남긴다.
        if piece.len() < text.len() && !piece.contains(['\r', '\n'])
            && piece.chars().all(char::is_whitespace)
        {
            if let Some((last, _)) = piece.char_indices().next_back() {
                if last > 0 {
                    piece = &piece[..last];
                }
            }
        }
        pieces.push(piece);
        text = &text[piece.len()..];
    }
    Ok(pieces)
}

/// JSON 트리 어디에든 `"Regex": pattern` 문자열이 있는지 검사한다.
fn has_split_regex(value: Option<&Value>, pattern: &str) -> bool {
    match value {
        Some(Value::Object(map)) => {
            map.get("Regex").and_then(Value::as_str) == Some(pattern)
                || map.values().any(|v| has_split_regex(Some(v), pattern))
        }
        Some(Value::Array(arr)) => arr.iter().any(|v| has_split_regex(Some(v), pattern)),
        _ => false,
    }
}

/// Qwen4 사전 토큰화.
///
/// 정규식 `...|\s*[\r\n]+|\s+(?!\S)|\s+`에서 전방 탐색을 쓰는 마지막 두 대안만 수동 처리한다:
/// 공백 구간이 텍스트 끝이면 전체, 아니면 마지막 공백 1개를 남기고(길이 1이면 그대로) 자른다.
/// (`head`가 매칭되지 않는 위치는 개행 없는 공백 구간뿐이다.)
fn qwen4_pretokenize<'a>(mut text: &'a str, head: &regex::Regex) -> Result<Vec<&'a str>> {
    let mut pieces = Vec::new();
    while !text.is_empty() {
        let len = match head.find(text).filter(|m| !m.is_empty()) {
            Some(m) => m.end(),
            None => {
                let ws_end = scan_class(text, 0, char::is_whitespace);
                if ws_end == 0 {
                    return Err(tok_err("Qwen4 사전 토큰화 실패"));
                }
                match text[..ws_end].char_indices().next_back() {
                    Some((last, _)) if ws_end < text.len() && last > 0 => last,
                    _ => ws_end,
                }
            }
        };
        pieces.push(&text[..len]);
        text = &text[len..];
    }
    Ok(pieces)
}

/// GPT-2 스타일 사전 토큰화(문자 범주 기반, 정규식 의존성 없음).
fn pretokenize(text: &str) -> Vec<&str> {
    const CONTRACTIONS: [&str; 7] = ["'s", "'t", "'re", "'ve", "'m", "'ll", "'d"];
    let mut out = Vec::new();
    let mut i = 0usize;
    while i < text.len() {
        let rest = &text[i..];
        let mut matched_contraction = false;
        for pat in CONTRACTIONS {
            if rest.starts_with(pat) {
                out.push(&text[i..i + pat.len()]);
                i += pat.len();
                matched_contraction = true;
                break;
            }
        }
        if matched_contraction {
            continue;
        }

        let first = rest.chars().next().expect("non-empty rest");
        let after_space = if first == ' ' { i + 1 } else { i };
        if after_space < text.len() && (first == ' ' || !first.is_whitespace()) {
            let next = text[after_space..].chars().next().expect("in bounds");
            if next.is_alphabetic() {
                let end = scan_class(text, after_space, |c| c.is_alphabetic());
                out.push(&text[i..end]);
                i = end;
                continue;
            }
            if next.is_numeric() {
                let end = scan_class(text, after_space, |c| c.is_numeric());
                out.push(&text[i..end]);
                i = end;
                continue;
            }
            if !next.is_whitespace() {
                let end = scan_class(text, after_space, |c| {
                    !c.is_whitespace() && !c.is_alphabetic() && !c.is_numeric()
                });
                out.push(&text[i..end]);
                i = end;
                continue;
            }
        }

        // 공백 실행: 뒤에 비공백이 오면 마지막 공백 1개를 남겨 다음 토큰의 선행 공백으로 쓴다.
        let ws_end = scan_class(text, i, char::is_whitespace);
        let ws_count = text[i..ws_end].chars().count();
        if ws_end < text.len() && ws_count > 1 {
            let last_start = text[i..ws_end]
                .char_indices()
                .last()
                .map(|(idx, _)| i + idx)
                .expect("non-empty ws");
            out.push(&text[i..last_start]);
            i = last_start;
        } else {
            out.push(&text[i..ws_end]);
            i = ws_end;
        }
    }
    out
}

fn scan_class<F: Fn(char) -> bool>(text: &str, start: usize, pred: F) -> usize {
    text[start..]
        .char_indices()
        .find(|(_, c)| !pred(*c))
        .map(|(idx, _)| start + idx)
        .unwrap_or(text.len())
}

/// 완성된 UTF-8 코드포인트만 방출하고 미완성 꼬리는 버퍼링하는 스트리밍 디코더.
#[derive(Debug, Default, Clone)]
pub struct Utf8StreamDecoder {
    pending: Vec<u8>,
}

impl Utf8StreamDecoder {
    pub fn new() -> Self {
        Self::default()
    }

    /// 바이트 조각을 추가하고 완성된 UTF-8 문자열만 돌려준다.
    pub fn push(&mut self, bytes: &[u8]) -> String {
        self.pending.extend_from_slice(bytes);
        let mut out = String::new();
        loop {
            match std::str::from_utf8(&self.pending) {
                Ok(s) => {
                    out.push_str(s);
                    self.pending.clear();
                    break;
                }
                Err(e) => {
                    let valid = e.valid_up_to();
                    if valid > 0 {
                        out.push_str(
                            std::str::from_utf8(&self.pending[..valid]).expect("valid prefix"),
                        );
                        self.pending.drain(..valid);
                    }
                    match e.error_len() {
                        None => break, // 미완성 시퀀스: 다음 조각 대기
                        Some(invalid_len) => {
                            out.push(char::REPLACEMENT_CHARACTER);
                            self.pending.drain(..invalid_len);
                        }
                    }
                }
            }
        }
        out
    }

    /// 버퍼에 남은 미완성/손상 바이트를 정리하고 방출한다.
    pub fn finish(&mut self) -> String {
        if self.pending.is_empty() {
            return String::new();
        }
        let out = String::from_utf8_lossy(&self.pending).into_owned();
        self.pending.clear();
        out
    }

    pub fn pending_len(&self) -> usize {
        self.pending.len()
    }
}

/// 토큰 ID를 증분 디코딩하는 스트리밍 디코더.
#[derive(Debug)]
pub struct TokenStreamDecoder<'a> {
    tokenizer: &'a Tokenizer,
    utf8: Utf8StreamDecoder,
    skip_special_tokens: bool,
}

impl<'a> TokenStreamDecoder<'a> {
    pub fn new(tokenizer: &'a Tokenizer, skip_special_tokens: bool) -> Self {
        Self {
            tokenizer,
            utf8: Utf8StreamDecoder::new(),
            skip_special_tokens,
        }
    }

    /// 토큰 1개를 추가하고 새로 완성된 문자열 조각을 돌려준다.
    pub fn push_token(&mut self, id: u32) -> Result<String> {
        match self.tokenizer.token_bytes(id, self.skip_special_tokens)? {
            Some(bytes) => Ok(self.utf8.push(&bytes)),
            None => Ok(String::new()),
        }
    }

    /// 남은 미완성 바이트를 정리한다.
    pub fn finish(&mut self) -> String {
        self.utf8.finish()
    }
}

/// 채팅 메시지 역할.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Role {
    System,
    Developer,
    User,
    Assistant,
    Tool,
}

impl Role {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::System => "system",
            Self::Developer => "developer",
            Self::Tool => "tool",
            Self::User => "user",
            Self::Assistant => "assistant",
        }
    }
}

impl std::fmt::Display for Role {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}

impl std::str::FromStr for Role {
    type Err = EngineError;

    fn from_str(s: &str) -> Result<Self> {
        match s {
            "system" => Ok(Self::System),
            "developer" => Ok(Self::Developer),
            "tool" => Ok(Self::Tool),
            "user" => Ok(Self::User),
            "assistant" => Ok(Self::Assistant),
            other => Err(tok_err(format!("unknown chat role '{other}'"))),
        }
    }
}

/// 비전 입력 이미지(디코드·리사이즈 완료된 RGB, HWC u8, 가로·세로는 28의 배수).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ChatImage {
    pub width: usize,
    pub height: usize,
    pub rgb: Vec<u8>,
}

/// 채팅 템플릿이 렌더링하는 이미지 1장 자리 토큰 텍스트(`image_token_id = 200092`).
pub const IMAGE_PLACEHOLDER: &str = "<|patch|>";
/// `ChatMessage.content` 안에서 이미지 위치를 나타내는 내부 마커(사설 영역 문자).
/// 템플릿이 이스케이프 후 `IMAGE_PLACEHOLDER`로 바꾼다(사용자 텍스트의 `<|patch|>`는 이스케이프됨).
pub const IMAGE_MARKER: char = '\u{E000}';
/// `IMAGE_PLACEHOLDER`의 토큰 ID.
pub const IMAGE_TOKEN_ID: u32 = 200_092;

/// 채팅 메시지 1건.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ChatMessage {
    pub role: Role,
    /// 본문. 이미지는 등장 순서대로 `IMAGE_PLACEHOLDER`가 삽입된다.
    pub content: String,
    /// Assistant 이전 턴의 네이티브 Reasoning(`to=self`) 본문.
    pub reasoning_content: Option<String>,
    /// `content` 안 `IMAGE_PLACEHOLDER`와 순서대로 대응하는 이미지(없으면 텍스트 전용).
    pub images: Vec<ChatImage>,
    pub tool_calls: Vec<serde_json::Value>,
    pub tool_call_id: Option<String>,
    pub tool_name: Option<String>,
    pub tools: Vec<serde_json::Value>,
    pub response_format: Option<serde_json::Value>,
    pub tool_choice: Option<serde_json::Value>,
}

impl ChatMessage {
    pub fn new(role: Role, content: impl Into<String>) -> Self {
        Self {
            role,
            content: content.into(),
            reasoning_content: None,
            images: Vec::new(),
            tool_calls: Vec::new(),
            tool_call_id: None,
            tool_name: None,
            tools: Vec::new(),
            response_format: None,
            tool_choice: None,
        }
    }

    pub fn with_images(mut self, images: Vec<ChatImage>) -> Self {
        self.images = images;
        self
    }

    pub fn with_reasoning_content(mut self, reasoning: impl Into<String>) -> Self {
        self.reasoning_content = Some(reasoning.into());
        self
    }

    pub fn system(content: impl Into<String>) -> Self {
        Self::new(Role::System, content)
    }

    pub fn user(content: impl Into<String>) -> Self {
        Self::new(Role::User, content)
    }

    pub fn assistant(content: impl Into<String>) -> Self {
        Self::new(Role::Assistant, content)
    }
}

/// 지원 채팅 템플릿(서버 테스트·범용 프롬프트 폴백용).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ChatTemplate {
    /// `<|im_start|>role\ncontent<|im_end|>\n` + assistant 생성 프롬프트.
    ChatML,
}

impl ChatTemplate {
    /// 메시지 배열을 프롬프트 문자열로 변환한다.
    pub fn format(&self, messages: &[ChatMessage]) -> Result<String> {
        if messages.is_empty() {
            return Err(tok_err("chat template: messages must not be empty"));
        }
        match self {
            Self::ChatML => Self::format_chatml(messages),
        }
    }

    /// 요청의 Reasoning 수준을 반영해 메시지 배열을 프롬프트로 변환한다(ChatML은 수준을 무시).
    pub fn format_with_reasoning(
        &self,
        messages: &[ChatMessage],
        _effort: ReasoningEffort,
    ) -> Result<String> {
        self.format(messages)
    }

    fn format_chatml(messages: &[ChatMessage]) -> Result<String> {
        let mut out = String::new();
        for msg in messages {
            out.push_str("<|im_start|>");
            out.push_str(msg.role.as_str());
            out.push('\n');
            out.push_str(&msg.content);
            out.push_str("<|im_end|>\n");
        }
        out.push_str("<|im_start|>assistant\n");
        Ok(out)
    }

    /// 템플릿이 사용하는 특수 토큰 문자열 목록.
    pub fn special_tokens(&self) -> &'static [&'static str] {
        match self {
            Self::ChatML => &["<|im_start|>", "<|im_end|>", "<|endoftext|>"],
        }
    }

    /// 템플릿의 특수 토큰 중 토크나이저에 존재하는 것들의 ID 테이블.
    pub fn special_token_table(&self, tokenizer: &Tokenizer) -> Vec<(&'static str, u32)> {
        self.special_tokens()
            .iter()
            .filter_map(|&name| tokenizer.token_id(name).map(|id| (name, id)))
            .collect()
    }

    /// 생성 중지(stop) 토큰 ID 목록. 필수 stop 토큰이 없으면 에러.
    pub fn stop_token_ids(&self, tokenizer: &Tokenizer) -> Result<Vec<u32>> {
        let (required, optional): (&[&str], &[&str]) = match self {
            Self::ChatML => (&["<|im_end|>"], &["<|endoftext|>"]),
        };
        let mut ids = Vec::new();
        for name in required {
            let id = tokenizer
                .token_id(name)
                .ok_or_else(|| tok_err(format!("stop token '{name}' missing from tokenizer")))?;
            if !ids.contains(&id) {
                ids.push(id);
            }
        }
        for name in optional {
            if let Some(id) = tokenizer.token_id(name) {
                if !ids.contains(&id) {
                    ids.push(id);
                }
            }
        }
        Ok(ids)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::{json, Value};

    const SPLIT_PATTERN: &str = r#"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+"#;

    const SPECIALS: [&str; 12] = [
        "<|im_start|>",
        "<|im_end|>",
        "<|endoftext|>",
        "<s>",
        "</s>",
        "[SYSTEM_PROMPT]",
        "[/SYSTEM_PROMPT]",
        "[INST]",
        "[/INST]",
        "[TOOL_CALLS]",
        "[ARGS]",
        "a",
    ];

    /// byte-level 단일 바이트 vocab + 특수 토큰 + 선택적 merge를 가진 테스트 토크나이저.
    fn build_tokenizer_json(extra_merges: &[&str]) -> String {
        let enc = bytes_to_unicode();
        let mut vocab = serde_json::Map::new();
        let mut next_id = 0u32;
        for b in 0..=255u16 {
            vocab.insert(enc[b as usize].to_string(), Value::from(next_id));
            next_id += 1;
        }
        let mut added = Vec::new();
        for name in SPECIALS {
            // 'a'는 이미 vocab에 있으므로 added로 중복 등록하지 않는다.
            if name == "a" {
                continue;
            }
            vocab.insert(name.to_string(), Value::from(next_id));
            added.push(json!({"id": next_id, "content": name, "special": true}));
            next_id += 1;
        }
        let mut merges = Vec::new();
        for m in extra_merges {
            let (a, b) = m.split_once(' ').expect("merge format");
            let merged = format!("{a}{b}");
            if !vocab.contains_key(&merged) {
                vocab.insert(merged, Value::from(next_id));
                next_id += 1;
            }
            merges.push(Value::from(*m));
        }
        json!({
            "model": {"type": "BPE", "vocab": vocab, "merges": merges},
            "pre_tokenizer": {"type": "ByteLevel"},
            "decoder": {"type": "ByteLevel"},
            "added_tokens": added,
        })
        .to_string()
    }

    fn test_tokenizer() -> Tokenizer {
        Tokenizer::from_json_str(&build_tokenizer_json(&[])).expect("valid test tokenizer")
    }

    fn tokenizer_with_pre_tokenizer(pre: Value) -> Tokenizer {
        let mut v: Value = serde_json::from_str(&build_tokenizer_json(&[])).unwrap();
        v["pre_tokenizer"] = pre;
        Tokenizer::from_json_str(&v.to_string()).expect("pre_tokenizer tokenizer")
    }

    #[test]
    fn byte_level_roundtrip_korean_and_specials() {
        let tok = test_tokenizer();
        let text = "안녕하세요, 한국어 토크나이저 테스트! 🙂";
        let ids = tok.encode(text).expect("encode");
        assert!(!ids.is_empty());
        assert_eq!(tok.decode(&ids, false).expect("decode"), text);

        // 특수 토큰은 문자열 매칭이 아닌 고정 정수 ID로 인코딩된다.
        let im_end = tok.token_id("<|im_end|>").expect("im_end id");
        let ids = tok.encode("hi<|im_end|>").expect("encode with special");
        assert_eq!(ids.last().copied(), Some(im_end));
        assert_eq!(
            tok.decode(&ids, false).expect("decode with special"),
            "hi<|im_end|>"
        );

        let chatml = ChatTemplate::ChatML;
        let table = chatml.special_token_table(&tok);
        assert!(table.contains(&("<|im_start|>", tok.token_id("<|im_start|>").unwrap())));
        assert!(table.contains(&("<|im_end|>", im_end)));
    }

    #[test]
    fn bpe_merges_apply() {
        let tok = Tokenizer::from_json_str(&build_tokenizer_json(&["a b"])).expect("tokenizer");
        let merged_id = tok.token_id("ab").expect("merged token exists");
        let a_id = tok.token_id("a").unwrap();
        let b_id = tok.token_id("b").unwrap();
        assert_eq!(tok.encode("ab").unwrap(), vec![merged_id]);
        assert_ne!(merged_id, a_id);
        assert_ne!(merged_id, b_id);
        assert_eq!(tok.decode(&[merged_id], false).unwrap(), "ab");
        // merge가 없는 "ac"는 단일 심볼로 분해된다.
        let c_id = tok.token_id("c").unwrap();
        assert_eq!(tok.encode("ac").unwrap(), vec![a_id, c_id]);
    }

    #[test]
    fn utf8_stream_decoder_handles_every_byte_split() {
        let text = "한글🙂테스트";
        let bytes = text.as_bytes();
        for split in 0..=bytes.len() {
            let mut dec = Utf8StreamDecoder::new();
            let first = dec.push(&bytes[..split]);
            assert!(!first.contains(char::REPLACEMENT_CHARACTER));
            let second = dec.push(&bytes[split..]);
            assert!(!second.contains(char::REPLACEMENT_CHARACTER));
            let tail = dec.finish();
            assert_eq!(format!("{first}{second}{tail}"), text);
            assert_eq!(dec.pending_len(), 0);
        }
    }

    #[test]
    fn utf8_stream_decoder_buffers_incomplete_tail_and_handles_invalid() {
        // "한" = ED 95 9C: 앞 2바이트만 넣으면 아직 방출하지 않는다.
        let mut dec = Utf8StreamDecoder::new();
        assert_eq!(dec.push(&[0xED, 0x95]), "");
        assert_eq!(dec.pending_len(), 2);
        assert_eq!(dec.push(&[0x9C]), "한");
        assert_eq!(dec.pending_len(), 0);

        // 미완성 꼬리는 finish에서 대체 문자로 정리된다.
        let mut dec = Utf8StreamDecoder::new();
        assert_eq!(dec.push(&[0xED, 0x95]), "");
        assert_eq!(dec.finish(), "\u{FFFD}");
        assert_eq!(dec.pending_len(), 0);

        // 손상 바이트도 무한 루프 없이 대체 문자로 방출한다.
        let mut dec = Utf8StreamDecoder::new();
        assert_eq!(dec.push(&[0xFF, b'o', b'k']), "\u{FFFD}ok");
    }

    #[test]
    fn token_stream_decoder_never_emits_broken_korean() {
        let tok = test_tokenizer();
        let text = "안녕하세요! 한국어 스트리밍 디코드 테스트 🙂";
        let ids = tok.encode(text).expect("encode");
        // 바이트 토큰들이 멀티바이트 경계를 실제로 가로지르는지 확인.
        assert!(ids.len() > text.chars().count());

        let mut dec = tok.stream_decoder(false);
        let mut out = String::new();
        for &id in &ids {
            let piece = dec.push_token(id).expect("push token");
            assert!(!piece.contains(char::REPLACEMENT_CHARACTER));
            out.push_str(&piece);
        }
        out.push_str(&dec.finish());
        assert_eq!(out, text);

        // 특수 토큰 스킵 검증.
        let im_end = tok.token_id("<|im_end|>").unwrap();
        let mut dec = tok.stream_decoder(true);
        let mut out = String::new();
        let mut ids = tok.encode("끝").unwrap();
        ids.push(im_end);
        for id in ids {
            out.push_str(&dec.push_token(id).unwrap());
        }
        out.push_str(&dec.finish());
        assert_eq!(out, "끝");

        // 잘못된 토큰 ID는 에러.
        assert!(dec.push_token(99_999).is_err());
    }

    #[test]
    fn decode_skip_special_tokens() {
        let tok = test_tokenizer();
        let ids = tok.encode("가<|im_end|>나").expect("encode");
        assert_eq!(tok.decode(&ids, false).unwrap(), "가<|im_end|>나");
        assert_eq!(tok.decode(&ids, true).unwrap(), "가나");
    }

    #[test]
    fn chatml_template_format_and_stop_ids() {
        let tok = test_tokenizer();
        let messages = vec![
            ChatMessage::system("시스템 지침"),
            ChatMessage::user("안녕"),
            ChatMessage::assistant("반가워요"),
            ChatMessage::user("계속"),
        ];
        let prompt = ChatTemplate::ChatML.format(&messages).unwrap();
        let expected = "<|im_start|>system\n시스템 지침<|im_end|>\n\
<|im_start|>user\n안녕<|im_end|>\n\
<|im_start|>assistant\n반가워요<|im_end|>\n\
<|im_start|>user\n계속<|im_end|>\n\
<|im_start|>assistant\n";
        assert_eq!(prompt, expected);

        let stops = ChatTemplate::ChatML.stop_token_ids(&tok).unwrap();
        assert_eq!(
            stops,
            vec![
                tok.token_id("<|im_end|>").unwrap(),
                tok.token_id("<|endoftext|>").unwrap()
            ]
        );
    }

    #[test]
    fn tokenizer_json_sequence_split_loads_split_pattern_and_pretokenizes() {
        let tok = tokenizer_with_pre_tokenizer(json!({
            "type": "Sequence",
            "pretokenizers": [
                {"type": "Split", "pattern": {"Regex": SPLIT_PATTERN}, "behavior": "Isolated", "invert": false},
                {"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": true, "use_regex": false}
            ]
        }));
        let pattern = tok.split_pattern.as_ref().expect("Split 정규식이 로드되어야 한다");
        assert_eq!(
            split_pretokenize("def f():\n    if x:\n        return 1\n", pattern).unwrap(),
            ["def", " f", "():\n", "   ", " if", " x", ":\n", "       ", " return", " ", "1", "\n"]
        );
        assert_eq!(
            split_pretokenize("a\n\nb\n\n\nc\n", pattern).unwrap(),
            ["a", "\n\n", "b", "\n\n\n", "c", "\n"]
        );
        assert_eq!(
            split_pretokenize("a_b(c, d=[1,2]) -> {x: y}; # !!\n", pattern).unwrap(),
            ["a", "_b", "(c", ",", " d", "=[", "1", ",", "2", "])", " ->", " {", "x", ":", " y", "};", " #", " !!\n"]
        );
        assert_eq!(
            split_pretokenize("max_position_embeddings self_attn_layer ", pattern).unwrap(),
            ["max", "_position", "_embeddings", " self", "_attn", "_layer", " "]
        );

        // 단일 Split도 동일하게 로드된다.
        let single = tokenizer_with_pre_tokenizer(json!({
            "type": "Split",
            "pattern": {"Regex": SPLIT_PATTERN},
            "behavior": "Isolated",
            "invert": false
        }));
        assert!(single.split_pattern.is_some());
    }

    #[test]
    fn tokenizer_json_without_split_regex_keeps_fallback_pretokenizer() {
        let tok = tokenizer_with_pre_tokenizer(json!({
            "type": "Sequence",
            "pretokenizers": [{"type": "ByteLevel"}]
        }));
        assert!(tok.split_pattern.is_none());
        let text = "def f_e(): return 1\n  서울1234";
        let ids = tok.encode(text).unwrap();
        assert_eq!(tok.decode(&ids, false).unwrap(), text);

        // 전방 탐색 패턴이 아닌 일반 Split 정규식도 기존 폴백을 유지한다.
        let generic = tokenizer_with_pre_tokenizer(json!({
            "type": "Split",
            "pattern": {"Regex": "[a-z]+|[^a-z]+"},
            "behavior": "Isolated",
            "invert": false
        }));
        assert!(generic.split_pattern.is_none());
        assert_eq!(generic.decode(&generic.encode(text).unwrap(), false).unwrap(), text);
    }

    #[test]
    fn load_and_parse_errors() {
        let missing = std::env::temp_dir().join("ds-core-definitely-missing-tokenizer.json");
        assert!(Tokenizer::from_file(&missing).is_err());
        assert!(Tokenizer::from_json_str("not json").is_err());
        assert!(Tokenizer::from_json_str(r#"{"model":{"type":"WordPiece","vocab":{"a":0}}}"#).is_err());
        assert!(Tokenizer::from_json_str(r#"{"model":{"type":"BPE","vocab":{}}}"#).is_err());
        assert!(Tokenizer::from_json_str(r#"{"model":{"type":"BPE","vocab":{"a":-1}}}"#).is_err());
        assert!(Tokenizer::from_json_str(r#"{"model":{"type":"BPE","vocab":{"a":0,"b":0}}}"#).is_err());
        assert!(Tokenizer::from_json_str(
            r#"{"model":{"type":"BPE","vocab":{"a":0},"merges":["nospace"]}}"#
        )
        .is_err());
        assert!(Tokenizer::from_json_str(
            r#"{"model":{"type":"BPE","vocab":{"a":0}},"added_tokens":[{"id":1,"content":"","special":true}]}"#
        )
        .is_err());
    }

    #[test]
    fn encode_decode_and_stop_errors() {
        // byte-level이 아닌 최소 토크나이저: 'a'만 존재.
        let tok = Tokenizer::from_json_str(
            r#"{"model":{"type":"BPE","vocab":{"a":0},"merges":[]}}"#,
        )
        .unwrap();
        assert_eq!(tok.encode("a").unwrap(), vec![0]);
        assert_eq!(tok.decode(&[0], false).unwrap(), "a");
        assert!(tok.encode("z").is_err());
        assert!(tok.decode(&[42], false).is_err());

        // 필수 stop 토큰이 없으면 템플릿별 에러.
        assert!(ChatTemplate::ChatML.stop_token_ids(&tok).is_err());

        // unk_token 설정 시 미등록 심볼은 unk ID로 대체된다.
        let tok = Tokenizer::from_json_str(
            r#"{"model":{"type":"BPE","vocab":{"a":0,"<unk>":1},"merges":[],"unk_token":"<unk>"}}"#,
        )
        .unwrap();
        assert_eq!(tok.encode("z").unwrap(), vec![1]);
    }

    #[test]
    fn qwen4_pretokenize는_파이썬_regex_정답과_일치한다() {
        let head = regex::Regex::new(&format!("^(?:{QWEN4_SPLIT_HEAD})")).unwrap();
        let cases: Vec<Value> = serde_json::from_str(include_str!(
            "../tests/fixtures/qwen4_pretok_cases.json"
        ))
        .unwrap();
        assert!(cases.len() > 600);
        for case in cases {
            let text = case["text"].as_str().unwrap();
            let want: Vec<&str> = case["pieces"]
                .as_array()
                .unwrap()
                .iter()
                .map(|p| p.as_str().unwrap())
                .collect();
            assert_eq!(qwen4_pretokenize(text, &head).unwrap(), want, "입력 {text:?}");
        }
    }

    fn qwen4_json(pattern: &str) -> String {
        format!(
            r#"{{"model":{{"type":"BPE","vocab":{{"a":0,"b":1,"ab":2}},"merges":["a b"]}},
"added_tokens":[{{"id":3,"content":"<|im_end|>","special":true}}],
"pre_tokenizer":{{"type":"Sequence","pretokenizers":[
 {{"type":"Split","pattern":{{"Regex":{pattern}}},"behavior":"Isolated","invert":false}},
 {{"type":"ByteLevel","add_prefix_space":false,"use_regex":false}}]}},
"decoder":{{"type":"ByteLevel"}}}}"#
        )
    }

    #[test]
    fn qwen4_패턴이_있을_때만_qwen4_종류로_감지한다() {
        let qwen4 = serde_json::to_string(QWEN4_SPLIT_PATTERN).unwrap();
        let t = Tokenizer::from_json_str(&qwen4_json(&qwen4)).unwrap();
        assert_eq!(t.pre_tokenizer_kind(), PreTokenizerKind::Qwen4);
        let other = Tokenizer::from_json_str(&qwen4_json("\"\\\\s+\"")).unwrap();
        assert_eq!(other.pre_tokenizer_kind(), PreTokenizerKind::Default);
        // 기존 테스트 토크나이저(ByteLevel, Split 없음)는 Default 유지.
        assert_eq!(test_tokenizer().pre_tokenizer_kind(), PreTokenizerKind::Default);
    }

    #[test]
    fn encode_with_special_false는_특수토큰을_리터럴로_인코딩한다() {
        let t = test_tokenizer();
        let special = t.encode_with_special("<|im_end|>", true).unwrap();
        let literal = t.encode_with_special("<|im_end|>", false).unwrap();
        assert_eq!(special, t.encode("<|im_end|>").unwrap());
        assert_eq!(special.len(), 1);
        assert!(literal.len() > 1 && !literal.contains(&special[0]));
        assert_eq!(t.decode(&literal, false).unwrap(), "<|im_end|>");
    }

    #[test]
    fn qwen4_reserved_토큰은_vocab_size까지_from_file이_등록한다() {
        let dir = std::env::temp_dir().join(format!("ds_qwen4_tok_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let qwen4 = serde_json::to_string(QWEN4_SPLIT_PATTERN).unwrap();
        std::fs::write(dir.join("tokenizer.json"), qwen4_json(&qwen4)).unwrap();
        std::fs::write(dir.join("config.json"), r#"{"text_config":{"vocab_size":6}}"#).unwrap();
        let t = Tokenizer::from_file(dir.join("tokenizer.json")).unwrap();
        assert_eq!(t.encode_with_special("<|reserved_token_4|>", true).unwrap(), vec![4]);
        assert_eq!(t.encode_with_special("<|reserved_token_5|>", true).unwrap(), vec![5]);
        // 범위 밖(6)은 특수 토큰이 아니므로 리터럴 BPE로 간다(이 최소 vocab에는 글자가 없어 오류).
        assert_ne!(t.encode_with_special("<|reserved_token_6|>", true).ok(), Some(vec![6]));
        assert!(t.encode_with_special("<|reserved_token_6|>", true).is_err());
        assert_eq!(t.decode(&[4], false).unwrap(), "<|reserved_token_4|>");
        assert_eq!(t.decode(&[4], true).unwrap(), "");
        std::fs::remove_dir_all(&dir).ok();
    }

    fn encode_base64_for_test(data: &[u8]) -> String {
        const TABLE: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
        let mut out = String::new();
        for chunk in data.chunks(3) {
            let b0 = chunk[0];
            let b1 = *chunk.get(1).unwrap_or(&0);
            let b2 = *chunk.get(2).unwrap_or(&0);
            out.push(TABLE[(b0 >> 2) as usize] as char);
            out.push(TABLE[(((b0 & 0x03) << 4) | (b1 >> 4)) as usize] as char);
            if chunk.len() > 1 {
                out.push(TABLE[(((b1 & 0x0f) << 2) | (b2 >> 6)) as usize] as char);
            } else {
                out.push('=');
            }
            if chunk.len() > 2 {
                out.push(TABLE[(b2 & 0x3f) as usize] as char);
            } else {
                out.push('=');
            }
        }
        out
    }

    fn write_synthetic_tiktoken_dir(dir: &Path) {
        std::fs::create_dir_all(dir).unwrap();
        let mut lines = String::new();
        // 0..255: 단일 바이트 전부 등록
        for b in 0u8..=255u8 {
            lines.push_str(&format!("{} {}\n", encode_base64_for_test(&[b]), b));
        }
        // 256..: 멀티바이트 병합 토큰 (rank 순으로 병합 우선순위 부여)
        let extra: [&[u8]; 7] = [
            b"he",
            b"ll",
            b"hell",
            b"hello",
            "안녕".as_bytes(),
            b"  ",
            b"\n\n",
        ];
        for (offset, bytes) in extra.iter().enumerate() {
            lines.push_str(&format!(
                "{} {}\n",
                encode_base64_for_test(bytes),
                256 + offset
            ));
        }
        std::fs::write(dir.join("tiktoken.model"), lines).unwrap();

        let tok_cfg = json!({
            "tokenizer_class": "Qwen4Tokenizer",
            "eos_token": "<|im_end|>",
            "pad_token": "<|endoftext|>",
            "pretokenize_regex": QWEN4_SPLIT_PATTERN,
            "added_tokens_decoder": {
                "263": {"content": "<|endoftext|>", "special": true},
                "264": {"content": "<|im_start|>", "special": true},
                "265": {"content": "<|im_end|>", "special": true},
                "266": {"content": "<think>", "special": true},
                "267": {"content": "</think>", "special": true},
                "268": {"content": "<tool_call>", "special": true},
                "269": {"content": "<|vision_start|>", "special": true},
                "270": {"content": "<|fim_prefix|>", "special": false}
            }
        });
        std::fs::write(
            dir.join("tokenizer_config.json"),
            serde_json::to_string_pretty(&tok_cfg).unwrap(),
        )
        .unwrap();
        std::fs::write(
            dir.join("config.json"),
            r#"{"text_config":{"vocab_size":273}}"#,
        )
        .unwrap();
    }

    #[test]
    fn base64_디코더는_패딩과_오류를_정확히_처리한다() {
        assert_eq!(decode_base64("IQ==").unwrap(), b"!");
        assert_eq!(decode_base64("SGVsbG8=").unwrap(), b"Hello");
        assert_eq!(decode_base64("7JWI64WV").unwrap(), "안녕".as_bytes());
        assert!(decode_base64("").is_err());
        assert!(decode_base64("abc").is_err());
        assert!(decode_base64("a=aa").is_err());
        assert!(decode_base64("@@@@").is_err());
    }

    #[test]
    fn from_tiktoken_dir_합성_인코딩_디코딩_특수토큰_스트리밍_호환() {
        let dir = std::env::temp_dir().join(format!(
            "ds_tiktoken_synth_{}_{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        write_synthetic_tiktoken_dir(&dir);

        let tok = Tokenizer::from_tiktoken_dir(&dir).expect("from_tiktoken_dir");
        assert_eq!(tok.pre_tokenizer_kind(), PreTokenizerKind::Qwen4);
        assert_eq!(tok.eos_id(), Some(265));
        assert_eq!(tok.token_id("<|im_start|>"), Some(264));
        assert_eq!(tok.token_id("<|im_end|>"), Some(265));
        assert_eq!(tok.token_id("<think>"), Some(266));
        assert_eq!(tok.token_id("<|reserved_token_271|>"), Some(271));
        assert_eq!(tok.token_id("<|reserved_token_272|>"), Some(272));
        assert_eq!(tok.token_id("hello"), Some(259));

        // 1) 다단계 병합(he+ll->hell+o->hello) 및 다중 바이트 한국어 + 특수토큰 왕복
        let sample = "<|im_start|>user\n안녕 hello\n\n<think>ok</think><tool_call><|vision_start|><|fim_prefix|><|reserved_token_271|><|im_end|>";
        let ids = tok.encode(sample).expect("encode");
        assert_eq!(ids[0], 264);
        assert!(ids.contains(&260), "안녕 단일 병합 토큰(260)이 선택되어야 한다: {ids:?}");
        assert!(ids.contains(&259), "hello 다단계 병합 토큰(259)이 선택되어야 한다: {ids:?}");
        assert!(ids.contains(&262), "\\n\\n 병합 토큰(262)이 선택되어야 한다: {ids:?}");
        assert!(ids.contains(&266) && ids.contains(&267) && ids.contains(&268) && ids.contains(&269));
        assert!(ids.contains(&270) && ids.contains(&271));
        assert_eq!(*ids.last().unwrap(), 265);
        assert_eq!(tok.decode(&ids, false).unwrap(), sample);
        // skip_special=true: special=true는 제거, special=false(<|fim_prefix|>)는 유지
        let skipped = tok.decode(&ids, true).unwrap();
        assert_eq!(skipped, "user\n안녕 hello\n\nok<|fim_prefix|>");

        // 2) parse_special=false는 특수 토큰 문자열을 리터럴 BPE로 분해
        let lit = tok.encode_with_special("<|im_end|>", false).unwrap();
        assert!(lit.len() > 1 && !lit.contains(&265));
        assert_eq!(tok.decode(&lit, false).unwrap(), "<|im_end|>");

        // 3) 스트리밍 디코더: 한국어 멀티바이트 + 특수토큰 스킵
        let kr = "안녕하세요! Python + JSON 테스트 🙂<|im_end|>";
        let kr_ids = tok.encode(kr).unwrap();
        let mut sdec = tok.stream_decoder(true);
        let mut rebuilt = String::new();
        for id in kr_ids {
            let chunk = sdec.push_token(id).unwrap();
            assert!(!chunk.contains(char::REPLACEMENT_CHARACTER));
            rebuilt.push_str(&chunk);
        }
        rebuilt.push_str(&sdec.finish());
        assert_eq!(rebuilt, "안녕하세요! Python + JSON 테스트 🙂");

        // 4) ChatML stop_token_ids 연동
        assert_eq!(ChatTemplate::ChatML.stop_token_ids(&tok).unwrap(), vec![265, 263]);

        // 5) 파일 직접 로드(`from_tiktoken_file`)도 동일 동작
        let tok_file = Tokenizer::from_tiktoken_file(dir.join("tiktoken.model")).unwrap();
        assert_eq!(tok_file.encode(sample).unwrap(), ids);

        // 6) 잘못된 ID / 손상 파일 에러 검증
        assert!(tok.token_bytes(999_999, false).is_err());
        let bad_dir = dir.join("bad");
        std::fs::create_dir_all(&bad_dir).unwrap();
        std::fs::write(bad_dir.join("tiktoken.model"), "IQ== 0\nIQ== 0\n").unwrap();
        assert!(Tokenizer::from_tiktoken_dir(&bad_dir).is_err());

        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn from_tiktoken_dir와_from_file_실모델_0오차_일치_검증() {
        let Ok(dir) = std::env::var("QWEN4_TIKTOKEN_PARITY_DIR") else {
            return;
        };
        let dir = Path::new(&dir);
        let tok_json = Tokenizer::from_file(dir.join("tokenizer.json")).expect("tokenizer.json");
        let tok_tik = Tokenizer::from_tiktoken_dir(dir).expect("from_tiktoken_dir");

        assert_eq!(tok_tik.pre_tokenizer_kind(), PreTokenizerKind::Qwen4);
        assert_eq!(tok_tik.eos_id(), tok_json.token_id("<|im_end|>"));

        let cases: &[(&str, &str)] = &[
            ("한영혼합", "안녕하세요! RTX 3090에서 FITQ 2.0 3.75bpw 양자화 모델을 테스트합니다. Speed: 120.5 tok/s!"),
            ("파이썬코드", "def fibonacci(n: int) -> list[int]:\n    a, b = 0, 1\n    res = []\n    for _ in range(n):\n        res.append(a)\n        a, b = b, a + b\n    return res\n"),
            ("JSON구조", "{\"model\":\"qwen4-35b-a3b\",\"fitq_version\":2,\"metrics\":{\"tps\":98.4,\"vram_mib\":21500,\"ok\":true,\"items\":[\"가\",\"나\",\"다\"]}}"),
            ("연속줄바꿈공백", "첫 줄\n\n둘째 줄\n\n\n    들여쓰기   4칸\t탭\r\nCRLF\n\n끝"),
            ("특수토큰채팅", "<|im_start|>system\nYou are helpful.<|im_end|>\n<|im_start|>user\n질문<|im_end|>\n<|im_start|>assistant\n<think>\n생각 중...\n</think>\n답변입니다.<|im_end|>"),
            ("도구호출토큰", "<tool_call>\n{\"name\":\"get_weather\",\"arguments\":{\"city\":\"서울\"}}\n</tool_call><tool_response>맑음 22도</tool_response>"),
            ("비전및FIM토큰", "<|vision_start|><|image_pad|><|vision_end|><|fim_prefix|>fn main() {<|fim_suffix|>}<|fim_middle|>println!(\"hi\");"),
            ("예약토큰및숫자", "<|reserved_token_248077|> 0123456789 9876543210 don't I've we'll they're <|endoftext|>"),
            ("이모지다국어", "🚀🔥 한국어 日本語 中文 العربية café naïve résumé クラブ 加拿大 新加坡"),
            ("긴혼합문장", "Rust의 zero-cost abstraction과 CUDA sm_86 warp-level MMA(m16n8k32)는 메모리 대역폭 병목을 해소한다.\n\n1. A8 block-128 양자화\n2. 4-bit 가중치 패킹\n3. DFlash2 투기적 디코딩"),
            ("특수문자구두점", "a_b(c, d=[1,2]) -> {x: y}; # !! ?? ... --- === != <= >="),
            ("빈공백경계", "   앞공백   중간   뒤공백   "),
        ];

        for &(name, text) in cases {
            let ids_json = tok_json.encode(text).unwrap();
            let ids_tik = tok_tik.encode(text).unwrap();
            assert_eq!(ids_tik, ids_json, "encode 불일치: {name}");

            let ids_json_lit = tok_json.encode_with_special(text, false).unwrap();
            let ids_tik_lit = tok_tik.encode_with_special(text, false).unwrap();
            assert_eq!(ids_tik_lit, ids_json_lit, "encode_with_special(false) 불일치: {name}");

            assert_eq!(
                tok_tik.decode(&ids_tik, false).unwrap(),
                tok_json.decode(&ids_json, false).unwrap(),
                "decode(false) 불일치: {name}"
            );
            assert_eq!(
                tok_tik.decode(&ids_tik, true).unwrap(),
                tok_json.decode(&ids_json, true).unwrap(),
                "decode(true) 불일치: {name}"
            );
        }
    }
}
