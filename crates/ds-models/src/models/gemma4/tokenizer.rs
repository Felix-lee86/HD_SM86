//! Gemma 4 전용 `tokenizer.json` 로더·인코더·디코더(순수 Rust, `serde_json`만 사용).
//!
//! 1차 출처: HF `google/gemma-4-{31B,26B-A4B,12B,E4B,E2B}-it/raw/main/tokenizer.json`
//! (5종 모두 `model.type=BPE`, vocab 262,144, merges ~514.9k).
//!
//! Gemma 4의 SentencePiece형 전처리 파이프라인을 그대로 구현한다:
//! - normalizer: `Replace(" " → "▁")`
//! - pre_tokenizer: `Split(" ", behavior="MergedWithPrevious")` (정규화 후 공백이 없어 1조각)
//! - model: BPE (`byte_fallback=true`, `ignore_merges=false`, `fuse_unk=true`)
//! - decoder: `Sequence(Replace("▁" → " "), ByteFallback, Fuse)`
//! - added_tokens: `normalized=false`이므로 정규화 전 원문에서 최장 일치로 분리하며,
//!   `special` 플래그를 디코드 스킵에 그대로 반영한다.
//!
//! BPE는 링크드 리스트 + 최소 힙으로 O(n log n) 병합하므로 262k vocab/515k merges와
//! 긴 프롬프트에서도 O(n²) 문자열 병합을 피한다.

use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashMap, HashSet};
use std::path::Path;

use ds_core::{EngineError, Result, Utf8StreamDecoder};
use serde_json::Value;

// Gemma 4 공식 특수 토큰 ID (5종 tokenizer.json 공통, 1차 확인).
pub const GEMMA4_PAD_ID: u32 = 0;
pub const GEMMA4_EOS_ID: u32 = 1;
pub const GEMMA4_BOS_ID: u32 = 2;
pub const GEMMA4_UNK_ID: u32 = 3;
pub const GEMMA4_MASK_ID: u32 = 4;

pub const GEMMA4_TOOL_OPEN_ID: u32 = 46;
pub const GEMMA4_TOOL_CLOSE_ID: u32 = 47;
pub const GEMMA4_TOOL_CALL_OPEN_ID: u32 = 48;
pub const GEMMA4_TOOL_CALL_CLOSE_ID: u32 = 49;
pub const GEMMA4_TOOL_RESPONSE_OPEN_ID: u32 = 50;
pub const GEMMA4_TOOL_RESPONSE_CLOSE_ID: u32 = 51;
pub const GEMMA4_ESCAPE_QUOTE_ID: u32 = 52;
pub const GEMMA4_THINK_ID: u32 = 98;
pub const GEMMA4_CHANNEL_OPEN_ID: u32 = 100;
pub const GEMMA4_CHANNEL_CLOSE_ID: u32 = 101;
pub const GEMMA4_TURN_OPEN_ID: u32 = 105;
pub const GEMMA4_TURN_CLOSE_ID: u32 = 106;

pub const GEMMA4_BOI_ID: u32 = 255_999;
pub const GEMMA4_BOA_ID: u32 = 256_000;
pub const GEMMA4_IMAGE_ID: u32 = 258_880;
pub const GEMMA4_AUDIO_ID: u32 = 258_881;
pub const GEMMA4_EOI_ID: u32 = 258_882;
pub const GEMMA4_EOA_ID: u32 = 258_883;
pub const GEMMA4_VIDEO_ID: u32 = 258_884;

fn tok_err(msg: impl Into<String>) -> EngineError {
    EngineError::InvalidConfig(format!("gemma4 tokenizer: {}", msg.into()))
}

#[derive(Debug, Clone)]
struct AddedToken {
    content: String,
    id: u32,
}

/// Gemma 4 BPE 토크나이저.
#[derive(Debug, Clone)]
pub struct Gemma4Tokenizer {
    vocab: HashMap<String, u32>,
    id_to_token: Vec<Option<String>>,
    /// 최장 일치 우선 정렬(`content.len()` 내림차순).
    added_tokens: Vec<AddedToken>,
    added_start_chars: HashSet<char>,
    special_ids: HashSet<u32>,
    /// `(left_id << 32 | right_id) -> (rank, merged_id)`.
    pair_merges: HashMap<u64, (usize, u32)>,
    char_to_id: HashMap<char, u32>,
    byte_fallback: bool,
    fuse_unk: bool,
    unk_id: Option<u32>,
    /// normalizer Replace: 원문 문자열 → `▁`.
    normalizer_from: Option<String>,
    normalizer_to: String,
    /// pre_tokenizer Split 패턴(`MergedWithPrevious`).
    split_pattern: Option<String>,
    /// decoder Replace: `▁` → 공백.
    decoder_replace_from: Option<String>,
    decoder_replace_to: String,
    decoder_byte_fallback: bool,
    eos_id: Option<u32>,
    bos_id: Option<u32>,
    pad_id: Option<u32>,
}

impl Gemma4Tokenizer {
    /// `tokenizer.json` 파일에서 로드한다.
    pub fn from_file(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref();
        let text = std::fs::read_to_string(path)
            .map_err(|e| tok_err(format!("failed to read {}: {e}", path.display())))?;
        Self::from_json_str(&text)
    }

    /// HF `tokenizer.json` 문자열에서 로드한다.
    pub fn from_json_str(json: &str) -> Result<Self> {
        let root: Value =
            serde_json::from_str(json).map_err(|e| tok_err(format!("invalid JSON: {e}")))?;
        let model = root
            .get("model")
            .ok_or_else(|| tok_err("missing 'model' section"))?;
        let model_type = model
            .get("type")
            .and_then(Value::as_str)
            .ok_or_else(|| tok_err("missing model.type"))?;
        if !model_type.eq_ignore_ascii_case("BPE") {
            return Err(tok_err(format!(
                "unsupported model.type '{model_type}' (expected BPE)"
            )));
        }
        if model
            .get("ignore_merges")
            .and_then(Value::as_bool)
            .unwrap_or(false)
        {
            return Err(tok_err("model.ignore_merges=true is unsupported"));
        }

        let vocab_obj = model
            .get("vocab")
            .and_then(Value::as_object)
            .ok_or_else(|| tok_err("missing model.vocab object"))?;
        if vocab_obj.is_empty() {
            return Err(tok_err("model.vocab is empty"));
        }

        let mut vocab: HashMap<String, u32> = HashMap::with_capacity(vocab_obj.len());
        let mut id_to_token: Vec<Option<String>> = Vec::new();
        let mut seen_ids: HashSet<u32> = HashSet::with_capacity(vocab_obj.len());
        for (token, id_val) in vocab_obj {
            let id_u64 = id_val
                .as_u64()
                .ok_or_else(|| tok_err(format!("vocab['{token}'] id must be an integer")))?;
            let id = u32::try_from(id_u64)
                .map_err(|_| tok_err(format!("vocab id {id_u64} exceeds u32")))?;
            if !seen_ids.insert(id) {
                return Err(tok_err(format!("duplicate vocab id {id}")));
            }
            let idx = id as usize;
            if id_to_token.len() <= idx {
                id_to_token.resize(idx + 1, None);
            }
            id_to_token[idx] = Some(token.clone());
            vocab.insert(token.clone(), id);
        }

        let mut pair_merges: HashMap<u64, (usize, u32)> = HashMap::new();
        if let Some(merges_val) = model.get("merges") {
            let merges = merges_val
                .as_array()
                .ok_or_else(|| tok_err("model.merges must be an array"))?;
            for (rank, entry) in merges.iter().enumerate() {
                let (a, b) = parse_merge_entry(entry, rank)?;
                let left = *vocab
                    .get(a)
                    .ok_or_else(|| tok_err(format!("merge[{rank}] left '{a}' not in vocab")))?;
                let right = *vocab
                    .get(b)
                    .ok_or_else(|| tok_err(format!("merge[{rank}] right '{b}' not in vocab")))?;
                let merged_str = format!("{a}{b}");
                let merged = *vocab.get(&merged_str).ok_or_else(|| {
                    tok_err(format!(
                        "merge[{rank}] result '{merged_str}' not in vocab"
                    ))
                })?;
                let key = (u64::from(left) << 32) | u64::from(right);
                pair_merges.entry(key).or_insert((rank, merged));
            }
        }

        // normalizer: Replace(" " → "▁")
        let (normalizer_from, normalizer_to) = parse_normalizer(root.get("normalizer"))?;
        // pre_tokenizer: Split(" ", MergedWithPrevious)
        let split_pattern = parse_pre_tokenizer(root.get("pre_tokenizer"))?;
        // decoder: Sequence(Replace("▁" → " "), ByteFallback, Fuse)
        let (decoder_replace_from, decoder_replace_to, decoder_byte_fallback) =
            parse_decoder(root.get("decoder"))?;
        let byte_fallback = model
            .get("byte_fallback")
            .and_then(Value::as_bool)
            .unwrap_or(false);
        let fuse_unk = model
            .get("fuse_unk")
            .and_then(Value::as_bool)
            .unwrap_or(false);

        let mut added_tokens: Vec<AddedToken> = Vec::new();
        let mut special_ids: HashSet<u32> = HashSet::new();
        if let Some(added_val) = root.get("added_tokens") {
            let arr = added_val
                .as_array()
                .ok_or_else(|| tok_err("added_tokens must be an array"))?;
            for (i, entry) in arr.iter().enumerate() {
                let content = entry
                    .get("content")
                    .and_then(Value::as_str)
                    .ok_or_else(|| tok_err(format!("added_tokens[{i}] missing string content")))?;
                if content.is_empty() {
                    return Err(tok_err(format!("added_tokens[{i}] content is empty")));
                }
                let id_u64 = entry
                    .get("id")
                    .and_then(Value::as_u64)
                    .ok_or_else(|| tok_err(format!("added_tokens[{i}] missing integer id")))?;
                let id = u32::try_from(id_u64)
                    .map_err(|_| tok_err(format!("added token id {id_u64} exceeds u32")))?;
                let special = entry
                    .get("special")
                    .and_then(Value::as_bool)
                    .unwrap_or(true);
                for flag in ["single_word", "lstrip", "rstrip", "normalized"] {
                    if entry.get(flag).and_then(Value::as_bool).unwrap_or(false) {
                        return Err(tok_err(format!(
                            "added_tokens[{i}] '{content}' has unsupported flag {flag}=true"
                        )));
                    }
                }
                let idx = id as usize;
                if id_to_token.len() <= idx {
                    id_to_token.resize(idx + 1, None);
                }
                id_to_token[idx] = Some(content.to_string());
                // added token이 vocab 항목을 덮어쓸 수 있으므로 vocab도 정합 유지.
                vocab.insert(content.to_string(), id);
                if special {
                    special_ids.insert(id);
                }
                added_tokens.push(AddedToken {
                    content: content.to_string(),
                    id,
                });
            }
        }
        added_tokens.sort_by(|a, b| {
            b.content
                .len()
                .cmp(&a.content.len())
                .then_with(|| a.content.cmp(&b.content))
        });
        let added_start_chars: HashSet<char> = added_tokens
            .iter()
            .filter_map(|t| t.content.chars().next())
            .collect();

        // added_tokens 덮어쓰기 이후 vocab 기준으로 char_to_id 구성.
        let mut char_to_id: HashMap<char, u32> = HashMap::new();
        for (token, id) in &vocab {
            let mut chars = token.chars();
            if let Some(ch) = chars.next() {
                if chars.next().is_none() {
                    char_to_id.insert(ch, *id);
                }
            }
        }

        let unk_id = model
            .get("unk_token")
            .and_then(Value::as_str)
            .and_then(|t| vocab.get(t).copied());
        let lookup = |name: &str| {
            added_tokens
                .iter()
                .find_map(|t| (t.content == name).then_some(t.id))
                .or_else(|| vocab.get(name).copied())
        };
        let eos_id = lookup("<eos>");
        let bos_id = lookup("<bos>");
        let pad_id = lookup("<pad>");

        Ok(Self {
            vocab,
            id_to_token,
            added_tokens,
            added_start_chars,
            special_ids,
            pair_merges,
            char_to_id,
            byte_fallback,
            fuse_unk,
            unk_id,
            normalizer_from,
            normalizer_to,
            split_pattern,
            decoder_replace_from,
            decoder_replace_to,
            decoder_byte_fallback,
            eos_id,
            bos_id,
            pad_id,
        })
    }

    /// 어휘 크기(`id_to_token` 길이).
    pub fn vocab_size(&self) -> usize {
        self.id_to_token.len()
    }

    /// 토큰 문자열 → 정수 ID.
    pub fn token_id(&self, token: &str) -> Option<u32> {
        self.vocab
            .get(token)
            .copied()
            .or_else(|| self.added_tokens.iter().find_map(|t| (t.content == token).then_some(t.id)))
    }

    /// 정수 ID → 토큰 문자열(`added_tokens` 원문 덮어쓰기 반영).
    pub fn token_str(&self, id: u32) -> Option<&str> {
        self.id_to_token
            .get(id as usize)
            .and_then(|t| t.as_deref())
    }

    pub fn is_special_id(&self, id: u32) -> bool {
        self.special_ids.contains(&id)
    }

    pub fn eos_id(&self) -> Option<u32> {
        self.eos_id
    }

    pub fn bos_id(&self) -> Option<u32> {
        self.bos_id
    }

    pub fn pad_id(&self) -> Option<u32> {
        self.pad_id
    }

    /// 텍스트를 토큰 ID 열로 인코딩한다(added/special 토큰 문자열을 인식).
    pub fn encode(&self, text: &str) -> Result<Vec<u32>> {
        self.encode_with_special(text, true)
    }

    /// `parse_special=false`이면 added/special 토큰을 매칭하지 않고 전부 리터럴로 인코딩한다.
    pub fn encode_with_special(&self, text: &str, parse_special: bool) -> Result<Vec<u32>> {
        let mut out = Vec::with_capacity(text.len() / 3 + 16);
        if !parse_special || self.added_tokens.is_empty() {
            self.encode_segment(text, &mut out)?;
            return Ok(out);
        }
        let mut i = 0usize;
        let mut seg_start = 0usize;
        while i < text.len() {
            let ch = text[i..].chars().next().expect("char boundary");
            if !self.added_start_chars.contains(&ch) {
                i += ch.len_utf8();
                continue;
            }
            if let Some((content_len, id)) = self.match_added(&text[i..]) {
                if seg_start < i {
                    self.encode_segment(&text[seg_start..i], &mut out)?;
                }
                out.push(id);
                i += content_len;
                seg_start = i;
            } else {
                i += ch.len_utf8();
            }
        }
        if seg_start < text.len() {
            self.encode_segment(&text[seg_start..], &mut out)?;
        }
        Ok(out)
    }

    fn match_added(&self, rest: &str) -> Option<(usize, u32)> {
        self.added_tokens
            .iter()
            .find(|t| rest.starts_with(t.content.as_str()))
            .map(|t| (t.content.len(), t.id))
    }

    fn encode_segment(&self, segment: &str, out: &mut Vec<u32>) -> Result<()> {
        if segment.is_empty() {
            return Ok(());
        }
        let normalized: std::borrow::Cow<'_, str> = match &self.normalizer_from {
            Some(from) if !from.is_empty() && segment.contains(from.as_str()) => {
                std::borrow::Cow::Owned(segment.replace(from.as_str(), &self.normalizer_to))
            }
            _ => std::borrow::Cow::Borrowed(segment),
        };
        let pieces = self.pretokenize(&normalized);
        for piece in pieces {
            if !piece.is_empty() {
                self.bpe_piece(piece, out)?;
            }
        }
        Ok(())
    }

    fn pretokenize<'a>(&self, text: &'a str) -> Vec<&'a str> {
        let Some(pat) = self.split_pattern.as_deref() else {
            return vec![text];
        };
        if pat.is_empty() || !text.contains(pat) {
            return vec![text];
        }
        // Split(behavior="MergedWithPrevious"): 구분자를 직전 조각 끝에 붙인다.
        let mut pieces = Vec::new();
        let mut start = 0usize;
        while let Some(rel) = text[start..].find(pat) {
            let end = start + rel + pat.len();
            pieces.push(&text[start..end]);
            start = end;
        }
        if start < text.len() {
            pieces.push(&text[start..]);
        }
        pieces
    }

    fn bpe_piece(&self, piece: &str, out: &mut Vec<u32>) -> Result<()> {
        let mut run: Vec<u32> = Vec::new();
        for ch in piece.chars() {
            if let Some(&id) = self.char_to_id.get(&ch) {
                run.push(id);
            } else {
                if !run.is_empty() {
                    self.merge_and_emit(&mut run, out);
                }
                self.emit_unknown_char(ch, out)?;
            }
        }
        if !run.is_empty() {
            self.merge_and_emit(&mut run, out);
        }
        Ok(())
    }

    /// 한 run(모든 문자가 vocab 단일 문자 토큰)에 BPE 병합을 적용한다.
    fn merge_and_emit(&self, ids: &mut Vec<u32>, out: &mut Vec<u32>) {
        let n = ids.len();
        if n == 1 {
            out.push(ids[0]);
            ids.clear();
            return;
        }
        let mut sym: Vec<u32> = ids.clone();
        let mut prev: Vec<usize> = (0..n).map(|i| i.wrapping_sub(1)).collect();
        let mut next: Vec<usize> = (0..n)
            .map(|i| if i + 1 < n { i + 1 } else { usize::MAX })
            .collect();
        prev[0] = usize::MAX;
        let mut alive = vec![true; n];
        // (rank, left_node_index, left_id, right_id) 최소 힙.
        let mut heap: BinaryHeap<Reverse<(usize, usize, u32, u32)>> = BinaryHeap::new();
        let push_pair = |i: usize, sym: &[u32], next: &[usize]| -> Option<Reverse<(usize, usize, u32, u32)>> {
            let j = next[i];
            if j == usize::MAX {
                return None;
            }
            let key = (u64::from(sym[i]) << 32) | u64::from(sym[j]);
            self.pair_merges
                .get(&key)
                .map(|&(rank, _)| Reverse((rank, i, sym[i], sym[j])))
        };
        for i in 0..n.saturating_sub(1) {
            if let Some(entry) = push_pair(i, &sym, &next) {
                heap.push(entry);
            }
        }
        while let Some(Reverse((rank, left, lid, rid))) = heap.pop() {
            if !alive[left] {
                continue;
            }
            let right = next[left];
            if right == usize::MAX || !alive[right] {
                continue;
            }
            if sym[left] != lid || sym[right] != rid {
                continue;
            }
            let key = (u64::from(lid) << 32) | u64::from(rid);
            let Some(&(r, merged)) = self.pair_merges.get(&key) else {
                continue;
            };
            if r != rank {
                continue;
            }
            // left에 right를 흡수.
            sym[left] = merged;
            alive[right] = false;
            let nn = next[right];
            next[left] = nn;
            if nn != usize::MAX {
                prev[nn] = left;
            }
            let p = prev[left];
            if p != usize::MAX {
                let k = (u64::from(sym[p]) << 32) | u64::from(merged);
                if let Some(&(rank2, _)) = self.pair_merges.get(&k) {
                    heap.push(Reverse((rank2, p, sym[p], merged)));
                }
            }
            if nn != usize::MAX {
                let k = (u64::from(merged) << 32) | u64::from(sym[nn]);
                if let Some(&(rank2, _)) = self.pair_merges.get(&k) {
                    heap.push(Reverse((rank2, left, merged, sym[nn])));
                }
            }
        }
        let mut cur = 0usize;
        while cur != usize::MAX {
            if alive[cur] {
                out.push(sym[cur]);
            }
            cur = next[cur];
        }
        ids.clear();
    }

    fn emit_unknown_char(&self, ch: char, out: &mut Vec<u32>) -> Result<()> {
        if self.byte_fallback {
            let mut buf = [0u8; 4];
            let bytes = ch.encode_utf8(&mut buf).as_bytes();
            for &b in bytes {
                let token = format!("<0x{b:02X}>");
                if let Some(&id) = self.vocab.get(&token) {
                    out.push(id);
                } else {
                    self.emit_unk(out)?;
                }
            }
            Ok(())
        } else if let Some(unk) = self.unk_id {
            self.push_unk(unk, out);
            Ok(())
        } else {
            Err(tok_err(format!(
                "character '{ch}' not in vocab and byte_fallback=false"
            )))
        }
    }

    fn emit_unk(&self, out: &mut Vec<u32>) -> Result<()> {
        let unk = self
            .unk_id
            .ok_or_else(|| tok_err("unknown token requested but model.unk_token is missing"))?;
        self.push_unk(unk, out);
        Ok(())
    }

    fn push_unk(&self, unk: u32, out: &mut Vec<u32>) {
        if !self.fuse_unk || out.last().copied() != Some(unk) {
            out.push(unk);
        }
    }

    /// 단일 토큰 ID를 원시 바이트열로 변환한다(특수 토큰 스킵 시 `None`).
    pub fn token_bytes(&self, id: u32, skip_special_tokens: bool) -> Result<Option<Vec<u8>>> {
        let idx = id as usize;
        let Some(content) = self.id_to_token.get(idx).and_then(|t| t.as_deref()) else {
            return Err(tok_err(format!("unknown token id {id}")));
        };
        if skip_special_tokens && self.special_ids.contains(&id) {
            return Ok(None);
        }
        // decoder: Replace → ByteFallback → Fuse
        let replaced: std::borrow::Cow<'_, str> = match &self.decoder_replace_from {
            Some(from) if !from.is_empty() && content.contains(from.as_str()) => {
                std::borrow::Cow::Owned(content.replace(from.as_str(), &self.decoder_replace_to))
            }
            _ => std::borrow::Cow::Borrowed(content),
        };
        if self.decoder_byte_fallback {
            if let Some(byte) = parse_byte_token(&replaced) {
                return Ok(Some(vec![byte]));
            }
        }
        Ok(Some(replaced.as_bytes().to_vec()))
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

    /// 완성된 UTF-8 코드포인트만 방출하는 증분 스트리밍 디코더.
    pub fn stream_decoder(&self, skip_special_tokens: bool) -> Gemma4StreamDecoder<'_> {
        Gemma4StreamDecoder {
            tokenizer: self,
            utf8: Utf8StreamDecoder::new(),
            skip_special_tokens,
        }
    }

    /// added token(특수/구조 토큰) 목록(내부 API용; `id`, `content`, `special`).
    pub fn added_token_ids(&self) -> Vec<u32> {
        self.added_tokens.iter().map(|t| t.id).collect()
    }
}

/// [`Gemma4Tokenizer`]용 증분 스트리밍 디코더(바이트 경계 분절 안전).
#[derive(Debug)]
pub struct Gemma4StreamDecoder<'a> {
    tokenizer: &'a Gemma4Tokenizer,
    utf8: Utf8StreamDecoder,
    skip_special_tokens: bool,
}

impl<'a> Gemma4StreamDecoder<'a> {
    /// 토큰 1개를 추가하고 새로 완성된 UTF-8 문자열 조각을 반환한다.
    pub fn push_token(&mut self, id: u32) -> Result<String> {
        match self.tokenizer.token_bytes(id, self.skip_special_tokens)? {
            Some(bytes) => Ok(self.utf8.push(&bytes)),
            None => Ok(String::new()),
        }
    }

    /// 미완성 바이트가 남아 있으면 lossy로 정리해 방출한다.
    pub fn finish(&mut self) -> String {
        self.utf8.finish()
    }

    /// 버퍼에 남은 미완성 바이트 수.
    pub fn pending_len(&self) -> usize {
        self.utf8.pending_len()
    }
}

fn parse_merge_entry(entry: &Value, rank: usize) -> Result<(&str, &str)> {
    if let Some(arr) = entry.as_array() {
        if arr.len() != 2 {
            return Err(tok_err(format!("merge[{rank}] must have 2 elements")));
        }
        let a = arr[0]
            .as_str()
            .ok_or_else(|| tok_err(format!("merge[{rank}][0] must be a string")))?;
        let b = arr[1]
            .as_str()
            .ok_or_else(|| tok_err(format!("merge[{rank}][1] must be a string")))?;
        return Ok((a, b));
    }
    if let Some(s) = entry.as_str() {
        let (a, b) = s
            .split_once(' ')
            .ok_or_else(|| tok_err(format!("merge[{rank}] must contain a space")))?;
        if a.is_empty() || b.is_empty() {
            return Err(tok_err(format!("merge[{rank}] has empty side")));
        }
        return Ok((a, b));
    }
    Err(tok_err(format!(
        "merge[{rank}] must be [left, right] or \"left right\""
    )))
}

fn extract_literal_pattern(v: Option<&Value>, ctx: &str) -> Result<String> {
    let pat = v.ok_or_else(|| tok_err(format!("{ctx} missing pattern")))?;
    let obj = pat
        .as_object()
        .ok_or_else(|| tok_err(format!("{ctx} pattern must be an object")))?;
    if let Some(s) = obj.get("String").and_then(Value::as_str) {
        return Ok(s.to_string());
    }
    if obj.contains_key("Regex") {
        return Err(tok_err(format!(
            "{ctx} Regex pattern is unsupported (Gemma 4 uses String patterns)"
        )));
    }
    Err(tok_err(format!(
        "{ctx} pattern must be {{\"String\": ...}}"
    )))
}

fn parse_normalizer(v: Option<&Value>) -> Result<(Option<String>, String)> {
    let Some(val) = v else {
        return Ok((None, String::new()));
    };
    if val.is_null() {
        return Ok((None, String::new()));
    }
    let ty = val
        .get("type")
        .and_then(Value::as_str)
        .ok_or_else(|| tok_err("normalizer missing type"))?;
    if ty != "Replace" {
        return Err(tok_err(format!(
            "unsupported normalizer type '{ty}' (expected Replace)"
        )));
    }
    let pattern = extract_literal_pattern(val.get("pattern"), "normalizer")?;
    if pattern.is_empty() {
        return Err(tok_err("normalizer pattern must not be empty"));
    }
    let content = val
        .get("content")
        .and_then(Value::as_str)
        .ok_or_else(|| tok_err("normalizer Replace missing string content"))?
        .to_string();
    Ok((Some(pattern), content))
}

fn parse_pre_tokenizer(v: Option<&Value>) -> Result<Option<String>> {
    let Some(val) = v else {
        return Ok(None);
    };
    if val.is_null() {
        return Ok(None);
    }
    let ty = val
        .get("type")
        .and_then(Value::as_str)
        .ok_or_else(|| tok_err("pre_tokenizer missing type"))?;
    if ty != "Split" {
        return Err(tok_err(format!(
            "unsupported pre_tokenizer type '{ty}' (expected Split)"
        )));
    }
    let behavior = val
        .get("behavior")
        .and_then(Value::as_str)
        .unwrap_or("Removed");
    if behavior != "MergedWithPrevious" {
        return Err(tok_err(format!(
            "unsupported pre_tokenizer Split behavior '{behavior}'"
        )));
    }
    if val.get("invert").and_then(Value::as_bool).unwrap_or(false) {
        return Err(tok_err("pre_tokenizer Split invert=true is unsupported"));
    }
    let pattern = extract_literal_pattern(val.get("pattern"), "pre_tokenizer")?;
    Ok(Some(pattern))
}

fn parse_decoder(v: Option<&Value>) -> Result<(Option<String>, String, bool)> {
    let Some(val) = v else {
        return Ok((None, String::new(), false));
    };
    if val.is_null() {
        return Ok((None, String::new(), false));
    }
    let mut replace_from = None;
    let mut replace_to = String::new();
    let mut byte_fallback = false;
    let mut handle = |d: &Value| -> Result<()> {
        let ty = d
            .get("type")
            .and_then(Value::as_str)
            .ok_or_else(|| tok_err("decoder entry missing type"))?;
        match ty {
            "Replace" => {
                let pattern = extract_literal_pattern(d.get("pattern"), "decoder")?;
                if pattern.is_empty() {
                    return Err(tok_err("decoder Replace pattern must not be empty"));
                }
                let content = d
                    .get("content")
                    .and_then(Value::as_str)
                    .ok_or_else(|| tok_err("decoder Replace missing string content"))?
                    .to_string();
                if replace_from.is_some() {
                    return Err(tok_err("multiple decoder Replace entries are unsupported"));
                }
                replace_from = Some(pattern);
                replace_to = content;
            }
            "ByteFallback" => byte_fallback = true,
            "Fuse" => {}
            other => {
                return Err(tok_err(format!("unsupported decoder type '{other}'")));
            }
        }
        Ok(())
    };
    let ty = val
        .get("type")
        .and_then(Value::as_str)
        .ok_or_else(|| tok_err("decoder missing type"))?;
    if ty == "Sequence" {
        let arr = val
            .get("decoders")
            .and_then(Value::as_array)
            .ok_or_else(|| tok_err("decoder Sequence missing decoders array"))?;
        for d in arr {
            handle(d)?;
        }
    } else {
        handle(val)?;
    }
    Ok((replace_from, replace_to, byte_fallback))
}

fn hex_val(b: u8) -> Option<u8> {
    match b {
        b'0'..=b'9' => Some(b - b'0'),
        b'a'..=b'f' => Some(b - b'a' + 10),
        b'A'..=b'F' => Some(b - b'A' + 10),
        _ => None,
    }
}

/// `<0xXX>` 바이트 폴백 토큰 문자열이면 해당 바이트를 돌려준다.
fn parse_byte_token(s: &str) -> Option<u8> {
    let b = s.as_bytes();
    if b.len() != 6 || b[0] != b'<' || b[1] != b'0' || b[2] != b'x' || b[5] != b'>' {
        return None;
    }
    let hi = hex_val(b[3])?;
    let lo = hex_val(b[4])?;
    Some((hi << 4) | lo)
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use serde_json::json;

    /// 소형 합성 Gemma 4형 tokenizer.json 생성기(원본 tokenizer.json 커밋 금지).
    pub(crate) fn synthetic_tokenizer_json() -> String {
        let mut vocab = serde_json::Map::new();
        let mut add = |tok: &str, id: u32| {
            vocab.insert(tok.to_string(), json!(id));
        };
        // 공식과 동일한 id 배열의 핵심 특수 토큰.
        add("<pad>", 0);
        add("<eos>", 1);
        add("<bos>", 2);
        add("<unk>", 3);
        add("<mask>", 4);
        add("<|turn>", 5);
        add("<turn|>", 6);
        add("<|think|>", 7);
        add("<|channel>", 8);
        add("<channel|>", 9);
        add("<|tool>", 10);
        add("<tool|>", 11);
        add("<|tool_call>", 12);
        add("<tool_call|>", 13);
        add("<|tool_response>", 14);
        add("<tool_response|>", 15);
        add("<|\"|>", 16);
        add("<|image|>", 17);
        add("<|audio|>", 18);
        add("<|video|>", 19);
        let mut next_id = 20u32;
        add("▁", next_id);
        next_id += 1;
        for ch in [
            'H', 'e', 'l', 'o', 'w', 'r', 'd', 'a', 'b', 'c', 'u', 's', 'D',
        ] {
            add(&ch.to_string(), next_id);
            next_id += 1;
        }
        // BPE 병합 결과 토큰들.
        for tok in [
            "▁H", "He", "Hel", "Hell", "Hello", "▁He", "▁Hel", "▁Hell", "▁Hello", "▁a", "ab",
        ] {
            add(tok, next_id);
            next_id += 1;
        }
        // ByteFallback 토큰 256종(100..=355).
        let byte_base = 100u32;
        for b in 0u32..256 {
            add(&format!("<0x{b:02X}>"), byte_base + b);
        }
        let merges = json!([
            ["H", "e"],
            ["He", "l"],
            ["Hel", "l"],
            ["Hell", "o"],
            ["▁", "Hello"],
            ["▁", "H"],
            ["▁H", "e"],
            ["▁He", "l"],
            ["▁Hel", "l"],
            ["▁Hell", "o"],
            ["▁", "a"],
            ["a", "b"]
        ]);
        let added = json!([
            {"id":0,"content":"<pad>","single_word":false,"lstrip":false,"rstrip":false,"normalized":false,"special":true},
            {"id":1,"content":"<eos>","single_word":false,"lstrip":false,"rstrip":false,"normalized":false,"special":true},
            {"id":2,"content":"<bos>","single_word":false,"lstrip":false,"rstrip":false,"normalized":false,"special":true},
            {"id":3,"content":"<unk>","single_word":false,"lstrip":false,"rstrip":false,"normalized":false,"special":true},
            {"id":5,"content":"<|turn>","single_word":false,"lstrip":false,"rstrip":false,"normalized":false,"special":true},
            {"id":6,"content":"<turn|>","single_word":false,"lstrip":false,"rstrip":false,"normalized":false,"special":true},
            {"id":7,"content":"<|think|>","single_word":false,"lstrip":false,"rstrip":false,"normalized":false,"special":true},
            {"id":17,"content":"<|image|>","single_word":false,"lstrip":false,"rstrip":false,"normalized":false,"special":true}
        ]);
        let root = json!({
            "version": "1.0",
            "added_tokens": added,
            "normalizer": {"type":"Replace","pattern":{"String":" "},"content":"▁"},
            "pre_tokenizer": {"type":"Split","pattern":{"String":" "},"behavior":"MergedWithPrevious","invert":false},
            "post_processor": {"type":"TemplateProcessing","single":[{"Sequence":{"id":"A","type_id":0}}],"pair":[],"special_tokens":{}},
            "decoder": {"type":"Sequence","decoders":[
                {"type":"Replace","pattern":{"String":"▁"},"content":" "},
                {"type":"ByteFallback"},
                {"type":"Fuse"}
            ]},
            "model": {
                "type":"BPE",
                "dropout": null,
                "unk_token": "<unk>",
                "continuing_subword_prefix": null,
                "end_of_word_suffix": null,
                "fuse_unk": true,
                "byte_fallback": true,
                "ignore_merges": false,
                "vocab": vocab,
                "merges": merges
            }
        });
        let _ = next_id;
        root.to_string()
    }

    fn tok() -> Gemma4Tokenizer {
        Gemma4Tokenizer::from_json_str(&synthetic_tokenizer_json()).expect("synthetic tokenizer")
    }

    #[test]
    fn merges_and_normalizer_pipeline() {
        let t = tok();
        // " Hello" → "▁Hello" 1토큰(병합 체인).
        let ids = t.encode(" Hello").unwrap();
        assert_eq!(ids, vec![t.token_id("▁Hello").unwrap()]);
        assert_eq!(t.decode(&ids, false).unwrap(), " Hello");
        // "Hello" → "Hello"
        let ids = t.encode("Hello").unwrap();
        assert_eq!(ids, vec![t.token_id("Hello").unwrap()]);
        assert_eq!(t.decode(&ids, false).unwrap(), "Hello");
        // "Hello world": 공백 정규화 ▁는 남고 병합 결과가 연속 공백을 보존.
        let ids = t.encode("Hello world").unwrap();
        assert_eq!(t.decode(&ids, false).unwrap(), "Hello world");
        // "ab" 병합.
        let ids = t.encode("ab").unwrap();
        assert_eq!(ids, vec![t.token_id("ab").unwrap()]);
    }

    #[test]
    fn roundtrip_korean_english_code_spaces_emoji() {
        let t = tok();
        let samples = [
            "Hello world",
            "안녕하세요 세계!",
            "def f(x):\n    return x + 1\n",
            "연속   공백\t탭\n\n개행",
            "  leading and trailing  ",
            "이모지 😀🚀👍",
            "mixed 한글 abc 😀\n  끝 ",
            "",
        ];
        for s in samples {
            let ids = t.encode(s).unwrap();
            let dec = t.decode(&ids, false).unwrap();
            assert_eq!(dec, s, "roundtrip failed for {s:?} (ids={ids:?})");
        }
    }

    #[test]
    fn byte_fallback_multibyte_and_streaming_decoder() {
        let t = tok();
        // 합성 vocab에 한글/이모지 단일 토큰이 없으므로 전부 ByteFallback.
        let ids = t.encode("한글😀").unwrap();
        assert!(ids.len() >= 3 + 3 + 4);
        assert!(ids.iter().all(|&id| (100..356).contains(&id)));
        assert_eq!(t.decode(&ids, false).unwrap(), "한글😀");

        // 토큰 1개씩 공급: 미완성 UTF-8 바이트는 버퍼링, 완성분만 방출.
        let mut stream = t.stream_decoder(false);
        let mut out = String::new();
        let mut emitted_per_token = Vec::new();
        for &id in &ids {
            let piece = stream.push_token(id).unwrap();
            assert!(!piece.contains('\u{FFFD}'));
            emitted_per_token.push(piece.clone());
            out.push_str(&piece);
        }
        assert_eq!(out, "한글😀");
        assert_eq!(stream.finish(), "");
        assert_eq!(stream.pending_len(), 0);
        // '한'은 3바이트 토큰: 마지막 바이트 전까지 방출 0이어야 한다.
        let han = t.encode("한").unwrap();
        assert_eq!(han.len(), 3);
        let mut s2 = t.stream_decoder(false);
        assert_eq!(s2.push_token(han[0]).unwrap(), "");
        assert_eq!(s2.push_token(han[1]).unwrap(), "");
        assert_eq!(s2.push_token(han[2]).unwrap(), "한");
        assert_eq!(s2.finish(), "");
    }

    #[test]
    fn special_tokens_split_and_skip() {
        let t = tok();
        let ids = t.encode("a<|turn>u<turn|>b").unwrap();
        let turn_id = t.token_id("<|turn>").unwrap();
        let turn_close_id = t.token_id("<turn|>").unwrap();
        assert_eq!(ids[0], t.token_id("a").unwrap());
        assert_eq!(ids[1], turn_id);
        assert!(ids.contains(&turn_close_id));
        assert_eq!(ids[ids.len() - 1], t.token_id("b").unwrap());
        // skip_special_tokens=true → 특수 토큰 문자열 제거.
        assert_eq!(t.decode(&ids, true).unwrap(), "aub");
        assert_eq!(t.decode(&ids, false).unwrap(), "a<|turn>u<turn|>b");

        // parse_special=false → 리터럴로 인코딩(ByteFallback)되고 그대로 복원.
        let lit = t.encode_with_special("<|turn>", false).unwrap();
        assert!(!lit.contains(&turn_id));
        assert_eq!(t.decode(&lit, false).unwrap(), "<|turn>");
        // special id 조회/속성.
        assert!(t.is_special_id(turn_id));
        assert_eq!(t.eos_id(), Some(1));
        assert_eq!(t.bos_id(), Some(2));
        assert_eq!(t.pad_id(), Some(0));
        assert_eq!(t.token_id("<|image|>"), Some(17));
        assert_eq!(t.token_str(17), Some("<|image|>"));
        assert!(t.token_bytes(9999, false).is_err());
    }
}
