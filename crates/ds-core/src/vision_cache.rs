//! 비전 임베딩 캐시 키·Host RAM LRU 캐시·이미지 위치 키 바인딩 유틸리티.
//!
//! 외부 크레이트 없이 순수 Rust SHA-256(FIPS 180-4)을 내장한다.
//! 캐시 키는 실제 ViT 입력인 `(model_id, width, height, rgb)`의 해시이므로
//! 원본 PNG 바이트나 ChatImage.raw와 무관하게 리모자익·줌 크롭·해상도 변경을 구분한다.

use std::collections::{HashMap, VecDeque};
use std::ops::{Deref, DerefMut};
use std::sync::Arc;

const SHA256_K: [u32; 64] = [
    0x428a2f98,0x71374491,0xb5c0fbcf,0xe9b5dba5,0x3956c25b,0x59f111f1,0x923f82a4,0xab1c5ed5,
    0xd807aa98,0x12835b01,0x243185be,0x550c7dc3,0x72be5d74,0x80deb1fe,0x9bdc06a7,0xc19bf174,
    0xe49b69c1,0xefbe4786,0x0fc19dc6,0x240ca1cc,0x2de92c6f,0x4a7484aa,0x5cb0a9dc,0x76f988da,
    0x983e5152,0xa831c66d,0xb00327c8,0xbf597fc7,0xc6e00bf3,0xd5a79147,0x06ca6351,0x14292967,
    0x27b70a85,0x2e1b2138,0x4d2c6dfc,0x53380d13,0x650a7354,0x766a0abb,0x81c2c92e,0x92722c85,
    0xa2bfe8a1,0xa81a664b,0xc24b8b70,0xc76c51a3,0xd192e819,0xd6990624,0xf40e3585,0x106aa070,
    0x19a4c116,0x1e376c08,0x2748774c,0x34b0bcb5,0x391c0cb3,0x4ed8aa4a,0x5b9cca4f,0x682e6ff3,
    0x748f82ee,0x78a5636f,0x84c87814,0x8cc70208,0x90befffa,0xa4506ceb,0xbef9a3f7,0xc67178f2,
];

/// 순수 Rust SHA-256(FIPS 180-4).
pub fn sha256(data: &[u8]) -> [u8; 32] {
    let mut h: [u32; 8] = [
        0x6a09e667,0xbb67ae85,0x3c6ef372,0xa54ff53a,
        0x510e527f,0x9b05688c,0x1f83d9ab,0x5be0cd19,
    ];
    let bit_len = (data.len() as u64) * 8;
    let mut msg = data.to_vec();
    msg.push(0x80);
    while msg.len() % 64 != 56 { msg.push(0); }
    msg.extend_from_slice(&bit_len.to_be_bytes());
    for chunk in msg.chunks_exact(64) {
        let mut w = [0u32; 64];
        for i in 0..16 {
            w[i] = u32::from_be_bytes([chunk[i*4], chunk[i*4+1], chunk[i*4+2], chunk[i*4+3]]);
        }
        for i in 16..64 {
            let s0 = w[i-15].rotate_right(7) ^ w[i-15].rotate_right(18) ^ (w[i-15] >> 3);
            let s1 = w[i-2].rotate_right(17) ^ w[i-2].rotate_right(19) ^ (w[i-2] >> 10);
            w[i] = w[i-16].wrapping_add(s0).wrapping_add(w[i-7]).wrapping_add(s1);
        }
        let (mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut hh) =
            (h[0], h[1], h[2], h[3], h[4], h[5], h[6], h[7]);
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let t1 = hh.wrapping_add(s1).wrapping_add(ch).wrapping_add(SHA256_K[i]).wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let t2 = s0.wrapping_add(maj);
            hh = g; g = f; f = e; e = d.wrapping_add(t1);
            d = c; c = b; b = a; a = t1.wrapping_add(t2);
        }
        h[0] = h[0].wrapping_add(a); h[1] = h[1].wrapping_add(b);
        h[2] = h[2].wrapping_add(c); h[3] = h[3].wrapping_add(d);
        h[4] = h[4].wrapping_add(e); h[5] = h[5].wrapping_add(f);
        h[6] = h[6].wrapping_add(g); h[7] = h[7].wrapping_add(hh);
    }
    let mut out = [0u8; 32];
    for (i, word) in h.iter().enumerate() {
        out[i*4..i*4+4].copy_from_slice(&word.to_be_bytes());
    }
    out
}

/// 모델 식별자. 임베딩 캐시 키에 포함해 모델 간 충돌을 막는다.
pub const VISION_MODEL_MUSE: u32 = 1;
pub const VISION_MODEL_QWEN4: u32 = 2;
pub const VISION_MODEL_HY41: u32 = 3;
pub const VISION_MODEL_GEMMA4: u32 = 4;

/// 전처리 출력 기반 임베딩 키: `(model_id, width, height, rgb)`.
pub fn image_embed_key(model_id: u32, width: usize, height: usize, rgb: &[u8]) -> [u8; 32] {
    let mut buf = Vec::with_capacity(24 + rgb.len());
    buf.extend_from_slice(&model_id.to_le_bytes());
    buf.extend_from_slice(&(width as u64).to_le_bytes());
    buf.extend_from_slice(&(height as u64).to_le_bytes());
    buf.extend_from_slice(&(rgb.len() as u64).to_le_bytes());
    // SHA-256는 내부에서 패딩 사본을 만들므로 rgb까지 이어붙인 버퍼 해시로 동등성을 유지한다.
    buf.extend_from_slice(rgb);
    sha256(&buf)
}

/// 프롬프트 내 이미지 1장의 위치·키 바인딩.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ImageSpanKey {
    pub start: usize,
    pub len: usize,
    pub key: [u8; 32],
}

/// 토큰 LCP `lcp`를 이미지 위치별 키가 어긋나는 첫 지점 이전으로 안전하게 clamp한다.
/// `stored`/`current`의 `start`는 같은 기준(절대 위치 또는 같은 청크 기준 상대 위치)이어야 한다.
pub fn clamp_lcp_for_images(lcp: usize, stored: &[ImageSpanKey], current: &[ImageSpanKey]) -> usize {
    let mut safe = lcp;
    // prefix 경계가 이미지 그룹 내부를 가르면 그룹 시작까지만 재사용한다.
    //(양방향 어텐션 그룹의 앞 토큰은 뒤 이미지 토큰 KV에 의존하므로 부분 재사용 금지)
    for span in stored.iter().chain(current.iter()) {
        let end = span.start.saturating_add(span.len.max(1));
        if span.start < safe && safe < end {
            safe = span.start;
        }
    }
    // prefix 안에 걸치는 모든 이미지 스팬은 stored/current 양쪽에 같은 키·길이로 존재해야 한다.
    for span in stored.iter().chain(current.iter()) {
        if span.start >= safe { continue; }
        let s = stored.iter().find(|s| s.start == span.start);
        let c = current.iter().find(|s| s.start == span.start);
        match (s, c) {
            (Some(a), Some(b)) if a.key == b.key && a.len == b.len => {}
            _ => safe = safe.min(span.start),
        }
    }
    safe
}

/// 캐시에 저장되는 비전 인코더 출력.
#[derive(Debug, Clone)]
pub struct ImageEmbedding {
    /// Qwen4 그리드 높이(토큰 행). Muse는 0.
    pub lh: usize,
    /// Qwen4 그리드 폭(토큰 열). Muse는 0.
    pub lw: usize,
    /// FP32 임베딩 데이터.
    pub data: Vec<f32>,
}

impl ImageEmbedding {
    pub fn new(data: Vec<f32>) -> Self { Self { lh: 0, lw: 0, data } }
    pub fn with_grid(lh: usize, lw: usize, data: Vec<f32>) -> Self { Self { lh, lw, data } }
    fn bytes(&self) -> usize { self.data.len() * 4 + std::mem::size_of::<Self>() + 64 }
}

struct CacheEntry {
    value: Arc<ImageEmbedding>,
    bytes: usize,
}

/// Host RAM 단일 계층 바이트 예산 LRU 캐시(디스크 덤프 없음).
/// `budget_bytes == 0`이면 완전히 비활성화된다.
#[derive(Debug)]
pub struct ImageEmbedCache {
    entries: HashMap<[u8; 32], CacheEntry>,
    order: VecDeque<[u8; 32]>,
    budget_bytes: usize,
    current_bytes: usize,
    pins: HashMap<[u8; 32], usize>,
}

impl std::fmt::Debug for CacheEntry {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CacheEntry").field("bytes", &self.bytes).finish()
    }
}

impl ImageEmbedCache {
    pub fn new(budget_bytes: usize) -> Self {
        Self {
            entries: HashMap::new(),
            order: VecDeque::new(),
            budget_bytes,
            current_bytes: 0,
            pins: HashMap::new(),
        }
    }

    /// `DS_VISION_CACHE_MB`(기본 1024 MiB, `0`이면 비활성)로부터 생성.
    pub fn from_env() -> Self {
        let mb = std::env::var("DS_VISION_CACHE_MB")
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok())
            .unwrap_or(1024);
        Self::new(mb.saturating_mul(1024 * 1024))
    }

    pub fn enabled(&self) -> bool { self.budget_bytes > 0 }
    pub fn budget_bytes(&self) -> usize { self.budget_bytes }
    pub fn len(&self) -> usize { self.entries.len() }
    pub fn is_empty(&self) -> bool { self.entries.is_empty() }
    pub fn bytes_used(&self) -> usize { self.current_bytes }

    pub fn get(&mut self, key: &[u8; 32]) -> Option<Arc<ImageEmbedding>> {
        let value = self.entries.get(key)?.value.clone();
        self.touch(key);
        Some(value)
    }

    pub fn put(&mut self, key: [u8; 32], value: Arc<ImageEmbedding>) {
        if !self.enabled() { return; }
        let bytes = value.bytes();
        if bytes > self.budget_bytes { return; }
        if let Some(old) = self.entries.remove(&key) {
            self.current_bytes = self.current_bytes.saturating_sub(old.bytes);
            if let Some(pos) = self.order.iter().position(|k| k == &key) {
                self.order.remove(pos);
            }
        }
        self.entries.insert(key, CacheEntry { value, bytes });
        self.current_bytes += bytes;
        self.order.push_back(key);
        self.evict();
    }

    /// 진행 중 요청 동안 키를 축출로부터 보호하는 RAII 가드. Drop 시 자동 unpin(누수 0).
    pub fn pin_guard(&mut self, key: &[u8; 32]) -> PinGuard<'_> {
        *self.pins.entry(*key).or_insert(0) += 1;
        PinGuard { cache: self, key: *key }
    }

    fn unpin(&mut self, key: &[u8; 32]) {
        if let Some(c) = self.pins.get_mut(key) {
            *c = c.saturating_sub(1);
            if *c == 0 { self.pins.remove(key); }
        }
    }

    fn touch(&mut self, key: &[u8; 32]) {
        if let Some(pos) = self.order.iter().position(|k| k == key) {
            self.order.remove(pos);
        }
        self.order.push_back(*key);
    }

    fn evict(&mut self) {
        while self.current_bytes > self.budget_bytes {
            let Some(pos) = self.order.iter().position(|k| !self.pins.contains_key(k)) else { break; };
            let Some(victim) = self.order.remove(pos) else { break; };
            if let Some(entry) = self.entries.remove(&victim) {
                self.current_bytes = self.current_bytes.saturating_sub(entry.bytes);
            }
        }
    }
}

/// RAII 핀 가드. 캐시 연산은 Deref/DerefMut로 그대로 사용한다.
pub struct PinGuard<'a> {
    cache: &'a mut ImageEmbedCache,
    key: [u8; 32],
}

impl Deref for PinGuard<'_> {
    type Target = ImageEmbedCache;
    fn deref(&self) -> &ImageEmbedCache { self.cache }
}
impl DerefMut for PinGuard<'_> {
    fn deref_mut(&mut self) -> &mut ImageEmbedCache { self.cache }
}
impl Drop for PinGuard<'_> {
    fn drop(&mut self) { self.cache.unpin(&self.key); }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn hex(bytes: &[u8]) -> String {
        bytes.iter().map(|b| format!("{b:02x}")).collect()
    }

    #[test]
    fn sha256_fips_180_4_vectors() {
        assert_eq!(hex(&sha256(b"")), "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855");
        assert_eq!(hex(&sha256(b"abc")), "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");
        assert_eq!(hex(&sha256(b"abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq")),
            "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1");
    }

    #[test]
    fn key_uses_preprocessed_pixels_not_raw_bytes_and_distinguishes_models() {
        let rgb = vec![1u8, 2, 3, 4, 5, 6];
        let k1 = image_embed_key(VISION_MODEL_MUSE, 2, 1, &rgb);
        let k2 = image_embed_key(VISION_MODEL_QWEN4, 2, 1, &rgb);
        assert_ne!(k1, k2);
        let mut rgb2 = rgb.clone(); rgb2[0] = 9;
        assert_ne!(k1, image_embed_key(VISION_MODEL_MUSE, 2, 1, &rgb2));
        assert_ne!(k1, image_embed_key(VISION_MODEL_MUSE, 1, 2, &rgb));
    }

    #[test]
    fn cache_disabled_when_budget_zero() {
        let mut c = ImageEmbedCache::new(0);
        assert!(!c.enabled());
        c.put([1u8; 32], Arc::new(ImageEmbedding::new(vec![1.0, 2.0])));
        assert!(c.get(&[1u8; 32]).is_none());
        assert_eq!(c.len(), 0);
    }

    #[test]
    fn cache_lru_evicts_oldest_and_respects_budget() {
        let emb = Arc::new(ImageEmbedding::new(vec![0.0; 1024])); // ~4KB
        let one = ImageEmbedding::new(vec![0.0; 1024]).bytes();
        let mut c = ImageEmbedCache::new(one * 2);
        c.put([1u8; 32], emb.clone());
        c.put([2u8; 32], emb.clone());
        assert!(c.get(&[1u8; 32]).is_some()); // 1 MRU
        c.put([3u8; 32], emb.clone());
        assert_eq!(c.len(), 2);
        assert!(c.get(&[2u8; 32]).is_none(), "LRU 2축출");
        assert!(c.get(&[1u8; 32]).is_some());
    }

    #[test]
    fn pin_guard_prevents_eviction_and_never_leaks() {
        let emb = Arc::new(ImageEmbedding::new(vec![0.0; 1024]));
        let one = ImageEmbedding::new(vec![0.0; 1024]).bytes();
        let mut c = ImageEmbedCache::new(one);
        c.put([1u8; 32], emb.clone());
        {
            let mut g = c.pin_guard(&[1u8; 32]);
            g.put([2u8; 32], emb.clone());
            // 1은 핀되어 있고 2가 들어와 자체는 예산 초과지만 핀 항목은 축출 안 됨
            g.put([3u8; 32], emb.clone());
            assert!(g.get(&[1u8; 32]).is_some());
        }
        // 가드 해제 후에는 일반 축출이 가능해야 한다
        c.put([4u8; 32], emb.clone());
        assert!(c.bytes_used() <= c.budget_bytes());
    }

    #[test]
    fn lcp_clamps_before_first_mismatched_image_but_allows_appended_image() {
        let a = image_embed_key(VISION_MODEL_MUSE, 2, 2, &[1,2,3,4]);
        let b = image_embed_key(VISION_MODEL_MUSE, 2, 2, &[9,9,9,9]);
        let stored = vec![ImageSpanKey { start: 10, len: 4, key: a }];
        let same_prefix_more = vec![
            ImageSpanKey { start: 10, len: 4, key: a },
            ImageSpanKey { start: 30, len: 4, key: b },
        ];
        assert_eq!(clamp_lcp_for_images(25, &stored, &same_prefix_more), 25, "[A]->[A,B] 앞부분 안전 재사용");
        let replaced = vec![ImageSpanKey { start: 10, len: 4, key: b }];
        assert_eq!(clamp_lcp_for_images(25, &stored, &replaced), 10, "A->B는 이미지 직전까지만");
        // A->B->A: 직전 B와 현재 A의 키가 다르면 lcp를 이미지 시작까지 되돌려 오염 0.
        let now_a = vec![ImageSpanKey { start: 10, len: 4, key: a }];
        assert_eq!(clamp_lcp_for_images(25, &replaced, &now_a), 10);
        // 같은 이미지 그룹 내부를 lcp가 가르면 그룹 시작까지 내린다.
        assert_eq!(clamp_lcp_for_images(12, &stored, &now_a), 10);
    }
}
