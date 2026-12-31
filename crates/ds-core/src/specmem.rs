//! Zero-VRAM 4-way set-associative LFU multi-order N-gram `SpecMem`.
//!
//! GPU VRAM 0 B, 학습 0초: 최근 토큰 스트림에서 관찰된 (context -> continuation)
//! N-gram을 호스트 RAM에만 저장하고, 투기 디코딩 초안 조회에 사용한다.

/// 지원 order (짧은 순). 인덱스 `i`는 `SPECMEM_ORDERS[i]`에 대응.
pub const SPECMEM_ORDERS: [usize; 4] = [3, 5, 8, 12];
/// 최대 order 길이.
pub const SPECMEM_MAX_ORDER: usize = 12;
/// 최대 연속 후보 토큰 수.
pub const SPECMEM_MAX_CONT: usize = 8;
/// order별 set 수.
pub const SPECMEM_SETS: usize = 8_192;
/// set당 way 수.
pub const SPECMEM_WAYS: usize = 4;
/// `record_slice`가 스캔하는 최근 토큰 상한.
pub const SPECMEM_SCAN_LIMIT: usize = 8_192;

const ENTRIES_PER_ORDER: usize = SPECMEM_SETS * SPECMEM_WAYS;
const TOTAL_ENTRIES: usize = ENTRIES_PER_ORDER * SPECMEM_ORDERS.len();

#[derive(Clone, Copy)]
struct Entry {
    /// 0은 빈 슬롯 센티널 (해시가 0이면 1로 치환).
    tag: u64,
    cont: [u32; SPECMEM_MAX_CONT],
    hits: u32,
    accepts: u32,
    attempts: u32,
    len: u8,
}

impl Entry {
    const EMPTY: Entry = Entry {
        tag: 0,
        cont: [0; SPECMEM_MAX_CONT],
        hits: 0,
        accepts: 0,
        attempts: 0,
        len: 0,
    };

    #[inline]
    fn lfu_score(&self) -> u64 {
        1 + self.hits as u64 + self.accepts as u64 * 2
    }
}

/// 조회 결과 초안.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SpecDraft {
    pub tokens: Vec<u32>,
    pub order_idx: usize,
    pub tag: u64,
}

/// 4-way set-associative LFU multi-order N-gram 캐시.
pub struct SpecMem {
    tables: Vec<Entry>,
}

impl Default for SpecMem {
    fn default() -> Self {
        Self::new()
    }
}

impl SpecMem {
    pub fn new() -> Self {
        Self {
            tables: vec![Entry::EMPTY; TOTAL_ENTRIES],
        }
    }

    /// 실제 테이블이 차지하는 호스트 바이트 수.
    pub fn memory_bytes(&self) -> usize {
        self.tables.len() * std::mem::size_of::<Entry>()
    }

    /// 최근 최대 `SPECMEM_SCAN_LIMIT` 토큰을 스캔해 N-gram을 기록한다.
    pub fn record_slice(&mut self, tokens: &[u32]) {
        if tokens.is_empty() {
            return;
        }
        let start = tokens.len().saturating_sub(SPECMEM_SCAN_LIMIT);
        let window = &tokens[start..];
        self.scan_window(window, 0);
    }

    /// O(1) 최근 꼬리 증분 기록. `new_count + max_order + max_cont` 창만 스캔한다.
    pub fn record_tail(&mut self, tokens: &[u32], new_count: usize) {
        if tokens.is_empty() || new_count == 0 {
            return;
        }
        let len = tokens.len();
        let base = len.saturating_sub(new_count.saturating_add(SPECMEM_MAX_CONT));
        let window_start = base.saturating_sub(SPECMEM_MAX_ORDER);
        let window = &tokens[window_start..];
        self.scan_window(window, base - window_start);
    }

    /// `window[first_pos..]`의 각 위치에서 가능한 모든 order의 N-gram을 기록한다.
    fn scan_window(&mut self, window: &[u32], first_pos: usize) {
        let end = window.len();
        // position i 기준: context = window[i-order..i], continuation = window[i..i+max_cont]
        for i in first_pos..end {
            let cont_end = (i + SPECMEM_MAX_CONT).min(end);
            let cont = &window[i..cont_end];
            if cont.is_empty() {
                continue;
            }
            for (order_idx, &order) in SPECMEM_ORDERS.iter().enumerate() {
                if i < order {
                    continue;
                }
                let tag = hash_tokens(&window[i - order..i]);
                self.insert_or_update(order_idx, tag, cont);
            }
        }
    }

    fn insert_or_update(&mut self, order_idx: usize, tag: u64, cont: &[u32]) {
        let base = order_idx * ENTRIES_PER_ORDER;
        let set = (tag as usize) & (SPECMEM_SETS - 1);
        let slot_base = base + set * SPECMEM_WAYS;
        let table = &mut self.tables[slot_base..slot_base + SPECMEM_WAYS];

        let mut empty_way: Option<usize> = None;
        for (way, e) in table.iter_mut().enumerate() {
            if e.tag == tag {
                e.hits = e.hits.saturating_add(1);
                write_cont(e, cont);
                return;
            }
            if e.tag == 0 && empty_way.is_none() {
                empty_way = Some(way);
            }
        }

        let way = match empty_way {
            Some(w) => w,
            None => {
                let mut victim = 0usize;
                let mut victim_score = u64::MAX;
                for (w, e) in table.iter().enumerate() {
                    let score = e.lfu_score();
                    if score < victim_score {
                        victim_score = score;
                        victim = w;
                    }
                }
                victim
            }
        };

        let e = &mut table[way];
        *e = Entry::EMPTY;
        e.tag = tag;
        e.hits = 1;
        write_cont(e, cont);
    }

    /// 긴 order 우선(12 → 8 → 5 → 3)으로 초안을 조회한다.
    pub fn lookup_chain(
        &self,
        context: &[u32],
        max_k: usize,
        min_order: usize,
    ) -> Option<SpecDraft> {
        if max_k == 0 || context.is_empty() {
            return None;
        }
        for order_idx in (0..SPECMEM_ORDERS.len()).rev() {
            let order = SPECMEM_ORDERS[order_idx];
            if order < min_order || order > context.len() {
                continue;
            }
            let tag = hash_tokens(&context[context.len() - order..]);
            let set = (tag as usize) & (SPECMEM_SETS - 1);
            let slot_base = order_idx * ENTRIES_PER_ORDER + set * SPECMEM_WAYS;
            let table = &self.tables[slot_base..slot_base + SPECMEM_WAYS];
            let Some(e) = table.iter().find(|e| e.tag == tag) else {
                continue;
            };
            // 신뢰도 게이트: 4회 이상 시도에서 수락률 35% 미만인 노이즈 엔트리 스킵.
            if e.attempts >= 4 && e.accepts * 100 < e.attempts * 35 {
                continue;
            }
            // order=3은 단발 오탐 차단.
            if order == 3 && e.hits < 2 && e.accepts == 0 {
                continue;
            }
            let take = (e.len as usize).min(SPECMEM_MAX_CONT).min(max_k);
            if take == 0 {
                continue;
            }
            return Some(SpecDraft {
                tokens: e.cont[..take].to_vec(),
                order_idx,
                tag,
            });
        }
        None
    }

    /// 초안 수락 피드백을 기록한다.
    pub fn observe_feedback(&mut self, order_idx: usize, tag: u64, accepted_any: bool) {
        if order_idx >= SPECMEM_ORDERS.len() {
            return;
        }
        let set = (tag as usize) & (SPECMEM_SETS - 1);
        let slot_base = order_idx * ENTRIES_PER_ORDER + set * SPECMEM_WAYS;
        let table = &mut self.tables[slot_base..slot_base + SPECMEM_WAYS];
        if let Some(e) = table.iter_mut().find(|e| e.tag == tag) {
            e.attempts = e.attempts.saturating_add(1);
            if accepted_any {
                e.accepts = e.accepts.saturating_add(1);
            }
        }
    }

    pub fn clear(&mut self) {
        self.tables.fill(Entry::EMPTY);
    }
}

fn write_cont(e: &mut Entry, cont: &[u32]) {
    let n = cont.len().min(SPECMEM_MAX_CONT);
    e.cont[..n].copy_from_slice(&cont[..n]);
    e.len = n as u8;
}

/// FNV-1a 64 + Murmur3 fmix64 finalizer. 0은 빈 슬롯이므로 1로 치환.
fn hash_tokens(tokens: &[u32]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for &t in tokens {
        for b in t.to_le_bytes() {
            h ^= b as u64;
            h = h.wrapping_mul(0x0000_0100_0000_01b3);
        }
    }
    h ^= h >> 33;
    h = h.wrapping_mul(0xff51_afd7_ed55_8ccd);
    h ^= h >> 33;
    h = h.wrapping_mul(0xc4ce_b9fe_1a85_ec53);
    h ^= h >> 33;
    if h == 0 {
        1
    } else {
        h
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn record_ctx_cont(mem: &mut SpecMem, ctx: &[u32], cont: &[u32]) {
        let mut seq = ctx.to_vec();
        seq.extend_from_slice(cont);
        mem.record_slice(&seq);
    }

    #[test]
    fn order_priority_and_min_order_filter() {
        let mut mem = SpecMem::new();
        let ctx12 = [1u32, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12];
        let ctx8 = [101u32, 102, 103, 104, 105, 106, 107, 108];
        let ctx5 = [201u32, 202, 203, 204, 205];
        let ctx3 = [301u32, 302, 303];

        record_ctx_cont(&mut mem, &ctx12, &[900]);
        record_ctx_cont(&mut mem, &ctx8, &[800]);
        record_ctx_cont(&mut mem, &ctx5, &[500]);
        // order=3 단발 오탐 게이트 통과를 위해 2회 기록.
        record_ctx_cont(&mut mem, &ctx3, &[300]);
        record_ctx_cont(&mut mem, &ctx3, &[300]);

        let d12 = mem.lookup_chain(&ctx12, 8, 3).unwrap();
        assert_eq!(d12.order_idx, 3);
        assert_eq!(d12.tokens, vec![900]);
        assert_eq!(mem.lookup_chain(&ctx12, 8, 12).unwrap().order_idx, 3);
        assert!(mem.lookup_chain(&ctx12, 8, 13).is_none());

        let d8 = mem.lookup_chain(&ctx8, 8, 3).unwrap();
        assert_eq!(d8.order_idx, 2);
        assert_eq!(d8.tokens, vec![800]);
        assert_eq!(mem.lookup_chain(&ctx8, 8, 8).unwrap().order_idx, 2);
        assert!(mem.lookup_chain(&ctx8, 8, 9).is_none());

        let d5 = mem.lookup_chain(&ctx5, 8, 3).unwrap();
        assert_eq!(d5.order_idx, 1);
        assert_eq!(d5.tokens, vec![500]);
        assert!(mem.lookup_chain(&ctx5, 8, 6).is_none());

        let d3 = mem.lookup_chain(&ctx3, 8, 3).unwrap();
        assert_eq!(d3.order_idx, 0);
        assert_eq!(d3.tokens, vec![300]);

        // max_k 절단 검증.
        let ctx_long = [401u32, 402, 403, 404, 405, 406];
        record_ctx_cont(&mut mem, &ctx_long, &[7, 8, 9, 10, 11]);
        assert_eq!(mem.lookup_chain(&ctx_long, 2, 3).unwrap().tokens, vec![7, 8]);
        assert!(mem.lookup_chain(&ctx_long, 0, 3).is_none());
    }

    #[test]
    fn order3_single_shot_rejected_until_twice() {
        let mut mem = SpecMem::new();
        let ctx = [11u32, 22, 33];
        record_ctx_cont(&mut mem, &ctx, &[44]);
        assert!(mem.lookup_chain(&ctx, 8, 3).is_none());
        record_ctx_cont(&mut mem, &ctx, &[44]);
        let d = mem.lookup_chain(&ctx, 8, 3).unwrap();
        assert_eq!(d.order_idx, 0);
        assert_eq!(d.tokens, vec![44]);
    }

    #[test]
    fn confidence_gate_blocks_noise_keeps_50pct() {
        let mut mem = SpecMem::new();
        let ctx_a = [1u32, 2, 3, 4, 5];
        let ctx_b = [6u32, 7, 8, 9, 10];

        record_ctx_cont(&mut mem, &ctx_a, &[101]);
        let draft_a = mem.lookup_chain(&ctx_a, 4, 5).unwrap();
        assert_eq!(draft_a.order_idx, 1);
        // 4회 시도 중 1회 수락 (25% < 35%) → 차단.
        mem.observe_feedback(draft_a.order_idx, draft_a.tag, false);
        mem.observe_feedback(draft_a.order_idx, draft_a.tag, false);
        mem.observe_feedback(draft_a.order_idx, draft_a.tag, false);
        mem.observe_feedback(draft_a.order_idx, draft_a.tag, true);
        assert!(mem.lookup_chain(&ctx_a, 4, 5).is_none());

        record_ctx_cont(&mut mem, &ctx_b, &[202]);
        let draft_b = mem.lookup_chain(&ctx_b, 4, 5).unwrap();
        // 4회 시도 중 2회 수락 (50% >= 35%) → 유지.
        mem.observe_feedback(draft_b.order_idx, draft_b.tag, true);
        mem.observe_feedback(draft_b.order_idx, draft_b.tag, false);
        mem.observe_feedback(draft_b.order_idx, draft_b.tag, true);
        mem.observe_feedback(draft_b.order_idx, draft_b.tag, false);
        let kept = mem.lookup_chain(&ctx_b, 4, 5).unwrap();
        assert_eq!(kept.tokens, vec![202]);
    }

    #[test]
    fn four_way_lfu_evicts_lowest_score() {
        let mut mem = SpecMem::new();
        // order=5 테이블에서 같은 set에 매핑되는 5개 컨텍스트를 찾는다.
        let desired_set = hash_tokens(&[10u32, 11, 12, 13, 14]) as usize & (SPECMEM_SETS - 1);
        let mut contexts: Vec<[u32; 5]> = Vec::new();
        let mut v = 0u32;
        while contexts.len() < 5 {
            let ctx = [10u32, 11, 12, 13, v];
            if (hash_tokens(&ctx) as usize & (SPECMEM_SETS - 1)) == desired_set {
                contexts.push(ctx);
            }
            v += 1;
        }

        // 고빈도 엔트리: 10회 기록 → score = 1 + 10 = 11.
        for _ in 0..10 {
            record_ctx_cont(&mut mem, &contexts[0], &[900]);
        }
        // 저빈도 엔트리 4개: 각 1회 기록 → score = 2. 4개째부터 축출 발생.
        for (i, ctx) in contexts[1..].iter().enumerate() {
            record_ctx_cont(&mut mem, ctx, &[800 + i as u32]);
        }

        // 고빈도 엔트리는 보존되어야 한다.
        let hot = mem.lookup_chain(&contexts[0], 4, 5).unwrap();
        assert_eq!(hot.tokens, vec![900]);

        // way 4개에 고빈도 1 + 저빈도 3만 남으므로 저빈도 5개 중 정확히 1개는 축출되어야 한다.
        let mut survived = 0usize;
        for ctx in &contexts[1..] {
            if mem.lookup_chain(ctx, 4, 5).is_some() {
                survived += 1;
            }
        }
        assert_eq!(survived, 3);
    }

    #[test]
    fn record_tail_matches_record_slice_and_scan_limit() {
        let short = [5u32, 1, 2, 3, 4, 1, 2, 3, 4, 1, 2, 3, 9];
        let mut a = SpecMem::new();
        let mut b = SpecMem::new();
        a.record_slice(&short);
        b.record_tail(&short, short.len());
        let ctx = [1u32, 2, 3, 4];
        assert_eq!(
            a.lookup_chain(&ctx, 8, 3),
            b.lookup_chain(&ctx, 8, 3)
        );
        assert!(a.lookup_chain(&ctx, 8, 3).is_some());

        // 8,192 스캔 상한: 앞쪽 고유 컨텍스트는 스캔 대상에서 제외.
        let len = SPECMEM_SCAN_LIMIT + 500;
        let tokens: Vec<u32> = (0..len).map(|i| 1_000_000 + i as u32).collect();
        let mut m = SpecMem::new();
        m.record_slice(&tokens);
        let early = &tokens[0..5];
        assert!(m.lookup_chain(early, 4, 5).is_none());
        let tail_ctx = &tokens[len - 6..len - 1];
        let d = m.lookup_chain(tail_ctx, 4, 5).unwrap();
        assert_eq!(d.tokens, vec![tokens[len - 1]]);

        // record_tail도 꼬리 창만 스캔하므로 앞쪽 컨텍스트는 기록하지 않는다.
        let mut t = SpecMem::new();
        t.record_tail(&tokens, 1);
        assert!(t.lookup_chain(early, 4, 5).is_none());
        assert!(t.lookup_chain(tail_ctx, 4, 5).is_some());
    }

    #[test]
    fn memory_bytes_under_16_mib_and_clear() {
        let mut mem = SpecMem::new();
        let bytes = mem.memory_bytes();
        assert!(bytes > 0);
        assert!(bytes <= 16 * 1024 * 1024, "memory_bytes={bytes}");
        assert_eq!(bytes, TOTAL_ENTRIES * std::mem::size_of::<Entry>());

        let ctx = [7u32, 8, 9, 10, 11];
        record_ctx_cont(&mut mem, &ctx, &[12]);
        assert!(mem.lookup_chain(&ctx, 4, 5).is_some());
        mem.clear();
        assert!(mem.lookup_chain(&ctx, 4, 5).is_none());
        assert_eq!(mem.memory_bytes(), bytes);
    }
}
