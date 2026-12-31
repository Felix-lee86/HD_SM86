//! Gemma-4 가중치 로더가 공용으로 쓰는 FITQ 슬랩 병합·코덱 번호 헬퍼.

use crate::qwen4_fitq_ref::FitqTier;

/// 테이블에 기록되는 코덱 번호(`FitqTier::ALL` 순서: t2=0 … t6=6).
pub fn tier_id(t: FitqTier) -> u32 {
    FitqTier::ALL.iter().position(|&x| x == t).unwrap() as u32
}

/// `[start, end)` 파일 구간 목록을 `gap` 이하 간격이면 합쳐 정렬된 슬랩 구간으로 만든다.
pub fn merge_spans(mut ranges: Vec<(u64, u64)>, gap: u64) -> Vec<(u64, u64)> {
    ranges.retain(|r| r.1 > r.0);
    ranges.sort_unstable();
    let mut out: Vec<(u64, u64)> = Vec::new();
    for (s, e) in ranges {
        match out.last_mut() {
            Some(last) if s <= last.1.saturating_add(gap) => last.1 = last.1.max(e),
            _ => out.push((s, e)),
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn merge_spans_joins_small_gaps_only() {
        let r = vec![(100, 200), (0, 50), (200, 300), (50, 90), (10_000, 10_100), (300, 301)];
        // 0-50,50-90 → 합쳐지고, 90→100 간격 10(≤4096)도 합쳐져 0..301; 10_000은 간격 9699 > 4096 → 분리
        assert_eq!(merge_spans(r, 4096), vec![(0, 301), (10_000, 10_100)]);
        assert_eq!(merge_spans(vec![(0, 10), (20, 30)], 5), vec![(0, 10), (20, 30)]);
        assert_eq!(merge_spans(vec![(5, 5)], 4096), Vec::<(u64, u64)>::new());
    }

    #[test]
    fn tier_ids_follow_all_order() {
        for (i, t) in FitqTier::ALL.iter().enumerate() {
            assert_eq!(tier_id(*t), i as u32);
        }
    }
}
