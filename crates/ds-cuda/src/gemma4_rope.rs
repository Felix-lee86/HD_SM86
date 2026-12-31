//! Gemma 4 Phase 1-A 호스트 사전계산 RoPE / proportional p-RoPE 테이블 계약.
//!
//! Phase 0-2 `cpu_ref.rs`에서 1차 검증된 HF 실동작을 GPU 커널 계약으로 고정한다.
//! 호스트에서 `(cos, sin)` 테이블을 만들어 `cuMemcpyHtoD`로 올리면 GPU 커널은
//! `rotate_half`(반쪽 분할) 쌍 `(i, i + head_dim/2)`에 대해
//! `out[i] = x[i]*cos[i] - x[i+half]*sin[i]`,
//! `out[i+half] = x[i+half]*cos[i+half] + x[i]*sin[i+half]`만 수행하면 된다.
//!
//! - SWA: `head_dim=256`, `theta=1e4`, full `head_dim/2=128` 쌍 회전.
//! - Global proportional p-RoPE: `head_dim=512`, `theta=1e6`, `partial=0.25`
//!   → 앞 `rope_angles=64` 쌍(`i < 64`)만 회전하고, 나머지 `i >= 64`
//!   (`384`차원 = `[64..256)` + `[320..512)`)는 `cos=1.0, sin=0.0` pass-through.

/// SWA 어텐션 head 차원(5종 공통).
pub const GEMMA4_SWA_HEAD_DIM: usize = 256;
/// Global 어텐션 head 차원(5종 공통).
pub const GEMMA4_GLOBAL_HEAD_DIM: usize = 512;
/// SWA full RoPE theta.
pub const GEMMA4_SWA_ROPE_THETA: f32 = 10_000.0;
/// Global proportional p-RoPE theta.
pub const GEMMA4_GLOBAL_ROPE_THETA: f32 = 1_000_000.0;
/// Global proportional p-RoPE 회전 비율(앞 25% 차원).
pub const GEMMA4_GLOBAL_PRO_PARTIAL: f32 = 0.25;
/// Global p-RoPE에서 실제 회전하는 쌍 수(`512 * 0.25 / 2 = 64`).
pub const GEMMA4_GLOBAL_ROPE_ROTATED_PAIRS: usize = 64;

/// HF `_compute_proportional_rope_parameters` / `cpu_ref.rs`와 동일하게
/// 실제 회전하는 반쪽 쌍 수를 계산한다.
///
/// `rope_angles = int(partial * head_dim // 2) = floor(partial * head_dim) / 2`.
pub fn global_prope_rotated_pairs(head_dim: usize, partial: f32) -> usize {
    assert!(
        head_dim > 0 && head_dim % 2 == 0,
        "global p-RoPE: head_dim {head_dim}은 양의 짝수여야 한다"
    );
    assert!(
        partial > 0.0 && partial <= 1.0,
        "global p-RoPE: partial_rotary_factor={partial}"
    );
    let half = head_dim / 2;
    let rope_angles = (((partial as f64) * head_dim as f64).floor() as usize) / 2;
    rope_angles.min(half)
}

/// SWA full RoPE `(cos, sin)` 테이블을 생성한다.
///
/// 반환 벡터는 각각 `max_pos * head_dim` 길이의 행 우선 `[pos, dim]` 배열이다.
/// `i`와 `i + head_dim/2`는 같은 `(cos, sin)` 값을 갖는다(`emb = cat(freqs, freqs)`).
///
/// 연산 순서는 `cpu_ref::apply_rope_swa`와 동일한 f32 식을 사용한다:
/// `inv_freq = 1 / theta^(2i / head_dim)`, `angle = pos as f32 * inv_freq`.
pub fn build_swa_rope_table(max_pos: usize, head_dim: usize, theta: f32) -> (Vec<f32>, Vec<f32>) {
    assert!(
        head_dim > 0 && head_dim % 2 == 0,
        "SWA RoPE: head_dim {head_dim}은 양의 짝수여야 한다"
    );
    assert!(
        theta.is_finite() && theta > 0.0,
        "SWA RoPE: theta={theta}"
    );
    let half = head_dim / 2;
    let len = max_pos
        .checked_mul(head_dim)
        .expect("SWA RoPE 테이블 크기 오버플로");
    let mut cos = vec![0.0f32; len];
    let mut sin = vec![0.0f32; len];
    for pos in 0..max_pos {
        let row = pos * head_dim;
        for i in 0..half {
            let exp = (2 * i) as f32 / head_dim as f32;
            let inv_freq = 1.0 / theta.powf(exp);
            let angle = pos as f32 * inv_freq;
            let (s, c) = angle.sin_cos();
            cos[row + i] = c;
            cos[row + i + half] = c;
            sin[row + i] = s;
            sin[row + i + half] = s;
        }
    }
    (cos, sin)
}

/// Global proportional p-RoPE `(cos, sin)` 테이블을 생성한다.
///
/// 반환 벡터는 각각 `max_pos * head_dim` 길이의 행 우선 `[pos, dim]` 배열이다.
/// `i < rope_angles`인 쌍만 회전하며 `i >= rope_angles`는 `cos=1.0, sin=0.0`으로
/// 정확히 채운다(0 오차 pass-through). `rope_angles = floor(partial * head_dim) / 2`.
pub fn build_global_prope_table(
    max_pos: usize,
    head_dim: usize,
    partial: f32,
    theta: f32,
) -> (Vec<f32>, Vec<f32>) {
    assert!(
        head_dim > 0 && head_dim % 2 == 0,
        "global p-RoPE: head_dim {head_dim}은 양의 짝수여야 한다"
    );
    assert!(
        theta.is_finite() && theta > 0.0,
        "global p-RoPE: theta={theta}"
    );
    let half = head_dim / 2;
    let rope_angles = global_prope_rotated_pairs(head_dim, partial);
    let len = max_pos
        .checked_mul(head_dim)
        .expect("global p-RoPE 테이블 크기 오버플로");
    let mut cos = vec![1.0f32; len];
    let mut sin = vec![0.0f32; len];
    for pos in 0..max_pos {
        let row = pos * head_dim;
        for i in 0..rope_angles {
            let exp = (2 * i) as f32 / head_dim as f32;
            let inv_freq = 1.0 / theta.powf(exp);
            let angle = pos as f32 * inv_freq;
            let (s, c) = angle.sin_cos();
            cos[row + i] = c;
            cos[row + i + half] = c;
            sin[row + i] = s;
            sin[row + i + half] = s;
        }
    }
    (cos, sin)
}

/// Global p-RoPE **GPU 상주용 compact** `(cos, sin)` 테이블.
///
/// 각 벡터는 `max_pos * rope_angles` 길이(`rope_angles = 64`쌍)의 행 우선
/// `[pos, pair]` 배열이다. full 테이블의 8배 낭비(회전 쌍 중복 2× + `i>=64`
/// pass-through `cos=1/sin=0` 4×)를 제거해 256K 기준 `1 GiB → 128 MiB`로 줄인다.
/// 커널은 `i >= rope_angles` 구간을 pass-through로 처리한다.
pub fn build_global_prope_compact_table(
    max_pos: usize,
    head_dim: usize,
    partial: f32,
    theta: f32,
) -> (Vec<f32>, Vec<f32>) {
    assert!(
        head_dim > 0 && head_dim % 2 == 0,
        "global p-RoPE: head_dim {head_dim}은 양의 짝수여야 한다"
    );
    assert!(
        theta.is_finite() && theta > 0.0,
        "global p-RoPE: theta={theta}"
    );
    let rope_angles = global_prope_rotated_pairs(head_dim, partial);
    let len = max_pos
        .checked_mul(rope_angles)
        .expect("global p-RoPE compact 테이블 크기 오버플로");
    let mut cos = vec![1.0f32; len];
    let mut sin = vec![0.0f32; len];
    for pos in 0..max_pos {
        let row = pos * rope_angles;
        for i in 0..rope_angles {
            let exp = (2 * i) as f32 / head_dim as f32;
            let inv_freq = 1.0 / theta.powf(exp);
            let angle = pos as f32 * inv_freq;
            let (s, c) = angle.sin_cos();
            cos[row + i] = c;
            sin[row + i] = s;
        }
    }
    (cos, sin)
}

/// SWA full RoPE **GPU 상주용 compact** `(cos, sin)` 테이블.
///
/// 각 벡터는 `max_pos * (head_dim / 2)` 길이의 행 우선 `[pos, pair]` 배열이다.
/// full 테이블의 중복 반쪽 저장(`emb = cat(freqs, freqs)`)을 제거해 2배 절감한다.
pub fn build_swa_rope_compact_table(
    max_pos: usize,
    head_dim: usize,
    theta: f32,
) -> (Vec<f32>, Vec<f32>) {
    assert!(
        head_dim > 0 && head_dim % 2 == 0,
        "SWA RoPE: head_dim {head_dim}은 양의 짝수여야 한다"
    );
    assert!(
        theta.is_finite() && theta > 0.0,
        "SWA RoPE: theta={theta}"
    );
    let half = head_dim / 2;
    let len = max_pos
        .checked_mul(half)
        .expect("SWA RoPE compact 테이블 크기 오버플로");
    let mut cos = vec![0.0f32; len];
    let mut sin = vec![0.0f32; len];
    for pos in 0..max_pos {
        let row = pos * half;
        for i in 0..half {
            let exp = (2 * i) as f32 / head_dim as f32;
            let inv_freq = 1.0 / theta.powf(exp);
            let angle = pos as f32 * inv_freq;
            let (s, c) = angle.sin_cos();
            cos[row + i] = c;
            sin[row + i] = s;
        }
    }
    (cos, sin)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ref_angle(pos: usize, i: usize, head_dim: usize, theta: f32) -> (f32, f32) {
        let exp = (2 * i) as f32 / head_dim as f32;
        let inv_freq = 1.0 / theta.powf(exp);
        let angle = pos as f32 * inv_freq;
        angle.sin_cos()
    }

    fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
        a.iter()
            .zip(b.iter())
            .map(|(&x, &y)| (x - y).abs())
            .fold(0.0f32, f32::max)
    }

    #[test]
    fn constants_match_hf_gemma4() {
        assert_eq!(GEMMA4_SWA_HEAD_DIM, 256);
        assert_eq!(GEMMA4_GLOBAL_HEAD_DIM, 512);
        assert_eq!(GEMMA4_SWA_ROPE_THETA, 10_000.0);
        assert_eq!(GEMMA4_GLOBAL_ROPE_THETA, 1_000_000.0);
        assert_eq!(
            global_prope_rotated_pairs(GEMMA4_GLOBAL_HEAD_DIM, GEMMA4_GLOBAL_PRO_PARTIAL),
            GEMMA4_GLOBAL_ROPE_ROTATED_PAIRS
        );
        assert_eq!(GEMMA4_GLOBAL_ROPE_ROTATED_PAIRS, 64);
    }

    #[test]
    fn swa_table_matches_f32_formula_and_pos0_identity() {
        let max_pos = 37;
        let (cos, sin) = build_swa_rope_table(max_pos, 256, GEMMA4_SWA_ROPE_THETA);
        assert_eq!(cos.len(), max_pos * 256);
        assert_eq!(sin.len(), max_pos * 256);
        for pos in 0..max_pos {
            for i in 0..128 {
                let (s, c) = ref_angle(pos, i, 256, GEMMA4_SWA_ROPE_THETA);
                let row = pos * 256;
                assert_eq!(cos[row + i], c);
                assert_eq!(cos[row + i + 128], c);
                assert_eq!(sin[row + i], s);
                assert_eq!(sin[row + i + 128], s);
            }
        }
        // pos=0은 정확히 항등(cos=1, sin=0)이다.
        for d in 0..256 {
            assert_eq!(cos[d], 1.0);
            assert_eq!(sin[d], 0.0);
        }
    }

    #[test]
    fn global_prope_passes_through_i_ge_64_with_zero_error() {
        let max_pos = 131;
        let head_dim = GEMMA4_GLOBAL_HEAD_DIM;
        let (cos, sin) = build_global_prope_table(
            max_pos,
            head_dim,
            GEMMA4_GLOBAL_PRO_PARTIAL,
            GEMMA4_GLOBAL_ROPE_THETA,
        );
        assert_eq!(cos.len(), max_pos * head_dim);
        assert_eq!(sin.len(), max_pos * head_dim);
        let half = head_dim / 2; // 256
        for pos in 0..max_pos {
            let row = pos * head_dim;
            // 회전하지 않는 i>=64 (전체 [64..256) 및 [320..512))는 정확히 1/0.
            for i in 64..half {
                assert_eq!(cos[row + i], 1.0, "pos={pos} i={i}");
                assert_eq!(sin[row + i], 0.0, "pos={pos} i={i}");
                assert_eq!(cos[row + i + half], 1.0, "pos={pos} i={i}+half");
                assert_eq!(sin[row + i + half], 0.0, "pos={pos} i={i}+half");
            }
            // 회전 쌍 i<64는 cpu_ref 수식과 일치한다.
            for i in 0..64 {
                let (s, c) = ref_angle(pos, i, head_dim, GEMMA4_GLOBAL_ROPE_THETA);
                assert!((cos[row + i] - c).abs() <= 1e-6);
                assert!((sin[row + i] - s).abs() <= 1e-6);
                assert_eq!(cos[row + i], cos[row + i + half]);
                assert_eq!(sin[row + i], sin[row + i + half]);
            }
        }
        // pos=0은 전체가 정확히 항등이다.
        for d in 0..head_dim {
            assert_eq!(cos[d], 1.0);
            assert_eq!(sin[d], 0.0);
        }
    }

    #[test]
    fn applying_table_preserves_norm_and_pass_through_segments() {
        let head_dim = 512;
        let max_pos = 8;
        let (cos, sin) = build_global_prope_table(
            max_pos,
            head_dim,
            GEMMA4_GLOBAL_PRO_PARTIAL,
            GEMMA4_GLOBAL_ROPE_THETA,
        );
        let x: Vec<f32> = (0..head_dim)
            .map(|i| ((i as f32) * 0.013).sin() * 1.7 + 0.3)
            .collect();
        for pos in 0..max_pos {
            let row = pos * head_dim;
            let mut y = vec![0.0f32; head_dim];
            let half = head_dim / 2;
            for i in 0..half {
                y[i] = x[i] * cos[row + i] - x[i + half] * sin[row + i];
                y[i + half] = x[i + half] * cos[row + i + half] + x[i] * sin[row + i + half];
            }
            // pass-through 구간은 비트 단위 동일.
            for i in 64..half {
                assert_eq!(y[i], x[i]);
                assert_eq!(y[i + half], x[i + half]);
            }
            let nx: f32 = x.iter().map(|v| v * v).sum();
            let ny: f32 = y.iter().map(|v| v * v).sum();
            assert!(
                (nx - ny).abs() <= nx * 1e-4,
                "pos={pos}: {nx} vs {ny}"
            );
        }
    }

    #[test]
    fn table_matches_cpu_ref_formula_within_1e_6() {
        // SWA: 기저 벡터를 직접 회전한 cpu_ref 공식과 cos/sin 비교.
        let head_dim = 256usize;
        let half = head_dim / 2;
        let (cos, sin) = build_swa_rope_table(9, head_dim, GEMMA4_SWA_ROPE_THETA);
        for pos in [0usize, 1, 7, 8] {
            let row = pos * head_dim;
            let expected_cos: Vec<f32> = (0..half)
                .map(|i| ref_angle(pos, i, head_dim, GEMMA4_SWA_ROPE_THETA).1)
                .collect();
            let expected_sin: Vec<f32> = (0..half)
                .map(|i| ref_angle(pos, i, head_dim, GEMMA4_SWA_ROPE_THETA).0)
                .collect();
            assert!(max_abs_diff(&cos[row..row + half], &expected_cos) <= 1e-6);
            assert!(max_abs_diff(&sin[row..row + half], &expected_sin) <= 1e-6);
        }

        // Global: i<64만 cpu_ref 수식과 ≤1e-6, i>=64는 cos=1/sin=0.
        let head_dim = 512usize;
        let half = head_dim / 2;
        let (cos, sin) = build_global_prope_table(
            9,
            head_dim,
            GEMMA4_GLOBAL_PRO_PARTIAL,
            GEMMA4_GLOBAL_ROPE_THETA,
        );
        for pos in [0usize, 1, 7, 8] {
            let row = pos * head_dim;
            let expected_cos: Vec<f32> = (0..64)
                .map(|i| ref_angle(pos, i, head_dim, GEMMA4_GLOBAL_ROPE_THETA).1)
                .collect();
            let expected_sin: Vec<f32> = (0..64)
                .map(|i| ref_angle(pos, i, head_dim, GEMMA4_GLOBAL_ROPE_THETA).0)
                .collect();
            assert!(max_abs_diff(&cos[row..row + 64], &expected_cos) <= 1e-6);
            assert!(max_abs_diff(&sin[row..row + 64], &expected_sin) <= 1e-6);
            for i in 64..half {
                assert_eq!(cos[row + i], 1.0);
                assert_eq!(sin[row + i], 0.0);
                assert_eq!(cos[row + i + half], 1.0);
                assert_eq!(sin[row + i + half], 0.0);
            }
        }
    }

    #[test]
    fn compact_rope_tables_match_full_tables_bitwise() {
        let max_pos = 49;

        // SWA: compact는 head_dim/2 쌍만 저장하고 full의 첫 반쪽과 비트 동일.
        let (full_cos, full_sin) = build_swa_rope_table(max_pos, 256, GEMMA4_SWA_ROPE_THETA);
        let (cmp_cos, cmp_sin) = build_swa_rope_compact_table(max_pos, 256, GEMMA4_SWA_ROPE_THETA);
        assert_eq!(cmp_cos.len(), max_pos * 128);
        assert_eq!(cmp_sin.len(), max_pos * 128);
        for pos in 0..max_pos {
            for i in 0..128 {
                assert_eq!(cmp_cos[pos * 128 + i], full_cos[pos * 256 + i]);
                assert_eq!(cmp_sin[pos * 128 + i], full_sin[pos * 256 + i]);
            }
        }

        // Global: compact는 rope_angles=64 쌍만 저장하고 full의 회전 구간 i<64와 비트 동일.
        let (full_cos, full_sin) = build_global_prope_table(
            max_pos,
            GEMMA4_GLOBAL_HEAD_DIM,
            GEMMA4_GLOBAL_PRO_PARTIAL,
            GEMMA4_GLOBAL_ROPE_THETA,
        );
        let (cmp_cos, cmp_sin) = build_global_prope_compact_table(
            max_pos,
            GEMMA4_GLOBAL_HEAD_DIM,
            GEMMA4_GLOBAL_PRO_PARTIAL,
            GEMMA4_GLOBAL_ROPE_THETA,
        );
        assert_eq!(cmp_cos.len(), max_pos * GEMMA4_GLOBAL_ROPE_ROTATED_PAIRS);
        assert_eq!(cmp_sin.len(), max_pos * GEMMA4_GLOBAL_ROPE_ROTATED_PAIRS);
        for pos in 0..max_pos {
            for i in 0..GEMMA4_GLOBAL_ROPE_ROTATED_PAIRS {
                assert_eq!(
                    cmp_cos[pos * GEMMA4_GLOBAL_ROPE_ROTATED_PAIRS + i],
                    full_cos[pos * GEMMA4_GLOBAL_HEAD_DIM + i],
                    "global cos pos={pos} i={i}"
                );
                assert_eq!(
                    cmp_sin[pos * GEMMA4_GLOBAL_ROPE_ROTATED_PAIRS + i],
                    full_sin[pos * GEMMA4_GLOBAL_HEAD_DIM + i],
                    "global sin pos={pos} i={i}"
                );
            }
        }
    }

    #[test]
    #[should_panic]
    fn global_prope_rejects_bad_partial() {
        let _ = build_global_prope_table(1, 512, 0.0, 1_000_000.0);
    }
}
