//! Gemma 4 Phase 1-A GPU 레이아웃·RoPE 계약과 `ds-models` 1차 진실원천 정합 검증.
//!
//! `ds-cuda`는 `ds-core`만 의존하므로(`ds-models` 역참조 금지) 5종 HF fixture
//! `Gemma4Config`/`Gemma4VramPlan`/`cpu_ref`와의 1바이트·수식 정합 테스트는
//! 여기 `ds-models` 쪽에서 수행한다.

use ds_cuda::gemma4_layout::{
    kv_int8_meta_bytes, Gemma4GpuConfig, Gemma4KvArenaLayout, Gemma4KvKind, Gemma4ScratchLayout,
    DECODE_MAX_ROWS, KV_ALIGN_BYTES, SCRATCH_ALIGN_BYTES,
};
use ds_cuda::gemma4_rope::{
    build_global_prope_table, build_swa_rope_table, GEMMA4_GLOBAL_HEAD_DIM,
    GEMMA4_GLOBAL_PRO_PARTIAL, GEMMA4_GLOBAL_ROPE_ROTATED_PAIRS, GEMMA4_GLOBAL_ROPE_THETA,
    GEMMA4_SWA_HEAD_DIM, GEMMA4_SWA_ROPE_THETA,
};

use super::config::Gemma4Config;
use super::cpu_ref::{apply_rope_global_proportional, apply_rope_swa};
use super::model_cpu::Gemma4KvCache;
use super::plan::{swa_ring_kv_bytes, Gemma4VramPlan, KvDtype};

const CFG_31B: &str = include_str!("fixtures/gemma-4-31B-it.json");
const CFG_26B: &str = include_str!("fixtures/gemma-4-26B-A4B-it.json");
const CFG_12B: &str = include_str!("fixtures/gemma-4-12B-it.json");
const CFG_E4B: &str = include_str!("fixtures/gemma-4-E4B-it.json");
const CFG_E2B: &str = include_str!("fixtures/gemma-4-E2B-it.json");

/// 대표 FITQ 1.0 가중치 크기(plan 테스트와 동일).
const WEIGHTS: [u64; 5] = [
    18_000_000_000,
    14_380_000_000,
    7_000_000_000,
    3_000_000_000,
    2_000_000_000,
];

fn configs() -> Vec<Gemma4Config> {
    [CFG_31B, CFG_26B, CFG_12B, CFG_E4B, CFG_E2B]
        .iter()
        .map(|j| Gemma4Config::from_json_str(j).expect("fixture config"))
        .collect()
}

fn gpu_config(cfg: &Gemma4Config) -> Gemma4GpuConfig {
    cfg.to_gpu_config(cfg.max_position_embeddings)
}

#[test]
fn kv_arena_matches_config_and_vram_plan_byte_for_byte_five_variants() {
    for (idx, cfg) in configs().iter().enumerate() {
        let g = gpu_config(cfg);
        let layout = Gemma4KvArenaLayout::new(&g).unwrap_or_else(|e| {
            panic!("{} KV 아레나 실패: {e}", cfg.variant_name());
        });
        layout
            .verify_non_overlap()
            .unwrap_or_else(|e| panic!("{} KV 불변량: {e}", cfg.variant_name()));

        let plan = Gemma4VramPlan::compute(cfg, 24_576, WEIGHTS[idx], KvDtype::Int8);
        assert!(
            plan.fits,
            "{}: 24GiB 예산에서 fit해야 교차검증 가능",
            cfg.variant_name()
        );
        assert_eq!(plan.max_ctx, cfg.max_position_embeddings);

        // 1. 토큰당 Global 바이트: ds-models config 단일 진실원천과 1바이트 정합.
        assert_eq!(
            layout.global_bytes_per_token,
            cfg.kv_bytes_per_token_int8() as u64,
            "{}: Global 토큰당 바이트",
            cfg.variant_name()
        );
        assert_eq!(
            layout.global_bytes_per_token, plan.global_kv_bytes_per_token,
            "{}: plan Global 토큰당 바이트",
            cfg.variant_name()
        );

        // 2. SWA ring 고정 바이트: plan 산식과 1바이트 정합.
        assert_eq!(
            layout.swa_bytes,
            plan.swa_kv_bytes,
            "{}: SWA ring 바이트",
            cfg.variant_name()
        );
        assert_eq!(
            layout.swa_bytes,
            swa_ring_kv_bytes(cfg, KvDtype::Int8),
            "{}: swa_ring_kv_bytes",
            cfg.variant_name()
        );

        // 3. Global 총 바이트 = 토큰당 × max_ctx (정렬 패딩 0).
        let expected_global = plan.global_kv_bytes_per_token * plan.max_ctx as u64;
        assert_eq!(
            layout.global_bytes, expected_global,
            "{}: Global 총 바이트",
            cfg.variant_name()
        );
        assert_eq!(
            layout.total_bytes(),
            plan.swa_kv_bytes + expected_global,
            "{}: KV 아레나 총 바이트(plan)",
            cfg.variant_name()
        );
        assert_eq!(
            layout.total_bytes(),
            cfg.kv_bytes_per_token_int8() as u64 * cfg.max_position_embeddings as u64
                + swa_ring_kv_bytes(cfg, KvDtype::Int8),
            "{}: KV 아레나 총 바이트(config+SWA)",
            cfg.variant_name()
        );

        // 4. 슬롯 정렬·패딩 0·producer 수 일치.
        let (swa_layers, global_layers) = cfg.effective_kv_layers();
        assert_eq!(layout.slots.len(), swa_layers + global_layers);
        assert_eq!(layout.slots.len(), cfg.num_hidden_layers - cfg.num_kv_shared_layers);
        assert_eq!(layout.swa_slots, swa_layers);
        assert_eq!(layout.global_slots, global_layers);
        for slot in &layout.slots {
            assert_eq!(slot.offset % KV_ALIGN_BYTES, 0);
            assert_eq!(slot.offset % 64, 0);
            assert_eq!(
                slot.aligned_bytes, slot.data_bytes,
                "{}: 슬롯 {} 정렬 패딩이 0이어야 1바이트 정합",
                cfg.variant_name(),
                slot.slot
            );
            assert_eq!(slot.aligned_bytes % KV_ALIGN_BYTES, 0);
            assert_eq!(slot.capacity as u64 * slot.cell.cell_bytes, slot.data_bytes);
            match slot.kind {
                Gemma4KvKind::Global => {
                    assert_eq!(slot.capacity, cfg.max_position_embeddings);
                    assert_eq!(
                        slot.cell.vector_bytes,
                        (cfg.global_kv_heads() * cfg.global_head_dim) as u64
                    );
                    assert_eq!(slot.cell.num_vectors, if cfg.attention_k_eq_v { 1 } else { 2 });
                    assert_eq!(slot.cell.v_offset.is_some(), !cfg.attention_k_eq_v);
                }
                Gemma4KvKind::Swa => {
                    assert_eq!(slot.capacity, cfg.sliding_window);
                    assert_eq!(
                        slot.cell.vector_bytes,
                        (cfg.num_key_value_heads * cfg.head_dim) as u64
                    );
                    assert_eq!(slot.cell.num_vectors, 2);
                    assert!(slot.cell.v_offset.is_some());
                }
            }
            let cell_elems = (slot.cell.vector_bytes * slot.cell.num_vectors as u64) as usize;
            assert_eq!(slot.cell.meta_bytes, kv_int8_meta_bytes(cell_elems));
            assert_eq!(slot.cell.meta_bytes % 16, 0);
            assert_eq!(slot.cell.cell_bytes % 16, 0);
        }
        assert_eq!(layout.layer_kv_binding.len(), cfg.num_hidden_layers);
    }
}

#[test]
fn kv_sharing_consumer_bindings_match_cpu_producer_resolution() {
    for cfg in configs() {
        let g = gpu_config(&cfg);
        let layout = Gemma4KvArenaLayout::new(&g).unwrap();
        let cpu_cache = Gemma4KvCache::new(&cfg).unwrap();
        let producer_count = cfg.num_hidden_layers - cfg.num_kv_shared_layers;

        for layer in 0..cfg.num_hidden_layers {
            let b = layout.binding(layer).unwrap();
            let is_global = cfg.is_global_layer(layer);
            let expected_kind = if is_global {
                Gemma4KvKind::Global
            } else {
                Gemma4KvKind::Swa
            };
            assert_eq!(b.kind, expected_kind, "{}층 {layer} 타입", cfg.variant_name());
            assert_eq!(
                b.shared_from,
                cpu_cache.producer_of(layer),
                "{}층 {layer} producer 매핑",
                cfg.variant_name()
            );
            if layer < producer_count {
                assert_eq!(b.shared_from, None);
                assert!(b.is_producer);
                assert_eq!(b.producer_layer, layer);
                let slot = &layout.slots[b.slot];
                assert_eq!(slot.producer_layer, layer);
                assert_eq!(
                    slot.capacity,
                    if is_global {
                        cfg.max_position_embeddings
                    } else {
                        cfg.sliding_window
                    }
                );
            } else {
                // 소비층은 같은 타입의 마지막 producer를 정확히 공유한다.
                let producer = b.shared_from.expect("consumer producer");
                assert!(!b.is_producer);
                assert_eq!(b.producer_layer, producer);
                assert!(producer < producer_count);
                assert_eq!(
                    cfg.is_global_layer(producer),
                    is_global,
                    "{}소비층 {layer}와 producer {producer} 타입 불일치",
                    cfg.variant_name()
                );
                let last_same = (0..producer_count)
                    .rev()
                    .find(|&p| cfg.is_global_layer(p) == is_global)
                    .unwrap();
                assert_eq!(producer, last_same);
                let pb = layout.binding(producer).unwrap();
                assert_eq!(b.slot, pb.slot);
                assert_eq!(b.offset, pb.offset);
                assert_eq!(b.capacity, pb.capacity);
            }
        }
    }
}

#[test]
fn kv_arena_k_eq_v_halves_global_slot_cell() {
    // 31B/26B/12B는 attention_k_eq_v=true → Global 1벡터, E4B/E2B는 2벡터.
    for cfg in configs() {
        let g = gpu_config(&cfg);
        let layout = Gemma4KvArenaLayout::new(&g).unwrap();
        for slot in layout
            .slots
            .iter()
            .filter(|s| s.kind == Gemma4KvKind::Global)
        {
            let vec_bytes = (cfg.global_kv_heads() * cfg.global_head_dim) as u64;
            assert_eq!(slot.cell.vector_bytes, vec_bytes);
            if cfg.attention_k_eq_v {
                assert!(slot.cell.is_raw_wk());
                assert_eq!(slot.cell.num_vectors, 1);
                assert_eq!(slot.cell.v_offset, None);
                assert_eq!(
                    slot.cell.cell_bytes,
                    kv_int8_meta_bytes(vec_bytes as usize) + vec_bytes
                );
            } else {
                assert!(!slot.cell.is_raw_wk());
                assert_eq!(slot.cell.num_vectors, 2);
                assert!(slot.cell.v_offset.is_some());
                assert_eq!(
                    slot.cell.cell_bytes,
                    kv_int8_meta_bytes(2 * vec_bytes as usize) + 2 * vec_bytes
                );
            }
        }
    }
}

#[test]
fn scratch_layout_five_variants_align_and_non_overlap() {
    for cfg in configs() {
        let g = gpu_config(&cfg);
        for rows in [DECODE_MAX_ROWS, 256] {
            let s = Gemma4ScratchLayout::new(&g, rows).unwrap();
            s.verify_non_overlap(&g).unwrap_or_else(|e| {
                panic!("{} rows={rows} 스크래치 불변량: {e}", cfg.variant_name())
            });
            assert_eq!(s.rows, rows);
            assert_eq!(s.total_bytes() % SCRATCH_ALIGN_BYTES, 0);
            for (name, r) in s.regions() {
                assert_eq!(
                    r.offset % SCRATCH_ALIGN_BYTES,
                    0,
                    "{} 스크래치 {name} 256B 정렬",
                    cfg.variant_name()
                );
                assert!(
                    r.end() <= s.total_bytes(),
                    "{} 스크래치 {name} 경계",
                    cfg.variant_name()
                );
                assert_eq!(s.region(name), Some(r));
            }
            assert_eq!(
                s.x.bytes,
                rows as u64 * cfg.hidden_size as u64 * 4,
                "{} x 크기",
                cfg.variant_name()
            );
            assert_eq!(
                s.logits.bytes,
                cfg.vocab_size as u64 * 4,
                "{} logits 1행 크기",
                cfg.variant_name()
            );
            assert_eq!(
                s.p_rope_cos_sin.bytes,
                rows as u64
                    * GEMMA4_GLOBAL_ROPE_ROTATED_PAIRS as u64
                    * 2
                    * 4,
                "{} p-RoPE 25% 회전 테이블 크기",
                cfg.variant_name()
            );
            if cfg.is_moe() {
                assert_eq!(
                    s.moe_router.bytes,
                    rows as u64 * cfg.num_experts.unwrap() as u64 * 4
                );
                assert_eq!(
                    s.moe_topk_idx.bytes,
                    rows as u64 * cfg.top_k_experts.unwrap() as u64 * 4
                );
                assert_eq!(
                    s.moe_topk_w.bytes,
                    rows as u64 * cfg.top_k_experts.unwrap() as u64 * 4
                );
                assert_eq!(
                    s.moe_buf.bytes,
                    rows as u64
                        * cfg.top_k_experts.unwrap() as u64
                        * 2
                        * cfg.moe_intermediate_size.unwrap() as u64
                        * 4
                );
            } else {
                assert_eq!(s.moe_router.bytes, 0);
                assert_eq!(s.moe_topk_idx.bytes, 0);
                assert_eq!(s.moe_topk_w.bytes, 0);
                assert_eq!(s.moe_buf.bytes, 0);
            }
        }
        let decode = Gemma4ScratchLayout::decode(&g).unwrap();
        assert_eq!(decode.rows, DECODE_MAX_ROWS);
    }
}

#[test]
fn swa_rope_table_matches_cpu_ref_within_1e_6() {
    let max_pos = 33;
    let (cos, sin) =
        build_swa_rope_table(max_pos, GEMMA4_SWA_HEAD_DIM, GEMMA4_SWA_ROPE_THETA);
    assert_eq!(cos.len(), max_pos * GEMMA4_SWA_HEAD_DIM);
    assert_eq!(sin.len(), max_pos * GEMMA4_SWA_HEAD_DIM);
    let half = GEMMA4_SWA_HEAD_DIM / 2;
    for pos in [0usize, 1, 7, 17, 32] {
        for i in [0usize, 1, 2, 7, 63, 127] {
            let mut v = vec![0.0f32; GEMMA4_SWA_HEAD_DIM];
            v[i] = 1.0;
            apply_rope_swa(&mut v, pos, GEMMA4_SWA_HEAD_DIM, GEMMA4_SWA_ROPE_THETA);
            let row = pos * GEMMA4_SWA_HEAD_DIM;
            assert!(
                (v[i] - cos[row + i]).abs() <= 1e-6,
                "SWA pos={pos} i={i} cos: {} vs {}",
                v[i],
                cos[row + i]
            );
            assert!(
                (v[i + half] - sin[row + i]).abs() <= 1e-6,
                "SWA pos={pos} i={i} sin: {} vs {}",
                v[i + half],
                sin[row + i]
            );
            let mut w = vec![0.0f32; GEMMA4_SWA_HEAD_DIM];
            w[i + half] = 1.0;
            apply_rope_swa(&mut w, pos, GEMMA4_SWA_HEAD_DIM, GEMMA4_SWA_ROPE_THETA);
            assert!((w[i] + sin[row + i]).abs() <= 1e-6);
            assert!((w[i + half] - cos[row + i]).abs() <= 1e-6);
        }
    }
}

#[test]
fn global_prope_table_matches_cpu_ref_and_passes_through_i_ge_64() {
    let max_pos = 49;
    let head_dim = GEMMA4_GLOBAL_HEAD_DIM;
    let (cos, sin) = build_global_prope_table(
        max_pos,
        head_dim,
        GEMMA4_GLOBAL_PRO_PARTIAL,
        GEMMA4_GLOBAL_ROPE_THETA,
    );
    assert_eq!(cos.len(), max_pos * head_dim);
    assert_eq!(sin.len(), max_pos * head_dim);
    assert_eq!(
        GEMMA4_GLOBAL_ROPE_ROTATED_PAIRS,
        (GEMMA4_GLOBAL_HEAD_DIM / 2) / 4
    );
    let half = head_dim / 2;

    // 1. i >= 64 전 구간(양쪽 반쪽 모두) 정확히 cos=1.0, sin=0.0 (0 오차).
    for pos in 0..max_pos {
        let row = pos * head_dim;
        for i in 64..half {
            assert_eq!(cos[row + i], 1.0, "pos={pos} i={i}");
            assert_eq!(sin[row + i], 0.0, "pos={pos} i={i}");
            assert_eq!(cos[row + i + half], 1.0, "pos={pos} i={i} half");
            assert_eq!(sin[row + i + half], 0.0, "pos={pos} i={i} half");
        }
    }

    // 2. i < 64는 cpu_ref::apply_rope_global_proportional과 ≤1e-6 일치(기저 벡터).
    for pos in [0usize, 1, 7, 17, 48] {
        let row = pos * head_dim;
        for i in 0..64 {
            let mut v = vec![0.0f32; head_dim];
            v[i] = 1.0;
            apply_rope_global_proportional(
                &mut v,
                pos,
                head_dim,
                GEMMA4_GLOBAL_PRO_PARTIAL,
                GEMMA4_GLOBAL_ROPE_THETA,
            );
            assert!(
                (v[i] - cos[row + i]).abs() <= 1e-6,
                "pos={pos} i={i} cos: {} vs {}",
                v[i],
                cos[row + i]
            );
            assert!(
                (v[i + half] - sin[row + i]).abs() <= 1e-6,
                "pos={pos} i={i} sin: {} vs {}",
                v[i + half],
                sin[row + i]
            );
            let mut w = vec![0.0f32; head_dim];
            w[i + half] = 1.0;
            apply_rope_global_proportional(
                &mut w,
                pos,
                head_dim,
                GEMMA4_GLOBAL_PRO_PARTIAL,
                GEMMA4_GLOBAL_ROPE_THETA,
            );
            assert!((w[i] + sin[row + i]).abs() <= 1e-6);
            assert!((w[i + half] - cos[row + i]).abs() <= 1e-6);
        }
        // pass-through 기저는 cpu_ref가 비트 단위로 보존한다.
        for i in [64usize, 100, 255, 256 + 64, 511] {
            let mut v = vec![0.0f32; head_dim];
            v[i] = 1.0;
            apply_rope_global_proportional(
                &mut v,
                pos,
                head_dim,
                GEMMA4_GLOBAL_PRO_PARTIAL,
                GEMMA4_GLOBAL_ROPE_THETA,
            );
            assert_eq!(v[i], 1.0, "pass-through pos={pos} i={i}");
            assert_eq!(cos[row + i], 1.0);
            assert_eq!(sin[row + i], 0.0);
        }
    }
}

#[test]
fn gpu_config_constants_match_hf_fixture_rope_parameters() {
    for cfg in configs() {
        assert_eq!(cfg.head_dim, GEMMA4_SWA_HEAD_DIM);
        assert_eq!(cfg.global_head_dim, GEMMA4_GLOBAL_HEAD_DIM);
        assert_eq!(
            cfg.rope_parameters.sliding_attention.rope_theta as f32,
            GEMMA4_SWA_ROPE_THETA
        );
        assert_eq!(
            cfg.rope_parameters.full_attention.rope_theta as f32,
            GEMMA4_GLOBAL_ROPE_THETA
        );
        assert_eq!(
            cfg.rope_parameters
                .full_attention
                .effective_partial_rotary_factor() as f32,
            GEMMA4_GLOBAL_PRO_PARTIAL
        );
    }
}
