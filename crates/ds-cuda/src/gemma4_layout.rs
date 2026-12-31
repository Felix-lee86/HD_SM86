//! Gemma 4(`google/gemma-4-*`) Phase 1-A GPU 메모리 레이아웃 계약.
//!
//! `ds-cuda`는 `ds-models`에 의존할 수 없으므로(의존 방향 고정),
//! [`Gemma4GpuConfig`]로 필요한 형상만 받아 순수 계산으로 고정 주소 배치를 만든다.
//! 1차 산식 출처는 `crates/ds-models/src/models/gemma4/config.rs`와
//! `plan.rs`이며, 특히 KV 아레나 총 바이트는 `plan.rs`의
//! `swa_ring_kv_bytes` + `global_kv_bytes_per_token * max_ctx`와 정확히 일치한다.
//!
//! ## KV 아레나 규약
//! - **Producer-only:** `num_layers - num_kv_shared_layers`개의 producer 층만
//!   슬롯을 소유한다(E4B/E2B KV Sharing 소비층은 같은 타입 producer 슬롯을 재사용).
//! - **SWA ring:** `sliding_window`행 고정. 셀당 `[K][V][meta]`.
//! - **Global:** `max_ctx`행. `attention_k_eq_v=true`면 raw `Wk x` 1벡터만 저장하므로
//!   셀당 `[raw Wk x][meta]`(V 없음), `false`면 `[K][V][meta]`.
//! - **INT8 meta:** 셀 원소 수 기반 [`kv_int8_meta_bytes`] (128원소당 FP16 2B, 16B 정렬).
//!   `plan.rs`/`config.rs`와 동일 산식이며 FP16은 meta 0이다.
//! - 모든 슬롯 시작 오프셋과 전체 크기는 256B 정렬이다.

use ds_core::{EngineError, Result};

use crate::arena::{align_up, DEVICE_ALIGN};
use crate::gemma4_rope::{global_prope_rotated_pairs, GEMMA4_GLOBAL_PRO_PARTIAL};

/// INT8 KV 셀 스케일 메타 바이트 수(`plan.rs`/`config.rs`와 동일 산식).
///
/// 128원소 블록마다 FP16 scale 2B를 저장하고 16B 정렬한다.
/// `1,024원소 = 16B`, `4,096원소 = 64B`, `8,192원소 = 128B`.
pub fn kv_int8_meta_bytes(elems: usize) -> u64 {
    let blocks = elems.div_ceil(128) as u64;
    let raw = blocks * 2;
    (raw + 15) & !15
}
/// KV 아레나 정렬 단위(`arena::DEVICE_ALIGN`).
pub const KV_ALIGN_BYTES: u64 = DEVICE_ALIGN;
/// 스크래치 정렬 단위(`arena::DEVICE_ALIGN`).
pub const SCRATCH_ALIGN_BYTES: u64 = DEVICE_ALIGN;
/// Gemma 4 디코드 배치 최대 행 수(M=1..8).
pub const DECODE_MAX_ROWS: usize = 16;

/// `Gemma4Config`에서 `ds-cuda` 레이아웃 계산에 필요한 형상만 추출한 순수 설정.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Gemma4GpuConfig {
    pub hidden_size: usize,
    pub num_layers: usize,
    pub layer_is_global: Vec<bool>,
    pub head_dim_swa: usize,
    pub head_dim_global: usize,
    pub n_heads: usize,
    pub n_kv_swa: usize,
    pub n_kv_global: usize,
    pub attention_k_eq_v: bool,
    pub sliding_window: usize,
    pub num_kv_shared_layers: usize,
    pub is_moe: bool,
    pub num_experts: usize,
    pub top_k: usize,
    pub moe_inter: usize,
    pub dense_inter: usize,
    pub vocab_size: usize,
    pub max_ctx: usize,
    pub kv_is_int8: bool,
}

fn invalid(msg: impl Into<String>) -> EngineError {
    EngineError::InvalidConfig(format!("gemma4 layout: {}", msg.into()))
}

fn checked_mul_u64(a: u64, b: u64, what: &str) -> Result<u64> {
    a.checked_mul(b)
        .ok_or_else(|| invalid(format!("{what} 바이트 계산 오버플로")))
}

fn checked_usize_mul(a: usize, b: usize, what: &str) -> Result<usize> {
    a.checked_mul(b)
        .ok_or_else(|| invalid(format!("{what} 요소 수 계산 오버플로")))
}

impl Gemma4GpuConfig {
    /// 실제 KV 슬롯을 소유하는 producer 층 수.
    pub fn producer_layers(&self) -> usize {
        self.num_layers
            .saturating_sub(self.num_kv_shared_layers)
    }

    /// 공통 형상 불변량 검증.
    fn validate(&self) -> Result<()> {
        if self.hidden_size == 0 {
            return Err(invalid("hidden_size=0"));
        }
        if self.num_layers == 0 {
            return Err(invalid("num_layers=0"));
        }
        if self.layer_is_global.len() != self.num_layers {
            return Err(invalid(format!(
                "layer_is_global 길이 {} != num_layers {}",
                self.layer_is_global.len(),
                self.num_layers
            )));
        }
        for (name, v) in [
            ("head_dim_swa", self.head_dim_swa),
            ("head_dim_global", self.head_dim_global),
        ] {
            if v == 0 || v % 2 != 0 {
                return Err(invalid(format!("{name}는 양의 짝수여야 한다: {v}")));
            }
        }
        if self.n_heads == 0 || self.n_kv_swa == 0 || self.n_kv_global == 0 {
            return Err(invalid("attention head 수는 0보다 커야 한다"));
        }
        if self.n_heads % self.n_kv_swa != 0 || self.n_heads % self.n_kv_global != 0 {
            return Err(invalid(format!(
                "n_heads {}가 KV head 수(SWA {}, Global {})로 나누어지지 않는다",
                self.n_heads, self.n_kv_swa, self.n_kv_global
            )));
        }
        if self.sliding_window == 0 {
            return Err(invalid("sliding_window=0"));
        }
        if self.max_ctx == 0 {
            return Err(invalid("max_ctx=0"));
        }
        if self.num_kv_shared_layers >= self.num_layers {
            return Err(invalid(format!(
                "num_kv_shared_layers {} >= num_layers {} (producer 없음)",
                self.num_kv_shared_layers, self.num_layers
            )));
        }
        if self.dense_inter == 0 {
            return Err(invalid("dense_inter=0"));
        }
        if self.vocab_size == 0 {
            return Err(invalid("vocab_size=0"));
        }
        if self.is_moe {
            if self.num_experts == 0 || self.top_k == 0 || self.moe_inter == 0 {
                return Err(invalid(format!(
                    "MoE 설정 오류: experts={} top_k={} moe_inter={}",
                    self.num_experts, self.top_k, self.moe_inter
                )));
            }
            if self.top_k > self.num_experts {
                return Err(invalid(format!(
                    "top_k {} > num_experts {}",
                    self.top_k, self.num_experts
                )));
            }
        }
        Ok(())
    }
}

/// KV 슬롯 종류.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Gemma4KvKind {
    /// 슬라이딩 윈도우 어텐션 producer(고정 링).
    Swa,
    /// 전역 어텐션 producer(`max_ctx` 행).
    Global,
}

impl Gemma4KvKind {
    pub fn is_global(self) -> bool {
        self == Self::Global
    }
}

/// 토큰 1개 분의 KV 셀 레이아웃: `[K][V(선택)][meta]`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Gemma4KvCellLayout {
    /// 저장 벡터 수(Global + `attention_k_eq_v=true`면 1, 그 외 2).
    pub num_vectors: usize,
    /// 벡터 1개 바이트(K와 V 동일 크기).
    pub vector_bytes: u64,
    /// INT8 메타 바이트(FP16이면 0).
    pub meta_bytes: u64,
    /// 셀 전체 바이트.
    pub cell_bytes: u64,
    /// K(raw_wk면 raw `Wk x`) 시작 오프셋(항상 0).
    pub k_offset: u64,
    /// V 시작 오프셋(단일 벡터면 `None`).
    pub v_offset: Option<u64>,
    /// 메타 시작 오프셋.
    pub meta_offset: u64,
}

impl Gemma4KvCellLayout {
    fn new(
        kind: Gemma4KvKind,
        kv_heads: usize,
        head_dim: usize,
        attention_k_eq_v: bool,
        kv_is_int8: bool,
    ) -> Result<Self> {
        let raw_wk = kind.is_global() && attention_k_eq_v;
        let num_vectors = if raw_wk { 1 } else { 2 };
        let elem_bytes: u64 = if kv_is_int8 { 1 } else { 2 };
        let vector_elems = checked_usize_mul(kv_heads, head_dim, "KV 벡터")? as u64;
        let vector_bytes = checked_mul_u64(vector_elems, elem_bytes, "KV 벡터")?;
        let cell_elems = vector_elems as usize * num_vectors;
        let meta_bytes = if kv_is_int8 {
            kv_int8_meta_bytes(cell_elems)
        } else {
            0
        };
        let meta_offset = checked_mul_u64(vector_bytes, num_vectors as u64, "KV payload")?;
        let cell_bytes = meta_offset
            .checked_add(meta_bytes)
            .ok_or_else(|| invalid("KV 셀 크기 오버플로"))?;
        if cell_bytes == 0 {
            return Err(invalid("KV cell_bytes=0"));
        }
        let v_offset = if num_vectors == 2 {
            Some(vector_bytes)
        } else {
            None
        };
        Ok(Self {
            num_vectors,
            vector_bytes,
            meta_bytes,
            cell_bytes,
            k_offset: 0,
            v_offset,
            meta_offset,
        })
    }

    /// raw `Wk x` 단일 벡터 최적화 여부.
    pub fn is_raw_wk(&self) -> bool {
        self.num_vectors == 1
    }
}

/// producer KV 슬롯 1개.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Gemma4KvSlotLayout {
    pub slot: usize,
    pub producer_layer: usize,
    pub kind: Gemma4KvKind,
    pub offset: u64,
    /// 행 수(SWA는 `sliding_window`, Global은 `max_ctx`).
    pub capacity: usize,
    pub cell: Gemma4KvCellLayout,
    /// 데이터 바이트(`capacity * cell.cell_bytes`, 정렬 패딩 제외).
    pub data_bytes: u64,
    /// 다음 슬롯까지의 정렬된 바이트(`align_up(data_bytes, 256)`).
    pub aligned_bytes: u64,
}

impl Gemma4KvSlotLayout {
    /// `row`(0..capacity) 행의 슬롯 기준 상대 오프셋.
    pub fn row_offset(&self, row: usize) -> Result<u64> {
        if row >= self.capacity {
            return Err(invalid(format!(
                "KV slot {} row {row} >= capacity {}",
                self.slot, self.capacity
            )));
        }
        (row as u64)
            .checked_mul(self.cell.cell_bytes)
            .ok_or_else(|| invalid("KV 행 오프셋 오버플로"))
    }

    /// `row`(0..capacity) 행의 절대 아레나 오프셋.
    pub fn row_arena_offset(&self, row: usize) -> Result<u64> {
        let rel = self.row_offset(row)?;
        self.offset
            .checked_add(rel)
            .ok_or_else(|| invalid("KV 행 아레나 오프셋 오버플로"))
    }
}

/// 층 1개의 KV 소비 바인딩. O(1) 인덱싱(`layer_kv_binding[layer]`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Gemma4KvBinding {
    pub layer: usize,
    pub kind: Gemma4KvKind,
    /// producer 슬롯 인덱스.
    pub slot: usize,
    pub offset: u64,
    pub capacity: usize,
    /// KV Sharing 소비층이면 공유하는 producer 층 인덱스, producer 본인이면 `None`.
    pub shared_from: Option<usize>,
    pub is_producer: bool,
    pub producer_layer: usize,
}

/// Gemma 4 전체 KV 아레나(producer-only + KV Sharing 바인딩).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Gemma4KvArenaLayout {
    pub slots: Vec<Gemma4KvSlotLayout>,
    pub layer_kv_binding: Vec<Gemma4KvBinding>,
    pub num_layers: usize,
    pub producer_layers: usize,
    pub swa_slots: usize,
    pub global_slots: usize,
    /// Global producer 슬롯 전체의 토큰당 합산 바이트.
    pub global_bytes_per_token: u64,
    /// SWA ring producer 슬롯 전체의 고정 바이트.
    pub swa_bytes: u64,
    /// Global producer 슬롯 전체의 `max_ctx` 바이트.
    pub global_bytes: u64,
    /// 전체 아레나 바이트(256B 정렬, 슬롯 패딩 포함).
    pub total_bytes: u64,
}

impl Gemma4KvArenaLayout {
    /// GPU 설정에서 KV 아레나를 계산한다(할당 없음, 순수 계산).
    pub fn new(cfg: &Gemma4GpuConfig) -> Result<Self> {
        cfg.validate()?;
        let producer_layers = cfg.producer_layers();
        let mut slots = Vec::with_capacity(producer_layers);
        let mut cursor = 0u64;
        let mut slot_of_producer = vec![None; cfg.num_layers];
        let mut last_swa_slot = None;
        let mut last_global_slot = None;
        let mut global_bytes_per_token = 0u64;
        let mut swa_bytes = 0u64;
        let mut global_bytes = 0u64;

        for layer in 0..producer_layers {
            let kind = if cfg.layer_is_global[layer] {
                Gemma4KvKind::Global
            } else {
                Gemma4KvKind::Swa
            };
            let (capacity, kv_heads, head_dim) = match kind {
                Gemma4KvKind::Global => (cfg.max_ctx, cfg.n_kv_global, cfg.head_dim_global),
                Gemma4KvKind::Swa => (cfg.sliding_window, cfg.n_kv_swa, cfg.head_dim_swa),
            };
            let cell = Gemma4KvCellLayout::new(
                kind,
                kv_heads,
                head_dim,
                cfg.attention_k_eq_v,
                cfg.kv_is_int8,
            )?;
            let data_bytes = checked_mul_u64(capacity as u64, cell.cell_bytes, "KV 슬롯")?;
            let offset = cursor;
            if offset % KV_ALIGN_BYTES != 0 {
                return Err(invalid(format!(
                    "KV 슬롯 오프셋 {offset}가 {KV_ALIGN_BYTES} 정렬이 아니다"
                )));
            }
            let aligned_bytes = align_up(data_bytes, KV_ALIGN_BYTES)?;
            cursor = offset
                .checked_add(aligned_bytes)
                .ok_or_else(|| invalid("KV 아레나 커서 오버플로"))?;

            match kind {
                Gemma4KvKind::Swa => swa_bytes = swa_bytes.saturating_add(data_bytes),
                Gemma4KvKind::Global => {
                    global_bytes_per_token =
                        global_bytes_per_token.saturating_add(cell.cell_bytes);
                    global_bytes = global_bytes.saturating_add(data_bytes);
                }
            }

            let slot = slots.len();
            slots.push(Gemma4KvSlotLayout {
                slot,
                producer_layer: layer,
                kind,
                offset,
                capacity,
                cell,
                data_bytes,
                aligned_bytes,
            });
            slot_of_producer[layer] = Some(slot);
            if kind.is_global() {
                last_global_slot = Some(slot);
            } else {
                last_swa_slot = Some(slot);
            }
        }

        let mut layer_kv_binding = Vec::with_capacity(cfg.num_layers);
        for layer in 0..cfg.num_layers {
            let kind = if cfg.layer_is_global[layer] {
                Gemma4KvKind::Global
            } else {
                Gemma4KvKind::Swa
            };
            let (slot, is_producer) = if layer < producer_layers {
                (
                    slot_of_producer[layer]
                        .ok_or_else(|| invalid(format!("producer {layer} 슬롯 누락")))?,
                    true,
                )
            } else {
                let idx = if kind.is_global() {
                    last_global_slot
                } else {
                    last_swa_slot
                }
                .ok_or_else(|| {
                    invalid(format!(
                        "KV Sharing 소비층 {layer}의 같은 타입({}) producer가 없다",
                        if kind.is_global() { "Global" } else { "SWA" }
                    ))
                })?;
                (idx, false)
            };
            let slot_layout = &slots[slot];
            let shared_from = if is_producer {
                None
            } else {
                Some(slot_layout.producer_layer)
            };
            layer_kv_binding.push(Gemma4KvBinding {
                layer,
                kind,
                slot,
                offset: slot_layout.offset,
                capacity: slot_layout.capacity,
                shared_from,
                is_producer,
                producer_layer: slot_layout.producer_layer,
            });
        }

        let layout = Self {
            swa_slots: slots.iter().filter(|s| s.kind == Gemma4KvKind::Swa).count(),
            global_slots: slots.iter().filter(|s| s.kind == Gemma4KvKind::Global).count(),
            slots,
            layer_kv_binding,
            num_layers: cfg.num_layers,
            producer_layers,
            global_bytes_per_token,
            swa_bytes,
            global_bytes,
            total_bytes: cursor,
        };
        layout.verify_non_overlap()?;
        Ok(layout)
    }

    /// 전체 KV 아레나 바이트(256B 정렬). 필드 `total_bytes`와 동일.
    #[allow(clippy::misnamed_getters)]
    pub fn total_bytes(&self) -> u64 {
        self.total_bytes
    }

    /// 슬롯 인덱스 조회.
    pub fn slot(&self, slot_index: usize) -> Option<&Gemma4KvSlotLayout> {
        self.slots.get(slot_index)
    }

    /// 층 인덱스로 바인딩 O(1) 조회.
    pub fn binding(&self, layer: usize) -> Option<&Gemma4KvBinding> {
        self.layer_kv_binding.get(layer)
    }

    /// 슬롯 비겹침·정렬·바인딩 정합 불변량 검증.
    pub fn verify_non_overlap(&self) -> Result<()> {
        if self.num_layers == 0 || self.producer_layers == 0 {
            return Err(invalid("KV 아레나 층 수가 0이다"));
        }
        if self.slots.len() != self.producer_layers {
            return Err(invalid(format!(
                "슬롯 수 {} != producer_layers {}",
                self.slots.len(),
                self.producer_layers
            )));
        }
        if self.swa_slots + self.global_slots != self.slots.len() {
            return Err(invalid("SWA/Global 슬롯 집계 불일치"));
        }
        if self.layer_kv_binding.len() != self.num_layers {
            return Err(invalid(format!(
                "바인딩 수 {} != num_layers {}",
                self.layer_kv_binding.len(),
                self.num_layers
            )));
        }
        if self.total_bytes % KV_ALIGN_BYTES != 0 {
            return Err(invalid(format!(
                "KV 아레나 total_bytes {}가 {KV_ALIGN_BYTES} 정렬이 아니다",
                self.total_bytes
            )));
        }

        let mut prev_end = 0u64;
        let mut calc_swa = 0u64;
        let mut calc_global = 0u64;
        let mut calc_global_per_tok = 0u64;
        let mut calc_swa_slots = 0usize;
        let mut calc_global_slots = 0usize;
        for (i, slot) in self.slots.iter().enumerate() {
            if slot.slot != i {
                return Err(invalid(format!("slot_index {} != 순서 {i}", slot.slot)));
            }
            if slot.producer_layer >= self.producer_layers {
                return Err(invalid(format!(
                    "슬롯 {i} producer_layer {}가 producer 범위를 벗어났다",
                    slot.producer_layer
                )));
            }
            if slot.offset % KV_ALIGN_BYTES != 0 {
                return Err(invalid(format!(
                    "슬롯 {i} 오프셋 {}가 {KV_ALIGN_BYTES} 정렬이 아니다",
                    slot.offset
                )));
            }
            let cell = &slot.cell;
            if cell.num_vectors != 1 && cell.num_vectors != 2 {
                return Err(invalid(format!("슬롯 {i} num_vectors={}", cell.num_vectors)));
            }
            if cell.is_raw_wk() && slot.kind != Gemma4KvKind::Global {
                return Err(invalid(format!("슬롯 {i} SWA에 raw_wk 적용")));
            }
            let expected_v = if cell.num_vectors == 2 {
                Some(cell.vector_bytes)
            } else {
                None
            };
            if cell.k_offset != 0
                || cell.v_offset != expected_v
                || cell.meta_offset != cell.vector_bytes * cell.num_vectors as u64
                || cell.cell_bytes != cell.meta_offset + cell.meta_bytes
            {
                return Err(invalid(format!("슬롯 {i} 셀 레이아웃 불일치")));
            }
            let data = checked_mul_u64(slot.capacity as u64, cell.cell_bytes, "슬롯 검증")?;
            if data != slot.data_bytes {
                return Err(invalid(format!(
                    "슬롯 {i} data_bytes {} != capacity×cell {data}",
                    slot.data_bytes
                )));
            }
            if slot.aligned_bytes != align_up(slot.data_bytes, KV_ALIGN_BYTES)? {
                return Err(invalid(format!("슬롯 {i} aligned_bytes 불일치")));
            }
            if slot.offset < prev_end {
                return Err(invalid(format!(
                    "슬롯 {i} [{}, {})가 이전 슬롯 끝 {prev_end}와 겹친다",
                    slot.offset,
                    slot.offset.saturating_add(slot.data_bytes)
                )));
            }
            let end = slot
                .offset
                .checked_add(slot.aligned_bytes)
                .ok_or_else(|| invalid("슬롯 끝 오프셋 오버플로"))?;
            if end > self.total_bytes {
                return Err(invalid(format!(
                    "슬롯 {i} 끝 {end} > total_bytes {}",
                    self.total_bytes
                )));
            }
            prev_end = end;
            match slot.kind {
                Gemma4KvKind::Swa => {
                    calc_swa_slots += 1;
                    calc_swa = calc_swa.saturating_add(slot.data_bytes);
                }
                Gemma4KvKind::Global => {
                    calc_global_slots += 1;
                    calc_global = calc_global.saturating_add(slot.data_bytes);
                    calc_global_per_tok = calc_global_per_tok.saturating_add(cell.cell_bytes);
                }
            }
        }
        if prev_end != self.total_bytes {
            return Err(invalid(format!(
                "마지막 슬롯 정렬 끝 {prev_end} != total_bytes {}",
                self.total_bytes
            )));
        }
        if self.swa_slots != calc_swa_slots
            || self.global_slots != calc_global_slots
            || self.swa_bytes != calc_swa
            || self.global_bytes != calc_global
            || self.global_bytes_per_token != calc_global_per_tok
        {
            return Err(invalid("KV 아레나 집계 필드가 슬롯 합과 불일치"));
        }

        for (layer, binding) in self.layer_kv_binding.iter().enumerate() {
            if binding.layer != layer {
                return Err(invalid(format!(
                    "바인딩 순서 불일치: layer {} != {layer}",
                    binding.layer
                )));
            }
            if binding.slot >= self.slots.len() {
                return Err(invalid(format!(
                    "층 {layer} 바인딩 slot {} 범위 초과",
                    binding.slot
                )));
            }
            let slot = &self.slots[binding.slot];
            if binding.offset != slot.offset
                || binding.offset % KV_ALIGN_BYTES != 0
                || binding.capacity != slot.capacity
                || binding.kind != slot.kind
                || binding.producer_layer != slot.producer_layer
            {
                return Err(invalid(format!(
                    "층 {layer} 바인딩이 슬롯 {}와 불일치",
                    binding.slot
                )));
            }
            let is_producer = layer < self.producer_layers;
            if binding.is_producer != is_producer {
                return Err(invalid(format!(
                    "층 {layer} is_producer {} != 기대 {is_producer}",
                    binding.is_producer
                )));
            }
            if is_producer {
                if binding.shared_from.is_some() || binding.producer_layer != layer {
                    return Err(invalid(format!(
                        "producer 층 {layer}가 잘못된 바인딩을 가진다"
                    )));
                }
            } else {
                if binding.shared_from != Some(slot.producer_layer) {
                    return Err(invalid(format!(
                        "소비층 {layer} shared_from {:?} != producer {}",
                        binding.shared_from, slot.producer_layer
                    )));
                }
                let last_same = (0..self.producer_layers)
                    .rev()
                    .map(|p| &self.layer_kv_binding[p])
                    .find(|b| b.kind == binding.kind)
                    .ok_or_else(|| invalid("같은 타입 producer가 없다"))?;
                if binding.slot != last_same.slot {
                    return Err(invalid(format!(
                        "소비층 {layer}가 같은 타입 마지막 producer를 공유하지 않는다"
                    )));
                }
            }
        }
        Ok(())
    }
}

/// 스크래치 영역 1개의 `[offset, offset+bytes)` 구간.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Gemma4ScratchRegion {
    pub offset: u64,
    pub bytes: u64,
}

impl Gemma4ScratchRegion {
    pub fn end(&self) -> u64 {
        self.offset.saturating_add(self.bytes)
    }
}

const SCRATCH_REGION_NAMES: [&str; 13] = [
    "x",
    "normed",
    "q",
    "k",
    "v",
    "attn_out",
    "gate_up",
    "moe_router",
    "moe_topk_idx",
    "moe_topk_w",
    "moe_buf",
    "logits",
    "p_rope_cos_sin",
];

/// Decode(`M=1..8`)와 Prefill(`chunk`)이 공유하는 스크래치 레이아웃.
///
/// 모든 오프셋은 아레나 기준 바이트이며 256B 정렬이다. `rows`는 이번 실행의
/// 토큰 행 수(`M` 또는 prefill chunk 크기)다.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Gemma4ScratchLayout {
    pub rows: usize,
    pub x: Gemma4ScratchRegion,
    pub normed: Gemma4ScratchRegion,
    pub q: Gemma4ScratchRegion,
    pub k: Gemma4ScratchRegion,
    pub v: Gemma4ScratchRegion,
    pub attn_out: Gemma4ScratchRegion,
    pub gate_up: Gemma4ScratchRegion,
    pub moe_router: Gemma4ScratchRegion,
    pub moe_topk_idx: Gemma4ScratchRegion,
    pub moe_topk_w: Gemma4ScratchRegion,
    pub moe_buf: Gemma4ScratchRegion,
    pub logits: Gemma4ScratchRegion,
    pub p_rope_cos_sin: Gemma4ScratchRegion,
    pub total_bytes: u64,
}

impl Gemma4ScratchLayout {
    /// GPU 설정과 행 수에서 스크래치 오프셋을 계산한다(할당 없음, 순수 계산).
    pub fn new(cfg: &Gemma4GpuConfig, rows: usize) -> Result<Self> {
        cfg.validate()?;
        if rows == 0 {
            return Err(invalid("scratch rows=0"));
        }
        let sizes = scratch_sizes(cfg, rows)?;
        let mut cursor = 0u64;
        let mut take = |i: usize| -> Result<Gemma4ScratchRegion> {
            let offset = align_up(cursor, SCRATCH_ALIGN_BYTES)?;
            let bytes = sizes[i];
            let end = offset
                .checked_add(bytes)
                .ok_or_else(|| invalid(format!("{} 끝 오프셋 오버플로", SCRATCH_REGION_NAMES[i])))?;
            cursor = end;
            Ok(Gemma4ScratchRegion { offset, bytes })
        };
        let layout = Self {
            rows,
            x: take(0)?,
            normed: take(1)?,
            q: take(2)?,
            k: take(3)?,
            v: take(4)?,
            attn_out: take(5)?,
            gate_up: take(6)?,
            moe_router: take(7)?,
            moe_topk_idx: take(8)?,
            moe_topk_w: take(9)?,
            moe_buf: take(10)?,
            logits: take(11)?,
            p_rope_cos_sin: take(12)?,
            total_bytes: 0,
        };
        let layout = Self {
            total_bytes: align_up(cursor, SCRATCH_ALIGN_BYTES)?,
            ..layout
        };
        layout.verify_non_overlap(cfg)?;
        Ok(layout)
    }

    /// 디코드 배치(M=`DECODE_MAX_ROWS`=8) 레이아웃 편의 생성자.
    pub fn decode(cfg: &Gemma4GpuConfig) -> Result<Self> {
        Self::new(cfg, DECODE_MAX_ROWS)
    }

    /// 전체 스크래치 바이트(256B 정렬). 필드 `total_bytes`와 동일.
    #[allow(clippy::misnamed_getters)]
    pub fn total_bytes(&self) -> u64 {
        self.total_bytes
    }

    /// 13개 영역을 고정 순서로 열거한다.
    pub fn regions(&self) -> [(&'static str, Gemma4ScratchRegion); 13] {
        [
            (SCRATCH_REGION_NAMES[0], self.x),
            (SCRATCH_REGION_NAMES[1], self.normed),
            (SCRATCH_REGION_NAMES[2], self.q),
            (SCRATCH_REGION_NAMES[3], self.k),
            (SCRATCH_REGION_NAMES[4], self.v),
            (SCRATCH_REGION_NAMES[5], self.attn_out),
            (SCRATCH_REGION_NAMES[6], self.gate_up),
            (SCRATCH_REGION_NAMES[7], self.moe_router),
            (SCRATCH_REGION_NAMES[8], self.moe_topk_idx),
            (SCRATCH_REGION_NAMES[9], self.moe_topk_w),
            (SCRATCH_REGION_NAMES[10], self.moe_buf),
            (SCRATCH_REGION_NAMES[11], self.logits),
            (SCRATCH_REGION_NAMES[12], self.p_rope_cos_sin),
        ]
    }

    /// 지정 영역 조회.
    pub fn region(&self, name: &str) -> Option<Gemma4ScratchRegion> {
        self.regions()
            .into_iter()
            .find(|&(n, _)| n == name)
            .map(|(_, r)| r)
    }

    /// 13개 영역의 256B 정렬·비겹침·총 크기 불변량 검증.
    pub fn verify_non_overlap(&self, cfg: &Gemma4GpuConfig) -> Result<()> {
        cfg.validate()?;
        if self.rows == 0 {
            return Err(invalid("scratch rows=0"));
        }
        let expected_sizes = scratch_sizes(cfg, self.rows)?;
        let regions = self.regions();
        if self.total_bytes % SCRATCH_ALIGN_BYTES != 0 {
            return Err(invalid(format!(
                "scratch total_bytes {}가 {SCRATCH_ALIGN_BYTES} 정렬이 아니다",
                self.total_bytes
            )));
        }
        let mut prev_end = 0u64;
        let mut max_end = 0u64;
        for (i, (name, r)) in regions.iter().enumerate() {
            if r.bytes != expected_sizes[i] {
                return Err(invalid(format!(
                    "스크래치 {name} bytes {} != 기대 {}",
                    r.bytes, expected_sizes[i]
                )));
            }
            if r.offset % SCRATCH_ALIGN_BYTES != 0 {
                return Err(invalid(format!(
                    "스크래치 {name} 오프셋 {}가 {SCRATCH_ALIGN_BYTES} 정렬이 아니다",
                    r.offset
                )));
            }
            let end = r
                .offset
                .checked_add(r.bytes)
                .ok_or_else(|| invalid("스크래치 영역 끝 오버플로"))?;
            if end > self.total_bytes {
                return Err(invalid(format!(
                    "스크래치 {name} 끝 {end} > total_bytes {}",
                    self.total_bytes
                )));
            }
            if r.bytes > 0 {
                if r.offset < prev_end {
                    return Err(invalid(format!(
                        "스크래치 {name} [{}, {end})가 이전 영역 끝 {prev_end}와 겹친다",
                        r.offset
                    )));
                }
                prev_end = end;
                max_end = max_end.max(end);
            }
        }
        let expected_total = align_up(max_end, SCRATCH_ALIGN_BYTES)?;
        if self.total_bytes != expected_total {
            return Err(invalid(format!(
                "스크래치 total_bytes {} != 정렬 끝 {expected_total}",
                self.total_bytes
            )));
        }
        Ok(())
    }
}

/// 13개 스크래치 영역의 예상 바이트 크기(고정 순서).
fn scratch_sizes(cfg: &Gemma4GpuConfig, rows: usize) -> Result<[u64; 13]> {
    let rows_u64 = rows as u64;
    let h = cfg.hidden_size as u64;
    let max_head_dim = cfg.head_dim_swa.max(cfg.head_dim_global) as u64;
    let max_q_dim = checked_usize_mul(cfg.n_heads, max_head_dim as usize, "Q")? as u64;
    let swa_kv = checked_usize_mul(cfg.n_kv_swa, cfg.head_dim_swa, "SWA KV")? as u64;
    let global_kv = checked_usize_mul(cfg.n_kv_global, cfg.head_dim_global, "Global KV")? as u64;
    let max_kv_dim = swa_kv.max(global_kv);
    let moe_inter = if cfg.is_moe {
        cfg.moe_inter as u64
    } else {
        0
    };
    let gate_up_width = (2 * cfg.dense_inter as u64).max(2 * moe_inter);
    let moe_expert_slots = if cfg.is_moe {
        (cfg.top_k as u64) * 2 * moe_inter
    } else {
        0
    };
    let moe_router = if cfg.is_moe {
        rows_u64
            .checked_mul(cfg.num_experts as u64)
            .ok_or_else(|| invalid("moe_router 크기 오버플로"))?
    } else {
        0
    };
    let moe_topk = if cfg.is_moe {
        rows_u64
            .checked_mul(cfg.top_k as u64)
            .ok_or_else(|| invalid("moe_topk 크기 오버플로"))?
    } else {
        0
    };
    let moe_buf = rows_u64
        .checked_mul(moe_expert_slots)
        .ok_or_else(|| invalid("moe_buf 크기 오버플로"))?;
    // Global p-RoPE 호스트 사전계산 테이블용(회전 쌍 × cos/sin). SWA는 별도 테이블/커널 파라미터.
    let prope_pairs =
        global_prope_rotated_pairs(cfg.head_dim_global, GEMMA4_GLOBAL_PRO_PARTIAL) as u64;
    let p_rope_elems = rows_u64
        .checked_mul(prope_pairs)
        .and_then(|v| v.checked_mul(2))
        .ok_or_else(|| invalid("p_rope_cos_sin 크기 오버플로"))?;

    let mul4 = |elems: u64, what: &str| -> Result<u64> {
        checked_mul_u64(elems, 4, what)
    };
    let mul_rows = |width: u64, what: &str| -> Result<u64> {
        rows_u64
            .checked_mul(width)
            .ok_or_else(|| invalid(format!("{what} 크기 오버플로")))
    };
    Ok([
        mul4(mul_rows(h, "x")?, "x")?,
        mul4(mul_rows(h, "normed")?, "normed")?,
        mul4(mul_rows(max_q_dim, "q")?, "q")?,
        mul4(mul_rows(max_kv_dim, "k")?, "k")?,
        mul4(mul_rows(max_kv_dim, "v")?, "v")?,
        mul4(mul_rows(max_q_dim, "attn_out")?, "attn_out")?,
        mul4(mul_rows(gate_up_width, "gate_up")?, "gate_up")?,
        mul4(moe_router, "moe_router")?,
        mul4(moe_topk, "moe_topk_idx")?,
        mul4(moe_topk, "moe_topk_w")?,
        mul4(moe_buf, "moe_buf")?,
        mul4(cfg.vocab_size as u64, "logits")?,
        mul4(p_rope_elems, "p_rope_cos_sin")?,
    ])
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_global_flags(num_layers: usize, globals: &[usize]) -> Vec<bool> {
        let mut flags = vec![false; num_layers];
        for &g in globals {
            flags[g] = true;
        }
        flags
    }

    fn config_31b(kv_is_int8: bool) -> Gemma4GpuConfig {
        Gemma4GpuConfig {
            hidden_size: 5376,
            num_layers: 60,
            layer_is_global: make_global_flags(
                60,
                &[5, 11, 17, 23, 29, 35, 41, 47, 53, 59],
            ),
            head_dim_swa: 256,
            head_dim_global: 512,
            n_heads: 32,
            n_kv_swa: 16,
            n_kv_global: 4,
            attention_k_eq_v: true,
            sliding_window: 1024,
            num_kv_shared_layers: 0,
            is_moe: false,
            num_experts: 0,
            top_k: 0,
            moe_inter: 0,
            dense_inter: 21504,
            vocab_size: 262_144,
            max_ctx: 262_144,
            kv_is_int8,
        }
    }

    fn config_26b(kv_is_int8: bool) -> Gemma4GpuConfig {
        Gemma4GpuConfig {
            hidden_size: 2816,
            num_layers: 30,
            layer_is_global: make_global_flags(30, &[5, 11, 17, 23, 29]),
            head_dim_swa: 256,
            head_dim_global: 512,
            n_heads: 16,
            n_kv_swa: 8,
            n_kv_global: 2,
            attention_k_eq_v: true,
            sliding_window: 1024,
            num_kv_shared_layers: 0,
            is_moe: true,
            num_experts: 128,
            top_k: 8,
            moe_inter: 704,
            dense_inter: 2112,
            vocab_size: 262_144,
            max_ctx: 262_144,
            kv_is_int8,
        }
    }

    fn config_12b(kv_is_int8: bool) -> Gemma4GpuConfig {
        Gemma4GpuConfig {
            hidden_size: 3840,
            num_layers: 48,
            layer_is_global: make_global_flags(48, &[5, 11, 17, 23, 29, 35, 41, 47]),
            head_dim_swa: 256,
            head_dim_global: 512,
            n_heads: 16,
            n_kv_swa: 8,
            n_kv_global: 1,
            attention_k_eq_v: true,
            sliding_window: 1024,
            num_kv_shared_layers: 0,
            is_moe: false,
            num_experts: 0,
            top_k: 0,
            moe_inter: 0,
            dense_inter: 15_360,
            vocab_size: 262_144,
            max_ctx: 262_144,
            kv_is_int8,
        }
    }

    fn config_e4b(kv_is_int8: bool) -> Gemma4GpuConfig {
        Gemma4GpuConfig {
            hidden_size: 2560,
            num_layers: 42,
            layer_is_global: make_global_flags(42, &[5, 11, 17, 23, 29, 35, 41]),
            head_dim_swa: 256,
            head_dim_global: 512,
            n_heads: 8,
            n_kv_swa: 2,
            n_kv_global: 2,
            attention_k_eq_v: false,
            sliding_window: 512,
            num_kv_shared_layers: 18,
            is_moe: false,
            num_experts: 0,
            top_k: 0,
            moe_inter: 0,
            dense_inter: 10_240,
            vocab_size: 262_144,
            max_ctx: 131_072,
            kv_is_int8,
        }
    }

    fn config_e2b(kv_is_int8: bool) -> Gemma4GpuConfig {
        Gemma4GpuConfig {
            hidden_size: 1536,
            num_layers: 35,
            layer_is_global: make_global_flags(35, &[4, 9, 14, 19, 24, 29, 34]),
            head_dim_swa: 256,
            head_dim_global: 512,
            n_heads: 8,
            n_kv_swa: 1,
            n_kv_global: 1,
            attention_k_eq_v: false,
            sliding_window: 512,
            num_kv_shared_layers: 20,
            is_moe: false,
            num_experts: 0,
            top_k: 0,
            moe_inter: 0,
            dense_inter: 6144,
            vocab_size: 262_144,
            max_ctx: 131_072,
            kv_is_int8,
        }
    }

    fn all_configs(kv_is_int8: bool) -> [(&'static str, Gemma4GpuConfig); 5] {
        [
            ("31B", config_31b(kv_is_int8)),
            ("26B-A4B", config_26b(kv_is_int8)),
            ("12B", config_12b(kv_is_int8)),
            ("E4B", config_e4b(kv_is_int8)),
            ("E2B", config_e2b(kv_is_int8)),
        ]
    }

    #[test]
    fn kv_arena_matches_plan_formula_all_five_variants() {
        #[rustfmt::skip]
        let expected_int8: [(&str, usize, usize, u64, u64); 5] = [
            ("31B",     50, 10, 425_984_000, 20_800),
            ("26B-A4B", 25,  5, 106_496_000,  5_200),
            ("12B",     40,  8, 170_393_600,  4_224),
            ("E4B",     20,  4,  10_649_600,  8_320),
            ("E2B",     12,  3,   3_244_032,  3_120),
        ];
        #[rustfmt::skip]
        let expected_fp16: [(&str, usize, usize, u64, u64); 5] = [
            ("31B",     50, 10, 838_860_800, 40_960),
            ("26B-A4B", 25,  5, 209_715_200, 10_240),
            ("12B",     40,  8, 335_544_320,  8_192),
            ("E4B",     20,  4,  20_971_520, 16_384),
            ("E2B",     12,  3,   6_291_456,  6_144),
        ];

        for (is_int8, expected) in [(true, &expected_int8), (false, &expected_fp16)] {
            let cfgs = all_configs(is_int8);
            for ((name, cfg), &(exp_name, swa_layers, global_layers, swa_bytes, per_tok)) in
                cfgs.iter().zip(expected.iter())
            {
                assert_eq!(name, &exp_name);
                let layout = Gemma4KvArenaLayout::new(cfg).expect("kv arena");
                layout.verify_non_overlap().expect("non-overlap");

                assert_eq!(layout.swa_slots, swa_layers, "{name} SWA 슬롯");
                assert_eq!(layout.global_slots, global_layers, "{name} Global 슬롯");
                assert_eq!(
                    layout.slots.len(),
                    swa_layers + global_layers,
                    "{name} producer-only 슬롯 수"
                );
                assert_eq!(layout.swa_bytes, swa_bytes, "{name} SWA 바이트");
                assert_eq!(
                    layout.global_bytes_per_token, per_tok,
                    "{name} Global 토큰당 바이트"
                );
                let expected_global = per_tok * cfg.max_ctx as u64;
                assert_eq!(layout.global_bytes, expected_global);
                assert_eq!(
                    layout.total_bytes,
                    swa_bytes + expected_global,
                    "{name} 총 KV 바이트"
                );
                assert_eq!(layout.total_bytes(), layout.total_bytes);
                assert_eq!(layout.total_bytes % KV_ALIGN_BYTES, 0);

                for slot in &layout.slots {
                    assert_eq!(slot.offset % KV_ALIGN_BYTES, 0);
                    assert_eq!(slot.aligned_bytes, slot.data_bytes);
                    assert_eq!(slot.aligned_bytes % KV_ALIGN_BYTES, 0);
                    match slot.kind {
                        Gemma4KvKind::Global => {
                            assert_eq!(slot.capacity, cfg.max_ctx);
                            assert_eq!(slot.cell.num_vectors, if cfg.attention_k_eq_v { 1 } else { 2 });
                            assert_eq!(
                                slot.cell.v_offset.is_some(),
                                !cfg.attention_k_eq_v
                            );
                        }
                        Gemma4KvKind::Swa => {
                            assert_eq!(slot.capacity, cfg.sliding_window);
                            assert_eq!(slot.cell.num_vectors, 2);
                            assert!(slot.cell.v_offset.is_some());
                        }
                    }
                    let cell_elems =
                        (slot.cell.vector_bytes * slot.cell.num_vectors as u64) as usize;
                    assert_eq!(
                        slot.cell.meta_bytes,
                        if is_int8 { kv_int8_meta_bytes(cell_elems) } else { 0 }
                    );
                    assert_eq!(
                        slot.cell.cell_bytes,
                        slot.cell.vector_bytes * slot.cell.num_vectors as u64
                            + slot.cell.meta_bytes
                    );
                    assert_eq!(slot.data_bytes, slot.capacity as u64 * slot.cell.cell_bytes);
                    // 행 오프셋 O(1) 조회 검증.
                    let last = slot.capacity - 1;
                    assert_eq!(
                        slot.row_arena_offset(last).unwrap(),
                        slot.offset + last as u64 * slot.cell.cell_bytes
                    );
                    assert!(slot.row_offset(slot.capacity).is_err());
                }
            }
        }
    }

    #[test]
    fn kv_sharing_consumers_bind_last_producer_of_same_type() {
        for is_int8 in [true, false] {
            for (name, cfg) in [("E4B", config_e4b(is_int8)), ("E2B", config_e2b(is_int8))] {
                let layout = Gemma4KvArenaLayout::new(&cfg).unwrap();
                layout.verify_non_overlap().unwrap();
                let producer_count = cfg.producer_layers();
                assert_eq!(layout.producer_layers, producer_count);

                for layer in 0..cfg.num_layers {
                    let b = layout.binding(layer).unwrap();
                    let kind = if cfg.layer_is_global[layer] {
                        Gemma4KvKind::Global
                    } else {
                        Gemma4KvKind::Swa
                    };
                    let last_producer = (0..producer_count)
                        .rev()
                        .find(|&p| {
                            let g = cfg.layer_is_global[p];
                            (kind == Gemma4KvKind::Global) == g
                        })
                        .expect("same-type producer");
                    let expected_producer = if layer < producer_count {
                        layer
                    } else {
                        last_producer
                    };
                    assert_eq!(b.layer, layer, "{name} layer");
                    assert_eq!(b.kind, kind, "{name} layer {layer} type");
                    assert_eq!(
                        b.producer_layer, expected_producer,
                        "{name} layer {layer} producer"
                    );
                    assert_eq!(
                        b.offset,
                        layout.binding(expected_producer).unwrap().offset,
                        "{name} layer {layer} shared offset"
                    );
                    assert_eq!(b.capacity, layout.binding(expected_producer).unwrap().capacity);
                    assert_eq!(b.slot, layout.binding(expected_producer).unwrap().slot);
                    assert_eq!(b.offset % KV_ALIGN_BYTES, 0);
                    if layer < producer_count {
                        assert!(b.is_producer);
                        assert_eq!(b.shared_from, None);
                    } else {
                        assert!(!b.is_producer);
                        assert_eq!(b.shared_from, Some(last_producer));
                    }
                }
                // 대표 소비층 2개(각 타입)를 명시적으로 고정한다.
                if name == "E4B" {
                    assert_eq!(layout.binding(24).unwrap().producer_layer, 22);
                    assert_eq!(layout.binding(29).unwrap().producer_layer, 23);
                } else {
                    assert_eq!(layout.binding(15).unwrap().producer_layer, 13);
                    assert_eq!(layout.binding(19).unwrap().producer_layer, 14);
                }
            }
        }
    }

    #[test]
    fn scratch_layout_all_variants_non_overlap_and_aligned() {
        for is_int8 in [true, false] {
            for (name, cfg) in all_configs(is_int8) {
                for rows in [1usize, DECODE_MAX_ROWS, 256usize] {
                    let layout = Gemma4ScratchLayout::new(&cfg, rows)
                        .unwrap_or_else(|e| panic!("{name} rows={rows}: {e}"));
                    layout.verify_non_overlap(&cfg).unwrap();
                    assert_eq!(layout.rows, rows);
                    assert_eq!(layout.total_bytes % SCRATCH_ALIGN_BYTES, 0);
                    assert_eq!(layout.x.bytes, rows as u64 * cfg.hidden_size as u64 * 4);
                    assert_eq!(layout.logits.bytes, cfg.vocab_size as u64 * 4);
                    for (field, r) in layout.regions() {
                        assert_eq!(
                            r.offset % SCRATCH_ALIGN_BYTES,
                            0,
                            "{name} rows={rows} {field} 오프셋 정렬"
                        );
                        assert!(r.end() <= layout.total_bytes);
                        assert_eq!(layout.region(field), Some(r));
                    }
                    if cfg.is_moe {
                        assert_eq!(
                            layout.moe_router.bytes,
                            rows as u64 * cfg.num_experts as u64 * 4
                        );
                        assert_eq!(
                            layout.moe_topk_idx.bytes,
                            rows as u64 * cfg.top_k as u64 * 4
                        );
                        assert_eq!(
                            layout.moe_topk_w.bytes,
                            rows as u64 * cfg.top_k as u64 * 4
                        );
                        assert!(layout.moe_buf.bytes > 0);
                    } else {
                        assert_eq!(layout.moe_router.bytes, 0);
                        assert_eq!(layout.moe_topk_idx.bytes, 0);
                        assert_eq!(layout.moe_topk_w.bytes, 0);
                        assert_eq!(layout.moe_buf.bytes, 0);
                    }
                    assert_eq!(
                        layout.p_rope_cos_sin.bytes,
                        rows as u64 * 64 * 2 * 4
                    );
                }
                let decode = Gemma4ScratchLayout::decode(&cfg).unwrap();
                assert_eq!(decode.rows, DECODE_MAX_ROWS);
                decode.verify_non_overlap(&cfg).unwrap();
            }
        }
    }

    #[test]
    fn layouts_reject_invalid_configs() {
        let mut cfg = config_e2b(true);
        cfg.layer_is_global.pop();
        assert!(Gemma4KvArenaLayout::new(&cfg).is_err());
        assert!(Gemma4ScratchLayout::new(&cfg, 1).is_err());

        let mut cfg = config_31b(true);
        cfg.num_kv_shared_layers = cfg.num_layers;
        assert!(Gemma4KvArenaLayout::new(&cfg).is_err());

        let cfg = config_31b(true);
        assert!(Gemma4ScratchLayout::new(&cfg, 0).is_err());

        let mut cfg = config_26b(true);
        cfg.top_k = 129;
        assert!(Gemma4KvArenaLayout::new(&cfg).is_err());
    }
}
