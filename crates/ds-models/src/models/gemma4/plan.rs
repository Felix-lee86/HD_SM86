//! Gemma 4 Phase 0-4: GPU 포팅 1단계 VRAM 예산 플래너(순수 함수).
//!
//! Phase 1 GPU 런타임이 사용할 상수·산식의 단일 진실원천이다.
//! 5종 variant(`31B`/`26B-A4B`/`12B`/`E4B`/`E2B`)에 대해 가중치 바이트, KV dtype
//! (`INT8`/`FP16`), KV Sharing producer 층, Global `attention_k_eq_v` raw `Wk x`
//! 벡터, SWA ring, 스크래치, 여유 VRAM을 반영해 자동으로 `max_ctx`를 확정한다.
//!
//! ## 메모리 산식 (1차 원리)
//! - **SWA ring:** `sliding_window` 토큰 고정 용량 × SWA producer 층 수.
//!   층당 토큰당 `K` + `V` 2벡터(Global 전용 `k_eq_v` 최적화는 SWA에 적용되지 않는다).
//! - **Global KV:** `max_ctx`에 비례. `attention_k_eq_v=true`면 V 투영이 없으므로
//!   `k_proj` raw `Wk x` 1벡터만 저장하고 어텐션에서 `k=rope(k_norm(z))`,
//!   `v=v_norm(z)`를 재구성한다. `false`(E4B/E2B)면 K/V 2벡터.
//! - **INT8 KV:** 원소 1B + 셀 메타 [`kv_int8_meta_bytes`] (128원소당 FP16 2B, 16B 정렬)
//!   (`Gemma4Config::kv_bytes_per_token_int8`과 정확히 일치).
//! - **FP16 KV:** 원소 2B, 양자화 메타 없음.
//! - **KV Sharing:** `effective_kv_layers()`의 producer 층만 버퍼를 할당한다.
//! - **스크래치:** variant별 최대 GEMM/어텐션 작업공간(아래 표) + `vocab_size×4` 로짓 버퍼.
//! - **여유 VRAM:** CUDA 컨텍스트/드라이버/할당기 단편화 대비 [`VRAM_RESERVE_BYTES`] 512 MiB.

use super::config::{kv_int8_meta_bytes, Gemma4Config};

/// 1 MiB 바이트 수.
pub const MIB: u64 = 1024 * 1024;

/// CUDA 컨텍스트·드라이버·할당기 단편화 대비 여유 VRAM(512 MiB).
pub const VRAM_RESERVE_BYTES: u64 = 512 * MIB;

/// KV 캐시 저장 dtype.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum KvDtype {
    /// 원소 1B + 셀 메타(원소 수 산식, 128원소당 FP16 2B·16B 정렬).
    Int8,
    /// 원소 2B(메타 없음).
    Fp16,
}

impl KvDtype {
    pub fn bytes_per_elem(self) -> u64 {
        match self {
            Self::Int8 => 1,
            Self::Fp16 => 2,
        }
    }

    /// 층·토큰당 양자화 메타 바이트(FP16은 메타 없음).
    pub fn meta_bytes_per_layer_token(self, elems_per_layer_token: u64) -> u64 {
        match self {
            Self::Int8 => kv_int8_meta_bytes(elems_per_layer_token as usize) as u64,
            Self::Fp16 => 0,
        }
    }
}

/// variant별 GPU 스크래치 작업공간(MiB, 로짓 버퍼 제외).
///
/// Phase 1 GPU 커널의 최대 연속 GEMM 타일 + 어텐션 블록 staging + MoE 전문가 staging
/// 상한이다. variant가 커질수록 큰 행렬/스테이징이 필요하다.
pub fn scratch_workspace_mib(variant: &str) -> u64 {
    match variant {
        "gemma4-31b" => 512,
        "gemma4-26b-a4b" => 512,
        "gemma4-12b-unified" | "gemma4-12b" => 384,
        "gemma4-e4b" => 256,
        "gemma4-e2b" => 192,
        // 알 수 없는 variant는 31B 상당의 보수적 기본값.
        _ => 512,
    }
}

/// 고정 스크래치(작업공간 + 로짓 fp32 버퍼 `vocab_size×4`).
pub fn scratch_bytes(cfg: &Gemma4Config) -> u64 {
    scratch_workspace_mib(cfg.variant_name()) * MIB + (cfg.vocab_size as u64) * 4
}

/// SWA producer 층 ring KV 고정 바이트(컨텍스트 길이와 무관).
pub fn swa_ring_kv_bytes(cfg: &Gemma4Config, kv_dtype: KvDtype) -> u64 {
    let (swa_layers, _) = cfg.effective_kv_layers();
    let elems_per_layer_token =
        2 * cfg.num_key_value_heads as u64 * cfg.head_dim as u64;
    let per_layer_token = elems_per_layer_token * kv_dtype.bytes_per_elem()
        + kv_dtype.meta_bytes_per_layer_token(elems_per_layer_token);
    (swa_layers as u64) * (cfg.sliding_window as u64) * per_layer_token
}

/// Global KV 토큰당 바이트(모든 Global producer 층 합).
///
/// `attention_k_eq_v=true`면 raw `Wk x` 1벡터만 계산한다(14.38GB 모델의 16× 절감 핵심).
pub fn global_kv_bytes_per_token(cfg: &Gemma4Config, kv_dtype: KvDtype) -> u64 {
    let (_, global_layers) = cfg.effective_kv_layers();
    let kv_heads = cfg.global_kv_heads() as u64;
    let head_dim = cfg.global_head_dim as u64;
    let vectors = if cfg.attention_k_eq_v { 1 } else { 2 };
    let elems_per_layer = vectors * kv_heads * head_dim;
    let per_layer = elems_per_layer * kv_dtype.bytes_per_elem()
        + kv_dtype.meta_bytes_per_layer_token(elems_per_layer);
    (global_layers as u64) * per_layer
}

/// Gemma 4 variant 1종의 VRAM 예산 배치 결과.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Gemma4VramPlan {
    pub variant: &'static str,
    pub vram_budget_mib: u64,
    pub vram_budget_bytes: u64,
    pub fitq_weights_bytes: u64,
    pub kv_dtype: KvDtype,
    /// 자동 산정된 최대 컨텍스트(토큰). 고정 메모리 초과 시 0.
    pub max_ctx: usize,
    /// 모델 config 상한(`max_position_embeddings`).
    pub model_max_ctx: usize,
    /// 모델 상한에 걸려 더 늘릴 수 없는지.
    pub capped_by_model_max_ctx: bool,
    /// 고정 메모리(가중치+SWA+스크래치+여유)가 예산 안에 드는지.
    pub fits: bool,
    pub swa_kv_bytes: u64,
    pub global_kv_bytes_per_token: u64,
    /// `max_ctx`에서의 총 KV 바이트(SWA 고정 + Global 가변).
    pub kv_bytes: u64,
    pub scratch_bytes: u64,
    pub reserve_bytes: u64,
    pub used_bytes: u64,
    /// 예산에서 실제 사용분을 뺀 잔여 바이트(부족하면 0).
    pub free_bytes: u64,
}

impl Gemma4VramPlan {
    /// 순수 함수: config와 예산·가중치 크기·KV dtype으로 배치를 산정한다.
    pub fn compute(
        cfg: &Gemma4Config,
        vram_budget_mib: u64,
        fitq_weights_bytes: u64,
        kv_dtype: KvDtype,
    ) -> Self {
        let budget = vram_budget_mib.saturating_mul(MIB);
        let swa_bytes = swa_ring_kv_bytes(cfg, kv_dtype);
        let per_token = global_kv_bytes_per_token(cfg, kv_dtype);
        let scratch = scratch_bytes(cfg);
        let reserve = VRAM_RESERVE_BYTES;
        let fixed = fitq_weights_bytes
            .saturating_add(swa_bytes)
            .saturating_add(scratch)
            .saturating_add(reserve);
        let fits = budget >= fixed;
        let raw_ctx = if fits {
            if per_token == 0 {
                cfg.max_position_embeddings
            } else {
                ((budget - fixed) / per_token).min(usize::MAX as u64) as usize
            }
        } else {
            0
        };
        let capped = raw_ctx > cfg.max_position_embeddings;
        let max_ctx = raw_ctx.min(cfg.max_position_embeddings);
        let kv_bytes = swa_bytes.saturating_add((max_ctx as u64).saturating_mul(per_token));
        let used = fitq_weights_bytes
            .saturating_add(kv_bytes)
            .saturating_add(scratch)
            .saturating_add(reserve);
        let free = budget.saturating_sub(used);
        Self {
            variant: cfg.variant_name(),
            vram_budget_mib,
            vram_budget_bytes: budget,
            fitq_weights_bytes,
            kv_dtype,
            max_ctx,
            model_max_ctx: cfg.max_position_embeddings,
            capped_by_model_max_ctx: capped,
            fits,
            swa_kv_bytes: swa_bytes,
            global_kv_bytes_per_token: per_token,
            kv_bytes,
            scratch_bytes: scratch,
            reserve_bytes: reserve,
            used_bytes: used,
            free_bytes: free,
        }
    }

    /// 이 배치가 요청 컨텍스트 `ctx`를 감당하는지.
    pub fn supports_ctx(&self, ctx: usize) -> bool {
        self.fits && ctx <= self.max_ctx
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const CFG_31B: &str = include_str!("fixtures/gemma-4-31B-it.json");
    const CFG_26B: &str = include_str!("fixtures/gemma-4-26B-A4B-it.json");
    const CFG_12B: &str = include_str!("fixtures/gemma-4-12B-it.json");
    const CFG_E4B: &str = include_str!("fixtures/gemma-4-E4B-it.json");
    const CFG_E2B: &str = include_str!("fixtures/gemma-4-E2B-it.json");

    /// 대표 FITQ 1.0 가중치 크기(바이트): 26B는 실제 공개 파일 크기 14.38 GB 기준.
    const WEIGHTS: [u64; 5] = [
        18_000_000_000, // 31B
        14_380_000_000, // 26B-A4B
        7_000_000_000,  // 12B Unified
        3_000_000_000,  // E4B
        2_000_000_000,  // E2B
    ];

    fn configs() -> Vec<Gemma4Config> {
        [CFG_31B, CFG_26B, CFG_12B, CFG_E4B, CFG_E2B]
            .iter()
            .map(|j| Gemma4Config::from_json_str(j).expect("fixture config"))
            .collect()
    }

    #[test]
    fn int8_per_token_matches_config_source_of_truth() {
        for cfg in configs() {
            assert_eq!(
                global_kv_bytes_per_token(&cfg, KvDtype::Int8) as usize,
                cfg.kv_bytes_per_token_int8(),
                "{}: INT8 토큰당 KV가 config 산식과 달라졌다",
                cfg.variant_name()
            );
        }
    }

    #[test]
    fn vram_plan_24g_16g_12g_all_five_variants() {
        // (variant 인덱스, 예산 MiB, dtype, max_ctx, fits, per_tok, swa, used, free)
        #[rustfmt::skip]
        let expected: &[(usize, u64, KvDtype, usize, bool, u64, u64, u64, u64)] = &[
            (0, 24576, KvDtype::Int8, 262144, true, 20800, 425984000, 24953369600, 816434176),
            (0, 24576, KvDtype::Fp16, 142972, true, 40960, 838860800, 25769784320, 19456),
            (0, 16384, KvDtype::Int8, 0, false, 20800, 425984000, 19500774400, 0),
            (0, 16384, KvDtype::Fp16, 0, false, 40960, 838860800, 19913651200, 0),
            (0, 12288, KvDtype::Int8, 0, false, 20800, 425984000, 19500774400, 0),
            (0, 12288, KvDtype::Fp16, 0, false, 40960, 838860800, 19913651200, 0),

            (1, 24576, KvDtype::Int8, 262144, true, 5200, 106496000, 16924435200, 8845368576),
            (1, 24576, KvDtype::Fp16, 262144, true, 10240, 209715200, 18348860160, 7420943616),
            (1, 16384, KvDtype::Int8, 262144, true, 5200, 106496000, 16924435200, 255433984),
            (1, 16384, KvDtype::Fp16, 147984, true, 10240, 209715200, 17179861760, 7424),
            (1, 12288, KvDtype::Int8, 0, false, 5200, 106496000, 15561286400, 0),
            (1, 12288, KvDtype::Fp16, 0, false, 10240, 209715200, 15664505600, 0),

            (2, 24576, KvDtype::Int8, 262144, true, 4224, 170393600, 9218262528, 16551541248),
            (2, 24576, KvDtype::Fp16, 262144, true, 8192, 335544320, 10423600640, 15346203136),
            (2, 16384, KvDtype::Int8, 262144, true, 4224, 170393600, 9218262528, 7961606656),
            (2, 16384, KvDtype::Fp16, 262144, true, 8192, 335544320, 10423600640, 6756268544),
            (2, 12288, KvDtype::Int8, 262144, true, 4224, 170393600, 9218262528, 3666639360),
            (2, 12288, KvDtype::Fp16, 262144, true, 8192, 335544320, 10423600640, 2461301248),

            (3, 24576, KvDtype::Int8, 131072, true, 8320, 10649600, 4907523584, 20862280192),
            (3, 24576, KvDtype::Fp16, 131072, true, 16384, 20971520, 5974810112, 19794993664),
            (3, 16384, KvDtype::Int8, 131072, true, 8320, 10649600, 4907523584, 12272345600),
            (3, 16384, KvDtype::Fp16, 131072, true, 16384, 20971520, 5974810112, 11205059072),
            (3, 12288, KvDtype::Int8, 131072, true, 8320, 10649600, 4907523584, 7977378304),
            (3, 12288, KvDtype::Fp16, 131072, true, 16384, 20971520, 5974810112, 6910091776),

            (4, 24576, KvDtype::Int8, 131072, true, 3120, 3244032, 3151434752, 22618369024),
            (4, 24576, KvDtype::Fp16, 131072, true, 6144, 6291456, 3550843904, 22218959872),
            (4, 16384, KvDtype::Int8, 131072, true, 3120, 3244032, 3151434752, 14028434432),
            (4, 16384, KvDtype::Fp16, 131072, true, 6144, 6291456, 3550843904, 13629025280),
            (4, 12288, KvDtype::Int8, 131072, true, 3120, 3244032, 3151434752, 9733467136),
            (4, 12288, KvDtype::Fp16, 131072, true, 6144, 6291456, 3550843904, 9334057984),
        ];
        let cfgs = configs();
        let names = ["gemma4-31b", "gemma4-26b-a4b", "gemma4-12b-unified", "gemma4-e4b", "gemma4-e2b"];
        for &(idx, budget_mib, dtype, max_ctx, fits, per_tok, swa, used, free) in expected {
            let plan = Gemma4VramPlan::compute(&cfgs[idx], budget_mib, WEIGHTS[idx], dtype);
            assert_eq!(plan.variant, names[idx]);
            assert_eq!(plan.vram_budget_mib, budget_mib);
            assert_eq!(plan.kv_dtype, dtype);
            assert_eq!(plan.max_ctx, max_ctx, "{names:?} {budget_mib} {dtype:?} max_ctx", names = names[idx]);
            assert_eq!(plan.fits, fits, "{names:?} {budget_mib} {dtype:?} fits", names = names[idx]);
            assert_eq!(plan.global_kv_bytes_per_token, per_tok);
            assert_eq!(plan.swa_kv_bytes, swa);
            assert_eq!(plan.scratch_bytes, scratch_workspace_mib(names[idx]) * MIB + cfgs[idx].vocab_size as u64 * 4);
            assert_eq!(plan.reserve_bytes, VRAM_RESERVE_BYTES);
            assert_eq!(plan.used_bytes, used);
            assert_eq!(plan.free_bytes, free);
            assert_eq!(plan.kv_bytes, swa + max_ctx as u64 * per_tok);
            assert_eq!(plan.capped_by_model_max_ctx, fits && max_ctx == plan.model_max_ctx);
            // 지원 여부 헬퍼는 경계값에서 정확해야 한다.
            assert_eq!(plan.supports_ctx(max_ctx), fits && max_ctx > 0);
        }
    }

    #[test]
    fn vram_plan_caps_at_model_max_and_rejects_insufficient_budget() {
        let cfg = Gemma4Config::from_json_str(CFG_E2B).unwrap();
        // 충분히 큰 예산 → 모델 상한 131072에 정확히 캡.
        let huge = Gemma4VramPlan::compute(&cfg, 200_000, WEIGHTS[4], KvDtype::Int8);
        assert!(huge.fits);
        assert_eq!(huge.max_ctx, cfg.max_position_embeddings);
        assert!(huge.capped_by_model_max_ctx);
        assert!(huge.free_bytes > 0);

        // 가중치만으로 예산 초과 → fits=false, max_ctx=0, free=0.
        let tiny = Gemma4VramPlan::compute(&cfg, 1024, WEIGHTS[4], KvDtype::Int8);
        assert!(!tiny.fits);
        assert_eq!(tiny.max_ctx, 0);
        assert_eq!(tiny.free_bytes, 0);
        assert!(!tiny.supports_ctx(1));

        // KV Sharing(E4B/E2B)은 producer 층만 세므로 소비층 포함보다 작아야 한다.
        let e4 = Gemma4Config::from_json_str(CFG_E4B).unwrap();
        assert_eq!(e4.effective_kv_layers(), (20, 4));
        let e4_fp16 = Gemma4VramPlan::compute(&e4, 16384, WEIGHTS[3], KvDtype::Fp16);
        assert_eq!(e4_fp16.swa_kv_bytes, 20 * 512 * (2 * 2 * 256 * 2) as u64);
    }
}
