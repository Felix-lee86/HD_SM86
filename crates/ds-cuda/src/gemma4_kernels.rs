//! Gemma 4 sm_86 보조 커널 호스트 래퍼(`kernels/sm86/gemma4_*_sm86.cu`, 공용 `gemma4_common.cuh`).
//!
//! 커널 소스는 기능별 모듈([`GEMMA4_CUBIN_STEMS`])로 나뉘어 있고, `embedded_cubin(stem)`으로 각각
//! 독립 로드한다(`HD_CUBIN_DIR`가 설정되면 디스크 cubin이 우선 — Rust 재컴파일 없이 `.cu` 1개만 재빌드).
//! 호출부는 커널 이름만 넘기면 되며, 이름 → 모듈 라우팅은 [`Gemma4Kernels`]가 첫 조회 때 캐시한다.
//! 선형 투영(GEMM/GEMV/RHT)은 `qwen4_fitq_gpu`를 재사용하며, 이 모듈은
//! Gemma 4 고유 연산(RMSNorm·QK norm/RoPE·V unit norm·INT8 KV·SWA/Global
//! attention·GeGLU·router·MoE 누적·logit softcap)만 감싼다.

use std::collections::HashMap;
use std::ffi::c_void;
use std::sync::Mutex;

use crate::cubin_registry::embedded_cubin;
use crate::driver::{CudaDriver, CudaFunc, CudaModule, CudaStream};
use crate::gemma4_layout::kv_int8_meta_bytes;
use crate::qwen4_fitq_gpu::{packed_nw, rows_wpr};
use crate::qwen4_fitq_ref::FitqTier;

/// Gemma 4 커널 cubin 모듈 stem(= `kernels/sm86/<stem>.cu`). `Gemma4Kernels::load()`가 전부 로드한다.
/// 모듈 추가/삭제는 이 목록과 `kernels/sm86`의 `.cu` 파일만 맞추면 된다(커널 이름 라우팅은 자동).
pub const GEMMA4_CUBIN_STEMS: [&str; 11] = [
    "gemma4_decode_sm86",
    "gemma4_pk_sm86",
    "gemma4_p8_sm86",
    "gemma4_verify_sm86",
    "gemma4_fq2_sm86",
    "gemma4_prefill_sm86",
    "gemma4_imma_sm86",
    "gemma4_dflash_sm86",
    "gemma4_sparse_dec_sm86",
    "gemma4_gemm_sm86",
    "gemma4_vision_sm86",
];
/// SWA 어텐션 head_dim.
pub const GEMMA4_HEAD_DIM_SWA: usize = 256;
/// Global 어텐션 head_dim.
pub const GEMMA4_HEAD_DIM_GLOBAL: usize = 512;
/// Global p-RoPE 회전 쌍 수.
pub const GEMMA4_GLOBAL_ROT_PAIRS: usize = 64;
/// FWHT 회전 최대 폭(동적 smem 4*rot = 32 KiB, 기본 48 KiB 한도 내).
pub const GEMMA4_RHT_MAX_ROT: usize = 8192;
/// INT8 KV 양자화 블록 원소 수.
pub const GEMMA4_KV_QUANT_BLOCK: usize = 128;
/// router softmax/top-k 커널이 지원하는 최대 전문가 수(정적 smem 계약).
pub const GEMMA4_ROUTER_MAX_EXPERTS: usize = 256;
/// 워프 단위 커널(qk/vnorm/attention)의 블록당 워프 수.
pub const GEMMA4_WARP_GROUPS_PER_BLOCK: u32 = 4;
/// Split-KV(Flash-Decoding) 디코드 어텐션 고정 분할 수(그리드 y, CUDA Graph 고정 형상).
///
/// 1차 근거: 3090 SM 82개 × SM당 4워프 블록 최대 12개(1536 스레드) = 984블록이 1웨이브.
/// 26B/12B `n_q=16` → 16×32 = 512블록(0.52웨이브), 31B `n_q=32` → 1024블록(≈1.04웨이브).
/// 축약 커널은 분할 1개 = 레인 1개(워프 1개)라 32가 상한이다(`G4_ATTN_MAX_SPLITS`).
pub const GEMMA4_ATTN_SPLITS: usize = 32;
/// 원소별 커널 블록 스레드 수.
pub const GEMMA4_ELEM_BLOCK_THREADS: u32 = 256;
/// 워프 단위 커널 블록 스레드 수.
pub const GEMMA4_WARP_BLOCK_THREADS: u32 = 128;

pub const SYM_GEMMA4_RMSNORM_DIRECT_F32: &str = "gemma4_rmsnorm_direct_f32";
pub const SYM_GEMMA4_RMSNORM_RESIDUAL_SCALE_F32: &str = "gemma4_rmsnorm_residual_scale_f32";
pub const SYM_GEMMA4_VEC_ADD_F32: &str = "gemma4_vec_add_f32";
pub const SYM_GEMMA4_EMBED_SCALE_F32: &str = "gemma4_embed_scale_f32";
pub const SYM_GEMMA4_QK_NORM_ROPE_F32: &str = "gemma4_qk_norm_rope_f32";
pub const SYM_GEMMA4_V_UNIT_NORM_F32: &str = "gemma4_v_unit_norm_f32";
pub const SYM_GEMMA4_KV_APPEND_SWA_I8: &str = "gemma4_kv_append_swa_i8";
pub const SYM_GEMMA4_KV_APPEND_RAWWK_I8: &str = "gemma4_kv_append_rawwk_i8";
pub const SYM_GEMMA4_ATTN_SWA_DECODE_I8: &str = "gemma4_attn_swa_decode_i8";
pub const SYM_GEMMA4_ATTN_GLOBAL_RAWWK_DECODE_I8: &str =
    "gemma4_attn_global_rawwk_decode_i8";
pub const SYM_GEMMA4_ATTN_SPLITKV_REDUCE_F32: &str = "gemma4_attn_splitkv_reduce_f32";
pub const SYM_GEMMA4_GEGLU_F32: &str = "gemma4_geglu_f32";
pub const SYM_GEMMA4_GEGLU_INTERLEAVED_F32: &str = "gemma4_geglu_interleaved_f32";
pub const SYM_GEMMA4_ROUTER_PREP_F32: &str = "gemma4_router_prep_f32";
pub const SYM_GEMMA4_ROUTER_SOFTMAX_TOPK_F32: &str = "gemma4_router_softmax_topk_f32";
pub const SYM_GEMMA4_MOE_ACCUM_SLOT_F32: &str = "gemma4_moe_accum_slot_f32";
pub const SYM_GEMMA4_LOGIT_SOFTCAP_F32: &str = "gemma4_logit_softcap_f32";
pub const SYM_GEMMA4_RHT_OUT_F32: &str = "gemma4_rht_out_f32";
pub const SYM_GEMMA4_MOE_GU_POST_F32: &str = "gemma4_moe_gu_post_f32";
pub const SYM_GEMMA4_MOE_DN_REDUCE_F32: &str = "gemma4_moe_dn_reduce_f32";
pub const SYM_GEMMA4_MOE_GU_POST_R64_F32: &str = "gemma4_moe_gu_post_r64_f32";
pub const SYM_GEMMA4_MOE_GU_POST_R64_FQ2_F32: &str = "gemma4_moe_gu_post_r64_fq2_f32";
pub const SYM_GEMMA4_RESIDUAL_NORM_F32: &str = "gemma4_residual_norm_f32";
pub const SYM_GEMMA4_MOE_PRE_F32: &str = "gemma4_moe_pre_f32";
pub const SYM_GEMMA4_MOE_TAIL_F32: &str = "gemma4_moe_tail_f32";
pub const SYM_GEMMA4_QUANT_Q8B64_F32: &str = "gemma4_quant_q8b64_f32";
pub const SYM_GEMMA4_RHT_IN_Q8_F32: &str = "gemma4_rht_in_q8_f32";
/// HD-P3-B2 INT8 A8 활성 양자화 블록 원소 수(= dp4a GEMV 청크 폭).
pub const GEMMA4_A8_BLOCK: usize = 64;
/// `gemma4_p8_gemv_*` 정적 smem 스케일 배열 상한(`G4P8_MAX_CHUNKS`) → K ≤ 384·64.
pub const GEMMA4_A8_MAX_CHUNKS: usize = 384;
/// `gemma4_moe_dn_reduce_f32` 정적 smem `part[8][128]` 계약(최대 슬롯 수 = 블록 워프 수).
pub const GEMMA4_MOE_MAX_TOP_K: usize = 8;

/// Gemma 4 cubin 모듈 중 기본 디코드 경로 커널 심볼 목록(26개; 전체 172개는 모듈별 cubin에 있다).
pub const GEMMA4_KERNEL_SYMBOLS: [&str; 27] = [
    SYM_GEMMA4_RMSNORM_DIRECT_F32,
    SYM_GEMMA4_RMSNORM_RESIDUAL_SCALE_F32,
    SYM_GEMMA4_VEC_ADD_F32,
    SYM_GEMMA4_EMBED_SCALE_F32,
    SYM_GEMMA4_QK_NORM_ROPE_F32,
    SYM_GEMMA4_V_UNIT_NORM_F32,
    SYM_GEMMA4_KV_APPEND_SWA_I8,
    SYM_GEMMA4_KV_APPEND_RAWWK_I8,
    SYM_GEMMA4_ATTN_SWA_DECODE_I8,
    SYM_GEMMA4_ATTN_GLOBAL_RAWWK_DECODE_I8,
    SYM_GEMMA4_ATTN_SPLITKV_REDUCE_F32,
    SYM_GEMMA4_GEGLU_F32,
    SYM_GEMMA4_GEGLU_INTERLEAVED_F32,
    SYM_GEMMA4_ROUTER_PREP_F32,
    SYM_GEMMA4_ROUTER_SOFTMAX_TOPK_F32,
    SYM_GEMMA4_MOE_ACCUM_SLOT_F32,
    SYM_GEMMA4_LOGIT_SOFTCAP_F32,
    SYM_GEMMA4_RHT_OUT_F32,
    SYM_GEMMA4_MOE_GU_POST_F32,
    SYM_GEMMA4_MOE_DN_REDUCE_F32,
    SYM_GEMMA4_MOE_GU_POST_R64_F32,
    SYM_GEMMA4_MOE_GU_POST_R64_FQ2_F32,
    SYM_GEMMA4_RESIDUAL_NORM_F32,
    SYM_GEMMA4_MOE_PRE_F32,
    SYM_GEMMA4_MOE_TAIL_F32,
    SYM_GEMMA4_QUANT_Q8B64_F32,
    SYM_GEMMA4_RHT_IN_Q8_F32,
];

macro_rules! kargs {
    ($($a:ident),* $(,)?) => { [$( &$a as *const _ as *mut c_void ),*] };
}

pub(crate) use kargs;

/// 커널 1건의 런치 형상(순수 계산 결과).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Gemma4LaunchPlan {
    pub grid: [u32; 3],
    pub block: u32,
    pub smem: u32,
}

fn ensure_dim(name: &str, v: usize) -> Result<(), String> {
    if v == 0 {
        return Err(format!("{name}: 0은 허용되지 않는다"));
    }
    Ok(())
}

fn to_i32(name: &str, v: usize) -> Result<i32, String> {
    i32::try_from(v).map_err(|_| format!("{name}: {v}가 i32 범위를 넘는다"))
}

fn to_i64(name: &str, v: u64) -> Result<i64, String> {
    i64::try_from(v).map_err(|_| format!("{name}: {v}가 i64 범위를 넘는다"))
}

fn to_u32(name: &str, v: usize) -> Result<u32, String> {
    u32::try_from(v).map_err(|_| format!("{name}: {v}가 u32 범위를 넘는다"))
}

fn ceil_div(a: usize, b: usize) -> Result<usize, String> {
    if b == 0 {
        return Err("ceil_div: 분모 0".to_string());
    }
    a.checked_add(b - 1)
        .map(|v| v / b)
        .ok_or_else(|| "ceil_div: 오버플로".to_string())
}

fn check_device_ptr(name: &str, p: u64, align: u64) -> Result<(), String> {
    if p == 0 {
        return Err(format!("{name}: 디바이스 포인터가 0이다"));
    }
    if p % align != 0 {
        return Err(format!("{name}: 포인터 {p}가 {align}B 정렬이 아니다"));
    }
    Ok(())
}

fn check_opt_device_ptr(name: &str, p: u64, align: u64) -> Result<(), String> {
    if p != 0 && p % align != 0 {
        return Err(format!("{name}: 포인터 {p}가 {align}B 정렬이 아니다"));
    }
    Ok(())
}

fn check_f32_ptr(name: &str, p: u64) -> Result<(), String> {
    check_device_ptr(name, p, 4)
}

fn check_i32_ptr(name: &str, p: u64) -> Result<(), String> {
    check_device_ptr(name, p, 4)
}

fn check_bf16_ptr(name: &str, p: u64) -> Result<(), String> {
    check_device_ptr(name, p, 2)
}

fn check_kv_ptr(name: &str, p: u64) -> Result<(), String> {
    check_device_ptr(name, p, 16)
}

fn check_eps(eps: f32) -> Result<(), String> {
    if !eps.is_finite() || eps <= 0.0 {
        return Err(format!("eps {eps}는 유한한 양수여야 한다"));
    }
    Ok(())
}

fn checked_cell_bytes(meta_offset: u64, meta_elems: usize) -> Result<u64, String> {
    let meta = kv_int8_meta_bytes(meta_elems);
    meta_offset
        .checked_add(meta)
        .ok_or_else(|| "cell_bytes 계산 오버플로".to_string())
}

fn plan_elem256(n: usize, what: &str) -> Result<Gemma4LaunchPlan, String> {
    ensure_dim(what, n)?;
    let gx = to_u32("grid.x", ceil_div(n, 256)?)?;
    Ok(Gemma4LaunchPlan {
        grid: [gx, 1, 1],
        block: GEMMA4_ELEM_BLOCK_THREADS,
        smem: 0,
    })
}

fn plan_warps4(total_warps: usize, what: &str) -> Result<Gemma4LaunchPlan, String> {
    ensure_dim(what, total_warps)?;
    let gx = to_u32(
        "grid.x",
        ceil_div(total_warps, GEMMA4_WARP_GROUPS_PER_BLOCK as usize)?,
    )?;
    Ok(Gemma4LaunchPlan {
        grid: [gx, 1, 1],
        block: GEMMA4_WARP_BLOCK_THREADS,
        smem: 0,
    })
}

pub fn plan_rmsnorm_direct(m: usize, h: usize) -> Result<Gemma4LaunchPlan, String> {
    ensure_dim("M", m)?;
    ensure_dim("H", h)?;
    Ok(Gemma4LaunchPlan {
        grid: [to_u32("M", m)?, 1, 1],
        block: GEMMA4_ELEM_BLOCK_THREADS,
        smem: 0,
    })
}

pub fn plan_rmsnorm_residual_scale(m: usize, h: usize) -> Result<Gemma4LaunchPlan, String> {
    plan_rmsnorm_direct(m, h)
}

pub fn plan_qk_norm_rope(
    m: usize,
    n_heads: usize,
    head_dim: usize,
    rot_pairs: usize,
) -> Result<Gemma4LaunchPlan, String> {
    ensure_dim("M", m)?;
    ensure_dim("n_heads", n_heads)?;
    ensure_dim("head_dim", head_dim)?;
    if head_dim % 2 != 0 {
        return Err(format!("head_dim {head_dim}은 짝수여야 한다"));
    }
    if rot_pairs == 0 || rot_pairs > head_dim / 2 {
        return Err(format!(
            "rot_pairs {rot_pairs}가 1..={} 범위 밖이다",
            head_dim / 2
        ));
    }
    let total = m
        .checked_mul(n_heads)
        .ok_or_else(|| "M*n_heads 오버플로".to_string())?;
    plan_warps4(total, "M*n_heads")
}

pub fn plan_v_unit_norm(
    m: usize,
    n_kv: usize,
    head_dim: usize,
) -> Result<Gemma4LaunchPlan, String> {
    ensure_dim("M", m)?;
    ensure_dim("n_kv", n_kv)?;
    ensure_dim("head_dim", head_dim)?;
    let total = m
        .checked_mul(n_kv)
        .ok_or_else(|| "M*n_kv 오버플로".to_string())?;
    plan_warps4(total, "M*n_kv")
}

pub fn plan_kv_append_swa(
    m: usize,
    n_kv: usize,
    head_dim: usize,
    sliding_window: usize,
    cell_bytes: u64,
    v_offset: u64,
    meta_offset: u64,
) -> Result<Gemma4LaunchPlan, String> {
    ensure_dim("M", m)?;
    ensure_dim("n_kv", n_kv)?;
    ensure_dim("head_dim", head_dim)?;
    ensure_dim("sliding_window", sliding_window)?;
    let vec_elems = n_kv
        .checked_mul(head_dim)
        .ok_or_else(|| "vec_elems 오버플로".to_string())?;
    if vec_elems % GEMMA4_KV_QUANT_BLOCK != 0 {
        return Err(format!(
            "n_kv*head_dim {vec_elems}가 {GEMMA4_KV_QUANT_BLOCK}의 배수가 아니다"
        ));
    }
    let vec_blocks = vec_elems / GEMMA4_KV_QUANT_BLOCK;
    let expected_v = vec_elems as u64;
    let expected_meta = expected_v
        .checked_mul(2)
        .ok_or_else(|| "meta_offset 오버플로".to_string())?;
    if v_offset != expected_v {
        return Err(format!(
            "v_offset {v_offset} != [K] 정렬 계약 {expected_v}"
        ));
    }
    if meta_offset != expected_meta {
        return Err(format!(
            "meta_offset {meta_offset} != [K][V] 계약 {expected_meta}"
        ));
    }
    let expected_cell = checked_cell_bytes(meta_offset, vec_elems * 2)?;
    if cell_bytes != expected_cell {
        return Err(format!(
            "cell_bytes {cell_bytes} != [K][V][meta] 계약 {expected_cell}"
        ));
    }
    let gx = to_u32("grid.x", vec_blocks * 2)?;
    Ok(Gemma4LaunchPlan {
        grid: [gx, to_u32("M", m)?, 1],
        block: GEMMA4_WARP_BLOCK_THREADS,
        smem: 0,
    })
}

pub fn plan_kv_append_rawwk(
    m: usize,
    n_kv: usize,
    head_dim: usize,
    capacity: usize,
    cell_bytes: u64,
    meta_offset: u64,
) -> Result<Gemma4LaunchPlan, String> {
    ensure_dim("M", m)?;
    ensure_dim("n_kv", n_kv)?;
    ensure_dim("head_dim", head_dim)?;
    ensure_dim("capacity", capacity)?;
    let vec_elems = n_kv
        .checked_mul(head_dim)
        .ok_or_else(|| "vec_elems 오버플로".to_string())?;
    if vec_elems % GEMMA4_KV_QUANT_BLOCK != 0 {
        return Err(format!(
            "n_kv*head_dim {vec_elems}가 {GEMMA4_KV_QUANT_BLOCK}의 배수가 아니다"
        ));
    }
    if meta_offset != vec_elems as u64 {
        return Err(format!(
            "meta_offset {meta_offset} != raw 벡터 바이트 {}",
            vec_elems
        ));
    }
    let expected_cell = checked_cell_bytes(meta_offset, vec_elems)?;
    if cell_bytes != expected_cell {
        return Err(format!(
            "cell_bytes {cell_bytes} != [raw][meta] 계약 {expected_cell}"
        ));
    }
    let vec_blocks = vec_elems / GEMMA4_KV_QUANT_BLOCK;
    Ok(Gemma4LaunchPlan {
        grid: [to_u32("grid.x", vec_blocks)?, to_u32("M", m)?, 1],
        block: GEMMA4_WARP_BLOCK_THREADS,
        smem: 0,
    })
}

/// Split-KV 키 범위 기하(`g4_split_geom` CUDA 식과 1:1 동일).
///
/// 키 범위 `[lo, pos]`(SWA `window>0`: `lo = max(0, pos+1-window)`, Global `window=0`: `lo=0`)를
/// `chunk = ceil(n/n_splits)` 연속 청크로 나눈다. 반환 `(lo, chunk, n_active)`,
/// `n_active = ceil(n/chunk) <= n_splits`. 분할 `s`의 범위는 `[lo+s*chunk, min(lo+(s+1)*chunk, pos+1))`.
pub fn attn_split_geom(pos: usize, window: usize, n_splits: usize) -> (usize, usize, usize) {
    let lo = if window > 0 { (pos + 1).saturating_sub(window) } else { 0 };
    let n = pos - lo + 1;
    let chunk = n.div_ceil(n_splits);
    (lo, chunk, n.div_ceil(chunk))
}

/// Split-KV 부분합 버퍼 원소 수 `(partial_o, partial_ml)` = `(rows*n_q*S*head_dim, rows*n_q*S*2)`.
pub fn attn_partial_elems(rows: usize, n_q: usize, head_dim: usize) -> Option<(usize, usize)> {
    let tasks = rows.checked_mul(n_q)?.checked_mul(GEMMA4_ATTN_SPLITS)?;
    Some((tasks.checked_mul(head_dim)?, tasks.checked_mul(2)?))
}

/// 부분합 커널 공통 형상: grid=(M*n_q, GEMMA4_ATTN_SPLITS), block=128(정적 smem).
fn plan_splitkv_partial(m: usize, n_q: usize) -> Result<Gemma4LaunchPlan, String> {
    let total = m
        .checked_mul(n_q)
        .ok_or_else(|| "M*n_q 오버플로".to_string())?;
    Ok(Gemma4LaunchPlan {
        grid: [to_u32("grid.x", total)?, to_u32("splits", GEMMA4_ATTN_SPLITS)?, 1],
        block: GEMMA4_WARP_BLOCK_THREADS,
        smem: 0,
    })
}

/// Split-KV 축약: grid=(M*n_q), block=128. head_dim은 SWA/Global 계약값만 허용.
pub fn plan_attn_splitkv_reduce(
    m: usize,
    n_q: usize,
    head_dim: usize,
) -> Result<Gemma4LaunchPlan, String> {
    ensure_dim("M", m)?;
    ensure_dim("n_q", n_q)?;
    if head_dim != GEMMA4_HEAD_DIM_SWA && head_dim != GEMMA4_HEAD_DIM_GLOBAL {
        return Err(format!("head_dim {head_dim}는 256/512 계약이 아니다"));
    }
    let total = m
        .checked_mul(n_q)
        .ok_or_else(|| "M*n_q 오버플로".to_string())?;
    Ok(Gemma4LaunchPlan {
        grid: [to_u32("grid.x", total)?, 1, 1],
        block: GEMMA4_WARP_BLOCK_THREADS,
        smem: 0,
    })
}

pub fn plan_attn_swa_decode(
    m: usize,
    n_q: usize,
    n_kv: usize,
    sliding_window: usize,
    cell_bytes: u64,
    v_offset: u64,
    meta_offset: u64,
) -> Result<Gemma4LaunchPlan, String> {
    ensure_dim("M", m)?;
    ensure_dim("n_q", n_q)?;
    ensure_dim("n_kv", n_kv)?;
    ensure_dim("sliding_window", sliding_window)?;
    if n_q % n_kv != 0 {
        return Err(format!("n_q {n_q}가 n_kv {n_kv}로 나누어지지 않는다"));
    }
    let vec_elems = n_kv
        .checked_mul(GEMMA4_HEAD_DIM_SWA)
        .ok_or_else(|| "SWA KV 벡터 크기 오버플로".to_string())?;
    let expected_v = vec_elems as u64;
    let expected_meta = expected_v
        .checked_mul(2)
        .ok_or_else(|| "meta_offset 오버플로".to_string())?;
    if v_offset != expected_v {
        return Err(format!(
            "v_offset {v_offset} != SWA [K] 크기 {expected_v}"
        ));
    }
    if meta_offset != expected_meta {
        return Err(format!(
            "meta_offset {meta_offset} != SWA [K][V] 계약 {expected_meta}"
        ));
    }
    let expected_cell = checked_cell_bytes(meta_offset, vec_elems * 2)?;
    if cell_bytes != expected_cell {
        return Err(format!(
            "cell_bytes {cell_bytes} != SWA [K][V][meta] 계약 {expected_cell}"
        ));
    }
    plan_splitkv_partial(m, n_q)
}

pub fn plan_attn_global_rawwk_decode(
    m: usize,
    n_q: usize,
    n_kv: usize,
    cell_bytes: u64,
    meta_offset: u64,
) -> Result<Gemma4LaunchPlan, String> {
    ensure_dim("M", m)?;
    ensure_dim("n_q", n_q)?;
    ensure_dim("n_kv", n_kv)?;
    if n_q % n_kv != 0 {
        return Err(format!("n_q {n_q}가 n_kv {n_kv}로 나누어지지 않는다"));
    }
    let vec_elems = n_kv
        .checked_mul(GEMMA4_HEAD_DIM_GLOBAL)
        .ok_or_else(|| "Global KV 벡터 크기 오버플로".to_string())?;
    if meta_offset != vec_elems as u64 {
        return Err(format!(
            "meta_offset {meta_offset} != Global raw 벡터 바이트 {vec_elems}"
        ));
    }
    let expected_cell = checked_cell_bytes(meta_offset, vec_elems)?;
    if cell_bytes != expected_cell {
        return Err(format!(
            "cell_bytes {cell_bytes} != Global [raw][meta] 계약 {expected_cell}"
        ));
    }
    plan_splitkv_partial(m, n_q)
}

pub fn plan_geglu(n: usize) -> Result<Gemma4LaunchPlan, String> {
    plan_elem256(n, "n")
}

pub fn plan_geglu_interleaved(m: usize, inter: usize) -> Result<Gemma4LaunchPlan, String> {
    ensure_dim("M", m)?;
    ensure_dim("inter", inter)?;
    let gx = to_u32("grid.x", ceil_div(inter, 256)?)?;
    Ok(Gemma4LaunchPlan {
        grid: [gx, to_u32("M", m)?, 1],
        block: GEMMA4_ELEM_BLOCK_THREADS,
        smem: 0,
    })
}

pub fn plan_router_prep(m: usize, h: usize) -> Result<Gemma4LaunchPlan, String> {
    plan_rmsnorm_direct(m, h)
}

pub fn plan_router_softmax_topk(
    m: usize,
    num_experts: usize,
    top_k: usize,
) -> Result<Gemma4LaunchPlan, String> {
    ensure_dim("M", m)?;
    if num_experts == 0 || num_experts > GEMMA4_ROUTER_MAX_EXPERTS {
        return Err(format!(
            "num_experts {num_experts}가 1..={GEMMA4_ROUTER_MAX_EXPERTS} 범위 밖이다"
        ));
    }
    if top_k == 0 || top_k > num_experts {
        return Err(format!("top_k {top_k}가 1..={num_experts} 범위 밖이다"));
    }
    Ok(Gemma4LaunchPlan {
        grid: [to_u32("M", m)?, 1, 1],
        block: GEMMA4_WARP_BLOCK_THREADS,
        smem: 0,
    })
}

pub fn plan_moe_accum_slot(
    m: usize,
    h: usize,
    top_k: usize,
    slot_idx: usize,
) -> Result<Gemma4LaunchPlan, String> {
    ensure_dim("M", m)?;
    ensure_dim("H", h)?;
    ensure_dim("top_k", top_k)?;
    if slot_idx >= top_k {
        return Err(format!("slot_idx {slot_idx} >= top_k {top_k}"));
    }
    let gx = to_u32("grid.x", ceil_div(h, 256)?)?;
    Ok(Gemma4LaunchPlan {
        grid: [gx, to_u32("M", m)?, 1],
        block: GEMMA4_ELEM_BLOCK_THREADS,
        smem: 0,
    })
}

pub fn plan_logit_softcap(n: usize, cap: f32) -> Result<Gemma4LaunchPlan, String> {
    ensure_dim("n", n)?;
    if !cap.is_finite() || cap <= 0.0 {
        return Err(format!("cap {cap}는 유한한 양수여야 한다"));
    }
    plan_elem256(n, "n")
}

/// 범용 출력 역회전 런치 계획: `rot`는 2의 거듭제곱(2..=8192), `N % rot == 0`.
pub fn plan_rht_out(m: usize, n: usize, rot: usize) -> Result<Gemma4LaunchPlan, String> {
    ensure_dim("M", m)?;
    ensure_dim("N", n)?;
    if rot < 2 || !rot.is_power_of_two() || rot > GEMMA4_RHT_MAX_ROT || n % rot != 0 {
        return Err(format!(
            "rht_out: rot {rot}/N {n} 부적합(2의 거듭제곱 2..={GEMMA4_RHT_MAX_ROT}, N%rot==0)"
        ));
    }
    Ok(Gemma4LaunchPlan {
        grid: [to_u32("N/rot", n / rot)?, to_u32("M", m)?, 1],
        block: (rot / 2).clamp(32, 1024) as u32,
        smem: (rot * 4) as u32,
    })
}

/// `gemma4_moe_gu_post_f32` 런치: grid = top_k, block = 256, 동적 smem = 3·inter·4 B.
///
/// `rot_out`은 `2·inter`, `rot_in`은 `inter`를 나누는 2의 거듭제곱(2..=inter)이어야 한다.
/// HD-P3-B 워프 분해 gate_up 후처리 형상(rot_out = rot_in = 64, I % 64 == 0일 때만): 워프 = (슬롯, 64청크),
/// 블록 4워프. 그 외 형상은 `None`(기존 슬롯당 1블록 커널).
pub fn plan_moe_gu_post_r64(top_k: usize, inter: usize, rot_out: usize, rot_in: usize) -> Option<Gemma4LaunchPlan> {
    if rot_out != 64 || rot_in != 64 || inter == 0 || inter % 64 != 0 || top_k == 0 {
        return None;
    }
    let warps = top_k.checked_mul(inter / 64)?;
    Some(Gemma4LaunchPlan {
        grid: [u32::try_from(warps.div_ceil(4)).ok()?, 1, 1],
        block: GEMMA4_WARP_BLOCK_THREADS,
        smem: 0,
    })
}

pub fn plan_moe_gu_post(
    top_k: usize,
    inter: usize,
    rot_out: usize,
    rot_in: usize,
) -> Result<Gemma4LaunchPlan, String> {
    ensure_dim("top_k", top_k)?;
    ensure_dim("inter", inter)?;
    if top_k > GEMMA4_MOE_MAX_TOP_K {
        return Err(format!("moe_gu_post: top_k {top_k} > {GEMMA4_MOE_MAX_TOP_K}"));
    }
    let ok = |rot: usize, n: usize| rot >= 2 && rot.is_power_of_two() && n % rot == 0;
    if !ok(rot_out, 2 * inter) || !ok(rot_in, inter) {
        return Err(format!(
            "moe_gu_post: rot_out {rot_out}/2I {} 또는 rot_in {rot_in}/I {inter} 부적합(2의 거듭제곱 약수)",
            2 * inter
        ));
    }
    let smem = inter
        .checked_mul(12)
        .filter(|&b| b <= 48 * 1024)
        .ok_or_else(|| format!("moe_gu_post: smem 3·{inter}·4 B > 48 KiB"))?;
    Ok(Gemma4LaunchPlan {
        grid: [to_u32("top_k", top_k)?, 1, 1],
        block: GEMMA4_ELEM_BLOCK_THREADS,
        smem: smem as u32,
    })
}

/// `gemma4_moe_dn_reduce_f32` 런치: grid = H/128, block = 256(워프 = 슬롯, top_k ≤ 8).
pub fn plan_moe_dn_reduce(h: usize, top_k: usize) -> Result<Gemma4LaunchPlan, String> {
    ensure_dim("H", h)?;
    ensure_dim("top_k", top_k)?;
    if top_k > GEMMA4_MOE_MAX_TOP_K || h % 128 != 0 {
        return Err(format!(
            "moe_dn_reduce: top_k {top_k} ≤ {GEMMA4_MOE_MAX_TOP_K}, H {h} % 128 == 0 필요"
        ));
    }
    Ok(Gemma4LaunchPlan {
        grid: [to_u32("H/128", h / 128)?, 1, 1],
        block: GEMMA4_ELEM_BLOCK_THREADS,
        smem: 0,
    })
}

// ───────────────────────────── HD-P3-B packed M=1 비동기 GEMV ─────────────────────────────

/// `gemma4_pk_gemv_<tier>_w<nw>`(nw ∈ {8,16,32}) 심볼.
pub fn pk_gemv_symbol(tier: FitqTier, nw: usize) -> Result<String, String> {
    if !matches!(nw, 8 | 16 | 32) {
        return Err(format!("pk_gemv: nw {nw}는 8/16/32만 지원"));
    }
    Ok(format!("gemma4_pk_gemv_{}_w{nw}", tier.code()))
}

/// `gemma4_pk_moe_{gu,dn}_w<nw>`(gu: nw ∈ {4,8,16}, dn: nw ∈ {2,4,8,16}) 심볼.
pub fn pk_moe_symbol(shared_x: bool, nw: usize) -> Result<String, String> {
    let ok = if shared_x { matches!(nw, 4 | 8 | 16) } else { matches!(nw, 2 | 4 | 8 | 16) };
    if !ok {
        return Err(format!("pk_moe: shared {shared_x} nw {nw} 미지원"));
    }
    Ok(format!("gemma4_pk_moe_{}_w{nw}", if shared_x { "gu" } else { "dn" }))
}

/// packed M=1 GEMV 런치 형상: grid (N/16, slots), block nw·32, 정적 smem만 사용.
pub fn plan_pk_gemv(n: usize, k: usize, nw: usize, slots: usize) -> Result<Gemma4LaunchPlan, String> {
    ensure_dim("n", n)?;
    ensure_dim("k", k)?;
    ensure_dim("slots", slots)?;
    if n % 16 != 0 || k % 16 != 0 {
        return Err(format!("pk_gemv: N {n}/K {k}는 16의 배수여야 한다"));
    }
    Ok(Gemma4LaunchPlan {
        grid: [to_u32("N/16", n / 16)?, to_u32("slots", slots)?, 1],
        block: to_u32("nw*32", nw * 32)?,
        smem: 0,
    })
}

// ───────────────────────────── HD-P3-B2 INT8 A8 dp4a packed GEMV ─────────────────────────────

/// `gemma4_p8_gemv_<tier>_w<nw>`(nw ∈ {8,16,32}) 심볼.
pub fn p8_gemv_symbol(tier: FitqTier, nw: usize) -> Result<String, String> {
    if !matches!(nw, 8 | 16 | 32) {
        return Err(format!("p8_gemv: nw {nw}는 8/16/32만 지원"));
    }
    Ok(format!("gemma4_p8_gemv_{}_w{nw}", tier.code()))
}

/// `gemma4_p8_moe_{gu,dn}_w<nw>`(gu: nw ∈ {4,8,16}, dn: nw ∈ {2,4,8,16}) 심볼.
pub fn p8_moe_symbol(shared_x: bool, nw: usize) -> Result<String, String> {
    pk_moe_symbol(shared_x, nw).map(|s| s.replacen("gemma4_pk_moe_", "gemma4_p8_moe_", 1))
}

/// A8 경로 K 계약: 64의 배수, 청크 수 ≤ [`GEMMA4_A8_MAX_CHUNKS`].
pub fn a8_k_supported(k: usize) -> bool {
    k > 0 && k % GEMMA4_A8_BLOCK == 0 && k / GEMMA4_A8_BLOCK <= GEMMA4_A8_MAX_CHUNKS
}

/// `gemma4_quant_q8b64_f32` 런치: grid = ceil(K/64 / 8), block = 256(워프 = 64원소 블록).
pub fn plan_quant_q8b64(k: usize, rows: usize) -> Result<Gemma4LaunchPlan, String> {
    ensure_dim("rows", rows)?;
    let total = k.checked_mul(rows).ok_or("quant_q8b64: K·rows 오버플로")?;
    if !a8_k_supported(k) {
        return Err(format!("quant_q8b64: K {k}는 64의 배수·≤{} 필요", GEMMA4_A8_BLOCK * GEMMA4_A8_MAX_CHUNKS));
    }
    Ok(Gemma4LaunchPlan {
        grid: [to_u32("blocks", ceil_div(total / GEMMA4_A8_BLOCK, 8)?)?, 1, 1],
        block: GEMMA4_ELEM_BLOCK_THREADS,
        smem: 0,
    })
}

/// HD-P3-B 융합 norm 커널 동적 smem(`bufs`·H f32, 기본 48 KiB 한도).
pub fn fused_norm_smem(h: usize, bufs: usize) -> Result<u32, String> {
    let b = h.checked_mul(4 * bufs).filter(|&b| b <= 48 * 1024).ok_or_else(|| {
        format!("fused norm: smem {bufs}·{h}·4 B > 48 KiB")
    })?;
    to_u32("smem", b)
}

const DECODE_STEM: &str = "gemma4_decode_sm86";
const ARGMAX_S1: &str = "gemma4_argmax_s1_f32";
const ARGMAX_S2: &str = "gemma4_argmax_s2_f32";
const POLICY_ARGMAX_S2: &str = "gemma4_argmax_s2_suppressed_v1_f32";
const POLICY_MASK: &str = "gemma4_suppress_logits_f32";
const ARGMAX_S2_PARAMS: &[(usize, usize)] = &[(0, 8), (8, 8), (16, 8), (24, 4), (28, 4)];

fn decode_abi_error(detail: &str) -> String {
    format!("incompatible {DECODE_STEM}.cubin: {detail}. Rebuild the decode cubin from matching sources \
             for your GPU, or remove HD_CUBIN_DIR and rebuild the host without DS_CUBIN_DIR")
}

fn validate_decode_kernel(
    module: &CudaModule<'_>,
    symbol: &str,
    params: &[(usize, usize)],
    compiled_with_host: bool,
) -> Result<(), String> {
    module.function(symbol).map_err(|e| decode_abi_error(&format!("{symbol}: {e}")))?
        .validate_param_layout(params, compiled_with_host)
        .map_err(|e| decode_abi_error(&format!("{symbol}: {e}")))
}

/// 커널 모듈 + 안전 런치 래퍼. 모든 포인터 인자는 디바이스 주소(`u64`)다.
pub struct Gemma4Kernels<'d> {
    /// 로드된 cubin 모듈(`load()` = [`GEMMA4_CUBIN_STEMS`] 전부, `load_module()` = 1개).
    modules: Vec<CudaModule<'d>>,
    /// 커널 이름 → `modules` 인덱스. 첫 조회 때 채우는 라우팅 캐시(이름이 곧 라우팅 키).
    routes: Mutex<HashMap<String, usize>>,
    suppression_abi: Result<(), String>,
    /// HD-P3-B3: 단일 블록 norm·라우터 완전 전개판(`*_n{11,15,21}`, `gemma4_router_topk_e128`) 사용
    /// (`HD_FASTNORM`, 기본 ON). 원판과 비트 동일하다.
    fast: bool,
}

/// 커널 이름의 모듈 인덱스: 캐시 적중이면 그대로, 아니면 `has(i)`가 참인 첫 모듈을 찾아 캐시에 넣는다.
fn resolve_route(
    routes: &mut HashMap<String, usize>,
    n_modules: usize,
    name: &str,
    mut has: impl FnMut(usize) -> bool,
) -> Option<usize> {
    if let Some(&i) = routes.get(name) {
        return Some(i);
    }
    let i = (0..n_modules).find(|&i| has(i))?;
    routes.insert(name.to_owned(), i);
    Some(i)
}

/// `H = 256·NI` 완전 전개판이 있는 NI(26B 2816 → 11, 12B 3840 → 15, 31B 5376 → 21).
pub fn fast_norm_ni(h: usize) -> Option<usize> {
    (h % 256 == 0).then_some(h / 256).filter(|ni| matches!(ni, 11 | 15 | 21))
}

impl<'d> Gemma4Kernels<'d> {
    /// Gemma 4 cubin 모듈 전부([`GEMMA4_CUBIN_STEMS`])를 로드한다. mock 빌드(nvcc 없음)면 오류.
    /// `HD_CUBIN_DIR/<stem>.cubin`이 있으면 내장 cubin 대신 그 파일을 쓴다.
    pub fn load(driver: &'d CudaDriver) -> Result<Self, String> {
        Self::load_modules(driver, &GEMMA4_CUBIN_STEMS)
    }

    /// cubin 1개(`dflash2`·`embed_lmhead`·`qwen4_prefill_sm86` 등 공용 모듈)를 같은 래퍼로 로드한다.
    pub(crate) fn load_module(driver: &'d CudaDriver, stem: &str) -> Result<Self, String> {

        Self::load_modules(driver, &[stem])
    }

    fn load_modules(driver: &'d CudaDriver, stems: &[&str]) -> Result<Self, String> {
        let mut modules = Vec::with_capacity(stems.len());
        let mut routes = HashMap::new();
        let mut suppression_abi = Err(decode_abi_error("generation suppression needs the decode module"));
        for &stem in stems {
            let image = embedded_cubin(stem).ok_or_else(|| {
                format!(
                    "내장 cubin `{stem}`이 없다(mock 빌드: nvcc 필요, DS_CUBIN_DIR 또는 HD_CUBIN_DIR 지정)"
                )
            })?;
            let module = driver.module_load_data(image)
                .map_err(|e| format!("cubin 모듈 `{stem}` 로드 실패: {e}"))?;
            if stem == DECODE_STEM {
                let compiled_with_host = option_env!("HD_SM86_PREBUILT").is_none()
                    && crate::cubin_registry::EMBEDDED_CUBINS.iter().any(|&(name, bytes)| {
                        name == stem && std::ptr::eq(bytes, image)
                    });
                validate_decode_kernel(&module, ARGMAX_S1,
                    &[(0, 8), (8, 4), (12, 4), (16, 8), (24, 8), (32, 4)], compiled_with_host)?;
                validate_decode_kernel(&module, ARGMAX_S2, ARGMAX_S2_PARAMS, compiled_with_host)?;
                routes.extend([ARGMAX_S1, ARGMAX_S2].map(|name| (name.to_owned(), modules.len())));
                suppression_abi = validate_decode_kernel(&module, POLICY_ARGMAX_S2,
                    ARGMAX_S2_PARAMS, compiled_with_host)
                    .and_then(|()| validate_decode_kernel(&module, POLICY_MASK,
                        &[(0, 8), (8, 4), (16, 8), (24, 4)], compiled_with_host));
                if suppression_abi.is_ok() {
                    routes.extend([POLICY_ARGMAX_S2, POLICY_MASK].map(|name| (name.to_owned(), modules.len())));
                }
            }
            modules.push(module);
        }
        let fast = !matches!(
            std::env::var("HD_FASTNORM").ok().as_deref().map(str::trim),
            Some("0") | Some("off") | Some("false")
        );
        Ok(Self { modules, routes: Mutex::new(routes), suppression_abi, fast })
    }

    pub(crate) fn require_suppression_abi(&self) -> Result<(), String> {
        self.suppression_abi.as_ref().copied().map_err(Clone::clone)
    }

    /// 커널 이름으로 소속 모듈의 함수를 조회한다(첫 조회 때 모듈을 찾아 라우팅 캐시에 기록).
    fn function(&self, name: &str) -> Result<CudaFunc<'_, 'd>, String> {
        let idx = {
            let mut routes = self.routes.lock().unwrap_or_else(|e| e.into_inner());
            resolve_route(&mut routes, self.modules.len(), name, |i| self.modules[i].function(name).is_ok())
        }
        .ok_or_else(|| format!("{name} 조회 실패: 로드된 cubin {}개 어디에도 없다", self.modules.len()))?;
        self.modules[idx].function(name).map_err(|e| format!("{name} 조회 실패: {e}"))
    }

    pub(crate) unsafe fn launch(
        &self,
        name: &str,
        plan: Gemma4LaunchPlan,
        stream: &CudaStream<'_>,
        params: &mut [*mut c_void],
    ) -> Result<(), String> {
        let f = self.function(name)?;
        if plan.smem > 48 * 1024 {
            f.set_max_dynamic_smem(plan.smem as i32).map_err(|e| format!("{name} 동적 smem {} B 설정 실패: {e}", plan.smem))?;
        }
        f.launch_raw(
            plan.grid,
            [plan.block, 1, 1],
            plan.smem,
            stream,
            params.as_mut_ptr(),
            std::ptr::null_mut(),
        )
        .map_err(|e| format!("{name} launch 실패: {e}"))
    }

    pub fn rmsnorm_direct(
        &self,
        stream: &CudaStream<'_>,
        x: u64,
        w_bf16: u64,
        y: u64,
        m: usize,
        h: usize,
        eps: f32,
    ) -> Result<(), String> {
        let plan = plan_rmsnorm_direct(m, h)?;
        check_eps(eps)?;
        check_f32_ptr("x", x)?;
        check_bf16_ptr("w_bf16", w_bf16)?;
        check_f32_ptr("y", y)?;
        let (mi, hi) = (to_i32("M", m)?, to_i32("H", h)?);
        let mut p = kargs![x, w_bf16, y, mi, hi, eps];
        unsafe { self.launch(SYM_GEMMA4_RMSNORM_DIRECT_F32, plan, stream, &mut p) }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn rmsnorm_residual_scale(
        &self,
        stream: &CudaStream<'_>,
        x: u64,
        w_bf16: u64,
        res: u64,
        layer_scalar_bf16_opt: u64,
        out: u64,
        m: usize,
        h: usize,
        eps: f32,
    ) -> Result<(), String> {
        let plan = plan_rmsnorm_residual_scale(m, h)?;
        check_eps(eps)?;
        check_f32_ptr("x", x)?;
        check_bf16_ptr("w_bf16", w_bf16)?;
        check_f32_ptr("res", res)?;
        check_opt_device_ptr("layer_scalar_bf16_opt", layer_scalar_bf16_opt, 2)?;
        check_f32_ptr("out", out)?;
        let (mi, hi) = (to_i32("M", m)?, to_i32("H", h)?);
        let mut p = kargs![x, w_bf16, res, layer_scalar_bf16_opt, out, mi, hi, eps];
        unsafe {
            self.launch(
                SYM_GEMMA4_RMSNORM_RESIDUAL_SCALE_F32,
                plan,
                stream,
                &mut p,
            )
        }
    }

    /// HD-P3-B: `out = (res + rmsnorm(x)·w)·scale` 후 `w2_opt != 0`이면 `y2 = rmsnorm(out)·w2`
    /// (= `rmsnorm_residual_scale` → `rmsnorm_direct`, 비트 동일, M=1). `res`/`out`은 같아도 된다.
    #[allow(clippy::too_many_arguments)]
    pub fn residual_norm(
        &self,
        stream: &CudaStream<'_>,
        x: u64,
        w_bf16: u64,
        res: u64,
        layer_scalar_bf16_opt: u64,
        out: u64,
        w2_bf16_opt: u64,
        y2: u64,
        h: usize,
        eps: f32,
        rows: usize,
    ) -> Result<(), String> {
        let plan = plan_rmsnorm_direct(rows, h)?;
        check_eps(eps)?;
        check_f32_ptr("x", x)?;
        check_bf16_ptr("w_bf16", w_bf16)?;
        check_f32_ptr("res", res)?;
        check_opt_device_ptr("layer_scalar_bf16_opt", layer_scalar_bf16_opt, 2)?;
        check_f32_ptr("out", out)?;
        check_opt_device_ptr("w2_bf16_opt", w2_bf16_opt, 2)?;
        if w2_bf16_opt != 0 {
            check_f32_ptr("y2", y2)?;
        }
        let hi = to_i32("H", h)?;
        let mut p = kargs![x, w_bf16, res, layer_scalar_bf16_opt, out, w2_bf16_opt, y2, hi, eps];
        if let Some(ni) = fast_norm_ni(h).filter(|_| self.fast) {
            let name = format!("gemma4_residual_norm_n{ni}");
            return unsafe { self.launch(&name, plan, stream, &mut p) };
        }
        let plan = Gemma4LaunchPlan { smem: fused_norm_smem(h, 1)?, ..plan };
        unsafe { self.launch(SYM_GEMMA4_RESIDUAL_NORM_F32, plan, stream, &mut p) }
    }

    /// HD-P3-B 26B MoE 전단 융합: `branch = rmsnorm(dense_out)·w_pf1`, `router_in = router_prep(x)`,
    /// `dense_out ← rmsnorm(x)·w_pre2`(전문가 입력, 제자리). 원 3커널과 비트 동일.
    #[allow(clippy::too_many_arguments)]
    pub fn moe_pre(
        &self,
        stream: &CudaStream<'_>,
        dense_out_expert_in: u64,
        x: u64,
        w_pf1: u64,
        router_scale: u64,
        w_pre2: u64,
        branch: u64,
        router_in: u64,
        h: usize,
        eps: f32,
        rows: usize,
    ) -> Result<(), String> {
        let plan = plan_rmsnorm_direct(rows, h)?;
        check_eps(eps)?;
        for (n, p) in [("dense_out_expert_in", dense_out_expert_in), ("x", x), ("branch", branch), ("router_in", router_in)] {
            check_f32_ptr(n, p)?;
        }
        for (n, p) in [("w_pf1", w_pf1), ("router_scale", router_scale), ("w_pre2", w_pre2)] {
            check_bf16_ptr(n, p)?;
        }
        let hi = to_i32("H", h)?;
        let mut p = kargs![dense_out_expert_in, x, w_pf1, router_scale, w_pre2, branch, router_in, hi, eps];
        if let Some(ni) = fast_norm_ni(h).filter(|_| self.fast) {
            let name = format!("gemma4_moe_pre_n{ni}");
            return unsafe { self.launch(&name, plan, stream, &mut p) };
        }
        unsafe { self.launch(SYM_GEMMA4_MOE_PRE_F32, plan, stream, &mut p) }
    }

    /// HD-P3-B 26B MoE 후단 융합: `branch += rmsnorm(moe)·w_pf2`, `x = (x + rmsnorm(branch)·w_pf)·scale`,
    /// `w_next_opt != 0`이면 `y_next = rmsnorm(x)·w_next`. 원 3~4커널과 비트 동일.
    #[allow(clippy::too_many_arguments)]
    pub fn moe_tail(
        &self,
        stream: &CudaStream<'_>,
        moe: u64,
        w_pf2: u64,
        branch: u64,
        w_pf: u64,
        layer_scalar_bf16_opt: u64,
        x: u64,
        w_next_opt: u64,
        y_next: u64,
        h: usize,
        eps: f32,
        rows: usize,
    ) -> Result<(), String> {
        let plan = plan_rmsnorm_direct(rows, h)?;
        check_eps(eps)?;
        for (n, p) in [("moe", moe), ("branch", branch), ("x", x)] {
            check_f32_ptr(n, p)?;
        }
        check_bf16_ptr("w_pf2", w_pf2)?;
        check_bf16_ptr("w_pf", w_pf)?;
        check_opt_device_ptr("layer_scalar_bf16_opt", layer_scalar_bf16_opt, 2)?;
        check_opt_device_ptr("w_next_opt", w_next_opt, 2)?;
        if w_next_opt != 0 {
            check_f32_ptr("y_next", y_next)?;
        }
        let hi = to_i32("H", h)?;
        let mut p = kargs![moe, w_pf2, branch, w_pf, layer_scalar_bf16_opt, x, w_next_opt, y_next, hi, eps];
        if let Some(ni) = fast_norm_ni(h).filter(|_| self.fast) {
            let name = format!("gemma4_moe_tail_n{ni}");
            return unsafe { self.launch(&name, plan, stream, &mut p) };
        }
        let plan = Gemma4LaunchPlan { smem: fused_norm_smem(h, 2)?, ..plan };
        unsafe { self.launch(SYM_GEMMA4_MOE_TAIL_F32, plan, stream, &mut p) }
    }

    pub fn vec_add(
        &self,
        stream: &CudaStream<'_>,
        a: u64,
        b: u64,
        out: u64,
        n: usize,
    ) -> Result<(), String> {
        let plan = plan_elem256(n, "n")?;
        check_f32_ptr("a", a)?;
        check_f32_ptr("b", b)?;
        check_f32_ptr("out", out)?;
        let ni = to_i32("n", n)?;
        let mut p = kargs![a, b, out, ni];
        unsafe { self.launch(SYM_GEMMA4_VEC_ADD_F32, plan, stream, &mut p) }
    }

    pub fn embed_scale(
        &self,
        stream: &CudaStream<'_>,
        x: u64,
        out: u64,
        n: usize,
        scale: f32,
    ) -> Result<(), String> {
        let plan = plan_elem256(n, "n")?;
        if !scale.is_finite() {
            return Err(format!("scale {scale}가 유한하지 않다"));
        }
        check_f32_ptr("x", x)?;
        check_f32_ptr("out", out)?;
        let ni = to_i32("n", n)?;
        let mut p = kargs![x, out, ni, scale];
        unsafe { self.launch(SYM_GEMMA4_EMBED_SCALE_F32, plan, stream, &mut p) }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn qk_norm_rope(
        &self,
        stream: &CudaStream<'_>,
        qk: u64,
        norm_w_bf16: u64,
        cos_compact: u64,
        sin_compact: u64,
        positions: u64,
        m: usize,
        n_heads: usize,
        head_dim: usize,
        rot_pairs: usize,
        eps: f32,
    ) -> Result<(), String> {
        let plan = plan_qk_norm_rope(m, n_heads, head_dim, rot_pairs)?;
        check_eps(eps)?;
        check_f32_ptr("qk", qk)?;
        check_bf16_ptr("norm_w_bf16", norm_w_bf16)?;
        check_f32_ptr("cos_compact", cos_compact)?;
        check_f32_ptr("sin_compact", sin_compact)?;
        check_i32_ptr("positions", positions)?;
        let (mi, nhi, hdi, rpi) = (
            to_i32("M", m)?,
            to_i32("n_heads", n_heads)?,
            to_i32("head_dim", head_dim)?,
            to_i32("rot_pairs", rot_pairs)?,
        );
        let mut p = kargs![
            qk,
            norm_w_bf16,
            cos_compact,
            sin_compact,
            positions,
            mi,
            nhi,
            hdi,
            rpi,
            eps
        ];
        unsafe { self.launch(SYM_GEMMA4_QK_NORM_ROPE_F32, plan, stream, &mut p) }
    }

    pub fn v_unit_norm(
        &self,
        stream: &CudaStream<'_>,
        v: u64,
        m: usize,
        n_kv: usize,
        head_dim: usize,
        eps: f32,
    ) -> Result<(), String> {
        let plan = plan_v_unit_norm(m, n_kv, head_dim)?;
        check_eps(eps)?;
        check_f32_ptr("v", v)?;
        let (mi, nki, hdi) = (
            to_i32("M", m)?,
            to_i32("n_kv", n_kv)?,
            to_i32("head_dim", head_dim)?,
        );
        let mut p = kargs![v, mi, nki, hdi, eps];
        unsafe { self.launch(SYM_GEMMA4_V_UNIT_NORM_F32, plan, stream, &mut p) }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn kv_append_swa_i8(
        &self,
        stream: &CudaStream<'_>,
        k_f32: u64,
        v_f32: u64,
        kv_slot_base: u64,
        positions: u64,
        m: usize,
        n_kv: usize,
        head_dim: usize,
        sliding_window: usize,
        cell_bytes: u64,
        v_offset: u64,
        meta_offset: u64,
    ) -> Result<(), String> {
        let plan = plan_kv_append_swa(
            m,
            n_kv,
            head_dim,
            sliding_window,
            cell_bytes,
            v_offset,
            meta_offset,
        )?;
        check_f32_ptr("k_f32", k_f32)?;
        check_f32_ptr("v_f32", v_f32)?;
        check_kv_ptr("kv_slot_base", kv_slot_base)?;
        check_i32_ptr("positions", positions)?;
        let (mi, nki, hdi, swi) = (
            to_i32("M", m)?,
            to_i32("n_kv", n_kv)?,
            to_i32("head_dim", head_dim)?,
            to_i32("sliding_window", sliding_window)?,
        );
        let (cb, vo, mo) = (
            to_i64("cell_bytes", cell_bytes)?,
            to_i64("v_offset", v_offset)?,
            to_i64("meta_offset", meta_offset)?,
        );
        let mut p = kargs![
            k_f32,
            v_f32,
            kv_slot_base,
            positions,
            mi,
            nki,
            hdi,
            swi,
            cb,
            vo,
            mo
        ];
        unsafe { self.launch(SYM_GEMMA4_KV_APPEND_SWA_I8, plan, stream, &mut p) }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn kv_append_rawwk_i8(
        &self,
        stream: &CudaStream<'_>,
        raw_k_f32: u64,
        kv_slot_base: u64,
        positions: u64,
        m: usize,
        n_kv: usize,
        head_dim: usize,
        capacity: usize,
        cell_bytes: u64,
        meta_offset: u64,
    ) -> Result<(), String> {
        let plan = plan_kv_append_rawwk(m, n_kv, head_dim, capacity, cell_bytes, meta_offset)?;
        check_f32_ptr("raw_k_f32", raw_k_f32)?;
        check_kv_ptr("kv_slot_base", kv_slot_base)?;
        check_i32_ptr("positions", positions)?;
        let (mi, nki, hdi, capi) = (
            to_i32("M", m)?,
            to_i32("n_kv", n_kv)?,
            to_i32("head_dim", head_dim)?,
            to_i32("capacity", capacity)?,
        );
        let (cb, mo) = (
            to_i64("cell_bytes", cell_bytes)?,
            to_i64("meta_offset", meta_offset)?,
        );
        let mut p = kargs![
            raw_k_f32,
            kv_slot_base,
            positions,
            mi,
            nki,
            hdi,
            capi,
            cb,
            mo
        ];
        unsafe { self.launch(SYM_GEMMA4_KV_APPEND_RAWWK_I8, plan, stream, &mut p) }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn attn_swa_decode_i8(
        &self,
        stream: &CudaStream<'_>,
        q_f32: u64,
        kv_slot_base: u64,
        partial: (u64, u64),
        out_f32: u64,
        positions: u64,
        m: usize,
        n_q: usize,
        n_kv: usize,
        sliding_window: usize,
        capacity: usize,
        cell_bytes: u64,
        v_offset: u64,
        meta_offset: u64,
    ) -> Result<(), String> {
        let plan = plan_attn_swa_decode(
            m,
            n_q,
            n_kv,
            sliding_window,
            cell_bytes,
            v_offset,
            meta_offset,
        )?;
        check_f32_ptr("q_f32", q_f32)?;
        check_kv_ptr("kv_slot_base", kv_slot_base)?;
        let (po, pml) = partial;
        check_f32_ptr("partial_o", po)?;
        check_f32_ptr("partial_ml", pml)?;
        check_f32_ptr("out_f32", out_f32)?;
        check_i32_ptr("positions", positions)?;
        let (mi, nqi, nki, swi, nsi) = (
            to_i32("M", m)?,
            to_i32("n_q", n_q)?,
            to_i32("n_kv", n_kv)?,
            to_i32("sliding_window", sliding_window)?,
            to_i32("splits", GEMMA4_ATTN_SPLITS)?,
        );
        let (cb, vo, mo) = (
            to_i64("cell_bytes", cell_bytes)?,
            to_i64("v_offset", v_offset)?,
            to_i64("meta_offset", meta_offset)?,
        );
        let cap = to_i32("capacity", capacity)?;
        let mut p = kargs![
            q_f32,
            kv_slot_base,
            po,
            pml,
            positions,
            mi,
            nqi,
            nki,
            swi,
            cap,
            nsi,
            cb,
            vo,
            mo
        ];
        unsafe { self.launch(SYM_GEMMA4_ATTN_SWA_DECODE_I8, plan, stream, &mut p)? };
        self.attn_splitkv_reduce(stream, partial, out_f32, positions, m, n_q, GEMMA4_HEAD_DIM_SWA, sliding_window)
    }

    /// HD-SURG-1: 64블록 2-Pass GPU argmax(`gemma4_argmax_s1_f32` + `gemma4_argmax_s2_f32`).
    /// `out_ids`는 `m*4` B, `part_v`는 `m*64*4` B, `part_i`는 `m*64*4` B(전부 4B 정렬).
    #[allow(clippy::too_many_arguments)]
    pub fn argmax_2pass(
        &self,
        stream: &CudaStream<'_>,
        logits: u64,
        ld: u32,
        vocab: u32,
        out_ids: u64,
        part_v: u64,
        part_i: u64,
        m: usize,
    ) -> Result<(), String> {
        self.argmax_2pass_impl(stream, logits, ld, vocab, out_ids, part_v, part_i, m, None)
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn argmax_2pass_suppressed(
        &self, stream: &CudaStream<'_>, logits: u64, ld: u32, vocab: u32,
        out_ids: u64, part_v: u64, part_i: u64, m: usize, suppression: (u64, u32),
    ) -> Result<(), String> {
        self.require_suppression_abi()?;
        self.argmax_2pass_impl(stream, logits, ld, vocab, out_ids, part_v, part_i, m, Some(suppression))
    }

    #[allow(clippy::too_many_arguments)]
    fn argmax_2pass_impl(
        &self, stream: &CudaStream<'_>, logits: u64, ld: u32, vocab: u32,
        out_ids: u64, part_v: u64, part_i: u64, m: usize, suppression: Option<(u64, u32)>,
    ) -> Result<(), String> {
        const NBLK: u32 = 64;
        ensure_dim("M", m)?;
        check_f32_ptr("logits", logits)?;
        check_device_ptr("out_ids", out_ids, 4)?;
        check_f32_ptr("part_v", part_v)?;
        check_device_ptr("part_i", part_i, 4)?;
        let rows = to_i32("M", m)?;
        let nblki = NBLK as i32;
        let p1 = Gemma4LaunchPlan { grid: [NBLK, to_u32("M", m)?, 1], block: 256, smem: 0 };
        if let Some((ids, count)) = suppression {
            let plan = Gemma4LaunchPlan {
                grid: [count.div_ceil(128), to_u32("M", m)?, 1], block: 128, smem: 0,
            };
            let mut args = kargs![logits, ld, ids, count];
            unsafe { self.launch(POLICY_MASK, plan, stream, &mut args)? };
        }
        let mut a1 = kargs![logits, ld, vocab, part_v, part_i, rows];
        unsafe { self.launch(ARGMAX_S1, p1, stream, &mut a1)? };
        let p2 = Gemma4LaunchPlan { grid: [to_u32("M", m)?, 1, 1], block: 64, smem: 0 };
        let stage2 = if suppression.is_some() { POLICY_ARGMAX_S2 } else { ARGMAX_S2 };
        let mut a2 = kargs![part_v, part_i, out_ids, nblki, rows];
        unsafe { self.launch(stage2, p2, stream, &mut a2) }
    }

    /// HD-SURG-1: 31B FITQ2 GeGLU + RHT-128 + A8(b128) 1-Pass(`gemma4_geglu_q128_f32`).
    #[allow(clippy::too_many_arguments)]
    pub fn geglu_q128(
        &self,
        stream: &CudaStream<'_>,
        gate: u64,
        up: u64,
        sign_in: u64,
        a: u64,
        scales: u64,
        sums: u64,
        k: usize,
        rot_in: usize,
        m: usize,
    ) -> Result<(), String> {
        if k == 0 || k % 128 != 0 || !(rot_in == 1 || rot_in == 128) {
            return Err(format!("geglu_q128: K {k}/rot_in {rot_in} 부적합"));
        }
        ensure_dim("M", m)?;
        let (ki, ri) = (to_i32("K", k)?, to_i32("rot_in", rot_in)?);
        let plan = Gemma4LaunchPlan { grid: [to_u32("K/128", k / 128)?, to_u32("M", m)?, 1], block: 32, smem: 0 };
        let mut p = kargs![gate, up, sign_in, a, scales, sums, ki, ri];
        unsafe { self.launch("gemma4_geglu_q128_f32", plan, stream, &mut p) }
    }

    /// FITQ2 디코드 잔차·norm 2단 + RHT-128 + A8(b128) 1-Pass. [`Self::residual_norm`](w2 경로, 고속 norm 형상)
    /// 다음 `quant_a8_b128_f32`와 비트 동일하고 y2 f32는 쓰지 않는다. 고속 norm 형상·w2·rot_in(1|128)만 지원한다.
    #[allow(clippy::too_many_arguments)]
    pub fn res_norm_q128(
        &self,
        stream: &CudaStream<'_>,
        x: u64,
        w_bf16: u64,
        res: u64,
        layer_scalar_bf16_opt: u64,
        out: u64,
        w2_bf16: u64,
        (sign_in, rot_in): (u64, usize),
        (a, scales, sums): (u64, u64, u64),
        h: usize,
        eps: f32,
        rows: usize,
    ) -> Result<(), String> {
        let Some(ni) = fast_norm_ni(h).filter(|_| self.fast) else { return Err(format!("res_norm_q128: 미지원 H={h}")) };
        if w2_bf16 == 0 || !(rot_in == 1 || rot_in == 128) {
            return Err(format!("res_norm_q128: w2 없음 또는 rot_in {rot_in}"));
        }
        let plan = plan_rmsnorm_direct(rows, h)?;
        check_eps(eps)?;
        let ri = to_i32("rot_in", rot_in)?;
        let mut p = kargs![x, w_bf16, res, layer_scalar_bf16_opt, out, w2_bf16, sign_in, a, scales, sums, ri, eps];
        unsafe { self.launch(&format!("gemma4_res_norm_q128_n{ni}"), plan, stream, &mut p) }
    }

    /// [`Self::res_norm_q128`]가 지원하는 형상(고속 norm 경로 H)인지.
    pub fn res_norm_q128_fits(&self, h: usize) -> bool {
        self.fast && fast_norm_ni(h).is_some()
    }

    /// HD-SURG-2: 12B FITQ1 Dense MLP 3커널→1커널(rht_out(gate,128)+rht_out(up,128)+GeGLU).
    #[allow(clippy::too_many_arguments)]
    pub fn geglu_rht128(
        &self,
        stream: &CudaStream<'_>,
        gate_rot: u64,
        up_rot: u64,
        sg_g: u64,
        sg_u: u64,
        out: u64,
        inter: usize,
        m: usize,
    ) -> Result<(), String> {
        if inter == 0 || inter % 128 != 0 {
            return Err(format!("geglu_rht128: inter {inter} 부적합"));
        }
        ensure_dim("M", m)?;
        let ii = to_i32("inter", inter)?;
        let plan = Gemma4LaunchPlan { grid: [to_u32("inter/128", inter / 128)?, to_u32("M", m)?, 1], block: 32, smem: 0 };
        let mut p = kargs![gate_rot, up_rot, sg_g, sg_u, out, ii];
        unsafe { self.launch("gemma4_geglu_rht128_f32", plan, stream, &mut p) }
    }

    /// HD-SURG-2: 12B Dense MLP 4커널→1커널(rht_out(128)×2 + GeGLU + rht_in_q8(down, 1024)).
    #[allow(clippy::too_many_arguments)]
    pub fn geglu_rht128_in1024_q8(
        &self,
        stream: &CudaStream<'_>,
        gate_rot: u64,
        up_rot: u64,
        sg_g: u64,
        sg_u: u64,
        sg_dn: u64,
        xq: u64,
        xs: u64,
        inter: usize,
        m: usize,
    ) -> Result<(), String> {
        if inter == 0 || inter % 1024 != 0 {
            return Err(format!("geglu_rht128_in1024_q8: inter {inter} 부적합"));
        }
        ensure_dim("M", m)?;
        let ii = to_i32("inter", inter)?;
        let plan = Gemma4LaunchPlan { grid: [to_u32("inter/1024", inter / 1024)?, to_u32("M", m)?, 1], block: 256, smem: 0 };
        let mut p = kargs![gate_rot, up_rot, sg_g, sg_u, sg_dn, xq, xs, ii];
        unsafe { self.launch("gemma4_geglu_rht128_in1024_q8", plan, stream, &mut p) }
    }

    /// HD-SURG-2: q_proj rht_out(128) + q_norm + RoPE 1-Pass.
    #[allow(clippy::too_many_arguments)]
    pub fn qk_norm_rope_rht128(
        &self,
        stream: &CudaStream<'_>,
        qk: u64,
        out_signs: u64,
        norm_w_bf16: u64,
        cos_compact: u64,
        sin_compact: u64,
        positions: u64,
        m: usize,
        n_heads: usize,
        head_dim: usize,
        rot_pairs: usize,
        eps: f32,
    ) -> Result<(), String> {
        let plan = plan_qk_norm_rope(m, n_heads, head_dim, rot_pairs)?;
        let (mi, nhi, hdi, rpi) = (
            to_i32("M", m)?, to_i32("n_heads", n_heads)?,
            to_i32("head_dim", head_dim)?, to_i32("rot_pairs", rot_pairs)?,
        );
        let mut p = kargs![qk, out_signs, norm_w_bf16, cos_compact, sin_compact, positions, mi, nhi, hdi, rpi, eps];
        unsafe { self.launch("gemma4_qk_norm_rope_rht128_f32", plan, stream, &mut p) }
    }

    /// HD-SURG-2: SWA K/V rht_out(128) + norm/RoPE + INT8 KV append 1-Pass(sg_k/sg_v=0이면 패스스루).
    #[allow(clippy::too_many_arguments)]
    pub fn kv_swa_fused_rht128(
        &self,
        stream: &CudaStream<'_>,
        k_f32: u64,
        v_f32: u64,
        sg_k: u64,
        sg_v: u64,
        kn: u64,
        cos_compact: u64,
        sin_compact: u64,
        dst: u64,
        positions: u64,
        m: usize,
        n_kv: usize,
        rot_pairs: usize,
        ring_len: usize,
        cell: u64,
        vo: u64,
        mo: u64,
        eps: f32,
    ) -> Result<(), String> {
        let (mi, nki, rpi, rl) = (
            to_i32("M", m)?, to_i32("n_kv", n_kv)?,
            to_i32("rot_pairs", rot_pairs)?, to_i32("ring_len", ring_len)?,
        );
        let (cb, vo64, mo64) = (to_i64("cell", cell)?, to_i64("vo", vo)?, to_i64("mo", mo)?);
        let plan = Gemma4LaunchPlan { grid: [to_u32("grid", (m * n_kv * 2).div_ceil(4))?, 1, 1], block: 128, smem: 0 };
        let mut p = kargs![k_f32, v_f32, sg_k, sg_v, kn, cos_compact, sin_compact, dst, positions, mi, nki, rpi, rl, cb, vo64, mo64, eps];
        unsafe { self.launch("gemma4_kv_swa_fused_rht128_i8", plan, stream, &mut p) }
    }

    /// HD-SURG-2: Global raw Wk rht_out(128) + INT8 KV append 1-Pass.
    #[allow(clippy::too_many_arguments)]
    pub fn kv_append_rawwk_rht128(
        &self,
        stream: &CudaStream<'_>,
        raw_k_rot: u64,
        sg_k: u64,
        kv_slot_base: u64,
        positions: u64,
        m: usize,
        n_kv: usize,
        head_dim: usize,
        capacity: usize,
        cell_bytes: u64,
        meta_offset: u64,
    ) -> Result<(), String> {
        let (mi, nki, hdi, cap) = (
            to_i32("M", m)?, to_i32("n_kv", n_kv)?,
            to_i32("head_dim", head_dim)?, to_i32("capacity", capacity)?,
        );
        let (cb, mo) = (to_i64("cell", cell_bytes)?, to_i64("meta", meta_offset)?);
        let plan = Gemma4LaunchPlan {
            grid: [to_u32("chunks", (n_kv * head_dim) / 128)?, to_u32("M", m)?, 1],
            block: 32,
            smem: 0,
        };
        let mut p = kargs![raw_k_rot, sg_k, kv_slot_base, positions, mi, nki, hdi, cap, cb, mo];
        unsafe { self.launch("gemma4_kv_append_rawwk_rht128_i8", plan, stream, &mut p) }
    }

    /// HD-SURG-2: o_proj/mlp.down rht_out(128) + residual_norm 1-Pass(H=2816/3840 전용).
    #[allow(clippy::too_many_arguments)]
    pub fn res_norm_rht128(
        &self,
        stream: &CudaStream<'_>,
        x_rot: u64,
        out_signs: u64,
        w_bf16: u64,
        res: u64,
        ls_opt: u64,
        out: u64,
        w2_opt: u64,
        y2: u64,
        h: usize,
        eps: f32,
        m: usize,
    ) -> Result<(), String> {
        let name = match h {
            2816 => "gemma4_res_norm_rht128_n11",
            3840 => "gemma4_res_norm_rht128_n15",
            _ => return Err(format!("res_norm_rht128: 미지원 H={h}")),
        };
        let plan = Gemma4LaunchPlan { grid: [to_u32("M", m)?, 1, 1], block: 256, smem: 0 };
        let mut p = kargs![x_rot, out_signs, w_bf16, res, ls_opt, out, w2_opt, y2, eps];
        unsafe { self.launch(name, plan, stream, &mut p) }
    }

    /// HD-SURG-2: 26B mlp.down rht_out(128) + moe_pre 1-Pass(H=2816 전용).
    #[allow(clippy::too_many_arguments)]
    pub fn moe_pre_rht128_n11(
        &self,
        stream: &CudaStream<'_>,
        dense_rot_expert_in: u64,
        out_signs: u64,
        x: u64,
        w_pf1: u64,
        router_scale: u64,
        w_pre2: u64,
        branch: u64,
        router_in: u64,
        eps: f32,
        m: usize,
    ) -> Result<(), String> {
        let plan = Gemma4LaunchPlan { grid: [to_u32("M", m)?, 1, 1], block: 256, smem: 0 };
        let mut p = kargs![dense_rot_expert_in, out_signs, x, w_pf1, router_scale, w_pre2, branch, router_in, eps];
        unsafe { self.launch("gemma4_moe_pre_rht128_n11", plan, stream, &mut p) }
    }

    /// HD-SURG-2: 26B FITQ1 Dense MLP 4커널→1커널(rht_out(gate,64)+rht_out(up,64)+GeGLU+rht_in_q8(down,64)).
    #[allow(clippy::too_many_arguments)]
    pub fn geglu_rht64_q8(
        &self,
        stream: &CudaStream<'_>,
        gate_rot: u64,
        up_rot: u64,
        sg_g: u64,
        sg_u: u64,
        sg_dn: u64,
        xq: u64,
        xs: u64,
        inter: usize,
        m: usize,
    ) -> Result<(), String> {
        if inter == 0 || inter % 64 != 0 {
            return Err(format!("geglu_rht64_q8: inter {inter} 부적합"));
        }
        ensure_dim("M", m)?;
        let ii = to_i32("inter", inter)?;
        let plan = Gemma4LaunchPlan { grid: [to_u32("inter/64", inter / 64)?, to_u32("M", m)?, 1], block: 32, smem: 0 };
        let mut p = kargs![gate_rot, up_rot, sg_g, sg_u, sg_dn, xq, xs, ii];
        unsafe { self.launch("gemma4_geglu_rht64_q8_f32", plan, stream, &mut p) }
    }

    /// Split-KV 축약(부분합 커널 직후 같은 스트림). `window=0`이면 Global 키 범위.
    #[allow(clippy::too_many_arguments)]
    fn attn_splitkv_reduce(
        &self,
        stream: &CudaStream<'_>,
        partial: (u64, u64),
        out_f32: u64,
        positions: u64,
        m: usize,
        n_q: usize,
        head_dim: usize,
        window: usize,
    ) -> Result<(), String> {
        let plan = plan_attn_splitkv_reduce(m, n_q, head_dim)?;
        let (po, pml) = partial;
        let (mi, nqi, hdi, wi, nsi) = (
            to_i32("M", m)?,
            to_i32("n_q", n_q)?,
            to_i32("head_dim", head_dim)?,
            to_i32("window", window)?,
            to_i32("splits", GEMMA4_ATTN_SPLITS)?,
        );
        let mut p = kargs![po, pml, out_f32, positions, mi, nqi, hdi, wi, nsi];
        unsafe { self.launch(SYM_GEMMA4_ATTN_SPLITKV_REDUCE_F32, plan, stream, &mut p) }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn attn_global_rawwk_decode_i8(
        &self,
        stream: &CudaStream<'_>,
        q_f32: u64,
        kv_slot_base: u64,
        k_norm_bf16: u64,
        cos_compact: u64,
        sin_compact: u64,
        partial: (u64, u64),
        out_f32: u64,
        positions: u64,
        m: usize,
        n_q: usize,
        n_kv: usize,
        cell_bytes: u64,
        meta_offset: u64,
        eps: f32,
    ) -> Result<(), String> {
        let plan = plan_attn_global_rawwk_decode(m, n_q, n_kv, cell_bytes, meta_offset)?;
        check_eps(eps)?;
        check_f32_ptr("q_f32", q_f32)?;
        check_kv_ptr("kv_slot_base", kv_slot_base)?;
        check_bf16_ptr("k_norm_bf16", k_norm_bf16)?;
        check_f32_ptr("cos_compact", cos_compact)?;
        check_f32_ptr("sin_compact", sin_compact)?;
        let (po, pml) = partial;
        check_f32_ptr("partial_o", po)?;
        check_f32_ptr("partial_ml", pml)?;
        check_f32_ptr("out_f32", out_f32)?;
        check_i32_ptr("positions", positions)?;
        let (mi, nqi, nki, nsi) = (
            to_i32("M", m)?,
            to_i32("n_q", n_q)?,
            to_i32("n_kv", n_kv)?,
            to_i32("splits", GEMMA4_ATTN_SPLITS)?,
        );
        let (cb, mo) = (
            to_i64("cell_bytes", cell_bytes)?,
            to_i64("meta_offset", meta_offset)?,
        );
        let mut p = kargs![
            q_f32,
            kv_slot_base,
            k_norm_bf16,
            cos_compact,
            sin_compact,
            po,
            pml,
            positions,
            mi,
            nqi,
            nki,
            nsi,
            cb,
            mo,
            eps
        ];
        unsafe {
            self.launch(
                SYM_GEMMA4_ATTN_GLOBAL_RAWWK_DECODE_I8,
                plan,
                stream,
                &mut p,
            )?
        };
        self.attn_splitkv_reduce(stream, partial, out_f32, positions, m, n_q, GEMMA4_HEAD_DIM_GLOBAL, 0)
    }

    pub fn geglu(
        &self,
        stream: &CudaStream<'_>,
        gate: u64,
        up: u64,
        out: u64,
        n: usize,
    ) -> Result<(), String> {
        let plan = plan_geglu(n)?;
        check_f32_ptr("gate", gate)?;
        check_f32_ptr("up", up)?;
        check_f32_ptr("out", out)?;
        let ni = to_i32("n", n)?;
        let mut p = kargs![gate, up, out, ni];
        unsafe { self.launch(SYM_GEMMA4_GEGLU_F32, plan, stream, &mut p) }
    }

    pub fn geglu_interleaved(
        &self,
        stream: &CudaStream<'_>,
        gate_up: u64,
        out: u64,
        m: usize,
        inter: usize,
    ) -> Result<(), String> {
        let plan = plan_geglu_interleaved(m, inter)?;
        check_f32_ptr("gate_up", gate_up)?;
        check_f32_ptr("out", out)?;
        let (mi, ii) = (to_i32("M", m)?, to_i32("inter", inter)?);
        let mut p = kargs![gate_up, out, mi, ii];
        unsafe {
            self.launch(SYM_GEMMA4_GEGLU_INTERLEAVED_F32, plan, stream, &mut p)
        }
    }

    pub fn router_prep(
        &self,
        stream: &CudaStream<'_>,
        hidden: u64,
        router_scale_bf16: u64,
        out: u64,
        m: usize,
        h: usize,
        eps: f32,
    ) -> Result<(), String> {
        let plan = plan_router_prep(m, h)?;
        check_eps(eps)?;
        check_f32_ptr("hidden", hidden)?;
        check_bf16_ptr("router_scale_bf16", router_scale_bf16)?;
        check_f32_ptr("out", out)?;
        let (mi, hi) = (to_i32("M", m)?, to_i32("H", h)?);
        let mut p = kargs![hidden, router_scale_bf16, out, mi, hi, eps];
        unsafe { self.launch(SYM_GEMMA4_ROUTER_PREP_F32, plan, stream, &mut p) }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn router_softmax_topk(
        &self,
        stream: &CudaStream<'_>,
        scores: u64,
        per_expert_scale_bf16: u64,
        topk_idx: u64,
        topk_w: u64,
        m: usize,
        num_experts: usize,
        top_k: usize,
    ) -> Result<(), String> {
        let plan = plan_router_softmax_topk(m, num_experts, top_k)?;
        check_f32_ptr("scores", scores)?;
        check_bf16_ptr("per_expert_scale_bf16", per_expert_scale_bf16)?;
        check_i32_ptr("topk_idx", topk_idx)?;
        check_f32_ptr("topk_w", topk_w)?;
        let (mi, ei, ki) = (
            to_i32("M", m)?,
            to_i32("num_experts", num_experts)?,
            to_i32("top_k", top_k)?,
        );
        let mut p = kargs![
            scores,
            per_expert_scale_bf16,
            topk_idx,
            topk_w,
            mi,
            ei,
            ki
        ];
        if self.fast && num_experts == 128 && top_k <= 32 && plan.block == 128 {
            return unsafe { self.launch("gemma4_router_topk_e128", plan, stream, &mut p) };
        }
        unsafe {
            self.launch(
                SYM_GEMMA4_ROUTER_SOFTMAX_TOPK_F32,
                plan,
                stream,
                &mut p,
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn moe_accum_slot(
        &self,
        stream: &CudaStream<'_>,
        expert_out: u64,
        accum: u64,
        topk_w: u64,
        slot_idx: usize,
        m: usize,
        h: usize,
        top_k: usize,
        is_first: bool,
    ) -> Result<(), String> {
        let plan = plan_moe_accum_slot(m, h, top_k, slot_idx)?;
        check_f32_ptr("expert_out", expert_out)?;
        check_f32_ptr("accum", accum)?;
        check_f32_ptr("topk_w", topk_w)?;
        let (si, mi, hi, ki, fi) = (
            to_i32("slot_idx", slot_idx)?,
            to_i32("M", m)?,
            to_i32("H", h)?,
            to_i32("top_k", top_k)?,
            i32::from(is_first),
        );
        let mut p = kargs![expert_out, accum, topk_w, si, mi, hi, ki, fi];
        unsafe {
            self.launch(SYM_GEMMA4_MOE_ACCUM_SLOT_F32, plan, stream, &mut p)
        }
    }

    pub fn logit_softcap(
        &self,
        stream: &CudaStream<'_>,
        logits: u64,
        n: usize,
        cap: f32,
    ) -> Result<(), String> {
        let plan = plan_logit_softcap(n, cap)?;
        check_f32_ptr("logits", logits)?;
        let ni = to_i32("n", n)?;
        let mut p = kargs![logits, ni, cap];
        unsafe { self.launch(SYM_GEMMA4_LOGIT_SOFTCAP_F32, plan, stream, &mut p) }
    }
    /// 범용 출력 역회전(`rot_out ≠ 128` 경로): `y = sign_out ⊙ H_rot(x)/sqrt(rot)`.
    #[allow(clippy::too_many_arguments)]
    pub fn rht_out(
        &self,
        stream: &CudaStream<'_>,
        x: u64,
        sign_bits: u64,
        y: u64,
        m: usize,
        n: usize,
        rot: usize,
    ) -> Result<(), String> {
        let plan = plan_rht_out(m, n, rot)?;
        check_f32_ptr("x", x)?;
        check_device_ptr("sign_bits", sign_bits, 4)?;
        check_f32_ptr("y", y)?;
        let (ni, roti, scale) = (to_i32("N", n)?, to_i32("rot", rot)?, 1.0f32 / (rot as f32).sqrt());
        let mut p = kargs![x, sign_bits, y, ni, roti, scale];
        unsafe { self.launch(SYM_GEMMA4_RHT_OUT_F32, plan, stream, &mut p) }
    }

    /// MoE gate_up 슬롯 후처리(`y_gu[top_k][2I]` → `xdn[top_k][I]`). 전문가는 디바이스 `ids`로 간접 조회.
    /// `xq != 0`이면 down A8 입력(`xq[top_k][I]` int8, `xs[top_k][I/64]` float2)도 만든다(HD-P3-B2).
    #[allow(clippy::too_many_arguments)]
    pub fn moe_gu_post(
        &self,
        stream: &CudaStream<'_>,
        y_gu: u64,
        ids: u64,
        tb_gu_osign: u64,
        tb_dn_sin: u64,
        xdn: u64,
        xq: u64,
        xs: u64,
        top_k: usize,
        inter: usize,
        rot_out: usize,
        rot_in: usize,
        rows: usize,
    ) -> Result<(), String> {
        let mut plan = plan_moe_gu_post(top_k, inter, rot_out, rot_in)?;
        plan.grid[0] *= to_u32("rows", rows)?;
        let top_k = top_k * rows;
        check_f32_ptr("y_gu", y_gu)?;
        check_i32_ptr("ids", ids)?;
        check_device_ptr("tb_gu_osign", tb_gu_osign, 8)?;
        check_device_ptr("tb_dn_sin", tb_dn_sin, 8)?;
        check_f32_ptr("xdn", xdn)?;
        check_opt_device_ptr("xq", xq, 16)?;
        check_opt_device_ptr("xs", xs, 8)?;
        let (ii, ro, ri) = (to_i32("inter", inter)?, to_i32("rot_out", rot_out)?, to_i32("rot_in", rot_in)?);
        // 기존 직렬 경로(gemma4_rht_out / qwen4_rht_in)와 같은 fp32 식.
        let (so, si) = (1.0f32 / (rot_out as f32).sqrt(), 1.0f32 / (rot_in as f32).sqrt());
        if let Some(fast) = plan_moe_gu_post_r64(top_k, inter, rot_out, rot_in) {
            // HD-P3-B: rot_out=rot_in=64는 (슬롯, 64청크)당 워프 1개로 분해(같은 FWHT 단계·연산 → 비트 동일).
            let tk = to_i32("top_k", top_k)?;
            let mut p = kargs![y_gu, ids, tb_gu_osign, tb_dn_sin, xdn, xq, xs, ii, tk, so, si];
            return unsafe { self.launch(SYM_GEMMA4_MOE_GU_POST_R64_F32, fast, stream, &mut p) };
        }
        if xq != 0 {
            // 범용 경로는 A8 융합이 없다 → 별도 양자화(슬롯 top_k행 연속).
            let mut p = kargs![y_gu, ids, tb_gu_osign, tb_dn_sin, xdn, ii, ro, ri, so, si];
            unsafe { self.launch(SYM_GEMMA4_MOE_GU_POST_F32, plan, stream, &mut p)? };
            return self.quant_q8b64(stream, xdn, xq, xs, inter, top_k);
        }
        let mut p = kargs![y_gu, ids, tb_gu_osign, tb_dn_sin, xdn, ii, ro, ri, so, si];
        unsafe { self.launch(SYM_GEMMA4_MOE_GU_POST_F32, plan, stream, &mut p) }
    }

    /// FITQ2 전용: gu_post r64 + down 입력 block-64 A8 양자화 융합(비트 동일).
    /// `xs`는 fitq2 A8 메타 시작 주소로 `top_k*rows*(inter/64)` float 뒤에 int 합이 이어진다.
    #[allow(clippy::too_many_arguments)]
    pub fn moe_gu_post_fq2(
        &self,
        stream: &CudaStream<'_>,
        y_gu: u64,
        ids: u64,
        tb_gu_osign: u64,
        tb_dn_sin: u64,
        xdn: u64,
        xq: u64,
        xs: u64,
        top_k: usize,
        inter: usize,
        rot_out: usize,
        rot_in: usize,
        rows: usize,
    ) -> Result<(), String> {
        let mut plan = plan_moe_gu_post_r64(top_k, inter, rot_out, rot_in)
            .ok_or("moe_gu_post_fq2: rot64 형상 아님")?;
        plan.grid[0] *= to_u32("rows", rows)?;
        let top_k = top_k * rows;
        check_f32_ptr("y_gu", y_gu)?;
        check_i32_ptr("ids", ids)?;
        check_device_ptr("tb_gu_osign", tb_gu_osign, 8)?;
        check_device_ptr("tb_dn_sin", tb_dn_sin, 8)?;
        check_device_ptr("xq", xq, 16)?;
        check_device_ptr("xs", xs, 8)?;
        let ii = to_i32("inter", inter)?;
        let (so, si) = (1.0f32 / (rot_out as f32).sqrt(), 1.0f32 / (rot_in as f32).sqrt());
        let tk = to_i32("top_k", top_k)?;
        let mut p = kargs![y_gu, ids, tb_gu_osign, tb_dn_sin, xdn, xq, xs, ii, tk, so, si];
        unsafe { self.launch(SYM_GEMMA4_MOE_GU_POST_R64_FQ2_F32, plan, stream, &mut p) }
    }

    /// HD-P3-B M=1 packed GEMV(`qwen4_fitq_gemv_<tier>_w{nw}_m1`과 비트 동일, nw = [`packed_nw`]).
    /// cp.async 16B라 `streams`/`x`는 16B 정렬이어야 한다.
    #[allow(clippy::too_many_arguments)]
    pub fn pk_gemv(
        &self,
        stream: &CudaStream<'_>,
        tier: FitqTier,
        x_rot: u64,
        streams: u64,
        s_row: u64,
        y: u64,
        n: usize,
        k: usize,
        unit: f32,
    ) -> Result<(), String> {
        let nw = packed_nw(n, k);
        let plan = plan_pk_gemv(n, k, nw, 1)?;
        let name = pk_gemv_symbol(tier, nw)?;
        check_device_ptr("x_rot", x_rot, 16)?;
        check_device_ptr("streams", streams, 16)?;
        check_device_ptr("s_row", s_row, 2)?;
        check_f32_ptr("y", y)?;
        let ki = to_i32("K", k)?;
        let mut p = kargs![x_rot, streams, s_row, y, ki, unit];
        unsafe { self.launch(&name, plan, stream, &mut p) }
    }

    /// HD-P3-B2: x(f32, `rows`·K 연속) → 64원소 블록 대칭 int8 `xq` + 블록 `xs`(float2 {scale, Σxq}, K/64·8 B).
    pub fn quant_q8b64(&self, stream: &CudaStream<'_>, x: u64, xq: u64, xs: u64, k: usize, rows: usize) -> Result<(), String> {
        let plan = plan_quant_q8b64(k, rows)?;
        check_device_ptr("x", x, 8)?;
        check_device_ptr("xq", xq, 16)?;
        check_device_ptr("xs", xs, 8)?;
        let ki = to_i32("K·rows", k * rows)?;
        let mut p = kargs![x, xq, xs, ki];
        unsafe { self.launch(SYM_GEMMA4_QUANT_Q8B64_F32, plan, stream, &mut p) }
    }

    /// HD-P3-B2: `qwen4_rht_in_f32`와 같은 `y`(비트 동일) + 64원소 블록 A8(`xq`, `xs`) 융합. rot ≥ 64.
    #[allow(clippy::too_many_arguments)]
    pub fn rht_in_q8(
        &self,
        stream: &CudaStream<'_>,
        x: u64,
        sign_bits: u64,
        y: u64,
        xq: u64,
        xs: u64,
        m: usize,
        k: usize,
        rot: usize,
    ) -> Result<(), String> {
        if !rot.is_power_of_two() || !(64..=GEMMA4_RHT_MAX_ROT).contains(&rot) || k % rot != 0 || !a8_k_supported(k) {
            return Err(format!("rht_in_q8: rot {rot}/K {k} 부적합(64 ≤ rot ≤ 8192, K % rot == 0)"));
        }
        ensure_dim("m", m)?;
        check_f32_ptr("x", x)?;
        check_device_ptr("sign_bits", sign_bits, 4)?;
        check_opt_device_ptr("y", y, 4)?;
        check_device_ptr("xq", xq, 16)?;
        check_device_ptr("xs", xs, 8)?;
        let ki = to_i32("K", k)?;
        // HD-SURG-2: y==0(A8 전용) + rot 64/256/4096/8192은 워프 패스트패스(비트 동일).
        if y == 0 && rot == 256 {
            let plan = Gemma4LaunchPlan { grid: [to_u32("K/256", k / 256)?, to_u32("m", m)?, 1], block: 32, smem: 0 };
            let mut p = kargs![x, sign_bits, xq, xs, ki];
            return unsafe { self.launch("gemma4_rht_in_q8_w256", plan, stream, &mut p) };
        }
        if y == 0 && rot == 64 {
            let plan = Gemma4LaunchPlan { grid: [to_u32("K/64", k / 64)?, to_u32("m", m)?, 1], block: 32, smem: 0 };
            let mut p = kargs![x, sign_bits, xq, xs, ki];
            return unsafe { self.launch("gemma4_rht_in_q8_w64", plan, stream, &mut p) };
        }
        if y == 0 && rot == 4096 {
            let plan = Gemma4LaunchPlan { grid: [to_u32("K/4096", k / 4096)?, to_u32("m", m)?, 1], block: 1024, smem: 0 };
            let mut p = kargs![x, sign_bits, xq, xs, ki];
            return unsafe { self.launch("gemma4_rht_in_q8_w4096", plan, stream, &mut p) };
        }
        if y == 0 && rot == 8192 {
            let plan = Gemma4LaunchPlan { grid: [to_u32("K/8192", k / 8192)?, to_u32("m", m)?, 1], block: 1024, smem: 0 };
            let mut p = kargs![x, sign_bits, xq, xs, ki];
            return unsafe { self.launch("gemma4_rht_in_q8_w8192", plan, stream, &mut p) };
        }
        let (roti, scale) = (to_i32("rot", rot)?, 1.0f32 / (rot as f32).sqrt());
        let plan = Gemma4LaunchPlan {
            grid: [to_u32("K/rot", k / rot)?, to_u32("m", m)?, 1],
            block: (rot / 2).clamp(32, 1024) as u32,
            smem: to_u32("smem", rot * 4)?,
        };
        let mut p = kargs![x, sign_bits, y, xq, xs, ki, roti, scale];
        unsafe { self.launch(SYM_GEMMA4_RHT_IN_Q8_F32, plan, stream, &mut p) }
    }

    /// HD-P3-B2 전문가 slots개 동시 A8 packed GEMV(`SHARED_X`: gate_up 공유 입력, 아니면 슬롯별 down 입력).
    #[allow(clippy::too_many_arguments)]
    pub fn p8_moe(
        &self,
        stream: &CudaStream<'_>,
        shared_x: bool,
        nw: usize,
        xq: u64,
        xs: u64,
        tb_streams: u64,
        tb_srow: u64,
        tb_tier: u64,
        tb_unit: u64,
        ids: u64,
        y: u64,
        slots: usize,
        n: usize,
        k: usize,
        rows: usize,
    ) -> Result<(), String> {
        if !a8_k_supported(k) {
            return Err(format!("p8_moe: K {k} 미지원"));
        }
        let mut plan = plan_pk_gemv(n, k, nw, slots)?;
        plan.grid[2] *= to_u32("rows", rows)?;
        let name = p8_moe_symbol(shared_x, nw)?;
        check_device_ptr("xq", xq, 16)?;
        check_device_ptr("xs", xs, 8)?;
        check_i32_ptr("ids", ids)?;
        check_f32_ptr("y", y)?;
        let (ni, ki) = (to_i32("N", n)?, to_i32("K", k)?);
        let mut p = kargs![xq, xs, tb_streams, tb_srow, tb_tier, tb_unit, ids, y, ni, ki];
        unsafe { self.launch(&name, plan, stream, &mut p) }
    }

    /// HD-P3-B2 M=1 plain8 GEMV(INT8 A8, `__dp4a`): `qwen4_fitq_gemv_plain8_w{wpr}_m1`와 같은 행 배치.
    /// M=2..8(검증)은 가중치를 한 번만 읽는 `gemma4_verify_plain(_w{wpr})`로 보낸다(행별 결과는 M=1과 비트 동일).
    #[allow(clippy::too_many_arguments)]
    pub fn p8_plain8(
        &self,
        stream: &CudaStream<'_>,
        xq: u64,
        xs: u64,
        u8w: u64,
        s_row: u64,
        y: u64,
        n: usize,
        k: usize,
        rows: usize,
    ) -> Result<(), String> {
        ensure_dim("n", n)?;
        if !a8_k_supported(k) {
            return Err(format!("p8_plain8: K {k} 미지원"));
        }
        check_device_ptr("xq", xq, 16)?;
        check_device_ptr("xs", xs, 8)?;
        check_device_ptr("u8w", u8w, 16)?;
        check_device_ptr("s_row", s_row, 2)?;
        check_f32_ptr("y", y)?;
        let wpr = rows_wpr(n);
        let plan = Gemma4LaunchPlan {
            grid: [to_u32("blocks", n.div_ceil(8 / wpr))?, to_u32("rows", rows)?, 1],
            block: GEMMA4_ELEM_BLOCK_THREADS,
            smem: 0,
        };
        let (ni, ki) = (to_i32("N", n)?, to_i32("K", k)?);
        if (2..=16).contains(&rows) {
            // 검증 M행: 가중치를 한 번만 읽는 다행 커널(WPR별 레인 배치가 M=1과 같아 비트 동일).
            let mi = to_i32("M", rows)?;
            let mut args = kargs![xq, xs, u8w, s_row, y, ni, ki, mi];
            let m16 = rows > 8;
            // HD-P3-B3 / HD-M16: 행이 많은 WPR=1(lm_head 등)은 x를 smem에 한 번 올리는 지속형(비트 동일).
            let smem = rows * k + rows * (k / 64) * 4;
            if self.fast && wpr == 1 && n >= VERIFY_PLAIN_P_MIN_N && smem <= 48 * 1024 {
                let grid = Gemma4LaunchPlan {
                    grid: [VERIFY_PLAIN_P_CTAS.min(plan.grid[0]), 1, 1],
                    block: GEMMA4_ELEM_BLOCK_THREADS,
                    smem: to_u32("smem", smem)?,
                };
                let pname = if m16 { "gemma4_verify_plain_p16" } else { "gemma4_verify_plain_p" };
                return unsafe { self.launch(pname, grid, stream, &mut args) };
            }
            let grid = Gemma4LaunchPlan { grid: [plan.grid[0], 1, 1], ..plan };
            let name = match (wpr, m16) {
                (1, false) => "gemma4_verify_plain".to_string(),
                (1, true) => "gemma4_verify_plain_m16".to_string(),
                (_, false) => format!("gemma4_verify_plain_w{wpr}"),
                (_, true) => format!("gemma4_verify_plain_w{wpr}_m16"),
            };
            return unsafe { self.launch(&name, grid, stream, &mut args) };
        }
        let mut p = kargs![xq, xs, u8w, s_row, y, ni, ki];
        unsafe { self.launch(&format!("gemma4_p8_plain8_w{wpr}"), plan, stream, &mut p) }
    }

    /// HD-P3-B2 M=1 packed GEMV(INT8 A8 × FITQ 1.0, `__dp4a`). `xq`/`xs`는 [`Self::quant_q8b64`] 출력.
    #[allow(clippy::too_many_arguments)]
    pub fn p8_gemv(
        &self,
        stream: &CudaStream<'_>,
        tier: FitqTier,
        xq: u64,
        xs: u64,
        streams: u64,
        s_row: u64,
        y: u64,
        n: usize,
        k: usize,
        unit: f32,
        rows: usize,
    ) -> Result<(), String> {
        if !a8_k_supported(k) {
            return Err(format!("p8_gemv: K {k} 미지원(64 배수·≤{})", GEMMA4_A8_BLOCK * GEMMA4_A8_MAX_CHUNKS));
        }
        let nw = packed_nw(n, k);
        let plan = plan_pk_gemv(n, k, nw, rows)?;
        let name = p8_gemv_symbol(tier, nw)?;
        check_device_ptr("xq", xq, 16)?;
        check_device_ptr("xs", xs, 8)?;
        check_device_ptr("streams", streams, 16)?;
        check_device_ptr("s_row", s_row, 2)?;
        check_f32_ptr("y", y)?;
        let ki = to_i32("K", k)?;
        if (nw == 8 || (nw == 16 && self.fast)) && (2..=16).contains(&rows) {
            // HD-P3-D / HD-M16: 블록 1개가 M행(2..8 또는 9..16)의 같은 디코드 타일을 공유(가중치 1회 적재).
            let mi = to_i32("M", rows)?;
            let mut args = kargs![xq, xs, streams, s_row, y, ki, unit, mi];
            let grid = plan_pk_gemv(n, k, nw, 1)?;
            let m16 = rows > 8;
            let name = match (nw, m16) {
                (8, false) => format!("gemma4_verify4_{}", tier.code()),
                (8, true) => format!("gemma4_verify4_m16_{}", tier.code()),
                (_, false) => format!("gemma4_verify_w16_{}", tier.code()),
                (_, true) => format!("gemma4_verify_w16_m16_{}", tier.code()),
            };
            return unsafe { self.launch(&name, grid, stream, &mut args) };
        }
        let mut p = kargs![xq, xs, streams, s_row, y, ki, unit];
        unsafe { self.launch(&name, plan, stream, &mut p) }
    }

    /// HD-P3-B 전문가 slots개 동시 packed GEMV(`qwen4_moe_gemv_{gu,dn}_w{nw}`와 비트 동일).
    /// 전문가 스트림 16B 정렬은 호출부(적재 시 검사)가 보장한다.
    #[allow(clippy::too_many_arguments)]
    pub fn pk_moe(
        &self,
        stream: &CudaStream<'_>,
        shared_x: bool,
        nw: usize,
        x: u64,
        tb_streams: u64,
        tb_srow: u64,
        tb_tier: u64,
        tb_unit: u64,
        ids: u64,
        y: u64,
        slots: usize,
        n: usize,
        k: usize,
    ) -> Result<(), String> {
        let plan = plan_pk_gemv(n, k, nw, slots)?;
        let name = pk_moe_symbol(shared_x, nw)?;
        check_device_ptr("x", x, 16)?;
        check_i32_ptr("ids", ids)?;
        check_f32_ptr("y", y)?;
        let (ni, ki) = (to_i32("N", n)?, to_i32("K", k)?);
        let mut p = kargs![x, tb_streams, tb_srow, tb_tier, tb_unit, ids, y, ni, ki];
        unsafe { self.launch(&name, plan, stream, &mut p) }
    }

    /// MoE down 슬롯 역회전(rot_out=128) + 라우팅 가중 합(슬롯 순서 고정) → `accum[H]`.
    #[allow(clippy::too_many_arguments)]
    pub fn moe_dn_reduce(
        &self,
        stream: &CudaStream<'_>,
        y_dn: u64,
        ids: u64,
        tb_dn_osign: u64,
        topk_w: u64,
        accum: u64,
        h: usize,
        top_k: usize,
        rows: usize,
    ) -> Result<(), String> {
        let mut plan = plan_moe_dn_reduce(h, top_k)?;
        plan.grid[1] *= to_u32("rows", rows)?;
        check_f32_ptr("y_dn", y_dn)?;
        check_i32_ptr("ids", ids)?;
        check_device_ptr("tb_dn_osign", tb_dn_osign, 8)?;
        check_f32_ptr("topk_w", topk_w)?;
        check_f32_ptr("accum", accum)?;
        let (hi, ki, scale) = (to_i32("H", h)?, to_i32("top_k", top_k)?, 1.0f32 / (128.0f32).sqrt());
        let mut p = kargs![y_dn, ids, tb_dn_osign, topk_w, accum, hi, ki, scale];
        unsafe { self.launch(SYM_GEMMA4_MOE_DN_REDUCE_F32, plan, stream, &mut p) }
    }

    /// HD-P3-B3: FITQ2 디코드·검증 심층 cp.async m16(8토큰 MMA 한 쌍까지, M=1..16).
    /// 공용 `fitq2_mma_m16_fused(_group)`와 같은 정수 MMA·`accumulate` 순서·분할 `s`·고정순서 부분합·에필로그라
    /// 출력이 비트 동일하다. 호출부가 공용 경로와 같은 `s`를 넘긴다. 조건 밖이면 `Ok(false)`(공용 경로로 폴백).
    #[allow(clippy::too_many_arguments)]
    pub fn fq2_mma(
        &self,
        stream: &CudaStream<'_>,
        projs: &[(crate::fitq2_weights::Fitq2ProjBinding, u64)],
        a_i8: u64,
        a_scale: u64,
        a_sum: u64,
        m: u32,
        s: u32,
        ws: u64,
        ws_bytes: usize,
        counters: u64,
        counters_tiles: u32,
    ) -> Result<bool, String> {
        let Some(first) = projs.first() else { return Ok(false) };
        let code = first.0.code_id;
        if !fq2_mma_supported(code) || projs.len() > 4 || m == 0 || m > 16 || s == 0 || s > 16 {
            return Ok(false);
        }
        let k = first.0.k;
        if k == 0 || k % 128 != 0 || a_i8 == 0 || a_scale == 0 || a_sum == 0 {
            return Ok(false);
        }
        let mut d = [G4qDescC::default(); 4];
        let mut tiles = 0u32;
        for (slot, (p, out)) in d.iter_mut().zip(projs) {
            if p.code_id != code || p.k != k || p.n == 0 || p.n % 128 != 0 || !matches!(p.rot_out, 1 | 128)
                || p.streams == 0 || p.s_row == 0 || *out == 0
            {
                return Ok(false);
            }
            *slot = G4qDescC {
                streams: p.streams, rows: p.s_row, out_signs: p.out_signs, y: *out, n: p.n, tile_begin: tiles,
                code_id: p.code_id, unit: p.unit, rot_out: p.rot_out, pad: 0,
            };
            tiles += p.n / 128;
        }
        if s >= 2 {
            let need = s as usize * m as usize * tiles as usize * 128 * 4;
            if ws == 0 || need > ws_bytes || counters == 0 || tiles > counters_tiles {
                return Ok(false);
            }
        }
        let args = G4qArgsC {
            a: a_i8, scales: a_scale, sums: a_sum, part: ws, counters, k, m, count: projs.len() as u32, s, d,
        };
        let plan = Gemma4LaunchPlan { grid: [tiles, s, 1], block: 256, smem: 0 };
        let mut p = kargs![args];
        let name = if m <= 8 { format!("gemma4_fq2_mma_c{code}") } else { format!("gemma4_fq2_mma_m16_c{code}") };
        unsafe { self.launch(&name, plan, stream, &mut p) }?;
        Ok(true)
    }
}

impl Gemma4Kernels<'_> {
    /// HD-P3-B3 / HD-M16 검증 M>1 MoE 토큰 그룹: 행별 top-k 합집합(오름차순)과 전문가별 슬롯 목록을 만든다.
    /// `grp` = [uids 128 | gcnt 128 | glist 128·16 | n_uniq 1] i32. 전문가 < 128, M·top_k <= 128.
    pub fn moe_group(&self, stream: &CudaStream<'_>, ids: u64, m: usize, top_k: usize, grp: u64) -> Result<(), String> {
        if m * top_k > 128 || m == 0 || top_k == 0 {
            return Err(format!("moe_group: M·top_k {} > 128", m * top_k));
        }
        check_i32_ptr("ids", ids)?;
        check_i32_ptr("grp", grp)?;
        let (uids, gcnt, glist, n_uniq) = moe_group_parts(grp);
        let (mi, ki) = (to_i32("M", m)?, to_i32("top_k", top_k)?);
        let plan = Gemma4LaunchPlan { grid: [1, 1, 1], block: 128, smem: 0 };
        let mut p = kargs![ids, mi, ki, uids, gcnt, glist, n_uniq];
        unsafe { self.launch("gemma4_moe_group", plan, stream, &mut p) }
    }

    /// HD-P3-B3 그룹 MoE A8 GEMV(`gemma4_p8_moeg_{gu,dn}_w{nw}`): 고유 전문가 타일을 한 번 디코드하고 그 전문가를 고른
    /// 토큰 행을 함께 누산한다. `nw`는 AR(`p8_moe`)과 같아야 (토큰, 슬롯)별 출력이 비트 동일하다. `nw`가 4·8·16이 아니면 `Ok(false)`.
    #[allow(clippy::too_many_arguments)]
    pub fn p8_moeg(
        &self,
        stream: &CudaStream<'_>,
        shared_x: bool,
        nw: usize,
        xq: u64,
        xs: u64,
        tb: (u64, u64, u64, u64),
        grp: u64,
        y: u64,
        n: usize,
        k: usize,
        m: usize,
        top_k: usize,
    ) -> Result<bool, String> {
        // smem x 버퍼 상한(커널 MAXK): gate_up 3072, down 1024.
        let maxk = if shared_x { 3072 } else { 1024 };
        if !matches!(nw, 4 | 8 | 16) || !a8_k_supported(k) || k > maxk || n % 16 != 0 || m * top_k > 128 {
            return Ok(false);
        }
        check_device_ptr("xq", xq, 16)?;
        check_device_ptr("xs", xs, 8)?;
        check_f32_ptr("y", y)?;
        let (uids, gcnt, glist, n_uniq) = moe_group_parts(grp);
        let (tb_streams, tb_srow, tb_tier, tb_unit) = tb;
        let (ni, ki, topk) = (to_i32("N", n)?, to_i32("K", k)?, to_i32("top_k", top_k)?);
        let plan = Gemma4LaunchPlan {
            grid: [to_u32("N/16", n / 16)?, to_u32("M·top_k", m * top_k)?, to_u32("z", m.div_ceil(4))?],
            block: (nw * 32) as u32,
            smem: 0,
        };
        let name = format!("gemma4_p8_moeg_{}_w{nw}", if shared_x { "gu" } else { "dn" });
        let mut p = kargs![xq, xs, tb_streams, tb_srow, tb_tier, tb_unit, uids, gcnt, glist, n_uniq, y, ni, ki, topk];
        unsafe { self.launch(&name, plan, stream, &mut p) }?;
        Ok(true)
    }
}

/// `gemma4_verify_plain_p` 지속형 CTA 수(RTX 3090 82 SM × 3, smem ≤ 32 KiB 기준 1 웨이브)와 적용 최소 N
/// (행 8개/워프 이상이어야 CTA당 x 적재 비용이 가중치 대비 작다).
pub const VERIFY_PLAIN_P_CTAS: u32 = 246;
pub const VERIFY_PLAIN_P_MIN_N: usize = 16384;

/// 그룹 버퍼 바이트(`moe_group` 출력: uids 128 + gcnt 128 + glist 2048 + n_uniq 1 개 i32, 16 B 정렬 여유 포함).
pub const MOE_GROUP_BYTES: usize = 12288;

fn moe_group_parts(grp: u64) -> (u64, u64, u64, u64) {
    (grp, grp + 512, grp + 1024, grp + 1024 + 8192)
}

/// `gemma4_fq2_mma_c{code}` 커널이 있는 코드(31B FITQ2 실물 fq3·fq3p5·fq4·fq4p5).
pub fn fq2_mma_supported(code_id: u32) -> bool {
    (8..=11).contains(&code_id)
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct G4qDescC {
    streams: u64,
    rows: u64,
    out_signs: u64,
    y: u64,
    n: u32,
    tile_begin: u32,
    code_id: u32,
    unit: f32,
    rot_out: u32,
    pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct G4qArgsC {
    a: u64,
    scales: u64,
    sums: u64,
    part: u64,
    counters: u64,
    k: u32,
    m: u32,
    count: u32,
    s: u32,
    d: [G4qDescC; 4],
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rht_out_plan_accepts_pow2_dividing_n_and_rejects_others() {
        let p = plan_rht_out(1, 2112, 64).unwrap();
        assert_eq!((p.grid, p.block, p.smem), ([33, 1, 1], 32, 256));
        let p = plan_rht_out(2, 8192, 8192).unwrap();
        assert_eq!((p.grid, p.block, p.smem), ([1, 2, 1], 1024, 32768));
        assert!(plan_rht_out(1, 2112, 128).is_err()); // 2112 % 128 != 0
        assert!(plan_rht_out(1, 96, 48).is_err());
        assert!(plan_rht_out(1, 16384, 16384).is_err());
        assert!(plan_rht_out(1, 64, 1).is_err());
    }

    #[test]
    #[ignore = "GPU 필요"]
    fn gpu_rht_out_matches_cpu_had_block_out() {
        use crate::driver::CU_STREAM_NON_BLOCKING;
        use crate::qwen4_fitq_ref::had_block_out;
        let driver = CudaDriver::load().expect("드라이버");
        driver.init().expect("init");
        let ctx = driver.primary_ctx_retain(0).expect("ctx");
        driver.ctx_set_current(ctx).expect("bind");
        let k = Gemma4Kernels::load(&driver).expect("cubin");
        let stream = driver.stream_create(CU_STREAM_NON_BLOCKING).expect("stream");
        for (m, n, rot) in [(2usize, 2112usize, 64usize), (1, 1408, 64), (3, 4096, 256), (1, 8192, 8192)] {
            let mut st = 0x9e37_79b9_7f4a_7c15u64 ^ (n as u64);
            let mut rnd = || {
                st ^= st << 13;
                st ^= st >> 7;
                st ^= st << 17;
                st
            };
            let x: Vec<f32> = (0..m * n).map(|_| (rnd() % 2001) as f32 / 1000.0 - 1.0).collect();
            let signs: Vec<u32> = (0..n.div_ceil(32)).map(|_| rnd() as u32).collect();
            let as_bytes = |v: &[f32]| unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, v.len() * 4) }.to_vec();
            let sb: Vec<u8> = signs.iter().flat_map(|w| w.to_le_bytes()).collect();
            let dx = driver.mem_alloc(m * n * 4).unwrap();
            let dy = driver.mem_alloc(m * n * 4).unwrap();
            let ds = driver.mem_alloc(sb.len()).unwrap();
            stream.memcpy_h2d_async(&dx, &as_bytes(&x)).unwrap();
            stream.memcpy_h2d_async(&ds, &sb).unwrap();
            k.rht_out(&stream, dx.as_raw(), ds.as_raw(), dy.as_raw(), m, n, rot).expect("launch");
            let mut out = vec![0u8; m * n * 4];
            stream.memcpy_d2h_async(&mut out, &dy).unwrap();
            stream.synchronize().unwrap();
            let mut max_err = 0f32;
            for r in 0..m {
                let mut row = x[r * n..(r + 1) * n].to_vec();
                had_block_out(&mut row, n, 1, rot).unwrap();
                for i in 0..n {
                    let want = if (signs[i >> 5] >> (i & 31)) & 1 == 1 { -row[i] } else { row[i] };
                    let b = &out[(r * n + i) * 4..(r * n + i) * 4 + 4];
                    let got = f32::from_le_bytes([b[0], b[1], b[2], b[3]]);
                    max_err = max_err.max((got - want).abs());
                }
            }
            eprintln!("rht_out m={m} n={n} rot={rot}: max_abs_err={max_err:e}");
            assert!(max_err < 1e-4, "rot {rot}: max_abs_err {max_err}");
        }
        drop(stream);
        let _ = driver.primary_ctx_release(0);
    }

    #[test]
    fn moe_slot_plans_validate_26b_shapes() {
        // 26B-A4B: inter 704, gate_up rot_out 64, down rot_in 64, H 2816, top_k 8.
        let p = plan_moe_gu_post(8, 704, 64, 64).unwrap();
        assert_eq!((p.grid, p.block, p.smem), ([8, 1, 1], 256, 704 * 12));
        assert!(plan_moe_gu_post(9, 704, 64, 64).is_err());
        assert!(plan_moe_gu_post(8, 704, 128, 64).is_ok()); // 1408 % 128 == 0
        assert!(plan_moe_gu_post(8, 704, 64, 128).is_err()); // 704 % 128 != 0
        assert!(plan_moe_gu_post(8, 704, 48, 64).is_err());
        assert!(plan_moe_gu_post(8, 8192, 64, 64).is_err()); // smem 96 KiB 초과
        let p = plan_moe_dn_reduce(2816, 8).unwrap();
        assert_eq!((p.grid, p.block, p.smem), ([22, 1, 1], 256, 0));
        assert!(plan_moe_dn_reduce(2816, 9).is_err());
        assert!(plan_moe_dn_reduce(2800, 8).is_err());
    }

    #[test]
    fn moe_gu_post_r64_plan_only_for_rot64() {
        let p = plan_moe_gu_post_r64(8, 704, 64, 64).unwrap();
        assert_eq!((p.grid, p.block, p.smem), ([22, 1, 1], 128, 0));
        assert!(plan_moe_gu_post_r64(8, 704, 128, 64).is_none());
        assert!(plan_moe_gu_post_r64(8, 720, 64, 64).is_none());
    }

    /// HD-P3-B 1차 실측 마이크로벤치: 실물 형상·티어 packed M=1 GEMV를 연속 반복(정상 상태 전력·클럭)해
    /// 구 `qwen4_fitq_gemv_*_m1` / 비동기 `gemma4_pk_*` / plain8 기준을 라운드 로빈으로 비교하고,
    /// 비동기 출력이 구 커널과 비트 동일한지 확인한다. `HD_BENCH_SHAPES=t4:21504:5376,...`로 형상 지정.
    #[test]
    #[ignore = "GPU 필요(성능 측정)"]
    fn gpu_bench_packed_m1_shapes() {
        use crate::driver::CU_STREAM_NON_BLOCKING;
        use crate::qwen4_fitq_gpu::Qwen4Kernels;
        let driver = CudaDriver::load().expect("드라이버");
        driver.init().expect("init");
        let ctx = driver.primary_ctx_retain(0).expect("ctx");
        driver.ctx_set_current(ctx).expect("bind");
        let g4 = Gemma4Kernels::load(&driver).expect("gemma4 cubin");
        let q4 = Qwen4Kernels::load(&driver).expect("qwen4 cubin");
        let stream = driver.stream_create(CU_STREAM_NON_BLOCKING).expect("stream");
        let tier_of = |c: &str| FitqTier::ALL.into_iter().find(|t| t.code() == c).expect("tier");
        let words = |t: FitqTier| match t {
            FitqTier::T2 => 16usize,
            FitqTier::T2p5 => 20,
            FitqTier::T3 => 24,
            FitqTier::T3p5 => 28,
            FitqTier::T4 => 32,
            FitqTier::T5 => 40,
            FitqTier::T6 => 48,
        };
        let spec = std::env::var("HD_BENCH_SHAPES").unwrap_or_else(|_| {
            "t3:21504:5376,t4:21504:5376,t5:5376:21504,t5:8192:5376,t6:15360:3840,t6:2816:2112".into()
        });
        let iters: usize = std::env::var("HD_BENCH_ITERS").ok().and_then(|v| v.parse().ok()).unwrap_or(200);
        let mut st = 0x2545_f491_4f6c_dd1du64;
        let mut rnd = move || {
            st ^= st << 13;
            st ^= st >> 7;
            st ^= st << 17;
            st
        };
        for item in spec.split(',') {
            let f: Vec<&str> = item.split(':').collect();
            let (tier, n, k) = (tier_of(f[0]), f[1].parse::<usize>().unwrap(), f[2].parse::<usize>().unwrap());
            let wbytes = (n / 16) * (k / 16) * words(tier) * 4;
            let wv: Vec<u8> = (0..wbytes).map(|_| rnd() as u8).collect();
            let sr: Vec<u8> = (0..n).flat_map(|_| 0x3C00u16.to_le_bytes()).collect();
            let xv: Vec<f32> = (0..k).map(|_| (rnd() % 2001) as f32 / 1000.0 - 1.0).collect();
            let xb: Vec<u8> = xv.iter().flat_map(|v| v.to_le_bytes()).collect();
            let rot = [256usize, 128, 64, 32, 16].into_iter().find(|r| k % r == 0).expect("rot");
            let dw = driver.mem_alloc(wbytes).unwrap();
            let dsr = driver.mem_alloc(sr.len()).unwrap();
            let dx = driver.mem_alloc(k * 4).unwrap();
            let dxr = driver.mem_alloc(k * 4).unwrap();
            let dsign = driver.mem_alloc(k.div_ceil(32) * 4).unwrap();
            let dy = driver.mem_alloc(n * 4).unwrap();
            let dp8 = driver.mem_alloc(n * k).unwrap();
            let dxq = driver.mem_alloc(k).unwrap();
            let dxs = driver.mem_alloc(k / 8).unwrap();
            stream.memcpy_h2d_async(&dw, &wv).unwrap();
            stream.memcpy_h2d_async(&dsr, &sr).unwrap();
            stream.memcpy_h2d_async(&dx, &xb).unwrap();
            stream.memcpy_h2d_async(&dsign, &vec![0u8; k.div_ceil(32) * 4]).unwrap();
            let p8v: Vec<u8> = (0..n * k).map(|_| rnd() as u8).collect();
            stream.memcpy_h2d_async(&dp8, &p8v).unwrap();
            q4.rht_in(&stream, dx.as_raw(), dsign.as_raw(), dxr.as_raw(), 1, k, rot).unwrap();
            stream.synchronize().unwrap();
            let unit = 0.01f32;
            let (x, w, s, y) = (dxr.as_raw(), dw.as_raw(), dsr.as_raw(), dy.as_raw());
            let read_y = || {
                let mut out = vec![0u8; n * 4];
                stream.memcpy_d2h_async(&mut out, &dy).unwrap();
                stream.synchronize().unwrap();
                out.chunks(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect::<Vec<f32>>()
            };
            let (xq, xs) = (dxq.as_raw(), dxs.as_raw());
            let variants: [(&str, usize, Box<dyn Fn() + '_>); 6] = [
                ("qwen4_m1", wbytes, Box::new(|| q4.gemv_packed(&stream, tier, x, w, s, y, 1, n, k, unit).unwrap())),
                ("pk_async", wbytes, Box::new(|| g4.pk_gemv(&stream, tier, x, w, s, y, n, k, unit).unwrap())),
                ("p8_dp4a", wbytes, Box::new(|| {
                    g4.quant_q8b64(&stream, x, xq, xs, k, 1).unwrap();
                    g4.p8_gemv(&stream, tier, xq, xs, w, s, y, n, k, unit, 1).unwrap()
                })),
                ("p8_only", wbytes, Box::new(|| g4.p8_gemv(&stream, tier, xq, xs, w, s, y, n, k, unit, 1).unwrap())),
                ("plain8_ref", n * k, Box::new(|| q4.gemv_plain8(&stream, x, dp8.as_raw(), s, y, 1, n, k).unwrap())),
                ("p8_plain8", n * k, Box::new(|| g4.p8_plain8(&stream, xq, xs, dp8.as_raw(), s, y, n, k, 1).unwrap())),
            ];
            // 라운드 로빈 5회(각 iters회 연속) → 중앙값: 클럭·전력 상태 순서 편향 제거.
            let mut times: Vec<Vec<f64>> = vec![Vec::new(); variants.len()];
            for _round in 0..5 {
                for (vi, (_, _, f)) in variants.iter().enumerate() {
                    for _ in 0..10 {
                        f();
                    }
                    stream.synchronize().unwrap();
                    let t0 = std::time::Instant::now();
                    for _ in 0..iters {
                        f();
                    }
                    stream.synchronize().unwrap();
                    times[vi].push(t0.elapsed().as_secs_f64() * 1e6 / iters as f64);
                }
            }
            let mut results: Vec<(String, f64, Vec<f32>)> = Vec::new();
            for (vi, (name, bytes, f)) in variants.iter().enumerate() {
                let mut t = times[vi].clone();
                t.sort_by(|a, b| a.partial_cmp(b).unwrap());
                let us = t[t.len() / 2];
                println!(
                    "  {:>5} N={:>6} K={:>6} {:<11} med {:8.2} us  {:7.1} GB/s  (min {:.2} max {:.2})",
                    tier.code(),
                    n,
                    k,
                    name,
                    us,
                    *bytes as f64 / us / 1e3,
                    t[0],
                    t[t.len() - 1]
                );
                f();
                results.push((name.to_string(), us, read_y()));
            }
            // A8 plain8 vs FP32 plain8(같은 가중치) cos.
            let (pa, pb) = (&results[4].2, &results[5].2);
            let (mut d, mut na, mut nb) = (0f64, 0f64, 0f64);
            for (a, b) in pa.iter().zip(pb.iter()) {
                d += (*a as f64) * (*b as f64);
                na += (*a as f64).powi(2);
                nb += (*b as f64).powi(2);
            }
            let pcos = d / (na.sqrt() * nb.sqrt());
            println!("        p8_plain8: cos {pcos:.9}");
            assert!(pcos >= 0.9999, "p8_plain8 cos {pcos}");
            let base = &results[0].2;
            for (vi, (name, _, out)) in results.iter().enumerate().skip(1).take(2) {
                let (mut dot, mut na, mut nb, mut maxd) = (0f64, 0f64, 0f64, 0f32);
                for (a, b) in base.iter().zip(out.iter()) {
                    dot += (*a as f64) * (*b as f64);
                    na += (*a as f64).powi(2);
                    nb += (*b as f64).powi(2);
                    maxd = maxd.max((a - b).abs());
                }
                let cos = dot / (na.sqrt() * nb.sqrt());
                let exact = base == out;
                println!("        {name}: cos {cos:.9} max|d| {maxd:.3e} bit_exact {exact}");
                if vi == 1 {
                    assert!(exact, "{name} 비트 불일치 (cos {cos})");
                } else {
                    assert!(cos >= 0.9999, "{name} A8 cos {cos} < 0.9999");
                }
            }
        }
    }

    #[test]
    #[ignore = "requires CUDA and embedded Gemma-4 cubins"]
    fn gpu_suppression_masks_target_rows_and_rejects_empty_selection() {
        use crate::{driver::CU_STREAM_NON_BLOCKING, gemma4_dflash::accept_len};

        let driver = CudaDriver::load().unwrap();
        driver.init().unwrap();
        let ctx = driver.primary_ctx_retain(0).unwrap();
        driver.ctx_set_current(ctx).unwrap();
        {
            let kernels = Gemma4Kernels::load(&driver).unwrap();
            let stream = driver.stream_create(CU_STREAM_NON_BLOCKING).unwrap();
            let neg = f32::NEG_INFINITY;
            let values = [[9.0f32, 5.0, 5.0, 1.0], [9.0, 0.0, 6.0, 6.0], [9.0, neg, f32::NAN, neg]];
            let logits = driver.mem_alloc(48).unwrap();
            let ids = driver.mem_alloc(4).unwrap();
            let out = driver.mem_alloc(12).unwrap();
            let part_v = driver.mem_alloc(3 * 64 * 4).unwrap();
            let part_i = driver.mem_alloc(3 * 64 * 4).unwrap();
            let bytes: Vec<_> = values.into_iter().flatten().flat_map(f32::to_le_bytes).collect();
            let suppress = 0u32.to_le_bytes();
            stream.memcpy_h2d_async(&ids, &suppress).unwrap();
            let select = |m: usize, policy| {
                stream.memcpy_h2d_async(&logits, &bytes).unwrap();
                if let Some(policy) = policy {
                    kernels.argmax_2pass_suppressed(&stream, logits.as_raw(), 4, 4, out.as_raw(),
                        part_v.as_raw(), part_i.as_raw(), m, policy).unwrap();
                } else {
                    kernels.argmax_2pass(&stream, logits.as_raw(), 4, 4, out.as_raw(),
                        part_v.as_raw(), part_i.as_raw(), m).unwrap();
                }
                let mut raw = [0u8; 12];
                driver.memcpy_d2h_async_at(&mut raw[..m * 4], out.as_raw(), &stream).unwrap();
                stream.synchronize().unwrap();
                raw[..m * 4].chunks_exact(4)
                    .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
                    .collect::<Vec<_>>()
            };
            assert_eq!(select(3, None), [0, 0, 0]);
            let policy = Some((ids.as_raw(), 1));
            assert_eq!(select(1, policy), [1]);
            let target = select(3, policy);
            assert_eq!(target, [1, 2, u32::MAX]);
            let window = [3, 1, 0]; // One accepted token, then a suppressed draft.
            let keep = accept_len(&window, &target);
            assert_eq!(keep, 2);
            assert_eq!(target[keep - 1], 2); // The fallback is an allowed target token.
        }
        driver.primary_ctx_release(0).unwrap();
    }

    #[test]
    #[ignore = "requires CUDA and a selected Gemma-4 decode cubin"]
    fn gpu_decode_abi_and_multiblock_suppression() {
        let drv = CudaDriver::load().unwrap();
        drv.init().unwrap();
        let ctx = drv.primary_ctx_retain(0).unwrap();
        drv.ctx_set_current(ctx).unwrap();
        {
            let expected = std::env::var("HD_TEST_DECODE_ABI").unwrap_or_else(|_| "policy".into());
            let loaded = Gemma4Kernels::load(&drv);
            if expected == "incompatible" {
                let err = loaded.err().expect("incompatible legacy ABI was accepted");
                assert!(err.contains(ARGMAX_S2) && err.contains("expected exactly 5 parameters"));
                eprintln!("{err}");
            } else {
                assert!(expected == "legacy" || expected == "policy");
                let kernels = loaded.unwrap();
                let stream = drv.stream_create(crate::driver::CU_STREAM_NON_BLOCKING).unwrap();
                const V: usize = 132;
                let mut values = [1f32; V];
                values[129] = 100.0;
                values[130] = f32::INFINITY;
                values[131] = 2.0;
                let bytes: Vec<_> = values.into_iter().flat_map(f32::to_le_bytes).collect();
                let logits = drv.mem_alloc(V * 4).unwrap();
                let out = drv.mem_alloc(4).unwrap();
                let part_v = drv.mem_alloc(64 * 4).unwrap();
                let part_i = drv.mem_alloc(64 * 4).unwrap();
                stream.memcpy_h2d_async(&logits, &bytes).unwrap();
                let read = || {
                    let mut raw = [0u8; 4];
                    stream.memcpy_d2h_async(&mut raw, &out).unwrap();
                    stream.synchronize().unwrap();
                    u32::from_le_bytes(raw)
                };
                kernels.argmax_2pass(&stream, logits.as_raw(), V as u32, V as u32, out.as_raw(),
                    part_v.as_raw(), part_i.as_raw(), 1).unwrap();
                assert_eq!(read(), 130);
                if expected == "legacy" {
                    let err = kernels.require_suppression_abi().unwrap_err();
                    assert!(err.contains(POLICY_ARGMAX_S2) && err.contains("Rebuild"));
                    eprintln!("{err}");
                } else {
                    let ids: Vec<_> = (0..131u32).flat_map(u32::to_le_bytes).collect();
                    let mask = drv.mem_alloc(ids.len()).unwrap();
                    stream.memcpy_h2d_async(&mask, &ids).unwrap();
                    kernels.argmax_2pass_suppressed(&stream, logits.as_raw(), V as u32, V as u32,
                        out.as_raw(), part_v.as_raw(), part_i.as_raw(), 1, (mask.as_raw(), 131)).unwrap();
                    assert_eq!(read(), 131);
                    eprintln!("policy: 131 suppressed IDs across two blocks, selected ID 131");
                }
            }
        }
        drv.primary_ctx_release(0).unwrap();
    }

    /// HD-DEC-SPEED: 검증 M=2..8 packed GEMV(`gemma4_verify4_*`·`gemma4_verify_w16_*`, x 링 스트리밍판과
    /// 작은 K·M≤4 기존판 양쪽)의 행별 출력이 같은 행을 M=1 AR(`p8_gemv`, rows=1)로 돌린 결과와 비트 동일한지.
    #[test]
    #[ignore = "SM86 GPU + 임베디드 gemma4_*_sm86 cubin 필요"]
    fn gpu_verify_rows_match_ar_bitwise() {
        use crate::driver::CU_STREAM_NON_BLOCKING;
        let driver = CudaDriver::load().expect("드라이버");
        driver.init().expect("init");
        let ctx = driver.primary_ctx_retain(0).expect("ctx");
        driver.ctx_set_current(ctx).expect("bind");
        let mut g4 = Gemma4Kernels::load(&driver).expect("gemma4 cubin");
        g4.fast = true;
        let stream = driver.stream_create(CU_STREAM_NON_BLOCKING).expect("stream");
        let words = |t: FitqTier| match t {
            FitqTier::T2 => 16usize,
            FitqTier::T2p5 => 20,
            FitqTier::T3 => 24,
            FitqTier::T3p5 => 28,
            FitqTier::T4 => 32,
            FitqTier::T5 => 40,
            FitqTier::T6 => 48,
        };
        let mut st = 0x9e37_79b9_7f4a_7c15u64;
        let mut rnd = move || {
            st ^= st << 13;
            st ^= st >> 7;
            st ^= st << 17;
            st
        };
        // (tier, N, K): NW8 링판(K>3072), NW8 작은 K(M≤4 기존판·M>4 링판), NW16 양쪽.
        let shapes = [
            (FitqTier::T6, 4096usize, 3840usize),
            (FitqTier::T6, 3840, 15360),
            (FitqTier::T6, 4096, 2816),
            (FitqTier::T4, 2816, 2112),
            (FitqTier::T3, 2048, 4096),
            (FitqTier::T5, 1536, 2816),
            (FitqTier::T2p5, 8192, 2816),
        ];
        for (tier, n, k) in shapes {
            let wbytes = (n / 16) * (k / 16) * words(tier) * 4;
            let wv: Vec<u8> = (0..wbytes).map(|_| rnd() as u8).collect();
            let sr: Vec<u8> = (0..n).flat_map(|_| 0x3C00u16.to_le_bytes()).collect();
            let xq: Vec<u8> = (0..8 * k).map(|_| rnd() as u8).collect();
            let xs: Vec<u8> = (0..8 * (k / 64))
                .flat_map(|_| {
                    let a = (rnd() % 1000) as f32 / 1.0e5 + 1.0e-4;
                    let b = (rnd() % 2001) as f32 - 1000.0;
                    [a.to_le_bytes(), b.to_le_bytes()].concat()
                })
                .collect();
            let dw = driver.mem_alloc(wbytes).unwrap();
            let dsr = driver.mem_alloc(sr.len()).unwrap();
            let dxq = driver.mem_alloc(xq.len()).unwrap();
            let dxs = driver.mem_alloc(xs.len()).unwrap();
            let dy = driver.mem_alloc(8 * n * 4).unwrap();
            let dy1 = driver.mem_alloc(n * 4).unwrap();
            stream.memcpy_h2d_async(&dw, &wv).unwrap();
            stream.memcpy_h2d_async(&dsr, &sr).unwrap();
            stream.memcpy_h2d_async(&dxq, &xq).unwrap();
            stream.memcpy_h2d_async(&dxs, &xs).unwrap();
            let read = |buf: &crate::driver::DeviceBuf<'_>, len: usize| {
                let mut out = vec![0u8; len * 4];
                stream.memcpy_d2h_async(&mut out, buf).unwrap();
                stream.synchronize().unwrap();
                out.chunks(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect::<Vec<u32>>()
            };
            let unit = 0.01f32;
            let mut ar = Vec::with_capacity(8);
            for j in 0..8 {
                let (xqj, xsj) = (dxq.as_raw() + (j * k) as u64, dxs.as_raw() + (j * (k / 64) * 8) as u64);
                g4.p8_gemv(&stream, tier, xqj, xsj, dw.as_raw(), dsr.as_raw(), dy1.as_raw(), n, k, unit, 1).unwrap();
                ar.push(read(&dy1, n));
            }
            for m in 2..=8usize {
                g4.p8_gemv(&stream, tier, dxq.as_raw(), dxs.as_raw(), dw.as_raw(), dsr.as_raw(), dy.as_raw(), n, k, unit, m)
                    .unwrap();
                let y = read(&dy, m * n);
                for j in 0..m {
                    assert_eq!(&y[j * n..(j + 1) * n], &ar[j][..], "{tier:?} N={n} K={k} M={m} 행 {j} 비트 불일치");
                }
            }
        }
    }

    /// HD-P3-B2: `rht_in_q8`의 y가 `qwen4_rht_in_f32`와 비트 동일하고, xq/xs가 `quant_q8b64(y)`와 같은지.
    #[test]
    #[ignore = "SM86 GPU + 임베디드 cubin 필요"]
    fn gpu_rht_in_q8_matches_rht_in_and_quant() {
        use crate::driver::CU_STREAM_NON_BLOCKING;
        use crate::qwen4_fitq_gpu::Qwen4Kernels;
        let driver = CudaDriver::load().expect("드라이버");
        driver.init().expect("init");
        let ctx = driver.primary_ctx_retain(0).expect("ctx");
        driver.ctx_set_current(ctx).expect("bind");
        let g4 = Gemma4Kernels::load(&driver).expect("gemma4 cubin");
        let q4 = Qwen4Kernels::load(&driver).expect("qwen4 cubin");
        let stream = driver.stream_create(CU_STREAM_NON_BLOCKING).expect("stream");
        let mut st = 0x9e37_79b9_7f4a_7c15u64;
        // 워프 셔플 5단 뒤 공유 메모리로 옮기는 모든 회전 폭과 실제 모델의 비정방 입력.
        for &(k, rot) in &[
            (2816usize, 64usize), (3840, 128), (5376, 256), (4096, 512), (15360, 1024),
            (8192, 2048), (16384, 4096), (8192, 8192), (21504, 256),
        ] {
            let xv: Vec<u8> = (0..k)
                .flat_map(|_| {
                    st ^= st << 13;
                    st ^= st >> 7;
                    st ^= st << 17;
                    ((st % 20001) as f32 / 1000.0 - 10.0).to_le_bytes()
                })
                .collect();
            let sg: Vec<u8> = (0..k / 8).map(|i| (i as u8).wrapping_mul(37) ^ 0x5a).collect();
            let up = |b: &[u8]| {
                let d = driver.mem_alloc(b.len().max(256)).unwrap();
                stream.memcpy_h2d_async(&d, b).unwrap();
                d
            };
            let (dx, dsg) = (up(&xv), up(&sg));
            let (dy0, dy1) = (driver.mem_alloc(k * 4).unwrap(), driver.mem_alloc(k * 4).unwrap());
            let (dq0, dq1) = (driver.mem_alloc(k).unwrap(), driver.mem_alloc(k).unwrap());
            let (ds0, ds1) = (driver.mem_alloc(k / 8).unwrap(), driver.mem_alloc(k / 8).unwrap());
            q4.rht_in(&stream, dx.as_raw(), dsg.as_raw(), dy0.as_raw(), 1, k, rot).unwrap();
            g4.quant_q8b64(&stream, dy0.as_raw(), dq0.as_raw(), ds0.as_raw(), k, 1).unwrap();
            g4.rht_in_q8(&stream, dx.as_raw(), dsg.as_raw(), dy1.as_raw(), dq1.as_raw(), ds1.as_raw(), 1, k, rot)
                .unwrap();
            let rd = |d: &crate::driver::DeviceBuf<'_>, n: usize| {
                let mut o = vec![0u8; n];
                stream.memcpy_d2h_async(&mut o, d).unwrap();
                stream.synchronize().unwrap();
                o
            };
            assert_eq!(rd(&dy0, k * 4), rd(&dy1, k * 4), "y K={k} rot={rot}");
            assert_eq!(rd(&dq0, k), rd(&dq1, k), "xq K={k} rot={rot}");
            assert_eq!(rd(&ds0, k / 8), rd(&ds1, k / 8), "xs K={k} rot={rot}");
            println!("  rht_in_q8 K={k} rot={rot}: y/xq/xs 비트 동일");
        }
    }

    /// HD-P3-B3: 완전 전개판(`*_n{11,15,21}`, `gemma4_router_topk_e128`)과 지속형 `gemma4_verify_plain_p`가
    /// 원판(`gemma4_residual_norm_f32`·`moe_pre`·`moe_tail`·`router_softmax_topk`·`gemma4_verify_plain`)과 비트 동일한지.
    #[test]
    #[ignore = "SM86 GPU + 임베디드 gemma4_*_sm86 cubin 필요"]
    fn gpu_hd_p3b3_fast_kernels_match_original() {
        use crate::driver::CU_STREAM_NON_BLOCKING;
        let driver = CudaDriver::load().expect("드라이버");
        driver.init().expect("init");
        let ctx = driver.primary_ctx_retain(0).expect("ctx");
        driver.ctx_set_current(ctx).expect("bind");
        let mut fast = Gemma4Kernels::load(&driver).expect("gemma4 cubin");
        fast.fast = true;
        let mut orig = Gemma4Kernels::load(&driver).expect("gemma4 cubin");
        orig.fast = false;
        let stream = driver.stream_create(CU_STREAM_NON_BLOCKING).expect("stream");
        let mut st = 0x2545_f491_4f6c_dd1du64;
        let mut rnd = move |n: usize, scale: f32| -> Vec<f32> {
            (0..n)
                .map(|_| {
                    st ^= st << 13;
                    st ^= st >> 7;
                    st ^= st << 17;
                    ((st % 20001) as f32 / 10000.0 - 1.0) * scale
                })
                .collect()
        };
        let f32b = |v: &[f32]| v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>();
        let bf16b = |v: &[f32]| v.iter().flat_map(|x| ((x.to_bits() >> 16) as u16).to_le_bytes()).collect::<Vec<u8>>();
        let up = |b: &[u8]| {
            let d = driver.mem_alloc(b.len().max(256)).unwrap();
            stream.memcpy_h2d_async(&d, b).unwrap();
            stream.synchronize().unwrap();
            d
        };
        let rd = |d: &crate::driver::DeviceBuf<'_>, n: usize| {
            let mut o = vec![0u8; n];
            stream.memcpy_d2h_async(&mut o, d).unwrap();
            stream.synchronize().unwrap();
            o
        };
        let eps = 1e-6f32;
        for &h in &[2816usize, 3840, 5376] {
            for &rows in &[1usize, 8] {
                let n = rows * h;
                let (x, res, w, w2, ls) = (rnd(n, 4.0), rnd(n, 2.0), rnd(h, 1.5), rnd(h, 1.5), rnd(1, 1.0));
                let (dx, dw, dw2, dls) = (up(&f32b(&x)), up(&bf16b(&w)), up(&bf16b(&w2)), up(&bf16b(&ls)));
                let mut outs = Vec::new();
                for k in [&orig, &fast] {
                    let dres = up(&f32b(&res));
                    let dy2 = driver.mem_alloc(n * 4).unwrap();
                    k.residual_norm(&stream, dx.as_raw(), dw.as_raw(), dres.as_raw(), dls.as_raw(), dres.as_raw(),
                        dw2.as_raw(), dy2.as_raw(), h, eps, rows).unwrap();
                    outs.push((rd(&dres, n * 4), rd(&dy2, n * 4)));
                }
                assert_eq!(outs[0], outs[1], "residual_norm H={h} rows={rows}");
                if h == 2816 {
                    let (d0, r1, r2) = (rnd(n, 3.0), rnd(h, 1.0), rnd(h, 1.0));
                    let mut po = Vec::new();
                    for k in [&orig, &fast] {
                        let (dd, dbr, dri) = (up(&f32b(&d0)), driver.mem_alloc(n * 4).unwrap(), driver.mem_alloc(n * 4).unwrap());
                        k.moe_pre(&stream, dd.as_raw(), dx.as_raw(), dw.as_raw(), up(&bf16b(&r1)).as_raw(),
                            up(&bf16b(&r2)).as_raw(), dbr.as_raw(), dri.as_raw(), h, eps, rows).unwrap();
                        po.push((rd(&dd, n * 4), rd(&dbr, n * 4), rd(&dri, n * 4)));
                    }
                    assert_eq!(po[0], po[1], "moe_pre rows={rows}");
                    let mut pt = Vec::new();
                    for k in [&orig, &fast] {
                        let (dbr, dxx, dyn_) = (up(&f32b(&res)), up(&f32b(&x)), driver.mem_alloc(n * 4).unwrap());
                        k.moe_tail(&stream, up(&f32b(&d0)).as_raw(), dw.as_raw(), dbr.as_raw(), dw2.as_raw(), dls.as_raw(),
                            dxx.as_raw(), up(&bf16b(&r1)).as_raw(), dyn_.as_raw(), h, eps, rows).unwrap();
                        pt.push((rd(&dbr, n * 4), rd(&dxx, n * 4), rd(&dyn_, n * 4)));
                    }
                    assert_eq!(pt[0], pt[1], "moe_tail rows={rows}");
                    let (sc, pes) = (rnd(rows * 128, 6.0), rnd(128, 1.0));
                    let mut pr = Vec::new();
                    for k in [&orig, &fast] {
                        let (di, dw8) = (driver.mem_alloc(rows * 8 * 4).unwrap(), driver.mem_alloc(rows * 8 * 4).unwrap());
                        k.router_softmax_topk(&stream, up(&f32b(&sc)).as_raw(), up(&bf16b(&pes)).as_raw(), di.as_raw(),
                            dw8.as_raw(), rows, 128, 8).unwrap();
                        pr.push((rd(&di, rows * 32), rd(&dw8, rows * 32)));
                    }
                    assert_eq!(pr[0], pr[1], "router rows={rows}");
                }
                println!("  H={h} rows={rows}: 완전 전개판 비트 동일");
            }
        }
        // 지속형 plain8 다행 GEMV vs gemma4_verify_plain(N >= 16384, M = 2..8).
        let (nn, kk) = (16384usize, 2816usize);
        let wv: Vec<u8> = rnd(nn * kk, 1.0).iter().map(|v| ((v + 1.0) * 127.0) as u8).collect();
        // 양의 유한 f16 행 스케일(지수 0x08~0x0b 구간).
        let sr: Vec<u8> = (0..nn).flat_map(|i| (0x2000u16 + ((i * 37) % 0x0fff) as u16).to_le_bytes()).collect();
        let (dw, dsr) = (up(&wv), up(&sr));
        for &m in &[2usize, 7, 8] {
            let xq: Vec<u8> = rnd(m * kk, 1.0).iter().map(|v| (v * 127.0) as i8 as u8).collect();
            let xs: Vec<f32> = rnd(m * kk / 64 * 2, 0.05);
            let (dq, ds) = (up(&xq), up(&f32b(&xs)));
            let mut ys = Vec::new();
            for k in [&orig, &fast] {
                let dy = driver.mem_alloc(m * nn * 4).unwrap();
                k.p8_plain8(&stream, dq.as_raw(), ds.as_raw(), dw.as_raw(), dsr.as_raw(), dy.as_raw(), nn, kk, m).unwrap();
                ys.push(rd(&dy, m * nn * 4));
            }
            assert_eq!(ys[0], ys[1], "verify_plain_p M={m}");
            println!("  verify_plain_p N={nn} K={kk} M={m}: 비트 동일");
        }
    }

    #[test]
    fn hd_p3b3_helpers() {
        assert_eq!(fast_norm_ni(2816), Some(11));
        assert_eq!(fast_norm_ni(3840), Some(15));
        assert_eq!(fast_norm_ni(5376), Some(21));
        assert_eq!(fast_norm_ni(4096), None);
        assert_eq!(fast_norm_ni(5377), None);
        assert!(fq2_mma_supported(8) && fq2_mma_supported(11) && !fq2_mma_supported(12) && !fq2_mma_supported(15));
        assert_eq!(moe_group_parts(1 << 20), (1 << 20, (1 << 20) + 512, (1 << 20) + 1024, (1 << 20) + 9216));
        assert!(MOE_GROUP_BYTES >= 4 * (128 + 128 + 2048 + 1));
    }

    #[test]
    fn fused_norm_smem_fits_three_models() {
        assert_eq!(fused_norm_smem(5376, 1).unwrap(), 21504);
        assert_eq!(fused_norm_smem(2816, 2).unwrap(), 22528);
        assert!(fused_norm_smem(8192, 2).is_err());
    }

    #[test]
    fn pk_symbols_and_plan() {
        assert_eq!(pk_gemv_symbol(FitqTier::T3p5, 8).unwrap(), "gemma4_pk_gemv_t3p5_w8");
        assert!(pk_gemv_symbol(FitqTier::T4, 4).is_err());
        assert_eq!(pk_moe_symbol(true, 16).unwrap(), "gemma4_pk_moe_gu_w16");
        assert_eq!(pk_moe_symbol(false, 2).unwrap(), "gemma4_pk_moe_dn_w2");
        assert_eq!(p8_moe_symbol(true, 8).unwrap(), "gemma4_p8_moe_gu_w8");
        assert!(p8_moe_symbol(true, 2).is_err());
        assert_eq!(p8_gemv_symbol(FitqTier::T3p5, 16).unwrap(), "gemma4_p8_gemv_t3p5_w16");
        assert!(a8_k_supported(704) && a8_k_supported(21504) && !a8_k_supported(720) && !a8_k_supported(64 * 385));
        let q = plan_quant_q8b64(704, 8).unwrap();
        assert_eq!(q.grid, [11, 1, 1]);
        assert!(pk_moe_symbol(true, 2).is_err());
        let p = plan_pk_gemv(2816, 704, 8, 8).unwrap();
        assert_eq!((p.grid, p.block, p.smem), ([176, 8, 1], 256, 0));
        assert!(plan_pk_gemv(2817, 704, 8, 1).is_err());
        assert!(plan_pk_gemv(2816, 0, 8, 1).is_err());
    }

    #[test]
    fn kernel_symbol_list_matches_cuda_contract() {
        let mut seen = std::collections::BTreeSet::new();
        for sym in GEMMA4_KERNEL_SYMBOLS {
            assert!(sym.starts_with("gemma4_"), "심볼 접두 오류: {sym}");
            assert!(seen.insert(sym), "중복 심볼: {sym}");
        }
        let expected = [
            "gemma4_rmsnorm_direct_f32",
            "gemma4_rmsnorm_residual_scale_f32",
            "gemma4_vec_add_f32",
            "gemma4_embed_scale_f32",
            "gemma4_qk_norm_rope_f32",
            "gemma4_v_unit_norm_f32",
            "gemma4_kv_append_swa_i8",
            "gemma4_kv_append_rawwk_i8",
            "gemma4_attn_swa_decode_i8",
            "gemma4_attn_global_rawwk_decode_i8",
            "gemma4_attn_splitkv_reduce_f32",
            "gemma4_geglu_f32",
            "gemma4_geglu_interleaved_f32",
            "gemma4_router_prep_f32",
            "gemma4_router_softmax_topk_f32",
            "gemma4_moe_accum_slot_f32",
            "gemma4_logit_softcap_f32",
            "gemma4_rht_out_f32",
            "gemma4_moe_gu_post_f32",
            "gemma4_moe_dn_reduce_f32",
            "gemma4_moe_gu_post_r64_f32",
            "gemma4_moe_gu_post_r64_fq2_f32",
            "gemma4_residual_norm_f32",
            "gemma4_moe_pre_f32",
            "gemma4_moe_tail_f32",
            "gemma4_quant_q8b64_f32",
            "gemma4_rht_in_q8_f32",
        ];
        assert_eq!(GEMMA4_KERNEL_SYMBOLS.len(), expected.len());
        for (got, exp) in GEMMA4_KERNEL_SYMBOLS.iter().zip(expected.iter()) {
            assert_eq!(got, exp);
        }
    }

    #[test]
    fn pointer_validation_rejects_null_and_misaligned() {
        assert!(check_device_ptr("p", 0, 4).is_err());
        assert!(check_device_ptr("p", 2, 4).is_err());
        assert!(check_device_ptr("p", 8, 4).is_ok());
        assert!(check_bf16_ptr("w", 1).is_err());
        assert!(check_bf16_ptr("w", 2).is_ok());
        assert!(check_kv_ptr("kv", 8).is_err());
        assert!(check_kv_ptr("kv", 256).is_ok());
        assert!(check_opt_device_ptr("lc", 0, 2).is_ok());
        assert!(check_opt_device_ptr("lc", 1, 2).is_err());
        assert!(check_f32_ptr("x", 0).is_err());
        assert!(check_i32_ptr("pos", 2).is_err());
        assert!(check_eps(0.0).is_err());
        assert!(check_eps(f32::NAN).is_err());
        assert!(check_eps(1e-6).is_ok());
    }

    #[test]
    fn shape_validation_rejects_bad_dims_and_kv_contract() {
        assert!(plan_rmsnorm_direct(0, 16).is_err());
        assert!(plan_rmsnorm_direct(1, 0).is_err());
        assert!(plan_qk_norm_rope(1, 2, 255, 127).is_err());
        assert!(plan_qk_norm_rope(1, 2, 256, 0).is_err());
        assert!(plan_qk_norm_rope(1, 2, 256, 129).is_err());
        assert!(plan_v_unit_norm(1, 0, 256).is_err());
        assert!(plan_kv_append_swa(1, 1, 100, 1024, 4160, 100, 200).is_err());
        assert!(plan_router_softmax_topk(1, 0, 1).is_err());
        assert!(plan_router_softmax_topk(1, 257, 1).is_err());
        assert!(plan_router_softmax_topk(1, 8, 9).is_err());
        assert!(plan_moe_accum_slot(1, 16, 8, 8).is_err());
        assert!(plan_logit_softcap(0, 30.0).is_err());
        assert!(plan_logit_softcap(4, 0.0).is_err());
        assert!(plan_logit_softcap(4, f32::INFINITY).is_err());

        // 26B SWA: n_kv=8, head_dim=256 → vec=2048, meta_offset=4096,
        // cell_elems=4096 → meta_bytes=64, cell_bytes=4160.
        let v = 8 * 256;
        let meta_off = 2 * v;
        let cell = meta_off as u64 + kv_int8_meta_bytes(2 * v);
        assert_eq!(cell, 4160);
        assert!(plan_kv_append_swa(1, 8, 256, 1024, cell, v as u64, meta_off as u64).is_ok());
        assert!(plan_kv_append_swa(1, 8, 256, 1024, cell - 16, v as u64, meta_off as u64).is_err());
        assert!(plan_kv_append_swa(1, 8, 256, 1024, cell, (v - 1) as u64, meta_off as u64).is_err());
        assert!(plan_attn_swa_decode(1, 16, 8, 1024, cell, v as u64, meta_off as u64).is_ok());
        assert!(plan_attn_swa_decode(1, 15, 8, 1024, cell, v as u64, meta_off as u64).is_err());

        // Global raw Wk: 26B n_kv=2, head_dim=512 → vec=1024, meta=16, cell=1040.
        let gvec = 2 * 512;
        let gmeta = kv_int8_meta_bytes(gvec) as usize;
        assert_eq!(gmeta, 16);
        assert!(plan_kv_append_rawwk(1, 2, 512, 262_144, (gvec + gmeta) as u64, gvec as u64).is_ok());
        assert!(plan_kv_append_rawwk(1, 2, 512, 0, (gvec + gmeta) as u64, gvec as u64).is_err());
        assert!(plan_attn_global_rawwk_decode(1, 16, 2, (gvec + gmeta) as u64, gvec as u64).is_ok());
        assert!(plan_attn_global_rawwk_decode(1, 16, 2, (gvec + gmeta - 1) as u64, gvec as u64).is_err());
    }

    #[test]
    fn launch_plans_match_grid_block_smem() {
        let p = plan_rmsnorm_direct(3, 2816).unwrap();
        assert_eq!(p, Gemma4LaunchPlan { grid: [3, 1, 1], block: 256, smem: 0 });
        let p = plan_qk_norm_rope(1, 16, 256, 128).unwrap();
        assert_eq!(p, Gemma4LaunchPlan { grid: [4, 1, 1], block: 128, smem: 0 });
        let p = plan_v_unit_norm(1, 8, 256).unwrap();
        assert_eq!(p, Gemma4LaunchPlan { grid: [2, 1, 1], block: 128, smem: 0 });

        let v = 8 * 256;
        let meta_off = 2 * v;
        let cell = meta_off as u64 + kv_int8_meta_bytes(2 * v);
        let p = plan_kv_append_swa(2, 8, 256, 1024, cell, v as u64, meta_off as u64).unwrap();
        assert_eq!(p.grid, [32, 2, 1]);
        assert_eq!((p.block, p.smem), (128, 0));
        let p = plan_attn_swa_decode(1, 16, 8, 1024, cell, v as u64, meta_off as u64).unwrap();
        assert_eq!(p.grid, [16, GEMMA4_ATTN_SPLITS as u32, 1]);
        assert_eq!((p.block, p.smem), (128, 0));

        let gvec = 2 * 512;
        let gcell = gvec as u64 + kv_int8_meta_bytes(gvec);
        let p = plan_kv_append_rawwk(2, 2, 512, 1024, gcell as u64, gvec as u64).unwrap();
        assert_eq!(p.grid, [8, 2, 1]);
        assert_eq!((p.block, p.smem), (128, 0));
        let p = plan_attn_global_rawwk_decode(1, 16, 2, gcell as u64, gvec as u64).unwrap();
        assert_eq!(p.grid, [16, GEMMA4_ATTN_SPLITS as u32, 1]);
        assert_eq!((p.block, p.smem), (128, 0));
        let p = plan_attn_splitkv_reduce(1, 32, 512).unwrap();
        assert_eq!(p, Gemma4LaunchPlan { grid: [32, 1, 1], block: 128, smem: 0 });
        assert!(plan_attn_splitkv_reduce(1, 32, 128).is_err());
        assert!(plan_attn_splitkv_reduce(0, 32, 256).is_err());

        let p = plan_geglu(257).unwrap();
        assert_eq!(p.grid, [2, 1, 1]);
        assert_eq!((p.block, p.smem), (256, 0));
        let p = plan_geglu_interleaved(2, 704).unwrap();
        assert_eq!(p.grid, [3, 2, 1]);
        assert_eq!((p.block, p.smem), (256, 0));
        let p = plan_router_prep(8, 2816).unwrap();
        assert_eq!(p.grid, [8, 1, 1]);
        let p = plan_router_softmax_topk(8, 128, 8).unwrap();
        assert_eq!(p.grid, [8, 1, 1]);
        assert_eq!((p.block, p.smem), (128, 0));
        let p = plan_moe_accum_slot(8, 2816, 8, 7).unwrap();
        assert_eq!(p.grid, [11, 8, 1]);
        assert_eq!((p.block, p.smem), (256, 0));
        let p = plan_logit_softcap(262_144, 30.0).unwrap();
        assert_eq!(p.grid, [1024, 1, 1]);
        assert_eq!((p.block, p.smem), (256, 0));
        let p = plan_elem256(1, "n").unwrap();
        assert_eq!(p.grid, [1, 1, 1]);
    }

    /// 분할 기하: 모든 키가 정확히 1회 덮이고, 활성 분할 수 <= S, 빈 분할 없음(경계 포함).
    #[test]
    fn splitkv_geom_covers_each_key_once_with_boundaries() {
        let s = GEMMA4_ATTN_SPLITS;
        let poss = [0usize, 1, 2, 3, 30, 31, 32, 33, 63, 64, 65, 525, 526, 1022, 1023, 1024, 1025, 2100, 4095, 262_143];
        for &window in &[0usize, 1, 4, 1024] {
            for &pos in &poss {
                let (lo, chunk, n_active) = attn_split_geom(pos, window, s);
                let exp_lo = if window > 0 { (pos + 1).saturating_sub(window) } else { 0 };
                assert_eq!(lo, exp_lo, "pos {pos} window {window}");
                assert!(chunk >= 1 && n_active >= 1 && n_active <= s);
                let mut hit = vec![0u8; pos + 1 - lo];
                for sp in 0..s {
                    let t0 = lo + sp * chunk;
                    let t1 = (t0 + chunk).min(pos + 1);
                    if sp >= n_active {
                        continue; // 커널은 블록 균일 조기 리턴
                    }
                    assert!(t0 < t1, "활성 분할 {sp}이 비었다(pos {pos} window {window})");
                    for t in t0..t1 {
                        hit[t - lo] += 1;
                    }
                }
                assert!(hit.iter().all(|&h| h == 1), "pos {pos} window {window}");
            }
        }
        // 대표 지점: pos=526 Global → chunk 17, 활성 31 / pos=2100 SWA(1024) → chunk 32, 활성 32.
        assert_eq!(attn_split_geom(526, 0, s), (0, 17, 31));
        assert_eq!(attn_split_geom(2100, 1024, s), (1077, 32, 32));
        assert_eq!(attn_split_geom(0, 0, s), (0, 1, 1));
    }

    /// 커널과 같은 분할·워프 인터리브·블록 병합·축약 순서를 CPU로 재현해 직접 softmax와 비교.
    fn splitkv_attend_emulated(scores: &[f32], vals: &[Vec<f32>], pos: usize, window: usize) -> Vec<f32> {
        let hd = vals[0].len();
        let s = GEMMA4_ATTN_SPLITS;
        let (lo, chunk, n_active) = attn_split_geom(pos, window, s);
        let mut parts: Vec<(f32, f32, Vec<f32>)> = Vec::new();
        for sp in 0..n_active {
            let t0 = lo + sp * chunk;
            let t1 = (t0 + chunk).min(pos + 1);
            let mut warps = Vec::new();
            for w in 0..4 {
                let (mut m, mut l, mut acc) = (-3.402_823_5e38f32, 0f32, vec![0f32; hd]);
                let mut t = t0 + w;
                while t < t1 {
                    let nm = m.max(scores[t]);
                    let corr = (m - nm).exp();
                    let p = (scores[t] - nm).exp();
                    l = l * corr + p;
                    m = nm;
                    for d in 0..hd {
                        acc[d] = acc[d] * corr + p * vals[t][d];
                    }
                    t += 4;
                }
                warps.push((m, l, acc));
            }
            let bm = warps.iter().fold(f32::MIN, |a, w| a.max(w.0));
            let mut o = vec![0f32; hd];
            let mut bl = 0f32;
            for (m, l, acc) in &warps {
                let c = (m - bm).exp();
                for d in 0..hd {
                    o[d] += acc[d] * c;
                }
                bl += l * c;
            }
            parts.push((bm, bl, o));
        }
        let gm = parts.iter().fold(f32::MIN, |a, p| a.max(p.0));
        let ws: Vec<f32> = parts.iter().map(|p| (p.0 - gm).exp()).collect();
        let gl: f32 = parts.iter().zip(&ws).map(|(p, w)| p.1 * w).sum();
        (0..hd)
            .map(|d| parts.iter().zip(&ws).map(|(p, w)| p.2[d] * w).sum::<f32>() / gl)
            .collect()
    }

    #[test]
    fn splitkv_online_softmax_matches_direct_softmax() {
        let mut st = 0x9e37_79b9_7f4a_7c15u64;
        let mut rnd = || {
            st ^= st << 13;
            st ^= st >> 7;
            st ^= st << 17;
            ((st >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
        };
        let hd = 16;
        for &(pos, window, scale) in &[(0usize, 0usize, 1.0f32), (5, 4, 8.0), (526, 0, 20.0), (2100, 1024, 30.0), (1500, 0, 60.0)] {
            let scores: Vec<f32> = (0..=pos).map(|_| rnd() * scale).collect();
            let vals: Vec<Vec<f32>> = (0..=pos).map(|_| (0..hd).map(|_| rnd()).collect()).collect();
            let got = splitkv_attend_emulated(&scores, &vals, pos, window);
            let lo = if window > 0 { (pos + 1).saturating_sub(window) } else { 0 };
            let mx = scores[lo..].iter().copied().fold(f32::MIN, f32::max);
            let e: Vec<f64> = scores[lo..].iter().map(|&x| ((x - mx) as f64).exp()).collect();
            let z: f64 = e.iter().sum();
            for d in 0..hd {
                let want: f64 = e.iter().zip(&vals[lo..]).map(|(p, v)| p * v[d] as f64).sum::<f64>() / z;
                assert!((got[d] as f64 - want).abs() < 2e-5, "pos {pos} d {d}: {} vs {want}", got[d]);
            }
        }
    }

    /// 분할된 Gemma 4 CUDA 소스 전체(공용 헤더 + 모듈 10개) — 소스 계약 테스트용.
    const GEMMA4_CUDA_SRC: [&str; 11] = [
        include_str!("../../../kernels/sm86/gemma4_common.cuh"),
        include_str!("../../../kernels/sm86/gemma4_decode_sm86.cu"),
        include_str!("../../../kernels/sm86/gemma4_pk_sm86.cu"),
        include_str!("../../../kernels/sm86/gemma4_p8_sm86.cu"),
        include_str!("../../../kernels/sm86/gemma4_verify_sm86.cu"),
        include_str!("../../../kernels/sm86/gemma4_fq2_sm86.cu"),
        include_str!("../../../kernels/sm86/gemma4_prefill_sm86.cu"),
        include_str!("../../../kernels/sm86/gemma4_imma_sm86.cu"),
        include_str!("../../../kernels/sm86/gemma4_dflash_sm86.cu"),
        include_str!("../../../kernels/sm86/gemma4_sparse_dec_sm86.cu"),
        include_str!("../../../kernels/sm86/gemma4_gemm_sm86.cu"),
    ];

    /// `GEMMA4_CUBIN_STEMS` ↔ `kernels/sm86/gemma4_*_sm86.cu` 1:1(누락·고아·구 모놀리스 없음).
    #[test]
    fn cubin_stems_match_kernel_sources() {
        let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../kernels/sm86");
        let mut on_disk: Vec<String> = std::fs::read_dir(&dir)
            .unwrap()
            .filter_map(|e| e.ok()?.file_name().into_string().ok())
            .filter(|n| n.starts_with("gemma4_") && n.ends_with("_sm86.cu"))
            .map(|n| n.trim_end_matches(".cu").to_owned())
            .collect();
        on_disk.sort();
        let mut stems: Vec<String> = GEMMA4_CUBIN_STEMS.iter().map(|s| s.to_string()).collect();
        stems.sort();
        assert_eq!(on_disk, stems, "GEMMA4_CUBIN_STEMS와 gemma4_*_sm86.cu가 어긋남");
        assert!(stems.windows(2).all(|w| w[0] != w[1]), "stem 중복");
        assert!(!dir.join("gemma4_sm86.cu").exists(), "분할 전 모놀리스가 남아 있다");
        assert!(dir.join("gemma4_common.cuh").is_file());
        // 모듈 .cu는 공용 헤더만 include하고 공용 헤더(`gemma4_common.cuh`)엔 커널 정의가 없다.
        assert!(GEMMA4_CUDA_SRC[1..].iter().all(|m| m.contains("#include \"gemma4_common.cuh\"")));
        let defined = |l: &str| l.contains("__global__") && !l.trim_start().starts_with("//") && !l.contains("##");
        assert!(!GEMMA4_CUDA_SRC[0].lines().any(defined), "common 헤더에 직접 정의된 커널이 있다");
    }

    /// 커널 이름 → 모듈 라우팅: 첫 조회 때 앞 모듈부터 탐색해 캐시하고, 이후엔 탐색하지 않는다.
    #[test]
    fn route_resolution_caches_first_module() {
        let mut routes = HashMap::new();
        let mut probes = 0;
        assert_eq!(resolve_route(&mut routes, 4, "a", |i| { probes += 1; i == 2 }), Some(2));
        assert_eq!(probes, 3, "0,1,2번 모듈만 탐색");
        assert_eq!(resolve_route(&mut routes, 4, "a", |_| panic!("캐시 적중인데 탐색함")), Some(2));
        assert_eq!(resolve_route(&mut routes, 4, "zzz", |_| false), None);
        assert!(!routes.contains_key("zzz"), "없는 이름은 캐시하지 않는다");
        assert_eq!(resolve_route(&mut routes, 4, "dup", |i| i >= 1), Some(1), "앞 모듈 우선");
        assert_eq!(resolve_route(&mut routes, 0, "x", |_| true), None);
    }

    /// CUDA 소스와 호스트 상수·식 계약(분할 상한·기하·빈 분할 조기 리턴·축약 커널 존재).
    #[test]
    fn splitkv_cuda_source_contract() {
        let src = GEMMA4_CUDA_SRC.concat();
        let src = src.as_str();
        assert!(src.contains(&format!("#define G4_ATTN_MAX_SPLITS {GEMMA4_ATTN_SPLITS}")));
        assert!(src.contains("const int c = (n + n_splits - 1) / n_splits;"));
        assert!(src.contains("*n_active = (n + c - 1) / c;"));
        // SWA·Global 정독 + HD-DEC-LONG 희소 스텝(정독 행 dmix·희소 행 gsparse) 4곳.
        assert_eq!(src.matches("if (split >= n_active) return;  // 블록 균일 가드(빈 분할)").count(), 4);
        assert!(src.contains("extern \"C\" __global__ void __launch_bounds__(128)\ngemma4_attn_splitkv_reduce_f32"));
        // 디코드 어텐션 커널은 위치를 디바이스 positions에서만 읽는다(그래프 호환).
        assert!(src.contains("const int pos = positions[m];"));
        let (po, pml) = attn_partial_elems(1, 32, 512).unwrap();
        assert_eq!((po, pml), (32 * GEMMA4_ATTN_SPLITS * 512, 32 * GEMMA4_ATTN_SPLITS * 2));
    }

    /// GPU: 실제 26B 형상·긴 문맥에서 Split-KV 디코드(부분합+축약)가 f64 CPU 참조와 일치.
    /// SWA: n_q 16/n_kv 8, window 1024, pos 2100(링 랩). Global: n_q 16/n_kv 2, pos 2047·5.
    #[test]
    #[ignore = "SM86 GPU + 임베디드 gemma4_*_sm86 cubin 필요"]
    fn gpu_attn_splitkv_matches_cpu_long_context() {
        use crate::driver::CU_STREAM_NON_BLOCKING;
        let mut st = 0x2545_f491_4f6c_dd1du64;
        let mut rnd = move || {
            st ^= st << 13;
            st ^= st >> 7;
            st ^= st << 17;
            (st >> 11) as f64 / (1u64 << 53) as f64
        };
        // fp16 정확 표현 스케일: (1024+m)/1024 * 2^e.
        let f16 = |e: i32, r: f64| -> (u16, f32) {
            let m = (r * 1024.0) as u32 & 1023;
            (((e + 15) as u16) << 10 | m as u16, (1024 + m) as f32 / 1024.0 * 2f32.powi(e))
        };
        let driver = CudaDriver::load().expect("드라이버");
        driver.init().expect("init");
        let ctx = driver.primary_ctx_retain(0).expect("ctx");
        driver.ctx_set_current(ctx).expect("ctx bind");
        let k = Gemma4Kernels::load(&driver).expect("cubin");
        let stream = driver.stream_create(CU_STREAM_NON_BLOCKING).expect("stream");
        let up = |bytes: &[u8]| {
            let b = driver.mem_alloc(bytes.len().max(256)).expect("alloc");
            stream.memcpy_h2d_async(&b, bytes).expect("h2d");
            b
        };
        let f32b = |v: &[f32]| -> Vec<u8> { v.iter().flat_map(|x| x.to_le_bytes()).collect() };
        let (n_q, hd_s, hd_g) = (16usize, 256usize, 512usize);
        let (po_n, pml_n) = attn_partial_elems(1, n_q, hd_g).unwrap();
        let po = driver.mem_alloc(po_n * 4).unwrap();
        let pml = driver.mem_alloc(pml_n * 4).unwrap();
        let partial = (po.as_raw(), pml.as_raw());
        let out = driver.mem_alloc(n_q * hd_g * 4).unwrap();
        let read_out = |n: usize| -> Vec<f32> {
            let mut b = vec![0u8; n * 4];
            stream.memcpy_d2h_async(&mut b, &out).unwrap();
            stream.synchronize().unwrap();
            b.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect()
        };
        let check = |got: &[f32], want: &[f64], tag: &str| {
            let mut max_err = 0f64;
            let (mut dot, mut na, mut nb) = (0f64, 0f64, 0f64);
            for (&g, &w) in got.iter().zip(want) {
                max_err = max_err.max((g as f64 - w).abs());
                dot += g as f64 * w;
                na += (g as f64).powi(2);
                nb += w * w;
            }
            let cos = dot / (na.sqrt() * nb.sqrt());
            eprintln!("{tag}: max_abs_err={max_err:.3e} cos={cos:.9}");
            assert!(max_err < 2e-5 && cos > 0.999_999_9, "{tag}");
        };

        // ── SWA ──
        let (n_kv, window, pos) = (8usize, 1024usize, 2100usize);
        let vec = n_kv * hd_s;
        let meta_off = 2 * vec;
        let cell = meta_off + kv_int8_meta_bytes(2 * vec) as usize;
        let mut kv = vec![0u8; window * cell];
        let mut kf = vec![0f32; window * vec];
        let mut vf = vec![0f32; window * vec];
        for row in 0..window {
            let c = &mut kv[row * cell..(row + 1) * cell];
            let mut sc = [0f32; 64];
            for b in 0..(2 * vec / 128) {
                let (bits, v) = f16(-7, rnd());
                c[meta_off + 2 * b..meta_off + 2 * b + 2].copy_from_slice(&bits.to_le_bytes());
                sc[b] = v;
            }
            for i in 0..2 * vec {
                let q = ((rnd() * 254.0) as i32 - 127) as i8;
                c[i] = q as u8;
                let x = q as f32 * sc[i / 128];
                if i < vec { kf[row * vec + i] = x } else { vf[row * vec + i - vec] = x }
            }
        }
        let q: Vec<f32> = (0..n_q * hd_s).map(|_| (rnd() as f32 - 0.5) * 4.0).collect();
        let kv_d = up(&kv);
        let q_d = up(&f32b(&q));
        let pos_d = up(&(pos as i32).to_le_bytes());
        k.attn_swa_decode_i8(&stream, q_d.as_raw(), kv_d.as_raw(), partial, out.as_raw(), pos_d.as_raw(),
            1, n_q, n_kv, window, window, cell as u64, vec as u64, meta_off as u64).expect("swa");
        let got = read_out(n_q * hd_s);
        let mut want = vec![0f64; n_q * hd_s];
        for h in 0..n_q {
            let kvh = h / (n_q / n_kv);
            let ts: Vec<usize> = (pos + 1 - window..=pos).collect();
            let sc: Vec<f64> = ts.iter().map(|&t| {
                let r = t % window;
                (0..hd_s).map(|d| q[h * hd_s + d] as f64 * kf[r * vec + kvh * hd_s + d] as f64).sum()
            }).collect();
            let mx = sc.iter().copied().fold(f64::MIN, f64::max);
            let z: f64 = sc.iter().map(|x| (x - mx).exp()).sum();
            for (i, &t) in ts.iter().enumerate() {
                let p = (sc[i] - mx).exp() / z;
                for d in 0..hd_s {
                    want[h * hd_s + d] += p * vf[(t % window) * vec + kvh * hd_s + d] as f64;
                }
            }
        }
        check(&got, &want, "SWA pos 2100");

        // ── Global raw Wk ──
        let (n_kv, cap, eps) = (2usize, 2048usize, 1e-6f32);
        let vec = n_kv * hd_g;
        let cell = vec + kv_int8_meta_bytes(vec) as usize;
        let mut kv = vec![0u8; cap * cell];
        let mut zf = vec![0f32; cap * vec];
        for row in 0..cap {
            let c = &mut kv[row * cell..(row + 1) * cell];
            let mut sc = [0f32; 8];
            for b in 0..vec / 128 {
                let (bits, v) = f16(-6, rnd());
                c[vec + 2 * b..vec + 2 * b + 2].copy_from_slice(&bits.to_le_bytes());
                sc[b] = v;
            }
            for i in 0..vec {
                let q = ((rnd() * 254.0) as i32 - 127) as i8;
                c[i] = q as u8;
                zf[row * vec + i] = q as f32 * sc[i / 128];
            }
        }
        // bf16 정확 표현 k_norm, 임의 cos/sin.
        let kn: Vec<f32> = (0..hd_g).map(|_| f32::from_bits(((0.5 + rnd() as f32).to_bits()) & 0xffff_0000)).collect();
        let knb: Vec<u8> = kn.iter().flat_map(|x| ((x.to_bits() >> 16) as u16).to_le_bytes()).collect();
        let ang: Vec<f32> = (0..cap * 64).map(|_| (rnd() as f32) * 6.283_185).collect();
        let cosv: Vec<f32> = ang.iter().map(|a| a.cos()).collect();
        let sinv: Vec<f32> = ang.iter().map(|a| a.sin()).collect();
        let q: Vec<f32> = (0..n_q * hd_g).map(|_| (rnd() as f32 - 0.5) * 0.5).collect();
        let kv_d = up(&kv);
        let q_d = up(&f32b(&q));
        let kn_d = up(&knb);
        let cos_d = up(&f32b(&cosv));
        let sin_d = up(&f32b(&sinv));
        for pos in [5usize, 2047] {
            let pos_d = up(&(pos as i32).to_le_bytes());
            k.attn_global_rawwk_decode_i8(&stream, q_d.as_raw(), kv_d.as_raw(), kn_d.as_raw(), cos_d.as_raw(),
                sin_d.as_raw(), partial, out.as_raw(), pos_d.as_raw(), 1, n_q, n_kv, cell as u64, vec as u64, eps)
                .expect("global");
            let got = read_out(n_q * hd_g);
            let mut want = vec![0f64; n_q * hd_g];
            for h in 0..n_q {
                let kvh = h / (n_q / n_kv);
                let mut sc = Vec::new();
                let mut vals = Vec::new();
                for t in 0..=pos {
                    let z = &zf[t * vec + kvh * hd_g..t * vec + (kvh + 1) * hd_g];
                    let ms: f64 = z.iter().map(|&x| (x as f64).powi(2)).sum::<f64>() / hd_g as f64;
                    let inv = 1.0 / (ms + eps as f64).sqrt();
                    let mut kk: Vec<f64> = (0..hd_g).map(|d| z[d] as f64 * inv * kn[d] as f64).collect();
                    for i in 0..64 {
                        let (c, s) = (cosv[t * 64 + i] as f64, sinv[t * 64 + i] as f64);
                        let (a, b) = (kk[i], kk[i + 256]);
                        kk[i] = a * c - b * s;
                        kk[i + 256] = b * c + a * s;
                    }
                    sc.push((0..hd_g).map(|d| q[h * hd_g + d] as f64 * kk[d]).sum::<f64>());
                    vals.push((0..hd_g).map(|d| z[d] as f64 * inv).collect::<Vec<f64>>());
                }
                let mx = sc.iter().copied().fold(f64::MIN, f64::max);
                let zs: f64 = sc.iter().map(|x| (x - mx).exp()).sum();
                for (t, v) in vals.iter().enumerate() {
                    let p = (sc[t] - mx).exp() / zs;
                    for d in 0..hd_g {
                        want[h * hd_g + d] += p * v[d];
                    }
                }
            }
            check(&got, &want, &format!("Global pos {pos}"));
        }
    }
}
