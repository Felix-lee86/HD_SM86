//! Gemma 4 확정 3종(`26B-A4B MoE`, `12B Dense`, `31B Dense`) GPU 실행기.
//!
//! 기존 계약(`gemma4_layout` 13영역, `gemma4_weights`, `gemma4_kernels`,
//! `qwen4_fitq_gpu` 선형 GEMV)을 그대로 조합한다. 기존 레이아웃을 건드리지 않고,
//! 선형 회전 임시 버퍼와 병렬 MoE·Dense 보조 버퍼만 [`Gemma4AuxLayout`]으로
//! 하나의 연속 `aux_buf`에 256B 정렬로 배치한다.
//!
//! 단일 행 로짓은 `scratch.logits`, 검증 로짓은 언팩용 배치 버퍼를 재사용한다.

use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::Path;

use crate::arena::{align_up, DEVICE_ALIGN};
use crate::driver::{
    CudaDriver, CudaGraphExec, CudaStream, DeviceBuf, StreamCaptureMode, CU_STREAM_NON_BLOCKING,
};
use crate::gemma4_kernels::{
    a8_k_supported, attn_partial_elems, plan_moe_dn_reduce, plan_moe_gu_post, Gemma4Kernels,
    GEMMA4_A8_BLOCK, GEMMA4_RHT_MAX_ROT,
};
use crate::gemma4_layout::{
    Gemma4GpuConfig, Gemma4KvArenaLayout, Gemma4ScratchLayout, Gemma4ScratchRegion,
    DECODE_MAX_ROWS,
};
use crate::gemma4_rope::{
    build_global_prope_compact_table, build_swa_rope_compact_table, global_prope_rotated_pairs,
    GEMMA4_GLOBAL_PRO_PARTIAL, GEMMA4_GLOBAL_ROPE_THETA, GEMMA4_SWA_ROPE_THETA,
};
use crate::gemma4_weights::{
    FitqMatDesc, Gemma4EmbedTable, Gemma4ExactDesc, Gemma4GpuWeights, Gemma4LayerGpu,
    Gemma4LinearKind,
};
use crate::ops_ref::f16_to_f32;
use crate::qwen4_fitq_gpu::Qwen4Kernels;
use crate::qwen4_weights::tier_id;
use crate::qwen4_fitq_ref::FitqTier;

/// `aux_buf` 영역 1개의 `[offset, offset + bytes)`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Gemma4AuxRegion {
    pub offset: u64,
    pub bytes: u64,
}

impl Gemma4AuxRegion {
    pub fn end(&self) -> u64 {
        self.offset.saturating_add(self.bytes)
    }
}

const AUX_REGION_NAMES: [&str; 14] = [
    "lin_rot_in",
    "lin_rot_out",
    "branch_tmp",
    "ffn_act",
    "moe_branch",
    "expert_act",
    "moe_tmp_h",
    "positions_dev",
    "swa_cos",
    "swa_sin",
    "global_cos",
    "global_sin",
    "attn_partial_o",
    "attn_partial_ml",
];

/// Gemma 4 실행기 보조 버퍼 배치(256B 정렬·비겹침).
///
/// - `lin_rot_in`/`lin_rot_out`: FITQ 회전 기저 GEMV 임시 버퍼. `lm_head`
///   (`rot_out=1`)는 `scratch.logits`에 직기입하므로 `vocab_size`를 넓이에서 제외한다.
/// - `branch_tmp`: 어텐션/Dense/MoE 분기 결과(Norm 또는 결합 입력).
/// - `ffn_act`: Dense GeGLU 활성(`dense_inter`, `H`보다 클 수 있음).
/// - `moe_branch`/`expert_act`/`moe_tmp_h`: MoE 전용(Dense 모델은 0 B).
/// - `positions_dev`: 현재 배치 위치 `i32` `[rows]`.
/// - SWA/Global compact RoPE 테이블 `[max_ctx, pairs]` f32.
/// - `attn_partial_o`/`attn_partial_ml`: Split-KV 디코드 부분합 `[rows*n_q*S, max_head_dim]`/`[.., 2]`
///   (SWA·Global 층이 순차 실행되므로 공유, `S = GEMMA4_ATTN_SPLITS`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Gemma4AuxLayout {
    pub rows: usize,
    pub max_lin_k: usize,
    pub max_lin_n: usize,
    pub lin_rot_in: Gemma4AuxRegion,
    pub lin_rot_out: Gemma4AuxRegion,
    pub branch_tmp: Gemma4AuxRegion,
    pub ffn_act: Gemma4AuxRegion,
    pub moe_branch: Gemma4AuxRegion,
    pub expert_act: Gemma4AuxRegion,
    pub moe_tmp_h: Gemma4AuxRegion,
    pub positions_dev: Gemma4AuxRegion,
    pub swa_cos: Gemma4AuxRegion,
    pub swa_sin: Gemma4AuxRegion,
    pub global_cos: Gemma4AuxRegion,
    pub global_sin: Gemma4AuxRegion,
    pub attn_partial_o: Gemma4AuxRegion,
    pub attn_partial_ml: Gemma4AuxRegion,
    pub total_bytes: u64,
    /// HD-PF-2000 청크 모드 축소(없으면 모든 영역이 `rows`행 최대 폭).
    pub trim: Option<AuxChunkTrim>,
}

fn aux_err(msg: impl Into<String>) -> String {
    format!("gemma4 aux layout: {}", msg.into())
}

fn aux_mul_bytes(elems: usize, what: &str) -> Result<u64, String> {
    let elems = elems as u64;
    elems
        .checked_mul(4)
        .ok_or_else(|| aux_err(format!("{what} 바이트 오버플로")))
}

fn aux_rows_bytes(rows: usize, width: usize, what: &str) -> Result<u64, String> {
    let n = rows
        .checked_mul(width)
        .ok_or_else(|| aux_err(format!("{what} 요소 오버플로")))?;
    aux_mul_bytes(n, what)
}

/// HD-PF-2000 청크 모드 보조 버퍼 축소: 청크 경로가 실제로 쓰는 폭만 `rows`행으로 두고, 디코드·검증(M<=8)
/// 몫은 기존 최대 폭으로 유지한다. `lin_in_k`/`lin_out_n`은 f32 원소 폭, `ffn_act`는 청크 비융합 FFN 사용 여부.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AuxChunkTrim {
    pub lin_in_k: usize,
    pub lin_out_n: usize,
    pub ffn_act: bool,
}

/// 보조 레이아웃 계산에 필요한 폭과 14개 영역 바이트 수를 계산한다.
fn aux_shape(
    cfg: &Gemma4GpuConfig,
    rows: usize,
    trim: Option<AuxChunkTrim>,
) -> Result<(usize, usize, [u64; 14]), String> {
    if rows == 0 {
        return Err(aux_err("rows=0"));
    }
    if cfg.hidden_size == 0
        || cfg.dense_inter == 0
        || cfg.head_dim_swa == 0
        || cfg.head_dim_swa % 2 != 0
        || cfg.head_dim_global == 0
        || cfg.head_dim_global % 2 != 0
        || cfg.max_ctx == 0
    {
        return Err(aux_err("형상이 0이거나 head_dim이 짝수가 아니다"));
    }
    if cfg.is_moe && (cfg.moe_inter == 0 || cfg.num_experts == 0 || cfg.top_k == 0) {
        return Err(aux_err("MoE 형상이 0이다"));
    }
    let max_q_dim = cfg
        .n_heads
        .checked_mul(cfg.head_dim_swa.max(cfg.head_dim_global))
        .ok_or_else(|| aux_err("max_q_dim 오버플로"))?;
    let two_dense = cfg
        .dense_inter
        .checked_mul(2)
        .ok_or_else(|| aux_err("2*dense_inter 오버플로"))?;
    let mut max_lin_k = cfg
        .hidden_size
        .max(max_q_dim)
        .max(cfg.dense_inter);
    let mut max_lin_n = cfg.hidden_size.max(max_q_dim).max(two_dense);
    if cfg.is_moe {
        let two_moe = cfg
            .moe_inter
            .checked_mul(2)
            .ok_or_else(|| aux_err("2*moe_inter 오버플로"))?;
        max_lin_k = max_lin_k.max(cfg.moe_inter);
        // `lm_head`(rot_out=1)는 direct-write이므로 vocab_size는 제외한다.
        max_lin_n = max_lin_n.max(two_moe).max(cfg.num_experts);
    }
    let (partial_o, partial_ml) = attn_partial_elems(
        rows.min(VERIFY),
        cfg.n_heads,
        cfg.head_dim_swa.max(cfg.head_dim_global),
    )
    .ok_or_else(|| aux_err("attn_partial 요소 오버플로"))?;
    let swa_pairs = cfg.head_dim_swa / 2;
    let global_pairs =
        global_prope_rotated_pairs(cfg.head_dim_global, GEMMA4_GLOBAL_PRO_PARTIAL);
    let small = rows.min(VERIFY);
    let (lin_in, lin_out, ffn_rows) = match trim {
        Some(t) => (
            aux_rows_bytes(rows, t.lin_in_k, "lin_rot_in")?.max(aux_rows_bytes(small, max_lin_k, "lin_rot_in")?),
            aux_rows_bytes(rows, t.lin_out_n, "lin_rot_out")?.max(aux_rows_bytes(small, max_lin_n, "lin_rot_out")?),
            if t.ffn_act { rows } else { small },
        ),
        None => (aux_rows_bytes(rows, max_lin_k, "lin_rot_in")?, aux_rows_bytes(rows, max_lin_n, "lin_rot_out")?, rows),
    };
    let sizes = [
        lin_in,
        lin_out,
        aux_rows_bytes(rows, cfg.hidden_size, "branch_tmp")?,
        aux_rows_bytes(ffn_rows, cfg.dense_inter, "ffn_act")?,
        if cfg.is_moe {
            aux_rows_bytes(rows, cfg.hidden_size, "moe_branch")?
        } else {
            0
        },
        if cfg.is_moe {
            aux_rows_bytes(rows, cfg.moe_inter, "expert_act")?
        } else {
            0
        },
        if cfg.is_moe {
            aux_rows_bytes(rows, cfg.hidden_size, "moe_tmp_h")?
        } else {
            0
        },
        aux_rows_bytes(rows, 1, "positions_dev")?,
        aux_rows_bytes(cfg.max_ctx, swa_pairs, "swa_cos")?,
        aux_rows_bytes(cfg.max_ctx, swa_pairs, "swa_sin")?,
        aux_rows_bytes(cfg.max_ctx, global_pairs, "global_cos")?,
        aux_rows_bytes(cfg.max_ctx, global_pairs, "global_sin")?,
        aux_mul_bytes(partial_o, "attn_partial_o")?,
        aux_mul_bytes(partial_ml, "attn_partial_ml")?,
    ];
    Ok((max_lin_k, max_lin_n, sizes))
}

impl Gemma4AuxLayout {
    /// 디코드 배치(`DECODE_MAX_ROWS`) 기준 보조 레이아웃.
    pub fn new(cfg: &Gemma4GpuConfig) -> Result<Self, String> {
        Self::new_with_rows(cfg, DECODE_MAX_ROWS)
    }

    /// 임의 행 수 기준 보조 레이아웃(순수 계산).
    pub fn new_with_rows(cfg: &Gemma4GpuConfig, rows: usize) -> Result<Self, String> {
        Self::new_trimmed(cfg, rows, None)
    }

    /// HD-PF-2000: 청크 경로 실사용 폭으로 줄인 보조 레이아웃([`AuxChunkTrim`]).
    pub fn new_trimmed(cfg: &Gemma4GpuConfig, rows: usize, trim: Option<AuxChunkTrim>) -> Result<Self, String> {
        let (max_lin_k, max_lin_n, sizes) = aux_shape(cfg, rows, trim)?;
        let mut cursor = 0u64;
        let mut take = |i: usize| -> Result<Gemma4AuxRegion, String> {
            let offset = align_up(cursor, DEVICE_ALIGN).map_err(|e| e.to_string())?;
            let bytes = sizes[i];
            let end = offset
                .checked_add(bytes)
                .ok_or_else(|| aux_err(format!("{} 끝 오프셋 오버플로", AUX_REGION_NAMES[i])))?;
            cursor = end;
            Ok(Gemma4AuxRegion { offset, bytes })
        };
        let layout = Self {
            rows,
            max_lin_k,
            max_lin_n,
            lin_rot_in: take(0)?,
            lin_rot_out: take(1)?,
            branch_tmp: take(2)?,
            ffn_act: take(3)?,
            moe_branch: take(4)?,
            expert_act: take(5)?,
            moe_tmp_h: take(6)?,
            positions_dev: take(7)?,
            swa_cos: take(8)?,
            swa_sin: take(9)?,
            global_cos: take(10)?,
            global_sin: take(11)?,
            attn_partial_o: take(12)?,
            attn_partial_ml: take(13)?,
            total_bytes: 0,
            trim,
        };
        let layout = Self {
            total_bytes: align_up(cursor, DEVICE_ALIGN).map_err(|e| e.to_string())?,
            ..layout
        };
        layout.verify(cfg)?;
        Ok(layout)
    }

    /// 14개 영역을 고정 순서로 열거한다.
    pub fn regions(&self) -> [(&'static str, Gemma4AuxRegion); 14] {
        [
            (AUX_REGION_NAMES[0], self.lin_rot_in),
            (AUX_REGION_NAMES[1], self.lin_rot_out),
            (AUX_REGION_NAMES[2], self.branch_tmp),
            (AUX_REGION_NAMES[3], self.ffn_act),
            (AUX_REGION_NAMES[4], self.moe_branch),
            (AUX_REGION_NAMES[5], self.expert_act),
            (AUX_REGION_NAMES[6], self.moe_tmp_h),
            (AUX_REGION_NAMES[7], self.positions_dev),
            (AUX_REGION_NAMES[8], self.swa_cos),
            (AUX_REGION_NAMES[9], self.swa_sin),
            (AUX_REGION_NAMES[10], self.global_cos),
            (AUX_REGION_NAMES[11], self.global_sin),
            (AUX_REGION_NAMES[12], self.attn_partial_o),
            (AUX_REGION_NAMES[13], self.attn_partial_ml),
        ]
    }

    /// 지정 영역 조회.
    pub fn region(&self, name: &str) -> Option<Gemma4AuxRegion> {
        self.regions()
            .into_iter()
            .find(|&(n, _)| n == name)
            .map(|(_, r)| r)
    }

    /// 14개 영역의 256B 정렬·비겹침·총 크기 불변량 검증.
    pub fn verify(&self, cfg: &Gemma4GpuConfig) -> Result<(), String> {
        let (exp_k, exp_n, expected_sizes) = aux_shape(cfg, self.rows, self.trim)?;
        if self.max_lin_k != exp_k || self.max_lin_n != exp_n {
            return Err(aux_err(format!(
                "max_lin_k/n {}/{} != 기대 {exp_k}/{exp_n}",
                self.max_lin_k, self.max_lin_n
            )));
        }
        let actual = self.regions();
        if self.total_bytes % DEVICE_ALIGN != 0 {
            return Err(aux_err(format!(
                "total_bytes {}가 {DEVICE_ALIGN} 정렬이 아니다",
                self.total_bytes
            )));
        }
        let mut prev_end = 0u64;
        let mut max_end = 0u64;
        for (i, (name, r)) in actual.iter().enumerate() {
            if r.bytes != expected_sizes[i] {
                return Err(aux_err(format!(
                    "영역 {name} bytes {} != 기대 {}",
                    r.bytes, expected_sizes[i]
                )));
            }
            if r.offset % DEVICE_ALIGN != 0 {
                return Err(aux_err(format!(
                    "영역 {i}={name} 오프셋 {}가 {DEVICE_ALIGN} 정렬이 아니다",
                    r.offset
                )));
            }
            let end = r
                .offset
                .checked_add(r.bytes)
                .ok_or_else(|| aux_err("영역 끝 오프셋 오버플로"))?;
            if end > self.total_bytes {
                return Err(aux_err(format!(
                    "영역 {name} 끝 {end} > total_bytes {}",
                    self.total_bytes
                )));
            }
            if r.bytes > 0 {
                if r.offset < prev_end {
                    return Err(aux_err(format!(
                        "영역 {name} [{}, {end})가 이전 영역 끝 {prev_end}와 겹친다",
                        r.offset
                    )));
                }
                prev_end = end;
                max_end = max_end.max(end);
            }
        }
        let expected_total = align_up(max_end, DEVICE_ALIGN).map_err(|e| e.to_string())?;
        if self.total_bytes != expected_total {
            return Err(aux_err(format!(
                "total_bytes {} != 정렬 끝 {expected_total}",
                self.total_bytes
            )));
        }
        Ok(())
    }
}

/// 선형 1건의 GEMV 디스패치 계획(순수 계산).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LinearDispatchKernel {
    Bf16Gemv,
    Plain8Gemv,
    PackedGemv(FitqTier),
    Fitq2Mma,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LinearDispatchPlan {
    pub kernel: LinearDispatchKernel,
    /// `rht_in`으로 `lin_rot_in`을 경유하는가.
    pub rotate_in: bool,
    /// `rht_out`으로 `lin_rot_out`을 경유하는가.
    pub rotate_out: bool,
    /// GEMV가 최종 목적지 `y`에 직접 쓰는가(`rotate_out == false`).
    pub direct_out: bool,
}

/// `FitqMatDesc`의 회전·코덱별 실행 계획을 계산한다.
pub fn plan_linear_dispatch(desc: &FitqMatDesc) -> Result<LinearDispatchPlan, String> {
    match desc.kind {
        Gemma4LinearKind::ExactBf16 => {
            if desc.rot_in != 1 || desc.rot_out != 1 {
                return Err(format!(
                    "{}: ExactBf16은 rot_in/rot_out=1이어야 한다 ({}/{})",
                    desc.name, desc.rot_in, desc.rot_out
                ));
            }
            Ok(LinearDispatchPlan {
                kernel: LinearDispatchKernel::Bf16Gemv,
                rotate_in: false,
                rotate_out: false,
                direct_out: true,
            })
        }
        Gemma4LinearKind::Plain8 | Gemma4LinearKind::Packed(_) | Gemma4LinearKind::Fitq2(_) => {
            if desc.rot_in == 0 || desc.rot_out == 0 {
                return Err(format!(
                    "{}: rot_in/rot_out이 0이다 ({}/{})",
                    desc.name, desc.rot_in, desc.rot_out
                ));
            }
            // FITQ 1.0: rot은 K/N을 나누는 2의 거듭제곱. GPU FWHT 상한은 8192(smem 32 KiB).
            for (what, rot, dim) in [("rot_in", desc.rot_in, desc.k), ("rot_out", desc.rot_out, desc.n)] {
                if !rot.is_power_of_two() || rot > GEMMA4_RHT_MAX_ROT || dim % rot != 0 {
                    return Err(format!(
                        "{}: {what}={rot}은 {dim}을 나누는 2의 거듭제곱(≤{GEMMA4_RHT_MAX_ROT})이어야 한다",
                        desc.name
                    ));
                }
            }
            let rotate_in = desc.rot_in > 1;
            let rotate_out = desc.rot_out > 1;
            if rotate_in && desc.sign_in == 0 {
                return Err(format!("{}: rot_in={}인데 sign_in이 0이다", desc.name, desc.rot_in));
            }
            if rotate_out && desc.out_signs == 0 {
                return Err(format!(
                    "{}: rot_out={}인데 out_signs가 0이다",
                    desc.name, desc.rot_out
                ));
            }
            let kernel = match desc.kind {
                Gemma4LinearKind::Fitq2(_) => LinearDispatchKernel::Fitq2Mma,
                Gemma4LinearKind::Plain8 => LinearDispatchKernel::Plain8Gemv,
                Gemma4LinearKind::Packed(tier) => LinearDispatchKernel::PackedGemv(tier),
                Gemma4LinearKind::ExactBf16 => unreachable!(),
            };
            Ok(LinearDispatchPlan {
                kernel,
                rotate_in,
                rotate_out,
                direct_out: !rotate_out,
            })
        }
    }
}

// ───────────────────────────── CUDA Graph 토글 ─────────────────────────────

/// HD-P3-B2 INT8 A8 × FITQ packed/plain8 GEMV(`__dp4a`) 토글 환경변수(기본 ON, `0/off/false`면 FP32 활성 경로).
pub const HD_DP4A_GEMV_ENV: &str = "HD_DP4A_GEMV";

/// `HD_DP4A_GEMV` 해석: 미설정/빈 값/`1/on/true` → ON, `0/off/false` → OFF.
pub fn parse_dp4a_env(v: Option<&str>) -> Result<bool, String> {
    parse_cuda_graph_env(v).map_err(|e| e.replace(HD_CUDA_GRAPH_ENV, HD_DP4A_GEMV_ENV))
}

/// A8 버퍼(int8 `xq` + 64원소 블록 float2 `xs`) 크기: 최대 선형 K와 MoE down 슬롯 입력(top_k·I) 중 큰 쪽.
pub fn a8_buf_bytes(cfg: &Gemma4GpuConfig, max_lin_k: usize) -> Result<(u64, u64), String> {
    let moe = if cfg.is_moe { cfg.top_k.checked_mul(cfg.moe_inter).ok_or("top_k·I 오버플로")? } else { 0 };
    let elems = max_lin_k.max(moe) as u64;
    let q = align_up(elems, DEVICE_ALIGN).map_err(|e| e.to_string())?;
    let sb = align_up(elems.div_ceil(GEMMA4_A8_BLOCK as u64) * 8, DEVICE_ALIGN).map_err(|e| e.to_string())?;
    Ok((q, sb))
}

/// 공용 `Fitq2Kernels::mma_m16_fused_group(.., gate_s1 = true)`과 같은 분할 수 S(묶음 전체 타일 기준).
/// HD-P3-B3 커널이 같은 S를 써야 부분합 경계·합산 순서가 같아 출력이 비트 동일하다.
pub fn fitq2_group_splits(projs: &[(crate::fitq2_weights::Fitq2ProjBinding, u64)], target_ctas: u32) -> u32 {
    let tiles: u32 = projs.iter().map(|(p, _)| p.n / 128).sum();
    let nb = projs.first().map_or(0, |(p, _)| p.k / 128);
    if tiles >= 128 {
        return 1;
    }
    let max_s = (nb / 2).max(1);
    let want = target_ctas.div_ceil(tiles.max(1)).max(1);
    want.min(max_s).min(16)
}

/// HD-P3-B 비동기 packed GEMV 토글 환경변수(기본 ON, `0/off/false`면 기존 `qwen4_*` 커널).
pub const HD_PK_ASYNC_ENV: &str = "HD_PK_ASYNC";

/// `HD_PK_ASYNC` 해석: 미설정/빈 값/`1/on/true` → ON, `0/off/false` → OFF.
pub fn parse_pk_async_env(v: Option<&str>) -> Result<bool, String> {
    parse_cuda_graph_env(v).map_err(|e| e.replace(HD_CUDA_GRAPH_ENV, HD_PK_ASYNC_ENV))
}

/// HD-P3-B3 FITQ2 심층 cp.async m16(`gemma4_fq2_mma_c*`) 토글(기본 ON, `0/off/false`면 공용 `fitq2_mma_m16_fused`).
/// 두 경로는 산술이 같아 출력이 비트 동일하다(A/B 실측용).
pub const HD_G4Q_ENV: &str = "HD_G4Q";

/// `HD_G4Q` 해석: 미설정/빈 값/`1/on/true` → ON, `0/off/false` → OFF.
pub fn parse_g4q_env(v: Option<&str>) -> Result<bool, String> {
    parse_cuda_graph_env(v).map_err(|e| e.replace(HD_CUDA_GRAPH_ENV, HD_G4Q_ENV))
}

/// 디코드 1-토큰 CUDA Graph 토글 환경변수.
pub const HD_CUDA_GRAPH_ENV: &str = "HD_CUDA_GRAPH";

/// `HD_CUDA_GRAPH` 해석: 미설정/빈 값 → Graph ON(기본), `0/off/false` → eager, `1/on/true` → Graph.
pub fn parse_cuda_graph_env(v: Option<&str>) -> Result<bool, String> {
    let Some(raw) = v.map(str::trim).filter(|s| !s.is_empty()) else {
        return Ok(true);
    };
    match raw.to_ascii_lowercase().as_str() {
        "1" | "on" | "true" => Ok(true),
        "0" | "off" | "false" => Ok(false),
        _ => Err(format!(
            "{HD_CUDA_GRAPH_ENV}={raw:?}: 0/1/on/off/true/false만 허용"
        )),
    }
}

// ───────────────────────────── MoE 디바이스 포인터 테이블 ─────────────────────────────

/// MoE down 출력 회전 폭(디바이스 합산 커널 계약).
pub const MOE_DN_ROT_OUT: usize = 128;

/// 전문가 E개 SoA 테이블 1벌의 `moe_table_buf` 내 바이트 오프셋(배열마다 8B 정렬).
/// `streams`/`s_row`/`sign_in`/`out_signs`: u64 디바이스 주소, `tier`: u32 티어 번호, `unit`: f32.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct MoeSoaOffsets {
    pub streams: u64,
    pub s_row: u64,
    pub tier: u64,
    pub unit: u64,
    /// down 전용(전문가별 입력 회전 부호). gate_up은 층 공유 부호라 테이블 없음(0).
    pub sign_in: u64,
    pub out_signs: u64,
}

impl MoeSoaOffsets {
    /// 이미지 오프셋을 디바이스 주소로 옮긴다(`sign_in == 0`은 "없음" 유지 — streams가 항상 앞이라 0 오프셋 충돌 없음).
    fn rebase(self, base: u64) -> Self {
        Self {
            streams: base + self.streams,
            s_row: base + self.s_row,
            tier: base + self.tier,
            unit: base + self.unit,
            sign_in: if self.sign_in == 0 { 0 } else { base + self.sign_in },
            out_signs: base + self.out_signs,
        }
    }
}

/// MoE 층 1개의 디바이스 디스패치 계획(적재 시 1회 계산, 토큰 중 호스트 분기 0).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MoeLayerDispatch {
    pub gu: MoeSoaOffsets,
    pub dn: MoeSoaOffsets,
    /// gate_up 공유 입력 회전 부호(층 내 전 전문가 동일) 디바이스 주소.
    pub gu_sign_in: u64,
    pub gu_rot_in: usize,
    pub gu_rot_out: usize,
    pub gu_n: usize,
    pub gu_k: usize,
    pub gu_nw: usize,
    pub dn_rot_in: usize,
    pub dn_n: usize,
    pub dn_k: usize,
    pub dn_nw: usize,
}

/// 전 층 MoE 테이블 호스트 이미지(적재 시 H2D 1회). 오프셋은 이미지 기준.
#[derive(Debug, Clone, PartialEq)]
pub struct MoeTablesHost {
    pub bytes: Vec<u8>,
    pub layers: Vec<Option<MoeLayerDispatch>>,
}

/// MoE 전문가 GEMV 블록 워프 수(HD-SURG-2): MoE는 `slots=8`로 CTA가 이미 704~1408개라 SM 포화보다
/// 64원소 청크 균등 배분이 우선이다(`K<=1024`: 4워프, 그 외: 8워프). AR `p8_moe`와 Verify `p8_moeg`가
/// 같은 NW를 써서 행별 비트 동일을 유지한다.
pub fn moe_gemv_nw(_n: usize, k: usize) -> usize {
    if k <= 1024 { 4 } else { 8 }
}

fn push_aligned(bytes: &mut Vec<u8>, data: impl IntoIterator<Item = u8>) -> u64 {
    while bytes.len() % 8 != 0 {
        bytes.push(0);
    }
    let off = bytes.len() as u64;
    bytes.extend(data);
    off
}

fn push_soa(bytes: &mut Vec<u8>, descs: &[FitqMatDesc], with_sign_in: bool) -> Result<MoeSoaOffsets, String> {
    let mut tiers = Vec::with_capacity(descs.len());
    for d in descs {
        match d.kind {
            Gemma4LinearKind::Packed(t) => tiers.push(tier_id(t)),
            Gemma4LinearKind::Fitq2(c) if c <= ds_core::fitq2_pack::FQ2_CODE_PLAIN8 => tiers.push(c),
            other => return Err(format!("{}: 미지원 MoE 형식 {other:?}", d.name)),
        }
    }
    let u64s = |f: &dyn Fn(&FitqMatDesc) -> u64| -> Vec<u8> {
        descs.iter().flat_map(|d| f(d).to_le_bytes()).collect()
    };
    let streams = push_aligned(bytes, u64s(&|d| d.data));
    let s_row = push_aligned(bytes, u64s(&|d| d.s_row));
    let tier = push_aligned(bytes, tiers.iter().flat_map(|t| t.to_le_bytes()));
    let unit = push_aligned(bytes, descs.iter().flat_map(|d| d.unit.to_le_bytes()));
    let sign_in = if with_sign_in {
        push_aligned(bytes, u64s(&|d| d.sign_in))
    } else {
        0
    };
    let out_signs = push_aligned(bytes, u64s(&|d| d.out_signs));
    Ok(MoeSoaOffsets { streams, s_row, tier, unit, sign_in, out_signs })
}

/// 전 층 MoE 전문가 포인터 테이블과 디스패치 계획을 만든다(순수 계산, GPU 불필요).
///
/// 계약(26B-A4B 실측 형식): 전문가는 FITQ1 packed 또는 FITQ2(plain8 포함), gate_up `[2I, H]`는 층 내 동일
/// `rot_in`/`sign_in`(공유 입력 1회 회전)·동일 `rot_out`, down `[H, I]`는 동일 `rot_in`(전문가별 부호)·
/// `rot_out=128`. 위반 시 기동 단계에서 거부한다(토큰 실행 중 실패 0).
pub fn build_moe_tables(
    cfg: &Gemma4GpuConfig,
    layers: &[Gemma4LayerGpu],
) -> Result<MoeTablesHost, String> {
    let mut bytes = Vec::new();
    let mut out = Vec::with_capacity(layers.len());
    for layer in layers {
        let Some(moe) = &layer.moe else {
            out.push(None);
            continue;
        };
        let li = layer.index;
        let (gus, dns) = (&moe.experts_gate_up, &moe.experts_down);
        let e = gus.len();
        if e == 0 || e != dns.len() || e != cfg.num_experts {
            return Err(format!(
                "layer {li}: 전문가 수 gate_up {e} / down {} / cfg {} 불일치",
                dns.len(),
                cfg.num_experts
            ));
        }
        if cfg.top_k == 0 || cfg.top_k > e {
            return Err(format!("layer {li}: top_k {} 범위 밖(1..={e})", cfg.top_k));
        }
        let (h, inter) = (cfg.hidden_size, cfg.moe_inter);
        let (g0, d0) = (&gus[0], &dns[0]);
        let v2 = matches!(layer.mlp.gate_proj.kind, Gemma4LinearKind::Fitq2(_));
        if v2 && (cfg.top_k != 8 || h % 128 != 0 || inter % 128 != 64
            || (g0.rot_in, g0.rot_out, d0.rot_in) != (128, 64, 64)) {
            return Err(format!("layer {li}: FITQ2 전문가 블록 또는 회전 오류"));
        }
        for (g, d) in gus.iter().zip(dns.iter()) {
            if [g, d].iter().any(|p| matches!(p.kind, Gemma4LinearKind::Fitq2(_)) != v2) {
                return Err(format!("layer {li}: 전문가와 본체의 FITQ 버전 불일치"));
            }
            if g.n != 2 * inter || g.k != h || d.n != h || d.k != inter {
                return Err(format!(
                    "layer {li}: 전문가 형상 gate_up {}x{} / down {}x{} != [2I,H]/[H,I] ({}x{h}/{h}x{inter})",
                    g.n,
                    g.k,
                    d.n,
                    d.k,
                    2 * inter
                ));
            }
            if g.rot_in < 2 || g.sign_in == 0 || g.out_signs == 0 || g.rot_out < 2 {
                return Err(format!("{}: gate_up은 rot_in/rot_out>1·부호 필수", g.name));
            }
            if (g.rot_in, g.sign_in, g.rot_out) != (g0.rot_in, g0.sign_in, g0.rot_out) {
                return Err(format!(
                    "{}: gate_up 공유 입력 회전(rot_in/sign_in/rot_out)이 전문가 0과 다르다",
                    g.name
                ));
            }
            if d.rot_in < 2 || d.sign_in == 0 || d.rot_in != d0.rot_in {
                return Err(format!("{}: down rot_in>1·부호 필수, 층 내 동일 rot_in", d.name));
            }
            if d.rot_out != MOE_DN_ROT_OUT || d.out_signs == 0 {
                return Err(format!(
                    "{}: down rot_out {} != {MOE_DN_ROT_OUT} 또는 out_signs 없음",
                    d.name, d.rot_out
                ));
            }
        }
        plan_moe_gu_post(cfg.top_k, inter, g0.rot_out, d0.rot_in)?;
        plan_moe_dn_reduce(h, cfg.top_k)?;
        let gu = push_soa(&mut bytes, gus, false)?;
        let dn = push_soa(&mut bytes, dns, true)?;
        out.push(Some(MoeLayerDispatch {
            gu,
            dn,
            gu_sign_in: g0.sign_in,
            gu_rot_in: g0.rot_in,
            gu_rot_out: g0.rot_out,
            gu_n: g0.n,
            gu_k: g0.k,
            gu_nw: moe_gemv_nw(g0.n, g0.k),
            dn_rot_in: d0.rot_in,
            dn_n: d0.n,
            dn_k: d0.k,
            dn_nw: moe_gemv_nw(d0.n, d0.k),
        }));
    }
    Ok(MoeTablesHost { bytes, layers: out })
}

/// MoE 슬롯 버퍼 `[y_gu: top_k·2I][xdn: top_k·I][y_dn: top_k·H]`(f32, 256B 정렬) 오프셋과 총 바이트.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MoeSlotLayout {
    pub y_gu: u64,
    pub xdn: u64,
    pub y_dn: u64,
    pub total_bytes: u64,
}

pub fn moe_slot_layout(cfg: &Gemma4GpuConfig) -> Result<MoeSlotLayout, String> {
    let f = |elems: usize, what: &str| -> Result<u64, String> {
        let b = aux_mul_bytes(elems, what)?;
        align_up(b, DEVICE_ALIGN).map_err(|e| e.to_string())
    };
    let (k, h, i) = (cfg.top_k, cfg.hidden_size, cfg.moe_inter);
    let y_gu_b = f(k.checked_mul(2 * i).ok_or("y_gu 오버플로")?, "y_gu")?;
    let xdn_b = f(k.checked_mul(i).ok_or("xdn 오버플로")?, "xdn")?;
    let y_dn_b = f(k.checked_mul(h).ok_or("y_dn 오버플로")?, "y_dn")?;
    Ok(MoeSlotLayout {
        y_gu: 0,
        xdn: y_gu_b,
        y_dn: y_gu_b + xdn_b,
        total_bytes: y_gu_b + xdn_b + y_dn_b,
    })
}

/// 두 선형이 같은 회전 입력(`rht_in(x, sign_in, rot_in)` 결과)을 공유할 수 있는가.
/// 31B/12B/26B 실측: k/v_proj는 q_proj의 부호, up_proj는 gate_proj의 부호를 그대로 참조한다.
pub fn shares_rotated_input(a: &FitqMatDesc, b: &FitqMatDesc) -> bool {
    let rotated = |d: &FitqMatDesc| !matches!(d.kind, Gemma4LinearKind::ExactBf16) && d.rot_in > 1;
    rotated(a) && rotated(b) && a.sign_in != 0 && (a.sign_in, a.rot_in, a.k) == (b.sign_in, b.rot_in, b.k)
}

/// `int8row` 임베딩 행 1개를 `cpu_ref::embed_lookup`과 동일한 순서/수식으로
/// 복원하고 `sqrt(hidden_size)`를 곱한다:
/// `out[c] = (scale_f16 · (u8[c] − 128)) · scale_sqrt_h`.
pub fn lookup_embed_scaled(
    file: &mut (impl Read + Seek),
    table: &Gemma4EmbedTable,
    token_id: u32,
    scale_sqrt_h: f32,
    out: &mut [f32],
) -> Result<(), String> {
    let row = token_id as usize;
    if row >= table.rows {
        return Err(format!(
            "embed token_id {row} >= rows {}",
            table.rows
        ));
    }
    if out.len() < table.cols {
        return Err(format!(
            "embed out 길이 {} < cols {}",
            out.len(),
            table.cols
        ));
    }
    if !scale_sqrt_h.is_finite() {
        return Err(format!("embed scale_sqrt_h={scale_sqrt_h}가 유한하지 않다"));
    }
    let scale_off = table
        .scale_abs
        .checked_add((row as u64).checked_mul(2).ok_or("embed scale 오프셋 오버플로")?)
        .ok_or("embed scale 오프셋 오버플로")?;
    file.seek(SeekFrom::Start(scale_off))
        .map_err(|e| format!("embed scale seek 실패: {e}"))?;
    let mut s_bytes = [0u8; 2];
    file.read_exact(&mut s_bytes)
        .map_err(|e| format!("embed scale 읽기 실패: {e}"))?;
    let scale = f16_to_f32(u16::from_le_bytes(s_bytes));

    let u8_off = table
        .u8_abs
        .checked_add(
            (row as u64)
                .checked_mul(table.cols as u64)
                .ok_or("embed u8 오프셋 오버플로")?,
        )
        .ok_or("embed u8 오프셋 오버플로")?;
    file.seek(SeekFrom::Start(u8_off))
        .map_err(|e| format!("embed u8 seek 실패: {e}"))?;
    let mut q = vec![0u8; table.cols];
    file.read_exact(&mut q)
        .map_err(|e| format!("embed u8 읽기 실패: {e}"))?;
    for i in 0..table.cols {
        // CPU `decode_int8row_row`와 동일: `scale * ((u as i32 − 128) as f32)`.
        let v = scale * ((q[i] as i32 - 128) as f32);
        out[i] = v * scale_sqrt_h;
    }
    Ok(())
}

fn valid_bf16_ptr(ptr: u64, what: &str) -> Result<(), String> {
    if ptr == 0 || ptr % 2 != 0 {
        return Err(format!("{what}: BF16 포인터 {ptr}가 0이거나 2B 정렬이 아니다"));
    }
    Ok(())
}

fn validate_exact_bf16(desc: &Gemma4ExactDesc, what: &str) -> Result<(), String> {
    if desc.dtype != crate::gemma4_weights::Gemma4ExactDtype::Bf16 {
        return Err(format!("{what}: dtype이 BF16이 아니다"));
    }
    valid_bf16_ptr(desc.ptr, what)
}

/// Gemma 4 GPU 실행기(1 토큰 순전파).
/// [`Gemma4GpuExec::mtp_shared`] 결과. swa=(base, capacity, cell, v_offset, meta), global=(base, cell, meta, k_norm).
#[derive(Clone, Copy, Debug)]
pub struct Gemma4MtpShared {
    pub layers: (usize, usize),
    pub swa: (u64, usize, u64, u64, u64),
    pub global: (u64, u64, u64, u64),
    pub swa_rope: (u64, u64),
    pub global_rope: (u64, u64),
    pub partial: (u64, u64),
    pub final_norm: u64,
    pub window: usize,
    pub eps: f32,
}

/// 이미지 토큰 구간 임베딩 주입 스팬(`tokens` 기준 0-기반, `data`는 `[len, hidden]` f32).
#[derive(Clone, Copy)]
pub struct ImageEmbedSpan<'a> {
    pub start: usize,
    pub len: usize,
    pub data: &'a [f32],
}

/// 청크 프리필 양방향 이미지 마스크용 디바이스 배열(현재 청크에만 유효).
#[derive(Clone, Copy, Debug, Default)]
pub(super) struct MmMask {
    /// 토큰별 이미지 그룹 절대 `(start, end)` int2 배열.
    pub(super) mg: u64,
    /// 16행 블록별 스캔 하한(SWA 창/그룹 시작) 절대 위치.
    pub(super) lo: u64,
    /// 16행 블록별 스캔 상한(그룹 끝/기본 블록 끝) 미포함 절대 위치.
    pub(super) hi: u64,
}

pub struct Gemma4GpuExec<'d> {
    drv: &'d CudaDriver,
    stream: CudaStream<'d>,
    cfg: Gemma4GpuConfig,
    kv_layout: Gemma4KvArenaLayout,
    scratch: Gemma4ScratchLayout,
    aux: Gemma4AuxLayout,
    kernels: Gemma4Kernels<'d>,
    qwen: Qwen4Kernels<'d>,
    kv_buf: DeviceBuf<'d>,
    scratch_buf: DeviceBuf<'d>,
    aux_buf: DeviceBuf<'d>,
    layers: Vec<Gemma4LayerGpu>,
    lm_head: FitqMatDesc,
    final_norm: Gemma4ExactDesc,
    embed_tokens: Gemma4EmbedTable,
    embed_file: Option<File>,
    mapped_embed: Option<(std::sync::Arc<ds_core::fitq2_pack::Fitq2Pack>, usize)>,
    fitq2: Option<(crate::fitq2_exec::Fitq2Kernels<'d>, DeviceBuf<'d>)>,
    /// 청크 임베딩 병렬 조회용(스레드마다 별도 핸들).
    embed_path: std::path::PathBuf,
    eps: f32,
    logit_softcap: f32,
    kv_pos: usize,
    /// MoE 전문가 포인터 테이블(적재 시 H2D 1회) + 층별 디스패치 계획(디바이스 주소).
    _moe_table_buf: Option<DeviceBuf<'d>>,
    moe_dispatch: Vec<Option<MoeLayerDispatch>>,
    /// MoE 슬롯 버퍼(`y_gu`/`xdn`/`y_dn`) 기준 주소와 배치.
    moe_slot_buf: Option<DeviceBuf<'d>>,
    /// HD-P3-B3: 검증 M>1 MoE 토큰 그룹 목록 버퍼([`crate::gemma4_kernels::MOE_GROUP_BYTES`]).
    /// `None`이면(`HD_MOEG=0` 또는 Dense) 기존 (토큰, 슬롯)별 `p8_moe`.
    moe_group_buf: Option<DeviceBuf<'d>>,
    moe_slots: Option<MoeSlotLayout>,
    /// `HD_CUDA_GRAPH`(기본 ON). `graphs[compute_logits as usize]`는 첫 호출 시 캡처한다.
    use_graph: bool,
    /// HD-P3-B: M=1 packed/MoE GEMV를 `gemma4_pk_*` 비동기 스트리밍 커널로 실행(`HD_PK_ASYNC`, 기본 ON).
    pk_async: bool,
    /// HD-P3-B2: M=1 packed/plain8 GEMV를 INT8 A8 `__dp4a`로 실행(`HD_DP4A_GEMV`, 기본 ON). `a8_buf` = [xq | xs].
    a8: bool,
    /// HD-P3-B3: FITQ2 M=1..16 선형을 `gemma4_fq2_mma_c*`(심층 cp.async, 비트 동일)로 실행(`HD_G4Q`, 기본 ON).
    g4q: bool,
    a8_buf: DeviceBuf<'d>,
    a8_s_off: u64,
    chunk: bool,
    batch: batch::Batch<'d>,
    taps: Option<DeviceBuf<'d>>,
    tap_rows: usize,
    rewind_floor: usize,
    /// `graphs[희소][compute_logits]`(HD-DEC-LONG: 희소 스텝은 별도 그래프, 정독 그래프는 기존 그대로).
    graphs: [[Option<CudaGraphExec<'d>>; 2]; 2],
    /// HD-P3-D: 탭 버퍼 용량(행·탭 수). 검증 그래프가 주소를 굳히므로 그래프 캡처 전에 [`Self::reserve_taps`]로 확정한다.
    tap_cap: usize,
    tap_n: usize,
    /// HD-P3-D + HD-SURG-1: GPU argmax 출력/중간 버퍼 및 [밀집/희소][M-1] 검증/AR 그래프(탭 층 키).
    verify_ids: Option<DeviceBuf<'d>>,
    verify_graph: [[Option<(CudaGraphExec<'d>, Vec<usize>)>; VERIFY]; 2],
    suppressed_tokens: Vec<u32>,
    suppressed_tokens_dev: Option<DeviceBuf<'d>>,
    /// HD-SURG-1: 디코드(M=1..16) 호스트 임베딩 재사용 버퍼(매 토큰 힙 할당 제거) 및 1-Pass 융합 토글(`HD_DEC_FUSE`).
    embed_host: Vec<f32>,
    dec_fuse: bool,
    /// HD-DEC-LONG: 장문 디코드·검증 희소 전역 어텐션 설정·버퍼와 요약 완료 타일 수([`sparse_dec`]).
    sdec: SparseDecCfg,
    sdec_lay: Option<sparse_dec::SdecLayout>,
    sdec_buf: Option<DeviceBuf<'d>>,
    sum_hi: usize,
    /// HD-SPARSE-PF: 전역 층별 프리필 타일 요약 영속 캐시(KV 불변 → 신규 타일만 계산).
    pf_sum_buf: Option<DeviceBuf<'d>>,
    pf_sum_hi: Vec<std::cell::Cell<usize>>,
    /// 이미지 멀티모달 프리필용 임시 디바이스 버퍼와 현재 청크 마스크 포인터.
    mm_buf: Option<DeviceBuf<'d>>,
    mm_mask: Option<MmMask>,
}

#[path = "gemma4_batch.rs"]
mod batch;
#[path = "gemma4_sparse_dec.rs"]
mod sparse_dec;
pub use sparse_dec::{SdecMode, SparseDecCfg};
/// 청크 프리필 1회 행 수 상한. 1024행 대비 4096행은 GEMM 타일 효율(N=3840·5376 127→190 TOPS)·
/// 청크당 전문가 전체 디코드·가중치 언팩 횟수를 개선한다(4K 실측 26B/12B/31B +18~24%).
const CHUNK: usize = 4096;
const VERIFY: usize = DECODE_MAX_ROWS;
/// 행 수 선택 시 남겨 둘 VRAM(cuBLAS 작업 공간·그래프·RoPE 표 등).
const ROWS_RESERVE: u64 = 512 << 20;

/// SWA 물리 링 추가 행 상한(멀티턴 `<thought>` 제거·비전 재질의 Prefix KV 무오염 재사용 여유).
/// 64행 미만 검증/소형 청크는 `rows - 1`, 청크 실행기(`rows >= 512`)는 511행 여유를 둔다
/// (`31B +187 MB`, `26B +46 MB`, `12B +73 MB`, 전 3종 256K 단일 24GB 안착).
pub const SWA_RING_EXTRA_CAP: usize = 512;

/// SWA 물리 링 추가 행. 64행 이상 청크는 새 키를 링 밖 임시 셀에서 팩하고(`swa_ring_tmp`),
/// 물리 링에는 `sliding_window + ring_extra(rows)`행을 보관해 멀티턴 Prefix KV 무오염 여유를 확보한다.
fn ring_extra(rows: usize) -> usize {
    rows.min(SWA_RING_EXTRA_CAP) - 1
}

/// `HD_CHUNK_ROWS`(실측 비교용 덮어쓰기) 또는 [`CHUNK`].
fn chunk_rows() -> usize {
    std::env::var("HD_CHUNK_ROWS").ok().and_then(|v| v.parse().ok()).filter(|&n| n > VERIFY).unwrap_or(CHUNK)
}

/// 행 수 `rows`에 비례하는 실행기 버퍼(KV 물리 SWA 링·스크래치·보조·A8·MoE 슬롯·청크 작업 공간) 합.
fn rows_bytes(w: &Gemma4GpuWeights<'_>, cfg: &Gemma4GpuConfig, rows: usize) -> Result<u64, String> {
    let mut phys = cfg.clone();
    phys.sliding_window = cfg.sliding_window.checked_add(ring_extra(rows)).ok_or("SWA 길이 초과")?;
    let kv = Gemma4KvArenaLayout::new(&phys).map_err(|e| e.to_string())?.total_bytes;
    let scratch = Gemma4ScratchLayout::new(cfg, rows).map_err(|e| e.to_string())?.total_bytes;
    let aux = Gemma4AuxLayout::new_trimmed(cfg, rows, Some(chunk_trim(w, cfg)))?;
    let (q, s) = a8_buf_bytes(cfg, aux.max_lin_k)?;
    let moe = if cfg.is_moe { moe_slot_layout(cfg)?.total_bytes * rows as u64 } else { 0 };
    let work = batch::work_bytes(w, cfg, rows, true)? as u64;
    // HD-DEC-LONG 희소 디코드 버퍼(행 수와 무관한 상수, 꺼지면 0)도 같은 예산에서 판정한다.
    let sdec = sparse_dec::sdec_bytes(cfg);
    Ok(kv + scratch + aux.total_bytes + (q + s) * rows as u64 + moe + work + sdec)
}

/// HD-P4A 서빙 자동 ctx 예산용: 청크 1024행(행 선택의 최소 단계) 기준 실행기 VRAM 수요
/// (KV 아레나·스크래치·보조·A8·MoE 슬롯·작업 공간 + 행 선택 여유 [`ROWS_RESERVE`]).
pub fn exec_vram_estimate(w: &Gemma4GpuWeights<'_>, cfg: &Gemma4GpuConfig) -> Result<u64, String> {
    let rows = 1024usize.min(cfg.max_ctx).max(VERIFY).next_multiple_of(4);
    Ok(rows_bytes(w, cfg, rows)? + ROWS_RESERVE)
}

/// 청크 행 수: 명시값이 없으면 [`CHUNK`], 2048, 1024 중 현재 VRAM 여유에 들어가는 가장 큰 값.
fn pick_rows(driver: &CudaDriver, w: &Gemma4GpuWeights<'_>, cfg: &Gemma4GpuConfig, chunk: bool, min_rows: usize) -> Result<usize, String> {
    let fit = |r: usize| r.max(min_rows).min(cfg.max_ctx).max(VERIFY).next_multiple_of(4);
    if !chunk {
        return Ok(fit(VERIFY));
    }
    if std::env::var("HD_CHUNK_ROWS").is_ok() {
        return Ok(fit(chunk_rows()));
    }
    let (free, total) = driver.mem_get_info().map_err(|e| e.to_string())?;
    // HD-PF-2000: 예상 최대 사용량(현재 사용 + 실행기 + CAP_MARGIN)이 상한(HD_VRAM_CAP_MIB, 기본
    // nvidia-smi 23.0 GiB)을 넘지 않는 가장 큰 행. 드라이버 예약분은 total(API)에 이미 빠져 있다.
    let cap = std::env::var("HD_VRAM_CAP_MIB").ok().and_then(|v| v.trim().parse::<u64>().ok())
        .map_or(VRAM_CAP, |mib| mib << 20);
    for r in [CHUNK, 3072, 2048, 1024, min_rows] {
        let rows = fit(r);
        let exec = rows_bytes(w, cfg, rows)?;
        let peak = total - free + exec + CAP_MARGIN;
        if std::env::var("HD_ROWS_DEBUG").as_deref() == Ok("1") {
            eprintln!("[rows] {rows}행 실행기 {} MiB · free {} MiB · 예상 최대 {} MiB · 상한 {} MiB",
                exec >> 20, free >> 20, peak >> 20, cap >> 20);
        }
        if exec + ROWS_RESERVE <= free && peak <= cap {
            return Ok(rows);
        }
    }
    Ok(fit(1024))
}

/// 기본 VRAM 상한(nvidia-smi 기준 23.0 GiB). 31B 256K + fq4 동시 상주 게이트와 같다.
const VRAM_CAP: u64 = 23 << 30;
/// 상한 판정용 실행기 생성 후 추가 할당 여유(cuBLAS 작업 공간·그래프·탭; 31B 실측 ~30 MiB).
const CAP_MARGIN: u64 = 128 << 20;

/// HD-PF-2000: 청크 경로가 실제로 쓰는 보조 폭([`AuxChunkTrim`]). 선형 역회전 임시(`lin_rot_out`)는
/// `chunk_linear_q`를 지나는 선형의 최대 N, 입력 회전·BF16 변환·질의 A8(`lin_rot_in`)은 실제 최대 폭,
/// `ffn_act`는 MoE이거나 1-Pass FFN이 아닌 Dense 층이 있을 때만 행 수만큼 둔다.
pub(crate) fn chunk_trim(w: &Gemma4GpuWeights<'_>, cfg: &Gemma4GpuConfig) -> AuxChunkTrim {
    let mut t = AuxChunkTrim {
        lin_in_k: (2 * cfg.n_heads * cfg.head_dim_swa.max(cfg.head_dim_global)).div_ceil(4),
        lin_out_n: 1,
        ffn_act: false,
    };
    for l in &w.layers {
        let a = &l.attention;
        let fused = l.moe.is_none() && batch::ffn_fusable_mlp(&l.mlp).is_some();
        t.ffn_act |= !fused;
        let mut via = vec![&a.q_proj, &a.k_proj, &a.o_proj, &l.mlp.down_proj];
        via.extend(a.v_proj.iter());
        if !fused {
            via.extend([&l.mlp.gate_proj, &l.mlp.up_proj]);
        }
        if let Some(moe) = &l.moe {
            via.push(&moe.router.proj);
        }
        for d in via {
            t.lin_out_n = t.lin_out_n.max(d.n);
            if d.kind == Gemma4LinearKind::ExactBf16 {
                t.lin_in_k = t.lin_in_k.max(d.k.div_ceil(2));
            } else if d.k > 8192 && d.rot_in > 1 && !(fused && std::ptr::eq(d, &l.mlp.down_proj)) {
                t.lin_in_k = t.lin_in_k.max(d.k);
            }
        }
    }
    t
}

pub(crate) fn f32_bytes(values: &[f32]) -> &[u8] {
    // SAFETY: f32는 self-describing POD이고 슬라이스 수명 동안 유효하다.
    unsafe {
        std::slice::from_raw_parts(values.as_ptr() as *const u8, values.len() * 4)
    }
}

impl<'d> Gemma4GpuExec<'d> {
    /// KV 아레나·스크래치·보조 버퍼 할당, 커널 2종 로드, compact RoPE H2D.
    pub fn new(
        driver: &'d CudaDriver,
        cfg: Gemma4GpuConfig,
        weights: &Gemma4GpuWeights<'d>,
        eps: f32,
        logit_softcap: f32,
    ) -> Result<Self, String> {
        Self::new_with_min_rows(driver, cfg, weights, eps, logit_softcap, 0)
    }

    /// 최소 청크 행 수 제한(이미지 그룹 양방향 어텐션용). `min_rows == 0`이면 기존 동작과 동일하다.
    pub fn new_with_min_rows(
        driver: &'d CudaDriver,
        cfg: Gemma4GpuConfig,
        weights: &Gemma4GpuWeights<'d>,
        eps: f32,
        logit_softcap: f32,
        min_rows: usize,
    ) -> Result<Self, String> {
        if !eps.is_finite() || eps <= 0.0 {
            return Err(format!("eps {eps}는 유한한 양수여야 한다"));
        }
        if !logit_softcap.is_finite() || logit_softcap < 0.0 {
            return Err(format!(
                "logit_softcap {logit_softcap}는 유한한 0 이상이어야 한다"
            ));
        }
        // Gemma 4 확정 3종의 SWA/Global head_dim은 커널 계약(256/512) 고정이다.
        if cfg.head_dim_swa != 256 || cfg.head_dim_global != 512 {
            return Err(format!(
                "head_dim_swa/global {}x{}는 커널 계약 256x512가 아니다",
                cfg.head_dim_swa, cfg.head_dim_global
            ));
        }
        if weights.layers.len() != cfg.num_layers {
            return Err(format!(
                "가중치 층 수 {} != cfg.num_layers {}",
                weights.layers.len(),
                cfg.num_layers
            ));
        }
        if weights.embed_tokens.rows != cfg.vocab_size
            || weights.embed_tokens.cols != cfg.hidden_size
        {
            return Err(format!(
                "embed_tokens 형상 {}x{} != {}x{}",
                weights.embed_tokens.rows,
                weights.embed_tokens.cols,
                cfg.vocab_size,
                cfg.hidden_size
            ));
        }
        if weights.lm_head.n != cfg.vocab_size
            || weights.lm_head.k != cfg.hidden_size
            || weights.lm_head.rot_out != 1
        {
            return Err(format!(
                "lm_head 계약 위반: n={} k={} rot_out={} (vocab={} H={}, rot_out=1 필수)",
                weights.lm_head.n,
                weights.lm_head.k,
                weights.lm_head.rot_out,
                cfg.vocab_size,
                cfg.hidden_size
            ));
        }
        validate_exact_bf16(&weights.final_norm, "final_norm")?;
        // 모든 선형의 회전·코덱 계약을 기동 시 1회 검증(첫 토큰 도중 실패 방지).
        plan_linear_dispatch(&weights.lm_head)?;
        // HD-P3-B 비동기 packed GEMV는 cp.async 16B라 모든 packed 스트림이 16B 정렬이어야 한다.
        let mut pk_aligned = true;
        for layer in &weights.layers {
            let at = &layer.attention;
            let mut descs = vec![&at.q_proj, &at.k_proj, &at.o_proj];
            descs.extend(at.v_proj.as_ref());
            descs.extend([&layer.mlp.gate_proj, &layer.mlp.up_proj, &layer.mlp.down_proj]);
            if let Some(moe) = &layer.moe {
                descs.push(&moe.router.proj);
                descs.extend(moe.experts_gate_up.iter().chain(moe.experts_down.iter()));
            }
            for d in descs {
                plan_linear_dispatch(d)?;
                if matches!(d.kind, Gemma4LinearKind::Packed(_)) {
                    pk_aligned &= d.data % 16 == 0;
                }
            }
        }
        let pk_async = pk_aligned && parse_pk_async_env(std::env::var(HD_PK_ASYNC_ENV).ok().as_deref())?;
        let a8 = pk_aligned && parse_dp4a_env(std::env::var(HD_DP4A_GEMV_ENV).ok().as_deref())?;
        let g4q = parse_g4q_env(std::env::var(HD_G4Q_ENV).ok().as_deref())?;

        let moe_host = build_moe_tables(&cfg, &weights.layers)?;
        let use_graph = parse_cuda_graph_env(std::env::var(HD_CUDA_GRAPH_ENV).ok().as_deref())?;

        // SWA의 논리 길이는 그대로 둔다. 최대 M-1개의 선기록은 이전 윈도우와 겹치지 않는다.
        let chunk = a8 && std::env::var("HD_CHUNK_PREFILL").as_deref() != Ok("0");
        let rows = pick_rows(driver, weights, &cfg, chunk, min_rows)?;
        let mut phys = cfg.clone();
        phys.sliding_window = cfg.sliding_window.checked_add(ring_extra(rows)).ok_or("SWA 길이 초과")?;
        let kv_layout = Gemma4KvArenaLayout::new(&phys).map_err(|e| e.to_string())?;
        let scratch = Gemma4ScratchLayout::new(&cfg, rows).map_err(|e| e.to_string())?;
        let aux = Gemma4AuxLayout::new_trimmed(&cfg, rows, chunk.then(|| chunk_trim(weights, &cfg)))?;

        let stream = driver
            .stream_create(CU_STREAM_NON_BLOCKING)
            .map_err(|e| format!("stream 생성 실패: {e}"))?;
        let kernels = Gemma4Kernels::load(driver)?;
        let qwen = Qwen4Kernels::load(driver)?;

        let alloc = |bytes: u64, what: &str| -> Result<DeviceBuf<'d>, String> {
            let n = usize::try_from(bytes)
                .map_err(|_| format!("{what} {bytes} B가 usize 범위를 넘는다"))?;
            if n == 0 {
                return Err(format!("{what} 할당 크기가 0이다"));
            }
            driver
                .mem_alloc(n)
                .map_err(|e| format!("{what} {n} B 할당 실패: {e}"))
        };
        let kv_buf = alloc(kv_layout.total_bytes, "KV 아레나")?;
        let scratch_buf = alloc(scratch.total_bytes, "스크래치")?;
        let aux_buf = alloc(aux.total_bytes, "보조 버퍼")?;
        let (a8_q_bytes, a8_s_bytes) = a8_buf_bytes(&cfg, aux.max_lin_k)?;
        let a8_buf = alloc((a8_q_bytes + a8_s_bytes) * rows as u64, "A8 버퍼")?;
        let (moe_slot_buf, moe_slots) = if cfg.is_moe {
            let mut lay = moe_slot_layout(&cfg)?;
            lay.xdn *= rows as u64;
            lay.y_dn *= rows as u64;
            lay.total_bytes *= rows as u64;
            (Some(alloc(lay.total_bytes, "MoE 슬롯 버퍼")?), Some(lay))
        } else {
            (None, None)
        };
        let moeg_on = !matches!(
            std::env::var("HD_MOEG").ok().as_deref().map(str::trim),
            Some("0") | Some("off") | Some("false")
        );
        let moe_group_buf = if cfg.is_moe && moeg_on && cfg.num_experts <= 128 {
            Some(alloc(crate::gemma4_kernels::MOE_GROUP_BYTES as u64, "MoE 그룹 버퍼")?)
        } else {
            None
        };
        let (moe_table_buf, moe_dispatch) = if moe_host.bytes.is_empty() {
            (None, moe_host.layers)
        } else {
            let buf = alloc(moe_host.bytes.len() as u64, "MoE 포인터 테이블")?;
            driver
                .memcpy_h2d_async_at(buf.as_raw(), &moe_host.bytes, &stream)
                .map_err(|e| format!("MoE 테이블 H2D 실패: {e}"))?;
            let base = buf.as_raw();
            let layers = moe_host
                .layers
                .into_iter()
                .map(|l| {
                    l.map(|d| MoeLayerDispatch { gu: d.gu.rebase(base), dn: d.dn.rebase(base), ..d })
                })
                .collect();
            (Some(buf), layers)
        };

        let (swa_cos, swa_sin) = build_swa_rope_compact_table(
            cfg.max_ctx,
            cfg.head_dim_swa,
            GEMMA4_SWA_ROPE_THETA,
        );
        let (global_cos, global_sin) = build_global_prope_compact_table(
            cfg.max_ctx,
            cfg.head_dim_global,
            GEMMA4_GLOBAL_PRO_PARTIAL,
            GEMMA4_GLOBAL_ROPE_THETA,
        );
        let aux_base = aux_buf.as_raw();
        driver
            .memcpy_h2d_async_at(aux_base + aux.swa_cos.offset, f32_bytes(&swa_cos), &stream)
            .map_err(|e| format!("SWA cos H2D 실패: {e}"))?;
        driver
            .memcpy_h2d_async_at(aux_base + aux.swa_sin.offset, f32_bytes(&swa_sin), &stream)
            .map_err(|e| format!("SWA sin H2D 실패: {e}"))?;
        driver
            .memcpy_h2d_async_at(
                aux_base + aux.global_cos.offset,
                f32_bytes(&global_cos),
                &stream,
            )
            .map_err(|e| format!("Global cos H2D 실패: {e}"))?;
        driver
            .memcpy_h2d_async_at(
                aux_base + aux.global_sin.offset,
                f32_bytes(&global_sin),
                &stream,
            )
            .map_err(|e| format!("Global sin H2D 실패: {e}"))?;
        let positions_zero = vec![0i32; aux.rows];
        let pos_bytes = unsafe {
            std::slice::from_raw_parts(positions_zero.as_ptr() as *const u8, positions_zero.len() * 4)
        };
        driver
            .memcpy_h2d_async_at(aux_base + aux.positions_dev.offset, pos_bytes, &stream)
            .map_err(|e| format!("positions H2D 실패: {e}"))?;
        stream
            .synchronize()
            .map_err(|e| format!("초기 H2D 동기화 실패: {e}"))?;

        let (fitq2, embed_file) = if weights.mapped_embed.is_some() {
            // S>=2의 CTA별 완료 카운터는 atom.inc가 매 실행마다 0으로 되돌린다.
            let counters = alloc(256 * 4, "FITQ2 split-K 카운터")?;
            driver.memcpy_h2d_async(&counters, &[0; 1024], &stream).map_err(|e| e.to_string())?;
            stream.synchronize().map_err(|e| e.to_string())?;
            (Some((crate::fitq2_exec::Fitq2Kernels::load(driver)?, counters)), None)
        } else {
            (None, Some(File::open(Path::new(&weights.fitq_path))
                .map_err(|e| format!("{} 열기 실패: {e}", weights.fitq_path.display()))?))
        };

        let batch = batch::Batch::new(driver, weights, &cfg, rows, chunk)?;
        let sdec = SparseDecCfg::from_env();
        let sdec_lay = sparse_dec::SdecLayout::new(&cfg, &sdec);
        let sdec_buf = match &sdec_lay {
            Some(l) => Some(alloc(l.total, "희소 디코드 버퍼")?),
            None => None,
        };
        let ngl = cfg.layer_is_global.iter().filter(|b| **b).count();
        let pf_sum_buf = if chunk && batch.pfa.sparse && batch.pfa.qblk > 0 {
            let tiles = cfg.max_ctx.div_ceil(32) + 1;
            let nk = cfg.n_kv_global;
            let sb = (nk * tiles * 1024).next_multiple_of(256);
            let cb = (nk * tiles * 4).next_multiple_of(256);
            Some(alloc((ngl * (sb + cb)) as u64, "프리필 희소 요약 캐시")?)
        } else {
            None
        };
        let pf_sum_hi = (0..ngl).map(|_| std::cell::Cell::new(0usize)).collect();
        let embed_host = vec![0.0f32; VERIFY * cfg.hidden_size];
        Ok(Self {
            drv: driver,
            stream,
            cfg,
            kv_layout,
            scratch,
            aux,
            kernels,
            qwen,
            kv_buf,
            scratch_buf,
            aux_buf,
            layers: weights.layers.clone(),
            lm_head: weights.lm_head.clone(),
            final_norm: weights.final_norm.clone(),
            embed_tokens: weights.embed_tokens.clone(),
            embed_file,
            mapped_embed: weights.mapped_embed.clone(),
            fitq2,
            embed_path: weights.fitq_path.clone(),
            eps,
            logit_softcap,
            kv_pos: 0,
            _moe_table_buf: moe_table_buf,
            moe_dispatch,
            moe_slot_buf,
            moe_group_buf,
            moe_slots,
            use_graph,
            pk_async,
            a8,
            g4q,
            a8_buf,
            a8_s_off: a8_q_bytes * rows as u64,
            chunk,
            batch, taps: None, tap_rows: 0, rewind_floor: 0,
            graphs: [[None, None], [None, None]],
            tap_cap: 0, tap_n: 0, verify_ids: None, verify_graph: Default::default(),
            suppressed_tokens: Vec::new(), suppressed_tokens_dev: None,
            embed_host,
            dec_fuse: !matches!(
                std::env::var("HD_DEC_FUSE").ok().as_deref().map(str::trim),
                Some("0") | Some("off") | Some("false")
            ),
            sdec, sdec_lay, sdec_buf, sum_hi: 0,
            pf_sum_buf, pf_sum_hi,
            mm_buf: None,
            mm_mask: None,
        })
    }

    /// 현재 시퀀스 위치를 0으로 초기화한다(SWA 링/Global은 위치 0부터 덮어쓴다).
    pub fn reset_kv(&mut self) {
        self.kv_pos = 0;
        self.rewind_floor = 0;
        self.tap_rows = 0;
        self.sum_hi = 0;
        for h in self.pf_sum_hi.iter() { h.set(0); }
    }

    /// 마지막으로 기록한 시퀀스 위치의 다음 값.
    pub fn position(&self) -> usize {
        self.kv_pos
    }

    /// 청크 프리필 cuBLAS(FP16 GEMM)를 적재해 쓰는가(`/health` `cublas`).
    pub fn cublas_active(&self) -> bool {
        self.batch.has_cublas()
    }

    /// Installs the generation policy before verification graphs capture its device address.
    pub fn set_suppressed_tokens(&mut self, mut ids: Vec<u32>) -> Result<(), String> {
        if self.verify_ids.is_some() {
            return Err("generation suppression must be configured before verification".into());
        }
        ids.sort_unstable();
        ids.dedup();
        let mut device = None;
        if !ids.is_empty() {
            let vocab = self.cfg.vocab_size;
            if ids.len() >= vocab || ids.last().is_some_and(|&id| id as usize >= vocab) {
                return Err("invalid suppress_tokens for the output vocabulary".into());
            }
            self.kernels.require_suppression_abi()?;
            let bytes: Vec<u8> = ids.iter().flat_map(|id| id.to_le_bytes()).collect();
            let buffer = self.drv.mem_alloc(bytes.len()).map_err(|e| e.to_string())?;
            self.stream.memcpy_h2d_async(&buffer, &bytes).map_err(|e| e.to_string())?;
            self.stream.synchronize().map_err(|e| e.to_string())?;
            device = Some(buffer);
        }
        self.suppressed_tokens = ids;
        self.suppressed_tokens_dev = device;
        Ok(())
    }

    pub fn suppressed_tokens(&self) -> &[u32] {
        &self.suppressed_tokens
    }

    /// 설정 사본.
    pub fn config(&self) -> &Gemma4GpuConfig {
        &self.cfg
    }

    /// HD-P3-D 드래프터 공용: 실행 스트림(드래프터 커널·그래프도 같은 스트림 순서로 실행한다).
    pub fn stream(&self) -> &CudaStream<'d> {
        &self.stream
    }

    /// HD-P3-D 드래프터 공용: 드라이버·gemma4 커널 모듈·`lm_head` 디스크립터.
    pub fn driver(&self) -> &'d CudaDriver {
        self.drv
    }

    pub fn kernels(&self) -> &Gemma4Kernels<'d> {
        &self.kernels
    }

    pub fn lm_head(&self) -> &FitqMatDesc {
        &self.lm_head
    }

    /// FITQ2 본체 여부(`lm_head`가 FITQ2 plain8 코드라 [`Self::run_linear`] 경로로만 실행한다).
    /// 타깃 모델 경로(FITQ2면 매니페스트 폴더). HD-P3-B3 드래프터가 `lmhead_svd512.bin`을 찾는다.
    pub fn model_path(&self) -> &std::path::Path {
        &self.embed_path
    }

    /// HD-P3-B3 FITQ2 심층 cp.async 커널 사용 여부(`HD_G4Q`). 드래프터 선형도 같은 판단을 따른다.
    pub fn g4q_enabled(&self) -> bool {
        self.g4q
    }

    pub fn is_fitq2(&self) -> bool {
        self.fitq2.is_some()
    }

    /// 타깃과 같은 스케일(`sqrt(H)`)의 임베딩 행.
    pub fn embed_scaled(&mut self, token: u32, out: &mut [f32]) -> Result<(), String> {
        let s = (self.cfg.hidden_size as f32).sqrt();
        self.embed_row(token, s, out)
    }

    /// MTP(assistant) 드래프터가 읽는 타깃 자원: 마지막 SWA·Global 생산층 KV 슬롯, RoPE 표, 어텐션 부분합, final norm.
    pub fn mtp_shared(&self) -> Result<Gemma4MtpShared, String> {
        let find = |global: bool| {
            self.layers
                .iter()
                .rev()
                .find_map(|l| {
                    let b = self.kv_layout.binding(l.index)?;
                    let s = self.kv_layout.slot(b.slot)?;
                    (b.is_producer && b.kind.is_global() == global).then_some((l, b, s))
                })
                .ok_or("MTP 공유 KV 생산층 없음")
        };
        let ((ls, bs, ss), (lg, bg, sg)) = (find(false)?, find(true)?);
        Ok(Gemma4MtpShared {
            layers: (ls.index, lg.index),
            swa: (self.kv_ptr(bs.offset), ss.capacity, ss.cell.cell_bytes,
                ss.cell.v_offset.ok_or("SWA v_offset 없음")?, ss.cell.meta_offset),
            global: (self.kv_ptr(bg.offset), sg.cell.cell_bytes, sg.cell.meta_offset, lg.attention.k_norm.ptr),
            swa_rope: (self.aux_ptr(self.aux.swa_cos), self.aux_ptr(self.aux.swa_sin)),
            global_rope: (self.aux_ptr(self.aux.global_cos), self.aux_ptr(self.aux.global_sin)),
            partial: (self.aux_ptr(self.aux.attn_partial_o), self.aux_ptr(self.aux.attn_partial_ml)),
            final_norm: self.final_norm.ptr,
            window: self.cfg.sliding_window,
            eps: self.eps,
        })
    }

    /// 보조 레이아웃.
    pub fn aux_layout(&self) -> &Gemma4AuxLayout {
        &self.aux
    }

    fn aux_ptr(&self, r: Gemma4AuxRegion) -> u64 {
        self.aux_buf.as_raw() + r.offset
    }

    fn scratch_ptr(&self, r: Gemma4ScratchRegion) -> u64 {
        self.scratch_buf.as_raw() + r.offset
    }

    fn kv_ptr(&self, offset: u64) -> u64 {
        self.kv_buf.as_raw() + offset
    }

    /// 공통 선형 투영. `x`/`y`가 겹치지 않는 스크래치 슬롯임을 호출부가 보장한다.
    pub fn run_linear(
        &self,
        desc: &FitqMatDesc,
        x: u64,
        y: u64,
        m: usize,
    ) -> Result<(), String> {
        self.run_linears_shared_input(x, &[(desc, y)], m)
    }

    /// 같은 입력 `x`를 쓰는 선형 묶음. 연속한 선형이 같은 회전 입력([`shares_rotated_input`])이면
    /// `rht_in`을 1회만 실행해 `lin_rot_in`을 재사용한다(결정적 커널의 동일 계산 제거 → 비트 동일).
    pub fn run_linears_shared_input(
        &self,
        x: u64,
        items: &[(&FitqMatDesc, u64)],
        m: usize,
    ) -> Result<(), String> {
        self.run_linears_shared_opts(x, items, m, false, false)
    }

    fn run_linears_shared_opts(
        &self,
        x: u64,
        items: &[(&FitqMatDesc, u64)],
        m: usize,
        skip_rot_out: bool,
        pre_a8: bool,
    ) -> Result<(), String> {
        if m > self.scratch.rows { return Err("배치 행 수 초과".into()); }
        if m > VERIFY {
            return self.chunk_linears(x, items, m, None);
        }
        if let Some((kernels, counters)) = &self.fitq2 {
            return self.fitq2_linears(kernels, counters.as_raw(), x, items, m as u32, None);
        }
        let mut rotated: Option<&FitqMatDesc> = None;
        // HD-P3-B2: A8 버퍼에 양자화된 입력의 주소(같은 회전 입력을 쓰는 묶음에서 1회만 양자화).
        let mut quant_src: Option<u64> = None;
        let (a8_q, a8_s) = self.a8_ptrs();
        // 묶음 전체가 A8을 쓰면 f32 lin_rot_in 출력(y)을 아무도 안 읽으므로 y=0(0-SMEM 워프 패스트패스).
        let all_a8 = self.a8 && items.iter().all(|&(d, _)| {
            a8_k_supported(d.k) && match plan_linear_dispatch(d) {
                Ok(p) => matches!(p.kernel, LinearDispatchKernel::PackedGemv(_))
                    || (p.kernel == LinearDispatchKernel::Plain8Gemv && d.data % 16 == 0),
                Err(_) => false,
            }
        });
        for &(desc, y) in items {
            let plan = plan_linear_dispatch(desc)?;
            if plan.kernel == LinearDispatchKernel::Bf16Gemv {
                self.qwen.gemv_bf16(&self.stream, x, desc.data, y, m, desc.n, desc.k)?;
                continue;
            }
            // packed 전부 + plain8(16B 정렬, lm_head 포함). 두 경로 모두 같은 회전 입력은 1회만 양자화한다.
            let use_a8 = self.a8
                && a8_k_supported(desc.k)
                && match plan.kernel {
                    LinearDispatchKernel::PackedGemv(_) => true,
                    LinearDispatchKernel::Plain8Gemv => desc.data % 16 == 0,
                    LinearDispatchKernel::Bf16Gemv | LinearDispatchKernel::Fitq2Mma => false,
                };
            if pre_a8 && use_a8 {
                self.gemv_rotated(desc, plan, x, Some((a8_q, a8_s)), y, m, skip_rot_out)?;
                continue;
            }
            let x_in = if plan.rotate_in {
                let dst = self.aux_ptr(self.aux.lin_rot_in);
                if !rotated.is_some_and(|r| shares_rotated_input(r, desc)) {
                    let bytes = (m as u64)
                        .checked_mul(desc.k as u64)
                        .and_then(|v| v.checked_mul(4))
                        .ok_or("rht_in 바이트 오버플로")?;
                    if bytes > self.aux.lin_rot_in.bytes {
                        return Err(format!(
                            "{}: rht_in {bytes} B > lin_rot_in {} B",
                            desc.name, self.aux.lin_rot_in.bytes
                        ));
                    }
                    if use_a8 && desc.rot_in >= GEMMA4_A8_BLOCK {
                        let y_out = if all_a8 { 0 } else { dst };
                        self.kernels.rht_in_q8(
                            &self.stream, x, desc.sign_in, y_out, a8_q, a8_s, m, desc.k, desc.rot_in,
                        )?;
                        quant_src = Some(dst);
                    } else {
                        self.qwen
                            .rht_in(&self.stream, x, desc.sign_in, dst, m, desc.k, desc.rot_in)?;
                        quant_src = None;
                    }
                    rotated = Some(desc);
                }
                dst
            } else {
                x
            };
            let a8 = if use_a8 {
                if quant_src != Some(x_in) {
                    self.kernels.quant_q8b64(&self.stream, x_in, a8_q, a8_s, desc.k, m)?;
                    quant_src = Some(x_in);
                }
                Some((a8_q, a8_s))
            } else {
                None
            };
            self.gemv_rotated(desc, plan, x_in, a8, y, m, skip_rot_out)?;
        }
        Ok(())
    }

    // M=1..16 모두 같은 입력 양자화와 K 분할을 사용한다. 청크 언팩 공간은 이 구간에 비어 있다.
    // `pre_sign`: 앞 융합 커널이 이미 A8(q, sx, sum)을 채워둔 sign_in 주소(일치하는 첫 그룹은 quant_a8 생략).
    fn fitq2_linears(
        &self, kernels: &crate::fitq2_exec::Fitq2Kernels<'_>, counters: u64,
        x: u64, items: &[(&FitqMatDesc, u64)], m: u32, pre_sign: Option<u64>,
    ) -> Result<(), String> {
        let (q, sx) = self.a8_ptrs();
        // 31B의 o/down은 N=5376, 42타일이다. 3분할 126 CTA는 82 SM × 2 CTA 안에 들어간다.
        // 4분할 168 CTA는 꼬리가 남는다. AR과 Verify가 항상 같은 분할을 사용한다.
        const TARGET_CTAS: u32 = 126;
        let work = &self.batch.work;
        let st = &self.stream;
        let mut pre = pre_sign;
        let mut previous = None;
        let mut i = 0;
        while i < items.len() {
            let (d, y) = items[i];
            i += 1;
            if d.kind == Gemma4LinearKind::ExactBf16 {
                if (9..=16).contains(&m) && d.n == 5376 && d.k == 8192 {
                    let w = d.data;
                    let plan = crate::gemma4_kernels::Gemma4LaunchPlan { grid: [168, 1, 1], block: 256, smem: 0 };
                    unsafe {
                        self.kernels.launch("gemma4_bf16_gemv_m16", plan, st, &mut crate::qwen4_gpu_exec::kargs![x, w, y, m])?;
                    }
                } else {
                    self.qwen.gemv_bf16(st, x, d.data, y, m as usize, d.n, d.k)?;
                }
                continue;
            }
            let p = d.binding().ok_or("FITQ2 선형 바인딩 누락")?;
            let sum = sx + (m * (p.k / p.a8_block_size) * 4) as u64;
            if pre == Some(p.sign_in) {
                pre = None;
            } else if !previous.is_some_and(|a| shares_rotated_input(a, d)) {
                kernels.quant_g4(st, x, p.sign_in, q, sx, sum, m, p.k, p.rot_in)?;
            }
            previous = Some(d);
            let plain = ds_core::fitq2_pack::FQ2_CODE_PLAIN8;
            if p.a8_block_size == 64 || p.n % 128 != 0 || p.rot_out == 64
                || (p.code_id == plain && p.rot_out > 1)
            {
                kernels.g4_split(st, &p, q, sx, sum, y, m, work.as_raw(), work.len(), counters, TARGET_CTAS)?;
                continue;
            }
            if p.code_id == plain {
                kernels.plain8_lmhead_m16(st, &p, q, sx, y, m, 1., 0.)?;
                continue;
            }
            let mut group = [(p,y); 4];
            let mut len = 1;
            while len < 4 && i < items.len() && shares_rotated_input(d, items[i].0) {
                let (next, out) = items[i];
                if next.n % 128 != 0 || next.rot_out == 64 || next.kind == Gemma4LinearKind::Fitq2(plain) {
                    break;
                }
                group[len] = (next.binding().ok_or("FITQ2 그룹 바인딩 누락")?, out);
                i += 1;
                len += 1;
            }
            // HD-P3-B3: 공용 경로와 같은 S로 심층 cp.async 커널을 먼저 시도한다(비트 동일, 조건 밖이면 공용).
            if len > 1 {
                let s = fitq2_group_splits(&group[..len], TARGET_CTAS);
                if self.g4q && self.kernels.fq2_mma(st, &group[..len], q, sx, sum, m, s,
                    work.as_raw(), work.len(), counters, 256)? {
                    continue;
                }
                if kernels.mma_m16_fused_group(st, &group[..len], q, sx, sum, m,
                    work.as_raw(), work.len(), counters, 256, TARGET_CTAS, true)? {
                    continue;
                }
            }
            for (proj, out) in &group[..len] {
                if self.g4q {
                    if let Some(s) = crate::fitq2_exec::fitq2_m16_fused_plan(
                        proj.n, proj.k, m, proj.code_id, proj.rot_out, TARGET_CTAS, true,
                    ) {
                        if self.kernels.fq2_mma(st, &[(*proj, *out)], q, sx, sum, m, s,
                            work.as_raw(), work.len(), counters, 256)? {
                            continue;
                        }
                    }
                }
                if !kernels.mma_m16_fused(st, proj, q, sx, sum, *out, m,
                    work.as_raw(), work.len(), counters, 256, TARGET_CTAS, true)? {
                    // 4워드 배수 타일이 아닌 코덱도 정수 MMA로 처리한다.
                    kernels.mma_s8_b128_f32(st, proj, q, sx, sum, *out, m)?;
                }
            }
        }
        Ok(())
    }

    pub(crate) fn embed_row(&mut self, token: u32, scale: f32, out: &mut [f32]) -> Result<(), String> {
        if let Some((pack, shard)) = &self.mapped_embed {
            let data = pack.shard_bytes(*shard).ok_or("임베딩 mmap 누락")?;
            lookup_embed_scaled(&mut std::io::Cursor::new(data), &self.embed_tokens, token, scale, out)
        } else {
            lookup_embed_scaled(self.embed_file.as_mut().ok_or("임베딩 파일 누락")?, &self.embed_tokens, token, scale, out)
        }
    }

    /// A8 버퍼 (xq, xs) 디바이스 주소.
    fn a8_ptrs(&self) -> (u64, u64) {
        let b = self.a8_buf.as_raw();
        (b, b + self.a8_s_off)
    }

    /// 회전 기저 입력 `x_in`에 대한 plain8/packed GEMV + (필요 시) 출력 역회전.
    /// `a8 = Some((xq, xs))`이면 packed와 plain8 모두 `x_in`의 A8 양자화본으로 정수 내적을 실행한다.
    fn gemv_rotated(
        &self,
        desc: &FitqMatDesc,
        plan: LinearDispatchPlan,
        x_in: u64,
        a8: Option<(u64, u64)>,
        y: u64,
        m: usize,
        skip_rot_out: bool,
    ) -> Result<(), String> {
        let do_rot_out = plan.rotate_out && !skip_rot_out;
        let y_dst = if do_rot_out {
            let bytes = (m as u64)
                .checked_mul(desc.n as u64)
                .and_then(|v| v.checked_mul(4))
                .ok_or("rht_out 바이트 오버플로")?;
            if bytes > self.aux.lin_rot_out.bytes {
                return Err(format!(
                    "{}: rht_out {bytes} B > lin_rot_out {} B",
                    desc.name, self.aux.lin_rot_out.bytes
                ));
            }
            self.aux_ptr(self.aux.lin_rot_out)
        } else {
            y
        };
        match plan.kernel {
            LinearDispatchKernel::Plain8Gemv if a8.is_some() => {
                let (xq, xs) = a8.unwrap_or_default();
                self.kernels.p8_plain8(&self.stream, xq, xs, desc.data, desc.s_row, y_dst, desc.n, desc.k, m)?
            }
            LinearDispatchKernel::Plain8Gemv => self.qwen.gemv_plain8(
                &self.stream,
                x_in,
                desc.data,
                desc.s_row,
                y_dst,
                m,
                desc.n,
                desc.k,
            )?,
            LinearDispatchKernel::PackedGemv(tier) if a8.is_some() => {
                let (xq, xs) = a8.unwrap_or_default();
                self.kernels.p8_gemv(
                    &self.stream, tier, xq, xs, desc.data, desc.s_row, y_dst, desc.n, desc.k, desc.unit, m,
                )?
            }
            // 비동기 스트리밍은 t6(타일 48워드·플래그 4비트)에서만 이득(in-situ 실측: 26B/12B/31B t6 −5~27%,
            // t3~t5는 290 W 전력 상한 하에서 명령 증가분만큼 +2~10% 퇴보) → t6 dense + MoE에만 적용.
            LinearDispatchKernel::PackedGemv(tier) if self.pk_async && m == 1 && tier == FitqTier::T6 => self.kernels.pk_gemv(
                &self.stream,
                tier,
                x_in,
                desc.data,
                desc.s_row,
                y_dst,
                desc.n,
                desc.k,
                desc.unit,
            )?,
            LinearDispatchKernel::PackedGemv(tier) => self.qwen.gemv_packed(
                &self.stream,
                tier,
                x_in,
                desc.data,
                desc.s_row,
                y_dst,
                m,
                desc.n,
                desc.k,
                desc.unit,
            )?,
            LinearDispatchKernel::Bf16Gemv | LinearDispatchKernel::Fitq2Mma => {
                return Err(format!("{}: FITQ1 회전 GEMV 대상이 아니다", desc.name))
            }
        }
        if do_rot_out {
            // rot_out=128은 워프 셔플 고속 경로, 그 외 2의 거듭제곱(26B gate/up 64)은 범용 smem FWHT.
            if desc.rot_out == 128 {
                self.qwen
                    .rht_out(&self.stream, y_dst, desc.out_signs, y, m, desc.n, desc.rot_out)?;
            } else {
                self.kernels
                    .rht_out(&self.stream, y_dst, desc.out_signs, y, m, desc.n, desc.rot_out)?;
            }
        }
        Ok(())
    }

    /// 8전문가 packed GEMV 1런치: `pk_async`면 `gemma4_pk_moe_*`, 아니면 기존 `qwen4_moe_gemv_*`(비트 동일).
    #[allow(clippy::too_many_arguments)]
    fn moe_gemv(
        &self,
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
        if self.pk_async {
            self.kernels.pk_moe(
                &self.stream, shared_x, nw, x, tb_streams, tb_srow, tb_tier, tb_unit, ids, y, slots, n, k,
            )
        } else {
            self.qwen.moe_gemv_packed(
                &self.stream, shared_x, nw, x, tb_streams, tb_srow, tb_tier, tb_unit, ids, y, slots, n, k,
            )
        }
    }

    /// 토큰 1개를 `pos`에 이어 처리한다.
    ///
    /// 호스트 임베딩 조회·H2D와 디바이스 `pos` 1워드 H2D만 그래프 밖에서 하고, 층 루프 + 최종 norm +
    /// `lm_head` + softcap은 [`Self::enqueue_token`] 1개 CUDA Graph로 리플레이한다(`HD_CUDA_GRAPH=0`이면 eager).
    /// `compute_logits=false`이면 `final_norm` + `lm_head` + `logit_softcap`을 생략한다.
    pub fn forward_token(
        &mut self,
        token_id: u32,
        pos: usize,
        compute_logits: bool,
    ) -> Result<Option<Vec<f32>>, String> {
        if pos >= self.cfg.max_ctx {
            return Err(format!(
                "pos {pos} >= max_ctx {}",
                self.cfg.max_ctx
            ));
        }
        let pos_i32 = i32::try_from(pos).map_err(|_| format!("pos {pos}가 i32 범위 초과"))?;
        let h = self.cfg.hidden_size;
        let scale_sqrt_h = (h as f32).sqrt();

        // 1. 호스트 int8row 임베딩 조회(+sqrt(H) 스케일) 후 H2D.
        let mut embed_host = vec![0f32; h];
        self.embed_row(token_id, scale_sqrt_h, &mut embed_host)?;
        let pos_bytes = pos_i32.to_le_bytes();
        self.drv
            .memcpy_h2d_async_at(
                self.aux_ptr(self.aux.positions_dev),
                &pos_bytes,
                &self.stream,
            )
            .map_err(|e| format!("positions H2D 실패: {e}"))?;
        self.drv
            .memcpy_h2d_async_at(
                self.scratch_ptr(self.scratch.x),
                f32_bytes(&embed_host),
                &self.stream,
            )
            .map_err(|e| format!("embed H2D 실패: {e}"))?;
        // 로컬 host 버퍼 수명 보장 + 이전 토큰 커널 완료 대기(같은 스트림 FIFO).
        self.stream
            .synchronize()
            .map_err(|e| format!("입력 H2D 동기화 실패: {e}"))?;
        // HD-DEC-LONG: 희소 행이면 모자란 확정 타일 요약을 그래프 밖에서 채우고 희소 그래프를 쓴다.
        self.sdec_invalidate(pos);
        let sparse = self.sdec_prepare(pos, pos)?;

        // 2. 층 루프 + (선택) 로짓: Graph 리플레이 또는 eager.
        if self.use_graph {
            let (si, gi) = (usize::from(sparse.on()), usize::from(compute_logits));
            if self.graphs[si][gi].is_none() {
                self.stream
                    .begin_capture(StreamCaptureMode::ThreadLocal)
                    .map_err(|e| format!("그래프 캡처 시작 실패: {e}"))?;
                let r = self.enqueue_token(compute_logits, sparse);
                let g = self
                    .stream
                    .end_capture()
                    .map_err(|e| format!("그래프 캡처 종료 실패: {e}"))?;
                r?;
                let exec = g
                    .instantiate(0)
                    .map_err(|e| format!("그래프 인스턴스화 실패: {e}"))?;
                self.graphs[si][gi] = Some(exec);
            }
            if let Some(g) = &self.graphs[si][gi] {
                g.launch(&self.stream)
                    .map_err(|e| format!("그래프 리플레이 실패: {e}"))?;
            }
        } else {
            self.enqueue_token(compute_logits, sparse)?;
        }
        self.kv_pos = pos + 1;
        self.rewind_floor = self.kv_pos;
        self.tap_rows = 0;

        // 3. 최종 로짓 D2H(그래프 밖).
        if !compute_logits {
            // 스트림에 남은 커널이 보조/스크래치 버퍼를 쓰는 동안 반환이나 드롭되지 않게 한다.
            self.stream
                .synchronize()
                .map_err(|e| format!("forward 동기화 실패: {e}"))?;
            return Ok(None);
        }
        let logits_ptr = self.scratch_ptr(self.scratch.logits);
        let mut logits = vec![0f32; self.cfg.vocab_size];
        let logits_bytes = unsafe {
            std::slice::from_raw_parts_mut(
                logits.as_mut_ptr() as *mut u8,
                logits.len() * 4,
            )
        };
        self.drv
            .memcpy_d2h_async_at(logits_bytes, logits_ptr, &self.stream)
            .map_err(|e| format!("logits D2H 실패: {e}"))?;
        self.stream
            .synchronize()
            .map_err(|e| format!("logits 동기화 실패: {e}"))?;
        Ok(Some(logits))
    }

    /// 1-토큰 디바이스 작업 전체(층 루프 + 최종 norm + `lm_head` + softcap)를 스트림에 적재한다.
    ///
    /// CUDA Graph 계약: 고정 주소 버퍼와 디바이스 `positions`만 읽고, 호스트 D2H·동기화·토큰 의존
    /// 호스트 분기가 없다(아래 `graph-body` 구간은 계약 테스트가 정적으로 검사한다).
    // <graph-body-begin>
    fn enqueue_token(&self, compute_logits: bool, sparse: SdecMode) -> Result<(), String> {
        self.enqueue_rows(1, usize::from(compute_logits), None, sparse)
    }

    /// `sparse`(HD-DEC-LONG): M <= 8 Global 어텐션을 행별 희소 경로로 낸다(정독 행은 기존과 비트 동일).
    fn enqueue_rows(
        &self,
        m: usize,
        logits_rows: usize,
        taps: Option<(&[usize], usize)>,
        sparse: SdecMode,
    ) -> Result<(), String> {
        let compute_logits = logits_rows > 0;
        let h = self.cfg.hidden_size;
        let x_ptr = self.scratch_ptr(self.scratch.x);
        let normed_ptr = self.scratch_ptr(self.scratch.normed);
        let q_ptr = self.scratch_ptr(self.scratch.q);
        let k_ptr = self.scratch_ptr(self.scratch.k);
        let v_ptr = self.scratch_ptr(self.scratch.v);
        let attn_ptr = self.scratch_ptr(self.scratch.attn_out);
        let gate_up_ptr = self.scratch_ptr(self.scratch.gate_up);
        let router_ptr = self.scratch_ptr(self.scratch.moe_router);
        let topk_idx_ptr = self.scratch_ptr(self.scratch.moe_topk_idx);
        let topk_w_ptr = self.scratch_ptr(self.scratch.moe_topk_w);
        let logits_ptr = if logits_rows > 1 {
            self.batch.work.as_raw()
        } else { self.scratch_ptr(self.scratch.logits) };
        let positions_ptr = self.aux_ptr(self.aux.positions_dev);
        let branch_ptr = self.aux_ptr(self.aux.branch_tmp);
        let ffn_act_ptr = self.aux_ptr(self.aux.ffn_act);
        let moe_branch_ptr = self.aux_ptr(self.aux.moe_branch);
        let moe_tmp_ptr = self.aux_ptr(self.aux.moe_tmp_h);
        let lin_rot_in_ptr = self.aux_ptr(self.aux.lin_rot_in);
        let swa_cos_ptr = self.aux_ptr(self.aux.swa_cos);
        let swa_sin_ptr = self.aux_ptr(self.aux.swa_sin);
        let global_cos_ptr = self.aux_ptr(self.aux.global_cos);
        let global_sin_ptr = self.aux_ptr(self.aux.global_sin);
        let attn_partial = (
            self.aux_ptr(self.aux.attn_partial_o),
            self.aux_ptr(self.aux.attn_partial_ml),
        );
        let eps = self.eps;
        let stream = &self.stream;
        // HD-P3-C: 앞 층 끝 잔차·norm이 만든 이 층 qkv 입력 A8(청크 Dense만).
        let mut pre_qkv: Option<(u64, u64, u64)> = None;
        // FITQ2 디코드: 직전 잔차·norm 커널이 다음 선형 묶음 입력 A8(b128)까지 낸 경우 그 sign_in.
        let mut q128_qkv: Option<u64> = None;
        let dec_fq2_fuse = m <= VERIFY && self.dec_fuse && self.fitq2.is_some();
        let fq2_group_sign = |items: &[&FitqMatDesc]| -> Option<(u64, usize)> {
            let first = *items.first()?;
            let b0 = first.binding()?;
            if !matches!(first.kind, Gemma4LinearKind::Fitq2(_)) || !(b0.rot_in == 1 || b0.rot_in == 128) {
                return None;
            }
            if items[1..].iter().all(|d| matches!(d.kind, Gemma4LinearKind::Fitq2(_)) && shares_rotated_input(first, d)) {
                Some((b0.sign_in, b0.rot_in as usize))
            } else {
                None
            }
        };
        let mut gl = 0usize;

        for (li, layer) in self.layers.iter().enumerate() {
            let binding = self
                .kv_layout
                .binding(layer.index)
                .ok_or_else(|| format!("layer {} KV 바인딩 없음", layer.index))?;
            if !binding.is_producer {
                return Err(format!(
                    "layer {}: KV Sharing 소비층은 확정 3종 범위 밖이다",
                    layer.index
                ));
            }
            let slot = self
                .kv_layout
                .slot(binding.slot)
                .ok_or_else(|| format!("layer {}: KV 슬롯 {} 없음", layer.index, binding.slot))?;
            let slot_base = self.kv_ptr(binding.offset);
            let is_global = binding.kind.is_global();

            validate_exact_bf16(&layer.input_layernorm, "input_layernorm")?;
            validate_exact_bf16(&layer.post_attention_layernorm, "post_attention_layernorm")?;
            validate_exact_bf16(&layer.pre_feedforward_layernorm, "pre_feedforward_layernorm")?;
            validate_exact_bf16(&layer.post_feedforward_layernorm, "post_feedforward_layernorm")?;
            validate_exact_bf16(&layer.layer_scalar, "layer_scalar")?;
            validate_exact_bf16(&layer.attention.q_norm, "q_norm")?;
            validate_exact_bf16(&layer.attention.k_norm, "k_norm")?;

            // HD-P3-B: 다음 norm은 앞 층 끝 residual 커널이 융합 생성한다(비트 동일). 마지막 층은
            // compute_logits면 final_norm까지 융합.
            let next_norm = match self.layers.get(li + 1) {
                Some(next) => next.input_layernorm.ptr,
                None if compute_logits => self.final_norm.ptr,
                None => 0,
            };
            // 1) input_layernorm (0층만 단독, 이후 층은 앞 층 끝에서 융합)
            if li == 0 {
                self.kernels.rmsnorm_direct(
                    stream,
                    x_ptr,
                    layer.input_layernorm.ptr,
                    normed_ptr,
                    m,
                    h,
                    eps,
                )?;
            }

            // 2) Attention
            let hd = if is_global {
                self.cfg.head_dim_global
            } else {
                self.cfg.head_dim_swa
            };
            let n_q = self.cfg.n_heads;
            let n_kv = if is_global {
                self.cfg.n_kv_global
            } else {
                self.cfg.n_kv_swa
            };
            let rot_pairs = if is_global {
                global_prope_rotated_pairs(self.cfg.head_dim_global, GEMMA4_GLOBAL_PRO_PARTIAL)
            } else {
                self.cfg.head_dim_swa / 2
            };
            let (cos_ptr, sin_ptr) = if is_global {
                (global_cos_ptr, global_sin_ptr)
            } else {
                (swa_cos_ptr, swa_sin_ptr)
            };
            // q/k(/v)는 같은 입력·같은 sign_in(실측) → rht_in 1회 공유. 커널 순서만 앞당기고 데이터 의존은 동일.
            let mut qkv: Vec<(&FitqMatDesc, u64)> =
                vec![(&layer.attention.q_proj, q_ptr), (&layer.attention.k_proj, k_ptr)];
            if !is_global {
                let v_desc = layer.attention.v_proj.as_ref().ok_or_else(|| {
                    format!("layer {}: SWA인데 v_proj가 없다", layer.index)
                })?;
                qkv.push((v_desc, v_ptr));
            }
            // HD-SURG-2: FITQ1 디코드(M<=8)에서 q/k/v가 모두 rot_out=128이면 rht_out을 소비 커널(qk_norm/kv_fused)에 융합.
            let fuse_qkv_rht = m <= VERIFY
                && self.dec_fuse
                && self.fitq2.is_none()
                && (hd == 256 || hd == 512)
                && qkv.iter().all(|&(d, _)| d.rot_out == 128 && d.out_signs != 0);
            match pre_qkv.take() {
                Some(p) => self.chunk_linears(normed_ptr, &qkv, m, Some(p))?,
                None if q128_qkv.is_some() => {
                    let (kernels, counters) = self.fitq2.as_ref().ok_or("FITQ2 누락")?;
                    self.fitq2_linears(kernels, counters.as_raw(), normed_ptr, &qkv, m as u32, q128_qkv.take())?;
                }
                None if fuse_qkv_rht => self.run_linears_shared_opts(normed_ptr, &qkv, m, true, false)?,
                None => self.run_linears_shared_input(normed_ptr, &qkv, m)?,
            }
            // HD-P3-C2: 청크 IMMA 경로면 질의 norm·RoPE·A8 1-Pass(f32 질의 왕복 제거).
            let q_ready = m > VERIFY
                && self.q_norm_rope_a8(q_ptr, layer.attention.q_norm.ptr, cos_ptr, sin_ptr, positions_ptr,
                    m, hd, n_kv, rot_pairs)?;
            if !q_ready {
                if fuse_qkv_rht {
                    self.kernels.qk_norm_rope_rht128(
                        stream, q_ptr, layer.attention.q_proj.out_signs, layer.attention.q_norm.ptr,
                        cos_ptr, sin_ptr, positions_ptr, m, n_q, hd, rot_pairs, eps,
                    )?;
                } else {
                    self.kernels.qk_norm_rope(
                        stream,
                        q_ptr,
                        layer.attention.q_norm.ptr,
                        cos_ptr,
                        sin_ptr,
                        positions_ptr,
                        m,
                        n_q,
                        hd,
                        rot_pairs,
                        eps,
                    )?;
                }
            }
            if is_global {
                // Global `attention_k_eq_v`: raw Wk x를 그대로 캐시에 저장하고 어텐션 시 재구성.
                if fuse_qkv_rht {
                    self.kernels.kv_append_rawwk_rht128(
                        stream, k_ptr, layer.attention.k_proj.out_signs, slot_base, positions_ptr,
                        m, n_kv, hd, self.cfg.max_ctx, slot.cell.cell_bytes, slot.cell.meta_offset,
                    )?;
                } else {
                    self.kernels.kv_append_rawwk_i8(
                        stream,
                        k_ptr,
                        slot_base,
                        positions_ptr,
                        m,
                        n_kv,
                        hd,
                        self.cfg.max_ctx,
                        slot.cell.cell_bytes,
                        slot.cell.meta_offset,
                    )?;
                }
                if m > VERIFY {
                    self.tile_attention(q_ready, q_ptr, slot_base, layer.attention.k_norm.ptr, cos_ptr, sin_ptr,
                        positions_ptr, attn_ptr, m, hd, n_kv, slot, None, logits_rows > 0, gl)?;
                } else if sparse.on() {
                    self.sdec_global(gl, q_ptr, slot_base, layer.attention.k_norm.ptr, cos_ptr, sin_ptr,
                        attn_partial, attn_ptr, positions_ptr, m, slot, sparse == SdecMode::Mixed, true, false)?;
                } else if self.tiled_decode() {
                    sparse_dec::tiled_attention(&self.kernels, stream, q_ptr, slot_base, layer.attention.k_norm.ptr,
                        cos_ptr, sin_ptr, attn_partial, attn_ptr, positions_ptr, m, n_q, n_kv, hd, slot.capacity,
                        slot.cell.cell_bytes, slot.cell.meta_offset, eps)?;
                } else {
                    self.kernels.attn_global_rawwk_decode_i8(
                        stream,
                        q_ptr,
                        slot_base,
                        layer.attention.k_norm.ptr,
                        cos_ptr,
                        sin_ptr,
                        attn_partial,
                        attn_ptr,
                        positions_ptr,
                        m,
                        n_q,
                        n_kv,
                        slot.cell.cell_bytes,
                        slot.cell.meta_offset,
                        eps,
                    )?;
                }
                gl += 1;
            } else {
                // HD-PF-2000 + HD-SURG-1: K norm·RoPE + V unit norm + INT8 셀 기록 1-Pass(청크·디코드 공통, 비트 동일).
                let fuse = hd == 256 && std::env::var("HD_KV_FUSE").as_deref() != Ok("0");
                if !fuse {
                    self.kernels.qk_norm_rope(
                        stream,
                        k_ptr,
                        layer.attention.k_norm.ptr,
                        cos_ptr,
                        sin_ptr,
                        positions_ptr,
                        m,
                        n_kv,
                        hd,
                        rot_pairs,
                        eps,
                    )?;
                    self.kernels.v_unit_norm(stream, v_ptr, m, n_kv, hd, eps)?;
                }
                let (cell, vo, meta) = (
                    slot.cell.cell_bytes,
                    slot.cell.v_offset.ok_or_else(|| format!("layer {}: SWA 셀에 v_offset이 없다", layer.index))?,
                    slot.cell.meta_offset,
                );
                // HD-PF-2000: 물리 링은 window+63행이다. IMMA 청크는 새 키 m행을 링 밖 선형 임시 셀
                // (cell = tmp + (pos-start)*cell, 기존 append 식에 링 길이 i32::MAX)에 써서 팩하고, 끝나면
                // 링에는 마지막 min(m, 용량)행만 기록한다. 같은 양자화 커널이라 팩 값은 기존과 같다.
                let ring = if m > VERIFY { self.swa_ring_tmp(m, n_kv, cell) } else { None };
                if ring.is_none() && m + self.cfg.sliding_window - 1 > slot.capacity {
                    return Err(format!("layer {}: SWA 링 {}행에 청크 {m}행을 직접 쓸 수 없다", layer.index, slot.capacity));
                }
                let (dst, ring_len) = match ring {
                    Some(t) => (t - self.kv_pos as u64 * cell, i32::MAX as usize),
                    None => (slot_base, slot.capacity),
                };
                if fuse_qkv_rht {
                    let sg_v = layer.attention.v_proj.as_ref().map_or(0, |v| v.out_signs);
                    self.kernels.kv_swa_fused_rht128(
                        stream, k_ptr, v_ptr, layer.attention.k_proj.out_signs, sg_v,
                        layer.attention.k_norm.ptr, cos_ptr, sin_ptr, dst, positions_ptr,
                        m, n_kv, rot_pairs, ring_len, cell, vo, meta, eps,
                    )?;
                } else if fuse {
                    let (kn, mi, nki, rpi, rl) = (layer.attention.k_norm.ptr, m as i32, n_kv as i32, rot_pairs as i32,
                        ring_len as i32);
                    let (cb, vo64, mo) = (cell as i64, vo as i64, meta as i64);
                    unsafe {
                        self.kernels.launch(
                            "gemma4_kv_swa_fused_i8",
                            crate::gemma4_kernels::Gemma4LaunchPlan { grid: [(m * n_kv * 2).div_ceil(4) as u32, 1, 1], block: 128, smem: 0 },
                            stream,
                            &mut crate::qwen4_gpu_exec::kargs![k_ptr, v_ptr, kn, cos_ptr, sin_ptr, dst, positions_ptr, mi, nki, rpi, rl, cb, vo64, mo, eps],
                        )?;
                    }
                } else {
                    self.kernels.kv_append_swa_i8(stream, k_ptr, v_ptr, dst, positions_ptr, m, n_kv, hd, ring_len, cell, vo, meta)?;
                }
                if m > VERIFY {
                    self.tile_attention(q_ready, q_ptr, slot_base, layer.attention.k_norm.ptr, cos_ptr, sin_ptr,
                        positions_ptr, attn_ptr, m, hd, n_kv, slot, ring, logits_rows > 0, gl)?;
                    if let Some(t) = ring {
                        // 임시 셀의 마지막 min(m, 용량)행을 링(행 = 위치 % 용량)에 1~2구간 D2D 복사한다(같은 바이트).
                        let n = m.min(slot.capacity);
                        let p0 = self.kv_pos + m - n;
                        let r0 = p0 % slot.capacity;
                        let first = n.min(slot.capacity - r0);
                        let src = t + ((m - n) as u64) * cell;
                        for (dst_row, src_off, rows) in [(r0, 0, first), (0, first, n - first)] {
                            if rows > 0 {
                                self.drv.memcpy_dtod_async_at(slot_base + dst_row as u64 * cell, src + src_off as u64 * cell,
                                    rows * cell as usize, stream).map_err(|e| e.to_string())?;
                            }
                        }
                    }
                } else if self.tiled_decode() {
                    sparse_dec::tiled_attention(&self.kernels, stream, q_ptr, slot_base, layer.attention.k_norm.ptr,
                        cos_ptr, sin_ptr, attn_partial, attn_ptr, positions_ptr, m, n_q, n_kv, hd, slot.capacity,
                        slot.cell.cell_bytes, slot.cell.meta_offset, eps)?;
                } else {
                    self.kernels.attn_swa_decode_i8(
                        stream,
                        q_ptr,
                        slot_base,
                        attn_partial,
                        attn_ptr,
                        positions_ptr,
                        m,
                        n_q,
                        n_kv,
                        self.cfg.sliding_window,
                        slot.capacity,
                        slot.cell.cell_bytes,
                        slot.cell.v_offset.ok_or_else(|| {
                            format!("layer {}: SWA 셀에 v_offset이 없다", layer.index)
                        })?,
                        slot.cell.meta_offset,
                    )?;
                }
            }
            let fuse_o_rht = m <= VERIFY
                && self.dec_fuse
                && self.fitq2.is_none()
                && (h == 2816 || h == 3840)
                && layer.attention.o_proj.rot_out == 128
                && layer.attention.o_proj.out_signs != 0;
            if fuse_o_rht {
                self.run_linears_shared_opts(attn_ptr, &[(&layer.attention.o_proj, branch_ptr)], m, true, false)?;
            } else {
                self.run_linear(&layer.attention.o_proj, attn_ptr, branch_ptr, m)?;
            }
            // post_attention residual + pre_feedforward_layernorm(dense/MoE 공통) 융합.
            // FITQ2 디코드 Dense: gate/up 입력 A8(b128)까지 1-Pass(res_norm_q128, 비트 동일).
            let gu_sign = if dec_fq2_fuse && layer.moe.is_none() {
                fq2_group_sign(&[&layer.mlp.gate_proj, &layer.mlp.up_proj])
            } else {
                None
            };
            let mut gu_q128: Option<u64> = None;
            // HD-P3-C: 청크 Dense 1-Pass FFN이면 gate 입력 A8까지 이 커널이 낸다(normed f32 왕복·row_a8 제거).
            let ffn_pre = if m > VERIFY
                && layer.moe.is_none()
                && self.ffn_fusable(&layer.mlp).is_some()
                && self.a8_direct(&layer.mlp.gate_proj)
            {
                Some(self.residual_norm_a8(
                    branch_ptr,
                    layer.post_attention_layernorm.ptr,
                    x_ptr,
                    0,
                    layer.pre_feedforward_layernorm.ptr,
                    0,
                    &layer.mlp.gate_proj,
                    m,
                )?)
            } else if fuse_o_rht {
                self.kernels.res_norm_rht128(
                    stream, branch_ptr, layer.attention.o_proj.out_signs,
                    layer.post_attention_layernorm.ptr, x_ptr, 0, x_ptr,
                    layer.pre_feedforward_layernorm.ptr, normed_ptr, h, eps, m,
                )?;
                None
            } else if let Some(sg) = gu_sign.filter(|_| self.kernels.res_norm_q128_fits(h)) {
                let (q, sx) = self.a8_ptrs();
                self.kernels.res_norm_q128(
                    stream, branch_ptr, layer.post_attention_layernorm.ptr, x_ptr, 0, x_ptr,
                    layer.pre_feedforward_layernorm.ptr, sg, (q, sx, sx + (m * (h / 128) * 4) as u64), h, eps, m,
                )?;
                gu_q128 = Some(sg.0);
                None
            } else {
                self.kernels.residual_norm(
                    stream,
                    branch_ptr,
                    layer.post_attention_layernorm.ptr,
                    x_ptr,
                    0,
                    x_ptr,
                    layer.pre_feedforward_layernorm.ptr,
                    normed_ptr,
                    h,
                    eps, m,
                )?;
                None
            };

            // 3) FFN
            match &layer.moe {
                None => {
                    let inter = self.cfg.dense_inter;
                    let fuse_dn_rht = m <= VERIFY
                        && self.dec_fuse
                        && self.fitq2.is_none()
                        && (h == 2816 || h == 3840)
                        && layer.mlp.down_proj.rot_out == 128
                        && layer.mlp.down_proj.out_signs != 0;
                    // HD-P3-C: 청크는 gate/up → down 입력 A8까지 1-Pass(조건 밖이면 기존 경로).
                    if !(m > VERIFY && self.chunk_ffn(normed_ptr, &layer.mlp, gate_up_ptr, branch_ptr, m, ffn_pre)?) {
                        let gu_items = [
                            (&layer.mlp.gate_proj, gate_up_ptr),
                            (&layer.mlp.up_proj, gate_up_ptr + (m * inter * 4) as u64),
                        ];
                        // HD-SURG-2: 12B FITQ1 Dense MLP 4커널→1커널(rht_out(128)×2 + GeGLU + rht_in_q8(down, 1024)).
                        let fuse_rht128_1024 = m <= VERIFY
                            && self.dec_fuse
                            && self.a8
                            && self.fitq2.is_none()
                            && inter % 1024 == 0
                            && a8_k_supported(layer.mlp.down_proj.k)
                            && layer.mlp.gate_proj.rot_out == 128
                            && layer.mlp.up_proj.rot_out == 128
                            && layer.mlp.down_proj.rot_in == 1024
                            && (matches!(layer.mlp.down_proj.kind, Gemma4LinearKind::Packed(_))
                                || (layer.mlp.down_proj.kind == Gemma4LinearKind::Plain8 && layer.mlp.down_proj.data % 16 == 0));
                        let fuse_rht128 = !fuse_rht128_1024
                            && m <= VERIFY
                            && self.dec_fuse
                            && self.fitq2.is_none()
                            && inter % 128 == 0
                            && layer.mlp.gate_proj.rot_out == 128
                            && layer.mlp.up_proj.rot_out == 128;
                        if fuse_rht128_1024 {
                            self.run_linears_shared_opts(normed_ptr, &gu_items, m, true, false)?;
                            let (a8_q, a8_s) = self.a8_ptrs();
                            self.kernels.geglu_rht128_in1024_q8(
                                stream, gate_up_ptr, gate_up_ptr + (m * inter * 4) as u64,
                                layer.mlp.gate_proj.out_signs, layer.mlp.up_proj.out_signs,
                                layer.mlp.down_proj.sign_in, a8_q, a8_s, inter, m,
                            )?;
                            self.run_linears_shared_opts(ffn_act_ptr, &[(&layer.mlp.down_proj, branch_ptr)], m, fuse_dn_rht, true)?;
                        } else if fuse_rht128 {
                            self.run_linears_shared_opts(normed_ptr, &gu_items, m, true, false)?;
                            self.kernels.geglu_rht128(
                                stream, gate_up_ptr, gate_up_ptr + (m * inter * 4) as u64,
                                layer.mlp.gate_proj.out_signs, layer.mlp.up_proj.out_signs,
                                ffn_act_ptr, inter, m,
                            )?;
                            self.run_linears_shared_opts(ffn_act_ptr, &[(&layer.mlp.down_proj, branch_ptr)], m, fuse_dn_rht, false)?;
                        } else {
                            if gu_q128.is_some() {
                                let (kernels, counters) = self.fitq2.as_ref().ok_or("FITQ2 누락")?;
                                self.fitq2_linears(kernels, counters.as_raw(), normed_ptr, &gu_items, m as u32, gu_q128)?;
                            } else {
                                self.run_linears_shared_input(normed_ptr, &gu_items, m)?;
                            }
                            if dec_fq2_fuse && inter % 128 == 0 {
                                if let Some((sig, rot)) = fq2_group_sign(&[&layer.mlp.down_proj]) {
                                    let (q, sx) = self.a8_ptrs();
                                    let sum = sx + (m * (inter / 128) * 4) as u64;
                                    self.kernels.geglu_q128(
                                        stream, gate_up_ptr, gate_up_ptr + (m * inter * 4) as u64,
                                        sig, q, sx, sum, inter, rot, m,
                                    )?;
                                    let (kernels, counters) = self.fitq2.as_ref().ok_or("FITQ2 누락")?;
                                    self.fitq2_linears(kernels, counters.as_raw(), ffn_act_ptr, &[(&layer.mlp.down_proj, branch_ptr)], m as u32, Some(sig))?;
                                } else {
                                    self.kernels.geglu(stream, gate_up_ptr, gate_up_ptr + (m * inter * 4) as u64, ffn_act_ptr, m * inter)?;
                                    self.run_linear(&layer.mlp.down_proj, ffn_act_ptr, branch_ptr, m)?;
                                }
                            } else {
                                self.kernels
                                    .geglu(stream, gate_up_ptr, gate_up_ptr + (m * inter * 4) as u64, ffn_act_ptr, m * inter)?;
                                self.run_linears_shared_opts(ffn_act_ptr, &[(&layer.mlp.down_proj, branch_ptr)], m, fuse_dn_rht, false)?;
                            }
                        }
                    }
                    // HD-P3-C: 다음 층 qkv가 회전 입력을 공유하면 그 A8까지 낸다(마지막 층·MoE 제외).
                    let next_qkv = self.layers.get(li + 1).filter(|nl| {
                        let at = &nl.attention;
                        m > VERIFY
                            && self.chunk
                            && self.a8_direct(&at.q_proj)
                            && shares_rotated_input(&at.q_proj, &at.k_proj)
                            && at.v_proj.as_ref().is_none_or(|v| shares_rotated_input(&at.q_proj, v))
                    });
                    // FITQ2 디코드: 다음 층 q/k(/v)가 회전 입력을 공유하면 그 sign_in(마지막 층은 lm_head라 제외).
                    let qkv_sign = self.layers.get(li + 1).filter(|_| dec_fq2_fuse).and_then(|nl| {
                        let at = &nl.attention;
                        let mut g = vec![&at.q_proj, &at.k_proj];
                        g.extend(at.v_proj.as_ref());
                        fq2_group_sign(&g)
                    });
                    if let Some(nl) = next_qkv {
                        pre_qkv = Some(self.residual_norm_a8(
                            branch_ptr,
                            layer.post_feedforward_layernorm.ptr,
                            x_ptr,
                            layer.layer_scalar.ptr,
                            nl.input_layernorm.ptr,
                            0,
                            &nl.attention.q_proj,
                            m,
                        )?);
                    } else if fuse_dn_rht {
                        self.kernels.res_norm_rht128(
                            stream, branch_ptr, layer.mlp.down_proj.out_signs,
                            layer.post_feedforward_layernorm.ptr, x_ptr,
                            layer.layer_scalar.ptr, x_ptr, next_norm, normed_ptr, h, eps, m,
                        )?;
                    } else if let Some(sg) = qkv_sign.filter(|_| self.kernels.res_norm_q128_fits(h)) {
                        // FITQ2 디코드: 다음 층 q/k(/v) 입력 A8(b128)까지 1-Pass(비트 동일).
                        let (q, sx) = self.a8_ptrs();
                        self.kernels.res_norm_q128(
                            stream, branch_ptr, layer.post_feedforward_layernorm.ptr, x_ptr, layer.layer_scalar.ptr,
                            x_ptr, next_norm, sg, (q, sx, sx + (m * (h / 128) * 4) as u64), h, eps, m,
                        )?;
                        q128_qkv = Some(sg.0);
                    } else {
                        self.kernels.residual_norm(
                            stream,
                            branch_ptr,
                            layer.post_feedforward_layernorm.ptr,
                            x_ptr,
                            layer.layer_scalar.ptr,
                            x_ptr,
                            next_norm,
                            normed_ptr,
                            h,
                            eps, m,
                        )?;
                    }
                }
                Some(moe) => {
                    validate_exact_bf16(
                        &moe.post_feedforward_layernorm_1,
                        "post_feedforward_layernorm_1",
                    )?;
                    validate_exact_bf16(
                        &moe.pre_feedforward_layernorm_2,
                        "pre_feedforward_layernorm_2",
                    )?;
                    validate_exact_bf16(
                        &moe.post_feedforward_layernorm_2,
                        "post_feedforward_layernorm_2",
                    )?;
                    validate_exact_bf16(&moe.router.scale, "router.scale")?;
                    validate_exact_bf16(&moe.router.per_expert_scale, "per_expert_scale")?;

                    // Dense 분기: pre_feedforward_layernorm(post-attn residual에서 융합) -> MLP -> post_ffn_1 -> branch_tmp.
                    let dense_inter = self.cfg.dense_inter;
                    let gu_items = [
                        (&layer.mlp.gate_proj, gate_up_ptr),
                        (&layer.mlp.up_proj, gate_up_ptr + (m * dense_inter * 4) as u64),
                    ];
                    let fuse_moe_dn_rht = m <= VERIFY
                        && self.dec_fuse
                        && self.fitq2.is_none()
                        && h == 2816
                        && layer.mlp.down_proj.rot_out == 128
                        && layer.mlp.down_proj.out_signs != 0;
                    // HD-SURG-2: 26B Dense MLP 4커널→1커널(rht_out(64)×2 + GeGLU + rht_in_q8(down, 64)).
                    let fuse_rht64 = m <= VERIFY
                        && self.dec_fuse
                        && self.a8
                        && self.fitq2.is_none()
                        && dense_inter % 64 == 0
                        && a8_k_supported(layer.mlp.down_proj.k)
                        && layer.mlp.gate_proj.rot_out == 64
                        && layer.mlp.up_proj.rot_out == 64
                        && layer.mlp.down_proj.rot_in == 64
                        && (matches!(layer.mlp.down_proj.kind, Gemma4LinearKind::Packed(_))
                            || (layer.mlp.down_proj.kind == Gemma4LinearKind::Plain8 && layer.mlp.down_proj.data % 16 == 0));
                    if fuse_rht64 {
                        self.run_linears_shared_opts(normed_ptr, &gu_items, m, true, false)?;
                        let (a8_q, a8_s) = self.a8_ptrs();
                        self.kernels.geglu_rht64_q8(
                            stream, gate_up_ptr, gate_up_ptr + (m * dense_inter * 4) as u64,
                            layer.mlp.gate_proj.out_signs, layer.mlp.up_proj.out_signs,
                            layer.mlp.down_proj.sign_in, a8_q, a8_s, dense_inter, m,
                        )?;
                        self.run_linears_shared_opts(ffn_act_ptr, &[(&layer.mlp.down_proj, moe_tmp_ptr)], m, fuse_moe_dn_rht, true)?;
                    } else {
                        self.run_linears_shared_input(normed_ptr, &gu_items, m)?;
                        self.kernels.geglu(stream, gate_up_ptr, gate_up_ptr + (m * dense_inter * 4) as u64, ffn_act_ptr, m * dense_inter)?;
                        // 원시 Dense MLP 출력은 moe_tmp_h에 두고, post_ffn_1 결과를 branch_tmp에 보관.
                        self.run_linears_shared_opts(ffn_act_ptr, &[(&layer.mlp.down_proj, moe_tmp_ptr)], m, fuse_moe_dn_rht, false)?;
                    }
                    // HD-P3-B 융합(비트 동일): post_ffn_1(moe_tmp → branch) + router_prep(x → normed)
                    // + pre_feedforward_layernorm_2(x → moe_tmp, 전문가 입력).
                    if fuse_moe_dn_rht {
                        self.kernels.moe_pre_rht128_n11(
                            stream, moe_tmp_ptr, layer.mlp.down_proj.out_signs, x_ptr,
                            moe.post_feedforward_layernorm_1.ptr, moe.router.scale.ptr,
                            moe.pre_feedforward_layernorm_2.ptr, branch_ptr, normed_ptr, eps, m,
                        )?;
                    } else {
                        self.kernels.moe_pre(
                            stream,
                            moe_tmp_ptr,
                            x_ptr,
                            moe.post_feedforward_layernorm_1.ptr,
                            moe.router.scale.ptr,
                            moe.pre_feedforward_layernorm_2.ptr,
                            branch_ptr,
                            normed_ptr,
                            h,
                            eps, m,
                        )?;
                    }
                    // Extra guard: ExactBf16 router도 무회전이지만 plan 경유를 강제한다.
                    let router_plan = plan_linear_dispatch(&moe.router.proj)?;
                    if !router_plan.direct_out {
                        return Err(format!(
                            "layer {}: router.proj는 direct_out이어야 한다",
                            layer.index
                        ));
                    }
                    self.run_linear(&moe.router.proj, normed_ptr, router_ptr, m)?;
                    let top_k = self.cfg.top_k;
                    let num_experts = self.cfg.num_experts;
                    self.kernels.router_softmax_topk(
                        stream,
                        router_ptr,
                        moe.router.per_expert_scale.ptr,
                        topk_idx_ptr,
                        topk_w_ptr,
                        m,
                        num_experts,
                        top_k,
                    )?;
                    // 디바이스 topk_idx 직접 간접 인덱싱(D2H·동기화 0): 공유 입력 회전 1회 →
                    // 8전문가 gate_up GEMV 1런치 → 슬롯 후처리(rot_out·GeGLU·down rot_in) →
                    // 8전문가 down GEMV 1런치 → 슬롯 역회전·가중 합.
                    let d = self.moe_dispatch[li].ok_or_else(|| {
                        format!("layer {}: MoE 디스패치 테이블 없음", layer.index)
                    })?;
                    let (sb, sl) = match (&self.moe_slot_buf, self.moe_slots) {
                        (Some(b), Some(l)) => (b.as_raw(), l),
                        _ => return Err("MoE 슬롯 버퍼 없음".to_string()),
                    };
                    let (y_gu, xdn, y_dn) = (sb + sl.y_gu, sb + sl.xdn, sb + sl.y_dn);
                    // HD-P3-B2: gate_up/down 각각 A8 지원 시 회전+A8 융합 → dp4a GEMV, 후처리가 down A8도 생산.
                    let gu_a8 = self.a8 && d.gu_rot_in >= GEMMA4_A8_BLOCK && a8_k_supported(d.gu_k);
                    let dn_a8 = self.a8 && a8_k_supported(d.dn_k);
                    let (a8_q, a8_s) = self.a8_ptrs();
                    if m > VERIFY && top_k == 8 && d.gu_k % 128 == 0 && d.gu_n % 64 == 0 && d.dn_n % 64 == 0 {
                        self.grouped_moe(d, m, moe_tmp_ptr, topk_idx_ptr, y_gu, xdn, y_dn)?;
                    } else if self.fitq2.is_some() {
                        self.fitq2_moe(d, m, moe_tmp_ptr, topk_idx_ptr, y_gu, xdn, y_dn, None)?;
                    } else {
                        if m > 1 && !(gu_a8 && dn_a8) { return Err("MoE 배치에는 A8이 필요합니다".into()); }
                        // HD-P3-B3 / HD-M16: 검증 M>1은 고유 전문가 그룹 GEMV(AR과 같은 NW → (토큰, 슬롯)별 비트 동일).
                        let grp = self.moe_group_buf.as_ref().map(|b| b.as_raw())
                            .filter(|_| m > 1 && m * top_k <= 128 && matches!(d.gu_nw, 4 | 8 | 16) && matches!(d.dn_nw, 4 | 8 | 16));
                        if let Some(g) = grp {
                            self.kernels.moe_group(stream, topk_idx_ptr, m, top_k, g)?;
                        }
                        if gu_a8 {
                            self.kernels.rht_in_q8(
                                stream, moe_tmp_ptr, d.gu_sign_in, 0, a8_q, a8_s, m, d.gu_k, d.gu_rot_in,
                            )?;
                            let tb = (d.gu.streams, d.gu.s_row, d.gu.tier, d.gu.unit);
                            let grouped = match grp {
                                Some(g) => self.kernels.p8_moeg(stream, true, d.gu_nw, a8_q, a8_s, tb, g, y_gu,
                                    d.gu_n, d.gu_k, m, top_k)?,
                                None => false,
                            };
                            if !grouped {
                                self.kernels.p8_moe(
                                    stream, true, d.gu_nw, a8_q, a8_s, d.gu.streams, d.gu.s_row, d.gu.tier, d.gu.unit,
                                    topk_idx_ptr, y_gu, top_k, d.gu_n, d.gu_k, m,
                                )?;
                            }
                        } else {
                            self.qwen.rht_in(stream, moe_tmp_ptr, d.gu_sign_in, lin_rot_in_ptr, m, d.gu_k, d.gu_rot_in)?;
                            self.moe_gemv(
                                true, d.gu_nw, lin_rot_in_ptr, d.gu.streams, d.gu.s_row, d.gu.tier, d.gu.unit,
                                topk_idx_ptr, y_gu, top_k, d.gu_n, d.gu_k,
                            )?;
                        }
                        let (dq, ds) = if dn_a8 { (a8_q, a8_s) } else { (0, 0) };
                        self.kernels.moe_gu_post(
                            stream, y_gu, topk_idx_ptr, d.gu.out_signs, d.dn.sign_in, xdn, dq, ds, top_k,
                            self.cfg.moe_inter, d.gu_rot_out, d.dn_rot_in, m,
                        )?;
                        if dn_a8 {
                            let tb = (d.dn.streams, d.dn.s_row, d.dn.tier, d.dn.unit);
                            let grouped = match grp {
                                Some(g) => self.kernels.p8_moeg(stream, false, d.dn_nw, a8_q, a8_s, tb, g, y_dn,
                                    d.dn_n, d.dn_k, m, top_k)?,
                                None => false,
                            };
                            if !grouped {
                                self.kernels.p8_moe(
                                    stream, false, d.dn_nw, a8_q, a8_s, d.dn.streams, d.dn.s_row, d.dn.tier, d.dn.unit,
                                    topk_idx_ptr, y_dn, top_k, d.dn_n, d.dn_k, m,
                                )?;
                            }
                        } else {
                            self.moe_gemv(
                                false, d.dn_nw, xdn, d.dn.streams, d.dn.s_row, d.dn.tier, d.dn.unit, topk_idx_ptr, y_dn,
                                top_k, d.dn_n, d.dn_k,
                            )?;
                        }
                    }
                    self.kernels.moe_dn_reduce(
                        stream,
                        y_dn,
                        topk_idx_ptr,
                        d.dn.out_signs,
                        topk_w_ptr,
                        moe_branch_ptr,
                        h,
                        top_k, m,
                    )?;
                    // HD-P3-B 융합(비트 동일): post_ffn_2 → branch 합 → post_feedforward residual → 다음 norm.
                    self.kernels.moe_tail(
                        stream,
                        moe_branch_ptr,
                        moe.post_feedforward_layernorm_2.ptr,
                        branch_ptr,
                        layer.post_feedforward_layernorm.ptr,
                        layer.layer_scalar.ptr,
                        x_ptr,
                        next_norm,
                        normed_ptr,
                        h,
                        eps, m,
                    )?;
                }
            }
            if let Some((ids, r0)) = taps {
                // 행 r0..m만 [5][m-r0][H]로 복사한다(검증은 r0 = 0, 프리필은 드래프터 문맥 꼬리만).
                let rows = m - r0;
                for (index, _) in ids.iter().enumerate().filter(|(_, id)| **id == li) {
                    let dst = self.taps.as_ref().ok_or("탭 버퍼 없음")?.as_raw();
                    self.drv.memcpy_dtod_async_at(dst + (index*rows*h*4) as u64, x_ptr + (r0*h*4) as u64, rows*h*4, stream)
                        .map_err(|e| e.to_string())?;
                }
            }
        }

        if compute_logits {
            // final_norm은 마지막 층 끝 residual 커널이 융합 생성했다(층이 0개면 단독 실행).
            if self.layers.is_empty() {
                self.kernels.rmsnorm_direct(
                    stream,
                    x_ptr,
                    self.final_norm.ptr,
                    normed_ptr,
                    m,
                    h,
                    eps,
                )?;
            }
            self.run_linear(&self.lm_head, normed_ptr + ((m-logits_rows)*h*4) as u64, logits_ptr, logits_rows)?;
            if self.logit_softcap > 0.0 {
                self.kernels.logit_softcap(
                    stream,
                    logits_ptr,
                    self.cfg.vocab_size * logits_rows,
                    self.logit_softcap,
                )?;
            }
        }
        Ok(())
    }
    // <graph-body-end>

    /// 물리 SWA 링의 Prefix 재사용 여유(`ring_extra(rows) + 1`, `reusable_prefix_len`의 `ring_slack`).
    pub fn swa_ring_slack(&self) -> usize {
        ring_extra(self.scratch.rows) + 1
    }

    /// `tokens`를 `start_pos`부터 순서대로 처리하고 마지막 토큰의 로짓만 반환한다.
    /// 앞선 토큰은 `compute_logits=false`라 `lm_head`를 실행하지 않는다.
    pub fn prefill_tokens(
        &mut self,
        tokens: &[u32],
        start_pos: usize,
    ) -> Result<Vec<f32>, String> {
        let Some((last, prefix)) = tokens.split_last() else {
            return Err("prefill_tokens: 빈 토큰 시퀀스".to_string());
        };
        if self.chunk && tokens.len() > VERIFY {
            return self.chunk_prefill(tokens, start_pos);
        }
        for (i, &tok) in prefix.iter().enumerate() {
            let pos = start_pos
                .checked_add(i)
                .ok_or("prefill pos 오버플로")?;
            self.forward_token(tok, pos, false)?;
        }
        let last_pos = start_pos
            .checked_add(prefix.len())
            .ok_or("prefill 마지막 pos 오버플로")?;
        self.forward_token(*last, last_pos, true)?
            .ok_or_else(|| "prefill_tokens: 마지막 토큰 로짓 누락".to_string())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ops_ref::f32_to_f16_rne;
    use crate::qwen4_fitq_ref::FitqFileRef;
    use serde_json::{json, Map, Value};
    use std::path::PathBuf;
    use std::time::{SystemTime, UNIX_EPOCH};

    fn make_global_flags(num_layers: usize, globals: &[usize]) -> Vec<bool> {
        let mut flags = vec![false; num_layers];
        for &g in globals {
            flags[g] = true;
        }
        flags
    }

    fn config_31b() -> Gemma4GpuConfig {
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
            kv_is_int8: true,
        }
    }

    fn config_26b() -> Gemma4GpuConfig {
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
            kv_is_int8: true,
        }
    }

    fn config_12b() -> Gemma4GpuConfig {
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
            kv_is_int8: true,
        }
    }

    #[test]
    fn hd_pf2000_trimmed_aux_ring_and_sparse_defaults() {
        // 링: 검증(8행)은 window+7, 64행은 window+63, 대형 청크(4096행)는 window+511행.
        assert_eq!((ring_extra(8), ring_extra(64), ring_extra(4096)), (7, 63, 511));
        // 31B 청크 축소: 역회전 임시는 Global q(16384)폭, 입력 회전은 Global o(16384), ffn_act는 검증 8행만.
        let cfg = config_31b();
        let trim = AuxChunkTrim { lin_in_k: 16384, lin_out_n: 16384, ffn_act: false };
        let full = Gemma4AuxLayout::new_with_rows(&cfg, 3072).unwrap();
        let lay = Gemma4AuxLayout::new_trimmed(&cfg, 3072, Some(trim)).unwrap();
        lay.verify(&cfg).unwrap();
        assert_eq!(lay.lin_rot_out.bytes, 3072 * 16384 * 4);
        assert_eq!(lay.lin_rot_in.bytes, 3072 * 16384 * 4);
        assert_eq!(lay.ffn_act.bytes, (VERIFY * cfg.dense_inter * 4) as u64);
        // 행당 lin_rot_out 106,496 + lin_rot_in 20,480 + ffn_act 86,016 B(검증 VERIFY행 몫·정렬 여유 제외).
        assert!(full.total_bytes - lay.total_bytes >= 3072 * (106_496 + 20_480 + 86_016) - (VERIFY as u64) * 86_016 - 1024);
        // 검증 행 몫(최대 폭 × 8행)은 남긴다.
        let wide = Gemma4AuxLayout::new_trimmed(&cfg, 3072, Some(AuxChunkTrim { lin_out_n: 1, ..trim })).unwrap();
        assert_eq!(wide.lin_rot_out.bytes, (VERIFY * full.max_lin_n * 4) as u64);
        // 회귀 안전 기본값(V1): 싱크 4타일 + 선택 128타일(4096키) + 국소 1024 → 시작 5248,
        // 표본 512·꼬리 4096, 멀티-KV Global(31B nk=4)만 기본 희소(12B nk=1 · 26B nk=2는 정독).
        let pf = batch::PfAttnCfg::from_env(4);
        if std::env::vars().all(|(k, _)| !k.starts_with("HD_SPARSE") && k != "HD_EXACT_PREFILL" && k != "HD_PF_1PASS") {
            assert!(pf.one && pf.sparse && !pf.exact);
            assert_eq!((pf.sink_tiles, pf.topk_tiles, pf.local, pf.from), (4, 128, 1024, 5248));
            assert_eq!((pf.sample, pf.tail, pf.qblk), (512, 4096, 0));
            assert!(!batch::PfAttnCfg::from_env(1).sparse);
            assert!(!batch::PfAttnCfg::from_env(2).sparse);
        }
    }

    #[test]
    fn aux_layout_all_three_models_aligned_nonoverlap_and_no_vocab_rot_out() {
        for (name, cfg) in [
            ("26B-A4B", config_26b()),
            ("12B", config_12b()),
            ("31B", config_31b()),
        ] {
            let layout = Gemma4AuxLayout::new(&cfg).expect("aux layout");
            layout.verify(&cfg).expect("verify");
            assert_eq!(layout.rows, DECODE_MAX_ROWS, "{name}");
            assert_eq!(layout.total_bytes % DEVICE_ALIGN, 0, "{name}");
            assert!(layout.total_bytes >= layout.swa_cos.bytes * 2);

            let max_q_dim = cfg.n_heads * cfg.head_dim_swa.max(cfg.head_dim_global);
            let exp_k = cfg
                .hidden_size
                .max(max_q_dim)
                .max(cfg.dense_inter)
                .max(if cfg.is_moe { cfg.moe_inter } else { 0 });
            assert_eq!(layout.max_lin_k, exp_k, "{name}: max_lin_k");
            let exp_n = cfg
                .hidden_size
                .max(max_q_dim)
                .max(2 * cfg.dense_inter)
                .max(if cfg.is_moe { 2 * cfg.moe_inter } else { 0 })
                .max(if cfg.is_moe { cfg.num_experts } else { 0 });
            assert_eq!(layout.max_lin_n, exp_n, "{name}: max_lin_n");

            // `lm_head`(rot_out=1) 직기입 계약: vocab_size가 rot_out 폭에 포함되지 않는다.
            assert!(layout.max_lin_n < cfg.vocab_size, "{name}");
            assert_ne!(layout.lin_rot_out.bytes, 0, "{name}");
            assert_eq!(
                layout.lin_rot_out.bytes,
                aux_rows_bytes(layout.rows, layout.max_lin_n, "check").unwrap(),
                "{name}"
            );
            assert_eq!(
                layout.lin_rot_in.bytes,
                aux_rows_bytes(layout.rows, layout.max_lin_k, "check").unwrap(),
                "{name}"
            );

            // Split-KV 부분합: rows*n_q*S*512 f32 + rows*n_q*S*2 f32.
            let tasks = (layout.rows * cfg.n_heads * crate::gemma4_kernels::GEMMA4_ATTN_SPLITS) as u64;
            assert_eq!(layout.attn_partial_o.bytes, tasks * 512 * 4, "{name}");
            assert_eq!(layout.attn_partial_ml.bytes, tasks * 2 * 4, "{name}");

            if cfg.is_moe {
                assert!(layout.moe_branch.bytes > 0);
                assert!(layout.expert_act.bytes > 0);
                assert!(layout.moe_tmp_h.bytes > 0);
            } else {
                assert_eq!(layout.moe_branch.bytes, 0);
                assert_eq!(layout.expert_act.bytes, 0);
                assert_eq!(layout.moe_tmp_h.bytes, 0);
            }

            // 모든 비영역 256B 정렬·비겹침.
            let mut prev_end = 0u64;
            for (rname, r) in layout.regions() {
                assert_eq!(r.offset % DEVICE_ALIGN, 0, "{name}/{rname}");
                if r.bytes > 0 {
                    assert!(r.offset >= prev_end, "{name}/{rname} 겹침");
                    prev_end = r.offset + r.bytes;
                }
            }
            assert!(prev_end <= layout.total_bytes);

            // `verify`는 변조된 레이아웃을 거부한다.
            let mut bad = layout.clone();
            bad.branch_tmp.offset += DEVICE_ALIGN;
            assert!(bad.verify(&cfg).is_err(), "{name}: 변조 검증");
        }
    }

    #[test]
    fn lookup_embed_scaled_matches_cpu_int8row_formula_on_synthetic_file() {
        let dir = std::env::temp_dir().join(format!(
            "gemma4_embed_test_{}_{}",
            std::process::id(),
            SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("embed.bin");
        // rows=4, cols=6.
        let rows = 4usize;
        let cols = 6usize;
        let scales_f32 = [0.125f32, 0.25, 0.0625, -0.5];
        let mut scale_bytes = Vec::new();
        for s in scales_f32 {
            scale_bytes.extend_from_slice(&f32_to_f16_rne(s).to_le_bytes());
        }
        let mut u8_bytes = Vec::new();
        for r in 0..rows {
            for c in 0..cols {
                u8_bytes.push(((r * 37 + c * 53 + 11) % 256) as u8);
            }
        }
        let scale_abs = 64u64;
        let u8_abs = 256u64;
        let mut bytes = vec![0u8; u8_abs as usize + u8_bytes.len()];
        bytes[scale_abs as usize..scale_abs as usize + scale_bytes.len()]
            .copy_from_slice(&scale_bytes);
        bytes[u8_abs as usize..].copy_from_slice(&u8_bytes);
        std::fs::write(&path, &bytes).unwrap();

        let table = Gemma4EmbedTable {
            name: "embed".to_string(),
            rows,
            cols,
            scale_abs,
            u8_abs,
        };
        let mut file = File::open(&path).unwrap();
        let sqrt_h = (cols as f32).sqrt();
        for token in 0..rows {
            let mut got = vec![0f32; cols];
            lookup_embed_scaled(&mut file, &table, token as u32, sqrt_h, &mut got).unwrap();
            let scale = f16_to_f32(f32_to_f16_rne(scales_f32[token]));
            for c in 0..cols {
                let q = (u8_bytes[token * cols + c] as i32 - 128) as f32;
                let expected = (scale * q) * sqrt_h;
                assert!(
                    (got[c] - expected).abs() < 1e-5,
                    "token={token} c={c}: {} vs {}",
                    got[c],
                    expected
                );
            }
        }
        // 범위 밖 토큰 거부.
        let mut out = vec![0f32; cols];
        assert!(lookup_embed_scaled(&mut file, &table, rows as u32, sqrt_h, &mut out).is_err());
        let _ = std::fs::remove_dir_all(&dir);
    }

    fn desc(kind: Gemma4LinearKind, rot_in: usize, rot_out: usize) -> FitqMatDesc {
        FitqMatDesc {
            name: "t".to_string(),
            kind,
            n: 128,
            k: 256,
            data: 0x1000,
            s_row: 0x2000,
            out_signs: if rot_out > 1 { 0x3000 } else { 0 },
            sign_in: if rot_in > 1 { 0x4000 } else { 0 },
            unit: 0.5,
            rot_in,
            rot_out,
        }
    }

    #[test]
    fn linear_dispatch_plan_rotation_and_direct_write() {
        // ExactBf16: 회전 0회, 직접 출력.
        let p = plan_linear_dispatch(&desc(Gemma4LinearKind::ExactBf16, 1, 1)).unwrap();
        assert_eq!(p.kernel, LinearDispatchKernel::Bf16Gemv);
        assert!(!p.rotate_in && !p.rotate_out && p.direct_out);
        assert!(plan_linear_dispatch(&desc(Gemma4LinearKind::ExactBf16, 128, 1)).is_err());

        // plain8 무회전: 직접 출력.
        let p = plan_linear_dispatch(&desc(Gemma4LinearKind::Plain8, 1, 1)).unwrap();
        assert_eq!(p.kernel, LinearDispatchKernel::Plain8Gemv);
        assert!(!p.rotate_in && !p.rotate_out && p.direct_out);

        // plain8 rot_in만: lin_rot_in 경유, 출력은 직접.
        let p = plan_linear_dispatch(&desc(Gemma4LinearKind::Plain8, 128, 1)).unwrap();
        assert!(p.rotate_in && !p.rotate_out && p.direct_out);

        // plain8 rot_out만: lin_rot_out 경유 후 rht_out, 직기입 아님(lm_head rot_out=1 계약).
        let p = plan_linear_dispatch(&desc(Gemma4LinearKind::Plain8, 1, 128)).unwrap();
        assert!(!p.rotate_in && p.rotate_out && !p.direct_out);

        // packed rot_in+rot_out: 둘 다 경유.
        let p = plan_linear_dispatch(&desc(Gemma4LinearKind::Packed(FitqTier::T4), 128, 128))
            .unwrap();
        assert_eq!(p.kernel, LinearDispatchKernel::PackedGemv(FitqTier::T4));
        assert!(p.rotate_in && p.rotate_out && !p.direct_out);

        // rot_out=64(26B gate/up)는 허용, 비2의거듭제곱·비약수·8192 초과는 거부.
        let mut d = desc(Gemma4LinearKind::Plain8, 256, 64);
        assert!(plan_linear_dispatch(&d).unwrap().rotate_out);
        d.rot_out = 48;
        assert!(plan_linear_dispatch(&d).is_err());
        d.rot_out = 256; // n=128을 나누지 않음
        assert!(plan_linear_dispatch(&d).is_err());
        let mut d = desc(Gemma4LinearKind::Plain8, 16384, 1);
        d.k = 16384;
        assert!(plan_linear_dispatch(&d).is_err());

        // rot=0 / 부호 누락 거부.
        assert!(plan_linear_dispatch(&desc(Gemma4LinearKind::Plain8, 0, 1)).is_err());
        let mut d = desc(Gemma4LinearKind::Plain8, 128, 1);
        d.sign_in = 0;
        assert!(plan_linear_dispatch(&d).is_err());
        let mut d = desc(Gemma4LinearKind::Plain8, 1, 128);
        d.out_signs = 0;
        assert!(plan_linear_dispatch(&d).is_err());
    }

    // ───────────────────────── GPU 통합 대조용 합성 .fitq ─────────────────────────

    const TEXT_PREFIX: &str = "model.language_model.";
    const LAYER_PREFIX: &str = "model.language_model.layers.";
    const EMBED_NAME: &str = "model.language_model.embed_tokens.weight";
    const LM_HEAD_NAME: &str = "lm_head.weight";

    fn rng_next(state: &mut u64) -> u32 {
        // xorshift64* (테스트 전용).
        let mut x = *state;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        *state = x;
        (x.wrapping_mul(0x2545_f491_4f6c_dd1d) >> 32) as u32
    }

    fn rng_f32(state: &mut u64, scale: f32) -> f32 {
        let u = (rng_next(state) as f32) / (u32::MAX as f32);
        (u * 2.0 - 1.0) * scale
    }

    fn f32_to_bf16_rne_local(value: f32) -> u16 {
        let bits = value.to_bits();
        let exp = (bits >> 23) & 0xff;
        let mant = bits & 0x007f_ffff;
        if exp == 0xff && mant != 0 {
            let sign = ((bits >> 16) & 0x8000) as u16;
            return sign | 0x7fc0 | (((bits >> 16) & 0x003f) as u16);
        }
        let lsb = ((bits >> 16) & 1) as u32;
        let rounded = bits.wrapping_add(0x7fff + lsb);
        (rounded >> 16) as u16
    }

    fn push_part(
        parts: &mut Map<String, Value>,
        payload: &mut Vec<u8>,
        part: &str,
        bytes: &[u8],
    ) -> u64 {
        while payload.len() % 64 != 0 {
            payload.push(0);
        }
        let off = payload.len() as u64;
        payload.extend_from_slice(bytes);
        parts.insert(part.to_string(), json!([off, bytes.len()]));
        off
    }

    fn random_sign_bits(rng: &mut u64, n: usize) -> Vec<u8> {
        (0..n.div_ceil(32)).flat_map(|_| rng_next(rng).to_le_bytes()).collect()
    }

    fn add_signs(tensors: &mut Map<String, Value>, payload: &mut Vec<u8>, rng: &mut u64, name: &str, n: usize) {
        let mut parts = Map::new();
        push_part(&mut parts, payload, "bits", &random_sign_bits(rng, n));
        tensors.insert(name.to_string(), json!({ "kind": "signs", "n": n, "parts": parts }));
    }

    /// packed 선형(임의 타일 워드 — CPU 참조도 같은 비트를 디코드하므로 정답 비교에 충분).
    #[allow(clippy::too_many_arguments)]
    fn add_packed(
        tensors: &mut Map<String, Value>,
        payload: &mut Vec<u8>,
        rng: &mut u64,
        name: &str,
        n: usize,
        k: usize,
        tier: FitqTier,
        (rot_in, rot_out): (usize, usize),
        sign_in: &str,
    ) {
        let words = (n / 16) * (k / 16) * tier.words();
        let streams: Vec<u8> = (0..words).flat_map(|_| rng_next(rng).to_le_bytes()).collect();
        let mut scales = Vec::new();
        for _ in 0..n {
            let s = 0.004 + (rng_next(rng) % 17) as f32 * 0.0002;
            scales.extend_from_slice(&f32_to_f16_rne(s).to_le_bytes());
        }
        let mut parts = Map::new();
        push_part(&mut parts, payload, "streams", &streams);
        push_part(&mut parts, payload, "s_row", &scales);
        push_part(&mut parts, payload, "out_signs", &random_sign_bits(rng, n));
        tensors.insert(
            name.to_string(),
            json!({
                "kind": "packed",
                "code": tier.code(),
                "unit": 0.05,
                "shape": [n, k],
                "parts": parts,
                "rot_in": rot_in,
                "rot_out": rot_out,
                "sign_in": sign_in,
            }),
        );
    }

    fn add_plain8(
        tensors: &mut Map<String, Value>,
        payload: &mut Vec<u8>,
        rng: &mut u64,
        name: &str,
        n: usize,
        k: usize,
    ) {
        let mut u8s = vec![0u8; n * k];
        for v in &mut u8s {
            *v = (128.0 + rng_f32(rng, 12.0)) as i32 as u8;
        }
        let mut scales = Vec::new();
        for _ in 0..n {
            let s = 0.008 + (rng_next(rng) % 17) as f32 * 0.0005;
            scales.extend_from_slice(&f32_to_f16_rne(s).to_le_bytes());
        }
        let mut parts = Map::new();
        push_part(&mut parts, payload, "u8", &u8s);
        push_part(&mut parts, payload, "s_row", &scales);
        tensors.insert(
            name.to_string(),
            json!({
                "kind": "plain8",
                "shape": [n, k],
                "parts": parts,
                "rot_in": 1,
                "rot_out": 1,
            }),
        );
    }

    fn add_exact_bf16(
        tensors: &mut Map<String, Value>,
        payload: &mut Vec<u8>,
        rng: &mut u64,
        name: &str,
        shape: Vec<usize>,
        scale: f32,
        positive: bool,
    ) {
        let numel: usize = shape.iter().product();
        let mut bytes = Vec::with_capacity(numel * 2);
        for _ in 0..numel {
            let v = if positive {
                0.5 + (rng_f32(rng, 0.5).abs())
            } else {
                rng_f32(rng, scale)
            };
            bytes.extend_from_slice(&f32_to_bf16_rne_local(v).to_le_bytes());
        }
        let mut parts = Map::new();
        push_part(&mut parts, payload, "data", &bytes);
        tensors.insert(
            name.to_string(),
            json!({
                "kind": "exact",
                "dtype": "BF16",
                "shape": shape,
                "parts": parts,
            }),
        );
    }

    fn add_int8row_embed(
        tensors: &mut Map<String, Value>,
        payload: &mut Vec<u8>,
        rng: &mut u64,
        name: &str,
        rows: usize,
        cols: usize,
    ) {
        let mut u8s = vec![0u8; rows * cols];
        for v in &mut u8s {
            *v = (128.0 + rng_f32(rng, 24.0)) as i32 as u8;
        }
        let mut scales = Vec::new();
        for _ in 0..rows {
            let s = 0.01 + (rng_next(rng) % 11) as f32 * 0.001;
            scales.extend_from_slice(&f32_to_f16_rne(s).to_le_bytes());
        }
        let mut parts = Map::new();
        push_part(&mut parts, payload, "scale", &scales);
        push_part(&mut parts, payload, "u8", &u8s);
        tensors.insert(
            name.to_string(),
            json!({
                "kind": "int8row",
                "shape": [rows, cols],
                "parts": parts,
            }),
        );
    }

    fn synthetic_cfg(is_moe: bool) -> Gemma4GpuConfig {
        Gemma4GpuConfig {
            // MoE down rot_out=128(디바이스 합산 계약) → H는 128의 배수.
            hidden_size: if is_moe { 128 } else { 16 },
            num_layers: 2,
            layer_is_global: vec![false, true],
            head_dim_swa: 256,
            head_dim_global: 512,
            n_heads: 2,
            n_kv_swa: 1,
            n_kv_global: 1,
            attention_k_eq_v: true,
            sliding_window: 4,
            num_kv_shared_layers: 0,
            is_moe,
            num_experts: if is_moe { 8 } else { 0 },
            top_k: if is_moe { 2 } else { 0 },
            // HD-P3-B2: moe_inter 64 → down K가 A8 블록(64) 배수라 dp4a 경로(범용 gu_post + 별도 양자화)도 검증.
            moe_inter: if is_moe { 64 } else { 0 },
            dense_inter: 32,
            vocab_size: 32,
            max_ctx: 16,
            kv_is_int8: true,
        }
    }

    fn write_synthetic_fitq(path: &Path, cfg: &Gemma4GpuConfig, seed: u64) {
        let mut rng = seed;
        let mut tensors = Map::new();
        let mut payload = Vec::new();
        let h = cfg.hidden_size;
        let vocab = cfg.vocab_size;
        add_int8row_embed(
            &mut tensors,
            &mut payload,
            &mut rng,
            EMBED_NAME,
            vocab,
            h,
        );
        add_exact_bf16(
            &mut tensors,
            &mut payload,
            &mut rng,
            &format!("{TEXT_PREFIX}norm.weight"),
            vec![h],
            0.5,
            true,
        );
        add_plain8(
            &mut tensors,
            &mut payload,
            &mut rng,
            LM_HEAD_NAME,
            vocab,
            h,
        );
        for layer in 0..cfg.num_layers {
            let p = format!("{LAYER_PREFIX}{layer}.");
            let is_global = cfg.layer_is_global[layer];
            let hd = if is_global {
                cfg.head_dim_global
            } else {
                cfg.head_dim_swa
            };
            let kv_heads = if is_global {
                cfg.n_kv_global
            } else {
                cfg.n_kv_swa
            };
            let q_dim = cfg.n_heads * hd;
            let kv_dim = kv_heads * hd;
            for norm in [
                "input_layernorm.weight",
                "post_attention_layernorm.weight",
                "pre_feedforward_layernorm.weight",
                "post_feedforward_layernorm.weight",
            ] {
                add_exact_bf16(
                    &mut tensors,
                    &mut payload,
                    &mut rng,
                    &format!("{p}{norm}"),
                    vec![h],
                    0.5,
                    true,
                );
            }
            add_exact_bf16(
                &mut tensors,
                &mut payload,
                &mut rng,
                &format!("{p}layer_scalar"),
                vec![1],
                0.2,
                true,
            );
            add_plain8(
                &mut tensors,
                &mut payload,
                &mut rng,
                &format!("{p}self_attn.q_proj.weight"),
                q_dim,
                h,
            );
            add_plain8(
                &mut tensors,
                &mut payload,
                &mut rng,
                &format!("{p}self_attn.k_proj.weight"),
                kv_dim,
                h,
            );
            if !(is_global && cfg.attention_k_eq_v) {
                add_plain8(
                    &mut tensors,
                    &mut payload,
                    &mut rng,
                    &format!("{p}self_attn.v_proj.weight"),
                    kv_dim,
                    h,
                );
            }
            add_plain8(
                &mut tensors,
                &mut payload,
                &mut rng,
                &format!("{p}self_attn.o_proj.weight"),
                h,
                q_dim,
            );
            add_exact_bf16(
                &mut tensors,
                &mut payload,
                &mut rng,
                &format!("{p}self_attn.q_norm.weight"),
                vec![hd],
                0.5,
                true,
            );
            add_exact_bf16(
                &mut tensors,
                &mut payload,
                &mut rng,
                &format!("{p}self_attn.k_norm.weight"),
                vec![hd],
                0.5,
                true,
            );
            add_plain8(
                &mut tensors,
                &mut payload,
                &mut rng,
                &format!("{p}mlp.gate_proj.weight"),
                cfg.dense_inter,
                h,
            );
            add_plain8(
                &mut tensors,
                &mut payload,
                &mut rng,
                &format!("{p}mlp.up_proj.weight"),
                cfg.dense_inter,
                h,
            );
            add_plain8(
                &mut tensors,
                &mut payload,
                &mut rng,
                &format!("{p}mlp.down_proj.weight"),
                h,
                cfg.dense_inter,
            );
            if cfg.is_moe {
                for norm in [
                    "pre_feedforward_layernorm_2.weight",
                    "post_feedforward_layernorm_1.weight",
                    "post_feedforward_layernorm_2.weight",
                ] {
                    add_exact_bf16(
                        &mut tensors,
                        &mut payload,
                        &mut rng,
                        &format!("{p}{norm}"),
                        vec![h],
                        0.5,
                        true,
                    );
                }
                add_exact_bf16(
                    &mut tensors,
                    &mut payload,
                    &mut rng,
                    &format!("{p}router.proj.weight"),
                    vec![cfg.num_experts, h],
                    0.8,
                    false,
                );
                add_exact_bf16(
                    &mut tensors,
                    &mut payload,
                    &mut rng,
                    &format!("{p}router.scale"),
                    vec![h],
                    0.5,
                    true,
                );
                add_exact_bf16(
                    &mut tensors,
                    &mut payload,
                    &mut rng,
                    &format!("{p}router.per_expert_scale"),
                    vec![cfg.num_experts],
                    0.5,
                    true,
                );
                // 26B 실측 형식 축소판: packed 혼합 티어, gate_up 층 공유 sign_in(rot_in=H, rot_out=8),
                // down 전문가별 sign_in(rot_in=8)·rot_out=128.
                let gu_sign = format!("L{layer}.in.experts.gate_up");
                add_signs(&mut tensors, &mut payload, &mut rng, &gu_sign, h);
                let gu_tiers = [FitqTier::T3, FitqTier::T3p5, FitqTier::T4, FitqTier::T5];
                let dn_tiers = [FitqTier::T3p5, FitqTier::T4, FitqTier::T5, FitqTier::T6];
                for e in 0..cfg.num_experts {
                    add_packed(
                        &mut tensors,
                        &mut payload,
                        &mut rng,
                        &format!("{p}experts.{e}.gate_up"),
                        2 * cfg.moe_inter,
                        h,
                        gu_tiers[e % 4],
                        (h, 8),
                        &gu_sign,
                    );
                    let dn_sign = format!("L{layer}.in.experts.{e}.down");
                    add_signs(&mut tensors, &mut payload, &mut rng, &dn_sign, cfg.moe_inter);
                    add_packed(
                        &mut tensors,
                        &mut payload,
                        &mut rng,
                        &format!("{p}experts.{e}.down"),
                        h,
                        cfg.moe_inter,
                        dn_tiers[e % 4],
                        (8, 128),
                        &dn_sign,
                    );
                }
            }
        }
        let header_json = json!({
            "format": "FITQ",
            "version": 1,
            "meta": {
                "snapshot": "1.0",
                "weights_sha256": "0".repeat(64),
                "model": { "model_type": "gemma4" }
            },
            "tensors": Value::Object(tensors),
        })
        .to_string();
        let mut header = header_json.into_bytes();
        while (16 + header.len()) % 64 != 0 {
            header.push(b' ');
        }
        let mut bytes = Vec::with_capacity(16 + header.len() + payload.len());
        bytes.extend_from_slice(b"FITQ");
        bytes.extend_from_slice(&1u32.to_le_bytes());
        bytes.extend_from_slice(&(header.len() as u64).to_le_bytes());
        bytes.extend_from_slice(&header);
        bytes.extend_from_slice(&payload);
        std::fs::write(path, bytes).expect("합성 FITQ 쓰기");
    }

    // ───────────────────── CPU 참조(INT8 KV 양자화 포함) ─────────────────────

    struct RefLayer {
        is_global: bool,
        norm_attn: Vec<f32>,
        norm_post_attn: Vec<f32>,
        norm_ff: Vec<f32>,
        norm_post_ff: Vec<f32>,
        layer_scalar: f32,
        q_proj: (Vec<f32>, usize, usize),
        k_proj: (Vec<f32>, usize, usize),
        v_proj: Option<(Vec<f32>, usize, usize)>,
        o_proj: (Vec<f32>, usize, usize),
        q_norm: Vec<f32>,
        k_norm: Vec<f32>,
        gate_proj: (Vec<f32>, usize, usize),
        up_proj: (Vec<f32>, usize, usize),
        down_proj: (Vec<f32>, usize, usize),
        moe: Option<RefMoe>,
    }

    struct RefMoe {
        norm_ff2: Vec<f32>,
        norm_post_ff1: Vec<f32>,
        norm_post_ff2: Vec<f32>,
        router_proj: (Vec<f32>, usize, usize),
        router_scale: Vec<f32>,
        per_expert_scale: Vec<f32>,
        experts_gate_up: Vec<(Vec<f32>, usize, usize)>,
        experts_down: Vec<(Vec<f32>, usize, usize)>,
    }

    struct RefModel {
        cfg: Gemma4GpuConfig,
        embed: Vec<f32>,
        final_norm: Vec<f32>,
        lm_head: (Vec<f32>, usize, usize),
        layers: Vec<RefLayer>,
        // 층별 KV: SWA는 (K,V) 토큰별, Global은 raw z 토큰별.
        swa_kv: Vec<Vec<Option<(Vec<f32>, Vec<f32>)>>>,
        global_z: Vec<Vec<Vec<f32>>>,
    }

    fn load_ref_model(cfg: &Gemma4GpuConfig, path: &Path) -> RefModel {
        let fq = FitqFileRef::open(path).unwrap();
        let get = |name: &str| -> (Vec<f32>, usize, usize) {
            let (shape, w) = fq.decode_tensor_weight(name).unwrap();
            assert_eq!(shape.len(), 2, "{name}");
            (w, shape[0], shape[1])
        };
        let get_vec = |name: &str| -> Vec<f32> { fq.decode_tensor_weight(name).unwrap().1 };
        let (embed, _, _) = get(EMBED_NAME);
        let final_norm = get_vec(&format!("{TEXT_PREFIX}norm.weight"));
        let lm_head = get(LM_HEAD_NAME);
        let mut layers = Vec::new();
        for l in 0..cfg.num_layers {
            let p = format!("{LAYER_PREFIX}{l}.");
            let get_opt = |name: &str| -> Option<(Vec<f32>, usize, usize)> {
                fq.decode_tensor_weight(name)
                    .ok()
                    .map(|(shape, w)| (w, shape[0], shape[1]))
            };
            let moe = if cfg.is_moe {
                let mut experts_gate_up = Vec::new();
                let mut experts_down = Vec::new();
                for e in 0..cfg.num_experts {
                    experts_gate_up.push(get(&format!("{p}experts.{e}.gate_up")));
                    experts_down.push(get(&format!("{p}experts.{e}.down")));
                }
                Some(RefMoe {
                    norm_ff2: get_vec(&format!("{p}pre_feedforward_layernorm_2.weight")),
                    norm_post_ff1: get_vec(&format!("{p}post_feedforward_layernorm_1.weight")),
                    norm_post_ff2: get_vec(&format!("{p}post_feedforward_layernorm_2.weight")),
                    router_proj: get(&format!("{p}router.proj.weight")),
                    router_scale: get_vec(&format!("{p}router.scale")),
                    per_expert_scale: get_vec(&format!("{p}router.per_expert_scale")),
                    experts_gate_up,
                    experts_down,
                })
            } else {
                None
            };
            layers.push(RefLayer {
                is_global: cfg.layer_is_global[l],
                norm_attn: get_vec(&format!("{p}input_layernorm.weight")),
                norm_post_attn: get_vec(&format!("{p}post_attention_layernorm.weight")),
                norm_ff: get_vec(&format!("{p}pre_feedforward_layernorm.weight")),
                norm_post_ff: get_vec(&format!("{p}post_feedforward_layernorm.weight")),
                layer_scalar: get_vec(&format!("{p}layer_scalar"))[0],
                q_proj: get(&format!("{p}self_attn.q_proj.weight")),
                k_proj: get(&format!("{p}self_attn.k_proj.weight")),
                v_proj: get_opt(&format!("{p}self_attn.v_proj.weight")),
                o_proj: get(&format!("{p}self_attn.o_proj.weight")),
                q_norm: get_vec(&format!("{p}self_attn.q_norm.weight")),
                k_norm: get_vec(&format!("{p}self_attn.k_norm.weight")),
                gate_proj: get(&format!("{p}mlp.gate_proj.weight")),
                up_proj: get(&format!("{p}mlp.up_proj.weight")),
                down_proj: get(&format!("{p}mlp.down_proj.weight")),
                moe,
            });
        }
        let swa_kv = (0..cfg.num_layers)
            .map(|l| if cfg.layer_is_global[l] { Vec::new() } else { vec![None; cfg.max_ctx] })
            .collect();
        let global_z = (0..cfg.num_layers)
            .map(|l| if cfg.layer_is_global[l] { vec![Vec::new(); cfg.max_ctx] } else { Vec::new() })
            .collect();
        RefModel {
            cfg: cfg.clone(),
            embed,
            final_norm,
            lm_head,
            layers,
            swa_kv,
            global_z,
        }
    }

    fn matvec(w: &[f32], n: usize, k: usize, x: &[f32]) -> Vec<f32> {
        let mut y = vec![0f32; n];
        for r in 0..n {
            let mut acc = 0f32;
            for c in 0..k {
                acc += w[r * k + c] * x[c];
            }
            y[r] = acc;
        }
        y
    }

    fn rmsnorm_direct(x: &[f32], w: &[f32], eps: f32) -> Vec<f32> {
        let mean = x.iter().map(|v| v * v).sum::<f32>() / x.len() as f32;
        let inv = (mean + eps).powf(-0.5);
        x.iter().zip(w).map(|(&v, &wv)| (v * inv) * wv).collect()
    }

    fn rmsnorm_unit(x: &[f32], eps: f32) -> Vec<f32> {
        let mean = x.iter().map(|v| v * v).sum::<f32>() / x.len() as f32;
        let inv = (mean + eps).powf(-0.5);
        x.iter().map(|&v| v * inv).collect()
    }

    fn gelu_tanh(x: f32) -> f32 {
        const SQRT_2_OVER_PI: f32 = 0.797_884_6;
        0.5 * x * (1.0 + (SQRT_2_OVER_PI * (x + 0.044_715 * x * x * x)).tanh())
    }

    fn rope_swa(x: &mut [f32], pos: usize, hd: usize) {
        let half = hd / 2;
        for i in 0..half {
            let exp = (2 * i) as f32 / hd as f32;
            let inv_freq = 1.0 / 10_000f32.powf(exp);
            let (s, c) = (pos as f32 * inv_freq).sin_cos();
            let x1 = x[i];
            let x2 = x[i + half];
            x[i] = x1 * c - x2 * s;
            x[i + half] = x2 * c + x1 * s;
        }
    }

    fn rope_global(x: &mut [f32], pos: usize, hd: usize) {
        let half = hd / 2;
        let pairs = global_prope_rotated_pairs(hd, GEMMA4_GLOBAL_PRO_PARTIAL);
        for i in 0..pairs {
            let exp = (2 * i) as f32 / hd as f32;
            let inv_freq = 1.0 / 1_000_000f32.powf(exp);
            let (s, c) = (pos as f32 * inv_freq).sin_cos();
            let x1 = x[i];
            let x2 = x[i + half];
            x[i] = x1 * c - x2 * s;
            x[i + half] = x2 * c + x1 * s;
        }
    }

    fn round_ties_even(v: f32) -> f32 {
        let f = v.floor();
        let d = v - f;
        if d < 0.5 {
            f
        } else if d > 0.5 {
            f + 1.0
        } else if (f as i64) % 2 == 0 {
            f
        } else {
            f + 1.0
        }
    }

    /// GPU `kv_append_*` INT8 양자화와 동일한 128원소 블록 FP16 스케일 양자화.
    fn quant_i8_dequant(x: &[f32]) -> Vec<f32> {
        let mut out = x.to_vec();
        for block in out.chunks_mut(128) {
            let mut amax = 0f32;
            for v in block.iter() {
                amax = amax.max(v.abs());
            }
            let scale_f32 = amax.max(1e-8f32) / 127.0f32;
            let scale_h = f16_to_f32(f32_to_f16_rne(scale_f32));
            for v in block.iter_mut() {
                let mut q = round_ties_even(*v / scale_f32);
                q = q.clamp(-127.0, 127.0);
                *v = q * scale_h;
            }
        }
        out
    }

    fn softmax_attend(q: &[f32], keys: &[Vec<f32>], vals: &[Vec<f32>], n_q: usize, n_kv: usize, hd: usize) -> Vec<f32> {
        let group = n_q / n_kv;
        let mut out = vec![0f32; n_q * hd];
        for qh in 0..n_q {
            let kvh = qh / group;
            let qh_slice = &q[qh * hd..(qh + 1) * hd];
            let mut scores = Vec::with_capacity(keys.len());
            for k in keys {
                let kh = &k[kvh * hd..(kvh + 1) * hd];
                let mut dot = 0f32;
                for d in 0..hd {
                    dot += qh_slice[d] * kh[d];
                }
                scores.push(dot);
            }
            let max = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let mut denom = 0f32;
            for s in &mut scores {
                *s = (*s - max).exp();
                denom += *s;
            }
            for (t, &s) in scores.iter().enumerate() {
                let w = s / denom;
                let vh = &vals[t][kvh * hd..(kvh + 1) * hd];
                for d in 0..hd {
                    out[qh * hd + d] += w * vh[d];
                }
            }
        }
        out
    }

    impl RefModel {
        fn forward_token(&mut self, token: u32, pos: usize, eps: f32) -> Vec<f32> {
            let cfg = self.cfg.clone();
            let h = cfg.hidden_size;
            let scale = (h as f32).sqrt();
            let mut x: Vec<f32> = self.embed[token as usize * h..(token as usize + 1) * h]
                .iter()
                .map(|v| v * scale)
                .collect();
            for l in 0..cfg.num_layers {
                let layer = &self.layers[l];
                let is_global = layer.is_global;
                let hd = if is_global { cfg.head_dim_global } else { cfg.head_dim_swa };
                let n_q = cfg.n_heads;
                let n_kv = if is_global { cfg.n_kv_global } else { cfg.n_kv_swa };
                let kv_dim = n_kv * hd;

                let normed = rmsnorm_direct(&x, &layer.norm_attn, eps);
                let mut q = matvec(&layer.q_proj.0, layer.q_proj.1, layer.q_proj.2, &normed);
                for head in 0..n_q {
                    let hs = &mut q[head * hd..(head + 1) * hd];
                    let m = rmsnorm_direct(hs, &layer.q_norm, eps);
                    hs.copy_from_slice(&m);
                    if is_global {
                        rope_global(hs, pos, hd);
                    } else {
                        rope_swa(hs, pos, hd);
                    }
                }
                let raw_k = matvec(&layer.k_proj.0, layer.k_proj.1, layer.k_proj.2, &normed);
                let attn_out = if is_global {
                    let qz = quant_i8_dequant(&raw_k);
                    self.global_z[l][pos] = qz.clone();
                    let mut keys = Vec::new();
                    let mut vals = Vec::new();
                    for t in 0..=pos {
                        let z = &self.global_z[l][t];
                        let inv = (z.iter().map(|v| v * v).sum::<f32>() / hd as f32 + eps)
                            .powf(-0.5);
                        let mut kvec = vec![0f32; kv_dim];
                        let mut vvec = vec![0f32; kv_dim];
                        for hh in 0..n_kv {
                            for d in 0..hd {
                                let idx = hh * hd + d;
                                let zv = z[idx] * inv;
                                vvec[idx] = zv;
                                kvec[idx] = zv * layer.k_norm[d];
                            }
                            let ks = &mut kvec[hh * hd..(hh + 1) * hd];
                            rope_global(ks, t, hd);
                        }
                        keys.push(kvec);
                        vals.push(vvec);
                    }
                    softmax_attend(&q, &keys, &vals, n_q, n_kv, hd)
                } else {
                    let mut kvec = raw_k;
                    for head in 0..n_kv {
                        let hs = &mut kvec[head * hd..(head + 1) * hd];
                        let m = rmsnorm_direct(hs, &layer.k_norm, eps);
                        hs.copy_from_slice(&m);
                        rope_swa(hs, pos, hd);
                    }
                    let vp = layer.v_proj.as_ref().expect("SWA v_proj");
                    let raw_v = matvec(&vp.0, vp.1, vp.2, &normed);
                    let mut vvec = vec![0f32; kv_dim];
                    for head in 0..n_kv {
                        let unit = rmsnorm_unit(&raw_v[head * hd..(head + 1) * hd], eps);
                        vvec[head * hd..(head + 1) * hd].copy_from_slice(&unit);
                    }
                    let kq = quant_i8_dequant(&kvec);
                    let vq = quant_i8_dequant(&vvec);
                    self.swa_kv[l][pos] = Some((kq.clone(), vq.clone()));
                    let start = pos.saturating_sub(cfg.sliding_window - 1);
                    let mut keys = Vec::new();
                    let mut vals = Vec::new();
                    for t in start..=pos {
                        let (kt, vt) = self.swa_kv[l][t].as_ref().unwrap();
                        keys.push(kt.clone());
                        vals.push(vt.clone());
                    }
                    softmax_attend(&q, &keys, &vals, n_q, n_kv, hd)
                };
                let o = matvec(&layer.o_proj.0, layer.o_proj.1, layer.o_proj.2, &attn_out);
                let attn_norm = rmsnorm_direct(&o, &layer.norm_post_attn, eps);
                for i in 0..h {
                    x[i] += attn_norm[i];
                }

                let ff_in = rmsnorm_direct(&x, &layer.norm_ff, eps);
                let gate = matvec(&layer.gate_proj.0, layer.gate_proj.1, layer.gate_proj.2, &ff_in);
                let up = matvec(&layer.up_proj.0, layer.up_proj.1, layer.up_proj.2, &ff_in);
                let act: Vec<f32> = gate
                    .iter()
                    .zip(up.iter())
                    .map(|(&g, &u)| gelu_tanh(g) * u)
                    .collect();
                let dense_mlp = matvec(&layer.down_proj.0, layer.down_proj.1, layer.down_proj.2, &act);

                if let Some(moe) = &layer.moe {
                    let dense_branch = if cfg.is_moe {
                        rmsnorm_direct(&dense_mlp, &moe.norm_post_ff1, eps)
                    } else {
                        Vec::new()
                    };
                    // 라우터: 정규화 전 raw hidden(x)에 적용.
                    let root_size = (h as f64).powf(-0.5) as f32;
                    let unit = rmsnorm_unit(&x, eps);
                    let scaled: Vec<f32> = unit
                        .iter()
                        .zip(moe.router_scale.iter())
                        .map(|(&v, &s)| v * s * root_size)
                        .collect();
                    let scores = matvec(
                        &moe.router_proj.0,
                        moe.router_proj.1,
                        moe.router_proj.2,
                        &scaled,
                    );
                    let max = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                    let mut probs: Vec<f32> = scores.iter().map(|&s| (s - max).exp()).collect();
                    let sum: f32 = probs.iter().sum();
                    for p in &mut probs {
                        *p /= sum;
                    }
                    let mut order: Vec<usize> = (0..cfg.num_experts).collect();
                    order.sort_by(|&a, &b| {
                        probs[b]
                            .partial_cmp(&probs[a])
                            .unwrap_or(std::cmp::Ordering::Equal)
                            .then_with(|| a.cmp(&b))
                    });
                    let top_idx = &order[..cfg.top_k];
                    let top_sum: f32 = top_idx.iter().map(|&i| probs[i]).sum();
                    let top_w: Vec<f32> = top_idx
                        .iter()
                        .map(|&i| (probs[i] / top_sum) * moe.per_expert_scale[i])
                        .collect();
                    let moe_in = rmsnorm_direct(&x, &moe.norm_ff2, eps);
                    let mut moe_out = vec![0f32; h];
                    for (&ei, &w) in top_idx.iter().zip(top_w.iter()) {
                        let gu = matvec(
                            &moe.experts_gate_up[ei].0,
                            moe.experts_gate_up[ei].1,
                            moe.experts_gate_up[ei].2,
                            &moe_in,
                        );
                        let inter = cfg.moe_inter;
                        let act: Vec<f32> = (0..inter)
                            .map(|i| gelu_tanh(gu[i]) * gu[inter + i])
                            .collect();
                        let down = matvec(
                            &moe.experts_down[ei].0,
                            moe.experts_down[ei].1,
                            moe.experts_down[ei].2,
                            &act,
                        );
                        for i in 0..h {
                            moe_out[i] += w * down[i];
                        }
                    }
                    let moe_branch = rmsnorm_direct(&moe_out, &moe.norm_post_ff2, eps);
                    let combined: Vec<f32> = dense_branch
                        .iter()
                        .zip(moe_branch.iter())
                        .map(|(&a, &b)| a + b)
                        .collect();
                    let post = rmsnorm_direct(&combined, &layer.norm_post_ff, eps);
                    for i in 0..h {
                        x[i] = (x[i] + post[i]) * layer.layer_scalar;
                    }
                } else {
                    let post = rmsnorm_direct(&dense_mlp, &layer.norm_post_ff, eps);
                    for i in 0..h {
                        x[i] = (x[i] + post[i]) * layer.layer_scalar;
                    }
                }
            }
            let normed = rmsnorm_direct(&x, &self.final_norm, eps);
            let mut logits = matvec(&self.lm_head.0, self.lm_head.1, self.lm_head.2, &normed);
            for v in &mut logits {
                *v = 30.0 * (*v / 30.0).tanh();
            }
            logits
        }
    }

    fn cosine(a: &[f32], b: &[f32]) -> f32 {
        let mut dot = 0f32;
        let mut na = 0f32;
        let mut nb = 0f32;
        for i in 0..a.len().min(b.len()) {
            dot += a[i] * b[i];
            na += a[i] * a[i];
            nb += b[i] * b[i];
        }
        dot / (na.sqrt() * nb.sqrt())
    }

    fn run_gpu_vs_cpu(is_moe: bool, tag: &str) {
        let cfg = synthetic_cfg(is_moe);
        let path: PathBuf = std::env::temp_dir().join(format!(
            "gemma4_gpu_exec_{}_{}_{}.fitq",
            std::process::id(),
            SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap()
                .as_nanos(),
            tag
        ));
        write_synthetic_fitq(&path, &cfg, 0x1234_5678_9abc_def1 ^ (is_moe as u64));
        let mut ref_model = load_ref_model(&cfg, &path);

        let driver = CudaDriver::load().expect("CUDA 드라이버 열기");
        driver.init().expect("CUDA 초기화");
        let ctx = driver.primary_ctx_retain(0).expect("GPU 컨텍스트");
        driver.ctx_set_current(ctx).expect("컨텍스트 바인딩");
        let eps = 1e-6f32;
        let weights = Gemma4GpuWeights::load_from_fitq(&driver, &path, &cfg).expect("가중치 적재");
        let mut exec = Gemma4GpuExec::new(&driver, cfg.clone(), &weights, eps, 30.0)
            .expect("Gemma4GpuExec::new");
        let tokens = [1u32, 2, 3, 4];
        for (pos, &tok) in tokens.iter().enumerate() {
            let gpu_logits = exec
                .forward_token(tok, pos, pos == tokens.len() - 1)
                .expect("forward_token")
                .unwrap_or_default();
            let cpu_logits = ref_model.forward_token(tok, pos, eps);
            if pos == tokens.len() - 1 {
                let cos = cosine(&gpu_logits, &cpu_logits);
                eprintln!("{tag}: pos {pos} 로짓 cos={cos:.6}");
                assert!(
                    cos > 0.999,
                    "{tag}: 로짓 코사인 유사도 {cos} <= 0.999"
                );
            }
        }
        let prefill = exec.prefill_tokens(&[5, 6, 7], 0).expect("prefill_tokens");
        exec.reset_kv();
        let mut last_ref = Vec::new();
        for (pos, &tok) in [5u32, 6, 7].iter().enumerate() {
            last_ref = ref_model.forward_token(tok, pos, eps);
        }
        let cos = cosine(&prefill, &last_ref);
        eprintln!("{tag}: prefill 로짓 cos={cos:.6}");
        assert!(cos > 0.999, "{tag}: prefill 코사인 유사도 {cos} <= 0.999");
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn dp4a_env_parsing_and_a8_buf() {
        assert!(parse_dp4a_env(None).unwrap());
        assert!(!parse_dp4a_env(Some("0")).unwrap());
        assert!(parse_dp4a_env(Some("x")).unwrap_err().contains(HD_DP4A_GEMV_ENV));
        let cfg = config_26b();
        let (q, sb) = a8_buf_bytes(&cfg, 2816).unwrap();
        assert!(q >= (cfg.top_k * cfg.moe_inter) as u64 && q % DEVICE_ALIGN == 0);
        assert!(sb >= (cfg.top_k * cfg.moe_inter / 64 * 8) as u64);
    }

    #[test]
    fn pk_async_env_parsing() {
        assert!(parse_pk_async_env(None).unwrap());
        assert!(parse_pk_async_env(Some("1")).unwrap());
        assert!(!parse_pk_async_env(Some("off")).unwrap());
        let e = parse_pk_async_env(Some("x")).unwrap_err();
        assert!(e.contains(HD_PK_ASYNC_ENV), "{e}");
    }

    #[test]
    fn hd_p3b3_group_splits_match_shared_rule() {
        let p = |n: u32, k: u32| (crate::fitq2_weights::Fitq2ProjBinding {
            streams: 0, s_row: 0, out_signs: 0, sign_in: 0, n, k, code_id: 10, unit: 1.0, centre_s8: 0.0,
            rot_in: 128, rot_out: 128, a8_block_size: 128,
        }, 0u64);
        // 31B qkv(SWA 64+32+32 = 128타일)·gate/up(336타일)은 S=1, 작은 묶음은 목표 CTA/타일(최대 nb/2, 16).
        assert_eq!(fitq2_group_splits(&[p(8192, 5376), p(4096, 5376), p(4096, 5376)], 126), 1);
        assert_eq!(fitq2_group_splits(&[p(21504, 5376), p(21504, 5376)], 126), 1);
        assert_eq!(fitq2_group_splits(&[p(2048, 5376), p(512, 5376)], 126), 7);
        assert_eq!(fitq2_group_splits(&[p(1024, 512), p(1024, 512)], 126), 2);
        assert!(parse_g4q_env(None).unwrap() && !parse_g4q_env(Some("0")).unwrap());
        assert!(parse_g4q_env(Some("x")).unwrap_err().contains(HD_G4Q_ENV));
    }

    #[test]
    fn cuda_graph_env_parsing() {
        assert_eq!(parse_cuda_graph_env(None), Ok(true));
        assert_eq!(parse_cuda_graph_env(Some("  ")), Ok(true));
        for v in ["1", "on", "TRUE", " true "] {
            assert_eq!(parse_cuda_graph_env(Some(v)), Ok(true), "{v:?}");
        }
        for v in ["0", "off", "False", " 0"] {
            assert_eq!(parse_cuda_graph_env(Some(v)), Ok(false), "{v:?}");
        }
        assert!(parse_cuda_graph_env(Some("2")).is_err());
        assert!(parse_cuda_graph_env(Some("yes")).is_err());
    }

    #[test]
    fn shared_rotated_input_requires_same_sign_rot_k() {
        let p8 = Gemma4LinearKind::Plain8;
        let pk = Gemma4LinearKind::Packed(FitqTier::T4);
        let (q, k) = (desc(pk, 256, 128), desc(p8, 256, 128));
        assert!(shares_rotated_input(&q, &k)); // 코덱이 달라도 회전 입력은 같다
        let mut other_sign = desc(pk, 256, 128);
        other_sign.sign_in = 0x5000;
        assert!(!shares_rotated_input(&q, &other_sign));
        assert!(!shares_rotated_input(&q, &desc(pk, 128, 128)));
        let mut other_k = desc(pk, 256, 128);
        other_k.k = 512;
        assert!(!shares_rotated_input(&q, &other_k));
        assert!(!shares_rotated_input(&desc(pk, 1, 128), &desc(pk, 1, 128)));
        assert!(!shares_rotated_input(&desc(Gemma4LinearKind::ExactBf16, 1, 1), &q));
    }

    #[test]
    fn moe_gemv_nw_follows_single_gemv_rule_capped_at_16() {
        // 26B 실측 형상(slots=8): gate_up 1408x2816 → 8, down 2816x704 → 4 (AR·Verify 동일 NW).
        assert_eq!(moe_gemv_nw(1408, 2816), 8);
        assert_eq!(moe_gemv_nw(2816, 704), 4);
        assert_eq!(crate::qwen4_fitq_gpu::packed_nw(1024, 2048), 32);
        assert_eq!(moe_gemv_nw(1024, 2048), 8);
    }

    #[test]
    fn moe_slot_layout_26b_aligned_nonoverlap() {
        let cfg = config_26b();
        let l = moe_slot_layout(&cfg).unwrap();
        let (k, h, i) = (cfg.top_k as u64, cfg.hidden_size as u64, cfg.moe_inter as u64);
        assert_eq!(l.y_gu, 0);
        assert!(l.xdn >= k * 2 * i * 4 && l.xdn % DEVICE_ALIGN == 0);
        assert!(l.y_dn >= l.xdn + k * i * 4 && l.y_dn % DEVICE_ALIGN == 0);
        assert!(l.total_bytes >= l.y_dn + k * h * 4 && l.total_bytes % DEVICE_ALIGN == 0);
    }

    fn temp_fitq_path(tag: &str) -> PathBuf {
        std::env::temp_dir().join(format!(
            "gemma4_moe_tbl_{}_{}_{tag}.fitq",
            std::process::id(),
            SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_nanos()
        ))
    }

    #[test]
    fn fitq2_26b_moe_tables() {
        let path = temp_fitq_path("v2");
        let base = synthetic_cfg(true);
        write_synthetic_fitq(&path, &base, 0x5eed);
        let mut plan = crate::gemma4_weights::Gemma4WeightPlan::from_fitq_file(&path, &base).unwrap();
        let _ = std::fs::remove_file(&path);
        let cfg = config_26b();
        let layer = &mut plan.layers[0];
        layer.mlp.gate_proj.kind = Gemma4LinearKind::Fitq2(12);
        let moe = layer.moe.as_mut().unwrap();
        for (v, n, k, ri, ro) in [
            (&mut moe.experts_gate_up, 1408, 2816, 128, 64),
            (&mut moe.experts_down, 2816, 704, 64, 128),
        ] {
            v.resize(cfg.num_experts, v[0].clone());
            for (e, d) in v.iter_mut().enumerate() {
                (d.n, d.k, d.rot_in, d.rot_out) = (n, k, ri, ro);
                d.kind = Gemma4LinearKind::Fitq2(e as u32 % 16);
            }
        }
        let host = build_moe_tables(&cfg, &plan.layers[..1]).unwrap();
        let d = host.layers[0].unwrap();
        for off in [d.gu.tier, d.dn.tier] {
            for e in 0..128 {
                let i = off as usize + 4 * e;
                assert_eq!(host.bytes[i..i + 4], (e as u32 % 16).to_le_bytes());
            }
        }
        let aux = Gemma4AuxLayout::new_trimmed(&cfg, CHUNK, Some(AuxChunkTrim {
            lin_in_k: 4096, lin_out_n: 8192, ffn_act: true,
        })).unwrap();
        let scratch = Gemma4ScratchLayout::new(&cfg, CHUNK).unwrap();
        let (q, meta) = a8_buf_bytes(&cfg, aux.max_lin_k).unwrap();
        assert!(q >= 8192 && meta >= 8 * 11 * 8);
        assert!(aux.lin_rot_out.bytes >= (CHUNK * 8192 * 4) as u64);
        assert!(scratch.gate_up.bytes >= (CHUNK * 2 * 2112 * 4) as u64);
        assert!(scratch.moe_topk_idx.bytes >= (CHUNK * 8 * 4) as u64);
    }

    #[test]
    #[ignore = "실물 26B FITQ2 경로 필요"]
    fn fitq2_26b_model_plan() {
        let cfg = config_26b();
        let path = std::env::var_os("GEMMA4_26B_FITQ2").expect("GEMMA4_26B_FITQ2");
        let plan = crate::gemma4_weights::Gemma4WeightPlan::from_fitq_file(path, &cfg).unwrap();
        assert_eq!(plan.layers.len(), 30);
        let host = build_moe_tables(&cfg, &plan.layers).unwrap();
        for (l, dispatch) in plan.layers.iter().zip(host.layers) {
            let d = dispatch.unwrap();
            let moe = l.moe.as_ref().unwrap();
            assert_eq!(moe.router.proj.kind, Gemma4LinearKind::ExactBf16);
            assert_eq!((d.gu_n, d.gu_k, d.dn_n, d.dn_k), (1408, 2816, 2816, 704));
            assert_eq!(l.mlp.down_proj.binding().unwrap().a8_block_size, 64);
            assert!(moe.experts_down.iter().all(|p| p.binding().unwrap().a8_block_size == 64));
            assert!(moe.experts_gate_up.iter().all(|p| p.binding().unwrap().a8_block_size == 128));
        }
    }

    #[test]
    fn moe_device_tables_match_expert_descs_and_reject_contract_breaks() {
        use crate::gemma4_weights::Gemma4WeightPlan;
        let cfg = synthetic_cfg(true);
        let path = temp_fitq_path("moe");
        write_synthetic_fitq(&path, &cfg, 0x5eed);
        let plan = Gemma4WeightPlan::from_fitq_file(&path, &cfg).expect("계획");
        let _ = std::fs::remove_file(&path);
        let host = build_moe_tables(&cfg, &plan.layers).expect("테이블");
        assert_eq!(host.layers.len(), cfg.num_layers);
        let rd = |off: u64, i: usize, w: usize| -> u64 {
            let s = off as usize + i * w;
            let mut b = [0u8; 8];
            b[..w].copy_from_slice(&host.bytes[s..s + w]);
            u64::from_le_bytes(b)
        };
        for (layer, d) in plan.layers.iter().zip(&host.layers) {
            let d = d.expect("MoE 층 디스패치");
            let moe = layer.moe.as_ref().unwrap();
            assert_eq!((d.gu_rot_in, d.gu_rot_out, d.dn_rot_in), (128, 8, 8));
            let (h, i) = (cfg.hidden_size, cfg.moe_inter);
            assert_eq!((d.gu_n, d.gu_k, d.dn_n, d.dn_k), (2 * i, h, h, i));
            assert_eq!((d.gu_nw, d.dn_nw), (moe_gemv_nw(2 * i, h), moe_gemv_nw(h, i)));
            assert_eq!(d.gu_sign_in, moe.experts_gate_up[0].sign_in);
            assert_eq!(d.gu.sign_in, 0, "gate_up은 층 공유 부호라 테이블 없음");
            for off in [d.gu.streams, d.gu.s_row, d.gu.tier, d.gu.unit, d.gu.out_signs, d.dn.streams, d.dn.sign_in] {
                assert_eq!(off % 8, 0);
            }
            for e in 0..cfg.num_experts {
                for (t, x, sin) in [(&d.gu, &moe.experts_gate_up[e], false), (&d.dn, &moe.experts_down[e], true)] {
                    let Gemma4LinearKind::Packed(tier) = x.kind else { panic!("packed 아님") };
                    assert_eq!(rd(t.streams, e, 8), x.data);
                    assert_eq!(rd(t.s_row, e, 8), x.s_row);
                    assert_eq!(rd(t.tier, e, 4) as u32, tier_id(tier));
                    assert_eq!(f32::from_bits(rd(t.unit, e, 4) as u32), x.unit);
                    assert_eq!(rd(t.out_signs, e, 8), x.out_signs);
                    if sin {
                        assert_eq!(rd(t.sign_in, e, 8), x.sign_in);
                    }
                }
            }
        }
        // 혼합 티어가 실제로 테이블에 들어갔는가(t3..t6).
        let d0 = host.layers[0].unwrap();
        let tiers: std::collections::BTreeSet<u64> = (0..cfg.num_experts).map(|e| rd(d0.gu.tier, e, 4)).collect();
        assert_eq!(tiers.len(), 4);

        let reject = |f: &dyn Fn(&mut crate::gemma4_weights::Gemma4MoeGpu)| {
            let mut layers = plan.layers.clone();
            f(layers[0].moe.as_mut().unwrap());
            assert!(build_moe_tables(&cfg, &layers).is_err());
        };
        reject(&|m| m.experts_gate_up[3].sign_in += 4); // 공유 입력 회전 위반
        reject(&|m| m.experts_gate_up[1].rot_out = 16);
        reject(&|m| m.experts_down[2].rot_out = 64); // down rot_out != 128
        reject(&|m| m.experts_down[2].rot_in = 4); // 층 내 down rot_in 불일치
        reject(&|m| m.experts_down[0].kind = Gemma4LinearKind::Plain8);
        reject(&|m| {
            m.experts_down.pop();
        });
        let mut big_k = cfg.clone();
        big_k.top_k = cfg.num_experts + 1;
        assert!(build_moe_tables(&big_k, &plan.layers).is_err());

        // Dense 계획은 테이블 0바이트·전 층 None.
        let dcfg = synthetic_cfg(false);
        let dpath = temp_fitq_path("dense");
        write_synthetic_fitq(&dpath, &dcfg, 0x5eed);
        let dplan = Gemma4WeightPlan::from_fitq_file(&dpath, &dcfg).expect("dense 계획");
        let _ = std::fs::remove_file(&dpath);
        let dh = build_moe_tables(&dcfg, &dplan.layers).unwrap();
        assert!(dh.bytes.is_empty() && dh.layers.iter().all(Option::is_none));
    }

    /// D2H·동기화 제거 계약: 그래프 캡처 구간(`enqueue_token`)에는 호스트 복사·동기화가 0건이다.
    #[test]
    fn graph_body_has_no_host_copy_or_sync() {
        let src = include_str!("gemma4_gpu_exec.rs");
        let prod = src.split("#[cfg(test)]").next().unwrap();
        let begin = prod.find("// <graph-body-begin>").expect("시작 마커");
        let end = prod.find("// <graph-body-end>").expect("끝 마커");
        let body = &prod[begin..end];
        assert!(body.contains("fn enqueue_token"));
        for banned in ["synchronize", "memcpy_d2h", "memcpy_h2d", "memcpy_dtoh", ".to_vec()"] {
            assert!(!body.contains(banned), "그래프 본문에 {banned} 금지");
        }
        // MoE 전문가 실행은 디바이스 topk_idx 간접 인덱싱 경로만 사용한다.
        assert!(body.contains("self.moe_gemv(") && body.contains("moe_dn_reduce"));
        assert!(!body.contains("experts_gate_up[") && !body.contains("experts_down["));
        // 어텐션 디코드는 Split-KV 부분합(고정 주소 aux 버퍼) 경로만 사용한다(SWA·Global 정독 + 타일 공유 2곳 + 희소).
        assert_eq!(body.matches("attn_partial,").count(), 5);
        assert!(body.contains("attn_partial_o") && body.contains("attn_partial_ml"));
    }

    #[test]
    #[ignore = "requires CUDA and Gemma-4 cubins"]
    fn gpu_verify_recovers_after_empty_policy_rows() {
        let drv = CudaDriver::load().unwrap();
        drv.init().unwrap();
        let ctx = drv.primary_ctx_retain(0).unwrap();
        drv.ctx_set_current(ctx).unwrap();
        {
            let mut cfg = synthetic_cfg(false);
            cfg.hidden_size = 128;
            cfg.dense_inter = 128;
            let path = temp_fitq_path("verify-recovery");
            write_synthetic_fitq(&path, &cfg, 0x1234_5678_9abc_def1);
            let weights = Gemma4GpuWeights::load_from_fitq(&drv, &path, &cfg).unwrap();
            let new_exec = |use_graph| {
                let mut exec = Gemma4GpuExec::new(&drv, cfg.clone(), &weights, 1e-6, 0.).unwrap();
                exec.use_graph = use_graph;
                exec.set_suppressed_tokens((2..cfg.vocab_size as u32).collect()).unwrap();
                exec
            };
            let taps = [0, 1];
            let window = [5, 6, 7, 8];
            for use_graph in [false, true] {
                let mut exec = new_exec(use_graph);
                exec.prefill_tokens(&[1, 2, 3, 4, 5], 0).unwrap();
                let warm = exec.verify_greedy(&window, 5, Some(&taps)).unwrap();
                assert_eq!(exec.captured_taps().unwrap().1, 4);
                assert!(warm.iter().all(|&id| id < 2));
                let graph = exec.verify_graph[0][3].as_ref().map(|(g, _)| g.handle());
                assert_eq!(graph.is_some(), use_graph);

                // Corrupt just the two permitted output rows of the test LM head in
                // place. The graph and the KV writes still run on the actual GPU.
                let scale_ptr = exec.lm_head.s_row;
                let mut saved = [0u8; 4];
                drv.memcpy_d2h_async_at(&mut saved, scale_ptr, &exec.stream).unwrap();
                exec.stream.synchronize().unwrap();
                let nan_scales = [0, 0x7e, 0, 0x7e]; // Two FP16 quiet NaNs.
                drv.memcpy_h2d_async_at(scale_ptr, &nan_scales, &exec.stream).unwrap();
                exec.stream.synchronize().unwrap();
                let error = exec.verify_greedy(&[9, 10, 11, 12], 9, Some(&taps)).unwrap_err();
                assert!(error.contains("no selectable output token"));
                assert!(error.contains("prefill again from position 0"));
                assert_eq!(exec.position(), 0);
                assert!(exec.captured_taps().is_none());
                assert!(exec.rewind_verified(9).is_err());
                assert!(exec.verify_greedy(&window, 9, Some(&taps)).is_err());
                assert_eq!(exec.verify_graph[0][3].as_ref().map(|(g, _)| g.handle()), graph);
                drv.memcpy_h2d_async_at(scale_ptr, &saved, &exec.stream).unwrap();
                exec.stream.synchronize().unwrap();

                let mut clean = new_exec(use_graph);
                let prompt = [13, 14, 15];
                assert_eq!(exec.prefill_tokens(&prompt, 0).unwrap(), clean.prefill_tokens(&prompt, 0).unwrap());
                let recovered = exec.verify_greedy(&window, 3, Some(&taps)).unwrap();
                assert_eq!(recovered, clean.verify_greedy(&window, 3, Some(&taps)).unwrap());
                assert!(recovered.iter().all(|&id| id < 2));
                let next = exec.verify_greedy(&[recovered[3]], 7, None).unwrap();
                assert_eq!(next, clean.verify_greedy(&[recovered[3]], 7, None).unwrap());
                assert!(next[0] < 2);
                assert_eq!(exec.forward_token(next[0], 8, true).unwrap(),
                    clean.forward_token(next[0], 8, true).unwrap());
                eprintln!("graph={use_graph}, warm={warm:?}, error={error}, recovered={recovered:?}, next={next:?}");
            }
            std::fs::remove_file(path).unwrap();
        }
        drv.primary_ctx_release(0).unwrap();
    }

    #[test]
    #[ignore = "SM86 GPU 및 cuBLAS INT8 필요"]
    fn gpu_batch_synthetic_2layer() {
        let drv = CudaDriver::load().unwrap();
        drv.init().unwrap();
        let ctx = drv.primary_ctx_retain(0).unwrap();
        drv.ctx_set_current(ctx).unwrap();
        for moe in [false, true] {
            let mut cfg = synthetic_cfg(moe);
            cfg.hidden_size = 128;
            cfg.dense_inter = 128;
            cfg.max_ctx = 96;
            if moe { cfg.top_k = 8; }
            let path = temp_fitq_path("batch");
            write_synthetic_fitq(&path, &cfg, 0x1234_5678_9abc_def1 ^ moe as u64);
            let weights = Gemma4GpuWeights::load_from_fitq(&drv, &path, &cfg).unwrap();
            let mut ex = Gemma4GpuExec::new(&drv, cfg.clone(), &weights, 1e-6, 30.).unwrap();
            // 기존 비트 계약은 2-pass 완전 정독(HD_EXACT_PREFILL=1과 같은 설정)으로 검사한다.
            let exact = batch::PfAttnCfg { exact: true, one: false, sparse: false, ..ex.batch.pfa };
            ex.batch.pfa = exact;
            let tokens = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13];
            let ar: Vec<_> = tokens.iter().enumerate().map(|(i,&t)| {
                ex.forward_token(t,i,true).unwrap().unwrap()
            }).collect();
            ex.reset_kv();
            assert!(ex.chunk);
            let pf = ex.prefill_tokens(&tokens,0).unwrap();
            let sim = cosine(&pf,ar.last().unwrap());
            eprintln!("MoE={moe} 청크 M=13 cos={sim:.9}");
            assert!(sim >= 0.9999);
            ex.reset_kv();
            ex.prefill_tokens(&tokens[..5],0).unwrap();
            let logits = ex.forward_batch_tokens(&tokens[5..],5,Some(&[0,1,0,1,0])).unwrap();
            let (ptr, count) = ex.captured_taps().unwrap();
            assert_eq!(count, 8);
            let stride = count * cfg.hidden_size * 4;
            let mut data = vec![0u8; 5*stride];
            let mut state = vec![0u8; stride];
            drv.memcpy_d2h_async_at(&mut data, ptr, &ex.stream).unwrap();
            drv.memcpy_d2h_async_at(&mut state, ex.scratch_ptr(ex.scratch.x), &ex.stream).unwrap();
            ex.stream.synchronize().unwrap();
            let taps: Vec<_> = data.chunks_exact(stride).collect();
            assert_eq!(taps[0], taps[2]);
            assert_eq!(taps[2], taps[4]);
            assert_eq!(taps[1], taps[3]);
            assert_eq!(taps[3], state);
            assert_ne!(taps[0], taps[1]);
            for (i,row) in logits.chunks_exact(cfg.vocab_size).enumerate() {
                let cos = cosine(row,&ar[i+5]);
                eprintln!("MoE={moe} 검증 M=8 행={i} cos={cos:.9}");
                assert!(cos>=0.9999);
                assert_eq!(row,ar[i+5]);
            }
            ex.rewind_verified(6).unwrap();
            assert!(ex.rewind_verified(5).is_err());
            let alt = ex.forward_batch_tokens(&[19,20],6,None).unwrap();
            assert!(ex.captured_taps().is_none());
            ex.reset_kv();
            ex.prefill_tokens(&tokens[..6],0).unwrap();
            for (i,t) in [19,20].into_iter().enumerate() {
                assert_eq!(ex.forward_token(t,6+i,true).unwrap().unwrap(),
                    &alt[i*cfg.vocab_size..(i+1)*cfg.vocab_size]);
            }
            for m in 2..=8 {
                ex.reset_kv();
                let got = ex.forward_batch_tokens(&tokens[..m], 0, None).unwrap();
                assert!(got.chunks_exact(cfg.vocab_size).eq(ar[..m].iter().map(Vec::as_slice)));
            }
            // 64행 경계, SWA 순환, 마지막 불완전 키 타일을 포함한다.
            let long: Vec<_> = tokens.into_iter().cycle().take(65).collect();
            ex.reset_kv();
            let mut expected = Vec::new();
            for (i, &t) in long.iter().enumerate() {
                if let Some(row) = ex.forward_token(t, i, i+1 == long.len()).unwrap() {
                    expected = row;
                }
            }
            ex.reset_kv();
            let got = ex.prefill_tokens(&long, 0).unwrap();
            let sim = cosine(&got, &expected);
            eprintln!("MoE={moe} 청크 M=65 cos={sim:.9}");
            assert!(sim >= 0.9999);
            // 마지막 층은 전역 어텐션이다. 65행을 32+32+1, 64+1로 나눠 조기 종료한
            // 워프 쌍과 부분 타일까지 모든 행의 출력 및 최종 로짓을 비트 비교한다.
            let read_attn = |ex: &Gemma4GpuExec<'_>| {
                let mut bytes = vec![0; long.len() * cfg.n_heads * cfg.head_dim_global * 4];
                let ptr = ex.scratch_ptr(ex.scratch.attn_out);
                drv.memcpy_d2h_async_at(&mut bytes, ptr, &ex.stream).unwrap();
                ex.stream.synchronize().unwrap();
                bytes
            };
            let single = read_attn(&ex);
            for tiles in [1, 2] {
                ex.reset_kv();
                ex.batch.global_pack_tiles = tiles;
                let streamed = ex.prefill_tokens(&long, 0).unwrap();
                assert!(read_attn(&ex) == single, "전역 팩 {tiles}타일에서 출력 불일치");
                assert_eq!(f32_bytes(&streamed), f32_bytes(&got));
            }
            // HD-PF-2000 1-pass: 같은 64행 경계에서 AR 대비 근접, 단일 팩과 스트리밍이 비트 동일.
            ex.batch.pfa = batch::PfAttnCfg { one: true, ..exact };
            ex.batch.global_pack_tiles = usize::MAX;
            ex.reset_kv();
            let one = ex.prefill_tokens(&long, 0).unwrap();
            let one_attn = read_attn(&ex);
            let sim = cosine(&one, &expected);
            eprintln!("MoE={moe} 1-pass 청크 M=65 cos={sim:.9}");
            assert!(sim >= 0.999);
            for tiles in [1, 2] {
                ex.reset_kv();
                ex.batch.global_pack_tiles = tiles;
                let streamed = ex.prefill_tokens(&long, 0).unwrap();
                assert!(read_attn(&ex) == one_attn, "1-pass 전역 팩 {tiles}타일에서 출력 불일치");
                assert_eq!(f32_bytes(&streamed), f32_bytes(&one));
            }
            ex.batch.global_pack_tiles = usize::MAX;
            drop(ex);
            // HD-PF-2000 희소: 두 번째 청크(시작 96)부터 희소. 후보 전부 선택(강제)은 1-pass 완전 정독과 비트 동일해야 한다.
            let mut cfg2 = cfg.clone();
            cfg2.max_ctx = 192;
            let mut ex = Gemma4GpuExec::new(&drv, cfg2, &weights, 1e-6, 30.).unwrap();
            let long: Vec<_> = tokens.into_iter().cycle().take(192).collect();
            let sp = batch::PfAttnCfg { exact: false, one: true, sparse: true, from: 64, sink_tiles: 1, local: 32, topk_tiles: 8,
                sample: 64, tail: 16, alpha: 0.25, qblk: 256, gl_mask: u64::MAX, tail_gl_mask: u64::MAX };
            let run = |ex: &mut Gemma4GpuExec<'_>, pfa: batch::PfAttnCfg, force: bool| {
                ex.batch.pfa = pfa;
                ex.batch.sparse_force = force;
                ex.reset_kv();
                ex.prefill_tokens(&long[..96], 0).unwrap();
                let logits = ex.prefill_tokens(&long[96..], 96).unwrap();
                let mut attn = vec![0u8; 96 * cfg.n_heads * cfg.head_dim_global * 4];
                drv.memcpy_d2h_async_at(&mut attn, ex.scratch_ptr(ex.scratch.attn_out), &ex.stream).unwrap();
                ex.stream.synchronize().unwrap();
                (logits, attn)
            };
            let (base_l, base_a) = run(&mut ex, batch::PfAttnCfg { sparse: false, ..sp }, false);
            let (all_l, all_a) = run(&mut ex, sp, true);
            assert!(all_a == base_a, "MoE={moe} 희소(전부 선택) 어텐션 출력 불일치");
            assert_eq!(f32_bytes(&all_l), f32_bytes(&base_l));
            // 실제 상위 k 선택(후보 3타일 중 1타일) 경로: 유한 출력과 정독 근접만 확인한다.
            let (sel_l, _) = run(&mut ex, batch::PfAttnCfg { topk_tiles: 1, ..sp }, false);
            assert!(sel_l.iter().all(|v| v.is_finite()));
            eprintln!("MoE={moe} 희소 k=1 cos={:.6}", cosine(&sel_l, &base_l));
            std::fs::remove_file(path).unwrap();
        }
    }

    #[test]
    #[ignore = "SM86 GPU + 임베디드 gemma4_*_sm86/qwen4_fitq_sm86 cubin 필요"]
    fn gpu_exec_synthetic_2layer_matches_cpu_ref() {
        run_gpu_vs_cpu(false, "dense");
        run_gpu_vs_cpu(true, "moe");
    }
}
