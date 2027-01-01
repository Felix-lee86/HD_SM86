//! HD-DEC-LONG: 장문 디코드(AR M=1)·검증(M=2..16) Global(D=512) 희소 어텐션.
//!
//! Global 디코드 어텐션은 키마다 역양자화·RMS·k_norm·p-RoPE·내적을 질의 헤드별로 다시 하는 연산 바운드라
//! 위치에 선형으로 느려진다. 위치 p >= `from` 행은 싱크 + KV 헤드별 상위 min(후보, `k_t`)타일 + 국소창만 읽고(후보가
//! 예산 이하면 전부), 키 재구성은 KV 헤드당 1회만 해 그룹 질의 헤드가 공유하며 Q·Kᵀ·P·V는 텐서코어로 계산한다.
//!
//! - 규칙은 행 위치만의 함수라 AR과 검증이 같은 위치에서 같은 키 집합·같은 산술을 쓴다(AR == Spec 비트 동일).
//! - 선택 점수 = 32키 타일 요약 [중앙 | alpha·반경] INT8(`gemma4_tile_sum_512`)과 질의 [q | |q|]의 INT8 IMMA 내적.
//!   KV 헤드별로 질의 헤드 z-점수 최댓값 상위 절반 ∪ 나머지 중 최댓값 정규화 상위(합 `k_t`타일): z-점수는 점수 분포가
//!   평평한 헤드가 슬롯을 독식하지 않게 하고(검색 헤드의 바늘 타일 보존), 최댓값 정규화는 헤드마다 최상위를 보장한다
//!   (정확 상한 alpha=1·단일 집계는 NIAH 실측 실패). 요약은 전역 층·KV 헤드별
//!   영속 버퍼에 두고, 확정 키(국소창 앞)만 쓰므로 호스트가 요약 완료 타일 수를 추적해 그래프 밖에서 모자란 타일만
//!   채운다(프리필 뒤 첫 희소 스텝에 1회 일괄, 이후 32토큰마다 1타일). KV를 다시 쓰면 그 위치 타일부터 무효로 돌린다.
//! - 31B FITQ2는 정독 행에도 HMMA 타일을 쓴다. 경계 묶음에서는 정독 부분합을 먼저 만든 뒤
//!   희소 행만 선택표 기반 부분합으로 덮어쓴다. 나머지 모델은 기존 정독 산술을 유지한다.
//! - `HD_EXACT_DECODE=1`(또는 `HD_SPARSE_DECODE=0`)이면 버퍼·커널 없이 기존 전량 정독이다.
use super::*;
use crate::gemma4_kernels::{Gemma4LaunchPlan, GEMMA4_ATTN_SPLITS};
use crate::gemma4_layout::Gemma4KvSlotLayout;
use crate::qwen4_gpu_exec::kargs;

/// 요약·선택 타일 키 수.
pub(super) const TILE: usize = 32;
/// 선택 커널(`gemma4_dtopk_g*`) 후보 상한 = 1024스레드 × `G4_DTOPK_PER`(8).
pub(super) const MAX_CAND: usize = 1024 * 8;
/// 점수 커널(`gemma4_dscore_512_m*`, 4워프 × 16타일) 블록당 타일 수.
const SCORE_TILES: usize = 64;

fn plan(x: usize, y: usize, block: u32) -> Gemma4LaunchPlan {
    Gemma4LaunchPlan { grid: [x as u32, y as u32, 1], block, smem: 0 }
}

/// 점수 IMMA 커널 변형: 쌍(행 × 그룹 질의) 수를 덮는 16행 m블록 수(1·2·4·8, >128쌍은 grid.z=2)와 실행 계획.
pub(super) fn dscore_launch(pairs: usize, cand: usize, nk: usize) -> Result<(&'static str, Gemma4LaunchPlan), String> {
    if pairs == 0 || pairs > 256 {
        return Err(format!("희소 점수: 쌍 {pairs}개는 지원 범위(1..=256) 밖"));
    }
    let gz = pairs.div_ceil(128);
    let mblk = if gz > 1 { 8 } else { pairs.div_ceil(16) };
    let name = match mblk {
        1 => "gemma4_dscore_512_m1",
        2 => "gemma4_dscore_512_m2",
        3 | 4 => "gemma4_dscore_512_m4",
        _ => "gemma4_dscore_512_m8",
    };
    Ok((name, Gemma4LaunchPlan { grid: [cand.div_ceil(SCORE_TILES) as u32, nk as u32, gz as u32], block: 128, smem: 0 }))
}

/// 희소 디코드 설정(실행기 생성 시 환경 변수를 1회 읽는다).
/// - `HD_EXACT_DECODE=1` 또는 `HD_SPARSE_DECODE=0`: 끔(47f4c0e 전량 정독).
/// - `HD_SPARSE_DECODE_FROM`(기본 8192, 후보 타일 >= 1이 되도록 보정): 이 위치부터 희소 경로(그 앞은 기존 정독).
/// - `HD_SPARSE_DECODE_SINK`(128키) / `_TOPK`(2048키, 32키 타일) / `_LOCAL`(1024키, 검증 16행 이상) / `_ALPHA`(0.25)
///   / `_AGG`(KV 헤드 집계: `mix` = z-점수 상위 절반 ∪ 나머지 중 최댓값 정규화 상위(기본), `z` = 헤드별 z-점수 최댓값,
///   `max` = 헤드별 최댓값 정규화 최댓값, `mass` = 질량 합).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SparseDecCfg {
    pub on: bool,
    pub from: usize,
    pub sink_t: usize,
    pub k_t: usize,
    pub lw: usize,
    pub alpha: f32,
    /// KV 헤드 집계: 0 = 질량 합, 1 = 헤드별 최댓값 정규화 최댓값, 2 = 헤드별 z-점수 최댓값, 3 = z 절반 ∪ 최댓값 절반.
    pub agg: i32,
}

impl SparseDecCfg {
    pub fn from_env() -> Self {
        Self::parse(|k| std::env::var(k).ok())
    }

    pub fn parse(get: impl Fn(&str) -> Option<String>) -> Self {
        let var = |k: &str| get(k).map(|v| v.trim().to_ascii_lowercase());
        let num = |k: &str, d: usize| var(k).and_then(|v| v.parse::<usize>().ok()).unwrap_or(d);
        let exact = matches!(var("HD_EXACT_DECODE").as_deref(), Some("1" | "on" | "true"))
            || matches!(var("HD_SPARSE_DECODE").as_deref(), Some("0" | "off" | "false"));
        let alpha = var("HD_SPARSE_DECODE_ALPHA")
            .and_then(|v| v.parse::<f32>().ok())
            .filter(|a| a.is_finite() && (0.0..=4.0).contains(a))
            .unwrap_or(0.25);
        let sink_t = num("HD_SPARSE_DECODE_SINK", 128).div_ceil(TILE);
        // 요약 타일(< L0)이 검증 첫 행보다 앞(확정 키)이려면 국소창 >= 검증 행 수.
        let lw = num("HD_SPARSE_DECODE_LOCAL", 1024).max(VERIFY);
        Self {
            on: !exact,
            // 희소 행은 후보 타일 >= 1(L0 > sink_t)이어야 한다.
            from: num("HD_SPARSE_DECODE_FROM", 8192).max((sink_t + 1) * TILE + lw - 1),
            sink_t,
            k_t: num("HD_SPARSE_DECODE_TOPK", 2048).div_ceil(TILE).max(1),
            lw,
            alpha,
            agg: match var("HD_SPARSE_DECODE_AGG").as_deref() {
                Some("mass") => 0,
                Some("max") => 1,
                Some("z") => 2,
                _ => 3,
            },
        }
    }

    /// 국소 시작 타일 `L0(p) = max(0, p+1-lw)/32`(CUDA `g4_dl0`).
    pub fn l0(&self, p: usize) -> usize {
        (p + 1).saturating_sub(self.lw) / TILE
    }

    /// 위치 `p` 행이 희소인가(CUDA `g4_dsparse`, 실행기에서 켜진 경우만).
    pub fn sparse(&self, p: usize) -> bool {
        self.on && p >= self.from && self.l0(p) > self.sink_t
    }

    /// 희소 행 선택 타일 수 min(후보, k_t)(CUDA `g4_dnsel`).
    pub fn nsel(&self, p: usize) -> usize {
        (self.l0(p) - self.sink_t).min(self.k_t)
    }

    /// 가상 키열 길이(CUDA `g4_dnv`): 희소 = 싱크 + 선택 + 국소, 정독 = p+1.
    pub fn nv(&self, p: usize) -> usize {
        if self.sparse(p) {
            (self.sink_t + self.nsel(p)) * TILE + p + 1 - self.l0(p) * TILE
        } else {
            p + 1
        }
    }

    /// 가상 키 `v`의 위치(CUDA `gemma4_attn_global_hsparse_i8_g*`의 사상). `tab` = 행·KV 헤드의 선택 타일(오름차순).
    pub fn key_at(&self, p: usize, v: usize, tab: &[i32]) -> usize {
        if !self.sparse(p) {
            return v;
        }
        let (s0, s1) = (self.sink_t * TILE, (self.sink_t + self.nsel(p)) * TILE);
        if v < s0 {
            v
        } else if v < s1 {
            tab[(v - s0) / TILE] as usize * TILE + (v - s0) % TILE
        } else {
            self.l0(p) * TILE + (v - s1)
        }
    }

    /// 스텝(행 위치 `[first, last]`, 연속 오름차순)의 경로: 정독(기존 그래프) / 전 행 희소 / 경계 혼합.
    pub fn mode(&self, first: usize, last: usize) -> SdecMode {
        match (self.sparse(first), self.sparse(last)) {
            (_, false) => SdecMode::Off,
            (true, true) => SdecMode::Pure,
            (false, true) => SdecMode::Mixed,
        }
    }
}

/// 스텝 경로. `Mixed`(희소/정독 경계를 걸친 검증 묶음)는 정독 행 커널을 함께 내며 그래프에 캐시하지 않는다.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SdecMode {
    Off,
    Pure,
    Mixed,
}

impl SdecMode {
    pub fn on(self) -> bool {
        self != SdecMode::Off
    }
}

/// 희소 디코드 버퍼(1개 할당 안 256B 정렬): 영속 요약 [전역층][KV헤드][타일] 1024B·스케일 f32,
/// 검증 8행 질의 [q8 | |q8|]·스케일, 점수 [행][질의 헤드][타일] f32, 선택 [행][KV 헤드][k_t] i32.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct SdecLayout {
    pub ldt: usize,
    pub sum: u64,
    pub ssc: u64,
    pub qq: u64,
    pub qs: u64,
    pub score: u64,
    pub tab: u64,
    pub total: u64,
}

impl SdecLayout {
    /// 희소가 한 번도 켜질 수 없는 문맥(최대 위치가 조건 미달)·전역 층 없음·후보 상한 초과·그룹 크기 미지원(8·16 외)이면
    /// `None`(버퍼 0).
    pub fn new(cfg: &Gemma4GpuConfig, sd: &SparseDecCfg) -> Option<Self> {
        let ng = cfg.layer_is_global.iter().filter(|&&g| g).count() as u64;
        let last = cfg.max_ctx.checked_sub(1)?;
        let group = cfg.n_heads.checked_div(cfg.n_kv_global)?;
        if !sd.sparse(last) || ng == 0 || sd.l0(last) - sd.sink_t > MAX_CAND || !matches!(group, 8 | 16) {
            return None;
        }
        let ldt = cfg.max_ctx.div_ceil(TILE);
        let al = |x: u64| x.next_multiple_of(256);
        let (nk, nq, rows, ldt64) = (cfg.n_kv_global as u64, cfg.n_heads as u64, VERIFY as u64, ldt as u64);
        let ssc = al(ng * nk * ldt64 * 1024);
        let qq = ssc + al(ng * nk * ldt64 * 4);
        let qs = qq + al(rows * nq * 1024);
        let score = qs + al(rows * nq * 4);
        let tab = score + al(rows * nq * ldt64 * 4);
        let total = tab + al(rows * nk * sd.k_t as u64 * 4);
        Some(Self { ldt, sum: 0, ssc, qq, qs, score, tab, total })
    }

    /// 전역 층 서수 `gl`의 요약·스케일 기준 오프셋.
    fn layer(&self, gl: usize, nk: usize) -> (u64, u64) {
        let n = (gl * nk * self.ldt) as u64;
        (self.sum + n * 1024, self.ssc + n * 4)
    }
}

/// 희소 디코드 버퍼 바이트(행 수 선택·서빙 VRAM 예산용, 꺼지면 0).
pub(super) fn sdec_bytes(cfg: &Gemma4GpuConfig) -> u64 {
    SdecLayout::new(cfg, &SparseDecCfg::from_env()).map_or(0, |l| l.total)
}

/// 희소 디코드 한 층의 디바이스 주소(실행기·시험 공용).
#[derive(Clone, Copy, Debug)]
pub(super) struct SdecPtrs {
    pub q: u64,
    pub kv: u64,
    pub kn: u64,
    pub cs: u64,
    pub sn: u64,
    pub po: u64,
    pub pml: u64,
    pub out: u64,
    pub pos: u64,
    pub qq: u64,
    pub qs: u64,
    pub sum: u64,
    pub ssc: u64,
    pub score: u64,
    pub tab: u64,
}

/// 31B/12B 정독. 각 질의의 절대 위치만으로 마스킹하며 빈 분할까지 기록한다.
#[allow(clippy::too_many_arguments)]
pub(super) fn tiled_attention(
    k: &Gemma4Kernels<'_>, st: &CudaStream<'_>, q: u64, kv: u64, kn: u64, cs: u64, sn: u64,
    (po, pml): (u64, u64), out: u64, pos: u64, m: usize, nq: usize, nk: usize, hd: usize, capacity: usize,
    cell: u64, meta: u64, eps: f32,
) -> Result<(), String> {
    let (mi, nqi, dim, cap) = (m as i32, nq as i32, hd as i32, capacity as i32);
    let splits = if hd == 256 { 8i32 } else { GEMMA4_ATTN_SPLITS as i32 };
    let (cb, mo) = (cell as i64, meta as i64);
    let (from, zero, tiled) = (i32::MAX, 0i32, 1i32);
    let is12 = nq == 16 && ((hd == 256 && nk == 8) || (hd == 512 && nk == 1));
    if hd != 256 && !is12 && !(nq == 32 && nk == 4) {
        return Err(format!("타일 정독: 미지원 형상 nq={nq} nk={nk} hd={hd}"));
    }
    if hd == 256 && !is12 && !(nq == 32 && nk == 16) {
        return Err(format!("타일 정독: 미지원 형상 nq={nq} nk={nk} hd={hd}"));
    }
    unsafe {
        if hd == 256 {
            let (name, rows) = if is12 { ("gemma4_swa_tile16_12b", nk) } else { ("gemma4_swa_tile16", nk) };
            k.launch(name, plan(m.div_ceil(8) * rows, splits as usize, 128), st,
                &mut kargs![q, kv, po, pml, pos, mi, cap, splits])?;
        } else if is12 {
            k.launch("gemma4_global_tile16_12b", plan(m.div_ceil(2), splits as usize, 256), st,
                &mut kargs![q, kv, kn, cs, sn, po, pml, pos, mi, splits, cb, mo, eps])?;
        } else {
            k.launch("gemma4_global_tile32", plan(m.div_ceil(4) * 4, splits as usize, 256), st,
                &mut kargs![q, kv, kn, cs, sn, po, pml, pos, mi, splits, cb, mo, eps])?;
        }
        k.launch("gemma4_attn_dsparse_reduce_f32", plan(m * nq, 1, 128), st,
            &mut kargs![po, pml, out, pos, mi, nqi, dim, splits, from, zero, zero, zero, tiled])
    }
}

/// 한 층의 희소 디코드 어텐션: 질의 A8 → 후보 점수(IMMA) → KV 헤드별 질량 상위 k_t → (경계 혼합이면 정독 행 부분합)
/// → 희소 행 부분합(KV 헤드 공유 재구성) → 축약. 그래프 본문 계약(고정 주소·디바이스 위치만, 호스트 분기 없음)을 지킨다.
#[allow(clippy::too_many_arguments)]
pub(super) fn sdec_launch(
    k: &Gemma4Kernels<'_>,
    st: &CudaStream<'_>,
    p: &SdecPtrs,
    sd: &SparseDecCfg,
    m: usize,
    nq: usize,
    nk: usize,
    ldt: usize,
    cell: u64,
    meta: u64,
    eps: f32,
    mixed: bool,
    tiled: bool,
    allow_union: bool,
    reuse_tab: bool,
    workspace: (u64, usize),
) -> Result<(), String> {
    let g = nq / nk;
    let SdecPtrs { q, kv, kn, cs, sn, po, pml, out, pos, qq, qs, sum, ssc, score, tab } = *p;
    let (mi, nqi, nki, ldti) = (m as i32, nq as i32, nk as i32, ldt as i32);
    let (from, sink, kt, lw) = (sd.from.min(i32::MAX as usize) as i32, sd.sink_t as i32, sd.k_t as i32, sd.lw as i32);
    let (splits, hd, agg) = (GEMMA4_ATTN_SPLITS as i32, 512i32, sd.agg);
    let (cb, mo) = (cell as i64, meta as i64);
    let (gsparse, topk) = match g {
        8 => ("gemma4_attn_global_hsparse_i8_g8", "gemma4_dtopk_g8"),
        16 => ("gemma4_attn_global_hsparse_i8_g16", "gemma4_dtopk_g16"),
        _ => return Err(format!("희소 디코드: 그룹 {g}는 8·16 외")),
    };
    let (score_k, score_plan) = dscore_launch(m * g, ldt - sd.sink_t, nk)?;
    unsafe {
        if !reuse_tab {
            k.launch("gemma4_dq8_512", plan((m * nq).div_ceil(4), 1, 128), st,
                &mut kargs![q, qq, qs, pos, mi, nqi, from, sink, kt, lw])?;
            k.launch(score_k, score_plan, st, &mut kargs![qq, qs, sum, ssc, score, pos, mi, nqi, nki, ldti, from, sink, kt, lw])?;
            k.launch(topk, plan(nk, m, 1024), st, &mut kargs![score, tab, pos, nqi, nki, ldti, from, sink, kt, lw, agg])?;
        }
        // top-k 다음에는 score가 비어 있다. 합집합 목록은 여기에, 점수와 RMS 역수는
        // 프리필 팩 자리에 둔다. 추가 할당 없이 최대 8192타일/256선택까지 처리한다.
        let (scores, bytes) = workspace;
        let invs = scores + (ldt * 4 * 32 * 128 * 4) as u64;
        // 4개 KV 헤드 × 32개 분할마다 타일 수 1개와 마스크 포함 타일 256개.
        let list_fits = VERIFY * nq * ldt >= 4 * 32 * 257;
        let union = allow_union && tiled && list_fits && ldt <= MAX_CAND && sd.k_t <= 256
            && bytes >= ldt * 4 * 32 * (128 + 1) * 4 && cell == 2080 && meta == 2048;
        let tiled = if union { 2i32 } else { i32::from(tiled) };
        if mixed && tiled != 0 {
            if g == 16 && nk == 1 {
                k.launch("gemma4_global_tile16_12b", plan(m.div_ceil(2), GEMMA4_ATTN_SPLITS, 256), st,
                    &mut kargs![q, kv, kn, cs, sn, po, pml, pos, mi, splits, cb, mo, eps])?;
            } else if g == 8 && nk == 4 {
                k.launch("gemma4_global_tile32", plan(m.div_ceil(4) * nk, GEMMA4_ATTN_SPLITS, 256), st,
                    &mut kargs![q, kv, kn, cs, sn, po, pml, pos, mi, splits, cb, mo, eps])?;
            } else {
                return Err(format!("희소 혼합 정독: 미지원 형상 g={g} nk={nk}"));
            }
        } else if mixed {
            k.launch("gemma4_attn_global_dmix_i8", plan(m * nq, GEMMA4_ATTN_SPLITS, 128), st,
                &mut kargs![q, kv, kn, cs, sn, po, pml, pos, mi, nqi, nki, splits, cb, mo, eps, from, sink, kt, lw])?;
        }
        if union {
            let list = score;
            let (qk, qk_block) = if m <= 8 { ("gemma4_u16_qk_w4", 128) } else { ("gemma4_u16_qk", 256) };
            let qk_plan = Gemma4LaunchPlan { grid: [4, 32, 4], block: qk_block, smem: 0 };
            let tiles = Gemma4LaunchPlan { grid: [4, 32, 4], block: 256, smem: 0 };
            k.launch("gemma4_u16_list", plan(4, 32, 256), st,
                &mut kargs![pos, tab, list, mi, from, sink, kt, lw])?;
            k.launch(qk, qk_plan, st,
                &mut kargs![q, kv, kn, cs, sn, pos, list, scores, invs, mi, eps])?;
            k.launch("gemma4_u16_pv", tiles, st,
                &mut kargs![kv, pos, list, scores, invs, po, pml, mi, from])?;
        } else {
            k.launch(gsparse, plan(m * nk, GEMMA4_ATTN_SPLITS, 256), st,
                &mut kargs![q, kv, kn, cs, sn, po, pml, pos, tab, nqi, nki, splits, cb, mo, eps, from, sink, kt, lw])?;
        }
        k.launch("gemma4_attn_dsparse_reduce_f32", plan(m * nq, 1, 128), st,
            &mut kargs![po, pml, out, pos, mi, nqi, hd, splits, from, sink, kt, lw, tiled])?;
    }
    Ok(())
}

impl<'d> Gemma4GpuExec<'d> {
    pub(super) fn tiled_decode(&self) -> bool {
        let c = &self.cfg;
        self.sdec.on && self.fitq2.is_some() && c.sliding_window == 1024
            && ((c.hidden_size == 5376 && c.n_heads == 32 && c.n_kv_global == 4 && c.n_kv_swa == 16)
                || (c.hidden_size == 3840 && c.n_heads == 16 && c.n_kv_global == 1 && c.n_kv_swa == 8))
    }

    /// KV를 위치 `w`부터 다시 쓴다: 그 타일부터 요약 무효.
    pub(super) fn sdec_invalidate(&mut self, w: usize) {
        self.sum_hi = self.sum_hi.min(w / TILE);
        for h in self.pf_sum_hi.iter() {
            h.set(h.get().min(w / TILE));
        }
    }

    /// 행 위치 `[first, last]`(연속 오름차순) 스텝의 경로를 정하고, 희소면 모자란 확정 타일 요약
    /// [완료, L0(last))를 그래프 밖에서 채운다.
    pub(super) fn sdec_prepare(&mut self, first: usize, last: usize) -> Result<SdecMode, String> {
        let Some(lay) = self.sdec_lay else { return Ok(SdecMode::Off) };
        let mode = self.sdec.mode(first, last);
        if !mode.on() {
            return Ok(mode);
        }
        let (lo, hi) = (self.sum_hi.max(self.sdec.sink_t), self.sdec.l0(last));
        if hi > lo {
            self.sdec_summarize(&lay, lo, hi)?;
            self.sum_hi = hi;
        }
        Ok(mode)
    }

    /// 전역 층마다 타일 [lo, hi)의 요약을 영속 버퍼에 쓴다(`gemma4_tile_sum_512`, 프리필 희소와 같은 커널·식).
    fn sdec_summarize(&self, lay: &SdecLayout, lo: usize, hi: usize) -> Result<(), String> {
        let base = self.sdec_buf.as_ref().ok_or("희소 디코드 버퍼 없음")?.as_raw();
        let nk = self.cfg.n_kv_global;
        let (cs, sn) = (self.aux_ptr(self.aux.global_cos), self.aux_ptr(self.aux.global_sin));
        let (t0, ldt, eps, alpha) = (lo as i32, lay.ldt as i32, self.eps, self.sdec.alpha);
        let mut gl = 0usize;
        for layer in self.layers.iter() {
            let binding = self.kv_layout.binding(layer.index).ok_or("KV 바인딩 없음")?;
            if !binding.kind.is_global() {
                continue;
            }
            let slot = self.kv_layout.slot(binding.slot).ok_or("KV 슬롯 없음")?;
            let (s, c) = lay.layer(gl, nk);
            let (sum, ssc) = (base + s + (lo * 1024) as u64, base + c + (lo * 4) as u64);
            let (kv, kn) = (self.kv_ptr(binding.offset), layer.attention.k_norm.ptr);
            let (cell, meta) = (slot.cell.cell_bytes as i32, slot.cell.meta_offset as i32);
            unsafe {
                self.kernels.launch(
                    "gemma4_tile_sum_512",
                    plan(hi - lo, nk, 128),
                    &self.stream,
                    &mut kargs![kv, kn, cs, sn, sum, ssc, t0, ldt, cell, meta, eps, alpha],
                )?;
            }
            gl += 1;
        }
        Ok(())
    }

    /// 전역 층 서수 `gl`의 희소 디코드 어텐션([`sdec_launch`]).
    #[allow(clippy::too_many_arguments)]
    pub(super) fn sdec_global(
        &self,
        gl: usize,
        q: u64,
        kv: u64,
        kn: u64,
        cs: u64,
        sn: u64,
        partial: (u64, u64),
        out: u64,
        pos: u64,
        m: usize,
        slot: &Gemma4KvSlotLayout,
        mixed: bool,
        allow_union: bool,
        reuse_tab: bool,
    ) -> Result<(), String> {
        let lay = self.sdec_lay.as_ref().ok_or("희소 디코드 레이아웃 없음")?;
        let base = self.sdec_buf.as_ref().ok_or("희소 디코드 버퍼 없음")?.as_raw();
        let nk = self.cfg.n_kv_global;
        let (s, c) = lay.layer(gl, nk);
        let ptrs = SdecPtrs {
            q, kv, kn, cs, sn, po: partial.0, pml: partial.1, out, pos,
            qq: base + lay.qq, qs: base + lay.qs, sum: base + s, ssc: base + c, score: base + lay.score, tab: base + lay.tab,
        };
        sdec_launch(&self.kernels, &self.stream, &ptrs, &self.sdec, m, self.cfg.n_heads, nk, lay.ldt, slot.cell.cell_bytes,
            slot.cell.meta_offset, self.eps, mixed, self.tiled_decode(), allow_union, reuse_tab, self.attention_pack())
    }

    /// MTP l3 Global 질의 1행(확정 KV 끝 위치 `p`)의 경로. 희소 구간이면 모자란 요약을 그래프 밖에서 채우고 `true`
    /// (타깃 마지막 Global 생산층의 영속 요약 재사용, 추가 VRAM 0). 정독 구간·`HD_EXACT_DECODE=1`이면 `false`.
    pub fn mtp_sparse_prepare(&mut self, p: usize) -> Result<bool, String> {
        Ok(self.sdec_prepare(p, p)? == SdecMode::Pure)
    }

    /// [`Self::mtp_sparse_prepare`]가 `true`인 스텝의 MTP l3 희소 어텐션. `q` = q_norm·RoPE 끝난 32헤드×512,
    /// `pos` = 확정 KV 끝 위치(디바이스 i32 1개). M=1은 합집합 없이 `hsparse_i8_g8` 직결(8워프·KV 1회 읽기)이며,
    /// `select=false`는 같은 라운드 j=0이 채운 `tab`을 재사용해 dq8·dscore·dtopk를 생략한다.
    pub fn mtp_sparse_global(&self, q: u64, pos: u64, out: u64, select: bool) -> Result<(), String> {
        let mut last = None;
        let mut gl = 0usize;
        for layer in self.layers.iter() {
            let b = self.kv_layout.binding(layer.index).ok_or("KV 바인딩 없음")?;
            if b.kind.is_global() {
                last = Some((gl, layer, b));
                gl += 1;
            }
        }
        let (gl, layer, b) = last.ok_or("MTP 희소: Global 층 없음")?;
        if !b.is_producer {
            return Err("MTP 희소: 마지막 Global 층이 KV 생산층이 아니다".into());
        }
        let slot = self.kv_layout.slot(b.slot).ok_or("KV 슬롯 없음")?;
        let (cs, sn) = (self.aux_ptr(self.aux.global_cos), self.aux_ptr(self.aux.global_sin));
        let partial = (self.aux_ptr(self.aux.attn_partial_o), self.aux_ptr(self.aux.attn_partial_ml));
        self.sdec_global(gl, q, self.kv_ptr(b.offset), layer.attention.k_norm.ptr, cs, sn, partial, out, pos, 1, slot, false,
            false, !select)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cfg_with(pairs: &[(&str, &str)]) -> SparseDecCfg {
        SparseDecCfg::parse(|k| pairs.iter().find(|(n, _)| *n == k).map(|(_, v)| v.to_string()))
    }

    #[test]
    fn env_defaults_and_switches() {
        let d = cfg_with(&[]);
        assert_eq!(d, SparseDecCfg { on: true, from: 8192, sink_t: 4, k_t: 64, lw: 1024, alpha: 0.25, agg: 3 });
        assert_eq!(cfg_with(&[("HD_SPARSE_DECODE_AGG", "z")]).agg, 2);
        assert_eq!(cfg_with(&[("HD_SPARSE_DECODE_AGG", "mass")]).agg, 0);
        assert_eq!(cfg_with(&[("HD_SPARSE_DECODE_AGG", "max")]).agg, 1);
        assert!(!cfg_with(&[("HD_EXACT_DECODE", "1")]).on);
        assert!(!cfg_with(&[("HD_SPARSE_DECODE", "off")]).on);
        assert!(cfg_with(&[("HD_EXACT_DECODE", "0")]).on);
        let c = cfg_with(&[("HD_SPARSE_DECODE_TOPK", "100"), ("HD_SPARSE_DECODE_LOCAL", "3"), ("HD_SPARSE_DECODE_ALPHA", "9")]);
        assert_eq!((c.k_t, c.lw, c.alpha), (4, VERIFY, 0.25));
    }

    /// MTP l3 희소 단문 검증 설정: FROM=64·LOCAL=16·SINK=32면 from=79, TOPK 2048은 후보 타일 전부를 고른다(키 전량 포함).
    #[test]
    fn mtp_short_sparse_config_covers_all_keys() {
        let sd = cfg_with(&[("HD_SPARSE_DECODE_FROM", "64"), ("HD_SPARSE_DECODE_LOCAL", "16"), ("HD_SPARSE_DECODE_SINK", "32")]);
        assert_eq!((sd.from, sd.sink_t, sd.lw), (2 * TILE + 15, 1, VERIFY));
        for p in [sd.from, 100, 300] {
            assert!(sd.sparse(p) && sd.nsel(p) == sd.l0(p) - sd.sink_t && sd.nv(p) == p + 1);
        }
    }

    #[test]
    fn geometry_sparse_from_and_selection_count() {
        let sd = cfg_with(&[("HD_SPARSE_DECODE_FROM", "0"), ("HD_SPARSE_DECODE_TOPK", "2048")]);
        // from은 후보 >= 1로 보정: (4+1)*32 + 1024 - 1.
        assert_eq!(sd.from, 5 * TILE + 1023);
        assert!(!sd.sparse(sd.from - 1) && sd.sparse(sd.from) && sd.nsel(sd.from) == 1);
        // 후보 <= k_t면 전부 선택(가상 키열 = [0, p]), 그 위로는 예산 고정.
        let full = (sd.sink_t + sd.k_t + 1) * TILE + sd.lw - 2;
        assert_eq!(sd.l0(full) - sd.sink_t, sd.k_t);
        assert_eq!(sd.nv(full), full + 1);
        for p in [full + 32, 131_071, 262_143] {
            let loc = p + 1 - sd.l0(p) * TILE;
            assert!((sd.lw..sd.lw + TILE).contains(&loc), "국소 {loc}");
            assert_eq!((sd.nsel(p), sd.nv(p)), (sd.k_t, (sd.sink_t + sd.k_t) * TILE + loc));
        }
        let late = cfg_with(&[]);
        assert!(!late.sparse(8191) && late.sparse(8192));
        assert!(!cfg_with(&[("HD_EXACT_DECODE", "1")]).sparse(262_143));
        assert_eq!(late.mode(100, 107), SdecMode::Off);
        assert_eq!(late.mode(8188, 8195), SdecMode::Mixed);
        assert_eq!(late.mode(9000, 9007), SdecMode::Pure);
        assert_eq!(late.mode(9000, 9000), SdecMode::Pure);
    }

    #[test]
    fn virtual_keys_cover_sink_selection_and_local_in_order() {
        let sd = cfg_with(&[("HD_SPARSE_DECODE_TOPK", "64"), ("HD_SPARSE_DECODE_SINK", "32"), ("HD_SPARSE_DECODE_LOCAL", "64"),
            ("HD_SPARSE_DECODE_FROM", "0")]);
        // 후보 <= k_t: 전부 선택이면 [0, p].
        let small = 150usize;
        assert!(sd.sparse(small) && sd.l0(small) - sd.sink_t <= sd.k_t);
        let all: Vec<i32> = (1..sd.l0(small) as i32).collect();
        assert!((0..sd.nv(small)).all(|v| sd.key_at(small, v, &all) == v));
        let p = 1000usize;
        assert!(sd.sparse(p));
        let tab = [7i32, 20];
        let keys: Vec<usize> = (0..sd.nv(p)).map(|v| sd.key_at(p, v, &tab)).collect();
        let mut want: Vec<usize> = (0..32).collect();
        want.extend(7 * 32..8 * 32);
        want.extend(20 * 32..21 * 32);
        want.extend(sd.l0(p) * 32..=p);
        assert_eq!(keys, want);
        // 정독 행은 항등.
        assert!((0..=100).all(|v| sd.key_at(100, v, &[]) == v));
    }

    fn cfg_31b() -> Gemma4GpuConfig {
        let globals = [5, 11, 17, 23, 29, 35, 41, 47, 53, 59];
        Gemma4GpuConfig {
            hidden_size: 5376,
            num_layers: 60,
            layer_is_global: (0..60).map(|i| globals.contains(&i)).collect(),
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

    #[test]
    fn layout_sizes_and_off_switch() {
        let mut cfg = cfg_31b();
        let lay = SdecLayout::new(&cfg, &cfg_with(&[])).expect("31B 256K 희소 버퍼");
        // 요약 10층 × 4헤드 × 8192타일 × 1 KiB = 320 MiB.
        assert_eq!(lay.ssc, 320 << 20);
        assert_eq!(lay.ldt, 8192);
        // + 스케일 1.25 MiB + 점수 16행×32헤드×8192타일 f32 16 MiB + 질의·선택표.
        assert!(lay.total < (340 << 20), "{}", lay.total);
        assert!(SdecLayout::new(&cfg, &cfg_with(&[("HD_EXACT_DECODE", "1")])).is_none());
        // 그룹 크기 미지원이면 끔.
        cfg.n_kv_global = 8;
        assert!(SdecLayout::new(&cfg, &cfg_with(&[])).is_none());
        cfg.n_kv_global = 4;
        // 최대 문맥에서도 희소가 안 켜지면 버퍼 0.
        cfg.max_ctx = 8192;
        assert!(SdecLayout::new(&cfg, &cfg_with(&[])).is_none());
    }

    #[test]
    fn score_variant_covers_pairs() {
        assert_eq!(dscore_launch(8, 8188, 4).unwrap().0, "gemma4_dscore_512_m1");
        assert_eq!(dscore_launch(64, 8188, 4).unwrap().0, "gemma4_dscore_512_m4");
        assert_eq!(dscore_launch(128, 8188, 1).unwrap().0, "gemma4_dscore_512_m8");
        assert_eq!(dscore_launch(16, 8188, 1).unwrap().1.grid, [128, 1, 1]);
        assert_eq!(dscore_launch(256, 10, 1).unwrap().0, "gemma4_dscore_512_m8");
        assert_eq!(dscore_launch(256, 10, 1).unwrap().1.grid[2], 2);
        assert!(dscore_launch(257, 10, 1).is_err());
    }

    /// 12B 공식 MTP(16헤드 / 전역 KV 1헤드 = 그룹 16): 희소 버퍼·점수·선택 커널 경로가 허용 형상이어야 한다.
    #[test]
    fn mtp_12b_global_group16_sparse_geometry() {
        let cfg = Gemma4GpuConfig {
            hidden_size: 3840, num_layers: 48,
            layer_is_global: (0..48).map(|i| (i + 1) % 6 == 0).collect(),
            head_dim_swa: 256, head_dim_global: 512, n_heads: 16, n_kv_swa: 8, n_kv_global: 1,
            attention_k_eq_v: true, sliding_window: 1024, num_kv_shared_layers: 0,
            is_moe: false, num_experts: 0, top_k: 0, moe_inter: 0, dense_inter: 15360,
            vocab_size: 262_144, max_ctx: 262_144, kv_is_int8: true,
        };
        let group = cfg.n_heads / cfg.n_kv_global;
        assert_eq!(group, 16);
        let lay = SdecLayout::new(&cfg, &cfg_with(&[])).expect("12B 그룹16 희소 레이아웃");
        assert!(lay.total > 0);
        // MTP l3 질의 1행 × 그룹 16 = 점수 쌍 16개, KV 헤드 1개.
        let (name, p) = dscore_launch(1 * group, 8192, 1).unwrap();
        assert_eq!(name, "gemma4_dscore_512_m1");
        assert_eq!(p.grid, [128, 1, 1]);
    }

    #[test]
    #[ignore = "SM86 GPU 필요"]
    fn gpu_tiled_decode_matches_ar_bitwise() {
        use crate::driver::CU_STREAM_NON_BLOCKING;
        use crate::gemma4_kernels::attn_partial_elems;
        let drv = CudaDriver::load().unwrap();
        drv.init().unwrap();
        let ctx = drv.primary_ctx_retain(0).unwrap();
        drv.ctx_set_current(ctx).unwrap();
        let kernels = Gemma4Kernels::load(&drv).unwrap();
        let st = drv.stream_create(CU_STREAM_NON_BLOCKING).unwrap();
        let upload = |data: &[u8]| {
            let b = drv.mem_alloc(data.len()).unwrap();
            st.memcpy_h2d_async(&b, data).unwrap();
            st.synchronize().unwrap();
            b
        };
        let mut state = 101u32;
        let mut rnd = || {
            state = state.wrapping_mul(1664525).wrapping_add(1013904223);
            (state >> 24) as u8
        };
        let kn = upload(&0x3f80u16.to_le_bytes().repeat(512));
        let cos = upload(&1f32.to_le_bytes().repeat(4112 * 64));
        let sin = upload(&0f32.to_le_bytes().repeat(4112 * 64));
        for (hd, nq, nk, cap, cell, meta) in [
            (256usize, 32usize, 16usize, 1087, 8320, 8192),
            (512, 32, 4, 4112, 2080, 2048),
            (256, 16, 8, 1087, 4160, 4096),
            (512, 16, 1, 4112, 528, 512),
        ] {
            let mut kv = vec![0u8; cap * cell];
            for c in kv.chunks_exact_mut(cell) {
                c[..meta].fill_with(&mut rnd);
                for b in c[meta..].chunks_exact_mut(2) {
                    b.copy_from_slice(&0x2000u16.to_le_bytes());
                }
            }
            let kv = upload(&kv);
            let row = nq * hd * 4;
            let q = upload(&(0..VERIFY * row / 4)
                .flat_map(|_| ((rnd() as i8) as f32 / 512.).to_le_bytes()).collect::<Vec<_>>());
            let (o, ml) = attn_partial_elems(VERIFY, nq, hd).unwrap();
            let po = drv.mem_alloc(o * 4).unwrap();
            let pml = drv.mem_alloc(ml * 4).unwrap();
            let out = drv.mem_alloc(VERIFY * row).unwrap();
            for start in [0i32, 27, 1018, 1084, 4091] {
                let pos = upload(&(start..start + VERIFY as i32).flat_map(i32::to_le_bytes).collect::<Vec<_>>());
                let run = |i: usize, m: usize| {
                    tiled_attention(&kernels, &st, q.as_raw() + (i * row) as u64, kv.as_raw(), kn.as_raw(),
                        cos.as_raw(), sin.as_raw(), (po.as_raw(), pml.as_raw()), out.as_raw(), pos.as_raw() + (4 * i) as u64,
                        m, nq, nk, hd, cap, cell as u64, meta as u64, 1e-6).unwrap();
                    let mut bytes = vec![0u8; m * row];
                    st.memcpy_d2h_async(&mut bytes, &out).unwrap();
                    st.synchronize().unwrap();
                    bytes
                };
                let ar: Vec<u8> = (0..VERIFY).flat_map(|i| run(i, 1)).collect();
                assert!(ar.iter().any(|x| *x != 0));
                for m in 2..=VERIFY {
                    assert!(run(0, m) == ar[..m * row], "D={hd} nq={nq} nk={nk} 위치={start} M={m}");
                }
            }
        }
    }

    /// 커널 단위 계약(SM86): ① 정독 행(희소 조건 밖·경계 혼합 묶음)은 기존 정독 커널과 비트 동일 ② 질의 A8이 CPU 재현과
    /// 같고 선택표가 CPU 질량 상위 k_t(f64 재현, 경계 동점 허용)와 일치 ③ 희소 출력이 같은 키 집합의 f64 참조와 일치
    /// ④ 검증 M=16 각 행이 같은 위치 M=1과 비트 동일. 그룹 8(31B·26B)과 16(12B) 모두.
    #[test]
    #[ignore = "SM86 GPU 필요"]
    fn gpu_sparse_decode_matches_reference_and_ar() {
        use crate::driver::CU_STREAM_NON_BLOCKING;
        use crate::gemma4_kernels::attn_partial_elems;
        use crate::gemma4_layout::kv_int8_meta_bytes;
        let driver = CudaDriver::load().expect("드라이버");
        driver.init().expect("init");
        let ctx = driver.primary_ctx_retain(0).expect("ctx");
        driver.ctx_set_current(ctx).expect("ctx bind");
        let k = Gemma4Kernels::load(&driver).expect("cubin");
        let stream = driver.stream_create(CU_STREAM_NON_BLOCKING).expect("stream");
        for (n_q, n_kv, agg) in [(16usize, 2usize, 3i32), (16, 1, 3), (16, 2, 2), (16, 2, 1), (16, 2, 0), (32, 4, 3)] {
            let mut st = 0x9e37_79b9_7f4a_7c15u64 ^ n_kv as u64;
            let mut rnd = move || {
                st ^= st << 13;
                st ^= st >> 7;
                st ^= st << 17;
                (st >> 11) as f64 / (1u64 << 53) as f64
            };
            let up = |bytes: &[u8]| {
                let b = driver.mem_alloc(bytes.len().max(256)).expect("alloc");
                stream.memcpy_h2d_async(&b, bytes).expect("h2d");
                b
            };
            let zeros = |n: usize| up(&vec![0u8; n]);
            let read = |b: &DeviceBuf<'_>, n: usize| -> Vec<u8> {
                let mut v = vec![0u8; n];
                stream.memcpy_d2h_async(&mut v, b).unwrap();
                stream.synchronize().unwrap();
                v
            };
            let f32s = |v: Vec<u8>| -> Vec<f32> { v.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect() };
            let i32s = |v: Vec<u8>| -> Vec<i32> { v.chunks_exact(4).map(|c| i32::from_le_bytes(c.try_into().unwrap())).collect() };
            let f32b = |v: &[f32]| -> Vec<u8> { v.iter().flat_map(|x| x.to_le_bytes()).collect() };

            let (hd, cap, eps) = (512usize, 4096usize, 1e-6f32);
            let g = n_q / n_kv;
            let sd = SparseDecCfg { on: true, from: 400, sink_t: 2, k_t: 8, lw: 128, alpha: 0.25, agg };
            let vec = n_kv * hd;
            let cell = vec + kv_int8_meta_bytes(vec) as usize;
            let mut kv = vec![0u8; cap * cell];
            let mut zf = vec![0f32; cap * vec];
            for row in 0..cap {
                let c = &mut kv[row * cell..(row + 1) * cell];
                let mut sc = [0f32; 16];
                for (b, s) in sc.iter_mut().enumerate().take(vec / 128) {
                    let m = (rnd() * 1024.0) as u32 & 1023;
                    let bits = ((-6 + 15) as u16) << 10 | m as u16;
                    c[vec + 2 * b..vec + 2 * b + 2].copy_from_slice(&bits.to_le_bytes());
                    *s = (1024 + m) as f32 / 1024.0 * 2f32.powi(-6);
                }
                for i in 0..vec {
                    let q = ((rnd() * 254.0) as i32 - 127) as i8;
                    c[i] = q as u8;
                    zf[row * vec + i] = q as f32 * sc[i / 128];
                }
            }
            let kn: Vec<f32> = (0..hd).map(|_| f32::from_bits((0.5 + rnd() as f32).to_bits() & 0xffff_0000)).collect();
            let knb: Vec<u8> = kn.iter().flat_map(|x| ((x.to_bits() >> 16) as u16).to_le_bytes()).collect();
            let ang: Vec<f32> = (0..cap * 64).map(|_| rnd() as f32 * 6.283_185).collect();
            let cosv: Vec<f32> = ang.iter().map(|a| a.cos()).collect();
            let sinv: Vec<f32> = ang.iter().map(|a| a.sin()).collect();
            let rows = VERIFY;
            let q: Vec<f32> = (0..rows * n_q * hd).map(|_| (rnd() as f32 - 0.5) * 0.5).collect();
            let (kv_d, q_d, kn_d) = (up(&kv), up(&f32b(&q)), up(&knb));
            let (cos_d, sin_d) = (up(&f32b(&cosv)), up(&f32b(&sinv)));
            let ldt = cap / TILE;
            let tiled = n_q == 32;
            let work = zeros(if tiled { ldt * 4 * 32 * 129 * 4 } else { 256 });
            let (sum_d, ssc_d) = (zeros(n_kv * ldt * 1024), zeros(n_kv * ldt * 4));
            let (qq_d, qs_d) = (zeros(rows * n_q * 1024), zeros(rows * n_q * 4));
            let (score_d, tab_d) = (zeros(rows * n_q * ldt * 4), zeros(rows * n_kv * sd.k_t * 4));
            let (po_n, pml_n) = attn_partial_elems(rows, n_q, hd).unwrap();
            let (po, pml) = (zeros(po_n * 4), zeros(pml_n * 4));
            let out = zeros(rows * n_q * hd * 4);
            let (kvp, knp, csp, snp) = (kv_d.as_raw(), kn_d.as_raw(), cos_d.as_raw(), sin_d.as_raw());

            // 요약: 이 시험에서 쓰는 최대 위치의 후보 타일 [sink, L0) 전부.
            let p_hi = 3000 + rows - 1;
            let (t0, nt) = (sd.sink_t, sd.l0(p_hi) - sd.sink_t);
            let (sum_t0, ssc_t0) = (sum_d.as_raw() + (t0 * 1024) as u64, ssc_d.as_raw() + (t0 * 4) as u64);
            let (t0i, ldti, celli, metai, alpha) = (t0 as i32, ldt as i32, cell as i32, vec as i32, sd.alpha);
            unsafe {
                k.launch("gemma4_tile_sum_512", plan(nt, n_kv, 128), &stream,
                    &mut kargs![kvp, knp, csp, snp, sum_t0, ssc_t0, t0i, ldti, celli, metai, eps, alpha]).unwrap();
            }
            let sums: Vec<i8> = read(&sum_d, n_kv * ldt * 1024).into_iter().map(|b| b as i8).collect();
            let sscale = f32s(read(&ssc_d, n_kv * ldt * 4));

            // 희소 경로 1회(행 i는 위치 p0+i, 질의 행 r0+i). 반환: (출력, 선택표, 질의 A8, 질의 스케일).
            let run = |p0: usize, m: usize, r0: usize| {
                let pos: Vec<u8> = (0..m).flat_map(|i| ((p0 + i) as i32).to_le_bytes()).collect();
                let pos_d = up(&pos);
                let ptrs = SdecPtrs {
                    q: q_d.as_raw() + (r0 * n_q * hd * 4) as u64, kv: kvp, kn: knp, cs: csp, sn: snp, po: po.as_raw(),
                    pml: pml.as_raw(), out: out.as_raw(), pos: pos_d.as_raw(), qq: qq_d.as_raw(), qs: qs_d.as_raw(),
                    sum: sum_d.as_raw(), ssc: ssc_d.as_raw(), score: score_d.as_raw(), tab: tab_d.as_raw(),
                };
                let mixed = sd.mode(p0, p0 + m - 1) == SdecMode::Mixed;
                sdec_launch(&k, &stream, &ptrs, &sd, m, n_q, n_kv, ldt, cell as u64, vec as u64, eps, mixed,
                    tiled, true, false, (work.as_raw(), work.len())).unwrap();
                (f32s(read(&out, m * n_q * hd * 4)), i32s(read(&tab_d, m * n_kv * sd.k_t * 4)),
                    read(&qq_d, m * n_q * 1024).into_iter().map(|b| b as i8).collect::<Vec<i8>>(), f32s(read(&qs_d, m * n_q * 4)))
            };
            let dense = |p0: usize, m: usize| {
                let pos: Vec<u8> = (0..m).flat_map(|i| ((p0 + i) as i32).to_le_bytes()).collect();
                let pos_d = up(&pos);
                if tiled {
                    tiled_attention(&k, &stream, q_d.as_raw(), kvp, knp, csp, snp, (po.as_raw(), pml.as_raw()), out.as_raw(),
                        pos_d.as_raw(), m, n_q, n_kv, hd, cap, cell as u64, vec as u64, eps).unwrap();
                } else {
                    k.attn_global_rawwk_decode_i8(&stream, q_d.as_raw(), kvp, knp, csp, snp, (po.as_raw(), pml.as_raw()), out.as_raw(),
                        pos_d.as_raw(), m, n_q, n_kv, cell as u64, vec as u64, eps).unwrap();
                }
                f32s(read(&out, m * n_q * hd * 4))
            };
            let bits = |a: &[f32], b: &[f32]| a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits());

            // ① 경계 혼합 묶음(앞 4행 정독, 뒤 12행 희소)의 정독 행 = 정독 커널 비트 동일.
            let edge = sd.from;
            assert!(!sd.sparse(edge - 1) && sd.sparse(edge) && sd.nsel(edge) < sd.k_t);
            let (mix, _, _, _) = run(edge - 4, VERIFY, 0);
            let dn = dense(edge - 4, VERIFY);
            assert!(bits(&mix[..4 * n_q * hd], &dn[..4 * n_q * hd]), "혼합 묶음 정독 행 불일치 g{g}");

            // ② ③ 희소 행.
            let p0 = 3000usize;
            let (got, tab, qq, qs) = run(p0, VERIFY, 0);
            for m in 0..VERIFY {
                let p = p0 + m;
                assert!(sd.sparse(p));
                let n = sd.l0(p) - sd.sink_t;
                let mut scs = vec![vec![0f64; n]; n_q];
                for h in 0..n_q {
                    let row = &q[(m * n_q + h) * hd..(m * n_q + h + 1) * hd];
                    let mx = row.iter().fold(1e-20f32, |a, &x| a.max(x.abs()));
                    let inv = 127.0 / mx;
                    let r = m * n_q + h;
                    for d in 0..hd {
                        let q8 = (row[d] * inv).round_ties_even() as i32;
                        assert_eq!((qq[r * 1024 + d] as i32, qq[r * 1024 + 512 + d] as i32), (q8, q8.abs()), "질의 A8 m{m} h{h} d{d}");
                    }
                    assert_eq!(qs[r].to_bits(), (mx / 127.0).to_bits());
                    let kvh = h / g;
                    for (i, sc) in scs[h].iter_mut().enumerate() {
                        let t = sd.sink_t + i;
                        let s = &sums[(kvh * ldt + t) * 1024..(kvh * ldt + t + 1) * 1024];
                        let acc: i32 = (0..1024).map(|j| qq[r * 1024 + j] as i32 * s[j] as i32).sum();
                        *sc = (acc as f32 * qs[r] * sscale[kvh * ldt + t]) as f64;
                    }
                }
                for kvh in 0..n_kv {
                    // 집계(f64): z = max_g (s-μ)/σ, mx = max_g (s-max_g), ms = Σ_g exp(s-max_g).
                    let (mut z, mut mx, mut ms) = (vec![f64::MIN; n], vec![f64::MIN; n], vec![0f64; n]);
                    for gi in 0..g {
                        let s = &scs[kvh * g + gi];
                        let (mean, top) = (s.iter().sum::<f64>() / n as f64, s.iter().copied().fold(f64::MIN, f64::max));
                        let dev = ((s.iter().map(|x| x * x).sum::<f64>() / n as f64 - mean * mean).max(0.0) + 1e-12).sqrt();
                        for i in 0..n {
                            z[i] = z[i].max((s[i] - mean) / dev);
                            mx[i] = mx[i].max(s[i] - top);
                            ms[i] += (s[i] - top).exp();
                        }
                    }
                    let got_t = &tab[(m * n_kv + kvh) * sd.k_t..(m * n_kv + kvh + 1) * sd.k_t];
                    assert!(got_t.windows(2).all(|w| w[0] < w[1]), "선택표 오름차순 m{m} kvh{kvh}");
                    let chosen: Vec<bool> = (0..n).map(|i| got_t.contains(&((sd.sink_t + i) as i32))).collect();
                    // 키 v의 상위 need개(여유 1e-4)가 선택에 들어 있는지: 경계보다 확실히 큰 원소는 반드시 선택.
                    let must = |v: &[f64], pool: &[bool], need: usize| {
                        let mut idx: Vec<usize> = (0..n).filter(|&i| pool[i]).collect();
                        idx.sort_by(|&a, &b| v[b].total_cmp(&v[a]));
                        let kth = v[idx[need - 1]];
                        for &i in &idx { if v[i] > kth + 1e-4 * kth.abs().max(1.0) { assert!(chosen[i], "확실한 상위 {i} 누락 m{m} kvh{kvh} agg{agg}"); } }
                        idx[..need].to_vec()
                    };
                    let all = vec![true; n];
                    match agg {
                        3 => {
                            let k1 = sd.k_t.div_ceil(2);
                            let first = must(&z, &all, k1);
                            let rest: Vec<bool> = (0..n).map(|i| !first.contains(&i)).collect();
                            must(&mx, &rest, sd.k_t - k1);
                        }
                        2 => { must(&z, &all, sd.k_t); }
                        1 => { must(&mx, &all, sd.k_t); }
                        _ => { must(&ms, &all, sd.k_t); }
                    }
                    // f64 참조(같은 가상 키열, 그룹 질의 헤드마다).
                    for gi in 0..g {
                        let h = kvh * g + gi;
                        let r = m * n_q + h;
                        let row = &q[r * hd..(r + 1) * hd];
                        let mut sc = Vec::new();
                        let mut vals = Vec::new();
                        for v in 0..sd.nv(p) {
                            let t = sd.key_at(p, v, got_t);
                            let z = &zf[t * vec + kvh * hd..t * vec + (kvh + 1) * hd];
                            let ms: f64 = z.iter().map(|&x| (x as f64).powi(2)).sum::<f64>() / hd as f64;
                            let iv = 1.0 / (ms + eps as f64).sqrt();
                            let mut kk: Vec<f64> = (0..hd).map(|d| z[d] as f64 * iv * kn[d] as f64).collect();
                            for i in 0..64 {
                                let (c, s) = (cosv[t * 64 + i] as f64, sinv[t * 64 + i] as f64);
                                let (a, b) = (kk[i], kk[i + 256]);
                                kk[i] = a * c - b * s;
                                kk[i + 256] = b * c + a * s;
                            }
                            sc.push((0..hd).map(|d| row[d] as f64 * kk[d]).sum::<f64>());
                            vals.push((0..hd).map(|d| z[d] as f64 * iv).collect::<Vec<f64>>());
                        }
                        let mx = sc.iter().copied().fold(f64::MIN, f64::max);
                        let zs: f64 = sc.iter().map(|x| (x - mx).exp()).sum();
                        let mut max_err = 0f64;
                        for d in 0..hd {
                            let w: f64 = vals.iter().zip(&sc).map(|(v, s)| (s - mx).exp() / zs * v[d]).sum();
                            max_err = max_err.max((got[r * hd + d] as f64 - w).abs());
                        }
                        // f16 텐서코어(K·V·P 반정밀, f32 누산) 허용 오차.
                        assert!(max_err < 5e-3, "희소 출력 m{m} h{h} err {max_err:.3e} g{g}");
                    }
                }
            }
            // ④ 검증 M=8의 각 행 = 같은 위치 M=1(AR) 비트 동일(출력·선택표).
            for m in 0..VERIFY {
                let (one, t1, _, _) = run(p0 + m, 1, m);
                assert!(bits(&one, &got[m * n_q * hd..(m + 1) * n_q * hd]), "AR != 검증 행 {m} g{g}");
                assert_eq!(&t1[..], &tab[m * n_kv * sd.k_t..(m + 1) * n_kv * sd.k_t]);
            }
            eprintln!("희소 디코드 커널(그룹 {g}): 정독 행 비트 동일·선택표·f64 참조 일치·AR == 검증 비트 동일");
        }
    }
}
