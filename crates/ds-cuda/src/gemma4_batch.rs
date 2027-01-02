//! 청크 투영과 검증 공용 버퍼. 언팩·전문가 정렬·검증 로짓은 수명이 겹치지 않는다.
use super::*;
use crate::gemma4_kernels::Gemma4LaunchPlan;
use crate::gemma4_layout::Gemma4KvSlotLayout;
use crate::gemma4_weights::Gemma4MlpGpu;
use crate::qwen4_fitq_gpu::QWEN4_PREFILL_STEM;
use crate::qwen4_cublas::CublasF16;
use crate::qwen4_gpu_exec::kargs;

pub(super) struct Batch<'d> {
    pub(super) work: DeviceBuf<'d>,
    #[cfg(test)]
    pub(super) global_pack_tiles: usize,
    /// 시험용: 후보가 k 이하여도 희소 커널(전부 선택)을 실행해 완전 정독과 비트 비교한다.
    #[cfg(test)]
    pub(super) sparse_force: bool,
    pub(super) pfa: PfAttnCfg,
    pf: Option<(Gemma4Kernels<'d>, CublasF16)>,
    exact: Option<(Gemma4Kernels<'d>, crate::cublas_bf16::CublasBf16)>,
}

/// HD-PF-2000 청크 프리필 어텐션 설정(실행기 생성 시 환경 변수를 1회 읽는다).
/// - `HD_EXACT_PREFILL=1`: 66fcfb17 경로(SWA·전역 hi/lo 2-pass, 전역 완전 정독 스트리밍).
/// - `HD_PF_1PASS=0`이면 2-pass, `HD_SPARSE=0`이면 전역 완전 정독.
/// - `HD_SPARSE` 미지정 시 멀티-KV 전역(`n_kv_global >= 4`, 예: 31B)만 희소(A안) 기본,
///   단일/이중-KV(`12B` `nk=1` MQA·`26B-A4B` `nk=2`)는 전역 완전 정독 기본(장문 정확도 우선).
/// - 전역 희소: 청크 시작 ≥ `HD_SPARSE_FROM`이면 싱크 `HD_SPARSE_SINK`키 + 선택 `HD_SPARSE_TOPK`키(32키 타일)
///   + 국소 `HD_SPARSE_LOCAL`키 + 청크 자신만 본다. 선택은 표본 `HD_SPARSE_SAMPLE`행 × 그룹 질의의 거친 질량
///   (q·중앙 + `HD_SPARSE_ALPHA`·|q|·반경), 프롬프트 마지막 청크의 끝 `HD_SPARSE_TAIL`행은 전체 키를 정독한다.
///   KV 캐시는 그대로 전량 저장된다(디코드·검증의 장문 희소는 `gemma4_sparse_dec`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PfAttnCfg {
    /// `HD_EXACT_PREFILL=1`: 66fcfb17 경로(2-pass·완전 정독·고정 크기 청크 분할).
    pub exact: bool,
    pub one: bool,
    pub sparse: bool,
    pub from: usize,
    pub sink_tiles: usize,
    pub local: usize,
    pub topk_tiles: usize,
    pub sample: usize,
    pub tail: usize,
    pub alpha: f32,
    /// 행 블록 크기(0이면 `HD_SPARSE_V1=1` 기존 청크 전역 경로).
    pub qblk: usize,
    /// 전역 층 순서(0..)별 희소 적용 비트마스크(기본 전 층). 진단용 `HD_SPARSE_GL`.
    pub gl_mask: u64,
    /// 전역 층 순서(0..)별 마지막 청크 정독 꼬리 적용 비트마스크(기본 전 층). `HD_TAIL_GL`.
    pub tail_gl_mask: u64,
}

impl PfAttnCfg {
    pub fn from_env(n_kv_global: usize) -> Self {
        let var = |k: &str| std::env::var(k).ok().map(|v| v.trim().to_ascii_lowercase());
        let num = |k: &str, d: usize| var(k).and_then(|v| v.parse::<usize>().ok()).unwrap_or(d);
        let off = |k: &str| matches!(var(k).as_deref(), Some("0" | "off" | "false"));
        let exact = matches!(var("HD_EXACT_PREFILL").as_deref(), Some("1" | "on" | "true"));
        let alpha = var("HD_SPARSE_ALPHA").and_then(|v| v.parse::<f32>().ok())
            .filter(|a| a.is_finite() && (0.0..=4.0).contains(a)).unwrap_or(0.25);
        let (sink_tiles, local) = (num("HD_SPARSE_SINK", 128).div_ceil(32), num("HD_SPARSE_LOCAL", 1024));
        let v1 = matches!(var("HD_SPARSE_V1").as_deref(), Some("1" | "on" | "true"));
        let qblk_raw = num("HD_SPARSE_QBLK", 0);
        let topk_tiles = num("HD_SPARSE_TOPK", if qblk_raw == 0 { 4096 } else { 2048 }).div_ceil(32).max(1);
        let qblk = if v1 || qblk_raw == 0 { 0 } else { qblk_raw.div_ceil(16) * 16 };
        let parse_mask = |k: &str| var(k)
            .and_then(|v| v.parse::<u64>().ok().or_else(|| u64::from_str_radix(&v, 16).ok()))
            .unwrap_or(u64::MAX);
        let (gl_mask, tail_gl_mask) = (parse_mask("HD_SPARSE_GL"), parse_mask("HD_TAIL_GL"));
        Self {
            exact,
            one: !exact && !off("HD_PF_1PASS"),
            sparse: sparse_default(n_kv_global, exact, var("HD_SPARSE").as_deref()),
            // 기본: 청크 시작이 행당 키 예산(싱크 + 선택 + 국소 = 3,200)을 넘어 희소가 정독보다 싸지는 지점.
            from: num("HD_SPARSE_FROM", (sink_tiles + topk_tiles) * 32 + local),
            sink_tiles,
            local,
            topk_tiles,
            sample: num("HD_SPARSE_SAMPLE", if qblk == 0 { 512 } else { 256 }).clamp(1, 8192),
            tail: num("HD_SPARSE_TAIL", if qblk == 0 { 4096 } else { 256 }),
            alpha,
            qblk,
            gl_mask,
            tail_gl_mask,
        }
    }
}

/// 전역 프리필 희소 여부: 미지정이면 `n_kv_global >= 4`(예: 31B)=true, `12B(nk=1)`·`26B(nk=2)`=false, 명시 시 `0/off/false`만 끈다.
fn sparse_default(n_kv_global: usize, exact: bool, raw: Option<&str>) -> bool {
    if exact {
        return false;
    }
    match raw {
        Some("0" | "off" | "false") => false,
        Some(_) => true,
        None => n_kv_global >= 4,
    }
}

/// 청크 1-Pass FFN(`gemma4_gu_a8*`) 적용 가능 여부와 커널 변형(가중치·`HD_FFN_FUSE`만으로 판정).
pub(super) fn ffn_fusable_mlp(mlp: &Gemma4MlpGpu) -> Option<(&'static str, u32)> {
    let (g, u, dn) = (&mlp.gate_proj, &mlp.up_proj, &mlp.down_proj);
    let direct = |d: &FitqMatDesc| match d.kind {
        Gemma4LinearKind::Packed(_) | Gemma4LinearKind::Fitq2(_) => true,
        Gemma4LinearKind::Plain8 => plain_blocks(d) == 1,
        Gemma4LinearKind::ExactBf16 => false,
    };
    let k = dn.k;
    let ok = std::env::var("HD_FFN_FUSE").as_deref() != Ok("0")
        && direct(g)
        && direct(u)
        && direct(dn)
        && shares_rotated_input(g, u)
        && (g.rot_out, u.rot_out, g.n, u.n) == (128, 128, k, k)
        && dn.sign_in != 0;
    let (name, threads) = ok.then(|| gu_a8_variant(k, dn.rot_in)).flatten()?;
    if matches!(g.kind, Gemma4LinearKind::Fitq2(_)) {
        return Some(("gemma4_gu_a8_w32_v2", 1024));
    }
    Some((name, threads))
}

/// `G4Pack<D>` 한 타일(32키 × KV 헤드 1개) 바이트: K·V s8 + 128열별 f32 스케일.
const fn pack_tile_bytes(hd: usize) -> usize {
    32 * (2 * hd + hd / 128 * 8)
}

fn plain_blocks(d: &FitqMatDesc) -> usize {
    if d.kind == Gemma4LinearKind::Plain8 && d.rot_in == 1 && d.k % 64 == 0 {
        d.k / 64
    } else {
        1
    }
}

/// 블록별 스크리닝 표본 수: B=ceil(m/qblk), 블록당 spb = ceil(sample/B)(1..64).
fn sparse_block_shape(pfa: &PfAttnCfg, m: usize) -> (usize, usize) {
    let qblk = pfa.qblk.max(16);
    let b = m.div_ceil(qblk).max(1);
    // 블록당 표본 수는 최대 청크(4096행) 블록 수 기준으로 고정해 짧은 청크 꼬리 블록의
    // 표본 과다·중복 가중을 막는다.
    let full_b = 4096usize.div_ceil(qblk).max(1);
    let spb = pfa.sample.div_ceil(full_b).clamp(1, 512);
    (b, spb)
}

/// 커널이 헤드별로 유지하는 후보 상위 개수.
const SPARSE_KPH: usize = 16;

/// 희소 프리필 버퍼 크기(실제 타일 수 기준). `sparse_global`(V1·블록별)과
/// `sparse_global_work_bytes`가 공유하는 단일 진실 원천.
/// 반환: [pack, sum, ssc, qsm, qsc, lg, mxq, score, tab, topsc, topidx].
fn sparse_layout_sizes(
    cfg: &Gemma4GpuConfig,
    pfa: &PfAttnCfg,
    m: usize,
    n_cand: usize,
    nloc: usize,
    v2: bool,
) -> [usize; 11] {
    let nk = cfg.n_kv_global;
    let npre = pfa.sink_tiles + pfa.topk_tiles;
    let g = cfg.n_heads / nk;
    let tile = pack_tile_bytes(512);
    let t_pad = n_cand.next_multiple_of(32);
    let al = |x: usize| x.next_multiple_of(256);
    let (b, spb, mq) = if v2 {
        let (b, spb) = sparse_block_shape(pfa, m);
        (b, spb, (b * spb * g).next_multiple_of(4))
    } else {
        (1, 0, (pfa.sample.min(m) * g).next_multiple_of(4))
    };
    let pack_tiles = if v2 { b * npre + nloc } else { npre + nloc };
    let tab_entries = nk * b * npre;
    let score_entries = if v2 { nk * b * g * t_pad } else { nk * t_pad };
    let top_entries = if v2 { nk * b * g * SPARSE_KPH } else { 0 };
    let _ = spb;
    [
        al(pack_tiles * nk * tile),
        al(nk * t_pad * 1024),
        al(nk * t_pad * 4),
        al(nk * mq * 1024),
        al(nk * mq * 4),
        al(nk * mq * t_pad * 4),
        al(nk * mq * 4),
        al(score_entries * 4),
        al(tab_entries * 4),
        al(top_entries * 4),
        al(top_entries * 4),
    ]
}

/// `sparse_global` 버퍼 크기(현재 설정 경로).
fn sparse_global_sizes(
    cfg: &Gemma4GpuConfig,
    pfa: &PfAttnCfg,
    m: usize,
    n_cand: usize,
    nloc: usize,
) -> [usize; 11] {
    sparse_layout_sizes(cfg, pfa, m, n_cand, nloc, pfa.qblk > 0)
}

/// `cfg.max_ctx` 문맥의 `rows`행 청크에서 전역 희소 프리필이 요구하는 최대 버퍼 합.
pub(super) fn sparse_global_work_bytes(cfg: &Gemma4GpuConfig, rows: usize, pfa: &PfAttnCfg) -> usize {
    let m = rows.max(1);
    let start = cfg.max_ctx.saturating_sub(m);
    let lw = pfa.local.max(1);
    let l0 = |p0: usize| (p0 + 1).saturating_sub(lw) / 32;
    let n_cand = l0(start + ((m - 1) & !15)).saturating_sub(pfa.sink_tiles).max(1);
    let first_l = l0(start) * 32;
    let last_key = start + m - 1;
    let nloc = if last_key >= first_l { (last_key - first_l) / 32 + 1 } else { 1 };
    sparse_global_sizes(cfg, pfa, m, n_cand, nloc).iter().sum()
}

impl<'d> Batch<'d> {
    pub(super) fn new(
        drv: &'d CudaDriver,
        w: &Gemma4GpuWeights<'d>,
        cfg: &Gemma4GpuConfig,
        rows: usize,
        chunk: bool,
    ) -> Result<Self, String> {
        let bytes = work_bytes(w, cfg, rows, chunk)?;
        let pf = if chunk {
            Some((
                Gemma4Kernels::load_module(drv, QWEN4_PREFILL_STEM)?,
                CublasF16::load()?,
            ))
        } else {
            None
        };
        // recon_guard로 승격된 대형 BF16 투영에만 연산 핸들을 추가한다.
        let exact = if chunk && w.mapped_embed.is_some() && w.layers.iter().any(|l| {
            let a = &l.attention;
            [&a.q_proj, &a.k_proj, &a.o_proj, &l.mlp.gate_proj, &l.mlp.up_proj, &l.mlp.down_proj]
                .into_iter().chain(a.v_proj.iter()).any(|d| d.kind == Gemma4LinearKind::ExactBf16)
        }) {
            Some((Gemma4Kernels::load_module(drv, "dflash2")?,
                crate::cublas_bf16::CublasBf16::load().map_err(|e| e.to_string())?))
        } else {
            None
        };
        Ok(Self {
            exact,
            work: drv.mem_alloc(bytes).map_err(|e| e.to_string())?,
            #[cfg(test)]
            global_pack_tiles: usize::MAX,
            #[cfg(test)]
            sparse_force: false,
            pfa: PfAttnCfg::from_env(cfg.n_kv_global),
            pf,
        })
    }

    /// 청크 프리필용 cuBLAS(FP16 GEMM) 핸들을 적재했는가(`/health` `cublas`).
    pub(super) fn has_cublas(&self) -> bool {
        self.pf.is_some()
    }
}

/// 공용 작업 공간 크기: 검증 로짓, 청크면 가중치 언팩·어텐션 팩·MoE 계획 영역 중 최대.
/// gate_up이 전역 희소 프리필 요구량보다 작은 모델(26B)만 work를 그만큼 키운다.
pub(super) fn work_bytes(
    w: &Gemma4GpuWeights<'_>,
    cfg: &Gemma4GpuConfig,
    rows: usize,
    chunk: bool,
) -> Result<usize, String> {
    let bytes = work_bytes_base(w, cfg, rows, chunk)?;
    if !chunk {
        return Ok(bytes);
    }
    let pfa = PfAttnCfg::from_env(cfg.n_kv_global);
    let sparse_need = sparse_global_work_bytes(cfg, rows, &pfa);
    let gate_up_bytes = rows * 2 * cfg.dense_inter * 4;
    Ok(if gate_up_bytes < sparse_need { bytes.max(sparse_need) } else { bytes })
}

/// 기존 작업 공간 계산(희소 프리필 버퍼 확장 제외).
fn work_bytes_base(
    w: &Gemma4GpuWeights<'_>,
    cfg: &Gemma4GpuConfig,
    rows: usize,
    chunk: bool,
) -> Result<usize, String> {
    let mut bytes = VERIFY * cfg.vocab_size * 4;
    if chunk {
        // G4Pack 한 행은 K/V s8과 각 128열별 f32 스케일을 갖는다.
        // 전역 팩은 최소 16K까지 확보하고, 긴 문맥에서는 같은 공간을 순차 재사용한다.
        let global = cfg.max_ctx.min(16384).next_multiple_of(32) * cfg.n_kv_global;
        let swa = (cfg.sliding_window + rows - 1).next_multiple_of(32) * cfg.n_kv_swa;
        bytes = bytes.max(65536).max(global * 1056).max(swa * 528);
        if cfg.is_moe {
            // grouped_moe 계획 영역: 카운터 3 KiB + 작업 목록 + nwl + 정렬 슬롯(8M개).
            let jobs = (rows * 8).div_ceil(64) + cfg.num_experts;
            bytes = bytes.max(3072 + (jobs * 16).next_multiple_of(256) + 256 + rows * 32);
        }
        for l in &w.layers {
            let a = &l.attention;
            for d in [
                &a.q_proj,
                &a.k_proj,
                &a.o_proj,
                &l.mlp.gate_proj,
                &l.mlp.up_proj,
                &l.mlp.down_proj,
            ]
            .into_iter()
            .chain(a.v_proj.iter())
            {
                let mut size = d.n.checked_mul(d.k).ok_or("언팩 크기 초과")?;
                if plain_blocks(d) > 1 {
                    size =
                        d.n.checked_mul(rows * 4)
                            .and_then(|v| v.checked_mul(plain_blocks(d)))
                            .and_then(|v| v.checked_add(size))
                            .ok_or("K64 부분합 크기 초과")?;
                }
                bytes = bytes.max(size);
            }
        }
    }
    Ok(bytes)
}

/// 1-Pass FFN 커널과 CTA 스레드 수: 워프당 128열 묶음이 8개 이하(레지스터 64개)가 되는 작은 CTA 우선.
/// 회전 블록(rot)이 워프를 넘지 않도록 블록 단위로 워프에 배분한다.
fn gu_a8_variant(k: usize, rot: usize) -> Option<(&'static str, u32)> {
    if !(rot.is_power_of_two() && (128..=1024).contains(&rot) && k % rot == 0) {
        return None;
    }
    let (nb, gpb) = (k / rot, rot / 128);
    [("gemma4_gu_a8", 512u32), ("gemma4_gu_a8_w32", 1024)]
        .into_iter()
        .find(|&(_, nt)| nb.div_ceil(nt as usize / 32) * gpb <= 8)
}

/// [`lookup_embed_scaled`]의 파일 읽기 부분: u8 행을 채우고 f16 행 스케일 비트를 돌려준다.
fn read_embed_raw(file: &mut (impl Read + Seek), t: &Gemma4EmbedTable, token: u32, row: &mut [u8]) -> Result<u16, String> {
    let r = token as usize;
    if r >= t.rows || row.len() != t.cols {
        return Err(format!("embed token_id {r} >= rows {} 또는 행 길이 불일치", t.rows));
    }
    let mut s = [0u8; 2];
    file.seek(SeekFrom::Start(t.scale_abs + 2 * r as u64))
        .and_then(|_| file.read_exact(&mut s))
        .and_then(|_| file.seek(SeekFrom::Start(t.u8_abs + (r * t.cols) as u64)))
        .and_then(|_| file.read_exact(row))
        .map_err(|e| format!("embed 읽기 실패: {e}"))?;
    Ok(u16::from_le_bytes(s))
}

/// 커스텀 SM86 GEMM 사용 여부: `HD_CUSTOM_GEMM`(기본 1, `0`이면 기존 cuBLAS + 에필로그·`gu_a8` 경로로 즉시 복귀).
fn custom_gemm_on() -> bool {
    std::env::var("HD_CUSTOM_GEMM").as_deref() != Ok("0")
}

/// 커스텀 GEMM 동적 smem(3단 × 24 KiB, `g4gemm::SMEM_BIG`·`SMEM_GU`와 같은 값).
const CUSTOM_GEMM_SMEM: u32 = 3 * 24 * 1024;

/// 선형층 i32→f32 융합 GEMM 커널·CTA 행 수(`HD_CUSTOM_GEMM` + 형상 계약 + S1 실측 승리 형상만).
/// 긴 K(> 4096: 12B down·o(8192), 31B 전 선형층)는 cuBLAS가 빠르므로 제외한다.
fn custom_linear_kernel(m: usize, n: usize, k: usize) -> Option<(&'static str, usize, u32)> {
    if !(custom_gemm_on() && m >= 128 && n % 128 == 0 && k % 64 == 0 && k <= 4096) {
        return None;
    }
    Some(if m >= 256 {
        ("gemma4_gemm_s8_epi_f32_256x128", 256, CUSTOM_GEMM_SMEM)
    } else {
        ("gemma4_gemm_s8_epi_f32", 128, 0)
    })
}

/// 청크 FFN 2패스 융합(`gemma4_gemm_gu_128x128` + `gemma4_gu_a8_fin`) 형상 계약: FITQ2·down rot_in 128·
/// K2 레지스터 보관 상한(K_ffn ≤ 24576).
fn custom_gu_ok(m: usize, k_ffn: usize, hidden: usize, rot: usize) -> bool {
    custom_gemm_on() && m >= 128 && m % 128 == 0 && k_ffn % 128 == 0 && k_ffn <= 24576 && hidden % 64 == 0 && rot == 128
}

fn plan(x: usize, y: usize, block: u32) -> Gemma4LaunchPlan {
    Gemma4LaunchPlan {
        grid: [x as u32, y as u32, 1],
        block,
        smem: 0,
    }
}

impl<'d> Gemma4GpuExec<'d> {
    fn row_a8(
        &self,
        x: u64,
        sign: u64,
        rot: usize,
        k: usize,
        m: usize,
    ) -> Result<(u64, u64, u64), String> {
        if k % 32 != 0 {
            return Err(format!("A8 K={k}는 32의 배수가 아님"));
        }
        let (q, sx) = self.a8_ptrs();
        let sq = sx + (m * 4) as u64;
        let (src, rot) = if k > 8192 && rot > 1 {
            if (m * k * 4) as u64 > self.aux.lin_rot_in.bytes {
                return Err(format!("row_a8 rht_in {m}x{k} > lin_rot_in {} B", self.aux.lin_rot_in.bytes));
            }
            let dst = self.aux_ptr(self.aux.lin_rot_in);
            self.qwen.rht_in(&self.stream, x, sign, dst, m, k, rot)?;
            (dst, 1)
        } else {
            (x, rot)
        };
        let (ki, ri, scale) = (k as i32, rot as i32, 1.0f32 / (rot as f32).sqrt());
        let v2 = i32::from(self.fitq2.is_some());
        let mut a = kargs![src, sign, q, sx, sq, ki, ri, scale, v2];
        let mut launch = plan(m, 1, 256);
        if rot > 1 {
            launch.smem = (4 * k) as u32;
        }
        unsafe {
            self.kernels
                .launch("gemma4_row_a8", launch, &self.stream, &mut a)?;
        }
        Ok((q, sx, sq))
    }

    /// `pre`가 있으면 첫 선형(과 회전 입력을 공유하는 뒤 선형)은 그 A8을 쓴다([`Self::residual_norm_a8`]).
    pub(super) fn chunk_linears(
        &self,
        x: u64,
        items: &[(&FitqMatDesc, u64)],
        m: usize,
        pre: Option<(u64, u64, u64)>,
    ) -> Result<(), String> {
        let st = &self.stream;
        let mut prev = None;
        let mut quant = (0, 0, 0);
        if let (Some(p), Some(&(first, _))) = (pre, items.first()) {
            quant = p;
            prev = Some(first);
        }
        for (idx, &(d, y)) in items.iter().enumerate() {
            let (n, k, data) = (d.n, d.k, d.data);
            if d.kind == Gemma4LinearKind::ExactBf16 {
                if let Some((cast, cb)) = &self.batch.exact {
                    // 원본 BF16 가중치 + BF16 입력, f32 누산 및 출력. AR·Verify는 공용 GEMV 유지.
                    let tmp = self.aux_ptr(self.aux.lin_rot_in);
                    if (m * k * 2) as u64 > self.aux.lin_rot_in.bytes {
                        return Err(format!("{}: BF16 입력 {m}x{k} > lin_rot_in {} B", d.name, self.aux.lin_rot_in.bytes));
                    }
                    let len = i32::try_from(m * k).map_err(|_| "BF16 변환 길이 초과")?;
                    unsafe {
                        cast.launch("dflash_f32_to_bf16_kernel", plan((m * k).div_ceil(256), 1, 256),
                            st, &mut kargs![x, tmp, len])?;
                        cb.gemm_bf16_row_nt(m, n, k, tmp as *const u8, data as *const u8,
                            y as *mut u8, true, st.handle()).map_err(|e| e.to_string())?;
                    }
                } else if n % 32 == 0 && k % 32 == 0 && y % 16 == 0 {
                    let (mi, ni, ki) = (m as i32, n as i32, k as i32);
                    unsafe {
                        self.kernels.launch(
                            "gemma4_bf16_gemm",
                            plan(n.div_ceil(128), m.div_ceil(32), 256),
                            st,
                            &mut kargs![x, data, y, mi, ni, ki],
                        )?;
                    }
                } else {
                    self.qwen.gemv_bf16(st, x, data, y, m, n, k)?;
                }
                continue;
            }
            let blocks = plain_blocks(d);
            let given = idx == 0 && pre.is_some();
            if !given && !prev.is_some_and(|p| shares_rotated_input(p, d)) {
                quant = self.row_a8(x, d.sign_in, d.rot_in, k / blocks, m * blocks)?;
                prev = Some(d);
            }
            self.chunk_linear_q(d, quant, y, m)?;
        }
        Ok(())
    }

    /// 가중치를 공용 작업 공간에 s8로 풀고 에필로그 상수 (unit, corr)를 돌려준다.
    fn unpack_s8(&self, d: &FitqMatDesc) -> Result<(f32, f32), String> {
        self.unpack_s8_to(d, self.batch.work.as_raw())
    }

    /// [`Self::unpack_s8`]를 임의 목적지(`n·k` B, 16 B 정렬)에 쓴다.
    fn unpack_s8_to(&self, d: &FitqMatDesc, w: u64) -> Result<(f32, f32), String> {
        let (pf, _) = self.batch.pf.as_ref().ok_or("청크 비활성")?;
        let (st, data) = (&self.stream, d.data);
        match d.kind {
            Gemma4LinearKind::Fitq2(code) => {
                let (kernels, _) = self.fitq2.as_ref().ok_or("FITQ2 커널 누락")?;
                kernels.unpack_s8_fast(st, data, w, d.n as u32, d.k as u32, code)?;
                let centre = ds_core::fitq2_pack::FqCode::from_code_id(code).map_or(0., |c| c.centre_s8());
                Ok((d.unit, -centre))
            }
            Gemma4LinearKind::Packed(t) => {
                let ki = d.k as i32;
                unsafe {
                    pf.launch(
                        &format!("pf_unpack_s8_{}", t.code()),
                        plan(d.n / 16, d.k.div_ceil(256), 256),
                        st,
                        &mut kargs![data, w, ki],
                    )?;
                }
                let corr = match t {
                    FitqTier::T2 | FitqTier::T2p5 | FitqTier::T3 => 128.0f32 - 32347.0 / 256.0,
                    FitqTier::T3p5 => 0.0,
                    _ => -0.5,
                };
                Ok((d.unit, corr))
            }
            Gemma4LinearKind::Plain8 => {
                let ng = (d.n * d.k / 32) as i32;
                unsafe {
                    pf.launch(
                        "pf_unpack_s8_p8",
                        plan((ng as usize).div_ceil(256), 1, 256),
                        st,
                        &mut kargs![data, w, ng],
                    )?;
                }
                Ok((1.0, 0.0))
            }
            Gemma4LinearKind::ExactBf16 => Err(format!("{}: s8 언팩 대상 아님", d.name)),
        }
    }

    /// 양자화된 입력 (xq, sx, sq)로 선형 1개: 언팩 → cuBLAS INT8 → 에필로그·역회전.
    fn chunk_linear_q(
        &self,
        d: &FitqMatDesc,
        quant: (u64, u64, u64),
        y: u64,
        m: usize,
    ) -> Result<(), String> {
        let (pf, cb) = self.batch.pf.as_ref().ok_or("청크 비활성")?;
        let st = &self.stream;
        let (n, k, sr) = (d.n, d.k, d.s_row);
        let (xq, sx, sq) = quant;
        let blocks = plain_blocks(d);
        let w = self.batch.work.as_raw();
        let (unit, corr) = self.unpack_s8(d)?;
        // GEMM의 남는 행은 사용자 KV에 들어가지 않는다. 회전 출력 공간은 항상 4행 단위.
        let dst = self.aux_ptr(self.aux.lin_rot_out);
        if (m.next_multiple_of(4) * n * 4) as u64 > self.aux.lin_rot_out.bytes {
            return Err(format!("{}: 역회전 임시 {m}x{n} > lin_rot_out {} B", d.name, self.aux.lin_rot_out.bytes));
        }
        let ni = n as i32;
        if let Some(p) = d.binding() {
            if let Some((name, bm, smem)) = custom_linear_kernel(m, n, k).filter(|_| p.rot_out != 64) {
                // SM86 IMMA GEMM + 에필로그 융합(i32 중간 버퍼 없음, 출력 비트 동일). `HD_CUSTOM_GEMM=0`이면 cuBLAS 경로.
                let (signs, mi, nu, ku) = (p.out_signs, m as u32, n as u32, k as u32);
                let (code, unit_p, rot) = (p.code_id, p.unit, p.rot_out);
                let mut lp = plan((n / 128) * m.div_ceil(bm), 1, 256);
                lp.smem = smem;
                unsafe {
                    self.kernels.launch(
                        name,
                        lp,
                        st,
                        &mut kargs![xq, w, y, sx, sq, sr, signs, mi, nu, ku, code, unit_p, rot],
                    )?;
                }
                return Ok(());
            }
            // 4행 패딩이 있으면 임시 버퍼에서 실제 행만 내보낸다.
            let acc = if m % 4 == 0 { y } else { dst };
            unsafe { cb.gemm_i8_nt(m.next_multiple_of(4), n, k, xq, w, acc, st.handle())?; }
            let (kernels, _) = self.fitq2.as_ref().ok_or("FITQ2 커널 누락")?;
            return kernels.i32_epilogue_f32(st, acc, sx, sq, &p, y, m as u32);
        }
        if blocks == 1 && d.rot_out == 128 && m % 4 == 0 {
            // 패딩 없는 행은 최종 주소에서 정수 보정·역회전을 한 번에 끝낸다.
            let (signs, mi) = (d.out_signs, m as i32);
            unsafe {
                cb.gemm_i8_nt(m, n, k, xq, w, y, st.handle())?;
                pf.launch(
                    "pf_rht_out_i8",
                    plan((m * (n / 128)).div_ceil(4), 1, 128),
                    st,
                    &mut kargs![y, signs, sx, sq, sr, unit, corr, ni, mi],
                )?;
            }
            return Ok(());
        }
        if blocks > 1 {
            let parts = w + (n * k) as u64;
            let padded = m.next_multiple_of(4);
            let stride = (padded * n) as i32;
            let nb = blocks as i32;
            unsafe {
                cb.gemm_i8_nt_splitk(padded, n, k, blocks, xq, w, parts, st.handle())?;
                self.kernels.launch(
                    "gemma4_plain_k64",
                    plan(n.div_ceil(256), m, 256),
                    st,
                    &mut kargs![parts, sx, sr, dst, stride, ni, nb],
                )?;
            }
        } else {
            let mut a = kargs![dst, sx, sq, sr, unit, corr, ni];
            unsafe {
                cb.gemm_i8_nt(m.next_multiple_of(4), n, k, xq, w, dst, st.handle())?;
                pf.launch("pf_epi_i8", plan(n.div_ceil(1024), m, 256), st, &mut a)?;
            }
        }
        if d.rot_out == 128 {
            self.qwen.rht_out(st, dst, d.out_signs, y, m, n, 128)?;
        } else if d.rot_out > 1 {
            self.kernels
                .rht_out(st, dst, d.out_signs, y, m, n, d.rot_out)?;
        } else {
            self.drv
                .memcpy_dtod_async_at(y, dst, m * n * 4, st)
                .map_err(|e| e.to_string())?;
        }
        Ok(())
    }

    /// 1-Pass FFN 적용 가능 여부와 커널 변형. `HD_FFN_FUSE=0`이면 끈다.
    pub(super) fn ffn_fusable(&self, mlp: &Gemma4MlpGpu) -> Option<(&'static str, u32)> {
        self.batch.pf.as_ref().and_then(|_| ffn_fusable_mlp(mlp))
    }

    /// 잔차·norm 융합 A8([`Self::residual_norm_a8`])의 입력 계약: row_a8 직행(H열·K ≤ 8192·K64 부분합 아님)·회전 입력.
    pub(super) fn a8_direct(&self, d: &FitqMatDesc) -> bool {
        d.kind != Gemma4LinearKind::ExactBf16
            && plain_blocks(d) == 1
            && d.k == self.cfg.hidden_size
            && d.k <= 8192
            && d.k % 32 == 0
            && d.rot_in > 1
            && d.sign_in != 0
            && std::env::var("HD_NORM_A8").as_deref() != Ok("0")
    }

    /// 잔차·norm(`gemma4_residual_norm_f32`와 같은 식, out = x 제자리) 뒤 다음 선형 `d`의 입력 A8을 바로 낸다.
    /// 반환은 row_a8과 같은 (xq, sx, sq). `y2`가 0이 아니면 f32 norm 값도 쓴다.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn residual_norm_a8(
        &self,
        branch: u64,
        w: u64,
        x: u64,
        scalar: u64,
        w2: u64,
        y2: u64,
        d: &FitqMatDesc,
        m: usize,
    ) -> Result<(u64, u64, u64), String> {
        let h = self.cfg.hidden_size;
        let (q, sx) = self.a8_ptrs();
        let sq = sx + (m * 4) as u64;
        let (hi, eps, ri, sign) = (h as i32, self.eps, d.rot_in as i32, d.sign_in);
        let scale = 1.0f32 / (d.rot_in as f32).sqrt();
        let v2 = i32::from(self.fitq2.is_some());
        let mut launch = plan(m, 1, 256);
        launch.smem = (4 * h) as u32;
        unsafe {
            self.kernels.launch(
                "gemma4_residual_norm_a8",
                launch,
                &self.stream,
                &mut kargs![branch, w, x, scalar, x, w2, y2, sign, q, sx, sq, hi, eps, ri, scale, v2],
            )?;
        }
        Ok((q, sx, sq))
    }

    /// 청크 Dense FFN 1-Pass: gate/up s32 GEMM → `gemma4_gu_a8`(역회전·GeGLU·down 회전·A8) → down GEMM.
    /// FITQ2·down rot_in 128이면 2패스 융합(`gemma4_gemm_gu_128x128` → `gemma4_gu_a8_fin`, 출력 비트 동일)으로 대체한다.
    /// 조건 밖이면 `Ok(false)`로 기존 경로에 맡긴다. `pre`는 gate 입력 A8(잔차·norm 융합).
    pub(super) fn chunk_ffn(
        &self,
        x: u64,
        mlp: &Gemma4MlpGpu,
        gu: u64,
        y: u64,
        m: usize,
        pre: Option<(u64, u64, u64)>,
    ) -> Result<bool, String> {
        let (g, u, dn) = (&mlp.gate_proj, &mlp.up_proj, &mlp.down_proj);
        let Some((name, threads)) = self.ffn_fusable(mlp) else {
            return if pre.is_some() { Err("FFN 1-Pass 조건 불일치".into()) } else { Ok(false) };
        };
        let (k, rot) = (dn.k, dn.rot_in);
        let cb = &self.batch.pf.as_ref().ok_or("청크 비활성")?.1;
        let (st, w) = (&self.stream, self.batch.work.as_raw());
        let m4 = m.next_multiple_of(4);
        let up = gu + (m4 * k * 4) as u64;
        let (xq, sx, sq) = match pre {
            Some(p) => p,
            None => self.row_a8(x, g.sign_in, g.rot_in, g.k, m)?,
        };
        let (q, osx) = self.a8_ptrs();
        let osq = osx + (m * 4) as u64;
        let scale = 1.0f32 / (rot as f32).sqrt();
        // 2패스 융합: h(f32)는 gate 자리(앞 m4·k·4 B), B_up(s8 k·g.k B)은 그 뒤 up 자리를 빌린다(추가 VRAM 0 B).
        let fitq2 = matches!(g.kind, Gemma4LinearKind::Fitq2(_)) && matches!(u.kind, Gemma4LinearKind::Fitq2(_));
        let up_cap = (self.scratch.gate_up.bytes as usize).saturating_sub(m4 * k * 4);
        if fitq2
            && custom_gu_ok(m, k, g.k, rot)
            && g.k == u.k
            && gu == self.scratch_ptr(self.scratch.gate_up)
            && up_cap >= k * g.k
        {
            let (ug, cg) = self.unpack_s8(g)?;
            let (uu, cu) = self.unpack_s8_to(u, up)?;
            let (mi, nu, ku, ki) = (m as u32, k as u32, g.k as u32, k as i32);
            let (sg, su, ds, rg, ru) = (g.out_signs, u.out_signs, dn.sign_in, g.s_row, u.s_row);
            let mut lp = plan((k / 128) * m.div_ceil(128), 1, 256);
            lp.smem = CUSTOM_GEMM_SMEM;
            unsafe {
                self.kernels.launch(
                    "gemma4_gemm_gu_128x128",
                    lp,
                    st,
                    &mut kargs![xq, w, up, gu, sx, sq, rg, ru, sg, su, ug, uu, cg, cu, ds, mi, nu, ku],
                )?;
                self.kernels.launch("gemma4_gu_a8_fin", plan(m, 1, 512), st, &mut kargs![gu, q, osx, osq, ki, scale])?;
            }
            self.chunk_linear_q(dn, (q, osx, osq), y, m)?;
            return Ok(true);
        }
        let (ug, cg) = self.unpack_s8(g)?;
        unsafe { cb.gemm_i8_nt(m4, k, g.k, xq, w, gu, st.handle())? };
        let (uu, cu) = self.unpack_s8(u)?;
        unsafe { cb.gemm_i8_nt(m4, k, u.k, xq, w, up, st.handle())? };
        // 출력 A8은 같은 버퍼에 덮어쓴다. 각 행 CTA가 자기 sx·sq를 먼저 읽고 마지막에 쓴다.
        let (ki, ri) = (k as i32, rot as i32);
        let (sg, su, ds) = (g.out_signs, u.out_signs, dn.sign_in);
        let (rg, ru) = (g.s_row, u.s_row);
        unsafe {
            self.kernels.launch(
                name,
                plan(m, 1, threads),
                st,
                &mut kargs![gu, up, sx, sq, rg, ru, sg, su, ug, uu, cg, cu, ds, q, osx, osq, ki, ri, scale],
            )?;
        }
        self.chunk_linear_q(dn, (q, osx, osq), y, m)?;
        Ok(true)
    }

    /// FITQ1·2 모두 QKV 투영이 끝났고 FFN·MoE는 O 투영 뒤에 시작한다.
    /// 같은 스트림에서 언팩 공간과 gate/up 중 큰 쪽을 잠시 빌린다.
    pub(super) fn attention_pack(&self) -> (u64, usize) {
        let gu = self.scratch.gate_up;
        if gu.bytes as usize > self.batch.work.len() {
            (self.scratch_ptr(gu), gu.bytes as usize)
        } else {
            (self.batch.work.as_raw(), self.batch.work.len())
        }
    }

    /// 질의 A8 융합과 어텐션이 같은 (첫 키, 전체 타일 수, 팩당 타일 수)를 사용한다.
    fn imma_range(&self, m: usize, hd: usize, nk: usize) -> Option<(i32, usize, usize)> {
        let start = self.kv_pos as i32;
        let first = if hd == 256 { (start + 1 - self.cfg.sliding_window as i32).max(0) } else { 0 };
        let tiles = ((start + m as i32 - first) as usize).div_ceil(32);
        let capacity = self.attention_pack().1 / (nk * pack_tile_bytes(hd));
        #[cfg(test)]
        let capacity = if hd == 512 { capacity.min(self.batch.global_pack_tiles) } else { capacity };
        // 단문 꼬리의 기존 산술은 유지한다. M≤8은 별도 디코드·검증 경로다.
        if capacity == 0 || (m < 64 && (m <= VERIFY || hd != 512 || self.kv_pos + m <= 16384)) {
            return None;
        }
        if tiles > capacity && (hd != 512 || std::env::var("HD_IMMA512S").as_deref() == Ok("0")
            || std::env::var("HD_PF_ATTN_V2").as_deref() == Ok("0"))
        {
            return None;
        }
        Some((first, tiles, capacity))
    }

    /// HD-P3-C2: IMMA 경로면 질의 q_norm·RoPE와 A8(qa8)을 1-Pass로 낸다(`HD_PF_FUSE_V2=0`이면 끔).
    /// `Ok(true)`면 [`Self::tile_attention`]에 `q_ready=true`로 넘겨 qa8을 생략한다.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn q_norm_rope_a8(
        &self,
        q: u64,
        nw: u64,
        cs: u64,
        sn: u64,
        pos: u64,
        m: usize,
        hd: usize,
        nk: usize,
        rot_pairs: usize,
    ) -> Result<bool, String> {
        if std::env::var("HD_PF_FUSE_V2").as_deref() == Ok("0")
            || !(hd == 256 || hd == 512)
            || self.imma_range(m, hd, nk).is_none()
        {
            return Ok(false);
        }
        let nq = self.cfg.n_heads;
        let xq = self.aux_ptr(self.aux.lin_rot_in);
        let (_, sc) = self.a8_ptrs();
        let (mi, nqi, rpi, eps) = (m as i32, nq as i32, rot_pairs as i32, self.eps);
        unsafe {
            self.kernels.launch(
                &format!("gemma4_q_norm_rope_qa8_{hd}"),
                plan((m * nq).div_ceil(4), 1, 128),
                &self.stream,
                &mut kargs![q, nw, cs, sn, pos, xq, sc, mi, nqi, rpi, eps],
            )?;
        }
        Ok(true)
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn tile_attention(
        &self,
        q_ready: bool,
        q: u64,
        kv: u64,
        kn: u64,
        cs: u64,
        sn: u64,
        pos: u64,
        out: u64,
        m: usize,
        hd: usize,
        nk: usize,
        slot: &Gemma4KvSlotLayout,
        ring: Option<u64>,
        last_chunk: bool,
        gl: usize,
    ) -> Result<(), String> {
        let (mi, nq, nki, win, cap) = (
            m as i32,
            self.cfg.n_heads as i32,
            nk as i32,
            self.cfg.sliding_window as i32,
            slot.capacity as i32,
        );
        let (cell, vo, meta, eps) = (
            slot.cell.cell_bytes as i32,
            slot.cell.v_offset.unwrap_or(0) as i32,
            slot.cell.meta_offset as i32,
            self.eps,
        );
        // 팩마다 K/V 재구성 및 V 전치를 한 번만 수행한다.
        let start = self.kv_pos as i32;
        let last = start + mi - 1;
        let mm = self.mm_mask;
        if let Some((first, tiles, capacity)) = self.imma_range(m, hd, nk) {
            let xq = self.aux_ptr(self.aux.lin_rot_in);
            let (_, sc) = self.a8_ptrs();
            let pack = self.attention_pack().0;
            // D=512는 워프 쌍 QK 절반 교환 커널(z 분할의 QK 중복 제거). HD_IMMA512S=0이면 기존 z 분할.
            let split = hd == 512 && std::env::var("HD_IMMA512S").as_deref() != Ok("0");
            // HD-P3-C2: 질의 단편 SMEM 상주 V2(V1과 비트 동일). HD_PF_ATTN_V2=0이면 V1.
            let v2 = (hd == 256 || split) && std::env::var("HD_PF_ATTN_V2").as_deref() != Ok("0");
            // HD-PF-2000: V2 팩·질의 버퍼를 그대로 쓰는 1-pass(HD_EXACT_PREFILL=1 또는 HD_PF_1PASS=0이면 2-pass).
            let one = v2 && self.batch.pfa.one;
            if mm.is_some() && !v2 {
                return Err("이미지 양방향 어텐션은 IMMA V2 경로가 필요합니다".into());
            }
            let name = if mm.is_some() {
                match (split, one) {
                    (true, true) => "gemma4_imma1_512s_mm".to_string(),
                    (true, false) => "gemma4_imma2_512s_mm".to_string(),
                    (false, true) => "gemma4_imma1_256_mm".to_string(),
                    (false, false) => "gemma4_imma2_256_mm".to_string(),
                }
            } else {
                match (v2, split) {
                    (true, true) => format!("gemma4_imma{}_512s", if one { 1 } else { 2 }),
                    (true, false) => format!("gemma4_imma{}_256", if one { 1 } else { 2 }),
                    (false, true) => "gemma4_imma_512s".to_string(),
                    (false, false) => format!("gemma4_imma_{hd}"),
                }
            };
            let mut grid = plan(nq as usize, m.div_ceil(if split { 32 } else { 64 }), 128);
            grid.grid[2] = if split { 1 } else { (hd / 256) as u32 };
            unsafe {
                if !q_ready {
                    self.kernels.launch(
                        "gemma4_qa8",
                        plan(m * nq as usize * hd / 128, 1, 128),
                        &self.stream,
                        &mut kargs![q, xq, sc],
                    )?;
                }
                if mm.is_none() && hd == 512 && one && split && ((self.batch.pfa.gl_mask >> gl) & 1) != 0
                    && self.sparse_global(xq, sc, kv, kn, cs, sn, out, q, m, nk, slot, last_chunk, gl)? {
                    return Ok(());
                }
                // SWA 링 분할: 위치 start 이상(청크 새 키)은 링 밖 선형 임시 셀에서 읽는다.
                let (kv2, sp) = ring.map_or((kv, i32::MAX), |t| (t, start));
                // V2 커널은 단편 순서 팩(gemma4_prepare2_*)을 읽는다.
                let prepare = format!("gemma4_prepare{}_{hd}", if v2 { "2" } else { "" });
                for offset in (0..tiles).step_by(capacity) {
                    let count = capacity.min(tiles - offset);
                    let begin = first + (offset * 32) as i32;
                    let end = last.min(begin + (count * 32 - 1) as i32);
                    self.kernels.launch(
                        &prepare,
                        plan(count * 8, nk, 128),
                        &self.stream,
                        &mut kargs![kv, kn, cs, sn, pack, begin, end, nki, cap, cell, vo, meta, eps, kv2, sp],
                    )?;
                    if tiles <= capacity {
                        if let Some(mk) = mm {
                            let (mmg, mmlo, mmhi) = (mk.mg, mk.lo, mk.hi);
                            return self.kernels.launch(
                                &name,
                                grid,
                                &self.stream,
                                &mut kargs![xq, sc, pack, out, start, first, mi, nq, nki, win, mmg, mmlo, mmhi],
                            );
                        }
                        return self.kernels.launch(
                            &name,
                            grid,
                            &self.stream,
                            &mut kargs![xq, sc, pack, out, start, first, mi, nq, nki, win],
                        );
                    }
                    if mm.is_some() {
                        return Err("이미지 양방향 어텐션은 스트리밍 팩 경로를 지원하지 않습니다".into());
                    }
                    // A8 변환 뒤 Q 원본은 읽지 않는다. 행·헤드당 512개 f32 중 2개 분량을
                    // (mx, den)에 쓰고, 정규화 전 누산기는 out에 그대로 보존한다.
                    self.kernels.launch(
                        if one { "gemma4_imma1_512s_stream" } else { "gemma4_imma2_512s_stream" },
                        grid,
                        &self.stream,
                        &mut kargs![xq, sc, pack, out, start, begin, mi, nq, nki, win, end, q],
                    )?;
                }
                return Ok(());
            }
        }
        if mm.is_some() {
            return Err("이미지 양방향 어텐션은 IMMA V2 청크 경로가 필요합니다".into());
        }
        if q_ready || ring.is_some() {
            return Err("q_ready 또는 SWA 링 분할인데 IMMA 경로 밖".into());
        }
        let mut a = kargs![q, kv, kn, cs, sn, pos, out, mi, nq, nki, win, cap, cell, vo, meta, eps];
        unsafe {
            self.kernels.launch(
                &format!("gemma4_tile_{hd}"),
                plan(nq as usize, m.div_ceil(8), 256),
                &self.stream,
                &mut a,
            )
        }
    }

    /// HD-PF-2000 SWA 링 분할: IMMA 청크의 새 키 m행을 담을 선형 임시 셀 주소(팩 뒤, 어텐션 팩 공간 안).
    /// 링은 window+63행만 두고, 팩 뒤에 링에 마지막 min(m, 용량)행을 쓴다. 공간이 없으면 None.
    pub(super) fn swa_ring_tmp(&self, m: usize, nk: usize, cell: u64) -> Option<u64> {
        let (_, tiles, _) = self.imma_range(m, 256, nk)?;
        let (base, total) = self.attention_pack();
        let pack = (tiles * nk * pack_tile_bytes(256)).next_multiple_of(256);
        (pack as u64 + m as u64 * cell <= total as u64).then_some(base + pack as u64)
    }

    /// HD-PF-2000 전역 희소 프리필. 조건 밖이면 `Ok(false)`(완전 정독 경로로 계속).
    /// 팩 = [싱크 + KV 헤드별 상위 k 타일(위치 오름차순)] + [first_l부터 국소 연속 타일]. 선택은 후보 타일 요약
    /// (q·중앙 + alpha·|q|·반경)과 표본 질의의 INT8 GEMM 점수를 질의별 최댓값 기준 exp 합(거친 질량)으로 매긴다.
    #[allow(clippy::too_many_arguments)]
    unsafe fn sparse_global(
        &self,
        xq: u64,
        sc: u64,
        kv: u64,
        kn: u64,
        cs: u64,
        sn: u64,
        out: u64,
        qf: u64,
        m: usize,
        nk: usize,
        slot: &Gemma4KvSlotLayout,
        last_chunk: bool,
        gl: usize,
    ) -> Result<bool, String> {
        let c = self.batch.pfa;
        let start = self.kv_pos;
        if !c.sparse || m < 64 || start < c.from {
            return Ok(false);
        }
        if c.qblk > 0 {
            return self.sparse_global_blocks(xq, sc, kv, kn, cs, sn, out, qf, m, nk, slot, last_chunk, gl);
        }
        let (s_t, k_t, lw) = (c.sink_tiles, c.topk_tiles, c.local.max(1));
        // 16행 묶음 첫 위치 p0의 국소 시작 타일 L0 = (p0 - lw + 1)/32(커널과 같은 식). 후보는 마지막 묶음의 L0 앞까지.
        let l0 = |p0: usize| (p0 + 1).saturating_sub(lw) / 32;
        let (lo_t, cand_end) = (l0(start), l0(start + ((m - 1) & !15)));
        // 후보가 k 이하면 전부 선택 = 완전 정독과 같은 타일 순서·같은 값이다.
        #[cfg(test)]
        let force = self.batch.sparse_force && cand_end > s_t;
        #[cfg(not(test))]
        let force = false;
        if cand_end <= s_t + k_t && !force {
            return Ok(false);
        }
        let n_cand = cand_end - s_t;
        let npre = s_t + k_t;
        let first_l = lo_t * 32;
        let last_key = start + m - 1;
        let nloc = (last_key - first_l) / 32 + 1;
        let nq = self.cfg.n_heads;
        let g = nq / nk;
        let s_rows = c.sample.min(m);
        let stride = (m / s_rows).max(1);
        let mq = (s_rows * g).next_multiple_of(4);
        let t_pad = n_cand.next_multiple_of(32);
        let tile = pack_tile_bytes(512);
        let sizes = sparse_global_sizes(&self.cfg, &c, m, n_cand, nloc);
        let (base, total) = self.attention_pack();
        if sizes.iter().sum::<usize>() > total {
            return Ok(false);
        }
        let mut ptr = [0u64; 11];
        let mut cur = base;
        for (p, s) in ptr.iter_mut().zip(sizes) {
            *p = cur;
            cur += s as u64;
        }
        let [pack, sum, ssc, qsm, qsc, lg, mxq, mass, tab, _topsc, _topidx] = ptr;
        let st = &self.stream;
        let (cell, meta, eps, alpha) = (slot.cell.cell_bytes as i32, slot.cell.meta_offset as i32, self.eps, c.alpha);
        let (t0, ldt) = (s_t as i32, t_pad as i32);
        self.kernels.launch(
            "gemma4_tile_sum_512",
            Gemma4LaunchPlan { grid: [n_cand as u32, nk as u32, 1], block: 128, smem: 0 },
            st,
            &mut kargs![kv, kn, cs, sn, sum, ssc, t0, ldt, cell, meta, eps, alpha],
        )?;
        let (mi, nqi, nki, si, stri, ldq) = (m as i32, nq as i32, nk as i32, s_rows as i32, stride as i32, mq as i32);
        self.kernels.launch(
            "gemma4_q_sample_512",
            plan((s_rows * nq).div_ceil(4), 1, 128),
            st,
            &mut kargs![xq, sc, qsm, qsc, mi, nqi, nki, si, stri, ldq],
        )?;
        let cb = &self.batch.pf.as_ref().ok_or("청크 비활성")?.1;
        for h in 0..nk {
            cb.gemm_i8_nt(
                mq,
                t_pad,
                1024,
                qsm + (h * mq * 1024) as u64,
                sum + (h * t_pad * 1024) as u64,
                lg + (h * mq * t_pad * 4) as u64,
                st.handle(),
            )?;
        }
        let (n, nqr, ldl) = (n_cand as i32, (s_rows * g) as i32, t_pad as i32);
        let (gi, si0, lwi) = (g as i32, start as i32, lw as i32);
        self.kernels.launch("gemma4_sc_rowmax", plan(s_rows * g, nk, 256), st,
            &mut kargs![lg, qsc, ssc, mxq, n, ldl, ldq, ldt, gi, mi, stri, si0, lwi, t0])?;
        self.kernels.launch("gemma4_sc_mass", plan(n_cand.div_ceil(256), nk, 256), st,
            &mut kargs![lg, qsc, ssc, mxq, mass, n, nqr, ldl, ldq, ldt, gi, mi, stri, si0, lwi, t0])?;
        let (ki, sinki, ntab) = (k_t as i32, s_t as i32, npre as i32);
        self.kernels.launch("gemma4_sc_topk", plan(nk, 1, 1024), st, &mut kargs![mass, tab, n, ki, sinki, ldt, ntab])?;
        let lk = last_key as i32;
        self.kernels.launch("gemma4_prepare2t_512", plan(npre * 8, nk, 128), st,
            &mut kargs![kv, kn, cs, sn, pack, lk, nki, cell, meta, eps, tab, ntab])?;
        let (fl, capi, vo, sp) = (first_l as i32, slot.capacity as i32, slot.cell.v_offset.unwrap_or(0) as i32, i32::MAX);
        let lpack = pack + (npre * nk * tile) as u64;
        self.kernels.launch("gemma4_prepare2_512", plan(nloc * 8, nk, 128), st,
            &mut kargs![kv, kn, cs, sn, lpack, fl, lk, nki, capi, cell, vo, meta, eps, kv, sp])?;
        let (win, np) = (self.cfg.sliding_window as i32, npre as i32);
        self.kernels.launch("gemma4_imma1_512s_sparse", plan(nq, m.div_ceil(32), 128), st,
            &mut kargs![xq, sc, pack, out, si0, fl, mi, nqi, nki, win, np, tab, lwi])?;
        if last_chunk && c.tail > 0 && ((c.tail_gl_mask >> gl) & 1) != 0 {
            self.exact_tail(xq, sc, kv, kn, cs, sn, out, qf, m, c.tail.min(m), nk, slot)?;
        }
        Ok(true)
    }

    /// HD-SPARSE-PF-FA2PORT: 행 블록별 독립 스크리닝(예산 절반 전체 점수순 + 절반 Q헤드 라운드로빈
    /// + 헤드 1위 인접 ±1 보강, 마지막 블록 끝 정렬 표본) + 블록별 pack[b]/tab[b] 팩.
    #[allow(clippy::too_many_arguments)]
    unsafe fn sparse_global_blocks(
        &self,
        xq: u64,
        sc: u64,
        kv: u64,
        kn: u64,
        cs: u64,
        sn: u64,
        out: u64,
        qf: u64,
        m: usize,
        nk: usize,
        slot: &Gemma4KvSlotLayout,
        last_chunk: bool,
        gl: usize,
    ) -> Result<bool, String> {
        let c = self.batch.pfa;
        let start = self.kv_pos;
        let (s_t, k_t, lw) = (c.sink_tiles, c.topk_tiles, c.local.max(1));
        let l0 = |p0: usize| (p0 + 1).saturating_sub(lw) / 32;
        let (lo_t, cand_end) = (l0(start), l0(start + ((m - 1) & !15)));
        #[cfg(test)]
        let force = self.batch.sparse_force && cand_end > s_t;
        #[cfg(not(test))]
        let force = false;
        if cand_end <= s_t + k_t && !force {
            return Ok(false);
        }
        let n_cand = cand_end - s_t;
        let npre = s_t + k_t;
        let first_l = lo_t * 32;
        let last_key = start + m - 1;
        let nloc = (last_key - first_l) / 32 + 1;
        let nq = self.cfg.n_heads;
        let g = nq / nk;
        let (b_cnt, spb) = sparse_block_shape(&c, m);
        let s_total = b_cnt * spb;
        let mq = (s_total * g).next_multiple_of(4);
        let t_pad = n_cand.next_multiple_of(32);
        let tile = pack_tile_bytes(512);
        let sizes = sparse_layout_sizes(&self.cfg, &c, m, n_cand, nloc, true);
        let (base, total) = self.attention_pack();
        if sizes.iter().sum::<usize>() > total {
            return Ok(false);
        }
        let mut ptr = [0u64; 11];
        let mut cur = base;
        for (p, s) in ptr.iter_mut().zip(sizes) {
            *p = cur;
            cur += s as u64;
        }
        let [pack, sum_ws, ssc_ws, qsm, qsc, lg, mxq, score, tab, topsc, topidx] = ptr;
        let st = &self.stream;
        let (cell, meta, eps, alpha) = (slot.cell.cell_bytes as i32, slot.cell.meta_offset as i32, self.eps, c.alpha);
        let (t0, ldt) = (s_t as i32, t_pad as i32);
        // 전역 층 요약 캐시: KV 불변 타일은 1회만 요약하고 신규 타일 [hi, n_abs_end)만 계산한다.
        let tiles_cap = self.cfg.max_ctx.div_ceil(32) + 1;
        let (sum_base, ssc_base, lds_i) = if let Some(buf) = &self.pf_sum_buf {
            let sb = (nk * tiles_cap * 1024).next_multiple_of(256);
            let cb = (nk * tiles_cap * 4).next_multiple_of(256);
            let base = buf.as_raw() + (gl * (sb + cb)) as u64;
            (base, base + sb as u64, tiles_cap as i32)
        } else {
            (sum_ws, ssc_ws, t_pad as i32)
        };
        let hi_needed = s_t + n_cand;
        if self.pf_sum_buf.is_some() {
            let hi_prev = self.pf_sum_hi.get(gl).map_or(0, |h| h.get());
            if hi_needed > hi_prev {
                let cnt = hi_needed - hi_prev;
                let (sp, cp) = (sum_base + (hi_prev * 1024) as u64, ssc_base + (hi_prev * 4) as u64);
                let hpi = hi_prev as i32;
                self.kernels.launch(
                    "gemma4_tile_sum_512",
                    Gemma4LaunchPlan { grid: [cnt as u32, nk as u32, 1], block: 128, smem: 0 },
                    st,
                    &mut kargs![kv, kn, cs, sn, sp, cp, hpi, lds_i, cell, meta, eps, alpha],
                )?;
                if let Some(h) = self.pf_sum_hi.get(gl) { h.set(hi_needed); }
            }
        } else {
            self.kernels.launch(
                "gemma4_tile_sum_512",
                Gemma4LaunchPlan { grid: [n_cand as u32, nk as u32, 1], block: 128, smem: 0 },
                st,
                &mut kargs![kv, kn, cs, sn, sum_ws, ssc_ws, t0, ldt, cell, meta, eps, alpha],
            )?;
        }
        let (mi, nqi, nki, si, spbi, bi, qblki, ldq) =
            (m as i32, nq as i32, nk as i32, s_total as i32, spb as i32, b_cnt as i32, c.qblk as i32, mq as i32);
        self.kernels.launch(
            "gemma4_q_sample_512_v2",
            plan((s_total * nq).div_ceil(4), 1, 128),
            st,
            &mut kargs![xq, sc, qsm, qsc, mi, nqi, nki, si, spbi, bi, qblki, ldq],
        )?;
        let cb = &self.batch.pf.as_ref().ok_or("청크 비활성")?.1;
        for h in 0..nk {
            cb.gemm_i8_nt(
                mq,
                t_pad,
                1024,
                qsm + (h * mq * 1024) as u64,
                sum_base + ((h * lds_i as usize + s_t) * 1024) as u64,
                lg + (h * mq * t_pad * 4) as u64,
                st.handle(),
            )?;
        }
        let (n, ldl) = (n_cand as i32, t_pad as i32);
        let (gi, si0, lwi, sti) = (g as i32, start as i32, lw as i32, s_t as i32);
        let ssc_ptr = ssc_base + (s_t * 4) as u64;
        self.kernels.launch(
            "gemma4_sc_rowmax_v2",
            plan(s_total * g, nk, 256),
            st,
            &mut kargs![lg, qsc, ssc_ptr, mxq, n, ldl, ldq, ldt, lds_i, gi, mi, si0, lwi, sti, spbi, bi, qblki],
        )?;
        let mut gmass = plan(n_cand.div_ceil(256), nk, 256);
        gmass.grid[2] = (b_cnt * g) as u32;
        self.kernels.launch(
            "gemma4_sc_block_mass_v2",
            gmass,
            st,
            &mut kargs![lg, qsc, ssc_ptr, mxq, score, n, si, spbi, bi, gi, ldl, ldq, ldt, lds_i, mi, si0, lwi, sti, qblki],
        )?;
        let (ki, ntabi) = (k_t as i32, npre as i32);
        self.kernels.launch(
            "gemma4_sc_topk_blocks",
            Gemma4LaunchPlan { grid: [nk as u32, b_cnt as u32, 1], block: 512, smem: 0 },
            st,
            &mut kargs![score, tab, n, ki, sti, ldt, ntabi, bi, gi, nki],
        )?;
        let _ = (topsc, topidx);
        let lk = last_key as i32;
        let mut pt = plan(npre * 8, nk, 128);
        pt.grid[2] = b_cnt as u32;
        self.kernels.launch(
            "gemma4_prepare2t_512_v2",
            pt,
            st,
            &mut kargs![kv, kn, cs, sn, pack, lk, nki, cell, meta, eps, tab, ntabi, ntabi],
        )?;
        let (fl, capi, vo, sp) = (first_l as i32, slot.capacity as i32, slot.cell.v_offset.unwrap_or(0) as i32, i32::MAX);
        let lpack = pack + (b_cnt * npre * nk * tile) as u64;
        self.kernels.launch(
            "gemma4_prepare2_512",
            plan(nloc * 8, nk, 128),
            st,
            &mut kargs![kv, kn, cs, sn, lpack, fl, lk, nki, capi, cell, vo, meta, eps, kv, sp],
        )?;
        let (win, np) = (self.cfg.sliding_window as i32, npre as i32);
        self.kernels.launch(
            "gemma4_imma1_512s_sparse_v2",
            plan(nq, m.div_ceil(32), 128),
            st,
            &mut kargs![xq, sc, pack, out, si0, fl, mi, nqi, nki, win, np, tab, lwi, bi, qblki],
        )?;
        if last_chunk && c.tail > 0 && ((c.tail_gl_mask >> gl) & 1) != 0 {
            self.exact_tail(xq, sc, kv, kn, cs, sn, out, qf, m, c.tail.min(m), nk, slot)?;
        }
        Ok(true)
    }

    /// 희소 청크가 프롬프트 끝이면 마지막 `rows`행만 전체 키를 1-pass로 정독해 출력 행을 덮어쓴다
    /// (첫 생성 토큰 로짓이 모든 키를 본다). 팩 공간을 넘으면 기존 스트리밍과 같은 순차 팩을 쓴다.
    #[allow(clippy::too_many_arguments)]
    unsafe fn exact_tail(
        &self,
        xq: u64,
        sc: u64,
        kv: u64,
        kn: u64,
        cs: u64,
        sn: u64,
        out: u64,
        qf: u64,
        m: usize,
        rows: usize,
        nk: usize,
        slot: &Gemma4KvSlotLayout,
    ) -> Result<(), String> {
        let nq = self.cfg.n_heads;
        let r0 = m - rows;
        let last_key = (self.kv_pos + m - 1) as i32;
        let (pack, total) = self.attention_pack();
        let capacity = total / (nk * pack_tile_bytes(512));
        let tiles = (last_key as usize + 1).div_ceil(32);
        if capacity == 0 {
            return Err("전역 정독 꼬리 팩 공간 없음".into());
        }
        let xq_r = xq + (r0 * nq * 512) as u64;
        let sc_r = sc + (r0 * nq * 16) as u64;
        let out_r = out + (r0 * nq * 512 * 4) as u64;
        let st_r = qf + (r0 * nq * 8) as u64;
        let (si0, ri, nqi, nki, win) = ((self.kv_pos + r0) as i32, rows as i32, nq as i32, nk as i32,
            self.cfg.sliding_window as i32);
        let (capi, cell, vo, meta, eps, sp) = (slot.capacity as i32, slot.cell.cell_bytes as i32,
            slot.cell.v_offset.unwrap_or(0) as i32, slot.cell.meta_offset as i32, self.eps, i32::MAX);
        let grid = plan(nq, rows.div_ceil(32), 128);
        for offset in (0..tiles).step_by(capacity) {
            let count = capacity.min(tiles - offset);
            let begin = (offset * 32) as i32;
            let end = last_key.min(begin + (count * 32 - 1) as i32);
            self.kernels.launch("gemma4_prepare2_512", plan(count * 8, nk, 128), &self.stream,
                &mut kargs![kv, kn, cs, sn, pack, begin, end, nki, capi, cell, vo, meta, eps, kv, sp])?;
            let zero = 0i32;
            if tiles <= capacity {
                return self.kernels.launch("gemma4_imma1_512s", grid, &self.stream,
                    &mut kargs![xq_r, sc_r, pack, out_r, si0, zero, ri, nqi, nki, win]);
            }
            self.kernels.launch("gemma4_imma1_512s_stream", grid, &self.stream,
                &mut kargs![xq_r, sc_r, pack, out_r, si0, begin, ri, nqi, nki, win, end, st_r])?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn grouped_moe(
        &self,
        d: MoeLayerDispatch,
        m: usize,
        x: u64,
        ids: u64,
        gu: u64,
        xdn: u64,
        dn: u64,
    ) -> Result<(), String> {
        let (pf, _) = self.batch.pf.as_ref().ok_or("청크 비활성")?;
        let st = &self.stream;
        // 공용 계획 커널은 256개 카운터를 순회한다. 사용하지 않는 상위 128개는 0이다.
        if self.cfg.num_experts > 256 {
            return Err("전문가 수 초과".into());
        }
        // 작업 목록(int4)은 전문가당 ceil(cnt/64)항목, 합계 ≤ 8M/64 + E. 영역을 M에 비례해 둔다.
        let jobs = (m * 8).div_ceil(64) + self.cfg.num_experts;
        let (cnt, wl_bytes) = (self.batch.work.as_raw(), (jobs * 16).next_multiple_of(256) as u64);
        let (off, cur, wl) = (cnt + 1024, cnt + 2048, cnt + 3072);
        let (nwl, sorted) = (wl + wl_bytes, wl + wl_bytes + 256);
        if 3072 + wl_bytes as usize + 256 + m * 32 > self.batch.work.len() {
            return Err("MoE 작업 목록 공간 부족".into());
        }
        let (nz, ns) = (256i32, (m * 8) as i32);
        let grid = plan((m * 8).div_ceil(256), 1, 256);
        unsafe {
            pf.launch("pf_zero_i32", plan(1, 1, 256), st, &mut kargs![cnt, nz])?;
            pf.launch("pf_moe_count", grid, st, &mut kargs![ids, cnt, ns])?;
            pf.launch(
                "pf_moe_plan",
                plan(1, 1, 256),
                st,
                &mut kargs![cnt, off, cur, wl, nwl],
            )?;
            pf.launch(
                "pf_moe_scatter",
                grid,
                st,
                &mut kargs![ids, off, cur, sorted, ns],
            )?;
        }
        if self.fitq2.is_some() {
            return self.fitq2_moe(d, m, x, ids, gu, xdn, dn, Some((wl, nwl, sorted, jobs)));
        }
        let (q, sx, sq) = self.row_a8(x, d.gu_sign_in, d.gu_rot_in, d.gu_k, m)?;
        let (ts, tr, tt, tu) = (d.gu.streams, d.gu.s_row, d.gu.tier, d.gu.unit);
        let (n, k, gm) = (d.gu_n as i32, d.gu_k as i32, 1i32);
        let mut a = kargs![q, sx, sq, ts, tr, tt, tu, wl, nwl, sorted, gu, n, k, gm];
        unsafe {
            pf.launch("pf_gemm_moe_i8", plan(d.gu_n / 64, jobs, 128), st, &mut a)?;
        }
        self.kernels.moe_gu_post(
            st,
            gu,
            ids,
            d.gu.out_signs,
            d.dn.sign_in,
            xdn,
            0,
            0,
            8,
            d.dn_k,
            d.gu_rot_out,
            d.dn_rot_in,
            m,
        )?;
        let (q, sx, sq) = self.row_a8(xdn, 0, 1, d.dn_k, m * 8)?;
        let (ts, tr, tt, tu) = (d.dn.streams, d.dn.s_row, d.dn.tier, d.dn.unit);
        let (n, k) = (d.dn_n as i32, d.dn_k as i32);
        let mut a = kargs![q, sx, sq, ts, tr, tt, tu, wl, nwl, sorted, dn, n, k];
        let mut launch = plan(d.dn_n / 64, jobs, 128);
        launch.grid[2] = 2;
        unsafe { self.kernels.launch("gemma4_group_down", launch, st, &mut a) }
    }

    /// 검증은 두 투영에서 고유 전문가 목록을 공유하고 프리필은 정렬한 작업 목록을 사용한다.
    pub(super) fn fitq2_moe(
        &self, d: MoeLayerDispatch, m: usize, x: u64, ids: u64, gu: u64, xdn: u64, dn: u64,
        work: Option<(u64, u64, u64, usize)>,
    ) -> Result<(), String> {
        let (fq, _) = self.fitq2.as_ref().ok_or("FITQ2 커널 누락")?;
        let st = &self.stream;
        let (q, sx) = self.a8_ptrs();
        let slots = m * 8;
        let mut group = 0;
        if work.is_none() && m > 1 && slots <= 128 {
            if let Some(buf) = &self.moe_group_buf {
                group = buf.as_raw();
                self.kernels.moe_group(st, ids, m, 8, group)?;
            }
        }
        let sum = sx + (m * (d.gu_k / 128) * 4) as u64;
        fq.quant_a8_b128_f32(st, x, d.gu_sign_in, q, sx, sum, m as u32, d.gu_k as u32, 128)?;
        fq.g4_moe(st, d.gu, q, sx, sum, gu, d.gu_n as u32, d.gu_k as u32, ids, work, slots, group, false)?;
        self.kernels.moe_gu_post_fq2(st, gu, ids, d.gu.out_signs, d.dn.sign_in, xdn, q, sx,
            8, d.dn_k, d.gu_rot_out, d.dn_rot_in, m)?;
        // gu_post_fq2가 down 입력 A8(블록64)과 스케일·합을 fitq2 레이아웃으로 직접 기록했다.
        let sum = sx + (slots * (d.dn_k / 64) * 4) as u64;
        fq.g4_moe(st, d.dn, q, sx, sum, dn, d.dn_n as u32, d.dn_k as u32, ids, work, slots, group, true)
    }

    fn run_rows(
        &mut self,
        tokens: &[u32],
        start: usize,
        logits_rows: usize,
        taps: Option<(&[usize], usize)>,
    ) -> Result<Vec<f32>, String> {
        self.run_rows_with_spans(tokens, start, logits_rows, taps, &[])
    }

    fn run_rows_with_spans(
        &mut self,
        tokens: &[u32],
        start: usize,
        logits_rows: usize,
        taps: Option<(&[usize], usize)>,
        spans: &[ImageEmbedSpan<'_>],
    ) -> Result<Vec<f32>, String> {
        let m = tokens.len();
        let end = start.checked_add(m).ok_or("위치 오버플로")?;
        if m == 0 || m > self.scratch.rows || end > self.cfg.max_ctx || end > i32::MAX as usize {
            return Err("배치 길이 또는 위치 초과".into());
        }
        let h = self.cfg.hidden_size;
        let mut pos = Vec::with_capacity(4 * m);
        for i in 0..m {
            pos.extend_from_slice(&((start + i) as i32).to_le_bytes());
        }
        self.drv
            .memcpy_h2d_async_at(self.aux_ptr(self.aux.positions_dev), &pos, &self.stream)
            .map_err(|e| e.to_string())?;
        let sqrt_h = (h as f32).sqrt();
        let mut mm_keepalive: Option<(Vec<i32>, Vec<i32>, Vec<i32>)> = None;
        if spans.is_empty() {
            // 긴 청크는 u8 행·f16 스케일만 스레드로 모아 올리고(f32의 1/4) GPU가 같은 식으로 역양자화한다.
            let threads = std::thread::available_parallelism().map_or(1, |n| n.get()).min(8).min(m / 256);
            if threads > 1 {
                let mut raw = vec![0u8; m * h];
                let mut scales = vec![0u16; m];
                let (path, table, per) = (&self.embed_path, &self.embed_tokens, m.div_ceil(threads));
                let mapped = self.mapped_embed.as_ref().and_then(|(p, i)| p.shard_bytes(*i));
                std::thread::scope(|s| {
                    let jobs: Vec<_> = raw
                        .chunks_mut(per * h)
                        .zip(scales.chunks_mut(per))
                        .zip(tokens.chunks(per))
                        .map(|((rows, sc), part)| {
                            s.spawn(move || -> Result<(), String> {
                                let mut file = if mapped.is_none() {
                                    Some(File::open(path).map_err(|e| format!("임베딩 열기 실패: {e}"))?)
                                } else { None };
                                for ((row, s), &token) in rows.chunks_exact_mut(h).zip(sc.iter_mut()).zip(part) {
                                    *s = if let Some(bytes) = mapped {
                                        read_embed_raw(&mut std::io::Cursor::new(bytes), table, token, row)?
                                    } else {
                                        read_embed_raw(file.as_mut().ok_or("임베딩 파일 누락")?, table, token, row)?
                                    };
                                }
                                Ok(())
                            })
                        })
                        .collect();
                    jobs.into_iter()
                        .try_for_each(|j| j.join().map_err(|_| "임베딩 스레드 패닉".to_string())?)
                })?;
                // A8 버퍼는 첫 층 양자화 전까지 비어 있다(같은 스트림 순서).
                let (q, sx) = self.a8_ptrs();
                let sb = unsafe { std::slice::from_raw_parts(scales.as_ptr().cast::<u8>(), m * 2) };
                self.drv.memcpy_h2d_async_at(q, &raw, &self.stream).map_err(|e| e.to_string())?;
                self.drv.memcpy_h2d_async_at(sx, sb, &self.stream).map_err(|e| e.to_string())?;
                let (x, hi) = (self.scratch_ptr(self.scratch.x), h as i32);
                unsafe {
                    self.kernels.launch(
                        "gemma4_embed_rows",
                        plan(h.div_ceil(256), m, 256),
                        &self.stream,
                        &mut kargs![q, sx, x, hi, sqrt_h],
                    )?;
                }
            } else {
                let mut emb = vec![0f32; m * h];
                for (i, &token) in tokens.iter().enumerate() {
                    self.embed_row(token, sqrt_h, &mut emb[i * h..(i + 1) * h])?;
                }
                self.drv
                    .memcpy_h2d_async_at(self.scratch_ptr(self.scratch.x), f32_bytes(&emb), &self.stream)
                    .map_err(|e| e.to_string())?;
            }
        } else {
            // 이미지 스팬 행은 embed_vision 출력 f32를 그대로 주입한다(공식: sqrt(H) 미적용).
            let mut emb = vec![0f32; m * h];
            let mut row = 0usize;
            for sp in spans {
                if sp.len == 0 || sp.start < row || sp.start + sp.len > m || sp.data.len() < sp.len * h {
                    return Err("이미지 임베딩 스팬 범위/길이 오류".into());
                }
                for r in row..sp.start {
                    self.embed_row(tokens[r], sqrt_h, &mut emb[r * h..(r + 1) * h])?;
                }
                let n = sp.len * h;
                emb[sp.start * h..sp.start * h + n].copy_from_slice(&sp.data[..n]);
                row = sp.start + sp.len;
            }
            for r in row..m {
                self.embed_row(tokens[r], sqrt_h, &mut emb[r * h..(r + 1) * h])?;
            }
            self.drv
                .memcpy_h2d_async_at(self.scratch_ptr(self.scratch.x), f32_bytes(&emb), &self.stream)
                .map_err(|e| e.to_string())?;

            // 양방향 마스크: 토큰별 이미지 그룹 절대 경계 + 16행 블록별 스캔 하한/상한.
            let nb = m.div_ceil(16);
            let mut mg = vec![0i32; 2 * m];
            for sp in spans {
                let gs = (start + sp.start) as i32;
                let ge = (start + sp.start + sp.len) as i32;
                for r in sp.start..sp.start + sp.len {
                    mg[2 * r] = gs;
                    mg[2 * r + 1] = ge;
                }
            }
            let mut lo = vec![0i32; nb];
            let mut hi = vec![0i32; nb];
            let win = self.cfg.sliding_window as i64;
            for blk in 0..nb {
                let r0 = blk * 16;
                let r1 = (r0 + 16).min(m);
                let mut l = (start as i64 + r0 as i64 - win + 1).max(0) as i32;
                let mut hh = (start + (r0 + 15).min(m - 1) + 1) as i32;
                for r in r0..r1 {
                    let (gs, ge) = (mg[2 * r], mg[2 * r + 1]);
                    if ge > gs {
                        l = l.min(gs);
                        hh = hh.max(ge);
                    }
                }
                lo[blk] = l;
                hi[blk] = hh;
            }
            let off1 = (m * 8).next_multiple_of(256);
            let off2 = off1 + (nb * 4).next_multiple_of(256);
            let need = off2 + nb * 4;
            if self.mm_buf.as_ref().map_or(true, |b| b.len() < need) {
                self.mm_buf = Some(self.drv.mem_alloc(need.max(1)).map_err(|e| e.to_string())?);
            }
            let base = self.mm_buf.as_ref().ok_or("mm 버퍼 누락")?.as_raw();
            let as_bytes = |v: &[i32]| unsafe {
                std::slice::from_raw_parts(v.as_ptr().cast::<u8>(), std::mem::size_of_val(v))
            };
            self.drv.memcpy_h2d_async_at(base, as_bytes(&mg), &self.stream).map_err(|e| e.to_string())?;
            self.drv.memcpy_h2d_async_at(base + off1 as u64, as_bytes(&lo), &self.stream).map_err(|e| e.to_string())?;
            self.drv.memcpy_h2d_async_at(base + off2 as u64, as_bytes(&hi), &self.stream).map_err(|e| e.to_string())?;
            self.mm_mask = Some(MmMask {
                mg: base,
                lo: base + off1 as u64,
                hi: base + off2 as u64,
            });
            mm_keepalive = Some((mg, lo, hi));
        }
        self.kv_pos = start;
        // HD-DEC-LONG: M <= 8 행 묶음의 마지막 위치가 희소면 요약 보충 후 희소 커널(청크는 프리필 경로 그대로).
        self.sdec_invalidate(start);
        let sparse = if m <= VERIFY { self.sdec_prepare(start, end - 1)? } else { SdecMode::Off };
        let enq = self.enqueue_rows(m, logits_rows, taps, sparse);
        self.mm_mask = None;
        enq?;
        let mut out = vec![0f32; logits_rows * self.cfg.vocab_size];
        if !out.is_empty() {
            let ptr = if logits_rows > 1 {
                self.batch.work.as_raw()
            } else {
                self.scratch_ptr(self.scratch.logits)
            };
            let bytes = unsafe {
                std::slice::from_raw_parts_mut(out.as_mut_ptr().cast::<u8>(), out.len() * 4)
            };
            self.drv
                .memcpy_d2h_async_at(bytes, ptr, &self.stream)
                .map_err(|e| e.to_string())?;
        }
        self.stream.synchronize().map_err(|e| e.to_string())?;
        drop(mm_keepalive);
        self.kv_pos = end;
        self.tap_rows = taps.map_or(0, |(_, r0)| m - r0);
        Ok(out)
    }

    /// HD-PF-2000: 길이 `len`을 청크 행 상한 안에서 같은 크기(64행 배수)로 나눈 청크 크기. 고정 분할의 작은 꼬리
    /// (예: 4096 = 3072 + 1024)가 GEMM 효율과 청크마다 반복되는 가중치 언팩을 낭비하지 않게 한다.
    /// `HD_EXACT_PREFILL=1`은 기존 고정 분할을 그대로 쓴다.
    fn chunk_step(&self, len: usize) -> usize {
        let rows = self.scratch.rows;
        if self.batch.pfa.exact {
            return rows;
        }
        let n = len.div_ceil(rows).max(1);
        len.div_ceil(n).next_multiple_of(64).min(rows)
    }

    pub(super) fn chunk_prefill(
        &mut self,
        tokens: &[u32],
        start: usize,
    ) -> Result<Vec<f32>, String> {
        if start > self.cfg.max_ctx || tokens.len() > self.cfg.max_ctx - start {
            return Err("프리필 문맥 초과".into());
        }
        let mut out = Vec::new();
        let step = self.chunk_step(tokens.len());
        for (i, part) in tokens.chunks(step).enumerate() {
            let offset = i * step;
            out = self.run_rows(
                part,
                start + offset,
                usize::from(offset + part.len() == tokens.len()),
                None,
            )?;
            self.rewind_floor = self.kv_pos;
        }
        Ok(out)
    }

    /// 연속한 1~8개 타깃 입력을 한 번에 검증한다. 반환은 행 우선 [M, vocab].
    /// 탭은 요청 순서대로 층 종료 후 잔차(다음 RMSNorm 전)를 복사한다.
    pub fn forward_batch_tokens(
        &mut self,
        tokens: &[u32],
        start_pos: usize,
        capture_taps: Option<&[usize]>,
    ) -> Result<Vec<f32>, String> {
        let m = tokens.len();
        if !(1..=VERIFY).contains(&m) || start_pos != self.kv_pos {
            return Err(format!("검증은 현재 KV 위치에서 1~{VERIFY}행만 허용"));
        }
        if let Some(ids) = capture_taps {
            if ids.iter().any(|&i| i >= self.layers.len()) {
                return Err("탭 층 번호 초과".into());
            }
            self.reserve_taps(VERIFY, ids.len())?;
        }
        let result = self.run_rows(tokens, start_pos, m, capture_taps.map(|t| (t, 0)))?;
        // 첫 행은 확정 토큰. 나머지 최대 7행은 미확정이며 다음 쓰기가 자연히 대체한다.
        self.rewind_floor = start_pos + 1;
        Ok(result)
    }

    /// 다음 추론 전까지 유효한 [5,M,H] f32 디바이스 주소와 M.
    pub fn captured_taps(&self) -> Option<(u64, usize)> {
        self.taps
            .as_ref()
            .filter(|_| self.tap_rows > 0)
            .map(|b| (b.as_raw(), self.tap_rows))
    }

    /// HD-P3-D: 탭 버퍼를 최소 `rows`행 × `ntaps`개([ntaps][rows][H] f32)로 확보한다. 주소가 바뀌면 검증 그래프를 버린다.
    pub fn reserve_taps(&mut self, rows: usize, ntaps: usize) -> Result<(), String> {
        if self.taps.is_some() && self.tap_cap >= rows && self.tap_n >= ntaps {
            return Ok(());
        }
        let (rows, ntaps) = (rows.max(VERIFY).max(self.tap_cap), ntaps.max(self.tap_n).max(1));
        self.taps = Some(self.drv.mem_alloc(ntaps * rows * self.cfg.hidden_size * 4).map_err(|e| e.to_string())?);
        (self.tap_cap, self.tap_n) = (rows, ntaps);
        self.verify_graph = Default::default();
        Ok(())
    }

    /// HD-P3-D: 탭 버퍼 디바이스 주소와 용량(행).
    pub fn taps_buffer(&self) -> Option<(u64, usize)> {
        self.taps.as_ref().map(|b| (b.as_raw(), self.tap_cap))
    }

    /// 직전 `forward_token` 실행의 마지막 층 잔차(`scratch.x`) 1행을 탭 버퍼 0행에 복사한다.
    /// 이미지 요청에서 마지막 프롬프트 토큰만 1행 디코드로 계산할 때 MTP 드래프터 입력을 유지한다.
    pub fn store_last_hidden_to_taps(&self) -> Result<(), String> {
        let taps = self.taps.as_ref().ok_or("탭 버퍼 없음")?;
        let src = self.scratch_ptr(self.scratch.x);
        let bytes = self.cfg.hidden_size * 4;
        self.drv
            .memcpy_dtod_async_at(taps.as_raw(), src, bytes, &self.stream)
            .map_err(|e| format!("탭 D2D 복사 실패: {e}"))?;
        self.stream.synchronize().map_err(|e| format!("탭 복사 동기화 실패: {e}"))?;
        Ok(())
    }

    /// HD-P3-D: 연속 1~8개 입력을 검증하고 행별 argmax(GPU, `argmax_f32_kernel`: NaN→-inf, 동점은 작은 ID)만
    /// 돌려준다. 로짓 [M, vocab] D2H와 호스트 argmax가 없다. `taps`면 층 종료 잔차 [5][M][H]도 캡처한다.
    /// M=4~8·탭 캡처는 행 수별 CUDA Graph로 캐시한다(`HD_CUDA_GRAPH`). 행 로짓은 [`Self::forward_batch_tokens`]와 같은
    /// `enqueue_rows` 산출이라 AR M=1과 비트 동일하다.
    ///
    /// If policy selection fails after the GPU writes KV, the entire sequence is discarded.
    /// Start a new prefill at position 0 before resuming generation. This recovery applies
    /// to a synchronized no-candidate result, independently of CUDA execution errors.
    pub fn verify_greedy(
        &mut self,
        tokens: &[u32],
        start_pos: usize,
        taps: Option<&[usize]>,
    ) -> Result<Vec<u32>, String> {
        let m = tokens.len();
        if !(1..=VERIFY).contains(&m) || start_pos != self.kv_pos {
            return Err(format!("검증은 현재 KV 위치에서 1~{VERIFY}행만 허용"));
        }
        let end = start_pos.checked_add(m).ok_or("위치 오버플로")?;
        if end > self.cfg.max_ctx || end > i32::MAX as usize {
            return Err("검증 위치가 max_ctx 초과".into());
        }
        if let Some(ids) = taps {
            if ids.iter().any(|&i| i >= self.layers.len()) {
                return Err("탭 층 번호 초과".into());
            }
            self.reserve_taps(VERIFY, ids.len())?;
        }
        if self.verify_ids.is_none() {
            // [0..64]: out_ids[VERIFY], [256..256+VERIFY*256]: part_v, [256+VERIFY*256..]: part_i
            let bytes = (256 + 2 * VERIFY * 64 * 4).next_multiple_of(256);
            self.verify_ids = Some(self.drv.mem_alloc(bytes).map_err(|e| e.to_string())?);
        }
        let h = self.cfg.hidden_size;
        let mut pos_buf = [0u8; 4 * VERIFY];
        for i in 0..m {
            pos_buf[4 * i..4 * i + 4].copy_from_slice(&((start_pos + i) as i32).to_le_bytes());
        }
        let sqrt_h = (h as f32).sqrt();
        if self.embed_host.len() < m * h {
            self.embed_host.resize(m * h, 0.0);
        }
        for (i, &token) in tokens.iter().enumerate() {
            let mut row = std::mem::take(&mut self.embed_host);
            let res = self.embed_row(token, sqrt_h, &mut row[i * h..(i + 1) * h]);
            self.embed_host = row;
            res?;
        }
        self.drv
            .memcpy_h2d_async_at(self.aux_ptr(self.aux.positions_dev), &pos_buf[..4 * m], &self.stream)
            .map_err(|e| e.to_string())?;
        self.drv
            .memcpy_h2d_async_at(self.scratch_ptr(self.scratch.x), f32_bytes(&self.embed_host[..m * h]), &self.stream)
            .map_err(|e| e.to_string())?;
        self.kv_pos = start_pos;
        let tap_arg = taps.map(|t| (t, 0usize));
        // HD-DEC-LONG: 마지막 행이 희소면 요약 보충(그래프 밖) 후 희소 검증 그래프(슬롯 1). 경계 혼합 묶음은 eager.
        self.sdec_invalidate(start_pos);
        let sparse = self.sdec_prepare(start_pos, end - 1)?;
        let si = usize::from(sparse.on());
        let cached = self.use_graph
            && ((m == 1 && taps.is_none()) || ((4..=VERIFY).contains(&m) && taps.is_some()))
            && sparse != SdecMode::Mixed;
        if cached {
            let key = taps.unwrap_or(&[]).to_vec();
            if self.verify_graph[si][m - 1].as_ref().map_or(true, |(_, k)| *k != key) {
                self.verify_graph[si][m - 1] = None;
                self.stream.synchronize().map_err(|e| e.to_string())?;
                self.stream
                    .begin_capture(StreamCaptureMode::ThreadLocal)
                    .map_err(|e| format!("검증 그래프 캡처 시작 실패: {e}"))?;
                let r = self.enqueue_rows(m, m, tap_arg, sparse).and_then(|_| self.enqueue_argmax(m));
                let g = self.stream.end_capture().map_err(|e| format!("검증 그래프 캡처 종료 실패: {e}"))?;
                r?;
                let exec = g.instantiate(0).map_err(|e| format!("검증 그래프 인스턴스화 실패: {e}"))?;
                self.verify_graph[si][m - 1] = Some((exec, key));
            }
            if let Some((g, _)) = &self.verify_graph[si][m - 1] {
                g.launch(&self.stream).map_err(|e| format!("검증 그래프 리플레이 실패: {e}"))?;
            }
        } else {
            self.enqueue_rows(m, m, tap_arg, sparse)?;
            self.enqueue_argmax(m)?;
        }
        let mut raw = [0u8; 4 * VERIFY];
        let ids_dev = self.verify_ids.as_ref().ok_or("검증 ID 버퍼 없음")?.as_raw();
        self.drv
            .memcpy_d2h_async_at(&mut raw[..4 * m], ids_dev, &self.stream)
            .map_err(|e| e.to_string())?;
        self.stream.synchronize().map_err(|e| e.to_string())?;
        let ids: Vec<_> = raw[..4 * m].chunks_exact(4)
            .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        if ids.contains(&u32::MAX) {
            self.reset_kv();
            return Err("no selectable output token after applying suppress_tokens; KV reset, prefill again from position 0".into());
        }
        self.kv_pos = end;
        self.tap_rows = if taps.is_some() { m } else { 0 };
        self.rewind_floor = start_pos + 1;
        Ok(ids)
    }

    /// 검증 로짓 행별 argmax(HD-SURG-1: 64블록 2-Pass 병렬 argmax, `M=1..8` 공용).
    fn enqueue_argmax(&self, m: usize) -> Result<(), String> {
        let logits = if m > 1 { self.batch.work.as_raw() } else { self.scratch_ptr(self.scratch.logits) };
        let base = self.verify_ids.as_ref().ok_or("검증 ID 버퍼 없음")?.as_raw();
        let (part_v, part_i) = (base + 256, base + 256 + (VERIFY * 64 * 4) as u64);
        let vocab = self.cfg.vocab_size as u32;
        if let Some(ids) = &self.suppressed_tokens_dev {
            self.kernels.argmax_2pass_suppressed(&self.stream, logits, vocab, vocab, base,
                part_v, part_i, m, (ids.as_raw(), self.suppressed_tokens.len() as u32))
        } else {
            self.kernels.argmax_2pass(&self.stream, logits, vocab, vocab, base, part_v, part_i, m)
        }
    }

    /// HD-P3-D: [`Self::prefill_tokens`]와 같은 분할(청크/M=1)·같은 커널로 프리필하면서 위치 `tap_from` 이후 행의
    /// 탭을 캡처하고, 실행 단위가 끝날 때마다 `on_taps(self, 행 수, 첫 위치)`를 부른다. 탭 버퍼에는 [5][행 수][H]로
    /// 남는다. 캡처는 층 끝 잔차 D2D 복사만 더하므로 KV·로짓은 탭 없는 프리필과 비트 동일하다.
    pub fn prefill_tokens_tapped(
        &mut self,
        tokens: &[u32],
        start_pos: usize,
        ids: &[usize],
        tap_from: usize,
        mut on_taps: impl FnMut(&mut Self, usize, usize) -> Result<(), String>,
    ) -> Result<Vec<f32>, String> {
        if tokens.is_empty() {
            return Err("prefill_tokens_tapped: 빈 토큰 시퀀스".into());
        }
        if ids.iter().any(|&i| i >= self.layers.len()) {
            return Err("탭 층 번호 초과".into());
        }
        let total = start_pos.checked_add(tokens.len()).ok_or("프리필 위치 오버플로")?;
        let need = total.saturating_sub(tap_from.max(start_pos));
        let cap = if self.taps.is_some() && self.tap_n >= ids.len() { self.tap_cap } else { 0 };
        if need > cap {
            return Err(format!("탭 버퍼 {cap}행 < 캡처 {need}행(reserve_taps 필요)"));
        }
        if self.chunk && tokens.len() > VERIFY {
            if start_pos > self.cfg.max_ctx || tokens.len() > self.cfg.max_ctx - start_pos {
                return Err("프리필 문맥 초과".into());
            }
            let mut out = Vec::new();
            let step = self.chunk_step(tokens.len());
            for (i, part) in tokens.chunks(step).enumerate() {
                let p0 = start_pos + i * step;
                let r0 = tap_from.saturating_sub(p0).min(part.len());
                let taps = (r0 < part.len()).then_some((ids, r0));
                out = self.run_rows(part, p0, usize::from(p0 + part.len() == total), taps)?;
                self.rewind_floor = self.kv_pos;
                if taps.is_some() {
                    on_taps(self, part.len() - r0, p0 + r0)?;
                }
            }
            return Ok(out);
        }
        let mut out = Vec::new();
        for (i, &tok) in tokens.iter().enumerate() {
            let pos = start_pos + i;
            let last = pos + 1 == total;
            if pos >= tap_from {
                out = self.run_rows(&[tok], pos, usize::from(last), Some((ids, 0)))?;
                self.rewind_floor = self.kv_pos;
                on_taps(self, 1, pos)?;
            } else if let Some(l) = self.forward_token(tok, pos, last)? {
                out = l;
            }
        }
        Ok(out)
    }

    /// HD-P4A 서빙: [`Gemma4GpuExec::prefill_tokens`](`taps = None`)·[`Self::prefill_tokens_tapped`](`taps =
    /// Some((탭 층, tap_from))`)와 같은 분할(청크/M=1)·같은 커널로 프리필하되, 실행 단위(청크 또는 M=1 토큰)를
    /// 시작하기 전마다 `cancel()`을 검사한다. 반환 `(로짓, 끝난 위치)`: 완료면 `(Some(마지막 행 로짓), 끝)`,
    /// 취소면 `(None, 마지막으로 끝난 단위의 끝)`(그 앞 KV는 유효). KV·로짓은 기존 두 함수와 비트 동일하다
    /// (같은 `run_rows`/`forward_token`).
    pub fn prefill_cancellable(
        &mut self,
        tokens: &[u32],
        start_pos: usize,
        taps: Option<(&[usize], usize)>,
        cancel: &dyn Fn() -> bool,
        mut on_taps: impl FnMut(&mut Self, usize, usize) -> Result<(), String>,
    ) -> Result<(Option<Vec<f32>>, usize), String> {
        if tokens.is_empty() {
            return Err("prefill_cancellable: 빈 토큰 시퀀스".into());
        }
        let total = start_pos.checked_add(tokens.len()).ok_or("프리필 위치 오버플로")?;
        if let Some((ids, tap_from)) = taps {
            if ids.iter().any(|&i| i >= self.layers.len()) {
                return Err("탭 층 번호 초과".into());
            }
            let need = total.saturating_sub(tap_from.max(start_pos));
            let cap = if self.taps.is_some() && self.tap_n >= ids.len() { self.tap_cap } else { 0 };
            if need > cap {
                return Err(format!("탭 버퍼 {cap}행 < 캡처 {need}행(reserve_taps 필요)"));
            }
        }
        if self.chunk && tokens.len() > VERIFY {
            if start_pos > self.cfg.max_ctx || tokens.len() > self.cfg.max_ctx - start_pos {
                return Err("프리필 문맥 초과".into());
            }
            let mut out = Vec::new();
            let step = self.chunk_step(tokens.len());
            for (i, part) in tokens.chunks(step).enumerate() {
                let p0 = start_pos + i * step;
                if cancel() {
                    return Ok((None, p0));
                }
                let unit_taps = taps.and_then(|(ids, from)| {
                    let r0 = from.saturating_sub(p0).min(part.len());
                    (r0 < part.len()).then_some((ids, r0))
                });
                out = self.run_rows(part, p0, usize::from(p0 + part.len() == total), unit_taps)?;
                self.rewind_floor = self.kv_pos;
                if let Some((_, r0)) = unit_taps {
                    on_taps(self, part.len() - r0, p0 + r0)?;
                }
            }
            return Ok((Some(out), total));
        }
        let mut out = Vec::new();
        for (i, &tok) in tokens.iter().enumerate() {
            let pos = start_pos + i;
            if cancel() {
                return Ok((None, pos));
            }
            let last = pos + 1 == total;
            match taps {
                Some((ids, from)) if pos >= from => {
                    out = self.run_rows(&[tok], pos, usize::from(last), Some((ids, 0)))?;
                    self.rewind_floor = self.kv_pos;
                    on_taps(self, 1, pos)?;
                }
                _ => {
                    if let Some(l) = self.forward_token(tok, pos, last)? {
                        out = l;
                    }
                }
            }
        }
        Ok((Some(out), total))
    }

    /// 이미지 임베딩 스팬을 주입하는 멀티모달 프리필(양방향 이미지 그룹 마스크).
    /// `spans.start`는 `tokens` 기준 0-기반이며, 이미지 그룹은 청크 경계에서 절대 분리되지 않는다.
    pub fn prefill_mm_cancellable(
        &mut self,
        tokens: &[u32],
        start_pos: usize,
        spans: &[ImageEmbedSpan<'_>],
        taps: Option<(&[usize], usize)>,
        cancel: &dyn Fn() -> bool,
        mut on_taps: impl FnMut(&mut Self, usize, usize) -> Result<(), String>,
    ) -> Result<(Option<Vec<f32>>, usize), String> {
        if spans.is_empty() {
            return self.prefill_cancellable(tokens, start_pos, taps, cancel, on_taps);
        }
        if tokens.is_empty() {
            return Err("prefill_mm_cancellable: 빈 토큰 시퀀스".into());
        }
        let total = start_pos.checked_add(tokens.len()).ok_or("프리필 위치 오버플로")?;
        let h = self.cfg.hidden_size;
        let mut prev_end = 0usize;
        for sp in spans {
            if sp.len == 0
                || sp.start < prev_end
                || sp.start.checked_add(sp.len).is_none_or(|e| e > tokens.len())
                || sp.data.len() < sp.len * h
            {
                return Err("이미지 임베딩 스팬이 정렬·범위 계약을 위반".into());
            }
            if sp.len > self.scratch.rows {
                return Err(format!(
                    "이미지 토큰 {}개가 청크 상한 {}행을 초과",
                    sp.len, self.scratch.rows
                ));
            }
            prev_end = sp.start + sp.len;
        }
        if let Some((ids, tap_from)) = taps {
            if ids.iter().any(|&i| i >= self.layers.len()) {
                return Err("탭 층 번호 초과".into());
            }
            let need = total.saturating_sub(tap_from.max(start_pos));
            let cap = if self.taps.is_some() && self.tap_n >= ids.len() { self.tap_cap } else { 0 };
            if need > cap {
                return Err(format!("탭 버퍼 {cap}행 < 캡처 {need}행(reserve_taps 필요)"));
            }
        }
        if start_pos > self.cfg.max_ctx || tokens.len() > self.cfg.max_ctx - start_pos {
            return Err("프리필 문맥 초과".into());
        }
        let step = self.chunk_step(tokens.len()).max(1);
        let mut out = Vec::new();
        let mut pos = 0usize;
        while pos < tokens.len() {
            let mut end = pos;
            while end < tokens.len() {
                if let Some(sp) = spans.iter().find(|s| s.start == end) {
                    if end > pos && end + sp.len > pos + step {
                        break;
                    }
                    end += sp.len;
                    if end >= pos + step {
                        break;
                    }
                } else {
                    if end - pos >= step {
                        break;
                    }
                    end += 1;
                }
            }
            if end == pos {
                return Err("멀티모달 청크 분할 실패".into());
            }
            let part = &tokens[pos..end];
            let p0 = start_pos.checked_add(pos).ok_or("프리필 위치 오버플로")?;
            if cancel() {
                return Ok((None, p0));
            }
            let logits_rows = usize::from(p0 + part.len() == total);
            let unit_taps = taps.and_then(|(ids, from)| {
                let r0 = from.saturating_sub(p0).min(part.len());
                (r0 < part.len()).then_some((ids, r0))
            });
            let local_spans: Vec<ImageEmbedSpan<'_>> = spans
                .iter()
                .filter(|s| s.start >= pos && s.start + s.len <= end)
                .map(|s| ImageEmbedSpan { start: s.start - pos, len: s.len, data: s.data })
                .collect();
            if local_spans.is_empty() {
                if part.len() > VERIFY {
                    out = self.run_rows(part, p0, logits_rows, unit_taps)?;
                    self.rewind_floor = self.kv_pos;
                    if let Some((_, r0)) = unit_taps {
                        on_taps(self, part.len() - r0, p0 + r0)?;
                    }
                } else {
                    for (i, &tok) in part.iter().enumerate() {
                        let p = p0 + i;
                        if cancel() {
                            return Ok((None, p));
                        }
                        let last = p + 1 == total;
                        match taps {
                            Some((ids, from)) if p >= from => {
                                out = self.run_rows(&[tok], p, usize::from(last), Some((ids, 0)))?;
                                self.rewind_floor = self.kv_pos;
                                on_taps(self, 1, p)?;
                            }
                            _ => {
                                if let Some(l) = self.forward_token(tok, p, last)? {
                                    out = l;
                                }
                            }
                        }
                    }
                }
            } else {
                out = self.run_rows_with_spans(part, p0, logits_rows, unit_taps, &local_spans)?;
                self.rewind_floor = self.kv_pos;
                if let Some((_, r0)) = unit_taps {
                    on_taps(self, part.len() - r0, p0 + r0)?;
                }
            }
            pos = end;
        }
        Ok((Some(out), total))
    }

    /// 직전 검증에서 거절된 꼬리를 버린다. KV 복사나 재실행은 없다.
    pub fn rewind_verified(&mut self, pos: usize) -> Result<(), String> {
        if pos < self.rewind_floor || pos > self.kv_pos {
            return Err("검증 범위 밖 되감기".into());
        }
        self.kv_pos = pos;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::driver::CU_STREAM_NON_BLOCKING;
    use crate::ops_ref::f32_to_f16_rne;

    fn fwht(v: &mut [f64]) {
        let mut h = 1;
        while h < v.len() {
            for i in (0..v.len()).step_by(2 * h) {
                for j in i..i + h {
                    let (a, b) = (v[j], v[j + h]);
                    v[j] = a + b;
                    v[j + h] = a - b;
                }
            }
            h *= 2;
        }
    }

    #[test]
    fn work_bytes_extends_sparse_only_when_gate_up_is_too_small() {
        let cfg = |dense_inter: usize, is_moe: bool, n_heads: usize, n_kv_global: usize, moe_inter: usize| {
            Gemma4GpuConfig {
                hidden_size: 2816,
                num_layers: 30,
                layer_is_global: vec![true; 30],
                head_dim_swa: 256,
                head_dim_global: 512,
                n_heads,
                n_kv_swa: n_kv_global,
                n_kv_global,
                attention_k_eq_v: true,
                sliding_window: 1024,
                num_kv_shared_layers: 0,
                is_moe,
                num_experts: if is_moe { 128 } else { 0 },
                top_k: if is_moe { 8 } else { 0 },
                moe_inter,
                dense_inter,
                vocab_size: 262_144,
                max_ctx: 262_144,
                kv_is_int8: true,
            }
        };
        let w = crate::gemma4_weights::test_empty_weights();
        let rows = 4096;
        let c26 = cfg(2112, true, 16, 2, 704);
        let c12 = cfg(15_360, false, 16, 1, 0);
        let c31 = cfg(21_504, false, 32, 4, 0);
        let pfa26 = PfAttnCfg::from_env(c26.n_kv_global);
        let need26 = sparse_global_work_bytes(&c26, rows, &pfa26);
        let got26 = work_bytes(&w, &c26, rows, true).unwrap();
        let base26 = work_bytes_base(&w, &c26, rows, true).unwrap();
        assert!(got26 >= need26, "26B work {} < sparse need {}", got26, need26);
        assert_eq!(got26, base26.max(need26));
        assert!(rows * 2 * c26.dense_inter * 4 < need26);
        // 12B·31B는 gate_up이 희소 요구량 이상이라 작업 공간이 1 B도 늘지 않는다.
        for (name, c) in [("12B", &c12), ("31B", &c31)] {
            let pfa = PfAttnCfg::from_env(c.n_kv_global);
            let need = sparse_global_work_bytes(c, rows, &pfa);
            let gate_up = rows * 2 * c.dense_inter * 4;
            assert!(gate_up >= need, "{name}: gate_up {gate_up} < sparse need {need}");
            assert_eq!(
                work_bytes(&w, c, rows, true).unwrap(),
                work_bytes_base(&w, c, rows, true).unwrap(),
                "{name}: work_bytes 확장됨"
            );
        }
    }

    #[test]
    fn sparse_default_multi_kv_true_low_kv_false_with_env_override() {
        assert!(sparse_default(4, false, None));
        assert!(!sparse_default(1, false, None));
        assert!(!sparse_default(2, false, None));
        assert!(sparse_default(1, false, Some("1")));
        assert!(sparse_default(2, false, Some("1")));
        assert!(!sparse_default(4, false, Some("0")));
        assert!(!sparse_default(4, true, None));
        assert!(!sparse_default(4, false, Some("off")));
    }

    fn ref_sp_row(s: usize, spb: usize, b: usize, m: usize, qblk: usize) -> usize {
        let blk = s / spb;
        let j = s % spb;
        let (r0, r1) = (blk * qblk, (blk + 1) * qblk);
        let r1 = r1.min(m);
        let len = (r1 - r0).max(1);
        debug_assert!(blk < b);
        if len >= spb && blk + 1 == b {
            r0 + ((j + 1) * len) / spb - 1
        } else if len >= spb {
            r0 + (j * len) / spb
        } else {
            r0 + (j * len) / spb
        }
    }

    /// 블록별 표본이 각 블록 범위 안에 있고, 마지막 블록은 끝(마지막 행)에 정렬되는지 검증.
    #[test]
    fn sparse_block_sampling_tail_aligned_and_in_range() {
        for &(m, qblk, sample) in &[(4096usize, 256usize, 256usize), (1000, 256, 256), (96, 256, 64), (4096, 128, 256)] {
            let pfa = PfAttnCfg {
                exact: false, one: true, sparse: true, from: 0, sink_tiles: 4, local: 1024,
                topk_tiles: 64, sample, tail: 256, alpha: 0.25, qblk, gl_mask: u64::MAX, tail_gl_mask: u64::MAX,
            };
            let (b, spb) = sparse_block_shape(&pfa, m);
            assert_eq!(b, m.div_ceil(qblk));
            let last_blk = b - 1;
            let mut last_rows = Vec::new();
            for s in 0..b * spb {
                let r = ref_sp_row(s, spb, b, m, qblk);
                let blk = s / spb;
                assert!(r >= blk * qblk && r < m, "m={m} blk={blk} r={r}");
                if blk == last_blk { last_rows.push(r); }
            }
            assert_eq!(*last_rows.last().unwrap(), m - 1, "마지막 표본은 마지막 행");
            assert!(last_rows.windows(2).all(|w| w[0] <= w[1]), "끝 정렬 표본 단조");
        }
    }

    /// 커널과 같은 규칙의 참조 선택기: 예산 절반 전체 점수순 + 절반 Q헤드 라운드로빈 + 1위 인접 ±1.
    fn ref_mix_select(scores: &[Vec<f32>], k: usize) -> Vec<usize> {
        let g = scores.len();
        let n = scores[0].len();
        let kph = 16usize;
        let mut top: Vec<Vec<(f32, usize)>> = Vec::new();
        for h in 0..g {
            let mut ord: Vec<usize> = (0..n).collect();
            ord.sort_by(|&a, &b| scores[h][b].partial_cmp(&scores[h][a]).unwrap().then(a.cmp(&b)));
            ord.truncate(kph);
            top.push(ord.into_iter().map(|i| (scores[h][i], i)).collect());
        }
        let mut seen = vec![false; n];
        let mut picked = 0usize;
        let nbr_budget = 8.min(k >> 3);
        let rr_cap = k - nbr_budget;
        let g_cap = rr_cap >> 1;
        while picked < g_cap {
            let mut best = (-f32::INFINITY, usize::MAX, 0usize);
            for h in 0..g {
                for (r, &(sc, idx)) in top[h].iter().enumerate() {
                    if seen[idx] { continue; }
                    if sc > best.0 || (sc == best.0 && idx < best.1) { best = (sc, idx, h); let _ = r; }
                }
            }
            if best.1 == usize::MAX { break; }
            seen[best.1] = true;
            let _ = best.2;
            picked += 1;
        }
        for r in 0..kph {
            if picked >= rr_cap { break; }
            for (_, idx) in top.iter().map(|t| t[r]) {
                if picked >= rr_cap { break; }
                if !seen[idx] { seen[idx] = true; picked += 1; }
            }
        }
        for h in 0..g {
            if picked >= k { break; }
            let idx = top[h][0].1;
            for v in [idx.wrapping_sub(1), idx + 1] {
                if picked >= k { break; }
                if v < n && !seen[v] { seen[v] = true; picked += 1; }
            }
        }
        // 후보 소진 시 전체 스캔 폴백(커널과 동일: 중복 없이 k 고정).
        while picked < k {
            let mut best = (-f32::INFINITY, usize::MAX);
            for t in 0..n {
                if seen[t] { continue; }
                let mv = (0..g).map(|h| scores[h][t]).fold(-f32::INFINITY, f32::max);
                if mv > best.0 { best = (mv, t); }
            }
            if best.1 == usize::MAX { break; }
            seen[best.1] = true;
            picked += 1;
        }
        (0..n).filter(|&i| seen[i]).collect()
    }

    /// 라운드로빈이 약한 헤드의 상위 후보를 살리고, 1위 인접 ±1을 보강하며, 오름차순·중복 제거·k 고정인지 검증.
    #[test]
    fn sparse_mix_selection_round_robin_and_neighbor_sorted() {
        let (g, n, k) = (8usize, 200usize, 64usize);
        let mut scores = vec![vec![0.0f32; n]; g];
        for h in 0..g {
            // 강한 헤드가 0번에 지배적이어도 헤드별 1위와 인접 타일이 살아남아야 한다.
            scores[h][10 + 20 * h] = 100.0 - h as f32;
            scores[h][10 + 20 * h - 1] = 1.0 - h as f32 * 0.01;
            scores[h][10 + 20 * h + 1] = 1.0 - h as f32 * 0.01;
        }
        scores[0][0] = 1000.0; // 전체 점수순 1위
        let out = ref_mix_select(&scores, k);
        assert_eq!(out.len(), k);
        assert!(out.windows(2).all(|w| w[0] < w[1]), "오름차순·중복 없음");
        assert!(out.contains(&0), "전체 점수순 포함");
        for h in 0..g {
            let idx = 10 + 20 * h;
            assert!(out.contains(&idx), "헤드 {h} 1위 포함");
            assert!(out.contains(&(idx - 1)) || out.contains(&(idx + 1)), "헤드 {h} 인접 보강");
        }
    }

    /// 청크 임베딩 GPU 역양자화가 CPU `lookup_embed_scaled` 식과 비트 동일한가.
    #[test]
    #[ignore = "SM86 GPU 필요"]
    fn gpu_embed_rows_matches_cpu() {
        let drv = CudaDriver::load().unwrap();
        drv.init().unwrap();
        let ctx = drv.primary_ctx_retain(0).unwrap();
        drv.ctx_set_current(ctx).unwrap();
        let g4 = Gemma4Kernels::load(&drv).unwrap();
        let st = drv.stream_create(CU_STREAM_NON_BLOCKING).unwrap();
        let (m, h) = (37usize, 5376usize);
        let mut s = 0x9e37_79b9_7f4a_7c15u64;
        let mut rnd = || {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            s
        };
        let raw: Vec<u8> = (0..m * h).map(|_| rnd() as u8).collect();
        let sc: Vec<u16> = (0..m).map(|_| f32_to_f16_rne((rnd() % 1000) as f32 * 3e-5 + 1e-6)).collect();
        let sqrt_h = (h as f32).sqrt();
        let d_raw = drv.mem_alloc(m * h).unwrap();
        let d_sc = drv.mem_alloc(m * 2).unwrap();
        let d_out = drv.mem_alloc(m * h * 4).unwrap();
        st.memcpy_h2d_async(&d_raw, &raw).unwrap();
        st.memcpy_h2d_async(&d_sc, unsafe { std::slice::from_raw_parts(sc.as_ptr().cast::<u8>(), m * 2) }).unwrap();
        let (a, b, c, hi) = (d_raw.as_raw(), d_sc.as_raw(), d_out.as_raw(), h as i32);
        unsafe {
            g4.launch("gemma4_embed_rows", plan(h.div_ceil(256), m, 256), &st, &mut kargs![a, b, c, hi, sqrt_h])
                .unwrap();
        }
        let mut out = vec![0u8; m * h * 4];
        st.memcpy_d2h_async(&mut out, &d_out).unwrap();
        st.synchronize().unwrap();
        for r in 0..m {
            let scale = crate::ops_ref::f16_to_f32(sc[r]);
            for i in 0..h {
                let want = (scale * ((raw[r * h + i] as i32 - 128) as f32)) * sqrt_h;
                let o = 4 * (r * h + i);
                assert_eq!(f32::from_le_bytes(out[o..o + 4].try_into().unwrap()).to_bits(), want.to_bits());
            }
        }
    }

    /// `gemma4_gu_a8` 1-Pass를 f64 CPU 참조(에필로그 → S·H128/√128 → GeGLU → H_rot·S → 행 A8)와 비교한다.
    #[test]
    #[ignore = "SM86 GPU 필요"]
    fn gpu_gu_a8_matches_f64_reference() {
        let drv = CudaDriver::load().unwrap();
        drv.init().unwrap();
        let ctx = drv.primary_ctx_retain(0).unwrap();
        drv.ctx_set_current(ctx).unwrap();
        let g4 = Gemma4Kernels::load(&drv).unwrap();
        let st = drv.stream_create(CU_STREAM_NON_BLOCKING).unwrap();
        assert_eq!(gu_a8_variant(15360, 1024), Some(("gemma4_gu_a8", 512)));
        assert_eq!(gu_a8_variant(21504, 256), Some(("gemma4_gu_a8_w32", 1024)));
        assert_eq!(gu_a8_variant(4096, 2048), None);
        for (m, k, rot) in [(5usize, 15360usize, 1024usize), (3, 21504, 256), (4, 2048, 128), (2, 4096, 1024)] {
            let (name, threads) = gu_a8_variant(k, rot).unwrap();
            let mut s = 0x2545_f491_4f6c_dd1du64 ^ (k as u64) ^ ((rot as u64) << 32);
            let mut rnd = || {
                s ^= s << 13;
                s ^= s >> 7;
                s ^= s << 17;
                s
            };
            let acc: Vec<i32> = (0..2 * m * k).map(|_| (rnd() % 100_001) as i32 - 50_000).collect();
            let sx: Vec<f32> = (0..m).map(|_| 5e-4 + (rnd() % 1000) as f32 * 1e-6).collect();
            let sq: Vec<f32> = (0..m).map(|_| (rnd() % 4001) as f32 - 2000.0).collect();
            let sr: Vec<u16> = (0..2 * k).map(|_| f32_to_f16_rne(0.5 + (rnd() % 1000) as f32 * 1e-3)).collect();
            let srf: Vec<f64> = sr.iter().map(|&h| crate::ops_ref::f16_to_f32(h) as f64).collect();
            let signs: Vec<u32> = (0..3 * k / 32).map(|_| rnd() as u32).collect();
            let (unit, corr) = ([0.011f32, 0.009], [-0.5f32, 0.0]);
            let bytes = |v: &[u8]| {
                let b = drv.mem_alloc(v.len().max(4)).unwrap();
                st.memcpy_h2d_async(&b, v).unwrap();
                b
            };
            let cast = |p: *const u8, n: usize| unsafe { std::slice::from_raw_parts(p, n) };
            let d_acc = bytes(cast(acc.as_ptr().cast(), acc.len() * 4));
            let d_sx = bytes(cast(sx.as_ptr().cast(), m * 4));
            let d_sq = bytes(cast(sq.as_ptr().cast(), m * 4));
            let d_sr = bytes(cast(sr.as_ptr().cast(), sr.len() * 2));
            let d_sg = bytes(cast(signs.as_ptr().cast(), signs.len() * 4));
            let d_q = drv.mem_alloc(m * k).unwrap();
            let d_o = drv.mem_alloc(8 * m).unwrap();
            let (ga, ua) = (d_acc.as_raw(), d_acc.as_raw() + (m * k * 4) as u64);
            let (rg, ru) = (d_sr.as_raw(), d_sr.as_raw() + (k * 2) as u64);
            let (sg, su, ds) = (d_sg.as_raw(), d_sg.as_raw() + (k / 8) as u64, d_sg.as_raw() + (k / 4) as u64);
            let (q, osx, osq) = (d_q.as_raw(), d_o.as_raw(), d_o.as_raw() + (4 * m) as u64);
            let (xs, xq) = (d_sx.as_raw(), d_sq.as_raw());
            let (ki, ri, scale) = (k as i32, rot as i32, 1.0f32 / (rot as f32).sqrt());
            let (u0, u1, c0, c1) = (unit[0], unit[1], corr[0], corr[1]);
            unsafe {
                g4.launch(
                    name,
                    plan(m, 1, threads),
                    &st,
                    &mut kargs![ga, ua, xs, xq, rg, ru, sg, su, u0, u1, c0, c1, ds, q, osx, osq, ki, ri, scale],
                )
                .unwrap();
            }
            let mut got = vec![0u8; m * k];
            let mut so = vec![0u8; 8 * m];
            st.memcpy_d2h_async(&mut got, &d_q).unwrap();
            st.memcpy_d2h_async(&mut so, &d_o).unwrap();
            st.synchronize().unwrap();
            let f = |i: usize| f32::from_le_bytes(so[4 * i..4 * i + 4].try_into().unwrap()) as f64;
            let bit = |w: usize, i: usize| (signs[w + i / 32] >> (i % 32)) & 1 == 1;
            let (mut diff, mut worst_sx) = (0usize, 0f64);
            for r in 0..m {
                let branch = |p: usize| -> Vec<f64> {
                    let mut out = vec![0f64; k];
                    for b in (0..k).step_by(128) {
                        let mut v: Vec<f64> = (b..b + 128)
                            .map(|n| {
                                let a = acc[p * m * k + r * k + n] as f64 + corr[p] as f64 * sq[r] as f64;
                                a * (sx[r] as f64 * (unit[p] as f64 * srf[p * k + n]))
                            })
                            .collect();
                        fwht(&mut v);
                        for (j, x) in v.into_iter().enumerate() {
                            let x = x / 128f64.sqrt();
                            out[b + j] = if bit(p * k / 32, b + j) { -x } else { x };
                        }
                    }
                    out
                };
                let (g, u) = (branch(0), branch(1));
                let mut x: Vec<f64> = (0..k)
                    .map(|n| {
                        let a = 0.5 * g[n] * (1.0 + (0.7978845608 * (g[n] + 0.044715 * g[n].powi(3))).tanh()) * u[n];
                        if bit(k / 16, n) { -a } else { a }
                    })
                    .collect();
                for blk in x.chunks_mut(rot) {
                    fwht(blk);
                }
                let amax = x.iter().fold(0f64, |a, v| a.max(v.abs()));
                let want_sx = amax / 127.0 / (rot as f64).sqrt();
                worst_sx = worst_sx.max((f(r) - want_sx).abs() / want_sx);
                let mut sum = 0i64;
                for i in (0..k).step_by(4) {
                    let dst = (i & !31) + ((i & 15) << 1) + ((i & 16) >> 2);
                    for c in 0..4 {
                        let want = (x[i + c] * 127.0 / amax).round() as i64;
                        let have = got[r * k + dst + c] as i8 as i64;
                        assert!((want - have).abs() <= 1, "k={k} 행 {r} 열 {} {want} vs {have}", i + c);
                        diff += usize::from(want != have);
                        sum += have;
                    }
                }
                assert_eq!(f(m + r), sum as f64, "Σq");
            }
            eprintln!("gu_a8 M={m} K={k} rot={rot}: q 불일치 {diff}/{} sx 상대오차 {worst_sx:.2e}", m * k);
            assert!(diff * 1000 <= m * k, "q 불일치 과다");
            assert!(worst_sx < 1e-5);
        }
    }
}
