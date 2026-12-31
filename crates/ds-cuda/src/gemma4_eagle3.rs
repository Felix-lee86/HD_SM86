//! BCCard EAGLE-3. 타깃 층 종료 탭과 다음 토큰의 원시 임베딩을 결합한다.
//! 드래프터만 창을 제한한다. 최종 토큰 선택과 검증은 항상 타깃에서 한다.
use std::path::Path;

use ds_core::fitq2_pack::{Fitq2Pack, Fitq2Storage, FQ2_CODE_FQ4};
use serde_json::Value;

use crate::driver::{CudaGraphExec, DeviceBuf};
use crate::fitq2_exec::Fitq2Kernels;
use crate::fitq2_weights::{plan_gpu_slabs, Fitq2GpuArena, Fitq2ProjBinding as Proj};
use crate::gemma4_dflash::{draft_linear, Gemma4Drafter, COUNTER_TILES, G4DF_DRAFTS, WORK_BYTES};
use crate::gemma4_gpu_exec::{f32_bytes, parse_cuda_graph_env, Gemma4GpuExec};
use crate::gemma4_kernels::{Gemma4Kernels, Gemma4LaunchPlan};
use crate::gemma4_mtp::{self, Gemma4Mtp};

type R<T> = Result<T, String>;
const VOCAB: usize = 32000;
const TARGET: usize = 262144;
const HD: usize = 256;
const BATCH: usize = 16;
const SPLITS: usize = 64;

fn msg(e: impl ToString) -> String {
    e.to_string()
}

// 드라이버가 호출 중 인자를 복사한다. 주소는 u64, 크기와 위치는 i32로 전달한다.
macro_rules! args {
    ($($a:expr),* $(,)?) => { [$( &$a as *const _ as *mut std::ffi::c_void ),*] };
}
fn grid(x: usize, y: usize, block: u32) -> Gemma4LaunchPlan {
    Gemma4LaunchPlan {
        grid: [x as u32, y as u32, 1],
        block,
        smem: 0,
    }
}

fn is_eagle(v: &Value) -> R<bool> {
    let ty = v["speculators_model_type"].as_str();
    let arch = v["architectures"]
        .as_array()
        .into_iter()
        .flatten()
        .filter_map(Value::as_str);
    let e = arch
        .clone()
        .any(|s| matches!(s, "Eagle3DraftModel" | "Eagle3Speculator"));
    let d = arch
        .clone()
        .any(|s| matches!(s, "DFlash2DraftModel" | "DFlashDraftModel"));
    if (e && (d || ty.is_some_and(|t| t != "eagle3"))) || (d && ty == Some("eagle3")) {
        return Err("드래프터 architectures와 speculators_model_type 충돌".into());
    }
    Ok(e || ty == Some("eagle3"))
}

fn config(dir: &Path) -> R<Option<Value>> {
    let path = dir.join("config.json");
    if !path.is_file() {
        return Ok(None);
    }
    let v: Value = serde_json::from_slice(&std::fs::read(path).map_err(msg)?).map_err(msg)?;
    Ok(is_eagle(&v)?.then_some(v))
}

fn option(name: &str, default: usize, lo: usize, hi: usize) -> R<usize> {
    let Some(value) = std::env::var_os(name) else {
        return Ok(default);
    };
    value
        .to_str()
        .and_then(|v| v.trim().parse().ok())
        .filter(|v| (lo..=hi).contains(v))
        .ok_or_else(|| format!("{name} 범위는 {lo}..={hi}"))
}

#[derive(Debug)]
struct Config {
    h: usize,
    inter: usize,
    nkv: usize,
    qk_norm: bool,
    taps: [usize; 3],
    window: usize,
    steps: usize,
}
impl Config {
    fn parse(v: &Value, h: usize, max_ctx: usize) -> R<Self> {
        let (inter, nkv, ty) = match h {
            5376 => (21504, 16, "llama"),
            2816 => (2112, 8, "llama"),
            3840 => (15360, 8, "qwen3"),
            _ => return Err(format!("EAGLE-3 타깃 H={h} 미지원")),
        };
        let t = &v["transformer_layer_config"];
        if t["hidden_size"] != h
            || t["intermediate_size"] != inter
            || t["head_dim"] != HD
            || t["model_type"] != ty
            || t["num_attention_heads"] != 2 * nkv
            || t["num_key_value_heads"] != nkv
            || t["num_hidden_layers"] != 1
            || t["vocab_size"] != TARGET
            || v["draft_vocab_size"] != VOCAB
            || t["hidden_act"] != "silu"
            || t["rms_norm_eps"].as_f64() != Some(1e-6)
            || t["rope_parameters"]["rope_theta"].as_f64() != Some(10000.)
            || t["rope_parameters"]["rope_type"] != "default"
            || t["attention_bias"] != false
            || t["mlp_bias"] == true
            || v["norm_before_residual"] != true
            || v["norm_before_fc"] != false
            || v["norm_output"] == true
            || v["fc_norm"] == true
        {
            return Err(format!("BCCard EAGLE-3 설정 불일치 (H={h})"));
        }
        let mut taps: [usize; 3] =
            serde_json::from_value(v["eagle_aux_hidden_state_layer_ids"].clone()).map_err(msg)?;
        for i in &mut taps {
            *i = i.checked_sub(1).ok_or("EAGLE-3 입력층 탭은 1 이상이어야 함")?;
        }
        if !(taps[0] < taps[1] && taps[1] < taps[2]) {
            return Err("EAGLE-3 탭 순서 오류".into());
        }
        let window = option("HD_E3_KV_WIN", 4096, 1, 262144)?.min(max_ctx);
        let steps = option("HD_E3_STEPS", 4, 3, 6)?;
        Ok(Self {
            h,
            inter,
            nkv,
            qk_norm: ty == "qwen3",
            taps,
            window,
            steps,
        })
    }
    // 추측 행이 거절되어도 직전 유효 창을 복구할 수 있도록 K-1셀을 추가한다.
    fn cells(&self) -> usize {
        self.window + self.steps - 1
    }
    fn kv(&self) -> usize {
        self.nkv * HD
    }
    fn ring_bytes(&self) -> usize {
        self.cells() * self.kv() * 2
    }
}

fn mapping(offsets: &[u8], mask: &[u8]) -> R<Vec<u32>> {
    if offsets.len() != VOCAB * 8 || mask.len() != TARGET {
        return Err("EAGLE-3 어휘 크기 오류".into());
    }
    let mut ids = Vec::with_capacity(VOCAB);
    for (id, &flag) in mask.iter().enumerate() {
        if flag == 0 {
            continue;
        }
        let j = ids.len();
        if flag != 1
            || j >= VOCAB
            || i64::from_le_bytes(offsets[j * 8..j * 8 + 8].try_into().unwrap()) != id as i64 - j as i64
        {
            return Err(format!("EAGLE-3 d2t/t2d 불일치 j={j}, id={id}"));
        }
        ids.push(id as u32);
    }
    if ids.len() != VOCAB {
        return Err("EAGLE-3 t2d 원소 수 오류".into());
    }
    Ok(ids)
}

struct Weights<'d> {
    arena: Fitq2GpuArena<'d>,
    fc: Proj,
    q: Proj,
    k: Proj,
    v: Proj,
    o: Proj,
    gate: Proj,
    up: Proj,
    down: Proj,
    head: Proj,
    post_norm: u64,
    norm: u64,
    ids: Vec<u32>,
}
impl<'d> Weights<'d> {
    fn load(ex: &Gemma4GpuExec<'d>, dir: &Path, cfg: &Config) -> R<Self> {
        let pack = Fitq2Pack::open(dir).map_err(msg)?;
        let exact = |name: &str, dt: &str, n: usize| -> R<&[u8]> {
            let t = pack.tensor(name).ok_or_else(|| format!("{name} 없음"))?;
            if t.shape.as_slice() != [n as u64] || !matches!(&t.storage,Fitq2Storage::Exact{dtype} if dtype==dt) {
                return Err(format!("{name} {dt}[{n}] 필요"));
            }
            pack.part_bytes(name, "data").map_err(msg)
        };
        let ids = mapping(exact("d2t", "I64", VOCAB)?, exact("t2d", "BOOL", TARGET)?)?;
        let (h, i, d) = (cfg.h, cfg.inter, cfg.kv());
        let check_norm = |name: &str, n: usize| -> R<()> {
            if !exact(name, "BF16", n)?.chunks_exact(2).all(|a| a == [0x80, 0x3f]) {
                return Err(format!("{name}은 단위 RMS 가중치가 아님"));
            }
            Ok(())
        };
        for name in [
            "layers.0.input_layernorm.weight",
            "layers.0.hidden_norm.weight",
            "layers.0.post_attention_layernorm.weight",
            "norm.weight",
        ] {
            check_norm(name, h)?;
        }
        if cfg.qk_norm {
            check_norm("layers.0.self_attn.q_norm.weight", HD)?;
            check_norm("layers.0.self_attn.k_norm.weight", HD)?;
        }
        let a = Fitq2GpuArena::load_on_current_ctx(ex.driver(), &pack, |_, _| true)?;
        let proj = |name: &str, n: usize, k: usize| -> R<Proj> {
            let p = a.proj_binding(name)?;
            let block = if k == 2112 { 64 } else { 128 };
            if (p.n as usize, p.k as usize) != (n, k)
                || p.code_id != FQ2_CODE_FQ4
                || p.rot_in != block
                || p.rot_out != 1
                || p.a8_block_size != block
                || p.sign_in == 0
                || !p.unit.is_finite()
            {
                return Err(format!("{name} fq4 [{n},{k}] B{block} 계약 불일치"));
            }
            Ok(p)
        };
        Ok(Self {
            fc: proj("fc.weight", h, 3 * h)?,
            q: proj("layers.0.self_attn.q_proj.weight", 2 * d, 2 * h)?,
            k: proj("layers.0.self_attn.k_proj.weight", d, 2 * h)?,
            v: proj("layers.0.self_attn.v_proj.weight", d, 2 * h)?,
            o: proj("layers.0.self_attn.o_proj.weight", h, 2 * d)?,
            gate: proj("layers.0.mlp.gate_proj.weight", i, h)?,
            up: proj("layers.0.mlp.up_proj.weight", i, h)?,
            down: proj("layers.0.mlp.down_proj.weight", h, i)?,
            head: proj("lm_head.weight", VOCAB, h)?,
            post_norm: a.exact_ptr("layers.0.post_attention_layernorm.weight")?,
            norm: a.exact_ptr("norm.weight")?,
            ids,
            arena: a,
        })
    }
}

struct Buffers {
    taps: u64,
    emb: u64,
    meta: u64,
    hidden: u64,
    cat: u64,
    res: u64,
    q: u64,
    k: u64,
    v: u64,
    keys: u64,
    vals: u64,
    freq: u64,
    partial: u64,
    attn: u64,
    tmp: u64,
    norm: u64,
    gate: u64,
    up: u64,
    logits: u64,
    selected: u64,
    work: [u64; 4],
}

pub struct Eagle3<'d> {
    graphs: [Option<CudaGraphExec<'d>>; 2],
    cfg: Config,
    w: Weights<'d>,
    b: Buffers,
    modules: Gemma4Kernels<'d>,
    argmax: Gemma4Kernels<'d>,
    fq: Fitq2Kernels<'d>,
    bufs: Vec<DeviceBuf<'d>>,
    graph: bool,
    start: usize,
    last: [u32; G4DF_DRAFTS],
}

impl<'d> Eagle3<'d> {
    fn load(ex: &mut Gemma4GpuExec<'d>, dir: &Path, config: &Value) -> R<Self> {
        let tc = ex.config();
        let cfg = Config::parse(config, tc.hidden_size, tc.max_ctx)?;
        if tc.vocab_size != TARGET || cfg.taps[2] >= tc.num_layers {
            return Err("EAGLE-3 타깃 불일치".into());
        }
        let w = Weights::load(ex, dir, &cfg)?;
        let drv = ex.driver();
        let mut bufs = Vec::new();
        let mut alloc = |bytes: usize| -> R<u64> {
            let b = drv.mem_alloc(bytes).map_err(msg)?;
            let p = b.as_raw();
            bufs.push(b);
            Ok(p)
        };
        let (h, i, d) = (cfg.h, cfg.inter, cfg.kv());
        let max_k = (3 * h).max(i);
        let b = Buffers {
            taps: alloc(BATCH * 3 * h * 4)?,
            emb: alloc(BATCH * h * 4)?,
            meta: alloc(8)?,
            hidden: alloc(BATCH * h * 4)?,
            cat: alloc(BATCH * 2 * h * 4)?,
            res: alloc(h * 4)?,
            q: alloc(2 * d * 4)?,
            k: alloc(BATCH * d * 4)?,
            v: alloc(BATCH * d * 4)?,
            keys: alloc(cfg.ring_bytes())?,
            vals: alloc(cfg.ring_bytes())?,
            freq: alloc(128 * 4)?,
            partial: alloc(SPLITS * 2 * cfg.nkv * (HD + 4) * 4)?,
            attn: alloc(2 * d * 4)?,
            tmp: alloc(h * 4)?,
            norm: alloc(h * 4)?,
            gate: alloc(i * 4)?,
            up: alloc(i * 4)?,
            logits: alloc(VOCAB * 4)?,
            selected: alloc(4)?,
            work: [
                alloc(BATCH * max_k)?,
                alloc(BATCH * max_k / 64 * 8)?,
                alloc(WORK_BYTES)?,
                alloc(COUNTER_TILES as usize * 4)?,
            ],
        };
        let freq: Vec<f32> = (0..128).map(|j| 10000f64.powf(-(j as f64) / 128.) as f32).collect();
        let zeros = vec![0; COUNTER_TILES as usize * 4];
        drv.memcpy_h2d_async_at(b.freq, f32_bytes(&freq), ex.stream())
            .map_err(msg)?;
        drv.memcpy_h2d_async_at(b.work[3], &zeros, ex.stream()).map_err(msg)?;
        ex.stream().synchronize().map_err(msg)?;
        ex.reserve_taps(cfg.window, 3)?;
        Ok(Self {
            cfg,
            w,
            b,
            graphs: [None, None],
            graph: parse_cuda_graph_env(std::env::var("HD_CUDA_GRAPH").ok().as_deref())?,
            modules: Gemma4Kernels::load_module(drv, "gemma4_eagle3")?,
            argmax: Gemma4Kernels::load_module(drv, "embed_lmhead")?,
            fq: Fitq2Kernels::load(drv)?,
            bufs,
            start: 0,
            last: [0; G4DF_DRAFTS],
        })
    }

    fn linear(&self, ex: &Gemma4GpuExec<'d>, x: u64, p: &Proj, y: u64, rows: usize) -> R<()> {
        if p.rot_in == 128 {
            return draft_linear(ex, &self.fq, p, x, y, rows, self.b.work);
        }
        if rows != 1 || (p.n, p.k, p.rot_in) != (2816, 2112, 64) {
            return Err("EAGLE-3 B64 형상 오류".into());
        }
        let [a, s, ..] = self.b.work;
        let sum = s + 33 * 4;
        unsafe {
            self.modules.launch(
                "e3_quant64",
                grid(33, 1, 32),
                ex.stream(),
                &mut args![x, p.sign_in, a, s, sum],
            )?;
            self.modules.launch(
                "e3_fq4_gemv64",
                grid(44, 1, 64),
                ex.stream(),
                &mut args![p.streams, p.s_row, a, s, sum, y, p.unit],
            )
        }
    }

    // 프리필과 수락 행은 KV만 계산한다. 다음 토큰을 제안할 행은 잔차와 Q도 계산한다.
    fn project(&self, ex: &Gemma4GpuExec<'d>, rows: usize, base: usize, first: bool, decode: bool) -> R<()> {
        let (b, w, c) = (&self.b, &self.w, &self.cfg);
        if first {
            self.linear(ex, b.taps, &w.fc, b.hidden, rows)?;
        }
        let (q, res) = if decode { (b.q, b.res) } else { (0, 0) };
        unsafe {
            self.modules.launch(
                "e3_norm_cat",
                grid(2 * rows, 1, 256),
                ex.stream(),
                &mut args![b.emb, b.hidden, b.cat, res, c.h as i32],
            )?;
        }
        if decode {
            self.linear(ex, b.cat, &w.q, b.q, rows)?;
        }
        self.linear(ex, b.cat, &w.k, b.k, rows)?;
        self.linear(ex, b.cat, &w.v, b.v, rows)?;
        let heads = if decode { 3 * c.nkv } else { c.nkv };
        unsafe {
            self.modules.launch(
                "e3_rope_append",
                grid(heads, rows, 256),
                ex.stream(),
                &mut args![
                    q,
                    b.k,
                    b.v,
                    b.keys,
                    b.vals,
                    b.freq,
                    b.meta,
                    base as i32,
                    c.nkv as i32,
                    c.cells() as i32,
                    c.qk_norm as i32
                ],
            )
        }
    }

    fn enqueue(&self, ex: &Gemma4GpuExec<'d>, first: bool) -> R<()> {
        let (b, w, c) = (&self.b, &self.w, &self.cfg);
        let st = ex.stream();
        self.project(ex, 1, 0, first, true)?;
        let nq = c.nkv * 2;
        unsafe {
            self.modules.launch(
                "e3_attn_split",
                grid(nq, SPLITS, 32),
                st,
                &mut args![
                    b.q,
                    b.keys,
                    b.vals,
                    b.meta,
                    b.partial,
                    c.window as i32,
                    c.cells() as i32
                ],
            )?;
            self.modules.launch(
                "e3_attn_merge",
                grid(nq, 1, 256),
                st,
                &mut args![b.partial, b.attn, SPLITS as i32],
            )?;
        }
        let residual = |weight: u64| unsafe {
            let mut plan = grid(1, 1, 256);
            plan.smem = (c.h * 4) as u32;
            ex.kernels().launch(
                "g4df_res_rms",
                plan,
                st,
                &mut args![b.res, b.tmp, 0u64, 0i32, 0u64, weight, b.norm, c.h as i32, 1i32, 1e-6f32],
            )
        };
        self.linear(ex, b.attn, &w.o, b.tmp, 1)?;
        residual(w.post_norm)?;
        self.linear(ex, b.norm, &w.gate, b.gate, 1)?;
        self.linear(ex, b.norm, &w.up, b.up, 1)?;
        unsafe {
            ex.kernels().launch(
                "g4df_act",
                grid(c.inter.div_ceil(256), 1, 256),
                st,
                &mut args![b.gate, b.up, c.inter as i32, 0i32],
            )?;
        }
        self.linear(ex, b.gate, &w.down, b.tmp, 1)?;
        residual(w.norm)?;
        // 다음 스텝에는 최종 정규화 전 잔차를 전달한다.
        ex.driver()
            .memcpy_dtod_async_at(b.hidden, b.res, c.h * 4, st)
            .map_err(msg)?;
        self.linear(ex, b.norm, &w.head, b.logits, 1)?;
        unsafe {
            self.argmax.launch(
                "argmax_f32_kernel",
                grid(1, 1, 256),
                st,
                &mut args![b.logits, VOCAB as u32, VOCAB as u32, b.selected, 1i32],
            )
        }
    }

    // [탭,실제 M,H]에서 일부 행만 추출한다. 거절된 행이 있어도 원래 stride를 쓴다.
    fn gather(&self, ex: &Gemma4GpuExec<'d>, ptr: u64, stride: usize, rows: usize) -> R<()> {
        let h = self.cfg.h;
        unsafe {
            ex.kernels().launch(
                "g4df_tap",
                grid((3 * h).div_ceil(256), rows, 256),
                ex.stream(),
                &mut args![ptr, stride as i32, self.b.taps, h as i32, 3i32],
            )
        }
    }

    fn context(&self, ex: &mut Gemma4GpuExec<'d>, base: usize, rows: usize, stride: usize, next: &[u32]) -> R<()> {
        if rows == 0 || rows > stride || !(rows - 1..=rows).contains(&next.len()) {
            return Err("EAGLE-3 탭/다음 토큰 행 수 오류".into());
        }
        let (ptr, _) = ex.taps_buffer().ok_or("EAGLE-3 탭 버퍼 없음")?;
        let h = self.cfg.h;
        let mut emb = vec![0f32; h * BATCH];
        for (j, ids) in next.chunks(BATCH).enumerate() {
            let off = j * BATCH;
            for (&id, dst) in ids.iter().zip(emb.chunks_exact_mut(h)) {
                ex.embed_row(id, 1., dst)?;
            }
            self.gather(ex, ptr + (off * h * 4) as u64, stride, ids.len())?;
            ex.driver()
                .memcpy_h2d_async_at(self.b.emb, f32_bytes(&emb[..h * ids.len()]), ex.stream())
                .map_err(msg)?;
            self.project(ex, ids.len(), base + off, true, false)?;
            ex.stream().synchronize().map_err(msg)?;
        }
        // 맨 끝 탭만 남겨 실제 root가 결정되면 step 0에서 계산한다.
        if next.len() < rows {
            self.gather(ex, ptr + (next.len() * h * 4) as u64, stride, 1)?;
        }
        Ok(())
    }

    fn step(&mut self, ex: &Gemma4GpuExec<'d>, emb: &[f32], pos: usize, first: bool) -> R<u32> {
        let st = ex.stream();
        let slot = usize::from(first);
        if self.graph && self.graphs[slot].is_none() {
            self.graphs[slot] = Some(Gemma4Drafter::capture(ex, || self.enqueue(ex, first))?);
        }
        let mut meta = [0u8; 8];
        meta[..4].copy_from_slice(&(pos as i32).to_le_bytes());
        meta[4..].copy_from_slice(&(self.start as i32).to_le_bytes());
        let drv = ex.driver();
        drv.memcpy_h2d_async_at(self.b.meta, &meta, st).map_err(msg)?;
        drv.memcpy_h2d_async_at(self.b.emb, f32_bytes(emb), st).map_err(msg)?;
        if let Some(g) = &self.graphs[slot] {
            g.launch(st).map_err(msg)?;
        } else {
            self.enqueue(ex, first)?;
        }
        let mut id = [0u8; 4];
        drv.memcpy_d2h_async_at(&mut id, self.b.selected, st).map_err(msg)?;
        st.synchronize().map_err(msg)?;
        let j = u32::from_le_bytes(id) as usize;
        self.w
            .ids
            .get(j)
            .copied()
            .ok_or_else(|| format!("EAGLE-3 ID 범위 초과 {j}"))
    }

    fn round(
        &mut self,
        ex: &mut Gemma4GpuExec<'d>,
        accepted: usize,
        base: usize,
        root: u32,
        pos: usize,
    ) -> R<[u32; G4DF_DRAFTS]> {
        if accepted > 0 {
            let (_, stride) = ex.captured_taps().ok_or("EAGLE-3 검증 탭 없음")?;
            // 이전 추측 KV를 타깃 탭으로 덮어쓴다. accepted에는 root가 포함된다.
            self.context(ex, base, accepted, stride, &self.last[..accepted - 1])?;
        }
        let mut token = root;
        let mut emb = vec![0f32; self.cfg.h];
        for j in 0..self.cfg.steps {
            ex.embed_row(token, 1., &mut emb)?;
            token = self.step(ex, &emb, pos - 1 + j, j == 0)?;
            self.last[j] = token;
        }
        Ok(self.last)
    }

    /// CPU 골든: little-endian 3행 탭, 6행 임베딩, 4회 (target_id, 32K logits).
    fn check(&mut self, ex: &Gemma4GpuExec<'d>, path: &Path) -> R<()> {
        let data = std::fs::read(path).map_err(msg)?;
        let h = self.cfg.h;
        if data.len() != 4 * (15 * h + 4 * (VOCAB + 1)) {
            return Err("EAGLE-3 골든 길이 오류".into());
        }
        let floats = |raw: &[u8]| {
            raw.chunks_exact(4)
                .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
                .collect::<Vec<_>>()
        };
        let (taps, rest) = data.split_at(9 * h * 4);
        let (emb, gold) = rest.split_at(6 * h * 4);
        self.start = 0;
        let st = ex.stream();
        let drv = ex.driver();
        drv.memcpy_h2d_async_at(self.b.taps, &taps[..6 * h * 4], st)
            .map_err(msg)?;
        drv.memcpy_h2d_async_at(self.b.emb, &emb[..2 * h * 4], st)
            .map_err(msg)?;
        self.project(ex, 2, 0, true, false)?;
        drv.memcpy_h2d_async_at(self.b.taps, &taps[6 * h * 4..], st)
            .map_err(msg)?;
        let mut ok = true;
        for (j, row) in gold.chunks_exact(4 * (VOCAB + 1)).enumerate() {
            let expected = u32::from_le_bytes(row[..4].try_into().unwrap());
            let e = floats(&emb[(j + 2) * h * 4..(j + 3) * h * 4]);
            let id = self.step(ex, &e, j + 2, j == 0)?;
            let mut raw = vec![0u8; VOCAB * 4];
            drv.memcpy_d2h_async_at(&mut raw, self.b.logits, st).map_err(msg)?;
            st.synchronize().map_err(msg)?;
            let (mut dot, mut a, mut b) = (0f64, 0f64, 0f64);
            for (x, y) in floats(&raw).into_iter().zip(floats(&row[4..])) {
                let (x, y) = (x as f64, y as f64);
                dot += x * y;
                a += x * x;
                b += y * y;
            }
            let cos = dot / (a * b).sqrt();
            println!("[e3-check] step={j} cos={cos:.9} id={id} expected={expected}");
            ok &= id == expected && cos >= 0.999;
        }
        if !ok {
            return Err("EAGLE-3 골든 불일치".into());
        }
        Ok(())
    }
}

/// 세 드래프터는 같은 타깃 검증과 수락 루프를 쓴다.
pub enum Gemma4Draft<'d> {
    DFlash(Box<Gemma4Drafter<'d>>),
    Eagle(Box<Eagle3<'d>>),
    Mtp(Box<Gemma4Mtp<'d>>),
}
impl<'d> Gemma4Draft<'d> {
    pub fn vram_estimate(dir: &Path, h: usize, ctx: usize) -> R<u64> {
        if gemma4_mtp::config(dir)?.is_some() {
            return Gemma4Mtp::vram_estimate(dir);
        }
        let Some(v) = config(dir)? else {
            return Gemma4Drafter::vram_estimate(dir, h, ctx);
        };
        let c = Config::parse(&v, h, ctx)?;
        let pack = Fitq2Pack::open(dir).map_err(msg)?;
        let bytes: u64 = plan_gpu_slabs(&pack, |_, _| true)?.iter().map(|p| p.total_bytes).sum();
        Ok(bytes + (c.ring_bytes() * 2 + 3 * c.window.max(8) * h * 4 + WORK_BYTES + (16 << 20)) as u64)
    }
    pub fn load(ex: &mut Gemma4GpuExec<'d>, dir: &Path) -> R<Self> {
        if let Some(v) = gemma4_mtp::config(dir)? {
            return Ok(Self::Mtp(Box::new(Gemma4Mtp::load(ex, dir, &v)?)));
        }
        match config(dir)? {
            Some(v) => Ok(Self::Eagle(Box::new(Eagle3::load(ex, dir, &v)?))),
            None => Ok(Self::DFlash(Box::new(Gemma4Drafter::load(ex, dir)?))),
        }
    }
    pub fn name(&self) -> &'static str {
        match self {
            Self::DFlash(_) => "dflash",
            Self::Eagle(_) => "eagle3",
            Self::Mtp(_) => "mtp",
        }
    }
    pub fn steps(&self) -> usize {
        match self {
            Self::DFlash(d) => d.draft_steps(),
            Self::Eagle(d) => d.cfg.steps,
            Self::Mtp(d) => d.steps,
        }
    }
    pub fn tap_layers(&self) -> &[usize] {
        match self {
            Self::DFlash(d) => d.tap_layers(),
            Self::Eagle(d) => &d.cfg.taps,
            Self::Mtp(d) => &d.taps,
        }
    }
    pub fn tap_rows(&self) -> usize {
        match self {
            Self::DFlash(d) => d.opts.tap_rows,
            Self::Eagle(d) => d.cfg.window,
            Self::Mtp(_) => 1,
        }
    }
    pub fn weight_bytes(&self) -> u64 {
        match self {
            Self::DFlash(d) => d.weight_bytes,
            Self::Eagle(d) => d.w.arena.total_vram_bytes(),
            Self::Mtp(d) => d.weight_bytes(),
        }
    }
    pub fn state_bytes(&self) -> usize {
        match self {
            Self::DFlash(d) => d.state_bytes(),
            Self::Eagle(d) => d.bufs.iter().map(|x| x.len()).sum(),
            Self::Mtp(d) => d.state_bytes(),
        }
    }
    pub fn has_svd(&self) -> bool {
        matches!(self,Self::DFlash(d) if d.has_svd())
    }
    pub fn reset(&mut self) {
        match self {
            Self::DFlash(d) => d.reset(),
            Self::Eagle(d) => d.start = 0,
            Self::Mtp(_) => {}
        }
    }
    pub fn set_ctx_start(&mut self, p: usize) {
        match self {
            Self::DFlash(d) => d.set_ctx_start(p),
            Self::Eagle(d) => d.start = p,
            Self::Mtp(_) => {}
        }
    }
    pub fn ctx_from_taps(&mut self, ex: &mut Gemma4GpuExec<'d>, rows: usize, pos: usize, ids: &[u32]) -> R<()> {
        match self {
            Self::DFlash(d) => d.ctx_from_taps(ex, rows, pos),
            Self::Eagle(d) => {
                let next = ids
                    .get(pos + 1..(pos + rows + 1).min(ids.len()))
                    .ok_or("EAGLE-3 프리필 범위 오류")?;
                d.context(ex, pos, rows, rows, next)
            }
            // 마지막 프롬프트 행 탭은 첫 round가 직접 읽는다.
            Self::Mtp(_) => Ok(()),
        }
    }
    pub fn round(
        &mut self,
        ex: &mut Gemma4GpuExec<'d>,
        k: usize,
        base: usize,
        root: u32,
        pos: usize,
    ) -> R<[u32; G4DF_DRAFTS]> {
        match self {
            Self::DFlash(d) => d.round(ex, k, base, root, pos),
            Self::Eagle(d) => d.round(ex, k, base, root, pos),
            Self::Mtp(d) => d.round(ex, k, root, pos),
        }
    }
    pub fn check(&mut self, ex: &Gemma4GpuExec<'d>, path: &Path) -> R<()> {
        match self {
            Self::Eagle(d) => d.check(ex, path),
            Self::Mtp(d) => d.check(ex, path),
            _ => Err("--e3-check에는 EAGLE-3 또는 MTP가 필요합니다".into()),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn detect_and_reject_conflicts() {
        use serde_json::json;
        assert!(is_eagle(&json!({"architectures":["Eagle3DraftModel"]})).unwrap());
        assert!(is_eagle(&json!({"speculators_model_type":"eagle3"})).unwrap());
        for name in ["DFlashDraftModel", "DFlash2DraftModel"] {
            assert!(!is_eagle(&json!({"architectures":[name]})).unwrap());
            assert!(is_eagle(&json!({"architectures":[name],"speculators_model_type":"eagle3"})).is_err());
        }
    }
    #[test]
    fn reject_preserves_previous_window() {
        for steps in 3..=6 {
            let cfg = Config {
                h: 2816,
                inter: 2112,
                nkv: 8,
                qk_norm: false,
                taps: [1, 14, 26],
                window: 8,
                steps,
            };
            let mut ring = vec![usize::MAX; cfg.cells()];
            // 창이 이미 여러 번 순환한 뒤 모든 제안이 거절된 경우.
            for p in 0..80 + steps - 1 {
                ring[p % cfg.cells()] = p;
            }
            for p in 72..80 {
                assert_eq!(ring[p % cfg.cells()], p);
            }
        }
    }

    #[test]
    fn offset_bijection() {
        let mut mask = vec![0; TARGET];
        let mut offsets = Vec::new();
        for i in 0..VOCAB {
            mask[2 * i + 1] = 1;
            offsets.extend_from_slice(&(i as i64 + 1).to_le_bytes());
        }
        assert_eq!(mapping(&offsets, &mask).unwrap()[VOCAB - 1], 63999);
        offsets[0] = 0;
        assert!(mapping(&offsets, &mask).is_err());
    }
}
