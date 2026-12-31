//! Google Gemma-4 assistant(MTP) 드래프터. 4층 1024d Q-only 블록이 타깃 마지막 SWA·Global 생산층 KV를 읽는다.
//! 입력 `[타깃 임베딩(tok)·√H, 타깃 은닉]` → pre_projection → 4층 → norm → tied lm_head(argmax) / post_projection(다음 스텝 은닉).
//! 라운드 안 모든 스텝은 같은 위치 `pos`(= root 위치)를 쓰고, 어텐션은 확정 KV `[0, pos-1]`만 본다.
//! 신규 CUDA 커널 없이 타깃 커널(rmsnorm·qk_norm_rope·INT8 디코드 어텐션·GeGLU·argmax)과 FITQ2 드래프트 선형을 재사용한다.
use std::path::Path;

use ds_core::fitq2_pack::{Fitq2Pack, FqCode};
use serde_json::Value;

use crate::driver::{CudaGraphExec, DeviceBuf};
use crate::fitq2_exec::Fitq2Kernels;
use crate::fitq2_weights::{plan_gpu_slabs, Fitq2GpuArena, Fitq2ProjBinding as Proj};
use crate::gemma4_dflash::{draft_linear, Gemma4Drafter, COUNTER_TILES, G4DF_DRAFTS, WORK_BYTES};
use crate::gemma4_gpu_exec::{f32_bytes, parse_cuda_graph_env, Gemma4GpuExec, Gemma4MtpShared};
use crate::gemma4_rope::{global_prope_rotated_pairs, GEMMA4_GLOBAL_PRO_PARTIAL};

type R<T> = Result<T, String>;
const H: usize = 1024;
const BACKBONE: usize = 5376;
const INTER: usize = 8192;
const VOCAB: usize = 262144;
const HEADS: usize = 32;
const LAYERS: usize = 4;
// (head_dim, KV 헤드) — SWA 3층 + Global 1층.
const SWA: (usize, usize) = (256, 16);
const GLOBAL: (usize, usize) = (512, 4);

fn msg(e: impl ToString) -> String {
    e.to_string()
}

/// `config.json`이 Gemma-4 assistant면 값을 돌려준다.
pub fn config(dir: &Path) -> R<Option<Value>> {
    let path = dir.join("config.json");
    if !path.is_file() {
        return Ok(None);
    }
    let v: Value = serde_json::from_slice(&std::fs::read(path).map_err(msg)?).map_err(msg)?;
    let arch = v["architectures"].as_array().into_iter().flatten().any(|s| s == "Gemma4AssistantForCausalLM");
    Ok((arch || v["model_type"] == "gemma4_assistant").then_some(v))
}

fn check_config(v: &Value, target_h: usize) -> R<()> {
    let t = &v["text_config"];
    let types = ["sliding_attention", "sliding_attention", "sliding_attention", "full_attention"];
    if v["backbone_hidden_size"] != target_h
        || target_h != BACKBONE
        || t["hidden_size"] != H
        || t["intermediate_size"] != INTER
        || t["num_hidden_layers"] != LAYERS
        || t["num_attention_heads"] != HEADS
        || t["head_dim"] != SWA.0
        || t["global_head_dim"] != GLOBAL.0
        || t["vocab_size"] != VOCAB
        || t["hidden_activation"] != "gelu_pytorch_tanh"
        || t["rms_norm_eps"].as_f64() != Some(1e-6)
        || t["layer_types"] != serde_json::json!(types)
        || v["tie_word_embeddings"] != true
        || v["use_ordered_embeddings"] == true
    {
        return Err("Gemma-4 assistant(MTP) 설정 불일치".into());
    }
    Ok(())
}

fn steps() -> R<usize> {
    let Some(value) = std::env::var_os("HD_MTP_STEPS") else {
        return Ok(6);
    };
    value
        .to_str()
        .and_then(|v| v.trim().parse().ok())
        .filter(|v| (1..=G4DF_DRAFTS).contains(v))
        .ok_or_else(|| format!("HD_MTP_STEPS 범위는 1..={G4DF_DRAFTS}"))
}

struct Layer {
    q: Proj,
    o: Proj,
    gate: Proj,
    up: Proj,
    down: Proj,
    in_norm: u64,
    q_norm: u64,
    post_attn: u64,
    pre_ff: u64,
    post_ff: u64,
    scalar: u64,
}

struct Weights<'d> {
    arena: Fitq2GpuArena<'d>,
    pre: Proj,
    post: Proj,
    head: Proj,
    norm: u64,
    layers: Vec<Layer>,
}

impl<'d> Weights<'d> {
    fn load(ex: &Gemma4GpuExec<'d>, dir: &Path) -> R<Self> {
        let pack = Fitq2Pack::open(dir).map_err(msg)?;
        let a = Fitq2GpuArena::load_on_current_ctx(ex.driver(), &pack, |_, _| true)?;
        let proj = |name: &str, n: usize, k: usize| -> R<Proj> {
            let p = a.proj_binding(name)?;
            if (p.n as usize, p.k as usize) != (n, k)
                || FqCode::from_code_id(p.code_id).is_none()
                || p.rot_in != 128
                || p.rot_out != 1
                || p.a8_block_size != 128
                || p.sign_in == 0
                || !p.unit.is_finite()
            {
                return Err(format!("{name} FITQ2 [{n},{k}] B128 계약 불일치"));
            }
            Ok(p)
        };
        let mut layers = Vec::with_capacity(LAYERS);
        for l in 0..LAYERS {
            let d = if l == 3 { GLOBAL.0 } else { SWA.0 };
            let n = |s: &str| format!("model.layers.{l}.{s}");
            layers.push(Layer {
                q: proj(&n("self_attn.q_proj.weight"), HEADS * d, H)?,
                o: proj(&n("self_attn.o_proj.weight"), H, HEADS * d)?,
                gate: proj(&n("mlp.gate_proj.weight"), INTER, H)?,
                up: proj(&n("mlp.up_proj.weight"), INTER, H)?,
                down: proj(&n("mlp.down_proj.weight"), H, INTER)?,
                in_norm: a.exact_ptr(&n("input_layernorm.weight"))?,
                q_norm: a.exact_ptr(&n("self_attn.q_norm.weight"))?,
                post_attn: a.exact_ptr(&n("post_attention_layernorm.weight"))?,
                pre_ff: a.exact_ptr(&n("pre_feedforward_layernorm.weight"))?,
                post_ff: a.exact_ptr(&n("post_feedforward_layernorm.weight"))?,
                scalar: a.exact_ptr(&n("layer_scalar"))?,
            });
        }
        Ok(Self {
            pre: proj("pre_projection.weight", H, 2 * BACKBONE)?,
            post: proj("post_projection.weight", BACKBONE, H)?,
            // tied: assistant lm_head = embed_tokens.
            head: proj("model.embed_tokens.weight", VOCAB, H)?,
            norm: a.exact_ptr("model.norm.weight")?,
            layers,
            arena: a,
        })
    }
}

/// l3 Global 경로: 정독(0) / 희소 select(j=0, tab 산출) / 희소 reuse(j>0, j=0의 tab 재사용).
#[derive(Clone, Copy)]
enum GlobalPath {
    Dense,
    Select,
    Reuse,
}

struct Buffers {
    cat: u64,
    x: u64,
    normed: u64,
    tmp: u64,
    q: u64,
    attn: u64,
    gate: u64,
    up: u64,
    act: u64,
    logits: u64,
    ids: u64,
    part_v: u64,
    part_i: u64,
    pos: u64,
    work: [u64; 4],
}

pub struct Gemma4Mtp<'d> {
    w: Weights<'d>,
    b: Buffers,
    t: Gemma4MtpShared,
    fq: Fitq2Kernels<'d>,
    bufs: Vec<DeviceBuf<'d>>,
    /// `graph[path]`(0=정독, 1=희소 select, 2=희소 reuse): l3 Global 경로별 스텝 그래프(첫 사용 시 캡처).
    graph: [Option<CudaGraphExec<'d>>; 3],
    /// 이번 라운드 l3 Global이 타깃 희소 디코드 구간인가([`Gemma4GpuExec::mtp_sparse_prepare`]).
    sparse: bool,
    use_graph: bool,
    pub steps: usize,
    pub taps: [usize; 1],
    last: [u32; G4DF_DRAFTS],
}

impl<'d> Gemma4Mtp<'d> {
    pub fn vram_estimate(dir: &Path) -> R<u64> {
        let pack = Fitq2Pack::open(dir).map_err(msg)?;
        let bytes: u64 = plan_gpu_slabs(&pack, |_, _| true)?.iter().map(|p| p.total_bytes).sum();
        Ok(bytes + (VOCAB * 4 + WORK_BYTES + (16 << 20)) as u64)
    }

    pub fn load(ex: &mut Gemma4GpuExec<'d>, dir: &Path, v: &Value) -> R<Self> {
        let tc = ex.config();
        check_config(v, tc.hidden_size)?;
        if tc.vocab_size != VOCAB {
            return Err("MTP 타깃 어휘 불일치".into());
        }
        let t = ex.mtp_shared()?;
        if (tc.n_heads, tc.n_kv_swa, tc.n_kv_global, tc.head_dim_swa, tc.head_dim_global)
            != (HEADS, SWA.1, GLOBAL.1, SWA.0, GLOBAL.0)
        {
            return Err("MTP 타깃 어텐션 형상 불일치".into());
        }
        let taps = [tc.num_layers - 1];
        let w = Weights::load(ex, dir)?;
        let drv = ex.driver();
        let mut bufs = Vec::new();
        let mut alloc = |bytes: usize| -> R<u64> {
            let b = drv.mem_alloc(bytes).map_err(msg)?;
            let p = b.as_raw();
            bufs.push(b);
            Ok(p)
        };
        // A8 작업 버퍼는 가장 긴 입력(Global o_proj 32×512 = 16384)에 맞춘다.
        let qd = HEADS * GLOBAL.0;
        let max_k = (2 * BACKBONE).max(qd).max(INTER);
        let b = Buffers {
            cat: alloc(2 * BACKBONE * 4)?,
            x: alloc(H * 4)?,
            normed: alloc(H * 4)?,
            tmp: alloc(H * 4)?,
            q: alloc(qd * 4)?,
            attn: alloc(qd * 4)?,
            gate: alloc(INTER * 4)?,
            up: alloc(INTER * 4)?,
            act: alloc(INTER * 4)?,
            logits: alloc(VOCAB * 4)?,
            ids: alloc(4)?,
            part_v: alloc(64 * 4)?,
            part_i: alloc(64 * 4)?,
            pos: alloc(8)?,
            work: [alloc(max_k)?, alloc(max_k / 64 * 8)?, alloc(WORK_BYTES)?, alloc(COUNTER_TILES as usize * 4)?],
        };
        drv.memcpy_h2d_async_at(b.work[3], &vec![0; COUNTER_TILES as usize * 4], ex.stream())
            .map_err(msg)?;
        ex.stream().synchronize().map_err(msg)?;
        ex.reserve_taps(1, 1)?;
        Ok(Self {
            w,
            b,
            t,
            fq: Fitq2Kernels::load(drv)?,
            bufs,
            graph: [None, None, None],
            sparse: false,
            use_graph: parse_cuda_graph_env(std::env::var("HD_CUDA_GRAPH").ok().as_deref())?,
            steps: steps()?,
            taps,
            last: [0; G4DF_DRAFTS],
        })
    }

    pub fn weight_bytes(&self) -> u64 {
        self.w.arena.total_vram_bytes()
    }

    pub fn state_bytes(&self) -> usize {
        self.bufs.iter().map(|x| x.len()).sum()
    }

    fn linear(&self, ex: &Gemma4GpuExec<'d>, x: u64, p: &Proj, y: u64) -> R<()> {
        draft_linear(ex, &self.fq, p, x, y, 1, self.b.work)
    }

    /// 1스텝: cat → 로짓 argmax(`ids`) + post_projection(cat 뒤 절반). 그래프 캡처 대상.
    fn enqueue(&self, ex: &Gemma4GpuExec<'d>, path: GlobalPath) -> R<()> {
        self.enqueue_n(ex, LAYERS, path)
    }

    /// `n < LAYERS`면 n층까지만 실행하고 `x`에 잔차를 남긴다(골든 층별 대조용).
    fn enqueue_n(&self, ex: &Gemma4GpuExec<'d>, n: usize, path: GlobalPath) -> R<()> {
        let (b, w, t) = (&self.b, &self.w, &self.t);
        let st = ex.stream();
        let k = ex.kernels();
        let eps = t.eps;
        let (pos_q, pos_kv) = (b.pos, b.pos + 4);
        self.linear(ex, b.cat, &w.pre, b.x)?;
        k.rmsnorm_direct(st, b.x, w.layers[0].in_norm, b.normed, 1, H, eps)?;
        for (l, ly) in w.layers.iter().enumerate() {
            if l == n {
                return Ok(());
            }
            let global = l == 3;
            let (d, nkv) = if global { GLOBAL } else { SWA };
            let (rot, (cos, sin)) = if global {
                (global_prope_rotated_pairs(d, GEMMA4_GLOBAL_PRO_PARTIAL), t.global_rope)
            } else {
                (d / 2, t.swa_rope)
            };
            self.linear(ex, b.normed, &ly.q, b.q)?;
            k.qk_norm_rope(st, b.q, ly.q_norm, cos, sin, pos_q, 1, HEADS, d, rot, eps)?;
            if global && matches!(path, GlobalPath::Select | GlobalPath::Reuse) {
                ex.mtp_sparse_global(b.q, pos_kv, b.attn, matches!(path, GlobalPath::Select))?;
            } else if global {
                let (base, cell, meta, k_norm) = t.global;
                k.attn_global_rawwk_decode_i8(
                    st, b.q, base, k_norm, cos, sin, t.partial, b.attn, pos_kv, 1, HEADS, nkv, cell, meta, eps,
                )?;
            } else {
                let (base, cap, cell, vo, meta) = t.swa;
                k.attn_swa_decode_i8(st, b.q, base, t.partial, b.attn, pos_kv, 1, HEADS, nkv, t.window, cap, cell, vo, meta)?;
            }
            self.linear(ex, b.attn, &ly.o, b.tmp)?;
            // x = x + norm(o)·w_post_attn, normed = norm(x)·w_pre_ff
            k.residual_norm(st, b.tmp, ly.post_attn, b.x, 0, b.x, ly.pre_ff, b.normed, H, eps, 1)?;
            self.linear(ex, b.normed, &ly.gate, b.gate)?;
            self.linear(ex, b.normed, &ly.up, b.up)?;
            k.geglu(st, b.gate, b.up, b.act, INTER)?;
            self.linear(ex, b.act, &ly.down, b.tmp)?;
            // x = (x + norm(down)·w_post_ff)·layer_scalar, normed = 다음 층 input norm 또는 최종 norm
            let next = w.layers.get(l + 1).map_or(w.norm, |n| n.in_norm);
            k.residual_norm(st, b.tmp, ly.post_ff, b.x, ly.scalar, b.x, next, b.normed, H, eps, 1)?;
        }
        self.linear(ex, b.normed, &w.head, b.logits)?;
        k.argmax_2pass(st, b.logits, VOCAB as u32, VOCAB as u32, b.ids, b.part_v, b.part_i, 1)?;
        self.linear(ex, b.normed, &w.post, b.cat + (BACKBONE * 4) as u64)
    }

    fn step(&mut self, ex: &mut Gemma4GpuExec<'d>, token: u32, emb: &mut [f32], j: usize) -> R<u32> {
        ex.embed_scaled(token, emb)?;
        let st = ex.stream();
        ex.driver().memcpy_h2d_async_at(self.b.cat, f32_bytes(emb), st).map_err(msg)?;
        let (g, path) = if !self.sparse {
            (0, GlobalPath::Dense)
        } else if j == 0 {
            (1, GlobalPath::Select)
        } else {
            (2, GlobalPath::Reuse)
        };
        if self.use_graph && self.graph[g].is_none() {
            self.graph[g] = Some(Gemma4Drafter::capture(ex, || self.enqueue(ex, path))?);
        }
        match &self.graph[g] {
            Some(g) => g.launch(st).map_err(msg)?,
            None => self.enqueue(ex, path)?,
        }
        let mut id = [0u8; 4];
        ex.driver().memcpy_d2h_async_at(&mut id, self.b.ids, st).map_err(msg)?;
        st.synchronize().map_err(msg)?;
        Ok(u32::from_le_bytes(id))
    }

    /// `accepted=0`: 프리필 탭(마지막 프롬프트 행), 그 외: 검증 탭 행 `accepted-1`의 타깃 final-norm 은닉으로 시작.
    pub fn round(&mut self, ex: &mut Gemma4GpuExec<'d>, accepted: usize, root: u32, pos: usize) -> R<[u32; G4DF_DRAFTS]> {
        let (ptr, row) = if accepted == 0 {
            (ex.taps_buffer().ok_or("MTP 프리필 탭 없음")?.0, 0)
        } else {
            (ex.captured_taps().ok_or("MTP 검증 탭 없음")?.0, accepted - 1)
        };
        if pos == 0 {
            return Err("MTP는 확정 KV가 1개 이상 필요".into());
        }
        // 확정 KV 끝(pos-1)이 타깃 희소 구간이면 l3 Global도 같은 영속 요약으로 희소 어텐션(요약은 그래프 밖에서 채움).
        self.sparse = ex.mtp_sparse_prepare(pos - 1)?;
        let st = ex.stream();
        let mut meta = [0u8; 8];
        meta[..4].copy_from_slice(&(pos as i32).to_le_bytes());
        meta[4..].copy_from_slice(&((pos - 1) as i32).to_le_bytes());
        ex.driver().memcpy_h2d_async_at(self.b.pos, &meta, st).map_err(msg)?;
        let hidden = ptr + (row * BACKBONE * 4) as u64;
        ex.kernels()
            .rmsnorm_direct(st, hidden, self.t.final_norm, self.b.cat + (BACKBONE * 4) as u64, 1, BACKBONE, self.t.eps)?;
        let mut emb = vec![0f32; BACKBONE];
        let mut token = root;
        for j in 0..self.steps {
            token = self.step(ex, token, &mut emb, j)?;
            self.last[j] = token;
        }
        Ok(self.last)
    }

    /// CPU FP32 골든(`gold_rawwk2.bin`, f32 LE): 은닉[5376], 임베딩 표[64][5376], SWA K=V[12][16][256],
    /// Global raw Wk[12][4][512](k_norm=BF16 0x3dcd≈0.1001, 점수 분산을 실모델 수준으로 낮춘 조건) 후 4스텝 × (argmax u32, 로짓[262144], post[5376], norm 은닉[1024]).
    /// 타깃 층 58/59 슬롯을 덮어쓰므로 검사 전용 프로세스에서만 쓴다.
    pub fn check(&mut self, ex: &Gemma4GpuExec<'d>, path: &Path) -> R<()> {
        const CTX: usize = 12;
        let (swa_n, glb_n) = (CTX * SWA.1 * SWA.0, CTX * GLOBAL.1 * GLOBAL.0);
        let step_n = 1 + VOCAB + BACKBONE + H;
        let data = std::fs::read(path).map_err(msg)?;
        let f: Vec<f32> = data.chunks_exact(4).map(|b| f32::from_le_bytes(b.try_into().unwrap())).collect();
        let head = BACKBONE + 64 * BACKBONE + swa_n + glb_n;
        if f.len() != head + 4 * step_n {
            return Err("MTP 골든 길이 오류".into());
        }
        let (hid, rest) = f.split_at(BACKBONE);
        let (table, rest) = rest.split_at(64 * BACKBONE);
        let (swa, rest) = rest.split_at(swa_n);
        let (glb, gold) = rest.split_at(glb_n);
        let drv = ex.driver();
        let st = ex.stream();
        let mut keep = Vec::new();
        let mut up = |bytes: &[u8]| -> R<u64> {
            let b = drv.mem_alloc(bytes.len()).map_err(msg)?;
            drv.memcpy_h2d_async_at(b.as_raw(), bytes, st).map_err(msg)?;
            let p = b.as_raw();
            keep.push(b);
            Ok(p)
        };
        let swa_p = up(f32_bytes(swa))?;
        let glb_p = up(f32_bytes(glb))?;
        let pos: Vec<u8> = (0..CTX as i32).flat_map(i32::to_le_bytes).collect();
        let pos_p = up(&pos)?;
        let k_norm = up(&[0xcd, 0x3d].repeat(GLOBAL.0))?;
        let (sb, cap, cell, vo, meta) = self.t.swa;
        ex.kernels().kv_append_swa_i8(st, swa_p, swa_p, sb, pos_p, CTX, SWA.1, SWA.0, cap, cell, vo, meta)?;
        let (gb, gcell, gmeta, _) = self.t.global;
        ex.kernels().kv_append_rawwk_i8(st, glb_p, gb, pos_p, CTX, GLOBAL.1, GLOBAL.0, ex.config().max_ctx, gcell, gmeta)?;
        self.t.global.3 = k_norm;
        (self.use_graph, self.graph, self.sparse) = (false, [None, None, None], false);
        let q = (CTX as i32 - 1).to_le_bytes();
        drv.memcpy_h2d_async_at(self.b.pos, &[q, q].concat(), st).map_err(msg)?;
        drv.memcpy_h2d_async_at(self.b.cat + (BACKBONE * 4) as u64, f32_bytes(hid), st).map_err(msg)?;
        let cos = |a: &[f32], b: &[f32]| {
            let (mut d, mut x, mut y) = (0f64, 0f64, 0f64);
            for (&p, &q) in a.iter().zip(b) {
                let (p, q) = (p as f64, q as f64);
                (d, x, y) = (d + p * q, x + p * p, y + q * q);
            }
            d / (x * y).sqrt()
        };
        let read = |ptr: u64, n: usize| -> R<Vec<f32>> {
            let mut raw = vec![0u8; n * 4];
            drv.memcpy_d2h_async_at(&mut raw, ptr, st).map_err(msg)?;
            st.synchronize().map_err(msg)?;
            Ok(raw.chunks_exact(4).map(|b| f32::from_le_bytes(b.try_into().unwrap())).collect())
        };
        let (mut tok, mut ok) = (7u32, true);
        for (j, g) in gold.chunks_exact(step_n).enumerate() {
            let row = (tok % 64) as usize * BACKBONE;
            drv.memcpy_h2d_async_at(self.b.cat, f32_bytes(&table[row..row + BACKBONE]), st).map_err(msg)?;
            if let (0, Ok(dump)) = (j, std::env::var("HD_MTP_DUMP")) {
                let mut all = Vec::new();
                for n in 0..LAYERS {
                    self.enqueue_n(ex, n, GlobalPath::Dense)?;
                    all.extend(read(self.b.x, H)?);
                }
                std::fs::write(dump, f32_bytes(&all)).map_err(msg)?;
            }
            self.enqueue(ex, GlobalPath::Dense)?;
            let expected = g[0].to_bits();
            let (gl, rest) = g[1..].split_at(VOCAB);
            let (gp, gd) = rest.split_at(BACKBONE);
            let id = read(self.b.ids, 1)?[0].to_bits();
            let (cl, cp, cd) = (
                cos(&read(self.b.logits, VOCAB)?, gl),
                cos(&read(self.b.cat + (BACKBONE * 4) as u64, BACKBONE)?, gp),
                cos(&read(self.b.normed, H)?, gd),
            );
            println!("[mtp-check] step={j} id={id} expected={expected} cos logits={cl:.6} post={cp:.6} hidden={cd:.6}");
            ok &= id == expected && cl >= 0.99 && cp >= 0.99 && cd >= 0.99;
            tok = expected;
        }
        if !ok {
            return Err("MTP 골든 불일치".into());
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn cfg() -> Value {
        json!({
            "architectures": ["Gemma4AssistantForCausalLM"], "model_type": "gemma4_assistant",
            "backbone_hidden_size": 5376, "tie_word_embeddings": true, "use_ordered_embeddings": false,
            "text_config": {
                "hidden_size": 1024, "intermediate_size": 8192, "num_hidden_layers": 4, "num_attention_heads": 32,
                "head_dim": 256, "global_head_dim": 512, "vocab_size": 262144, "hidden_activation": "gelu_pytorch_tanh",
                "rms_norm_eps": 1e-6,
                "layer_types": ["sliding_attention", "sliding_attention", "sliding_attention", "full_attention"]
            }
        })
    }

    #[test]
    fn accepts_official_31b_assistant() {
        check_config(&cfg(), 5376).unwrap();
        assert!(check_config(&cfg(), 2816).is_err());
        let mut v = cfg();
        v["use_ordered_embeddings"] = json!(true);
        assert!(check_config(&v, 5376).is_err());
        v = cfg();
        v["text_config"]["layer_types"][3] = json!("sliding_attention");
        assert!(check_config(&v, 5376).is_err());
    }
}
