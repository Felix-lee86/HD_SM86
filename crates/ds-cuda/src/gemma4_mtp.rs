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

/// MTP assistant 설정에서 읽은 형상(31B·12B 공식 assistant 모두 지원).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Shape {
    backbone: usize,
    inter: usize,
    vocab: usize,
    heads: usize,
    layers: usize,
    /// (head_dim, KV 헤드) — SWA 층.
    swa: (usize, usize),
    /// (head_dim, KV 헤드) — Global 층.
    global: (usize, usize),
}

fn msg(e: impl ToString) -> String {
    e.to_string()
}

/// `config.json`이 Gemma-4 assistant면 값을 돌려준다(31B `gemma4_assistant` · 12B `gemma4_unified_assistant`).
pub fn config(dir: &Path) -> R<Option<Value>> {
    let path = dir.join("config.json");
    if !path.is_file() {
        return Ok(None);
    }
    let v: Value = serde_json::from_slice(&std::fs::read(path).map_err(msg)?).map_err(msg)?;
    let arch = v["architectures"].as_array().into_iter().flatten().any(|s| {
        matches!(s.as_str(), Some("Gemma4AssistantForCausalLM" | "Gemma4UnifiedAssistantForCausalLM"))
    });
    let mt = matches!(
        v["model_type"].as_str(),
        Some("gemma4_assistant" | "gemma4_unified_assistant")
    );
    Ok((arch || mt).then_some(v))
}

/// `config()`가 돌려준 assistant 설정을 검증하고 실제 형상을 판별한다.
fn check_config(v: &Value, target_h: usize) -> R<Shape> {
    let t = &v["text_config"];
    let backbone = v["backbone_hidden_size"].as_u64().ok_or("MTP backbone_hidden_size 누락")? as usize;
    if backbone != target_h {
        return Err("Gemma-4 assistant(MTP) 설정 불일치".into());
    }
    let (want_arch, want_mt, want_text) = match backbone {
        5376 => ("Gemma4AssistantForCausalLM", "gemma4_assistant", "gemma4_text"),
        2816 => ("Gemma4AssistantForCausalLM", "gemma4_assistant", "gemma4_text"),
        3840 => (
            "Gemma4UnifiedAssistantForCausalLM",
            "gemma4_unified_assistant",
            "gemma4_unified_text",
        ),
        _ => return Err("Gemma-4 assistant(MTP) 설정 불일치".into()),
    };
    let arch_ok = v["architectures"].as_array().into_iter().flatten().any(|s| s == want_arch);
    let types = ["sliding_attention", "sliding_attention", "sliding_attention", "full_attention"];
    let heads = t["num_attention_heads"].as_u64().unwrap_or(0) as usize;
    let swa_kv = t["num_key_value_heads"].as_u64().unwrap_or(0) as usize;
    let global_kv = t["num_global_key_value_heads"].as_u64().unwrap_or(0) as usize;
    if v["model_type"] != want_mt
        || !arch_ok
        || t["model_type"] != want_text
        || t["hidden_size"] != H
        || t["intermediate_size"] != 8192
        || t["num_hidden_layers"] != 4
        || t["num_attention_heads"] != heads
        || heads == 0
        || swa_kv == 0
        || global_kv == 0
        || heads % swa_kv != 0
        || heads % global_kv != 0
        || heads / swa_kv != 2
        || !matches!(heads / global_kv, 8 | 16)
        || t["head_dim"] != 256
        || t["global_head_dim"] != 512
        || t["vocab_size"] != 262144
        || t["hidden_activation"] != "gelu_pytorch_tanh"
        || t["rms_norm_eps"].as_f64() != Some(1e-6)
        || t["layer_types"] != serde_json::json!(types)
        || v["tie_word_embeddings"] != true
        || v["use_ordered_embeddings"] == true
    {
        return Err("Gemma-4 assistant(MTP) 설정 불일치".into());
    }
    Ok(Shape {
        backbone,
        inter: 8192,
        vocab: 262144,
        heads,
        layers: 4,
        swa: (256, swa_kv),
        global: (512, global_kv),
    })
}

fn steps(heads: usize) -> R<usize> {
    let Some(value) = std::env::var_os("HD_MTP_STEPS") else {
        return Ok(if heads == 16 { 4 } else { 6 });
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
    fn load(ex: &Gemma4GpuExec<'d>, dir: &Path, sh: Shape) -> R<Self> {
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
        let mut layers = Vec::with_capacity(sh.layers);
        for l in 0..sh.layers {
            let d = if l + 1 == sh.layers { sh.global.0 } else { sh.swa.0 };
            let n = |s: &str| format!("model.layers.{l}.{s}");
            layers.push(Layer {
                q: proj(&n("self_attn.q_proj.weight"), sh.heads * d, H)?,
                o: proj(&n("self_attn.o_proj.weight"), H, sh.heads * d)?,
                gate: proj(&n("mlp.gate_proj.weight"), sh.inter, H)?,
                up: proj(&n("mlp.up_proj.weight"), sh.inter, H)?,
                down: proj(&n("mlp.down_proj.weight"), H, sh.inter)?,
                in_norm: a.exact_ptr(&n("input_layernorm.weight"))?,
                q_norm: a.exact_ptr(&n("self_attn.q_norm.weight"))?,
                post_attn: a.exact_ptr(&n("post_attention_layernorm.weight"))?,
                pre_ff: a.exact_ptr(&n("pre_feedforward_layernorm.weight"))?,
                post_ff: a.exact_ptr(&n("post_feedforward_layernorm.weight"))?,
                scalar: a.exact_ptr(&n("layer_scalar"))?,
            });
        }
        Ok(Self {
            pre: proj("pre_projection.weight", H, 2 * sh.backbone)?,
            post: proj("post_projection.weight", sh.backbone, H)?,
            // tied: assistant lm_head = embed_tokens.
            head: proj("model.embed_tokens.weight", sh.vocab, H)?,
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
    sh: Shape,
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
    /// 라운드마다 재사용하는 임베딩 버퍼(`round` 힙 할당 제거).
    emb_buf: Vec<f32>,
    last: [u32; G4DF_DRAFTS],
}

impl<'d> Gemma4Mtp<'d> {
    pub fn vram_estimate(dir: &Path) -> R<u64> {
        let pack = Fitq2Pack::open(dir).map_err(msg)?;
        let bytes: u64 = plan_gpu_slabs(&pack, |_, _| true)?.iter().map(|p| p.total_bytes).sum();
        Ok(bytes + (262144 * 4 + WORK_BYTES + (16 << 20)) as u64)
    }

    pub fn load(ex: &mut Gemma4GpuExec<'d>, dir: &Path, v: &Value) -> R<Self> {
        let tc = ex.config();
        let sh = check_config(v, tc.hidden_size)?;
        if tc.vocab_size != sh.vocab {
            return Err("MTP 타깃 어휘 불일치".into());
        }
        let t = ex.mtp_shared()?;
        if (tc.n_heads, tc.n_kv_swa, tc.n_kv_global, tc.head_dim_swa, tc.head_dim_global)
            != (sh.heads, sh.swa.1, sh.global.1, sh.swa.0, sh.global.0)
        {
            return Err("MTP 타깃 어텐션 형상 불일치".into());
        }
        let taps = [tc.num_layers - 1];
        let w = Weights::load(ex, dir, sh)?;
        let drv = ex.driver();
        let mut bufs = Vec::new();
        let mut alloc = |bytes: usize| -> R<u64> {
            let b = drv.mem_alloc(bytes).map_err(msg)?;
            let p = b.as_raw();
            bufs.push(b);
            Ok(p)
        };
        // A8 작업 버퍼는 가장 긴 입력(Global q/o 투영: heads × global_head_dim)에 맞춘다.
        let qd = sh.heads * sh.global.0;
        let max_k = (2 * sh.backbone).max(qd).max(sh.inter);
        let b = Buffers {
            cat: alloc(2 * sh.backbone * 4)?,
            x: alloc(H * 4)?,
            normed: alloc(H * 4)?,
            tmp: alloc(H * 4)?,
            q: alloc(qd * 4)?,
            attn: alloc(qd * 4)?,
            gate: alloc(sh.inter * 4)?,
            up: alloc(sh.inter * 4)?,
            act: alloc(sh.inter * 4)?,
            logits: alloc(sh.vocab * 4)?,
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
            sh,
            t,
            fq: Fitq2Kernels::load(drv)?,
            bufs,
            graph: [None, None, None],
            sparse: false,
            use_graph: parse_cuda_graph_env(std::env::var("HD_CUDA_GRAPH").ok().as_deref())?,
            steps: steps(sh.heads)?,
            taps,
            emb_buf: vec![0f32; sh.backbone],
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
        self.enqueue_n(ex, self.sh.layers, path)
    }

    /// `n < layers`면 n층까지만 실행하고 `x`에 잔차를 남긴다(골든 층별 대조용).
    fn enqueue_n(&self, ex: &Gemma4GpuExec<'d>, n: usize, path: GlobalPath) -> R<()> {
        let (b, w, t, sh) = (&self.b, &self.w, &self.t, &self.sh);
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
            let global = l + 1 == sh.layers;
            let (d, nkv) = if global { sh.global } else { sh.swa };
            let (rot, (cos, sin)) = if global {
                (global_prope_rotated_pairs(d, GEMMA4_GLOBAL_PRO_PARTIAL), t.global_rope)
            } else {
                (d / 2, t.swa_rope)
            };
            self.linear(ex, b.normed, &ly.q, b.q)?;
            k.qk_norm_rope(st, b.q, ly.q_norm, cos, sin, pos_q, 1, sh.heads, d, rot, eps)?;
            if global && matches!(path, GlobalPath::Select | GlobalPath::Reuse) {
                ex.mtp_sparse_global(b.q, pos_kv, b.attn, matches!(path, GlobalPath::Select))?;
            } else if global {
                let (base, cell, meta, k_norm) = t.global;
                k.attn_global_rawwk_decode_i8(
                    st, b.q, base, k_norm, cos, sin, t.partial, b.attn, pos_kv, 1, sh.heads, nkv, cell, meta, eps,
                )?;
            } else {
                let (base, cap, cell, vo, meta) = t.swa;
                k.attn_swa_decode_i8(st, b.q, base, t.partial, b.attn, pos_kv, 1, sh.heads, nkv, t.window, cap, cell, vo, meta)?;
            }
            self.linear(ex, b.attn, &ly.o, b.tmp)?;
            // x = x + norm(o)·w_post_attn, normed = norm(x)·w_pre_ff
            k.residual_norm(st, b.tmp, ly.post_attn, b.x, 0, b.x, ly.pre_ff, b.normed, H, eps, 1)?;
            self.linear(ex, b.normed, &ly.gate, b.gate)?;
            self.linear(ex, b.normed, &ly.up, b.up)?;
            k.geglu(st, b.gate, b.up, b.act, sh.inter)?;
            self.linear(ex, b.act, &ly.down, b.tmp)?;
            // x = (x + norm(down)·w_post_ff)·layer_scalar, normed = 다음 층 input norm 또는 최종 norm
            let next = w.layers.get(l + 1).map_or(w.norm, |n| n.in_norm);
            k.residual_norm(st, b.tmp, ly.post_ff, b.x, ly.scalar, b.x, next, b.normed, H, eps, 1)?;
        }
        self.linear(ex, b.normed, &w.head, b.logits)?;
        k.argmax_2pass(st, b.logits, sh.vocab as u32, sh.vocab as u32, b.ids, b.part_v, b.part_i, 1)?;
        self.linear(ex, b.normed, &w.post, b.cat + (sh.backbone * 4) as u64)
    }

    fn step(&mut self, ex: &mut Gemma4GpuExec<'d>, token: u32, j: usize) -> R<u32> {
        ex.embed_scaled(token, &mut self.emb_buf)?;
        let st = ex.stream();
        ex.driver().memcpy_h2d_async_at(self.b.cat, f32_bytes(&self.emb_buf), st).map_err(msg)?;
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
        let backbone = self.sh.backbone;
        let hidden = ptr + (row * backbone * 4) as u64;
        ex.kernels()
            .rmsnorm_direct(st, hidden, self.t.final_norm, self.b.cat + (backbone * 4) as u64, 1, backbone, self.t.eps)?;
        let mut token = root;
        for j in 0..self.steps {
            token = self.step(ex, token, j)?;
            self.last[j] = token;
        }
        Ok(self.last)
    }

    /// CPU FP32 골든(`gold_rawwk2.bin`, f32 LE): 은닉[5376], 임베딩 표[64][5376], SWA K=V[12][16][256],
    /// Global raw Wk[12][4][512](k_norm=BF16 0x3dcd≈0.1001, 점수 분산을 실모델 수준으로 낮춘 조건) 후 4스텝 × (argmax u32, 로짓[262144], post[5376], norm 은닉[1024]).
    /// 타깃 층 58/59 슬롯을 덮어쓰므로 검사 전용 프로세스에서만 쓴다.
    pub fn check(&mut self, ex: &Gemma4GpuExec<'d>, path: &Path) -> R<()> {
        const CTX: usize = 12;
        let (swa, global, backbone, vocab) = (self.sh.swa, self.sh.global, self.sh.backbone, self.sh.vocab);
        let (swa_n, glb_n) = (CTX * swa.1 * swa.0, CTX * global.1 * global.0);
        let step_n = 1 + vocab + backbone + H;
        let data = std::fs::read(path).map_err(msg)?;
        let f: Vec<f32> = data.chunks_exact(4).map(|b| f32::from_le_bytes(b.try_into().unwrap())).collect();
        let head = backbone + 64 * backbone + swa_n + glb_n;
        if f.len() != head + 4 * step_n {
            return Err("MTP 골든 길이 오류".into());
        }
        let (hid, rest) = f.split_at(backbone);
        let (table, rest) = rest.split_at(64 * backbone);
        let (swa_gold, rest) = rest.split_at(swa_n);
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
        let swa_p = up(f32_bytes(swa_gold))?;
        let glb_p = up(f32_bytes(glb))?;
        let pos: Vec<u8> = (0..CTX as i32).flat_map(i32::to_le_bytes).collect();
        let pos_p = up(&pos)?;
        let k_norm = up(&[0xcd, 0x3d].repeat(global.0))?;
        let (sb, cap, cell, vo, meta) = self.t.swa;
        ex.kernels().kv_append_swa_i8(st, swa_p, swa_p, sb, pos_p, CTX, swa.1, swa.0, cap, cell, vo, meta)?;
        let (gb, gcell, gmeta, _) = self.t.global;
        ex.kernels().kv_append_rawwk_i8(st, glb_p, gb, pos_p, CTX, global.1, global.0, ex.config().max_ctx, gcell, gmeta)?;
        self.t.global.3 = k_norm;
        (self.use_graph, self.graph, self.sparse) = (false, [None, None, None], false);
        let q = (CTX as i32 - 1).to_le_bytes();
        drv.memcpy_h2d_async_at(self.b.pos, &[q, q].concat(), st).map_err(msg)?;
        drv.memcpy_h2d_async_at(self.b.cat + (backbone * 4) as u64, f32_bytes(hid), st).map_err(msg)?;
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
            let row = (tok % 64) as usize * backbone;
            drv.memcpy_h2d_async_at(self.b.cat, f32_bytes(&table[row..row + backbone]), st).map_err(msg)?;
            if let (0, Ok(dump)) = (j, std::env::var("HD_MTP_DUMP")) {
                let mut all = Vec::new();
                for n in 0..self.sh.layers {
                    self.enqueue_n(ex, n, GlobalPath::Dense)?;
                    all.extend(read(self.b.x, H)?);
                }
                std::fs::write(dump, f32_bytes(&all)).map_err(msg)?;
            }
            self.enqueue(ex, GlobalPath::Dense)?;
            let expected = g[0].to_bits();
            let (gl, rest) = g[1..].split_at(vocab);
            let (gp, gd) = rest.split_at(backbone);
            let id = read(self.b.ids, 1)?[0].to_bits();
            let (cl, cp, cd) = (
                cos(&read(self.b.logits, vocab)?, gl),
                cos(&read(self.b.cat + (backbone * 4) as u64, backbone)?, gp),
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
                "model_type": "gemma4_text",
                "hidden_size": 1024, "intermediate_size": 8192, "num_hidden_layers": 4, "num_attention_heads": 32,
                "num_key_value_heads": 16, "num_global_key_value_heads": 4,
                "head_dim": 256, "global_head_dim": 512, "vocab_size": 262144, "hidden_activation": "gelu_pytorch_tanh",
                "rms_norm_eps": 1e-6,
                "layer_types": ["sliding_attention", "sliding_attention", "sliding_attention", "full_attention"]
            }
        })
    }

    fn cfg_26b() -> Value {
        json!({
            "architectures": ["Gemma4AssistantForCausalLM"], "model_type": "gemma4_assistant",
            "backbone_hidden_size": 2816, "tie_word_embeddings": true, "use_ordered_embeddings": false,
            "text_config": {
                "model_type": "gemma4_text",
                "hidden_size": 1024, "intermediate_size": 8192, "num_hidden_layers": 4, "num_attention_heads": 16,
                "num_key_value_heads": 8, "num_global_key_value_heads": 2,
                "head_dim": 256, "global_head_dim": 512, "vocab_size": 262144, "hidden_activation": "gelu_pytorch_tanh",
                "rms_norm_eps": 1e-6,
                "layer_types": ["sliding_attention", "sliding_attention", "sliding_attention", "full_attention"]
            }
        })
    }

    fn cfg_12b() -> Value {
        json!({
            "architectures": ["Gemma4UnifiedAssistantForCausalLM"], "model_type": "gemma4_unified_assistant",
            "backbone_hidden_size": 3840, "tie_word_embeddings": true, "use_ordered_embeddings": false,
            "text_config": {
                "model_type": "gemma4_unified_text",
                "hidden_size": 1024, "intermediate_size": 8192, "num_hidden_layers": 4, "num_attention_heads": 16,
                "num_key_value_heads": 8, "num_global_key_value_heads": 1,
                "head_dim": 256, "global_head_dim": 512, "vocab_size": 262144, "hidden_activation": "gelu_pytorch_tanh",
                "rms_norm_eps": 1e-6,
                "layer_types": ["sliding_attention", "sliding_attention", "sliding_attention", "full_attention"]
            }
        })
    }

    #[test]
    fn accepts_official_31b_assistant() {
        let sh = check_config(&cfg(), 5376).unwrap();
        assert_eq!((sh.backbone, sh.heads, sh.swa, sh.global), (5376, 32, (256, 16), (512, 4)));
        assert!(check_config(&cfg(), 2816).is_err());
        let mut v = cfg();
        v["use_ordered_embeddings"] = json!(true);
        assert!(check_config(&v, 5376).is_err());
        v = cfg();
        v["text_config"]["layer_types"][3] = json!("sliding_attention");
        assert!(check_config(&v, 5376).is_err());
    }

    #[test]
    fn accepts_official_26b_assistant() {
        let sh = check_config(&cfg_26b(), 2816).unwrap();
        assert_eq!((sh.backbone, sh.heads, sh.swa, sh.global), (2816, 16, (256, 8), (512, 2)));
        assert!(check_config(&cfg_26b(), 5376).is_err());
        let mut v = cfg_26b();
        v["architectures"][0] = json!("Gemma4UnifiedAssistantForCausalLM");
        assert!(check_config(&v, 2816).is_err());
    }

    #[test]
    fn accepts_official_12b_unified_assistant() {
        let sh = check_config(&cfg_12b(), 3840).unwrap();
        assert_eq!((sh.backbone, sh.heads, sh.swa, sh.global), (3840, 16, (256, 8), (512, 1)));
        assert_eq!(sh.heads / sh.global.1, 16);
        assert!(check_config(&cfg_12b(), 5376).is_err());
        // 31B/12B 식별자·형상 교차 불일치 거부
        let mut v = cfg_12b();
        v["model_type"] = json!("gemma4_assistant");
        assert!(check_config(&v, 3840).is_err());
        v = cfg_12b();
        v["architectures"][0] = json!("Gemma4AssistantForCausalLM");
        assert!(check_config(&v, 3840).is_err());
        v = cfg_12b();
        v["text_config"]["model_type"] = json!("gemma4_text");
        assert!(check_config(&v, 3840).is_err());
        v = cfg_12b();
        v["text_config"]["num_global_key_value_heads"] = json!(4);
        assert!(check_config(&v, 3840).is_err());
        v = cfg_12b();
        v["use_ordered_embeddings"] = json!(true);
        assert!(check_config(&v, 3840).is_err());
    }
}
