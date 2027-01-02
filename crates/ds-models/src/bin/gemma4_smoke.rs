//! Gemma 4 실물 FITQ 1.0/2.0 스모크: config 파싱 → 가중치 배치 계획(GPU 불필요) →
//! `--gpu`이면 GPU 적재 → 탐욕(T=0) 생성 → 텍스트·VRAM·tok/s 출력.
//!
//! 사용: `gemma4_smoke <model_dir> [--gpu] [--chat] [--specmem] [--verify8] [--max-ctx N] [--gen N] [--prompt TEXT]...
//!        [--drafter-path DIR] [--no-drafter] [--e3-check FILE]`
//! GPU 선택은 `CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=<n>`로 외부에서 고정한다.
//! HD-P3-D: `--drafter-path`가 최우선이고, 없으면 `<model_dir>/drafter/fitq_manifest.json`이 있을 때 DFlash/EAGLE-3를
//! 자동으로 켠다(드래프터 = FITQ 2.0 `fitq_manifest.json` 폴더, `HD_DRAFTER=0`·`--no-drafter`로 끔). 드래프터가 없으면
//! 기존 AR·SpecMem 경로 그대로다.

use std::path::PathBuf;
use std::time::Instant;

use ds_cuda::gemma4_dflash::{drafter_env_disabled, gemma4_spec_generate, resolve_drafter_dir, select_suppressed_greedy};
use ds_cuda::gemma4_eagle3::Gemma4Draft;
use ds_cuda::gemma4_gpu_exec::Gemma4GpuExec;
use ds_cuda::gemma4_weights::{Gemma4GpuWeights, Gemma4WeightPlan};
use ds_cuda::CudaDriver;
use ds_models::models::gemma4::chat_template::{Gemma4ChatOptions, Gemma4ChatTemplate};
use ds_models::models::gemma4::config::Gemma4Config;
use ds_models::models::gemma4::generation_policy::load_suppressed_tokens;
use ds_models::models::gemma4::loader::Gemma4Fitq1Loader;
use ds_models::models::gemma4::model_cpu::Gemma4KvCache;
use ds_models::models::gemma4::tokenizer::Gemma4Tokenizer;

const GIB: f64 = (1u64 << 30) as f64;

struct Args {
    dir: PathBuf,
    gpu: bool,
    chat: bool,
    cpu_ref: bool,
    specmem: bool,
    verify8: bool,
    drafter_path: Option<PathBuf>,
    no_drafter: bool,
    df_check: bool,
    e3_check: Option<PathBuf>,
    max_ctx: usize,
    gen: usize,
    prompts: Vec<String>,
}

fn parse_args() -> Result<Args, String> {
    let mut it = std::env::args().skip(1);
    let dir = PathBuf::from(it.next().ok_or("모델 디렉터리 인자 누락")?);
    let mut a = Args {
        dir, gpu: false, chat: false, cpu_ref: false, specmem: false, verify8: false, drafter_path: None,
        no_drafter: false, df_check: false, e3_check: None, max_ctx: 4096, gen: 48, prompts: Vec::new(),
    };
    while let Some(k) = it.next() {
        match k.as_str() {
            "--specmem" => a.specmem = true,
            "--verify8" => a.verify8 = true,
            "--gpu" => a.gpu = true,
            "--chat" => a.chat = true,
            "--cpu-ref" => a.cpu_ref = true,
            "--drafter-path" => a.drafter_path = Some(PathBuf::from(it.next().ok_or("--drafter-path 값")?)),
            "--no-drafter" => a.no_drafter = true,
            "--df-check" => a.df_check = true,
            "--e3-check" => a.e3_check = Some(PathBuf::from(it.next().ok_or("--e3-check 골든 파일")?)),
            "--max-ctx" => a.max_ctx = it.next().ok_or("--max-ctx 값")?.parse().map_err(|e| format!("{e}"))?,
            "--gen" => a.gen = it.next().ok_or("--gen 값")?.parse().map_err(|e| format!("{e}"))?,
            "--prompt" => a.prompts.push(it.next().ok_or("--prompt 값")?),
            // 인자 1개 128 KiB 한도를 넘는 장문(256K) 프롬프트는 파일로 받는다.
            "--prompt-file" => {
                let path = it.next().ok_or("--prompt-file 값")?;
                a.prompts.push(std::fs::read_to_string(&path).map_err(|e| format!("{path}: {e}"))?);
            }
            other => return Err(format!("알 수 없는 인자 {other}")),
        }
    }
    if a.e3_check.is_some() && (!a.gpu || a.df_check || a.cpu_ref) {
        return Err("--e3-check FILE은 --gpu 단독 검사에서 사용합니다".into());
    }
    if a.prompts.is_empty() {
        a.prompts = vec!["The capital of South Korea is".into(), "대한민국의 수도는".into()];
    }
    Ok(a)
}

fn argmax(v: &[f32]) -> u32 {
    let mut best = 0usize;
    for (i, &x) in v.iter().enumerate() {
        if x > v[best] {
            best = i;
        }
    }
    best as u32
}

fn generation_greedy(logits: &mut [f32], suppressed: &[u32]) -> Result<u32, String> {
    if suppressed.is_empty() {
        return Ok(argmax(logits));
    }
    select_suppressed_greedy(logits, suppressed)
}

fn cosine(a: &[f32], b: &[f32]) -> f64 {
    let (mut d, mut na, mut nb) = (0f64, 0f64, 0f64);
    for (&x, &y) in a.iter().zip(b) {
        d += x as f64 * y as f64;
        na += x as f64 * x as f64;
        nb += y as f64 * y as f64;
    }
    d / (na.sqrt() * nb.sqrt())
}

fn top5(v: &[f32]) -> Vec<(u32, f32)> {
    let mut idx: Vec<u32> = (0..v.len() as u32).collect();
    idx.sort_by(|&a, &b| v[b as usize].total_cmp(&v[a as usize]));
    idx.into_iter().take(5).map(|i| (i, v[i as usize])).collect()
}

/// 실물 GPU 로짓을 CPU 참조(`Gemma4CpuModel`, 지연 로드)와 토큰 위치별로 대조한다.
fn cpu_ref_compare(
    a: &Args,
    cfg: &Gemma4Config,
    exec: &mut Gemma4GpuExec<'_>,
    ids: &[u32],
) -> Result<(), String> {
    let t = Instant::now();
    let model = Gemma4Fitq1Loader::new(a.dir.join("model.fitq"), cfg.clone())
        .and_then(|l| l.load_lazy())
        .map_err(|e| e.to_string())?;
    let mut cache = Gemma4KvCache::new(cfg).map_err(|e| e.to_string())?;
    println!("[cpu-ref] lazy load {:.1}s", t.elapsed().as_secs_f64());
    exec.reset_kv();
    for (pos, &tok) in ids.iter().enumerate() {
        let g = exec.forward_token(tok, pos, true)?.ok_or("GPU 로짓 누락")?;
        let t = Instant::now();
        let c = model.decode_token(&mut cache, tok).map_err(|e| e.to_string())?;
        println!(
            "[cpu-ref] pos {pos} tok {tok}: cos={:.6} gpu_top5={:?} cpu_top5={:?} ({:.1}s)",
            cosine(&g, &c),
            top5(&g),
            top5(&c),
            t.elapsed().as_secs_f64()
        );
    }
    Ok(())
}

fn run() -> Result<(), String> {
    let a = parse_args()?;
    let cfg = Gemma4Config::from_file(a.dir.join("config.json")).map_err(|e| e.to_string())?;
    let gcfg = cfg.to_gpu_config(a.max_ctx);
    let fitq = &a.dir;
    println!(
        "[config] model_type={} text={} H={} L={} moe={} globals={:?}",
        cfg.model_type,
        cfg.text_model_type,
        gcfg.hidden_size,
        gcfg.num_layers,
        gcfg.is_moe,
        (0..gcfg.num_layers).filter(|&i| gcfg.layer_is_global[i]).collect::<Vec<_>>()
    );

    let t = Instant::now();
    let plan = Gemma4WeightPlan::from_fitq_file(fitq, &gcfg)?;
    println!(
        "[plan] OK {:.2}s slabs={} slab={:.3} GiB resident={:.3} GiB lm_head kind={:?} rot_in={}",
        t.elapsed().as_secs_f64(),
        plan.slabs.len(),
        plan.total_slab_bytes as f64 / GIB,
        plan.resident_part_bytes as f64 / GIB,
        plan.lm_head.kind,
        plan.lm_head.rot_in
    );
    let mut rots = std::collections::BTreeMap::<String, usize>::new();
    let mut add = |grp: &str, d: &ds_cuda::gemma4_weights::FitqMatDesc| {
        let key = format!("{grp} {:?} n={} k={} rot_in={} rot_out={}", d.kind, d.n, d.k, d.rot_in, d.rot_out);
        *rots.entry(key).or_default() += 1;
    };
    add("lm_head", &plan.lm_head);
    for l in &plan.layers {
        let at = &l.attention;
        add("q", &at.q_proj);
        add("k", &at.k_proj);
        if let Some(v) = &at.v_proj {
            add("v", v);
        }
        add("o", &at.o_proj);
        add("mlp.gate", &l.mlp.gate_proj);
        add("mlp.up", &l.mlp.up_proj);
        add("mlp.down", &l.mlp.down_proj);
        if let Some(m) = &l.moe {
            add("router", &m.router.proj);
            for d in &m.experts_gate_up {
                add("exp.gate_up", d);
            }
            for d in &m.experts_down {
                add("exp.down", d);
            }
        }
    }
    for (k, v) in &rots {
        println!("[plan] {k} x{v}");
    }
    if !a.gpu {
        return Ok(());
    }

    let tok = Gemma4Tokenizer::from_file(a.dir.join("tokenizer.json")).map_err(|e| e.to_string())?;
    let driver = CudaDriver::load().map_err(|e| format!("드라이버: {e}"))?;
    driver.init().map_err(|e| format!("init: {e}"))?;
    let ctx = driver.primary_ctx_retain(0).map_err(|e| format!("ctx: {e}"))?;
    driver.ctx_set_current(ctx).map_err(|e| format!("ctx bind: {e}"))?;
    let (free0, total) = driver.mem_get_info().map_err(|e| format!("mem_get_info: {e}"))?;

    let t = Instant::now();
    let weights = Gemma4GpuWeights::load_from_fitq(&driver, fitq, &gcfg)?;
    let load_s = t.elapsed().as_secs_f64();
    let eps = cfg.rms_norm_eps as f32;
    let softcap = cfg.final_logit_softcapping.unwrap_or(0.0) as f32;
    // 드래프터는 실행기 청크 행 선택(VRAM 여유 기준) 전에 슬랩을 잡도록 먼저 결정한다.
    let disabled = a.no_drafter || drafter_env_disabled(std::env::var("HD_DRAFTER").ok().as_deref());
    let drafter_dir = resolve_drafter_dir(&a.dir, a.drafter_path.as_deref(), disabled);
    let drafter_reserve = match &drafter_dir {
        Some(d) => Gemma4Draft::vram_estimate(d, gcfg.hidden_size, a.max_ctx)?,
        None => 0,
    };
    let hold = if drafter_reserve > 0 {
        Some(driver.mem_alloc(drafter_reserve as usize).map_err(|e| format!("드래프터 예약 실패: {e}"))?)
    } else {
        None
    };
    let mut exec = Gemma4GpuExec::new(&driver, gcfg.clone(), &weights, eps, softcap)?;
    exec.set_suppressed_tokens(load_suppressed_tokens(&a.dir, gcfg.vocab_size)?)?;
    drop(hold);
    let mut drafter = match &drafter_dir {
        Some(d) => {
            let t = Instant::now();
            let dr = Gemma4Draft::load(&mut exec, d)?;
            match &dr {
                Gemma4Draft::Eagle(_) | Gemma4Draft::Mtp(_) => println!(
                    "[{}] drafter {} load {:.1}s 가중치 {:.3} GiB 상태 {:.3} GiB 탭 {:?} 창={} K={}",
                    dr.name(), d.display(), t.elapsed().as_secs_f64(), dr.weight_bytes() as f64 / GIB,
                    dr.state_bytes() as f64 / GIB, dr.tap_layers(), dr.tap_rows(), dr.steps()
                ),
                Gemma4Draft::DFlash(dr) => println!(
                    "[dflash] drafter {} load {:.1}s 가중치 VRAM {:.3} GiB 핀 호스트 {:.3} GiB 상태 {:.3} GiB 선택기 {} opts {:?}",
                    d.display(),
                    t.elapsed().as_secs_f64(),
                    dr.weight_bytes as f64 / GIB,
                    dr.host_bytes as f64 / GIB,
                    dr.state_bytes() as f64 / GIB,
                    dr.has_selector(),
                    dr.opts
                ),
            }
            Some(dr)
        }
        None => None,
    };
    let (free1, _) = driver.mem_get_info().map_err(|e| format!("mem_get_info: {e}"))?;
    println!(
        "[gpu] load {:.1}s, 사용 VRAM {:.3} GiB (가중치 슬랩 {:.3} GiB, max_ctx {}) / 전체 {:.2} GiB",
        load_s,
        (free0 - free1) as f64 / GIB,
        weights.stats.total_slab_bytes as f64 / GIB,
        a.max_ctx,
        total as f64 / GIB
    );

    println!("[gpu] 청크 최대 {}행", exec.aux_layout().rows);
    if let Some(path) = &a.e3_check {
        return drafter.as_mut().ok_or("--e3-check 드래프터 없음")?.check(&exec, path);
    }
    let eos: Vec<u32> = ["<eos>", "<turn|>", "<end_of_turn>"]
        .iter()
        .filter_map(|s| tok.token_id(s))
        .chain(tok.eos_id())
        .collect();
    for p in &a.prompts {
        let text = if a.chat {
            let msgs = vec![serde_json::json!({"role":"user","content":p})];
            Gemma4ChatTemplate::for_config(&cfg)
                .render_simple(&msgs, Gemma4ChatOptions::default())
                .map_err(|e| e.to_string())?
        } else {
            format!("<bos>{p}")
        };
        let ids = tok.encode_with_special(&text, true).map_err(|e| e.to_string())?;
        if a.cpu_ref {
            cpu_ref_compare(&a, &cfg, &mut exec, &ids)?;
            continue;
        }
        if let (Some(dr), true, Some(d)) = (drafter.as_mut(), a.df_check, drafter_dir.as_ref()) {
            let t = Instant::now();
            let Gemma4Draft::DFlash(dr) = dr else { return Err("--df-check에는 DFlash가 필요합니다".into()); };
            let (cos, drafts) = ds_cuda::gemma4_dflash::gemma4_drafter_check(&mut exec, dr, d, &ids)?;
            println!("[df-check] {} tok 행별 cos {:?} drafts {:?} ({:.1}s)", ids.len(), cos, drafts, t.elapsed().as_secs_f64());
            continue;
        }
        if let Some(dr) = drafter.as_mut() {
            let (out, st) = gemma4_spec_generate(&mut exec, dr, &ids, a.gen, &eos)?;
            let decoded = tok.decode(&out, false).map_err(|e| e.to_string())?;
            if ids.len() <= 8192 {
                println!("---- prompt {:?} ({} tok)\n[ids] {:?}", p, ids.len(), ids);
            } else {
                // 장문은 앞 200자와 토큰 수만 남긴다(로그 크기).
                println!("---- prompt {:?}… ({} tok)", p.chars().take(200).collect::<String>(), ids.len());
            }
            println!("[out ids] {:?}", out);
            println!("[text] {decoded}");
            let r = st.rounds.max(1) as f64;
            println!(
                "[{}] rounds={} tau={:.3} accept={:.2}% draft={:.3} ms verify={:.3} ms round={:.3} ms hist={:?}",
                dr.name(),
                st.rounds,
                st.tau(),
                100.0 * st.accept_rate(),
                1e3 * st.draft_s / r,
                1e3 * st.verify_s / r,
                1e3 * st.decode_s / r,
                &st.k_hist[1..]
            );
            println!(
                "[perf] prefill {} tok {:.3}s = {:.1} tok/s | decode {} tok {:.3}s = {:.2} tok/s",
                ids.len(),
                st.prefill_s,
                ids.len() as f64 / st.prefill_s,
                out.len(),
                st.decode_s,
                out.len() as f64 / st.decode_s
            );
            continue;
        }
        exec.reset_kv();
        let t = Instant::now();
        let mut logits = exec.prefill_tokens(&ids, 0)?;
        let pf_s = t.elapsed().as_secs_f64();
        // A/B 검수용: 프리필 마지막 행 로짓을 f32 원시 바이트로 저장(`<접두>.<토큰 수>.f32`).
        if let Ok(prefix) = std::env::var("HD_LOGIT_DUMP") {
            let bytes: Vec<u8> = logits.iter().flat_map(|v| v.to_le_bytes()).collect();
            std::fs::write(format!("{prefix}.{}.f32", ids.len()), bytes).map_err(|e| e.to_string())?;
        }
        if a.verify8 {
            let probe = [argmax(&logits); 8];
            let pos = ids.len();
            let t = Instant::now();
            let batch = exec.forward_batch_tokens(&probe, pos, None)?;
            let ms = t.elapsed().as_secs_f64() * 1000.;
            for m in 2..8 {
                exec.reset_kv();
                exec.prefill_tokens(&ids, 0)?;
                let rows = exec.forward_batch_tokens(&probe[..m], pos, None)?;
                if !rows.iter().zip(&batch).all(|(a,b)| a.to_bits() == b.to_bits()) {
                    return Err(format!("검증 M={m}과 M=8 접두 로짓 불일치"));
                }
            }
            exec.reset_kv();
            exec.prefill_tokens(&ids, 0)?;
            let mut min_cos = 1.0f64;
            for (i, row) in batch.chunks_exact(logits.len()).enumerate() {
                let ar = exec.forward_token(probe[i], pos+i, true)?.ok_or("검증 로짓 누락")?;
                min_cos = min_cos.min(cosine(row, &ar));
                if !row.iter().zip(&ar).all(|(a,b)| a.to_bits() == b.to_bits()) {
                    return Err(format!("검증 {i}행 AR 불일치 cos={min_cos}"));
                }
            }
            println!("[verify] M=8 {ms:.3} ms cos={min_cos:.9} 8행 비트 일치");
            if let Ok(prefix) = std::env::var("HD_LOGIT_DUMP") {
                let bytes: Vec<u8> = batch.iter().flat_map(|v| v.to_le_bytes()).collect();
                std::fs::write(format!("{prefix}.{}.verify.f32", ids.len()), bytes).map_err(|e| e.to_string())?;
            }
            exec.reset_kv();
            logits = exec.prefill_tokens(&ids, 0)?;
        }
        let mut mem = a.specmem.then(ds_core::specmem::SpecMem::new);
        let mut history = ids.clone();
        if let Some(db) = mem.as_mut() { db.record_slice(&history); }
        let mut out = Vec::new();
        let dec_dump = std::env::var("HD_DECODE_DUMP").ok();
        let (mut proposed, mut accepted, mut rounds) = (0usize, 0usize, 0usize);
        let t = Instant::now();
        let mut pos = ids.len();
        if mem.is_none() && dec_dump.is_none() && a.gen > 0 {
            // HD-SURG-1: 순수 greedy AR은 GPU 2-Pass argmax + M=1 CUDA Graph(4B D2H, 1.05MB 로짓 D2H 제거).
            let mut next = generation_greedy(&mut logits, exec.suppressed_tokens())?;
            drop(logits);
            loop {
                out.push(next);
                if eos.contains(&next) || out.len() >= a.gen || pos >= a.max_ctx { break; }
                next = exec.verify_greedy(&[next], pos, None)?[0];
                pos += 1;
            }
        } else {
        while out.len() < a.gen {
            let next = generation_greedy(&mut logits, exec.suppressed_tokens())?;
            out.push(next);
            if eos.contains(&next) { break; }
            if let Some(db) = mem.as_mut() {
                history.push(next);
                let limit = 7.min(a.gen-out.len()).min(a.max_ctx.saturating_sub(pos+1));
                if let Some(draft) = db.lookup_chain(&history, limit, 3) {
                    let mut inputs = vec![next];
                    inputs.extend_from_slice(&draft.tokens);
                    let mut rows = exec.forward_batch_tokens(&inputs, pos, None)?;
                    let mut keep = 0;
                    let width = logits.len();
                    for (&tok, row) in draft.tokens.iter().zip(rows.chunks_exact_mut(width)) {
                        if tok != generation_greedy(row, exec.suppressed_tokens())? { break; }
                        out.push(tok);
                        history.push(tok);
                        keep += 1;
                        if eos.contains(&tok) { break; }
                    }
                    logits.copy_from_slice(&rows[keep*width..(keep+1)*width]);
                    rounds += 1;
                    accepted += keep;
                    proposed += draft.tokens.len();
                    pos += 1 + keep;
                    exec.rewind_verified(pos)?;
                    db.observe_feedback(draft.order_idx, draft.tag, keep > 0);
                    db.record_tail(&history, keep + 1);
                    if out.last().is_some_and(|t| eos.contains(t)) { break; }
                    continue;
                }
                db.record_tail(&history, 1);
            }
            logits = exec.forward_token(next, pos, true)?.ok_or("디코드 로짓 누락")?;
            // A/B 검수용(HD-P3-B3): 처음 16 디코드 스텝 로짓을 f32 원시 바이트로 이어 쓴다(`<접두>.dec.f32`).
            if let (Some(prefix), true) = (dec_dump.as_ref(), out.len() <= 16) {
                use std::io::Write;
                let bytes: Vec<u8> = logits.iter().flat_map(|v| v.to_le_bytes()).collect();
                std::fs::OpenOptions::new().create(true).append(true).open(format!("{prefix}.dec.f32"))
                    .and_then(|mut f| f.write_all(&bytes)).map_err(|e| e.to_string())?;
            }
            pos += 1;
        }
        }
        let dec_s = t.elapsed().as_secs_f64();
        if mem.is_some() {
            println!("[specmem] 검증={rounds} 수락={accepted}/{proposed} ({:.2}%)",
                100. * accepted as f64 / proposed.max(1) as f64);
        }
        let decoded = tok.decode(&out, false).map_err(|e| e.to_string())?;
        if ids.len() <= 8192 {
                println!("---- prompt {:?} ({} tok)\n[ids] {:?}", p, ids.len(), ids);
            } else {
                // 장문은 앞 200자와 토큰 수만 남긴다(로그 크기).
                println!("---- prompt {:?}… ({} tok)", p.chars().take(200).collect::<String>(), ids.len());
            }
        println!("[out ids] {:?}", out);
        println!("[text] {decoded}");
        println!(
            "[perf] prefill {} tok {:.3}s = {:.1} tok/s | decode {} tok {:.3}s = {:.2} tok/s",
            ids.len(),
            pf_s,
            ids.len() as f64 / pf_s,
            out.len(),
            dec_s,
            out.len() as f64 / dec_s
        );
    }
    drop(drafter);
    drop(exec);
    drop(weights);
    let _ = driver.primary_ctx_release(0);
    Ok(())
}

fn main() {
    if let Err(e) = run() {
        eprintln!("오류: {e}");
        std::process::exit(1);
    }
}
