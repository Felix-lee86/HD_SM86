//! Gemma 4 GPU 서빙 런타임(HD-P4A): `ds-server` 정식 엔진 직결.
//!
//! - 적재: `model.fitq`(FITQ 1.0 파일/폴더) · `fitq_manifest.json`(FITQ 2.0 폴더) 자동 분기
//!   (`Gemma4GpuWeights::load_from_fitq`), 원클릭 드래프터(`<모델>/drafter/fitq_manifest.json`, `--drafter-path` 최우선,
//!   `--no-drafter`·`HD_DRAFTER=0`·`DS_SPEC_DECODE=0`으로 끔)
//! - 컨텍스트: 사용자 명시(`DS_MAX_CTX`/`DS_MAX_CONTEXT`) 최우선, 아니면 `cuMemGetInfo_v2` 여유 VRAM 기반 자동(최대 262,144)
//! - 디코드: T≤0.01·JSON 제약 없음 + 드래프터 → Spec K(`gemma4_spec_generate`와 같은 순서·커널, AR과 비트 동일),
//!   그 밖(T>0·JSON 제약·드래프터 없음) → AR(호스트 로짓, JSON 마스킹, Coupled Gumbel-Max)
//! - 멀티턴 Prefix 재사용(직전 KV 토큰 열과 공통 접두, SWA 링 경계 검사)과 취소·오류 시 KV 장부 롤백

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::Instant;

use ds_core::{
    EngineError, JsonLogitMasker, MaskActivation, ReasoningEffort, ResponseFormat, Result,
    SamplerConfig, VocabByteIndex,
};
use ds_cuda::driver::CUcontext;
use ds_cuda::gemma4_dflash::{accept_len, drafter_env_disabled, resolve_drafter_dir, G4DF_BLOCK, G4DF_DRAFTS};
use ds_cuda::gemma4_eagle3::Gemma4Draft;
use ds_cuda::gemma4_gpu_exec::{exec_vram_estimate, Gemma4GpuExec};
use ds_cuda::gemma4_weights::Gemma4GpuWeights;
use ds_cuda::CudaDriver;

use super::chat_template::Gemma4ChatTemplate;
use super::config::Gemma4Config;
use super::serving::{
    argmax_first, explicit_ctx_request, greedy_cutoff_exceeded, pick_auto_ctx, render_gemma4_prompt,
    reusable_prefix_len, sample_gumbel, GEMMA4_MAX_AUTO_CTX,
};
use super::tokenizer::Gemma4Tokenizer;

const GIB: f64 = (1u64 << 30) as f64;
/// 자동 ctx 산정 시 실행기·드래프터 추정치 위에 더 남겨 둘 여유(드라이버·그래프·단편화).
const AUTO_CTX_SAFETY: u64 = 384 << 20;
/// 기본 종료 토큰(`generation_config.json` `eos_token_id`가 없을 때): `<eos>`, `<turn|>`, `<|tool_response>`.
const DEFAULT_STOP_IDS: [u32; 3] = [1, 106, 50];
/// 진행 중 요청이 KV를 어디까지 썼는지 모를 때 쓰는 독(다음 요청 재사용 금지).
const HI_WATER_POISON: usize = usize::MAX / 4;

fn gpu(e: impl std::fmt::Display) -> EngineError {
    EngineError::Gpu(e.to_string())
}

/// 적재 옵션.
#[derive(Debug, Clone, Default)]
pub struct Gemma4OpenOptions {
    /// `--drafter-path`/`DS_DRAFTER_PATH`(최우선).
    pub drafter_path: Option<PathBuf>,
    /// `--no-drafter`(자동 감지 끔).
    pub no_drafter: bool,
    /// 사용자 명시 컨텍스트(없으면 자동).
    pub ctx_request: Option<usize>,
}

impl Gemma4OpenOptions {
    /// 서버 설정에서 옵션을 만든다(`DS_MAX_CTX` → `DS_MAX_CONTEXT`/TOML `max_context`가 기본값이 아닐 때).
    pub fn from_server(drafter: Option<&str>, no_drafter: bool, cfg_max_context: usize, default_max_context: usize) -> Self {
        Self {
            drafter_path: drafter.map(str::trim).filter(|s| !s.is_empty()).map(PathBuf::from),
            no_drafter,
            ctx_request: explicit_ctx_request(std::env::var("DS_MAX_CTX").ok().as_deref(), cfg_max_context, default_max_context),
        }
    }
}

/// `/health`·`/v1/models`용 정적 정보.
#[derive(Debug, Clone)]
pub struct Gemma4RuntimeInfo {
    pub model_type: String,
    pub variant: &'static str,
    pub fitq_version: u32,
    pub max_ctx: usize,
    pub spec_decode: bool,
    pub drafter: Option<String>,
    pub drafter_type: Option<&'static str>,
    pub draft_steps: Option<usize>,
    pub draft_kv_window: Option<usize>,
    pub draft_svd: bool,
    pub cublas: bool,
    pub chunk_rows: usize,
    pub weights_bytes: u64,
    pub engine_vram_bytes: u64,
    pub gpu_sm_count: u32,
}

/// 요청 1건 입력.
pub struct Gemma4Request<'a> {
    pub messages: &'a [ds_core::ChatMessage],
    pub sampler: SamplerConfig,
    pub max_new_tokens: usize,
    pub reasoning: ReasoningEffort,
    pub response_format: Option<ResponseFormat>,
    pub cancel: Option<Arc<AtomicBool>>,
}

/// Gemma 4 GPU 서빙 런타임. CUDA 자원은 프로세스 수명 동안 유지한다(드라이버·가중치 `Box::leak`).
pub struct Gemma4GpuRuntime {
    // 필드 drop 순서: 드래프터 → 실행기(가중치·드라이버는 'static 누수).
    drafter: Option<Gemma4Draft<'static>>,
    exec: Gemma4GpuExec<'static>,
    drv: &'static CudaDriver,
    weights: &'static Gemma4GpuWeights<'static>,
    cx: usize,
    cfg: Gemma4Config,
    tokenizer: Arc<Gemma4Tokenizer>,
    template: Gemma4ChatTemplate,
    model_dir: PathBuf,
    drafter_dir: Option<PathBuf>,
    fitq_version: u32,
    max_ctx: usize,
    rows: usize,
    stop_ids: Vec<u32>,
    tap_layers: Vec<usize>,
    tap_rows: usize,
    vocab_index: Option<Arc<VocabByteIndex>>,
    /// 위치 `[0, len)` KV가 유효한 토큰 열(멀티턴 Prefix 재사용 장부).
    kv_tokens: Vec<u32>,
    /// 마지막 콜드 프리필 이후 실제로 기록한 최대 위치 + 1(검증 선기록 포함, SWA 링 덮어쓰기 판정).
    hi_water: usize,
    engine_vram_bytes: u64,
    gpu_sm_count: u32,
}

// SAFETY: CUDA 핸들은 엔진 뮤텍스로 직렬화하며, 요청마다 같은 Primary Context를 현재 스레드에 바인딩한다.
unsafe impl Send for Gemma4GpuRuntime {}

/// 모델 경로(폴더 또는 `model.fitq`/`fitq_manifest.json` 파일)를 모델 폴더로 정규화한다.
pub fn normalize_gemma4_dir(path: &Path) -> std::result::Result<PathBuf, String> {
    if path.is_file() {
        return Ok(path.parent().filter(|p| !p.as_os_str().is_empty()).unwrap_or(Path::new(".")).to_path_buf());
    }
    if path.is_dir() {
        return Ok(path.to_path_buf());
    }
    Err(format!("Gemma-4 모델 경로가 없습니다: {}", path.display()))
}

/// `generation_config.json`의 `eos_token_id`(정수 또는 배열). 없으면 기본 3종.
fn load_stop_ids(dir: &Path, tok: &Gemma4Tokenizer) -> Vec<u32> {
    let mut ids: Vec<u32> = std::fs::read_to_string(dir.join("generation_config.json"))
        .ok()
        .and_then(|s| serde_json::from_str::<serde_json::Value>(&s).ok())
        .and_then(|v| v.get("eos_token_id").cloned())
        .map(|v| match v {
            serde_json::Value::Array(a) => a.iter().filter_map(|x| x.as_u64()).map(|x| x as u32).collect(),
            serde_json::Value::Number(n) => n.as_u64().map(|x| vec![x as u32]).unwrap_or_default(),
            _ => Vec::new(),
        })
        .unwrap_or_default();
    if ids.is_empty() {
        ids = DEFAULT_STOP_IDS.to_vec();
    }
    for t in ["<turn|>", "<eos>"] {
        if let Some(id) = tok.token_id(t) {
            if !ids.contains(&id) {
                ids.push(id);
            }
        }
    }
    ids
}

fn spec_env_disabled() -> bool {
    matches!(
        std::env::var("DS_SPEC_DECODE").ok().as_deref().map(str::trim),
        Some("0") | Some("false") | Some("off") | Some("FALSE") | Some("OFF")
    )
}

impl Gemma4GpuRuntime {
    /// 모델을 GPU0(현재 `CUDA_VISIBLE_DEVICES`의 첫 장치)에 적재한다.
    pub fn open(model_path: &Path, opts: &Gemma4OpenOptions) -> std::result::Result<Self, String> {
        let dir = normalize_gemma4_dir(model_path)?;
        let cfg = Gemma4Config::from_file(dir.join("config.json")).map_err(|e| e.to_string())?;
        let tokenizer = Gemma4Tokenizer::from_file(dir.join("tokenizer.json")).map_err(|e| e.to_string())?;
        let fitq_version = if dir.join("fitq_manifest.json").is_file() { 2 } else { 1 };
        let drv0 = CudaDriver::load().map_err(|e| format!("CUDA 드라이버 로드 실패: {e}"))?;
        drv0.init().map_err(|e| format!("CUDA 초기화 실패: {e}"))?;
        let dev = drv0.device(0).map_err(|e| format!("CUDA 디바이스 조회 실패: {e}"))?;
        let cx = drv0.primary_ctx_retain(dev).map_err(|e| format!("CUDA Primary Context 획득 실패: {e}"))?;
        drv0.ctx_set_current(cx).map_err(|e| format!("CUDA 컨텍스트 설정 실패: {e}"))?;
        let gpu_sm_count = drv0.device_sm_count(dev).unwrap_or(0);
        let (free0, total) = drv0.mem_get_info().map_err(|e| format!("mem_get_info 실패: {e}"))?;
        let drv: &'static CudaDriver = Box::leak(Box::new(drv0));

        let cap = cfg.max_position_embeddings.clamp(1, GEMMA4_MAX_AUTO_CTX);
        let t0 = Instant::now();
        let weights: &'static Gemma4GpuWeights<'static> = Box::leak(Box::new(
            Gemma4GpuWeights::load_from_fitq(drv, &dir, &cfg.to_gpu_config(cap))
                .map_err(|e| format!("Gemma-4 가중치 적재 실패: {e}"))?,
        ));
        let load_s = t0.elapsed().as_secs_f64();

        let disabled = opts.no_drafter
            || drafter_env_disabled(std::env::var("HD_DRAFTER").ok().as_deref())
            || spec_env_disabled();
        let drafter_dir = resolve_drafter_dir(&dir, opts.drafter_path.as_deref(), disabled && opts.drafter_path.is_none());
        let drafter_dir = if spec_env_disabled() { None } else { drafter_dir };
        if let Some(d) = &drafter_dir {
            if !d.join("fitq_manifest.json").is_file() {
                return Err(format!("드래프터 폴더에 fitq_manifest.json이 없습니다: {}", d.display()));
            }
        }
        let hidden = cfg.hidden_size;
        let drafter_need = |ctx: usize| -> std::result::Result<u64, String> {
            match &drafter_dir {
                Some(d) => Gemma4Draft::vram_estimate(d, hidden, ctx),
                None => Ok(0),
            }
        };
        let free_w = drv.mem_get_info().map_err(|e| format!("mem_get_info 실패: {e}"))?.0;
        let max_ctx = match opts.ctx_request {
            Some(req) => {
                let c = req.min(cfg.max_position_embeddings).max(64);
                if c != req {
                    eprintln!("[gemma4] 요청 컨텍스트 {req} → 모델 상한 {c}로 제한");
                }
                c
            }
            None => pick_auto_ctx(cap, free_w, |ctx| {
                Ok(exec_vram_estimate(weights, &cfg.to_gpu_config(ctx))? + drafter_need(ctx)? + AUTO_CTX_SAFETY)
            })?,
        };
        let gcfg = cfg.to_gpu_config(max_ctx);
        // 드래프터 슬랩을 실행기 청크 행 선택(VRAM 여유 기준) 전에 잡는다(gemma4_smoke와 같은 순서).
        let reserve = drafter_need(max_ctx)?;
        let hold = if reserve > 0 {
            Some(drv.mem_alloc(reserve as usize).map_err(|e| format!("드래프터 예약 실패: {e}"))?)
        } else {
            None
        };
        let eps = cfg.rms_norm_eps as f32;
        let softcap = cfg.final_logit_softcapping.unwrap_or(0.0) as f32;
        let mut exec = Gemma4GpuExec::new(drv, gcfg, weights, eps, softcap)?;
        drop(hold);
        let drafter = match &drafter_dir {
            Some(d) => {
                let t = Instant::now();
                let dr = Gemma4Draft::load(&mut exec, d)?;
                eprintln!(
                    "[gemma4] 드래프터 {} 적재 {:.1}s 가중치 {:.3} GiB 상태 {:.3} GiB 탭 {:?} 탭행 {}",
                    d.display(),
                    t.elapsed().as_secs_f64(),
                    dr.weight_bytes() as f64 / GIB,
                    dr.state_bytes() as f64 / GIB,
                    dr.tap_layers(),
                    dr.tap_rows()
                );
                Some(dr)
            }
            None => None,
        };
        let want_svd = matches!(std::env::var("HD_DRAFT_SVD").ok().as_deref().map(str::trim), Some("1") | Some("on") | Some("true"));
        if want_svd && drafter.is_some() && !dir.join("lmhead_svd512.bin").is_file() {
            eprintln!(
                "[fitq-svd] 경고: HD_DRAFT_SVD=1이지만 {}/lmhead_svd512.bin이 없어 원본 드래프트 헤드를 씁니다",
                dir.display()
            );
        }
        let free1 = drv.mem_get_info().map_err(|e| format!("mem_get_info 실패: {e}"))?.0;
        let rows = exec.aux_layout().rows;
        let (tap_layers, tap_rows) =
            drafter.as_ref().map_or((Vec::new(), 0), |d| (d.tap_layers().to_vec(), d.tap_rows()));
        let stop_ids = load_stop_ids(&dir, &tokenizer);
        let template = Gemma4ChatTemplate::for_config(&cfg);
        eprintln!(
            "[gemma4] {} ({}, FITQ {}) 적재 {:.1}s · VRAM {:.3}/{:.2} GiB · max_ctx {} · 청크 {}행 · Spec {} · cuBLAS {} · SM {}",
            dir.display(),
            cfg.variant_name(),
            fitq_version,
            load_s,
            free0.saturating_sub(free1) as f64 / GIB,
            total as f64 / GIB,
            max_ctx,
            rows,
            drafter.as_ref().map_or_else(|| "꺼짐".into(), |d| format!("{}({})", d.steps(), d.name())),
            exec.cublas_active(),
            gpu_sm_count
        );
        Ok(Self {
            drafter,
            exec,
            drv,
            weights,
            cx: cx as usize,
            cfg,
            tokenizer: Arc::new(tokenizer),
            template,
            model_dir: dir,
            drafter_dir,
            fitq_version,
            max_ctx,
            rows,
            stop_ids,
            tap_layers,
            tap_rows,
            vocab_index: None,
            kv_tokens: Vec::new(),
            hi_water: 0,
            engine_vram_bytes: free0.saturating_sub(free1),
            gpu_sm_count,
        })
    }

    fn bind_ctx(&self) -> Result<()> {
        self.drv
            .ctx_set_current(self.cx as CUcontext)
            .map_err(|e| gpu(format!("CUDA 컨텍스트 바인딩 실패: {e}")))
    }

    /// 정적 정보.
    pub fn info(&self) -> Gemma4RuntimeInfo {
        Gemma4RuntimeInfo {
            model_type: self.cfg.model_type.clone(),
            variant: self.cfg.variant_name(),
            fitq_version: self.fitq_version,
            max_ctx: self.max_ctx,
            spec_decode: self.drafter.is_some(),
            drafter: self.drafter_dir.as_ref().map(|d| d.display().to_string()),
            drafter_type: self.drafter.as_ref().map(Gemma4Draft::name),
            draft_steps: self.drafter.as_ref().map(Gemma4Draft::steps),
            draft_kv_window: self.drafter.as_ref().and_then(|d| matches!(d, Gemma4Draft::Eagle(_)).then(|| d.tap_rows())),
            draft_svd: self.drafter.as_ref().is_some_and(|d| d.has_svd()),
            cublas: self.exec.cublas_active(),
            chunk_rows: self.rows,
            weights_bytes: self.weights.stats.total_slab_bytes
                + self.drafter.as_ref().map_or(0, |d| d.weight_bytes()),
            engine_vram_bytes: self.engine_vram_bytes,
            gpu_sm_count: self.gpu_sm_count,
        }
    }

    pub fn max_ctx(&self) -> usize {
        self.max_ctx
    }

    pub fn model_dir(&self) -> &Path {
        &self.model_dir
    }

    /// 프롬프트 토큰화·서버 가드 공용 토크나이저.
    pub fn tokenizer(&self) -> Arc<Gemma4Tokenizer> {
        self.tokenizer.clone()
    }

    /// 모델 variant에 맞는 공식 템플릿.
    pub fn template(&self) -> Gemma4ChatTemplate {
        self.template
    }

    /// 직전 KV 장부 길이(테스트·진단).
    pub fn cached_kv_len(&self) -> usize {
        self.kv_tokens.len()
    }

    /// 어휘 바이트 인덱스(최초 JSON 제약 요청 시 1회 구축, 특수 토큰은 빈 바이트 = 제약 중 금지).
    fn vocab_index(&mut self) -> Arc<VocabByteIndex> {
        if let Some(v) = &self.vocab_index {
            return v.clone();
        }
        let n = self.tokenizer.vocab_size();
        let entries: Vec<Vec<u8>> = (0..n as u32)
            .map(|id| self.tokenizer.token_bytes(id, true).ok().flatten().unwrap_or_default())
            .collect();
        let idx = Arc::new(VocabByteIndex::from_token_bytes(entries));
        self.vocab_index = Some(idx.clone());
        idx
    }

    fn json_masker(&mut self, fmt: Option<&ResponseFormat>, reasoning: ReasoningEffort) -> Result<Option<JsonLogitMasker>> {
        let Some(fmt) = fmt else { return Ok(None) };
        let Some(grammar) = fmt.compile_grammar().map_err(EngineError::InvalidConfig)? else {
            return Ok(None);
        };
        let vocab = self.vocab_index();
        let activation = if reasoning.is_enabled() {
            MaskActivation::PendingGemma4ChannelEnd
        } else {
            MaskActivation::Immediate
        };
        Ok(Some(JsonLogitMasker::new(vocab, self.stop_ids.clone(), &grammar, activation)))
    }

    /// 프롬프트를 렌더링·토큰화한다(서버 프롬프트 가드와 같은 규칙).
    pub fn encode_prompt(&self, messages: &[ds_core::ChatMessage], reasoning: ReasoningEffort) -> Result<Vec<u32>> {
        let prompt = render_gemma4_prompt(self.template, messages, reasoning)?;
        self.tokenizer.encode_with_special(&prompt, true)
    }

    /// 요청 1건을 실행한다. 확정 텍스트 조각(특수 태그 원문 포함)마다 `on_text`를 부르고 `false`면 즉시 멈춘다.
    pub fn run_completion<F: FnMut(&str) -> bool>(
        &mut self,
        req: Gemma4Request<'_>,
        mut on_text: F,
    ) -> Result<crate::CompletionStats> {
        self.bind_ctx()?;
        let ids = self.encode_prompt(req.messages, req.reasoning)?;
        if ids.is_empty() {
            return Err(EngineError::InvalidConfig("빈 프롬프트".into()));
        }
        if ids.len() >= self.max_ctx {
            return Err(EngineError::InvalidConfig(format!(
                "프롬프트 토큰 {} ≥ max_context {}",
                ids.len(),
                self.max_ctx
            )));
        }
        let cancel = req.cancel.clone();
        let is_cancelled = move || cancel.as_ref().is_some_and(|f| f.load(Ordering::Relaxed));
        if is_cancelled() {
            return Err(EngineError::Cancelled);
        }
        let mut masker = self.json_masker(req.response_format.as_ref(), req.reasoning)?;
        let sampled = greedy_cutoff_exceeded(&req.sampler);
        let use_spec = self.drafter.is_some() && !sampled && masker.is_none();

        // ── 프리필(멀티턴 Prefix 재사용) ──
        let lcp = reusable_prefix_len(&self.kv_tokens, self.hi_water, &ids, self.rows);
        if lcp == 0 {
            self.kv_tokens.clear();
        } else {
            self.kv_tokens.truncate(lcp);
        }
        let floor = if lcp == 0 { 0 } else { self.hi_water };
        // 진행 중에는 독을 걸어 두고(패닉 시 다음 요청 재사용 금지), 끝나면 실제 기록 최대 위치로 되돌린다.
        self.hi_water = HI_WATER_POISON;
        let mut hi = floor;
        let t_pf = Instant::now();
        // 타깃은 공통 접두를 재사용하되 두 드래프터 모두 이번 요청의 탭 구간만 읽는다.
        let tap_from = ids.len().saturating_sub(self.tap_rows).max(lcp);
        let pf = {
            let Self { exec, drafter, tap_layers, .. } = self;
            match (use_spec, drafter.as_mut()) {
                (true, Some(dr)) => {
                    dr.reset();
                    let r = exec.prefill_cancellable(
                        &ids[lcp..],
                        lcp,
                        Some((tap_layers.as_slice(), tap_from)),
                        &is_cancelled,
                        |e, rows, pos0| dr.ctx_from_taps(e, rows, pos0, &ids),
                    );
                    dr.set_ctx_start(tap_from);
                    r
                }
                _ => exec.prefill_cancellable(&ids[lcp..], lcp, None, &is_cancelled, |_, _, _| Ok(())),
            }
        };
        let logits = match pf {
            Ok((Some(l), _)) => l,
            Ok((None, done)) => {
                let done = done.clamp(lcp, ids.len());
                self.kv_tokens.extend_from_slice(&ids[lcp..done]);
                self.hi_water = hi.max(done);
                return Err(EngineError::Cancelled);
            }
            Err(e) => {
                self.kv_tokens.clear();
                self.hi_water = 0;
                return Err(gpu(format!("Gemma-4 프리필 실패: {e}")));
            }
        };
        self.kv_tokens.extend_from_slice(&ids[lcp..]);
        hi = hi.max(ids.len());
        let prefill_secs = t_pf.elapsed().as_secs_f64();

        // ── 디코드 ──
        let mut st = DecodeState::new(self.stop_ids.clone(), req.max_new_tokens);
        let decode_started = Instant::now();
        let result = if use_spec {
            self.decode_spec(&ids, logits, &mut st, &mut hi, &is_cancelled, &mut on_text)
        } else {
            self.decode_ar(&ids, logits, &req.sampler, sampled, masker.as_mut(), &mut st, &mut hi, &is_cancelled, &mut on_text)
        };
        self.hi_water = hi;
        if let Err(e) = result {
            // 실행 오류: KV 장부를 비워 다음 요청은 콜드 프리필.
            self.kv_tokens.clear();
            self.hi_water = 0;
            return Err(e);
        }
        if !st.cancelled {
            let tail = st.filter.finish();
            if !tail.is_empty() {
                st.output.push_str(&tail);
                if !on_text(&tail) {
                    st.cancelled = true;
                }
            }
        }
        let decode_secs = decode_started.elapsed().as_secs_f64();
        let prefill_toks = ids.len() - lcp;
        let per_round = |secs: f64| if st.rounds > 0 { secs * 1e3 / st.rounds as f64 } else { 0.0 };
        Ok(crate::CompletionStats {
            prefill_toks,
            decode_toks: st.decode_toks,
            reached_length: !st.stopped && !st.cancelled && (st.decode_toks >= req.max_new_tokens || st.ctx_full),
            cached_toks: lcp,
            prefill_tps: if prefill_toks > 0 { prefill_toks as f64 / prefill_secs.max(1e-9) } else { 0.0 },
            decode_tps: if st.decode_toks > 0 { st.decode_toks as f64 / decode_secs.max(1e-9) } else { 0.0 },
            cuda_graph_hits: 0,
            cuda_graph_captures: 0,
            decode_rounds: st.rounds,
            spec_rounds: st.spec_rounds,
            engine_round_ms: per_round(st.engine_secs),
            http_round_ms: per_round(decode_secs),
            output: std::mem::take(&mut st.output),
        })
    }

    /// AR: 호스트 로짓 → (JSON 마스킹) → argmax 또는 Coupled Gumbel-Max.
    #[allow(clippy::too_many_arguments)]
    fn decode_ar<F: FnMut(&str) -> bool>(
        &mut self,
        ids: &[u32],
        mut logits: Vec<f32>,
        cfg: &SamplerConfig,
        sampled: bool,
        mut masker: Option<&mut JsonLogitMasker>,
        st: &mut DecodeState,
        hi: &mut usize,
        is_cancelled: &dyn Fn() -> bool,
        on_text: &mut F,
    ) -> Result<()> {
        let mut pos = ids.len();
        if !sampled && masker.is_none() {
            // HD-SURG-1: 순수 greedy AR은 GPU 2-Pass argmax + M=1 CUDA Graph(1.05MB 로짓 D2H 제거).
            let mut tok = argmax_first(&logits);
            drop(logits);
            loop {
                if is_cancelled() {
                    st.cancelled = true;
                    return Ok(());
                }
                if !emit_token(&self.tokenizer, st, tok, on_text)? {
                    return Ok(());
                }
                if pos + 1 >= self.max_ctx {
                    st.ctx_full = true;
                    return Ok(());
                }
                let t = Instant::now();
                tok = self.exec.verify_greedy(&[tok], pos, None).map_err(gpu)?[0];
                st.engine_secs += t.elapsed().as_secs_f64();
                st.rounds += 1;
                self.kv_tokens.push(tok);
                pos += 1;
                *hi = (*hi).max(pos);
            }
        }
        loop {
            if is_cancelled() {
                st.cancelled = true;
                return Ok(());
            }
            if let Some(m) = masker.as_deref() {
                m.mask_logits(&mut logits);
            }
            let tok = if sampled { sample_gumbel(&logits, cfg, pos) } else { argmax_first(&logits) };
            if let Some(m) = masker.as_deref_mut() {
                let raw = self.tokenizer.token_bytes(tok, false)?.map(|b| String::from_utf8_lossy(&b).into_owned());
                m.accept_token(tok, raw.as_deref());
            }
            if !emit_token(&self.tokenizer, st, tok, on_text)? {
                return Ok(());
            }
            if pos + 1 >= self.max_ctx {
                st.ctx_full = true;
                return Ok(());
            }
            let t = Instant::now();
            logits = self
                .exec
                .forward_token(tok, pos, true)
                .map_err(gpu)?
                .ok_or_else(|| gpu("디코드 로짓 누락"))?;
            st.engine_secs += t.elapsed().as_secs_f64();
            st.rounds += 1;
            self.kv_tokens.push(tok);
            pos += 1;
            *hi = (*hi).max(pos);
        }
    }

    /// Spec K(T=0): `gemma4_spec_generate`와 같은 순서(검증 M=K+1 → 수락 → 되감기 → 드래프트)·같은 커널.
    fn decode_spec<F: FnMut(&str) -> bool>(
        &mut self,
        ids: &[u32],
        logits: Vec<f32>,
        st: &mut DecodeState,
        hi: &mut usize,
        is_cancelled: &dyn Fn() -> bool,
        on_text: &mut F,
    ) -> Result<()> {
        let mut pos = ids.len();
        let mut root = argmax_first(&logits);
        drop(logits);
        if !emit_token(&self.tokenizer, st, root, on_text)? {
            return Ok(());
        }
        let max_ctx = self.max_ctx;
        let Self { exec, drafter, tap_layers, kv_tokens, tokenizer, .. } = self;
        let dr = drafter.as_mut().ok_or_else(|| gpu("드래프터 없음"))?;
        let t = Instant::now();
        let mut drafts: [u32; G4DF_DRAFTS] = dr.round(exec, 0, 0, root, pos).map_err(gpu)?;
        st.engine_secs += t.elapsed().as_secs_f64();
        loop {
            if is_cancelled() {
                st.cancelled = true;
                return Ok(());
            }
            let m = (dr.steps() + 1).min(max_ctx.saturating_sub(pos));
            if m == 0 {
                st.ctx_full = true;
                return Ok(());
            }
            let mut window = [0u32; G4DF_BLOCK];
            window[0] = root;
            window[1..m].copy_from_slice(&drafts[..m - 1]);
            let t = Instant::now();
            let g = exec.verify_greedy(&window[..m], pos, Some(tap_layers.as_slice())).map_err(gpu)?;
            *hi = (*hi).max(pos + m);
            let k = accept_len(&window[..m], &g);
            let bonus = g[k - 1];
            exec.rewind_verified(pos + k).map_err(gpu)?;
            st.engine_secs += t.elapsed().as_secs_f64();
            st.rounds += 1;
            st.spec_rounds += 1;
            kv_tokens.extend_from_slice(&window[..k]);
            pos += k;
            root = bonus;
            let mut go = true;
            for &tok in window[1..k].iter().chain(std::iter::once(&bonus)) {
                go = emit_token(tokenizer, st, tok, on_text)?;
                if !go {
                    break;
                }
            }
            if !go || pos >= max_ctx {
                st.ctx_full |= pos >= max_ctx;
                return Ok(());
            }
            let t = Instant::now();
            drafts = dr.round(exec, k, pos - k, bonus, pos).map_err(gpu)?;
            st.engine_secs += t.elapsed().as_secs_f64();
        }
    }
}

/// 토큰 1개를 출력 필터(종료 토큰·반복 차단·UTF-8 조립)에 통과시키고 콜백한다. `false`면 생성 종료(정지·한도·취소).
fn emit_token<F: FnMut(&str) -> bool>(
    tokenizer: &Gemma4Tokenizer,
    st: &mut DecodeState,
    token: u32,
    on_text: &mut F,
) -> Result<bool> {
    if st.decode_toks >= st.max_new {
        return Ok(false);
    }
    // 특수 태그(`<|channel>`·`<|tool_call>` 등)는 원문으로 남겨 서버 파서가 채널을 나눈다.
    let bytes = if st.filter.is_stop_token(token) { None } else { tokenizer.token_bytes(token, false)? };
    match st.filter.push_token(token, bytes.as_deref()) {
        crate::TokenFlow::Continue(piece) => {
            st.decode_toks += 1;
            if !piece.is_empty() {
                st.output.push_str(&piece);
                if !on_text(&piece) {
                    st.cancelled = true;
                    return Ok(false);
                }
            }
            Ok(st.decode_toks < st.max_new)
        }
        crate::TokenFlow::Stop { emitted, reason } => {
            if !emitted.is_empty() {
                st.output.push_str(&emitted);
                if !on_text(&emitted) {
                    st.cancelled = true;
                }
            }
            if reason != crate::StopReason::StopToken {
                st.decode_toks += 1;
            }
            st.stopped = true;
            Ok(false)
        }
    }
}

/// 디코드 루프 상태.
struct DecodeState {
    filter: crate::DecodeOutputFilter,
    max_new: usize,
    output: String,
    decode_toks: usize,
    rounds: usize,
    spec_rounds: usize,
    engine_secs: f64,
    stopped: bool,
    cancelled: bool,
    ctx_full: bool,
}

impl DecodeState {
    fn new(stop_ids: Vec<u32>, max_new: usize) -> Self {
        Self {
            filter: crate::DecodeOutputFilter::new(stop_ids, Vec::new(), crate::max_repeat_token_limit()),
            max_new,
            output: String::new(),
            decode_toks: 0,
            rounds: 0,
            spec_rounds: 0,
            engine_secs: 0.0,
            stopped: false,
            cancelled: false,
            ctx_full: false,
        }
    }
}
