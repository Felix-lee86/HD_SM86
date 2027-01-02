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

use ds_core::vision_cache::{
    clamp_lcp_for_images, image_embed_key, ImageEmbedCache, ImageEmbedding, ImageSpanKey,
    VISION_MODEL_GEMMA4,
};
use ds_core::{
    EngineError, JsonLogitMasker, MaskActivation, ReasoningEffort, ResponseFormat, Result,
    SamplerConfig, VocabByteIndex,
};
use ds_cuda::cublas_bf16::CublasBf16;
use ds_cuda::driver::CUcontext;
use ds_cuda::gemma4_dflash::{accept_len, drafter_env_disabled, resolve_drafter_dir, select_suppressed_greedy, G4DF_BLOCK, G4DF_DRAFTS};
use ds_cuda::gemma4_eagle3::Gemma4Draft;
use ds_cuda::gemma4_gpu_exec::{exec_vram_estimate, Gemma4GpuExec, ImageEmbedSpan};
use ds_cuda::gemma4_vision::Gemma4VisionEncoder;
use ds_cuda::gemma4_weights::Gemma4GpuWeights;
use ds_cuda::CudaDriver;
use vision_isp::gemma4_snap_soft_tokens;

use super::chat_template::Gemma4ChatTemplate;
use super::config::Gemma4Config;
use super::generation_policy::load_suppressed_tokens;
use super::serving::{
    explicit_ctx_request, greedy_cutoff_exceeded, pick_auto_ctx, render_gemma4_prompt,
    reusable_prefix_len, select_host_token, GEMMA4_MAX_AUTO_CTX,
};
use super::tokenizer::{
    Gemma4Tokenizer, GEMMA4_BOI_ID, GEMMA4_EOI_ID, GEMMA4_IMAGE_ID,
};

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
    /// 장부 토큰 열 안 이미지 스팬 키(이미지 A→B→A 오염 방지).
    kv_image_spans: Vec<ImageSpanKey>,
    /// 마지막 콜드 프리필 이후 실제로 기록한 최대 위치 + 1(검증 선기록 포함, SWA 링 덮어쓰기 판정).
    hi_water: usize,
    /// Zero-VRAM ViT 인코더(vision.safetensors 존재 시 활성).
    vision: Option<Gemma4VisionEncoder>,
    vision_max_tokens: Option<usize>,
    cublas_bf16: Option<CublasBf16>,
    /// 이미지 임베딩 Host RAM LRU 캐시(DS_VISION_CACHE_MB, 0=비활성).
    image_embed_cache: ImageEmbedCache,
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
        let suppressed_tokens = load_suppressed_tokens(&dir, cfg.vocab_size)?;
        let tokenizer = Gemma4Tokenizer::from_file(dir.join("tokenizer.json")).map_err(|e| e.to_string())?;
        let fitq_version = if dir.join("fitq_manifest.json").is_file() { 2 } else { 1 };
        let vision = Gemma4VisionEncoder::load(&dir)
            .map_err(|e| format!("Gemma-4 비전 인코더 적재 실패: {e}"))?;
        let vision_max_tokens = vision.as_ref().map(|_| {
            let raw = std::env::var("DS_VISION_MAX_TOKENS")
                .ok()
                .and_then(|v| v.trim().parse::<usize>().ok())
                .unwrap_or(1120);
            gemma4_snap_soft_tokens(raw)
        });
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
        let mut exec = Gemma4GpuExec::new_with_min_rows(
            drv,
            gcfg,
            weights,
            eps,
            softcap,
            vision_max_tokens.unwrap_or(0),
        )?;
        exec.set_suppressed_tokens(suppressed_tokens)?;
        let cublas_bf16 = if vision.is_some() {
            Some(CublasBf16::load().map_err(|e| format!("비전 cuBLAS 로드 실패: {e}"))?)
        } else {
            None
        };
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
            kv_image_spans: Vec::new(),
            hi_water: 0,
            vision,
            vision_max_tokens,
            cublas_bf16,
            image_embed_cache: ImageEmbedCache::from_env(),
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

    /// 비전 활성 시 이미지 최대 soft 토큰 예산(공식 티어 스냅, 1120 초과 금지).
    pub fn vision_max_tokens(&self) -> Option<usize> {
        self.vision_max_tokens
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
        let base_ids = self.encode_prompt(req.messages, req.reasoning)?;
        let message_images: Vec<&ds_core::ChatImage> =
            req.messages.iter().flat_map(|m| m.images.iter()).collect();
        let hidden = self.cfg.hidden_size;
        let has_images = !message_images.is_empty();
        let (ids, cur_spans, span_embs) = if !has_images {
            (base_ids, Vec::new(), Vec::new())
        } else {
            let (vision_opt, cublas_opt, drv, cache) =
                (&self.vision, &self.cublas_bf16, self.drv, &mut self.image_embed_cache);
            let vision_ref = vision_opt.as_ref().ok_or_else(|| {
                EngineError::InvalidConfig("이미지 입력은 비전 인코더(vision.safetensors)가 필요합니다".into())
            })?;
            let cublas = cublas_opt.as_ref().ok_or_else(|| {
                EngineError::InvalidConfig("비전 cuBLAS 핸들이 없습니다".into())
            })?;
            let mut embeddings: Vec<(usize, Arc<ImageEmbedding>)> = Vec::with_capacity(message_images.len());
            let mut keys: Vec<[u8; 32]> = Vec::with_capacity(message_images.len());
            let mut vit_ms = 0.0f64;
            let mut cache_hits = 0usize;
            for img in &message_images {
                if img.width == 0
                    || img.height == 0
                    || img.width % 48 != 0
                    || img.height % 48 != 0
                    || img.rgb.len() != img.width * img.height * 3
                {
                    return Err(EngineError::InvalidConfig(format!(
                        "이미지 크기/채널 불일치: {}x{} (48 배수 필요)",
                        img.width, img.height
                    )));
                }
                let n_soft = (img.width / 48) * (img.height / 48);
                let key = image_embed_key(VISION_MODEL_GEMMA4, img.width, img.height, &img.rgb);
                if let Some(hit) = cache.get(&key) {
                    if hit.data.len() != n_soft * hidden {
                        return Err(EngineError::Gpu(format!(
                            "이미지 캐시 형상 불일치: {} != {}x{}",
                            hit.data.len(), n_soft, hidden
                        )));
                    }
                    cache_hits += 1;
                    embeddings.push((n_soft, hit));
                    keys.push(key);
                    continue;
                }
                let rgb_f: Vec<f32> = img.rgb.iter().map(|&v| v as f32).collect();
                let t = Instant::now();
                let out = vision_ref
                    .encode_rgb_f32(drv, cublas, img.width, img.height, &rgb_f)
                    .map_err(|e| EngineError::Gpu(format!("Gemma-4 ViT 인코딩 실패: {e}")))?;
                vit_ms += t.elapsed().as_secs_f64() * 1e3;
                if out.n_soft != n_soft
                    || out.text_hidden != hidden
                    || out.embed_vision_out.len() != n_soft * hidden
                {
                    return Err(EngineError::Gpu(format!(
                        "Gemma-4 ViT 출력 형상 불일치: n_soft={} text_hidden={} (기대 {}x{})",
                        out.n_soft, out.text_hidden, n_soft, hidden
                    )));
                }
                let arc = Arc::new(ImageEmbedding::new(out.embed_vision_out));
                cache.put(key, arc.clone());
                embeddings.push((n_soft, arc));
                keys.push(key);
            }
            let soft_total: usize = embeddings.iter().map(|(n, _)| *n).sum();
            eprintln!(
                "[gemma4-vision] imgs={} soft_toks={} vit_ms={:.1} cache_hits={}/{}",
                message_images.len(),
                soft_total,
                vit_ms,
                cache_hits,
                message_images.len()
            );
            let mut ids = Vec::with_capacity(base_ids.len() + soft_total + 2 * embeddings.len());
            let mut spans = Vec::with_capacity(embeddings.len());
            let mut span_embs = Vec::with_capacity(embeddings.len());
            let mut idx = 0usize;
            for &tok in &base_ids {
                if tok == GEMMA4_IMAGE_ID {
                    let (n, arc) = embeddings.get(idx).ok_or_else(|| {
                        EngineError::InvalidConfig("프롬프트의 이미지 자리 수가 이미지 수를 초과합니다".into())
                    })?;
                    ids.push(GEMMA4_BOI_ID);
                    let start_pos = ids.len();
                    ids.extend(std::iter::repeat(GEMMA4_IMAGE_ID).take(*n));
                    ids.push(GEMMA4_EOI_ID);
                    let span = ImageSpanKey { start: start_pos, len: *n, key: keys[idx] };
                    spans.push(span);
                    span_embs.push((span, arc.clone()));
                    idx += 1;
                } else {
                    ids.push(tok);
                }
            }
            if idx != embeddings.len() {
                return Err(EngineError::InvalidConfig(format!(
                    "프롬프트 내 이미지 자리 수({idx}) != 이미지 수({})",
                    embeddings.len()
                )));
            }
            (ids, spans, span_embs)
        };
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

        // ── 프리필(멀티턴 Prefix 재사용 + 이미지 키 경계 바인딩) ──
        // 물리 SWA 링은 `window + ring_extra(rows)`행이므로 실행기 SSOT 여유(`swa_ring_slack`)
        // 안에서만 prefix를 재사용한다(과거 decode가 창을 덮었으면 lcp=0으로 안전하게 콜드 프리필).
        let ring_slack = self.exec.swa_ring_slack();
        let raw_lcp = reusable_prefix_len(&self.kv_tokens, self.hi_water, &ids, ring_slack);
        let lcp = clamp_lcp_for_images(raw_lcp, &self.kv_image_spans, &cur_spans);
        if has_images && lcp > 0 {
            eprintln!("[gemma4-vision] Prefix KV 히트 {}/{}", lcp, ids.len());
        }
        if lcp == 0 {
            self.kv_tokens.clear();
            self.kv_image_spans.clear();
        } else {
            self.kv_tokens.truncate(lcp);
            self.kv_image_spans
                .retain(|s| s.start.saturating_add(s.len) <= lcp);
        }
        let mut embed_spans: Vec<ImageEmbedSpan<'_>> = Vec::with_capacity(span_embs.len());
        for (span, arc) in &span_embs {
            let end = span.start.saturating_add(span.len);
            if end <= lcp {
                continue;
            }
            if span.start < lcp {
                return Err(EngineError::InvalidConfig(
                    "이미지 스팬이 Prefix 경계와 교차합니다".into(),
                ));
            }
            if arc.data.len() < span.len * hidden {
                return Err(EngineError::Gpu("이미지 임베딩 데이터 길이 부족".into()));
            }
            embed_spans.push(ImageEmbedSpan {
                start: span.start - lcp,
                len: span.len,
                data: &arc.data[..span.len * hidden],
            });
        }
        let floor = if lcp == 0 { 0 } else { self.hi_water };
        // 진행 중에는 독을 걸어 두고(패닉 시 다음 요청 재사용 금지), 끝나면 실제 기록 최대 위치로 되돌린다.
        self.hi_water = HI_WATER_POISON;
        let mut hi = floor;
        let t_pf = Instant::now();
        // 이미지 요청은 마지막 프롬프트 토큰의 로짓을 항상 1행 디코드 커널로 계산한다.
        // 콜드 프리필(청크 GEMM/IMMA)과 Prefix KV 재사용(1행)이 서로 다른 커널로 마지막 토큰을
        // 계산하면 1 ULP 차이로 greedy 경계가 갈라진다(#813). 마지막 토큰을 양쪽 모두
        // `forward_token`으로 통일하면 캐시 히트(1토큰 재계산)와 100% 비트 동일해진다.
        let split_last = should_split_image_last_token(has_images, ids.len(), &cur_spans);
        let prefill_end = if split_last { ids.len() - 1 } else { ids.len() };
        let prefill_slice = if lcp < prefill_end { &ids[lcp..prefill_end] } else { &ids[0..0] };
        // 타깃은 공통 접두를 재사용하되 두 드래프터 모두 이번 요청의 탭 구간만 읽는다.
        let tap_from = ids.len().saturating_sub(self.tap_rows).max(lcp).min(prefill_end);
        let pf = {
            let Self { exec, drafter, tap_layers, .. } = self;
            match (use_spec, drafter.as_mut()) {
                (true, Some(dr)) => {
                    dr.reset();
                    let r = if prefill_slice.is_empty() {
                        Ok((Some(Vec::new()), prefill_end))
                    } else if has_images {
                        exec.prefill_mm_cancellable(
                            prefill_slice,
                            lcp,
                            &embed_spans,
                            Some((tap_layers.as_slice(), tap_from)),
                            &is_cancelled,
                            |e, rows, pos0| dr.ctx_from_taps(e, rows, pos0, &ids),
                        )
                    } else {
                        exec.prefill_cancellable(
                            prefill_slice,
                            lcp,
                            Some((tap_layers.as_slice(), tap_from)),
                            &is_cancelled,
                            |e, rows, pos0| dr.ctx_from_taps(e, rows, pos0, &ids),
                        )
                    };
                    dr.set_ctx_start(tap_from);
                    r
                }
                _ => {
                    if prefill_slice.is_empty() {
                        Ok((Some(Vec::new()), prefill_end))
                    } else if has_images {
                        exec.prefill_mm_cancellable(
                            prefill_slice,
                            lcp,
                            &embed_spans,
                            None,
                            &is_cancelled,
                            |_, _, _| Ok(()),
                        )
                    } else {
                        exec.prefill_cancellable(prefill_slice, lcp, None, &is_cancelled, |_, _, _| Ok(()))
                    }
                }
            }
        };
        let logits = match pf {
            Ok((Some(l), _)) => l,
            Ok((None, done)) => {
                let done = done.clamp(lcp, prefill_end);
                self.kv_tokens.extend_from_slice(&ids[lcp..done]);
                if has_images {
                    for s in &cur_spans {
                        if s.start >= lcp && s.start.saturating_add(s.len) <= done {
                            self.kv_image_spans.push(*s);
                        }
                    }
                }
                self.hi_water = hi.max(done);
                return Err(EngineError::Cancelled);
            }
            Err(e) => {
                self.kv_tokens.clear();
                self.kv_image_spans.clear();
                self.hi_water = 0;
                return Err(gpu(format!("Gemma-4 프리필 실패: {e}")));
            }
        };
        let logits = if split_last {
            if is_cancelled() {
                self.kv_tokens.extend_from_slice(&ids[lcp..prefill_end]);
                if has_images {
                    for s in &cur_spans {
                        if s.start >= lcp && s.start.saturating_add(s.len) <= prefill_end {
                            self.kv_image_spans.push(*s);
                        }
                    }
                }
                self.hi_water = hi.max(prefill_end);
                return Err(EngineError::Cancelled);
            }
            let last_pos = ids.len() - 1;
            let last_logits = match self.exec.forward_token(ids[last_pos], last_pos, true) {
                Ok(Some(l)) => l,
                Ok(None) => {
                    self.kv_tokens.clear();
                    self.kv_image_spans.clear();
                    self.hi_water = 0;
                    return Err(gpu("Gemma-4 마지막 토큰 로짓 누락"));
                }
                Err(e) => {
                    self.kv_tokens.clear();
                    self.kv_image_spans.clear();
                    self.hi_water = 0;
                    return Err(gpu(format!("Gemma-4 마지막 토큰 디코드 실패: {e}")));
                }
            };
            // MTP 드래프터는 마지막 프롬프트 토큰의 마지막 층 잔차를 탭 버퍼 0행에서 읽는다.
            if self.tap_rows == 1 && self.tap_layers.len() == 1 {
                if let Err(e) = self.exec.store_last_hidden_to_taps() {
                    self.kv_tokens.clear();
                    self.kv_image_spans.clear();
                    self.hi_water = 0;
                    return Err(gpu(format!("Gemma-4 MTP 탭 저장 실패: {e}")));
                }
            }
            last_logits
        } else {
            logits
        };
        self.kv_tokens.extend_from_slice(&ids[lcp..]);
        if has_images {
            self.kv_image_spans = cur_spans.clone();
        }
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
            self.kv_image_spans.clear();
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
            let mut tok = select_suppressed_greedy(&mut logits, self.exec.suppressed_tokens()).map_err(gpu)?;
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
            let tok = select_host_token(&mut logits, self.exec.suppressed_tokens(), cfg, sampled, pos)
                .map_err(gpu)?;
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
        mut logits: Vec<f32>,
        st: &mut DecodeState,
        hi: &mut usize,
        is_cancelled: &dyn Fn() -> bool,
        on_text: &mut F,
    ) -> Result<()> {
        let mut pos = ids.len();
        let mut root = select_suppressed_greedy(&mut logits, self.exec.suppressed_tokens()).map_err(gpu)?;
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

/// 이미지 스팬을 자르지 않으면서 마지막 토큰만 별도 디코드 경로로 계산할 수 있는지.
fn should_split_image_last_token(has_images: bool, total: usize, spans: &[ImageSpanKey]) -> bool {
    has_images
        && total >= 2
        && spans
            .iter()
            .all(|s| s.start.saturating_add(s.len) <= total - 1)
}

#[cfg(test)]
mod mm_cache_tests {
    use super::should_split_image_last_token;
    use ds_core::vision_cache::{
        clamp_lcp_for_images, image_embed_key, ImageSpanKey, VISION_MODEL_GEMMA4,
    };

    #[test]
    fn clamp_lcp_images_a_b_a_no_contamination() {
        let a = image_embed_key(VISION_MODEL_GEMMA4, 48, 48, &[1, 2, 3]);
        let b = image_embed_key(VISION_MODEL_GEMMA4, 48, 48, &[9, 9, 9]);
        let spans_a = vec![ImageSpanKey { start: 12, len: 70, key: a }];
        let spans_b = vec![ImageSpanKey { start: 12, len: 70, key: b }];
        // A→B→A: 직전 B와 현재 A가 다르면 이미지 시작 전까지만 재사용한다.
        assert_eq!(clamp_lcp_for_images(200, &spans_b, &spans_a), 12);
        // 같은 이미지 A는 재사용 가능하되 이미지 그룹 내부를 가르지 않는다.
        assert_eq!(clamp_lcp_for_images(200, &spans_a, &spans_a), 200);
        assert_eq!(clamp_lcp_for_images(40, &spans_a, &spans_a), 12);
    }

    #[test]
    fn clamp_lcp_images_partial_prefix_a_to_ab() {
        let a = image_embed_key(VISION_MODEL_GEMMA4, 96, 48, &[4, 5, 6]);
        let b = image_embed_key(VISION_MODEL_GEMMA4, 48, 48, &[7, 8, 9]);
        let stored = vec![ImageSpanKey { start: 16, len: 140, key: a }];
        let current = vec![
            ImageSpanKey { start: 16, len: 140, key: a },
            ImageSpanKey { start: 300, len: 70, key: b },
        ];
        // [A]→[A,B]: B 이전까지는 부분 프리픽스 재사용, B가 장부에 없으면 B 시작에서 절단.
        assert_eq!(clamp_lcp_for_images(250, &stored, &current), 250);
        assert_eq!(clamp_lcp_for_images(400, &stored, &current), 300);
    }

    #[test]
    fn vision_last_token_split_keeps_image_spans_intact() {
        let key = image_embed_key(VISION_MODEL_GEMMA4, 48, 48, &[1, 2, 3]);
        // 이미지 스팬이 마지막 토큰 전에 끝나면(예: eoi+템플릿 꼬리) 마지막 토큰만 분리 계산.
        let spans = vec![ImageSpanKey { start: 12, len: 70, key }];
        assert!(should_split_image_last_token(true, 100, &spans));
        // 마지막 토큰이 이미지 스팬에 속하거나 스팬을 가르면 분리하지 않는다.
        assert!(!should_split_image_last_token(true, 82, &spans));
        assert!(!should_split_image_last_token(true, 1, &spans));
        assert!(!should_split_image_last_token(false, 100, &[]));
    }
}
