//! Gemma-4 GPU 서빙 엔진 오케스트레이터.
//!
//! 실제 모델 실행은 [`Gemma4GpuRuntime`]이 소유하며, 본 모듈은 서버(`ds-server`)가 사용하는
//! 요청 단위 상태(최대 토큰·Reasoning·응답 형식·취소 플래그)와 통계 계약을 연결한다.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

use ds_core::{
    ChatMessage, EngineError, FitqFile, PackHeader, ReasoningEffort, ResponseFormat, Result,
    Sampler as CoreSampler, SamplerConfig, Tokenizer,
};

use crate::models::gemma4::gpu_runtime::{
    Gemma4GpuRuntime, Gemma4OpenOptions, Gemma4Request, Gemma4RuntimeInfo,
};
use crate::models::gemma4::Gemma4Serve;
use crate::contract::ModelArch;
use crate::models::ModelKind;

/// 추론 엔진 실행 백엔드.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ExecutionBackend {
    /// CPU 시뮬레이션 경로(테스트 전용 스텁).
    CpuSim,
    /// CUDA 드라이버 + `sm_86` cubin을 사용하는 Gemma-4 GPU 실행 경로.
    CudaSm86,
}

impl Default for ExecutionBackend {
    fn default() -> Self {
        Self::CpuSim
    }
}

/// 열린 FITQ 가중치 팩의 요약 메타데이터.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LoadedPackInfo {
    /// 팩 포맷 이름(`fitq`).
    pub format: &'static str,
    /// 팩 포맷 버전.
    pub format_version: u32,
    /// 팩에 포함된 텐서 수.
    pub tensor_count: usize,
    /// 팩 텐서 데이터 총 바이트 수.
    pub total_bytes: u64,
}

impl LoadedPackInfo {
    /// FITQ 1.0(`.fitq`) 파일에서 요약 메타데이터를 추출한다.
    pub fn from_fitq(file: &FitqFile) -> Self {
        Self {
            format: "fitq",
            format_version: u32::try_from(file.header().version).unwrap_or(u32::MAX),
            tensor_count: file.tensor_count(),
            total_bytes: file.file_len(),
        }
    }

    /// FITQ 2.0(`fitq_manifest.json` + sharded safetensors) 팩에서 요약 메타데이터를 추출한다.
    pub fn from_fitq2(pack: &ds_core::fitq2_pack::Fitq2Pack) -> Self {
        let total_bytes: u64 = pack.manifest().shards.iter().map(|s| s.bytes).sum();
        Self {
            format: "fitq2",
            format_version: ds_core::fitq2_pack::CONTAINER_VERSION,
            tensor_count: pack.manifest().tensors.len(),
            total_bytes,
        }
    }
}

/// 완료 요청 1건의 실행 통계.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct CompletionStats {
    /// 실제로 프리필 계산한 토큰 수(캐시 복원 토큰 제외).
    pub prefill_toks: usize,
    /// 디코드 루프에서 확정·방출한 토큰 수(스톱 토큰 제외).
    pub decode_toks: usize,
    /// 종료 토큰보다 먼저 생성 또는 문맥 한도에 도달했는지 여부.
    pub reached_length: bool,
    /// Prefix 캐시에서 재사용한 토큰 수.
    pub cached_toks: usize,
    /// 프리필 처리량(tokens/s). 계산 토큰이 없으면 0.
    pub prefill_tps: f64,
    /// 디코드 처리량(tokens/s). 방출 토큰이 없으면 0.
    pub decode_tps: f64,
    /// 이번 요청에서 CUDA Graph 재생으로 실행한 M=1 스텝 수.
    pub cuda_graph_hits: u64,
    /// 이번 요청에서 새로 캡처한 CUDA Graph 수.
    pub cuda_graph_captures: u64,
    /// 디코드 라운드 수.
    pub decode_rounds: usize,
    /// 그중 투기적 디코드(드래프트+검증) 라운드 수.
    pub spec_rounds: usize,
    /// 엔진 내부 라운드 평균 시간(ms).
    pub engine_round_ms: f64,
    /// 디코드 루프 라운드 평균 시간(ms, 출력 필터·콜백·호스트 처리 포함).
    pub http_round_ms: f64,
    /// 스트리밍 디코더가 완성한 최종 출력 문자열.
    pub output: String,
}

/// Gemma-4 서빙 요청 오케스트레이터.
pub struct InferenceEngine {
    kind: ModelKind,
    backend: ExecutionBackend,
    pack_info: Option<LoadedPackInfo>,
    gemma4_gpu: Option<Box<Gemma4GpuRuntime>>,
    response_format: Option<ResponseFormat>,
    cancel_flag: Option<Arc<AtomicBool>>,
    gpu_init_error: Option<String>,
    reasoning_effort: ReasoningEffort,
    sampler: CoreSampler,
    max_new_tokens: usize,
    #[cfg(feature = "test-support")]
    test_prompt_key: Option<String>,
}

impl InferenceEngine {
    /// 모델 팩과 토크나이저로 엔진을 로드한다(Gemma-4 GPU 런타임은 [`Self::load_gemma4_weights`]로 적재).
    pub fn load(
        kind: ModelKind,
        pack: &PackHeader,
        cfg: crate::contract::RuntimeConfig,
        _tokenizer: Tokenizer,
    ) -> Result<Self> {
        let _ = <Gemma4Serve as ModelArch>::load(pack, &cfg)?;
        Ok(Self {
            kind,
            backend: ExecutionBackend::CpuSim,
            pack_info: None,
            gemma4_gpu: None,
            response_format: None,
            cancel_flag: None,
            gpu_init_error: None,
            reasoning_effort: ReasoningEffort::None,
            sampler: CoreSampler::new(SamplerConfig::default()),
            max_new_tokens: 16,
            #[cfg(feature = "test-support")]
            test_prompt_key: None,
        })
    }

    /// 테스트 전용 합성 엔진(GPU·가중치 없이 고정 토큰 `"x"`를 생성). 프로덕션 빌드에는 포함되지 않는다.
    #[cfg(feature = "test-support")]
    pub fn new_test_stub(max_context: u32) -> Self {
        let mut engine = Self::load(
            ModelKind::Gemma4,
            &PackHeader {
                magic: *b"BASALTMF",
                format_version: 1,
                arch: "Gemma4".to_string(),
                sha256: [0xAB; 32],
            },
            crate::contract::RuntimeConfig {
                max_context,
                kv_resident: 64,
            },
            Tokenizer::from_json_str(
                r#"{"model":{"type":"BPE","vocab":{"x":0},"merges":[]}}"#,
            )
            .expect("테스트 토크나이저"),
        )
        .expect("테스트 엔진");
        engine.max_new_tokens = 4;
        engine
    }

    /// 로드된 모델 종류.
    pub fn kind(&self) -> ModelKind {
        self.kind
    }

    /// 열린 가중치 팩의 요약 메타데이터를 보관한다.
    pub fn with_pack_info(mut self, info: LoadedPackInfo) -> Self {
        self.pack_info = Some(info);
        self
    }

    /// GPU 초기화 또는 가중치 적재 실패 원문(정상이면 `None`).
    pub fn gpu_init_error(&self) -> Option<&str> {
        self.gpu_init_error.as_deref()
    }

    /// 가중치 적재 등 GPU 단계 실패 원문을 기록한다(서버 `/health`의 `gpu_error`용).
    pub fn record_gpu_error(&mut self, err: impl Into<String>) {
        self.gpu_init_error = Some(err.into());
    }

    /// 현재 확정된 실행 백엔드.
    pub fn backend(&self) -> ExecutionBackend {
        self.backend
    }

    /// 요청당 최대 신규 디코드 토큰 수를 설정한다.
    pub fn with_max_new_tokens(mut self, max_new_tokens: usize) -> Self {
        self.max_new_tokens = max_new_tokens;
        self
    }

    /// 현재 기본 최대 신규 토큰 수.
    pub fn max_new_tokens(&self) -> usize {
        self.max_new_tokens
    }

    /// 요청별 최대 신규 토큰 수를 덮어쓴다.
    pub fn set_max_new_tokens(&mut self, max_new_tokens: usize) {
        self.max_new_tokens = max_new_tokens;
    }

    /// 현재 Reasoning 수준을 반환한다.
    pub fn reasoning_effort(&self) -> ReasoningEffort {
        self.reasoning_effort
    }

    /// 다음 요청의 Reasoning 수준을 설정한다.
    pub fn set_reasoning_effort(&mut self, effort: ReasoningEffort) {
        self.reasoning_effort = effort;
    }

    /// Gemma-4 모델(`model.fitq` 파일/폴더 또는 `fitq_manifest.json` 폴더)과 드래프터를 GPU에 적재한다.
    pub fn load_gemma4_weights(
        &mut self,
        model_path: &std::path::Path,
        opts: &Gemma4OpenOptions,
    ) -> Result<()> {
        if self.kind != ModelKind::Gemma4 {
            return Err(EngineError::InvalidConfig(
                "Gemma4 GPU 적재는 Gemma4 모델 전용입니다".into(),
            ));
        }
        let gpu = Gemma4GpuRuntime::open(model_path, opts).map_err(EngineError::Gpu)?;
        self.backend = ExecutionBackend::CudaSm86;
        self.gpu_init_error = None;
        self.gemma4_gpu = Some(Box::new(gpu));
        Ok(())
    }

    /// Gemma-4 GPU 런타임 정적 정보(`/health`용, 미적재면 `None`).
    pub fn gemma4_runtime_info(&self) -> Option<Gemma4RuntimeInfo> {
        self.gemma4_gpu.as_deref().map(Gemma4GpuRuntime::info)
    }

    /// Gemma-4 프롬프트 토큰 수(서버 프롬프트 가드용, 미적재면 `None`).
    pub fn gemma4_prompt_tokens(
        &self,
        messages: &[ChatMessage],
        effort: ReasoningEffort,
    ) -> Option<Result<usize>> {
        self.gemma4_gpu
            .as_deref()
            .map(|g| g.encode_prompt(messages, effort).map(|ids| ids.len()))
    }

    /// Gemma-4 토크나이저·템플릿(서버가 엔진 잠금 없이 프롬프트 길이를 셀 때 공유).
    pub fn gemma4_prompt_encoder(
        &self,
    ) -> Option<(
        Arc<crate::models::gemma4::tokenizer::Gemma4Tokenizer>,
        crate::models::gemma4::chat_template::Gemma4ChatTemplate,
    )> {
        self.gemma4_gpu
            .as_deref()
            .map(|g| (g.tokenizer(), g.template()))
    }

    /// 다음 요청의 `response_format` 제약을 설정한다(서버가 요청 종료 시 `None`으로 되돌린다).
    pub fn set_response_format(&mut self, fmt: Option<ResponseFormat>) {
        self.response_format = fmt;
    }

    /// 다음 요청의 취소 플래그를 설정한다.
    pub fn set_cancel_flag(&mut self, flag: Option<Arc<AtomicBool>>) {
        self.cancel_flag = flag;
    }

    fn is_cancelled(&self) -> bool {
        self.cancel_flag
            .as_ref()
            .is_some_and(|f| f.load(Ordering::Relaxed))
    }

    /// 비전 입력 활성 시 이미지 최대 soft 토큰 예산(미로드·vision.safetensors 없으면 `None`).
    pub fn vision_max_tokens(&self) -> Option<usize> {
        self.gemma4_gpu
            .as_deref()
            .and_then(Gemma4GpuRuntime::vision_max_tokens)
    }

    /// 요청 하나가 쓸 수 있는 적재 후 컨텍스트(`/health`·프롬프트 가드 단일 진실원천). 미적재면 `None`.
    pub fn serving_context_cap(&self) -> Option<usize> {
        self.gemma4_gpu
            .as_deref()
            .map(Gemma4GpuRuntime::max_ctx)
            .filter(|&cap| cap > 0)
    }

    /// CUDA cuBLAS 가용 여부.
    pub fn cublas_available(&self) -> bool {
        self.gemma4_gpu
            .as_deref()
            .is_some_and(|rt| rt.info().cublas)
    }

    /// 드래프터 SVD 헤드 적재 여부.
    pub fn draft_svd_loaded(&self) -> bool {
        self.gemma4_gpu
            .as_deref()
            .is_some_and(|rt| rt.info().draft_svd)
    }

    /// 투기적 디코드 활성 여부.
    pub fn spec_decode_active(&self) -> bool {
        self.gemma4_gpu
            .as_deref()
            .is_some_and(|rt| rt.info().spec_decode)
    }

    /// Prefix 캐시 활성 여부.
    pub fn prefix_cache_active(&self) -> bool {
        self.gemma4_gpu.is_some()
    }

    /// KV 캐시 정밀도 라벨(`/health`용).
    pub fn kv_dtype_label(&self) -> &'static str {
        "int8"
    }

    /// VRAM 가중치가 실제로 적재되었는지 여부.
    pub fn weights_loaded(&self) -> bool {
        self.gemma4_gpu.is_some()
    }

    /// 실제 업로드된 Gemma-4 가중치 VRAM 바이트 수(미적재 시 0).
    pub fn vram_weights_bytes(&self) -> u64 {
        self.gemma4_gpu
            .as_deref()
            .map_or(0, |rt| rt.info().weights_bytes)
    }

    /// 로드된 가중치 팩 요약 메타데이터(팩을 열지 않았으면 `None`).
    pub fn pack_info(&self) -> Option<&LoadedPackInfo> {
        self.pack_info.as_ref()
    }

    /// 현재 샘플러 상태.
    pub fn sampler(&self) -> &CoreSampler {
        &self.sampler
    }

    /// 완료 요청을 실행한다.
    pub fn run_completion(
        &mut self,
        messages: &[ChatMessage],
        sampler_cfg: SamplerConfig,
    ) -> Result<CompletionStats> {
        self.run_completion_with_callback(messages, sampler_cfg, |_| true)
    }

    /// 스트리밍 콜백을 받아 완료 요청을 실행한다.
    pub fn run_completion_with_callback<F>(
        &mut self,
        messages: &[ChatMessage],
        sampler_cfg: SamplerConfig,
        on_text: F,
    ) -> Result<CompletionStats>
    where
        F: FnMut(&str) -> bool,
    {
        #[cfg(feature = "test-support")]
        if self.gemma4_gpu.is_none() {
            return self.run_test_stub_completion(messages, sampler_cfg, on_text);
        }
        self.run_gemma4_gpu_completion(messages, sampler_cfg, on_text)
    }

    /// `run_completion_with_callback` 별칭(스트리밍 강조).
    pub fn run_completion_streaming<F>(
        &mut self,
        messages: &[ChatMessage],
        sampler_cfg: SamplerConfig,
        on_text: F,
    ) -> Result<CompletionStats>
    where
        F: FnMut(&str) -> bool,
    {
        self.run_completion_with_callback(messages, sampler_cfg, on_text)
    }

    fn run_gemma4_gpu_completion<F>(
        &mut self,
        messages: &[ChatMessage],
        sampler_cfg: SamplerConfig,
        on_text: F,
    ) -> Result<CompletionStats>
    where
        F: FnMut(&str) -> bool,
    {
        if self.is_cancelled() {
            return Err(EngineError::Cancelled);
        }
        // 요청 메시지에 직접 담긴 response_format도 같은 400 계약으로 검증한다.
        let response_format = match self.response_format.clone() {
            Some(f) => Some(f),
            None => messages
                .first()
                .and_then(|m| m.response_format.as_ref())
                .map(|v| ds_core::parse_response_format(Some(v)))
                .transpose()
                .map_err(EngineError::InvalidConfig)?
                .flatten(),
        };
        let req = Gemma4Request {
            messages,
            sampler: sampler_cfg,
            max_new_tokens: self.max_new_tokens,
            reasoning: self.reasoning_effort,
            response_format,
            cancel: self.cancel_flag.clone(),
        };
        let gpu = self.gemma4_gpu.as_deref_mut().ok_or_else(|| {
            EngineError::Gpu("Gemma4는 GPU 런타임 전용입니다(가중치 미적재)".into())
        })?;
        self.sampler = CoreSampler::new(sampler_cfg);
        gpu.run_completion(req, on_text)
    }

    #[cfg(feature = "test-support")]
    fn run_test_stub_completion<F>(
        &mut self,
        messages: &[ChatMessage],
        sampler_cfg: SamplerConfig,
        mut on_text: F,
    ) -> Result<CompletionStats>
    where
        F: FnMut(&str) -> bool,
    {
        if self.is_cancelled() {
            return Err(EngineError::Cancelled);
        }
        self.sampler = CoreSampler::new(sampler_cfg);
        let key = messages
            .iter()
            .map(|m| m.content.as_str())
            .collect::<Vec<_>>()
            .join("\u{1e}");
        let cached_toks = usize::from(
            self.test_prompt_key.as_deref() == Some(key.as_str()) && !sampler_cfg.is_greedy(),
        );
        self.test_prompt_key = Some(key.clone());
        let prefill_toks = key.chars().count().max(1);
        let mut output = String::new();
        let mut decode_toks = 0usize;
        let mut stopped = false;
        let mut cancelled = false;
        let t0 = std::time::Instant::now();
        for _ in 0..self.max_new_tokens {
            if self.is_cancelled() {
                cancelled = true;
                break;
            }
            output.push('x');
            decode_toks += 1;
            if !on_text("x") {
                stopped = true;
                break;
            }
        }
        let secs = t0.elapsed().as_secs_f64().max(1e-9);
        Ok(CompletionStats {
            prefill_toks,
            decode_toks,
            reached_length: !stopped && !cancelled && decode_toks >= self.max_new_tokens,
            cached_toks,
            prefill_tps: prefill_toks as f64 / secs,
            decode_tps: decode_toks as f64 / secs,
            cuda_graph_hits: 0,
            cuda_graph_captures: 0,
            decode_rounds: decode_toks,
            spec_rounds: 0,
            engine_round_ms: secs * 1e3 / decode_toks.max(1) as f64,
            http_round_ms: secs * 1e3 / decode_toks.max(1) as f64,
            output,
        })
    }
}
