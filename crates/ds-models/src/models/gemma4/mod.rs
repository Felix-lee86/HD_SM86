//! Gemma 4(`google/gemma-4-*`) Phase 0-1 기반 모듈.
//!
//! - [`config`]: HF `config.json` 파서(5종 variant 단일 구조)와 캐시 예산 헬퍼
//! - [`tokenizer`]: SentencePiece형 BPE + ByteFallback + UTF-8 스트림 디코더
//! - [`chat_template`]: Google 공식 `chat_template.jinja` 문자 단위 재현
//! - [`model_cpu`]: 전체 모델 CPU 순전파 + KV 캐시/KV Sharing
//! - [`loader`]: FITQ 1.0 `.fitq` + `config.json` 로더(eager/온디맨드 지연)
//! - [`plan`]: GPU 포팅 1단계 VRAM 예산 플래너(5종 variant, 순수 함수)
//! - [`runtime_cpu`]: 채팅 템플릿→prefill/decode→스트리밍 디코드 CPU 세션 진입점
//!
//! - [`serving`]·[`output`]·[`gpu_runtime`]: HD-P4A `ds-server` 정식 서빙(프롬프트·출력 채널 파서·GPU 런타임)

pub mod chat_template;
pub mod config;
pub mod cpu_ref;
pub mod generation_policy;
pub mod gpu_runtime;
pub mod loader;
pub mod model_cpu;
pub mod output;
pub mod plan;
pub mod runtime_cpu;
pub mod serving;
pub mod tokenizer;
pub mod weights;

#[cfg(test)]
mod gpu_layout_tests;

use ds_core::{CommittedWindow, EngineError, MemoryBudget, PackHeader, Result};

use crate::contract::{ModelArch, RuntimeConfig, Sampler};

/// 서빙 엔진 등록용 가중치 표식(실제 가중치는 [`gpu_runtime::Gemma4GpuRuntime`]이 소유한다).
#[derive(Debug, Clone, Copy, Default)]
pub struct Gemma4ServeWeights;

/// 서빙 엔진 등록용 실행 계획(컨텍스트 상한만 보관).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Gemma4ServePlan {
    pub max_context: u32,
}

/// 서빙 엔진 등록용 세션 상태.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Gemma4SessionState {
    pub committed_kv_len: u32,
    pub max_context: u32,
}

/// Gemma 4 플러그인(`registry!` 등록). 실제 실행은 GPU 런타임이 맡고 CPU 시뮬레이션 경로는 없다.
#[derive(Debug, Clone, Copy, Default)]
pub struct Gemma4Serve;

/// `registry!` 매크로가 참조하는 공용 플러그인 타입 별칭.
pub type Plugin = Gemma4Serve;

impl ModelArch for Gemma4Serve {
    type Weights = Gemma4ServeWeights;
    type SessionState = Gemma4SessionState;
    type ExecutionPlan = Gemma4ServePlan;

    const ARCH_ID: &'static str = "Gemma4";

    fn plan_memory(pack: &PackHeader, _cfg: &RuntimeConfig) -> Result<MemoryBudget> {
        pack.validate()?;
        if pack.arch != Self::ARCH_ID {
            return Err(EngineError::InvalidPack(format!("팩 arch '{}' != Gemma4", pack.arch)));
        }
        Ok(MemoryBudget::default())
    }

    fn load(pack: &PackHeader, cfg: &RuntimeConfig) -> Result<(Self::Weights, Self::ExecutionPlan, Self::SessionState)> {
        pack.validate()?;
        if pack.arch != Self::ARCH_ID {
            return Err(EngineError::InvalidPack(format!("팩 arch '{}' != Gemma4", pack.arch)));
        }
        let plan = Gemma4ServePlan { max_context: cfg.max_context };
        let state = Gemma4SessionState { committed_kv_len: 0, max_context: cfg.max_context };
        Ok((Gemma4ServeWeights, plan, state))
    }

    fn forward_prefill_chunk(
        plan: &Self::ExecutionPlan,
        state: &mut Self::SessionState,
        chunk_tokens: &[u32],
        start_pos: u32,
    ) -> Result<()> {
        let end = u64::from(start_pos) + chunk_tokens.len() as u64;
        if end > u64::from(plan.max_context) {
            return Err(EngineError::InvalidConfig(format!("프리필 범위 {end} > max_context {}", plan.max_context)));
        }
        state.committed_kv_len = end as u32;
        Ok(())
    }

    fn step_decode_window(
        _plan: &Self::ExecutionPlan,
        _state: &mut Self::SessionState,
        _sampler: &mut Sampler,
    ) -> Result<CommittedWindow> {
        Err(EngineError::NotImplemented("Gemma4는 GPU 런타임 전용입니다(--require-gpu)"))
    }

    fn reset_session(state: &mut Self::SessionState) -> Result<()> {
        state.committed_kv_len = 0;
        Ok(())
    }
}
