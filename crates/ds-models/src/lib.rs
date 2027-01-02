//! 모델 플러그인 계약(`ModelArch`) 및 `registry!` 정적 enum 디스패치.
//!
//! Gemma-4 단일 모델 플러그인과 GPU 서빙 엔진 표면을 제공한다.

pub mod contract;
pub mod engine;
pub mod guards;
pub mod models;
pub mod vision_input;

pub use engine::{
    CompletionStats, ExecutionBackend, InferenceEngine, LoadedPackInfo,
};
pub use guards::{
    first_non_finite_logit, max_repeat_token_limit, parse_max_repeat_token,
    reject_non_finite_logits, DecodeOutputFilter, RepeatTokenGuard, ScopeDropGuard,
    StopReason, StopSequenceFilter, TokenFlow, DEFAULT_MAX_REPEAT_TOKEN,
};
