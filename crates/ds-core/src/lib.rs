//! 공통 타입·에러·팩 메타·프롬프트 토크나이저·샘플러·JSON 문법 제약.

pub mod arena;
pub mod chat_template;
pub mod config;
pub mod error;
pub mod fitq2_pack;
pub mod fitq_pack;
pub mod json_grammar;
pub mod meta;
pub mod paths;
pub mod sampler;
pub mod specmem;
pub mod tokenizer;
pub mod types;
pub mod vision_cache;

pub use arena::GenerationArena;
pub use config::{EngineConfig, DEFAULT_VRAM_LIMIT_MIB, MAX_VRAM_LIMIT_MIB};
pub use fitq_pack::{
    verify_drafter_pairing, FitqCodeType, FitqDrafter, FitqDrafterTarget, FitqFile, FitqHeader,
    FitqKind, FitqNames, FitqPart, FitqRotation, FitqTensorMeta,
};
pub use error::{EngineError, Result};
pub use meta::PackHeader;
pub use sampler::{
    coupled_spec_accept, spec_accept_by, spec_row_candidates, filtered_probs_f32,
    filtered_probs_sparse, gumbel_uniform, sample_gumbel_max_top_k, proposal_probs_sparse,
    rejection_verify_step, sample_logits, sample_sparse, SparseRejection, Sampler,
    SamplerConfig, SamplerRng, SparseDist, SparseDistError, SpeculativeVerifier, VerifyResult,
};
pub use specmem::{
    SpecDraft, SpecMem, SPECMEM_MAX_CONT, SPECMEM_MAX_ORDER, SPECMEM_ORDERS, SPECMEM_SCAN_LIMIT,
    SPECMEM_SETS, SPECMEM_WAYS,
};
pub use chat_template::{ChannelDelta, OutputChannel, ReasoningEffort};
pub use tokenizer::{
    ChatImage, ChatMessage, ChatTemplate, IMAGE_MARKER, IMAGE_PLACEHOLDER, IMAGE_TOKEN_ID, Role,
    TokenStreamDecoder, Tokenizer, Utf8StreamDecoder,
};
pub use json_grammar::{
    parse_response_format, JsonGrammar, JsonGrammarState, JsonLogitMasker, MaskActivation,
    ResponseFormat, VocabByteIndex,
};
pub use types::{
    ArenaLayout, CacheRestoreMode, CommittedWindow, FarAccessPolicy, MemoryBudget, StepParams,
};
