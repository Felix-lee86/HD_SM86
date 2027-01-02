//! Gemma 4 Phase 0-4: CPU 세션 진입점(채팅 템플릿 → 토크나이즈 → prefill/decode →
//! 스트리밍 UTF-8 디코드).
//!
//! `ds-server --model-kind gemma4` 배선은 Phase 1 GPU 런타임과 함께 연결하되,
//! 그때 서버가 호출할 최소 계약을 이 [`Gemma4CpuSession`] 한 곳에 모아 둔다.

use std::path::Path;

use ds_core::{EngineError, Result};
use serde_json::Value;

use super::chat_template::{Gemma4ChatOptions, Gemma4ChatTemplate};
use super::config::Gemma4Config;
use super::loader::Gemma4Fitq1Loader;
use super::generation_policy::load_suppressed_tokens;
use super::model_cpu::{Gemma4CpuModel, Gemma4KvCache};
use super::tokenizer::Gemma4Tokenizer;

fn invalid(msg: impl Into<String>) -> EngineError {
    EngineError::InvalidConfig(format!("gemma4 session: {}", msg.into()))
}

/// 그리디 채팅 완료 1회 결과.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Gemma4Completion {
    /// 템플릿 렌더 후 토크나이즈된 프롬프트 토큰 수.
    pub prompt_tokens: usize,
    /// 종료 토큰 직전까지 생성된 토큰 ID.
    pub generated_tokens: Vec<u32>,
    /// 생성 토큰을 스트리밍 UTF-8 디코더로 이어 붙인 텍스트.
    pub text: String,
    /// EOS/턴 종료 토큰을 만나 조기 종료했는지.
    pub stopped_on_eos: bool,
}

/// Gemma 4 CPU 추론 세션(설정·토크나이저·템플릿·모델·KV 캐시 통합).
#[derive(Debug, Clone)]
pub struct Gemma4CpuSession {
    pub config: Gemma4Config,
    pub tokenizer: Gemma4Tokenizer,
    pub template: Gemma4ChatTemplate,
    pub model: Gemma4CpuModel,
    pub cache: Gemma4KvCache,
    suppressed_tokens: Vec<u32>,
}

impl Gemma4CpuSession {
    /// 구성요소에서 세션을 만든다(config/model 일치 및 KV 캐시 초기화).
    pub fn new(
        config: Gemma4Config,
        tokenizer: Gemma4Tokenizer,
        model: Gemma4CpuModel,
    ) -> Result<Self> {
        if model.config != config {
            return Err(invalid(
                "모델 config가 세션 config와 다르다(차원/층/variant 불일치)",
            ));
        }
        let cache = Gemma4KvCache::new(&config)?;
        let template = Gemma4ChatTemplate::for_config(&config);
        Ok(Self {
            config,
            tokenizer,
            template,
            model,
            cache,
            suppressed_tokens: Vec::new(),
        })
    }

    /// `.fitq` + `config.json` + `tokenizer.json`에서 eager 모델로 세션을 만든다.
    pub fn from_files(
        fitq_path: impl Into<std::path::PathBuf>,
        config_path: impl AsRef<Path>,
        tokenizer_path: impl AsRef<Path>,
    ) -> Result<Self> {
        let config = Gemma4Config::from_file(config_path.as_ref())?;
        let tokenizer = Gemma4Tokenizer::from_file(tokenizer_path.as_ref())?;
        let dir = config_path.as_ref().parent().unwrap_or_else(|| Path::new("."));
        let suppressed = load_suppressed_tokens(dir, config.vocab_size).map_err(invalid)?;
        let model = Gemma4Fitq1Loader::new(fitq_path, config.clone())?.load()?;
        let mut session = Self::new(config, tokenizer, model)?;
        session.suppressed_tokens = suppressed;
        Ok(session)
    }

    /// `.fitq` + `config.json` + `tokenizer.json`에서 저메모리 지연 모델로 세션을 만든다.
    pub fn from_files_lazy(
        fitq_path: impl Into<std::path::PathBuf>,
        config_path: impl AsRef<Path>,
        tokenizer_path: impl AsRef<Path>,
    ) -> Result<Self> {
        let config = Gemma4Config::from_file(config_path.as_ref())?;
        let tokenizer = Gemma4Tokenizer::from_file(tokenizer_path.as_ref())?;
        let dir = config_path.as_ref().parent().unwrap_or_else(|| Path::new("."));
        let suppressed = load_suppressed_tokens(dir, config.vocab_size).map_err(invalid)?;
        let model = Gemma4Fitq1Loader::new(fitq_path, config.clone())?.load_lazy()?;
        let mut session = Self::new(config, tokenizer, model)?;
        session.suppressed_tokens = suppressed;
        Ok(session)
    }

    /// KV 캐시를 비운다(다음 `chat_complete_greedy`도 시작 시 자동 reset).
    pub fn reset(&mut self) {
        self.cache.reset();
    }

    /// 공식 채팅 템플릿으로 프롬프트 문자열을 렌더링한다.
    pub fn render_chat_prompt(
        &self,
        messages: &[Value],
        enable_thinking: bool,
    ) -> Result<String> {
        self.template.render_simple(
            messages,
            Gemma4ChatOptions {
                add_generation_prompt: true,
                enable_thinking,
                preserve_thinking: false,
            },
        )
    }

    /// 종료 토큰 집합(`<eos>` + `<turn|>`)을 중복 없이 모은다.
    pub fn stop_token_ids(&self) -> Vec<u32> {
        let mut out = Vec::new();
        if let Some(id) = self.tokenizer.eos_id() {
            out.push(id);
        }
        if let Some(id) = self.tokenizer.token_id("<turn|>") {
            if !out.contains(&id) {
                out.push(id);
            }
        }
        out
    }

    /// 채팅 메시지를 그리디 완성한다(샘플링 없음).
    ///
    /// 매 호출은 KV 캐시를 reset하고 프롬프트 전체를 prefill한 뒤
    /// `max_new_tokens`까지 토큰 1개씩 디코드하며 스트리밍 UTF-8로 텍스트를 만든다.
    pub fn chat_complete_greedy(
        &mut self,
        messages: &[Value],
        max_new_tokens: usize,
        enable_thinking: bool,
    ) -> Result<Gemma4Completion> {
        let rendered = self.render_chat_prompt(messages, enable_thinking)?;
        let prompt_tokens = self.tokenizer.encode(&rendered)?;
        if prompt_tokens.is_empty() {
            return Err(invalid("chat: 렌더링된 프롬프트 토큰이 0개다"));
        }
        for &tok in &prompt_tokens {
            if tok as usize >= self.config.vocab_size {
                return Err(invalid(format!(
                    "chat: 프롬프트 토큰 {tok} >= vocab_size {}",
                    self.config.vocab_size
                )));
            }
        }
        self.cache.reset();
        let mut logits = self.model.prefill_tokens(&mut self.cache, &prompt_tokens)?;
        if max_new_tokens == 0 {
            return Ok(Gemma4Completion {
                prompt_tokens: prompt_tokens.len(),
                generated_tokens: Vec::new(),
                text: String::new(),
                stopped_on_eos: false,
            });
        }

        let stop_ids = self.stop_token_ids();
        let mut generated_tokens = Vec::new();
        let mut text = String::new();
        let mut stopped_on_eos = false;
        let mut stream = self.tokenizer.stream_decoder(true);
        for _ in 0..max_new_tokens {
            let next = if self.suppressed_tokens.is_empty() {
                argmax(&logits)?
            } else {
                ds_cuda::gemma4_dflash::select_suppressed_greedy(&mut logits, &self.suppressed_tokens)
                    .map_err(invalid)?
            };
            if stop_ids.contains(&next) {
                stopped_on_eos = true;
                break;
            }
            generated_tokens.push(next);
            text.push_str(&stream.push_token(next)?);
            logits = self.model.decode_token(&mut self.cache, next)?;
        }
        text.push_str(&stream.finish());
        Ok(Gemma4Completion {
            prompt_tokens: prompt_tokens.len(),
            generated_tokens,
            text,
            stopped_on_eos,
        })
    }
}

fn argmax(logits: &[f32]) -> Result<u32> {
    if logits.is_empty() {
        return Err(invalid("argmax: 빈 로짓"));
    }
    let mut best = 0usize;
    for (i, &v) in logits.iter().enumerate() {
        if v > logits[best] {
            best = i;
        }
    }
    Ok(best as u32)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::models::gemma4::model_cpu::test_support::*;
    use crate::models::gemma4::tokenizer::tests::synthetic_tokenizer_json;
    use serde_json::json;

    fn session_config(kind: SynthKind) -> Gemma4Config {
        // 합성 토크나이저 어휘(0..=355)와 모델 vocab_size를 일치시킨다.
        let json = synthetic_config_json(kind).replace("\"vocab_size\":32", "\"vocab_size\":356");
        Gemma4Config::from_json_str(&json).expect("vocab 356 합성 config")
    }

    #[test]
    fn chat_session_dense2_template_tokenize_prefill_decode_streaming_e2e() {
        let cfg = session_config(SynthKind::Dense2);
        let tok = Gemma4Tokenizer::from_json_str(&synthetic_tokenizer_json()).unwrap();
        let model = synthetic_model(&cfg, 0x5E55_1001);
        let messages = vec![json!({"role":"user","content":"Hello 안녕"})];

        let rendered = Gemma4ChatTemplate::for_config(&cfg)
            .render_simple(
                &messages,
                Gemma4ChatOptions {
                    add_generation_prompt: true,
                    enable_thinking: false,
                    preserve_thinking: false,
                },
            )
            .unwrap();
        let prompt_ids = tok.encode(&rendered).unwrap();
        assert!(!prompt_ids.is_empty());
        assert!(prompt_ids.iter().all(|&id| (id as usize) < cfg.vocab_size));

        let mut session = Gemma4CpuSession::new(cfg.clone(), tok.clone(), model.clone()).unwrap();
        assert_eq!(session.render_chat_prompt(&messages, false).unwrap(), rendered);
        assert_eq!(session.cache.pos(), 0);

        let out = session.chat_complete_greedy(&messages, 4, false).unwrap();
        assert_eq!(out.prompt_tokens, prompt_ids.len());
        assert!(out.generated_tokens.len() <= 4);
        assert_eq!(
            session.cache.pos(),
            prompt_ids.len() + out.generated_tokens.len()
        );
        // 스트리밍 UTF-8 결과는 일괄 디코드와 정확히 같아야 한다.
        assert_eq!(out.text, tok.decode(&out.generated_tokens, true).unwrap());
        assert_eq!(out.stopped_on_eos, out.generated_tokens.len() < 4);
        assert!(out.generated_tokens.iter().all(|&id| !session.stop_token_ids().contains(&id)));

        // 같은 세션 재호출은 캐시 reset 후 완전히 동일한 결정적 결과.
        let out2 = session.chat_complete_greedy(&messages, 4, false).unwrap();
        assert_eq!(out, out2);

        // thinking 옵션이 템플릿/프롬프트에 반영되는지.
        let rendered_think = session.render_chat_prompt(&messages, true).unwrap();
        assert_ne!(rendered, rendered_think);
        assert!(rendered_think.contains("<|think|>"));
        assert!(rendered.contains("<|channel>thought"));

        // max_new_tokens=0 경계.
        let empty = session.chat_complete_greedy(&messages, 0, false).unwrap();
        assert!(empty.generated_tokens.is_empty());
        assert!(empty.text.is_empty());
        assert!(!empty.stopped_on_eos);
    }

    #[test]
    fn chat_session_from_fitq_files_eager_and_lazy_match() {
        let cfg_json = synthetic_config_json(SynthKind::Dense2)
            .replace("\"vocab_size\":32", "\"vocab_size\":356");
        let cfg = Gemma4Config::from_json_str(&cfg_json).unwrap();
        let reference = synthetic_model(&cfg, 0x5E55_1A02);
        let tensors = model_tensors(&reference, false);
        let fitq_path = temp_path("session", "fitq");
        let cfg_path = temp_path("session_cfg", "json");
        let tok_path = temp_path("session_tok", "json");
        write_fitq_file(&tensors, &fitq_path);
        std::fs::write(&cfg_path, &cfg_json).unwrap();
        std::fs::write(&tok_path, synthetic_tokenizer_json()).unwrap();

        let messages = vec![json!({"role":"user","content":"Hello 안녕"})];
        let mut eager =
            Gemma4CpuSession::from_files(&fitq_path, &cfg_path, &tok_path).expect("eager 세션");
        let mut lazy = Gemma4CpuSession::from_files_lazy(&fitq_path, &cfg_path, &tok_path)
            .expect("lazy 세션");
        let a = eager.chat_complete_greedy(&messages, 3, false).unwrap();
        let b = lazy.chat_complete_greedy(&messages, 3, false).unwrap();
        assert_eq!(a.prompt_tokens, b.prompt_tokens);
        assert_eq!(a.generated_tokens, b.generated_tokens);
        assert_eq!(a.text, b.text);
        assert_eq!(a.stopped_on_eos, b.stopped_on_eos);
        assert_eq!(
            a.text,
            lazy.tokenizer.decode(&a.generated_tokens, true).unwrap()
        );

        let _ = std::fs::remove_file(&fitq_path);
        let _ = std::fs::remove_file(&cfg_path);
        let _ = std::fs::remove_file(&tok_path);
    }

    /// 실물 `akamotaco/gemma-4-26B-A4B-it-FITQ-4.0bpw` 저메모리 CPU 골든(수동 실행 전용).
    ///
    /// `GEMMA4_FITQ_PATH`(필수), `GEMMA4_CONFIG_PATH`, `GEMMA4_TOKENIZER_PATH`를
    /// 환경변수로 지정한다. 미지정 시 `.fitq`와 같은 디렉터리의 `config.json`,
    /// `tokenizer.json`을 사용한다. 14.38 GB `.fitq`를 eager로 풀지 않고 헤더만
    /// 읽은 뒤 토큰당 선택된 전문가/선형만 온디맨드 디코드한다.
    #[test]
    #[ignore = "실물 Gemma 4 FITQ 1.0 경로(GEMMA4_FITQ_PATH) 필요"]
    fn real_26b_fitq_lazy_cpu_golden_ignored() {
        use std::time::Instant;

        let fitq = std::env::var("GEMMA4_FITQ_PATH")
            .expect("GEMMA4_FITQ_PATH에 실물 model.fitq 경로를 지정하라");
        let fitq_dir = Path::new(&fitq).parent().map(Path::to_path_buf).unwrap_or_default();
        let cfg_path = std::env::var("GEMMA4_CONFIG_PATH")
            .map(std::path::PathBuf::from)
            .unwrap_or_else(|_| fitq_dir.join("config.json"));
        let tok_path = std::env::var("GEMMA4_TOKENIZER_PATH")
            .map(std::path::PathBuf::from)
            .unwrap_or_else(|_| fitq_dir.join("tokenizer.json"));
        let prompt = std::env::var("GEMMA4_PROMPT").unwrap_or_else(|_| "Hello".to_string());
        let max_new_tokens = std::env::var("GEMMA4_MAX_NEW_TOKENS")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .unwrap_or(2);
        let enable_thinking = std::env::var("GEMMA4_THINKING")
            .map(|v| matches!(v.as_str(), "1" | "true" | "TRUE" | "yes"))
            .unwrap_or(false);

        let t0 = Instant::now();
        let mut session = Gemma4CpuSession::from_files_lazy(&fitq, &cfg_path, &tok_path)
            .expect("실물 FITQ 1.0 지연 로드");
        let load_ms = t0.elapsed().as_millis();
        let messages = vec![json!({"role":"user","content":prompt})];

        // 첫 스텝 로짓 상위 5개를 결정적 골든 로그로 출력한다.
        let rendered = session.render_chat_prompt(&messages, enable_thinking).unwrap();
        let prompt_ids = session.tokenizer.encode(&rendered).unwrap();
        session.cache.reset();
        let logits = session
            .model
            .prefill_tokens(&mut session.cache, &prompt_ids)
            .expect("prefill 로짓");
        assert!(logits.iter().all(|v| v.is_finite()));
        let mut top: Vec<(usize, f32)> = logits.iter().copied().enumerate().collect();
        top.sort_by(|a, b| {
            b.1.partial_cmp(&a.1)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then_with(|| a.0.cmp(&b.0))
        });
        top.truncate(5);

        let t1 = Instant::now();
        let out = session
            .chat_complete_greedy(&messages, max_new_tokens, enable_thinking)
            .expect("그리디 채팅");
        let decode_ms = t1.elapsed().as_millis();
        assert!(out.prompt_tokens > 0);
        assert_eq!(out.text, session.tokenizer.decode(&out.generated_tokens, true).unwrap());
        eprintln!(
            "variant={} load_ms={load_ms} decode_ms={decode_ms} prompt_tokens={} first_step_top5={top:?} generated_tokens={:?} stopped_on_eos={} text={:?}",
            session.config.variant_name(),
            out.prompt_tokens,
            out.generated_tokens,
            out.stopped_on_eos,
            out.text,
        );
    }
}
