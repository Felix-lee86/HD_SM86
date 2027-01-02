//! Gemma 4 서빙 공용 순수 함수(HD-P4A, GPU 불필요).
//!
//! - OpenAI 형식 [`ChatMessage`] → 공식 템플릿 입력 JSON 변환과 프롬프트 렌더링(`reasoning_effort`·`response_format`)
//! - 멀티턴 Prefix 재사용 가능 길이(SWA 링 덮어쓰기 경계 포함)
//! - `cuMemGetInfo_v2` 여유 VRAM 기반 자동 컨텍스트 선택
//! - T>0 Coupled Gumbel-Max 샘플링(상위 후보 + `min_p`)

use ds_core::{ChatMessage, EngineError, ReasoningEffort, Result, Role, SamplerConfig};
use serde_json::{json, Value};

use super::chat_template::{Gemma4ChatOptions, Gemma4ChatTemplate};

/// 자동 컨텍스트 후보(내림차순). 모델 `max_position_embeddings`와 262,144 중 작은 값이 상한이다.
pub const GEMMA4_AUTO_CTX_STEPS: [usize; 12] =
    [262_144, 229_376, 196_608, 163_840, 131_072, 98_304, 65_536, 49_152, 32_768, 16_384, 8_192, 4_096];
/// 자동 컨텍스트 상한.
pub const GEMMA4_MAX_AUTO_CTX: usize = 262_144;
/// 멀티턴 Prefix 재사용 최소 길이(이보다 짧은 공통 접두는 다시 계산한다).
pub const GEMMA4_PREFIX_MIN: usize = 16;

fn role_str(role: Role) -> &'static str {
    match role {
        Role::System => "system",
        Role::Developer => "developer",
        Role::User => "user",
        Role::Assistant => "assistant",
        Role::Tool => "tool",
    }
}

/// OpenAI `tool_calls[]` 1건의 `function.arguments`(문자열 JSON 또는 객체)를 템플릿이 요구하는 객체로 바꾼다.
fn normalize_tool_call(call: &Value) -> Value {
    let mut call = call.clone();
    if let Some(func) = call.get_mut("function").and_then(Value::as_object_mut) {
        let args = match func.get("arguments") {
            Some(Value::String(s)) => match serde_json::from_str::<Value>(s) {
                Ok(v @ Value::Object(_)) => v,
                _ if s.trim().is_empty() => json!({}),
                _ => json!({ "value": s }),
            },
            Some(v @ Value::Object(_)) => v.clone(),
            Some(Value::Null) | None => json!({}),
            Some(other) => json!({ "value": other }),
        };
        func.insert("arguments".into(), args);
    }
    call
}

/// [`ChatMessage`] 열을 Gemma 4 공식 템플릿 입력(`messages`, `tools`)으로 변환한다.
pub fn gemma4_chat_values(messages: &[ChatMessage]) -> (Vec<Value>, Vec<Value>) {
    let mut out = Vec::with_capacity(messages.len());
    for m in messages {
        // 서버 파싱 단계의 내부 이미지 마커를 Gemma-4 공식 템플릿 이미지 파트 토큰(`<|image|>`)으로 치환한다.
        let content = if m.images.is_empty() {
            m.content.clone()
        } else {
            m.content.replace(ds_core::IMAGE_MARKER, "<|image|>")
        };
        let mut v = json!({ "role": role_str(m.role), "content": content });
        if let Some(r) = m.reasoning_content.as_deref().filter(|r| !r.is_empty()) {
            v["reasoning_content"] = Value::String(r.to_string());
        }
        if !m.tool_calls.is_empty() {
            v["tool_calls"] = Value::Array(m.tool_calls.iter().map(normalize_tool_call).collect());
        }
        if let Some(id) = &m.tool_call_id {
            v["tool_call_id"] = Value::String(id.clone());
        }
        if let Some(name) = &m.tool_name {
            v["name"] = Value::String(name.clone());
        }
        out.push(v);
    }
    let tools = messages.first().map(|m| m.tools.clone()).unwrap_or_default();
    (out, tools)
}

/// `response_format` 안내문을 시스템 턴에 붙인다(없으면 시스템 턴을 만든다). 제약 디코딩과 같은 계약이다.
fn apply_response_format_guidance(messages: &mut Vec<Value>, guidance: &str) {
    match messages.first_mut() {
        Some(first)
            if matches!(first.get("role").and_then(Value::as_str), Some("system") | Some("developer")) =>
        {
            let base = match first.get("content") {
                Some(Value::String(s)) => s.clone(),
                _ => String::new(),
            };
            let joined = if base.trim().is_empty() { guidance.to_string() } else { format!("{base}\n\n{guidance}") };
            first["content"] = Value::String(joined);
        }
        _ => messages.insert(0, json!({ "role": "system", "content": guidance })),
    }
}

/// 요청 프롬프트를 Gemma 4 공식 템플릿으로 렌더링한다. `reasoning_effort != none`이면 사고 채널을 켠다
/// (공식 템플릿은 켬/끔만 있으므로 low~xhigh는 모두 켬). `response_format`은 시스템 턴 안내문으로 반영한다.
pub fn render_gemma4_prompt(
    template: Gemma4ChatTemplate,
    messages: &[ChatMessage],
    reasoning: ReasoningEffort,
) -> Result<String> {
    if messages.is_empty() {
        return Err(EngineError::InvalidConfig("messages가 비어 있습니다".into()));
    }
    let (mut values, tools) = gemma4_chat_values(messages);
    let guidance = messages
        .first()
        .and_then(|m| m.response_format.as_ref())
        .map(|rf| ds_core::parse_response_format(Some(rf)).map_err(EngineError::InvalidConfig))
        .transpose()?
        .flatten()
        .and_then(|fmt| fmt.prompt_guidance());
    if let Some(g) = guidance {
        apply_response_format_guidance(&mut values, &g);
    }
    template.render(
        &values,
        &tools,
        Gemma4ChatOptions {
            add_generation_prompt: true,
            enable_thinking: reasoning.is_enabled(),
            preserve_thinking: false,
        },
    )
}

/// 공통 접두 길이.
pub fn common_prefix_len(a: &[u32], b: &[u32]) -> usize {
    a.iter().zip(b).take_while(|(x, y)| x == y).count()
}

/// 멀티턴 Prefix 재사용 길이(0 = 재사용 안 함).
///
/// - `kv_tokens`: 위치 `[0, len)` KV가 유효한 직전 토큰 열, `hi_water`: 그 뒤 실제로 기록한 최대 위치 + 1
///   (검증 M=8 선기록 포함), `ring_slack`: SWA 링 여유 행(= 청크 행 수, 링 = 창 + 행 − 1).
/// - 위치 q는 SWA 창 `[q−W+1, q]`를 읽는다. 링에서 위치 x는 `x ≥ hi_water − (W + rows − 1)`일 때만 살아 있으므로
///   새 첫 토큰(lcp)이 필요한 `[lcp−W+1, lcp)`가 모두 살아 있으려면 `hi_water − lcp ≤ rows`여야 한다(여기선 엄격 `<`).
/// - 마지막 프롬프트 토큰은 로짓을 위해 항상 다시 계산한다.
pub fn reusable_prefix_len(kv_tokens: &[u32], hi_water: usize, prompt: &[u32], ring_slack: usize) -> usize {
    if prompt.len() < 2 || kv_tokens.is_empty() {
        return 0;
    }
    let lcp = common_prefix_len(kv_tokens, prompt).min(prompt.len() - 1);
    if lcp < GEMMA4_PREFIX_MIN {
        return 0;
    }
    if hi_water.max(kv_tokens.len()).saturating_sub(lcp) >= ring_slack {
        return 0;
    }
    lcp
}

/// 사용자 명시 컨텍스트: `DS_MAX_CTX` → `DS_MAX_CONTEXT`/TOML(`max_context`가 기본값과 다를 때).
pub fn explicit_ctx_request(ds_max_ctx: Option<&str>, cfg_max_context: usize, default_max_context: usize) -> Option<usize> {
    if let Some(v) = ds_max_ctx.and_then(|s| s.trim().parse::<usize>().ok()).filter(|&v| v > 0) {
        return Some(v);
    }
    (cfg_max_context != default_max_context && cfg_max_context > 0).then_some(cfg_max_context)
}

/// 여유 VRAM `free`에 들어가는 가장 큰 자동 컨텍스트(상한 `cap`). `need(ctx)` = 그 ctx의 실행기 + 드래프터 + 여유 바이트.
pub fn pick_auto_ctx(cap: usize, free: u64, mut need: impl FnMut(usize) -> std::result::Result<u64, String>) -> std::result::Result<usize, String> {
    let cap = cap.clamp(1, GEMMA4_MAX_AUTO_CTX);
    let mut steps: Vec<usize> = GEMMA4_AUTO_CTX_STEPS.iter().copied().filter(|&c| c <= cap).collect();
    if steps.first() != Some(&cap) {
        steps.insert(0, cap);
    }
    for ctx in steps {
        if need(ctx)? <= free {
            return Ok(ctx);
        }
    }
    Err(format!("여유 VRAM {:.2} GiB로는 최소 컨텍스트도 적재할 수 없습니다", free as f64 / (1u64 << 30) as f64))
}

/// 호스트 argmax(첫 최댓값, NaN은 건너뜀): GPU `argmax_f32_kernel`·Spec 검증과 같은 규칙.
pub fn argmax_first(v: &[f32]) -> u32 {
    let mut best = 0usize;
    let mut bv = f32::NEG_INFINITY;
    for (i, &x) in v.iter().enumerate() {
        if x > bv {
            bv = x;
            best = i;
        }
    }
    best as u32
}

/// 샘플링 경로 여부: 온도가 Gumbel greedy 문턱(0.01)을 넘으면 `true`. 이하·비유한이면 argmax(= Spec 7 경로).
pub fn greedy_cutoff_exceeded(cfg: &SamplerConfig) -> bool {
    cfg.temperature.is_finite() && cfg.temperature > 0.01
}

/// T>0 샘플링: 상위 후보(`top_k` 또는 1024) + nucleus 보정 → `min_p` → Coupled Stateless Gumbel-Max.
/// 같은 `(seed, abs_pos)`면 같은 토큰을 고른다(재현 가능, 분포 편향 0). `T<=0.01`이면 argmax와 같다.
pub fn sample_gumbel(logits: &[f32], cfg: &SamplerConfig, abs_pos: usize) -> u32 {
    if !greedy_cutoff_exceeded(cfg) {
        return argmax_first(logits);
    }
    let (mut cands, top_p) = ds_core::spec_row_candidates(logits, cfg.temperature, cfg.top_k, cfg.top_p);
    if cands.is_empty() {
        return 0;
    }
    let min_p = cfg.min_p;
    if min_p.is_finite() && min_p > 0.0 && cfg.temperature.is_finite() && cfg.temperature > 0.0 {
        let max_x = cands.iter().map(|c| c.1).fold(f32::NEG_INFINITY, f32::max);
        let inv_t = 1.0 / f64::from(cfg.temperature);
        // p_i / p_max = exp((x_i - x_max)/T) ≥ min_p 인 후보만 남긴다(최대 후보는 항상 남는다).
        let floor = f64::from(min_p).ln();
        cands.retain(|c| (f64::from(c.1) - f64::from(max_x)) * inv_t >= floor);
    }
    ds_core::sample_gumbel_max_top_k(&mut cands, cfg.temperature, top_p, cfg.seed, abs_pos)
}

/// Applies the model policy after any grammar mask and before sampling/truncation.
pub(super) fn select_host_token(
    logits: &mut [f32],
    suppressed: &[u32],
    cfg: &SamplerConfig,
    sampled: bool,
    pos: usize,
) -> std::result::Result<u32, String> {
    use ds_cuda::gemma4_dflash::{mask_suppressed_logits, select_suppressed_greedy};

    if !sampled {
        return select_suppressed_greedy(logits, suppressed);
    }
    mask_suppressed_logits(logits, suppressed);
    let token = sample_gumbel(logits, cfg, pos);
    // Sampling only admits finite logits. The legacy empty-candidate fallback is 0,
    // which cannot point to a finite logit when the candidate set is empty.
    if !suppressed.is_empty() && !logits.get(token as usize).is_some_and(|x| x.is_finite()) {
        return Err("no selectable output token after applying suppress_tokens (sampling requires finite logits)".into());
    }
    Ok(token)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn suppression_preserves_greedy_ties_and_sampling_over_allowed_tokens() {
        let logits = [80.0, 4.0, 4.0, 3.0];
        let greedy = SamplerConfig::greedy();
        assert_eq!(select_host_token(&mut logits.clone(), &[], &greedy, false, 0).unwrap(), 0);
        assert_eq!(select_host_token(&mut logits.clone(), &[0], &greedy, false, 0).unwrap(), 1);
        let cfg = SamplerConfig { temperature: 0.8, top_k: 2, top_p: 0.9, ..greedy };
        let masked = [f32::NEG_INFINITY, 4.0, 4.0, 3.0];
        for pos in 0..64 {
            let token = select_host_token(&mut logits.clone(), &[0], &cfg, true, pos).unwrap();
            assert_eq!(token, sample_gumbel(&masked, &cfg, pos));
            assert!(token == 1 || token == 2);
        }
        for sampled in [false, true] {
            let mut impossible = [8.0, f32::NAN, f32::NEG_INFINITY];
            assert!(select_host_token(&mut impossible, &[0], &cfg, sampled, 0).is_err());
        }
    }

    #[test]
    fn suppression_sampling_requires_finite_candidate() {
        let cfg = SamplerConfig { temperature: 0.8, ..SamplerConfig::greedy() };
        let inf = f32::INFINITY;
        let neg = f32::NEG_INFINITY;
        let nan = f32::NAN;
        for (mut logits, suppressed) in [
            ([inf, 8.0], 1),
            ([8.0, inf], 0),
            ([neg, neg], 1),
            ([nan, nan], 1),
            ([inf, nan], 1),
        ] {
            assert!(select_host_token(&mut logits, &[suppressed], &cfg, true, 0).is_err(),
                "logits={logits:?}, suppressed={suppressed}");
        }
        assert_eq!(select_host_token(&mut [inf, 4.0, 8.0], &[2], &cfg, true, 0).unwrap(), 1);
        assert_eq!(select_host_token(&mut [0.0, inf, 8.0], &[2], &cfg, false, 0).unwrap(), 1);
        assert_eq!(select_host_token(&mut [inf, neg], &[], &cfg, true, 0).unwrap(), 0);
    }

    #[test]
    fn suppression_composes_with_json_and_leaves_eos_available() {
        use std::sync::Arc;
        use ds_core::{JsonGrammar, JsonLogitMasker, MaskActivation, VocabByteIndex};

        let vocab = Arc::new(VocabByteIndex::from_token_bytes(
            ["{", "{}", "bad", "", "<channel|>"].map(|s| s.as_bytes().to_vec()).to_vec()
        ));
        let mut grammar = JsonLogitMasker::new(vocab, vec![3], &JsonGrammar::json_object(), MaskActivation::Immediate);
        let cfg = SamplerConfig::greedy();
        let mut logits = [8.0, 7.0, 9.0, 6.0, 5.0];
        grammar.mask_logits(&mut logits);
        let token = select_host_token(&mut logits, &[0], &cfg, false, 0).unwrap();
        assert_eq!(token, 1);
        grammar.accept_token(token, Some("{}"));
        let mut logits = [8.0, 7.0, 9.0, 6.0, 5.0];
        grammar.mask_logits(&mut logits);
        assert_eq!(select_host_token(&mut logits, &[0], &cfg, false, 1).unwrap(), 3);
        assert!(select_host_token(&mut logits, &[0, 3], &cfg, false, 1).is_err());
        let sampled = SamplerConfig { temperature: 0.8, ..cfg.clone() };
        let mut logits = [8.0, 7.0, 9.0, 6.0, 5.0];
        grammar.mask_logits(&mut logits);
        assert_eq!(select_host_token(&mut logits, &[0], &sampled, true, 1).unwrap(), 3);
        assert!(select_host_token(&mut logits, &[0, 3], &sampled, true, 1).is_err());
        let mut protocol = [8.0, 1.0, 2.0, 3.0, 7.0];
        assert_eq!(select_host_token(&mut protocol, &[0], &cfg, false, 0).unwrap(), 4);
    }

    #[test]
    fn converts_openai_messages_tools_and_string_arguments() {
        let mut user = ChatMessage::user("서울 날씨?");
        user.tools = vec![json!({"type":"function","function":{"name":"get_weather","parameters":{"type":"object","properties":{"city":{"type":"string"}}}}})];
        let mut asst = ChatMessage::assistant("");
        asst.tool_calls = vec![json!({"id":"c1","type":"function","function":{"name":"get_weather","arguments":"{\"city\":\"Seoul\"}"}})];
        let mut tool = ChatMessage::new(Role::Tool, "맑음");
        tool.tool_call_id = Some("c1".into());
        tool.tool_name = Some("get_weather".into());
        let (values, tools) = gemma4_chat_values(&[user, asst, tool]);
        assert_eq!(tools.len(), 1);
        assert_eq!(values[1]["tool_calls"][0]["function"]["arguments"], json!({"city":"Seoul"}));
        assert_eq!(values[2]["role"], "tool");
        assert_eq!(values[2]["tool_call_id"], "c1");
        let prompt = render_gemma4_prompt(Gemma4ChatTemplate::new(), &[ChatMessage::user("hi")], ReasoningEffort::None).unwrap();
        assert!(prompt.starts_with("<bos><|turn>user\nhi<turn|>\n<|turn>model\n"), "{prompt}");
        assert!(prompt.ends_with("<|channel>thought\n<channel|>"), "사고 꺼짐은 빈 사고 채널로 닫는다: {prompt}");
        let think = render_gemma4_prompt(Gemma4ChatTemplate::new(), &[ChatMessage::user("hi")], ReasoningEffort::Medium).unwrap();
        assert!(think.contains("<|think|>") && think.ends_with("<|turn>model\n"), "{think}");
    }

    #[test]
    fn response_format_guidance_goes_into_system_turn() {
        let mut user = ChatMessage::user("hi");
        user.response_format = Some(json!({"type":"json_object"}));
        let p = render_gemma4_prompt(Gemma4ChatTemplate::new(), &[user.clone()], ReasoningEffort::None).unwrap();
        assert!(p.contains("<|turn>system\nRespond with a single valid JSON object"), "{p}");
        let mut sys = ChatMessage::system("너는 비서다");
        sys.response_format = user.response_format.clone();
        let p = render_gemma4_prompt(Gemma4ChatTemplate::new(), &[sys, ChatMessage::user("hi")], ReasoningEffort::None).unwrap();
        assert!(p.contains("너는 비서다\n\nRespond with a single valid JSON object"), "{p}");
        let mut bad = ChatMessage::user("hi");
        bad.response_format = Some(json!({"type":"xml"}));
        assert!(render_gemma4_prompt(Gemma4ChatTemplate::new(), &[bad], ReasoningEffort::None).is_err());
    }

    #[test]
    fn prefix_reuse_respects_min_len_last_token_and_swa_ring() {
        let prev: Vec<u32> = (0..100).collect();
        let mut next: Vec<u32> = (0..80).collect();
        next.extend([7, 7, 7]);
        // 정상: 공통 80, 링 여유 충분.
        assert_eq!(reusable_prefix_len(&prev, 100, &next, 1024), 80);
        // 짧은 공통 접두는 재사용하지 않는다.
        assert_eq!(reusable_prefix_len(&prev, 100, &next[..10], 1024), 0);
        // 프롬프트가 직전과 완전히 같으면 마지막 토큰은 다시 계산한다.
        assert_eq!(reusable_prefix_len(&prev, 100, &prev, 1024), 99);
        // 직전 요청이 lcp 뒤로 링 여유 이상을 썼으면 SWA 창이 덮였으므로 재사용 금지.
        assert_eq!(reusable_prefix_len(&prev, 80 + 1024, &next, 1024), 0);
        assert_eq!(reusable_prefix_len(&prev, 80 + 1023, &next, 1024), 80);
        assert_eq!(reusable_prefix_len(&[], 0, &next, 1024), 0);
    }

    #[test]
    fn ctx_request_and_auto_pick() {
        assert_eq!(explicit_ctx_request(Some("65536"), 1 << 20, 1 << 20), Some(65536));
        assert_eq!(explicit_ctx_request(None, 32768, 1 << 20), Some(32768));
        assert_eq!(explicit_ctx_request(Some("x"), 1 << 20, 1 << 20), None);
        let gib = 1u64 << 30;
        // ctx당 10 MiB/1K 토큰 가정: 여유 2 GiB면 196,608까지.
        let need = |c: usize| Ok((c as u64 / 1024) * (10 << 20));
        assert_eq!(pick_auto_ctx(262_144, 2 * gib, need).unwrap(), 196_608);
        assert_eq!(pick_auto_ctx(40_000, 64 * gib, need).unwrap(), 40_000);
        assert!(pick_auto_ctx(262_144, 1 << 20, need).is_err());
    }

    #[test]
    fn gumbel_sampling_is_reproducible_and_greedy_at_low_temperature() {
        let logits = vec![0.0, 3.0, 2.9, -1.0, f32::NAN];
        let cfg = SamplerConfig { temperature: 0.0, top_k: 0, top_p: 1.0, min_p: 0.0, seed: 7 };
        assert_eq!(sample_gumbel(&logits, &cfg, 5), 1);
        let hot = SamplerConfig { temperature: 1.0, seed: 42, ..cfg };
        let a: Vec<u32> = (0..32).map(|p| sample_gumbel(&logits, &hot, p)).collect();
        let b: Vec<u32> = (0..32).map(|p| sample_gumbel(&logits, &hot, p)).collect();
        assert_eq!(a, b, "같은 시드·위치는 같은 표본");
        assert!(a.iter().all(|&t| t < 4), "NaN 로짓은 고르지 않는다");
        // min_p=0.5: exp(-0.1)=0.90 ≥ 0.5라 1·2만 남는다.
        let mp = SamplerConfig { min_p: 0.5, ..hot };
        assert!((0..64).map(|p| sample_gumbel(&logits, &mp, p)).all(|t| t == 1 || t == 2));
    }
}
