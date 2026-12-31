//! Gemma 4 공식 `chat_template.jinja`(Google Gemma Engineering Team, 2026-07-09)의
//! 순수 Rust 렌더러.
//!
//! 1차 출처: HF `google/gemma-4-{31B,26B-A4B,12B,E4B,E2B}-it/raw/main/chat_template.jinja`.
//! - 31B/26B/12B 템플릿은 동일하며, `enable_thinking=false` + 생성 프롬프트에서
//!   `<|turn>model\n<|channel>thought\n<channel|>`로 빈 thought 채널을 닫는다.
//! - E4B/E2B 템플릿은 같은 위치에 `<|turn>model\n`만 출력한다(`for_config`로 자동 선택).
//!
//! 메시지는 OpenAI/Google 스타일 JSON 배열(`serde_json::Value`)을 그대로 받는다.
//! 템플릿의 모든 분기(system/developer, reasoning/reasoning_content, tool_calls,
//! legacy tool_responses, OpenAI role=tool forward-scan, content parts, continuation,
//! `dictsort` 정렬, `<|"|>` 문자열 이스케이프)를 문자 단위로 재현한다.

use ds_core::{EngineError, Result};
use serde_json::Value;

use super::config::Gemma4Config;

const BOS: &str = "<bos>";
const TURN_OPEN: &str = "<|turn>";
const TURN_CLOSE: &str = "<turn|>\n";
const THINK_TOKEN: &str = "<|think|>";
const THOUGHT_OPEN: &str = "<|channel>thought\n";
const THOUGHT_CLOSE: &str = "<channel|>";
const TOOL_DECL_OPEN: &str = "<|tool>";
const TOOL_DECL_CLOSE: &str = "<tool|>";
const TOOL_CALL_OPEN: &str = "<|tool_call>call:";
const TOOL_CALL_CLOSE: &str = "<tool_call|>";
const TOOL_RESPONSE_OPEN: &str = "<|tool_response>";
const TOOL_RESPONSE_CLOSE: &str = "<tool_response|>";
const ESCAPE_QUOTE: &str = "<|\"|>";

fn chat_err(msg: impl Into<String>) -> EngineError {
    EngineError::InvalidConfig(format!("gemma4 chat_template: {}", msg.into()))
}

/// Gemma 4 렌더링 옵션(공식 템플릿 변수와 1:1).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Gemma4ChatOptions {
    /// 마지막에 `<|turn>model\n`(및 경우에 따라 thought 오픈)을 붙인다.
    pub add_generation_prompt: bool,
    /// 시스템 턴 최상단 `<|think|>` 주입 + thought 채널 활성.
    pub enable_thinking: bool,
    /// 마지막 user 턴 이전 assistant reasoning도 tool_calls가 있으면 보존.
    pub preserve_thinking: bool,
}

impl Default for Gemma4ChatOptions {
    fn default() -> Self {
        Self {
            add_generation_prompt: true,
            enable_thinking: false,
            preserve_thinking: false,
        }
    }
}

/// Gemma 4 채팅 템플릿 포맷터.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Gemma4ChatTemplate {
    /// 31B/26B/12B 공식 템플릿의 `if not enable_thinking: <|channel>thought\n<channel|>` 동작.
    pub empty_thought_channel_when_thinking_off: bool,
}

impl Default for Gemma4ChatTemplate {
    fn default() -> Self {
        Self::new()
    }
}

impl Gemma4ChatTemplate {
    /// 31B/26B/12B 스타일(빈 thought 채널 닫기 포함).
    pub fn new() -> Self {
        Self {
            empty_thought_channel_when_thinking_off: true,
        }
    }

    /// `Gemma4Config` variant에 맞는 공식 템플릿 스타일 선택.
    pub fn for_config(cfg: &Gemma4Config) -> Self {
        Self {
            empty_thought_channel_when_thinking_off: cfg.empty_thought_channel_when_thinking_off(),
        }
    }

    /// E4B/E2B 스타일(빈 thought 채널을 닫지 않음).
    pub fn without_empty_thought_channel() -> Self {
        Self {
            empty_thought_channel_when_thinking_off: false,
        }
    }

    /// 메시지 열과 도구 선언을 공식 템플릿 문자열로 렌더링한다.
    pub fn render(
        &self,
        messages: &[Value],
        tools: &[Value],
        options: Gemma4ChatOptions,
    ) -> Result<String> {
        let mut out = String::with_capacity(256);
        out.push_str(BOS);

        let mut prev_message_type: Option<&'static str> = None;
        let mut prev_non_tool_role: Option<String> = None;

        let first_role = match messages.first() {
            Some(m) => Some(msg_role(m)?),
            None => None,
        };
        let has_first_system =
            first_role.is_some_and(|r| r == "system" || r == "developer");
        let enable_thinking = options.enable_thinking;
        let preserve_thinking = options.preserve_thinking;

        // System/Tool Definitions Block
        if enable_thinking || !tools.is_empty() || has_first_system {
            out.push_str(TURN_OPEN);
            out.push_str("system\n");
            if enable_thinking {
                out.push_str(THINK_TOKEN);
                out.push('\n');
                prev_message_type = Some("think");
            }
            if has_first_system {
                if let Some(first) = messages.first() {
                    match first.get("content") {
                        Some(Value::String(s)) => out.push_str(s.trim()),
                        Some(Value::Array(arr)) => {
                            for item in arr {
                                let text = match item.get("text") {
                                    Some(Value::String(s)) => s.trim().to_string(),
                                    Some(Value::Null) => "None".to_string(),
                                    Some(other) => jinja_str(Some(other)).trim().to_string(),
                                    None => String::new(),
                                };
                                out.push_str(&text);
                                out.push(' ');
                            }
                        }
                        _ => {}
                    }
                }
            }
            if !tools.is_empty() {
                for tool in tools {
                    out.push_str(TOOL_DECL_OPEN);
                    let decl = format_function_declaration(tool)?;
                    out.push_str(decl.trim());
                    out.push_str(TOOL_DECL_CLOSE);
                }
                prev_message_type = Some("tool");
            }
            out.push_str(TURN_CLOSE);
        }

        let loop_messages = if has_first_system && !messages.is_empty() {
            &messages[1..]
        } else {
            messages
        };

        // Pre-scan last user index.
        let mut last_user_idx: isize = -1;
        for (i, m) in loop_messages.iter().enumerate() {
            if msg_role(m)? == "user" {
                last_user_idx = i as isize;
            }
        }

        for (idx, message) in loop_messages.iter().enumerate() {
            let role_raw = msg_role(message)?;
            if role_raw == "tool" {
                continue;
            }
            prev_message_type = None;
            let role = if role_raw == "assistant" {
                "model"
            } else {
                role_raw
            };
            let continue_same_model_turn =
                role == "model" && prev_non_tool_role.as_deref() == Some("assistant");
            if !continue_same_model_turn {
                out.push_str(TURN_OPEN);
                out.push_str(role);
                out.push('\n');
            }

            // reasoning/reasoning_content → thought channel
            let thinking_text = match message.get("reasoning") {
                Some(v) if is_truthy(v) => Some(v),
                _ => match message.get("reasoning_content") {
                    Some(v) if is_truthy(v) => Some(v),
                    _ => None,
                },
            };
            let thinking_gate = (idx as isize) > last_user_idx
                || (preserve_thinking && truthy(message.get("tool_calls")));
            if let Some(tv) = thinking_text {
                if thinking_gate {
                    out.push_str(THOUGHT_OPEN);
                    out.push_str(&jinja_str(Some(tv)));
                    out.push('\n');
                    out.push_str(THOUGHT_CLOSE);
                }
            }

            // tool_calls
            let tool_calls_val = message.get("tool_calls");
            let has_tool_calls = truthy(tool_calls_val);
            if has_tool_calls {
                let tool_calls = tool_calls_val
                    .and_then(Value::as_array)
                    .ok_or_else(|| chat_err("tool_calls must be an array"))?;
                for tool_call in tool_calls {
                    let function = tool_call
                        .get("function")
                        .ok_or_else(|| chat_err("tool_call missing function"))?;
                    out.push_str(TOOL_CALL_OPEN);
                    out.push_str(&jinja_str(function.get("name")));
                    out.push('{');
                    match function.get("arguments") {
                        Some(Value::Object(map)) => {
                            for (i, (k, v)) in dictsort(map).into_iter().enumerate() {
                                if i > 0 {
                                    out.push(',');
                                }
                                out.push_str(k);
                                out.push(':');
                                out.push_str(&format_argument(Some(v), false));
                            }
                        }
                        Some(Value::Null) => {}
                        _ => {
                            return Err(chat_err(
                                "tool_calls[].function.arguments must be a JSON object (mapping), not a string",
                            ));
                        }
                    }
                    out.push('}');
                    out.push_str(TOOL_CALL_CLOSE);
                }
                prev_message_type = Some("tool_call");
            }

            // tool_responses (legacy native) or forward-scan role=tool messages
            let mut ns_tr_out_flag = false;
            if truthy(message.get("tool_responses")) {
                let tool_responses = message
                    .get("tool_responses")
                    .and_then(Value::as_array)
                    .ok_or_else(|| chat_err("tool_responses must be an array"))?;
                for tr in tool_responses {
                    let name = match tr.get("name") {
                        Some(v) if is_truthy(v) => jinja_str(Some(v)),
                        _ => "unknown".to_string(),
                    };
                    format_tool_response_block(&name, tr.get("response"), &mut out);
                    ns_tr_out_flag = true;
                    prev_message_type = Some("tool_response");
                }
            } else if has_tool_calls {
                let tool_calls = tool_calls_val
                    .and_then(Value::as_array)
                    .ok_or_else(|| chat_err("tool_calls must be an array"))?;
                for follow in &loop_messages[idx + 1..] {
                    if msg_role(follow)? != "tool" {
                        break;
                    }
                    let mut tname = match follow.get("name") {
                        Some(v) if is_truthy(v) => jinja_str(Some(v)),
                        _ => "unknown".to_string(),
                    };
                    for tc in tool_calls {
                        if py_eq(tc.get("id"), follow.get("tool_call_id")) {
                            if let Some(func) = tc.get("function") {
                                tname = jinja_str(func.get("name"));
                            }
                        }
                    }
                    let tool_body = follow.get("content");
                    match tool_body {
                        Some(Value::String(_)) => {
                            format_tool_response_block(&tname, tool_body, &mut out);
                        }
                        Some(Value::Array(parts)) => {
                            let mut ns_txt = String::new();
                            for part in parts {
                                if part.get("type").and_then(Value::as_str) == Some("text") {
                                    ns_txt.push_str(&jinja_str(part.get("text")));
                                }
                            }
                            let text_val = Value::String(ns_txt);
                            format_tool_response_block(&tname, Some(&text_val), &mut out);
                            for part in parts {
                                match part.get("type").and_then(Value::as_str) {
                                    Some("image") | Some("image_url") => {
                                        out.push_str("<|image|>");
                                    }
                                    Some("audio") | Some("input_audio") => {
                                        out.push_str("<|audio|>");
                                    }
                                    Some("video") => out.push_str("<|video|>"),
                                    _ => {}
                                }
                            }
                        }
                        _ => {
                            // Python `.get('content')` missing/null → None → `value:null`.
                            let resp = tool_body.unwrap_or(&Value::Null);
                            format_tool_response_block(&tname, Some(resp), &mut out);
                        }
                    }
                    ns_tr_out_flag = true;
                    prev_message_type = Some("tool_response");
                }
            }

            // captured_content
            let mut captured = String::new();
            match message.get("content") {
                Some(Value::String(s)) => {
                    if role == "model" {
                        captured.push_str(&strip_thinking(s));
                    } else {
                        captured.push_str(s.trim());
                    }
                }
                Some(Value::Array(parts)) => {
                    for item in parts {
                        match item.get("type").and_then(Value::as_str) {
                            Some("text") => {
                                let text = match item.get("text") {
                                    Some(Value::String(s)) => s.as_str(),
                                    _ => "",
                                };
                                if role == "model" {
                                    captured.push_str(&strip_thinking(text));
                                } else {
                                    captured.push_str(text.trim());
                                }
                            }
                            Some("image") | Some("image_url") => {
                                captured.push_str("<|image|>");
                            }
                            Some("audio") | Some("input_audio") => {
                                captured.push_str("<|audio|>");
                            }
                            Some("video") => captured.push_str("<|video|>"),
                            _ => {}
                        }
                    }
                }
                _ => {}
            }
            out.push_str(&captured);
            let has_content = !captured.trim().is_empty();

            // next non-tool role
            let mut next_nt_role: Option<String> = None;
            for follow in &loop_messages[idx + 1..] {
                let r = msg_role(follow)?;
                if r != "tool" {
                    next_nt_role = Some(r.to_string());
                    break;
                }
            }
            let continues_into_next = role == "model"
                && next_nt_role.as_deref() == Some("assistant")
                && (!has_tool_calls || ns_tr_out_flag);

            if prev_message_type == Some("tool_call") && !ns_tr_out_flag {
                out.push_str(TOOL_RESPONSE_OPEN);
            } else if continues_into_next {
                // 개행/턴 닫기 없이 다음 assistant 조각을 이어 붙인다.
            } else if !(ns_tr_out_flag && !has_content && next_nt_role.is_none()) {
                out.push_str(TURN_CLOSE);
            }
            prev_non_tool_role = Some(role_raw.to_string());
        }

        if options.add_generation_prompt {
            if prev_message_type != Some("tool_response")
                && prev_message_type != Some("tool_call")
            {
                out.push_str(TURN_OPEN);
                out.push_str("model\n");
                if self.empty_thought_channel_when_thinking_off && !enable_thinking {
                    out.push_str(THOUGHT_OPEN);
                    out.push_str(THOUGHT_CLOSE);
                }
            } else if prev_message_type == Some("tool_response") && enable_thinking {
                out.push_str(THOUGHT_OPEN);
            }
        }
        Ok(out)
    }

    /// 도구 선언 없는 단순 렌더링 편의 함수.
    pub fn render_simple(
        &self,
        messages: &[Value],
        options: Gemma4ChatOptions,
    ) -> Result<String> {
        self.render(messages, &[], options)
    }
}

fn msg_role(m: &Value) -> Result<&str> {
    m.get("role")
        .and_then(Value::as_str)
        .ok_or_else(|| chat_err("message missing string 'role'"))
}

fn is_truthy(v: &Value) -> bool {
    match v {
        Value::Null => false,
        Value::Bool(b) => *b,
        Value::Number(n) => n.as_f64().is_some_and(|x| x != 0.0),
        Value::String(s) => !s.is_empty(),
        Value::Array(a) => !a.is_empty(),
        Value::Object(m) => !m.is_empty(),
    }
}

fn truthy(v: Option<&Value>) -> bool {
    v.is_some_and(is_truthy)
}

fn dictsort(map: &serde_json::Map<String, Value>) -> Vec<(&String, &Value)> {
    let mut items: Vec<(&String, &Value)> = map.iter().collect();
    items.sort_by(|a, b| a.0.to_lowercase().cmp(&b.0.to_lowercase()));
    items
}

/// Jinja `{{ value }}` 문자열화: Undefined/missing(``None``) → `""`,
/// JSON null(Python None) → `"None"`, bool → `"True"/"False"`.
fn jinja_str(v: Option<&Value>) -> String {
    match v {
        None => String::new(),
        Some(Value::Null) => "None".to_string(),
        Some(Value::Bool(b)) => if *b { "True" } else { "False" }.to_string(),
        Some(Value::String(s)) => s.clone(),
        Some(Value::Number(n)) => n.to_string(),
        Some(other) => other.to_string(),
    }
}

fn jinja_upper(v: Option<&Value>) -> String {
    jinja_str(v).to_uppercase()
}

/// `format_argument(argument, escape_keys)` 매크로.
/// `None`은 Jinja Undefined(직접 출력 시 빈 문자열), `Some(Value::Null)`은 Python None(`null`).
fn format_argument(v: Option<&Value>, escape_keys: bool) -> String {
    match v {
        Some(Value::Null) => "null".to_string(),
        Some(Value::Bool(b)) => if *b { "true" } else { "false" }.to_string(),
        Some(Value::String(s)) => format!("{ESCAPE_QUOTE}{s}{ESCAPE_QUOTE}"),
        Some(Value::Array(items)) => {
            let mut out = String::from("[");
            for (i, item) in items.iter().enumerate() {
                if i > 0 {
                    out.push(',');
                }
                out.push_str(&format_argument(Some(item), escape_keys));
            }
            out.push(']');
            out
        }
        Some(Value::Object(map)) => {
            let mut out = String::from("{");
            for (i, (k, v)) in dictsort(map).into_iter().enumerate() {
                if i > 0 {
                    out.push(',');
                }
                if escape_keys {
                    out.push_str(&format!("{ESCAPE_QUOTE}{k}{ESCAPE_QUOTE}"));
                } else {
                    out.push_str(k);
                }
                out.push(':');
                out.push_str(&format_argument(Some(v), escape_keys));
            }
            out.push('}');
            out
        }
        Some(Value::Number(n)) => n.to_string(),
        // Jinja Undefined는 else 분기 `{{ argument }}`에서 빈 문자열.
        None => String::new(),
    }
}

/// `format_parameters(properties, required, filter_keys=false)` 매크로.
fn format_parameters(properties: &Value, filter_keys: bool) -> Result<String> {
    let map = properties
        .as_object()
        .ok_or_else(|| chat_err("format_parameters expects a JSON object"))?;
    let mut out = String::new();
    let mut ns_found_first = false;
    for (key, value) in dictsort(map) {
        if filter_keys
            && matches!(
                key.as_str(),
                "description" | "type" | "properties" | "required" | "nullable"
            )
        {
            continue;
        }
        let mut add_comma = false;
        if ns_found_first {
            out.push(',');
        }
        ns_found_first = true;
        out.push_str(key);
        out.push_str(":{");
        if truthy(value.get("description")) {
            out.push_str("description:");
            out.push_str(ESCAPE_QUOTE);
            out.push_str(&jinja_str(value.get("description")));
            out.push_str(ESCAPE_QUOTE);
            add_comma = true;
        }
        let vtype = jinja_upper(value.get("type"));
        if vtype == "STRING" {
            if truthy(value.get("enum")) {
                if add_comma {
                    out.push(',');
                } else {
                    add_comma = true;
                }
                out.push_str("enum:");
                out.push_str(&format_argument(value.get("enum"), true));
            }
        } else if vtype == "ARRAY" {
            let items = value.get("items");
            let items_truthy_mapping = matches!(items, Some(Value::Object(m)) if !m.is_empty());
            if items_truthy_mapping {
                if add_comma {
                    out.push(',');
                } else {
                    add_comma = true;
                }
                out.push_str("items:{");
                let items_map = items.and_then(Value::as_object).expect("mapping");
                let mut ns_items_first = false;
                for (item_key, item_value) in dictsort(items_map) {
                    if item_value.is_null() {
                        continue;
                    }
                    if ns_items_first {
                        out.push(',');
                    }
                    ns_items_first = true;
                    match item_key.as_str() {
                        "properties" => {
                            out.push_str("properties:{");
                            if item_value.is_object() {
                                out.push_str(&format_parameters(item_value, false)?);
                            }
                            out.push('}');
                        }
                        "required" => {
                            out.push_str("required:[");
                            if let Some(arr) = item_value.as_array() {
                                for (i, item) in arr.iter().enumerate() {
                                    if i > 0 {
                                        out.push(',');
                                    }
                                    out.push_str(ESCAPE_QUOTE);
                                    out.push_str(&jinja_str(Some(item)));
                                    out.push_str(ESCAPE_QUOTE);
                                }
                            }
                            out.push(']');
                        }
                        "type" => {
                            out.push_str("type:");
                            if item_value.is_string() {
                                let up = Value::String(jinja_upper(Some(item_value)));
                                out.push_str(&format_argument(Some(&up), true));
                            } else if let Some(arr) = item_value.as_array() {
                                let mapped: Vec<Value> = arr
                                    .iter()
                                    .map(|it| Value::String(jinja_upper(Some(it))))
                                    .collect();
                                out.push_str(&format_argument(Some(&Value::Array(mapped)), true));
                            } else {
                                out.push_str(&format_argument(Some(item_value), true));
                            }
                        }
                        _ => {
                            out.push_str(item_key);
                            out.push(':');
                            out.push_str(&format_argument(Some(item_value), true));
                        }
                    }
                }
                out.push('}');
            }
        }
        if truthy(value.get("nullable")) {
            if add_comma {
                out.push(',');
            } else {
                add_comma = true;
            }
            out.push_str("nullable:true");
        }
        if vtype == "OBJECT" {
            let props = value.get("properties");
            if matches!(props, Some(Value::Object(_))) {
                if add_comma {
                    out.push(',');
                } else {
                    add_comma = true;
                }
                out.push_str("properties:{");
                out.push_str(&format_parameters(
                    props.expect("mapping"),
                    false,
                )?);
                out.push('}');
            } else if value.is_object() {
                if add_comma {
                    out.push(',');
                } else {
                    add_comma = true;
                }
                out.push_str("properties:{");
                out.push_str(&format_parameters(value, true)?);
                out.push('}');
            }
            if truthy(value.get("required")) {
                if add_comma {
                    out.push(',');
                } else {
                    add_comma = true;
                }
                out.push_str("required:[");
                if let Some(arr) = value.get("required").and_then(Value::as_array) {
                    for (i, item) in arr.iter().enumerate() {
                        if i > 0 {
                            out.push(',');
                        }
                        out.push_str(ESCAPE_QUOTE);
                        out.push_str(&jinja_str(Some(item)));
                        out.push_str(ESCAPE_QUOTE);
                    }
                }
                out.push(']');
            }
        }
        if add_comma {
            out.push(',');
        }
        out.push_str("type:");
        out.push_str(ESCAPE_QUOTE);
        out.push_str(&vtype);
        out.push_str(ESCAPE_QUOTE);
        out.push('}');
    }
    Ok(out)
}

/// `format_function_declaration(tool_data)` 매크로.
fn format_function_declaration(tool: &Value) -> Result<String> {
    let function = tool
        .get("function")
        .ok_or_else(|| chat_err("tool declaration missing function"))?;
    let mut out = String::new();
    out.push_str("declaration:");
    out.push_str(&jinja_str(function.get("name")));
    out.push_str("{description:");
    out.push_str(ESCAPE_QUOTE);
    out.push_str(&jinja_str(function.get("description")));
    out.push_str(ESCAPE_QUOTE);

    let params = function.get("parameters");
    if truthy(params) {
        let p = params.expect("truthy");
        out.push_str(",parameters:{");
        if truthy(p.get("properties")) {
            out.push_str("properties:{");
            out.push_str(&format_parameters(p.get("properties").expect("truthy"), false)?);
            out.push_str("},");
        }
        if truthy(p.get("required")) {
            out.push_str("required:[");
            if let Some(arr) = p.get("required").and_then(Value::as_array) {
                for (i, item) in arr.iter().enumerate() {
                    if i > 0 {
                        out.push(',');
                    }
                    out.push_str(ESCAPE_QUOTE);
                    out.push_str(&jinja_str(Some(item)));
                    out.push_str(ESCAPE_QUOTE);
                }
            }
            out.push_str("],");
        }
        if truthy(p.get("type")) {
            out.push_str("type:");
            out.push_str(ESCAPE_QUOTE);
            out.push_str(&jinja_upper(p.get("type")));
            out.push_str(ESCAPE_QUOTE);
            out.push('}');
        }
    }
    if function
        .as_object()
        .is_some_and(|m| m.contains_key("response"))
    {
        out.push_str(",response:{");
        let response = function.get("response").unwrap_or(&Value::Null);
        if truthy(response.get("description")) {
            out.push_str("description:");
            out.push_str(ESCAPE_QUOTE);
            out.push_str(&jinja_str(response.get("description")));
            out.push_str(ESCAPE_QUOTE);
            out.push(',');
        }
        if jinja_upper(response.get("type")) == "OBJECT" {
            out.push_str("type:");
            out.push_str(ESCAPE_QUOTE);
            out.push_str("OBJECT");
            out.push_str(ESCAPE_QUOTE);
            out.push('}');
        }
    }
    out.push('}');
    Ok(out)
}

/// `format_tool_response_block(tool_name, response)` 매크로.
/// `response=None`은 Jinja Undefined, `Some(Value::Null)`은 Python None(`null`).
fn format_tool_response_block(tool_name: &str, response: Option<&Value>, out: &mut String) {
    out.push_str(TOOL_RESPONSE_OPEN);
    out.push_str("response:");
    out.push_str(tool_name);
    if let Some(Value::Object(map)) = response {
        out.push('{');
        for (i, (k, v)) in dictsort(map).into_iter().enumerate() {
            if i > 0 {
                out.push(',');
            }
            out.push_str(k);
            out.push(':');
            out.push_str(&format_argument(Some(v), false));
        }
        out.push('}');
    } else {
        out.push_str("{value:");
        out.push_str(&format_argument(response, false));
        out.push('}');
    }
    out.push_str(TOOL_RESPONSE_CLOSE);
}

/// `strip_thinking(text)` 매크로.
fn strip_thinking(text: &str) -> String {
    let mut result = String::new();
    for part in text.split("<channel|>") {
        if let Some(idx) = part.find("<|channel>") {
            result.push_str(&part[..idx]);
        } else {
            result.push_str(part);
        }
    }
    result.trim().to_string()
}

/// Python/Jinja `==`: missing과 JSON null을 모두 Python `None`으로 취급.
fn py_eq(a: Option<&Value>, b: Option<&Value>) -> bool {
    fn is_none(v: Option<&Value>) -> bool {
        matches!(v, None | Some(Value::Null))
    }
    if is_none(a) && is_none(b) {
        return true;
    }
    match (a, b) {
        (Some(x), Some(y)) => x == y,
        _ => false,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn render_31b(messages: &Value, tools: &Value, opts: Gemma4ChatOptions) -> String {
        let msgs = messages.as_array().unwrap();
        let tools_arr: Vec<Value> = tools
            .as_array()
            .cloned()
            .unwrap_or_default();
        Gemma4ChatTemplate::new()
            .render(msgs, &tools_arr, opts)
            .unwrap()
    }

    fn render_e4b(messages: &Value, tools: &Value, opts: Gemma4ChatOptions) -> String {
        let msgs = messages.as_array().unwrap();
        let tools_arr: Vec<Value> = tools
            .as_array()
            .cloned()
            .unwrap_or_default();
        Gemma4ChatTemplate::without_empty_thought_channel()
            .render(msgs, &tools_arr, opts)
            .unwrap()
    }

    #[test]
    fn golden_single_turn_31b_and_e4b() {
        let msgs = json!([{"role":"user","content":"안녕"}]);
        assert_eq!(
            render_31b(&msgs, &json!([]), Gemma4ChatOptions::default()),
            "<bos><|turn>user\n안녕<turn|>\n<|turn>model\n<|channel>thought\n<channel|>"
        );
        assert_eq!(
            render_31b(
                &msgs,
                &json!([]),
                Gemma4ChatOptions {
                    add_generation_prompt: false,
                    ..Default::default()
                }
            ),
            "<bos><|turn>user\n안녕<turn|>\n"
        );
        assert_eq!(
            render_e4b(&msgs, &json!([]), Gemma4ChatOptions::default()),
            "<bos><|turn>user\n안녕<turn|>\n<|turn>model\n"
        );
    }

    #[test]
    fn golden_system_thinking_multiturn() {
        let msgs = json!([
            {"role":"system","content":"You are helpful."},
            {"role":"user","content":"Hi"},
            {"role":"assistant","content":"Hello"},
            {"role":"user","content":"Bye"}
        ]);
        assert_eq!(
            render_31b(&msgs, &json!([]), Gemma4ChatOptions::default()),
            "<bos><|turn>system\nYou are helpful.<turn|>\n<|turn>user\nHi<turn|>\n<|turn>model\nHello<turn|>\n<|turn>user\nBye<turn|>\n<|turn>model\n<|channel>thought\n<channel|>"
        );
        let thinking = Gemma4ChatOptions {
            enable_thinking: true,
            ..Default::default()
        };
        assert_eq!(
            render_31b(
                &json!([{"role":"system","content":"Sys"},{"role":"user","content":"Hi"}]),
                &json!([]),
                thinking
            ),
            "<bos><|turn>system\n<|think|>\nSys<turn|>\n<|turn>user\nHi<turn|>\n<|turn>model\n"
        );
        assert_eq!(
            render_31b(
                &json!([{"role":"user","content":"Hi"}]),
                &json!([]),
                thinking
            ),
            "<bos><|turn>system\n<|think|>\n<turn|>\n<|turn>user\nHi<turn|>\n<|turn>model\n"
        );
        // 마지막 user 이후 assistant의 reasoning은 thought 채널로 렌더링.
        assert_eq!(
            render_31b(
                &json!([
                    {"role":"user","content":"Q"},
                    {"role":"assistant","reasoning":"t","content":"A"}
                ]),
                &json!([]),
                thinking
            ),
            "<bos><|turn>system\n<|think|>\n<turn|>\n<|turn>user\nQ<turn|>\n<|turn>model\n<|channel>thought\nt\n<channel|>A<turn|>\n<|turn>model\n"
        );
    }

    #[test]
    fn golden_content_parts_and_strip_thinking() {
        assert_eq!(
            render_31b(
                &json!([{"role":"user","content":[
                    {"type":"text","text":" hello "},
                    {"type":"image_url","image_url":{"url":"x"}},
                    {"type":"audio","audio":"y"},
                    {"type":"video","video":"z"},
                    {"type":"text","text":" world "}
                ]}]),
                &json!([]),
                Gemma4ChatOptions {
                    add_generation_prompt: false,
                    ..Default::default()
                }
            ),
            "<bos><|turn>user\nhello<|image|><|audio|><|video|>world<turn|>\n"
        );
        assert_eq!(
            render_31b(
                &json!([
                    {"role":"user","content":"q"},
                    {"role":"assistant","content":"pre<|channel>thought\nsecret<channel|>post"},
                    {"role":"user","content":"q2"}
                ]),
                &json!([]),
                Gemma4ChatOptions {
                    add_generation_prompt: false,
                    ..Default::default()
                }
            ),
            "<bos><|turn>user\nq<turn|>\n<|turn>model\nprepost<turn|>\n<|turn>user\nq2<turn|>\n"
        );
    }

    #[test]
    fn golden_tool_declaration_and_calls() {
        let tools = json!([{
            "type":"function",
            "function":{
                "name":"get_weather",
                "description":"Get weather",
                "parameters":{
                    "type":"object",
                    "properties":{"city":{"type":"string","description":"City name"}},
                    "required":["city"]
                }
            }
        }]);
        assert_eq!(
            render_31b(
                &json!([{"role":"user","content":"weather?"},{"role":"assistant","tool_calls":[{"id":"c1","type":"function","function":{"name":"get_weather","arguments":{"city":"Seoul","n":2}}}],"tool_responses":[{"name":"get_weather","response":"sunny"}]}]),
                &tools,
                Gemma4ChatOptions::default()
            ),
            "<bos><|turn>system\n<|tool>declaration:get_weather{description:<|\"|>Get weather<|\"|>,parameters:{properties:{city:{description:<|\"|>City name<|\"|>,type:<|\"|>STRING<|\"|>}},required:[<|\"|>city<|\"|>],type:<|\"|>OBJECT<|\"|>}}<tool|><turn|>\n<|turn>user\nweather?<turn|>\n<|turn>model\n<|tool_call>call:get_weather{city:<|\"|>Seoul<|\"|>,n:2}<tool_call|><|tool_response>response:get_weather{value:<|\"|>sunny<|\"|>}<tool_response|>"
        );
        // OpenAI role=tool forward-scan + 다음 user 턴.
        assert_eq!(
            render_31b(
                &json!([
                    {"role":"user","content":"weather?"},
                    {"role":"assistant","tool_calls":[{"id":"c1","type":"function","function":{"name":"get_weather","arguments":{"city":"Seoul"}}}]},
                    {"role":"tool","tool_call_id":"c1","name":"get_weather","content":"sunny"},
                    {"role":"user","content":"thanks"}
                ]),
                &json!([]),
                Gemma4ChatOptions::default()
            ),
            "<bos><|turn>user\nweather?<turn|>\n<|turn>model\n<|tool_call>call:get_weather{city:<|\"|>Seoul<|\"|>}<tool_call|><|tool_response>response:get_weather{value:<|\"|>sunny<|\"|>}<tool_response|><turn|>\n<|turn>user\nthanks<turn|>\n<|turn>model\n<|channel>thought\n<channel|>"
        );
        // 도구 응답이 마지막이고 thinking on이면 thought 오픈.
        assert_eq!(
            render_31b(
                &json!([
                    {"role":"user","content":"weather?"},
                    {"role":"assistant","tool_calls":[{"id":"c1","type":"function","function":{"name":"get_weather","arguments":{}}}]},
                    {"role":"tool","tool_call_id":"c1","name":"get_weather","content":"sunny"}
                ]),
                &json!([]),
                Gemma4ChatOptions {
                    enable_thinking: true,
                    ..Default::default()
                }
            ),
            "<bos><|turn>system\n<|think|>\n<turn|>\n<|turn>user\nweather?<turn|>\n<|turn>model\n<|tool_call>call:get_weather{}<tool_call|><|tool_response>response:get_weather{value:<|\"|>sunny<|\"|>}<tool_response|><|channel>thought\n"
        );
        // tool_calls만 있고 응답이 없으면 열린 tool_response 태그로 끝난다.
        assert_eq!(
            render_31b(
                &json!([
                    {"role":"user","content":"weather?"},
                    {"role":"assistant","tool_calls":[{"id":"c1","type":"function","function":{"name":"get_weather","arguments":{"city":"Seoul"}}}]}
                ]),
                &json!([]),
                Gemma4ChatOptions::default()
            ),
            "<bos><|turn>user\nweather?<turn|>\n<|turn>model\n<|tool_call>call:get_weather{city:<|\"|>Seoul<|\"|>}<tool_call|><|tool_response>"
        );
    }

    #[test]
    fn golden_complex_tool_schema() {
        let tools = json!([{
            "type":"function",
            "function":{
                "name":"f","description":"Desc",
                "parameters":{
                    "type":"object",
                    "properties":{
                        "mode":{"type":"string","enum":["a","b"],"description":"Mode"},
                        "tags":{"type":"array","items":{"type":"string"},"nullable":true},
                        "objs":{"type":"array","items":{"type":"object","properties":{"x":{"type":"integer"}},"required":["x"]}},
                        "nested":{"type":"object","properties":{"b":{"type":"boolean"},"a":{"type":"number"}},"required":["b"]},
                        "anyobj":{"description":"free"}
                    },
                    "required":["mode","tags"]
                },
                "response":{"type":"object","description":"resp desc"}
            }
        }]);
        let charset = |s: &str| s.replace("<Q>", "<|\"|>");
        let expected = charset("<bos><|turn>system\n<|tool>declaration:f{description:<Q>Desc<Q>,parameters:{properties:{anyobj:{description:<Q>free<Q>,type:<Q><Q>},mode:{description:<Q>Mode<Q>,enum:[<Q>a<Q>,<Q>b<Q>],type:<Q>STRING<Q>},nested:{properties:{a:{type:<Q>NUMBER<Q>},b:{type:<Q>BOOLEAN<Q>}},required:[<Q>b<Q>],type:<Q>OBJECT<Q>},objs:{items:{properties:{x:{type:<Q>INTEGER<Q>}},required:[<Q>x<Q>],type:<Q>OBJECT<Q>},type:<Q>ARRAY<Q>},tags:{items:{type:<Q>STRING<Q>},nullable:true,type:<Q>ARRAY<Q>}},required:[<Q>mode<Q>,<Q>tags<Q>],type:<Q>OBJECT<Q>},response:{description:<Q>resp desc<Q>,type:<Q>OBJECT<Q>}}<tool|><turn|>\n<|turn>user\nhi<turn|>\n");
        assert_eq!(
            render_31b(
                &json!([{"role":"user","content":"hi"}]),
                &tools,
                Gemma4ChatOptions {
                    add_generation_prompt: false,
                    ..Default::default()
                }
            ),
            expected
        );
    }

    #[test]
    fn golden_preserve_thinking_and_continuation() {
        // legacy tool_responses mapping + preserve_thinking.
        assert_eq!(
            render_31b(
                &json!([
                    {"role":"user","content":"q"},
                    {"role":"assistant","reasoning":"r","tool_calls":[{"id":"1","function":{"name":"f","arguments":{"z":1,"a":true}}}],"tool_responses":[{"name":"f","response":{"b":2,"a":null}}]},
                    {"role":"user","content":"q2"}
                ]),
                &json!([]),
                Gemma4ChatOptions {
                    enable_thinking: true,
                    preserve_thinking: true,
                    add_generation_prompt: false
                }
            ),
            "<bos><|turn>system\n<|think|>\n<turn|>\n<|turn>user\nq<turn|>\n<|turn>model\n<|channel>thought\nr\n<channel|><|tool_call>call:f{a:true,z:1}<tool_call|><|tool_response>response:f{a:null,b:2}<tool_response|><turn|>\n<|turn>user\nq2<turn|>\n"
        );
        // 연속 assistant 메시지는 같은 model 턴으로 이어 붙는다.
        assert_eq!(
            render_31b(
                &json!([
                    {"role":"user","content":"hi"},
                    {"role":"assistant","content":"A"},
                    {"role":"assistant","content":"B"}
                ]),
                &json!([]),
                Gemma4ChatOptions::default()
            ),
            "<bos><|turn>user\nhi<turn|>\n<|turn>model\nAB<turn|>\n<|turn>model\n<|channel>thought\n<channel|>"
        );
    }

    #[test]
    fn golden_schema_edge_cases_and_tool_content_variants() {
        let opts_no_gen = Gemma4ChatOptions {
            add_generation_prompt: false,
            ..Default::default()
        };
        // response type이 OBJECT가 아니면 템플릿 그대로 닫는 괄호 1개가 빠진다.
        assert_eq!(
            render_31b(
                &json!([{"role":"user","content":"hi"}]),
                &json!([{"type":"function","function":{"name":"f","description":"d","response":{"description":"r","type":"string"}}}]),
                opts_no_gen
            ),
            "<bos><|turn>system\n<|tool>declaration:f{description:<|\"|>d<|\"|>,response:{description:<|\"|>r<|\"|>,}<tool|><turn|>\n<|turn>user\nhi<turn|>\n"
        );
        // parameters에 type이 없으면 parameters 중괄호가 닫히지 않는다(공식 템플릿 그대로).
        assert_eq!(
            render_31b(
                &json!([{"role":"user","content":"hi"}]),
                &json!([{"type":"function","function":{"name":"f","description":"d","parameters":{"properties":{"a":{"type":"string"}},"required":["a"]}}}]),
                opts_no_gen
            ),
            "<bos><|turn>system\n<|tool>declaration:f{description:<|\"|>d<|\"|>,parameters:{properties:{a:{type:<|\"|>STRING<|\"|>}},required:[<|\"|>a<|\"|>],}<tool|><turn|>\n<|turn>user\nhi<turn|>\n"
        );
        // enum만 있고 description이 없는 STRING 필드.
        assert_eq!(
            render_31b(
                &json!([{"role":"user","content":"hi"}]),
                &json!([{"type":"function","function":{"name":"f","description":"d","parameters":{"type":"object","properties":{"k":{"type":"string","enum":["x","y"]}},"required":[]}}}]),
                opts_no_gen
            ),
            "<bos><|turn>system\n<|tool>declaration:f{description:<|\"|>d<|\"|>,parameters:{properties:{k:{enum:[<|\"|>x<|\"|>,<|\"|>y<|\"|>],type:<|\"|>STRING<|\"|>}},type:<|\"|>OBJECT<|\"|>}}<tool|><turn|>\n<|turn>user\nhi<turn|>\n"
        );
        // tool content parts: 텍스트는 trim 없이 합치고 이미지 토큰은 응답 블록 뒤에 붙는다.
        assert_eq!(
            render_31b(
                &json!([
                    {"role":"user","content":"hi"},
                    {"role":"assistant","tool_calls":[{"id":"1","function":{"name":"f","arguments":{}}}]},
                    {"role":"tool","tool_call_id":"1","name":"f","content":[
                        {"type":"text","text":"line1"},
                        {"type":"image_url","image_url":{"url":"x"}},
                        {"type":"text","text":"line2"}
                    ]}
                ]),
                &json!([]),
                opts_no_gen
            ),
            "<bos><|turn>user\nhi<turn|>\n<|turn>model\n<|tool_call>call:f{}<tool_call|><|tool_response>response:f{value:<|\"|>line1line2<|\"|>}<tool_response|><|image|>"
        );
        // 매칭되는 tool_call_id가 없으면 name은 unknown.
        assert_eq!(
            render_31b(
                &json!([
                    {"role":"user","content":"q"},
                    {"role":"assistant","tool_calls":[{"id":"1","function":{"name":"f","arguments":{}}}]},
                    {"role":"tool","tool_call_id":"999","content":"oops"}
                ]),
                &json!([]),
                opts_no_gen
            ),
            "<bos><|turn>user\nq<turn|>\n<|turn>model\n<|tool_call>call:f{}<tool_call|><|tool_response>response:unknown{value:<|\"|>oops<|\"|>}<tool_response|>"
        );
        // legacy tool_responses에 name이 없으면 unknown.
        assert_eq!(
            render_31b(
                &json!([
                    {"role":"user","content":"q"},
                    {"role":"assistant","tool_responses":[{"response":"raw"}]}
                ]),
                &json!([]),
                opts_no_gen
            ),
            "<bos><|turn>user\nq<turn|>\n<|turn>model\n<|tool_response>response:unknown{value:<|\"|>raw<|\"|>}<tool_response|>"
        );
        // developer 역할 + system content parts(각 조각 뒤 공백 1개).
        assert_eq!(
            render_31b(
                &json!([
                    {"role":"developer","content":[{"type":"text","text":" a "},{"type":"text","text":" b "}]},
                    {"role":"user","content":" hi "}
                ]),
                &json!([]),
                opts_no_gen
            ),
            "<bos><|turn>system\na b <turn|>\n<|turn>user\nhi<turn|>\n"
        );
        // tool 응답 뒤에 이어지는 assistant 본문은 같은 model 턴에 붙는다.
        assert_eq!(
            render_31b(
                &json!([
                    {"role":"user","content":"q"},
                    {"role":"assistant","tool_calls":[{"id":"1","function":{"name":"f","arguments":{}}}]},
                    {"role":"tool","tool_call_id":"1","name":"f","content":"ok"},
                    {"role":"assistant","content":"next"}
                ]),
                &json!([]),
                opts_no_gen
            ),
            "<bos><|turn>user\nq<turn|>\n<|turn>model\n<|tool_call>call:f{}<tool_call|><|tool_response>response:f{value:<|\"|>ok<|\"|>}<tool_response|>next<turn|>\n"
        );
    }

    #[test]
    fn error_on_string_tool_arguments() {
        let msgs = vec![json!({
            "role":"assistant",
            "tool_calls":[{"id":"1","function":{"name":"f","arguments":"{\"x\":1}"}}]
        })];
        let err = Gemma4ChatTemplate::new()
            .render_simple(&msgs, Gemma4ChatOptions::default())
            .unwrap_err();
        assert!(format!("{err}").contains("arguments"));
    }
}
