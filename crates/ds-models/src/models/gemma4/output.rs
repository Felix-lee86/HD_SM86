//! Gemma 4 출력 스트림 파서(HD-P4A).
//!
//! 엔진이 흘려보내는 텍스트 조각(특수 토큰은 원문 태그 그대로)을 OpenAI 채널로 나눈다.
//! - `<|channel>thought\n … <channel|>` → `reasoning_content`
//! - `<|tool_call>call:NAME{key:value,…}<tool_call|>` → `tool_calls[]`(OpenAI 함수 호출 JSON 1건 = 조각 1개)
//! - 그 밖의 텍스트 → `content`(턴·BOS 등 제어 태그는 버린다)
//!
//! 도구 인자는 Gemma 4 공식 템플릿 문법(`format_argument`: 키는 따옴표 없음, 문자열은 `<|"|>…<|"|>`)을
//! 키 순서 그대로 JSON 문자열로 바꾼다(`serde_json` 객체를 거치지 않아 알파벳 정렬이 없다).

use ds_core::{ChannelDelta, OutputChannel};

const CHANNEL_OPEN: &str = "<|channel>";
const CHANNEL_CLOSE: &str = "<channel|>";
const TOOL_CALL_OPEN: &str = "<|tool_call>";
const TOOL_CALL_CLOSE: &str = "<tool_call|>";
const ESCAPE_QUOTE: &str = "<|\"|>";
/// 본문에 나오면 버리는 제어 태그(종료 토큰은 엔진이 이미 걸러내지만 방어적으로 둔다).
const DROP_TAGS: [&str; 8] = [
    "<|turn>", "<turn|>", "<bos>", "<eos>", "<|think|>", "<|tool_response>", "<tool_response|>", "<pad>",
];

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum State {
    Content,
    /// 사고 채널 본문. `header`면 채널 이름 줄(`thought\n`)을 아직 건너뛰지 않았다.
    Thought { header: bool },
    ToolCall,
}

/// 증분 Gemma 4 출력 파서.
#[derive(Debug, Clone)]
pub struct Gemma4StreamParser {
    buf: String,
    state: State,
    tool_buf: String,
    next_id: usize,
}

impl Default for Gemma4StreamParser {
    fn default() -> Self {
        Self::new()
    }
}

/// `s`의 꼬리 중 `tags` 어느 하나의 진접두사인 가장 긴 길이(조각 경계에 걸친 태그 보류용).
fn partial_tag_suffix(s: &str, tags: &[&str]) -> usize {
    let mut best = 0;
    for tag in tags {
        let max = tag.len().saturating_sub(1).min(s.len());
        for n in (1..=max).rev() {
            if n <= best {
                break;
            }
            let start = s.len() - n;
            if s.is_char_boundary(start) && tag.starts_with(&s[start..]) {
                best = n;
                break;
            }
        }
    }
    best
}

impl Gemma4StreamParser {
    pub fn new() -> Self {
        Self {
            buf: String::new(),
            state: State::Content,
            tool_buf: String::new(),
            next_id: 0,
        }
    }

    fn push(out: &mut Vec<ChannelDelta>, channel: OutputChannel, text: &str) {
        if text.is_empty() {
            return;
        }
        if let Some(last) = out.last_mut() {
            if last.channel == channel && channel != OutputChannel::Tool {
                last.text.push_str(text);
                return;
            }
        }
        out.push(ChannelDelta {
            channel,
            text: text.to_string(),
        });
    }

    /// 조각 하나를 먹이고 확정된 채널 조각을 돌려준다.
    pub fn feed(&mut self, piece: &str) -> Vec<ChannelDelta> {
        self.buf.push_str(piece);
        let mut out = Vec::new();
        self.drain(&mut out, false);
        out
    }

    /// 스트림 끝: 보류 중인 텍스트를 현재 채널로 모두 내보낸다.
    pub fn finish(&mut self) -> Vec<ChannelDelta> {
        let mut out = Vec::new();
        self.drain(&mut out, true);
        match self.state {
            State::Content => {
                let rest = std::mem::take(&mut self.buf);
                Self::push(&mut out, OutputChannel::Content, &rest);
            }
            State::Thought { .. } => {
                let rest = std::mem::take(&mut self.buf);
                Self::push(&mut out, OutputChannel::Reasoning, &rest);
            }
            State::ToolCall => {
                // 닫힘 태그 없이 끝난 호출: 문법이 완결이면 호출로, 아니면 원문을 본문으로 살린다.
                let mut raw = std::mem::take(&mut self.tool_buf);
                raw.push_str(&std::mem::take(&mut self.buf));
                match self.tool_call_json(&raw) {
                    Some(call) => out.push(ChannelDelta {
                        channel: OutputChannel::Tool,
                        text: call,
                    }),
                    None => {
                        let text = format!("{TOOL_CALL_OPEN}{raw}");
                        Self::push(&mut out, OutputChannel::Content, &text);
                    }
                }
            }
        }
        self.state = State::Content;
        out
    }

    fn drain(&mut self, out: &mut Vec<ChannelDelta>, at_end: bool) {
        loop {
            match self.state {
                State::Content => {
                    let mut hit: Option<(usize, &'static str)> = None;
                    for tag in [CHANNEL_OPEN, CHANNEL_CLOSE, TOOL_CALL_OPEN].into_iter().chain(DROP_TAGS) {
                        if let Some(i) = self.buf.find(tag) {
                            if hit.map_or(true, |(j, _)| i < j) {
                                hit = Some((i, tag));
                            }
                        }
                    }
                    if let Some((i, tag)) = hit {
                        let text: String = self.buf[..i].to_string();
                        Self::push(out, OutputChannel::Content, &text);
                        self.buf.drain(..i + tag.len());
                        if tag == CHANNEL_OPEN {
                            self.state = State::Thought { header: true };
                        } else if tag == TOOL_CALL_OPEN {
                            self.state = State::ToolCall;
                            self.tool_buf.clear();
                        }
                        continue;
                    }
                    let hold = if at_end {
                        0
                    } else {
                        let mut tags = vec![CHANNEL_OPEN, CHANNEL_CLOSE, TOOL_CALL_OPEN];
                        tags.extend(DROP_TAGS);
                        partial_tag_suffix(&self.buf, &tags)
                    };
                    let cut = self.buf.len() - hold;
                    let text: String = self.buf[..cut].to_string();
                    Self::push(out, OutputChannel::Content, &text);
                    self.buf.drain(..cut);
                    return;
                }
                State::Thought { header } => {
                    if header {
                        // 채널 이름 줄(`thought\n`)을 건너뛴다. 줄바꿈 전에 닫히면 이름 없는 빈 채널이다.
                        let close = self.buf.find(CHANNEL_CLOSE);
                        match (self.buf.find('\n'), close) {
                            (Some(nl), c) if c.map_or(true, |c| nl < c) => {
                                self.buf.drain(..=nl);
                                self.state = State::Thought { header: false };
                                continue;
                            }
                            (_, Some(_)) => {
                                self.state = State::Thought { header: false };
                                continue;
                            }
                            _ if self.buf.len() > 64 || at_end => {
                                self.state = State::Thought { header: false };
                                continue;
                            }
                            _ => return,
                        }
                    }
                    if let Some(i) = self.buf.find(CHANNEL_CLOSE) {
                        let text: String = self.buf[..i].to_string();
                        Self::push(out, OutputChannel::Reasoning, &text);
                        self.buf.drain(..i + CHANNEL_CLOSE.len());
                        self.state = State::Content;
                        continue;
                    }
                    let hold = if at_end { 0 } else { partial_tag_suffix(&self.buf, &[CHANNEL_CLOSE]) };
                    let cut = self.buf.len() - hold;
                    let text: String = self.buf[..cut].to_string();
                    Self::push(out, OutputChannel::Reasoning, &text);
                    self.buf.drain(..cut);
                    return;
                }
                State::ToolCall => {
                    if let Some(i) = self.buf.find(TOOL_CALL_CLOSE) {
                        let mut raw = std::mem::take(&mut self.tool_buf);
                        raw.push_str(&self.buf[..i]);
                        self.buf.drain(..i + TOOL_CALL_CLOSE.len());
                        self.state = State::Content;
                        match self.tool_call_json(&raw) {
                            Some(call) => out.push(ChannelDelta {
                                channel: OutputChannel::Tool,
                                text: call,
                            }),
                            None => {
                                let text = format!("{TOOL_CALL_OPEN}{raw}{TOOL_CALL_CLOSE}");
                                Self::push(out, OutputChannel::Content, &text);
                            }
                        }
                        continue;
                    }
                    if at_end {
                        return;
                    }
                    let hold = partial_tag_suffix(&self.buf, &[TOOL_CALL_CLOSE]);
                    let cut = self.buf.len() - hold;
                    let moved: String = self.buf[..cut].to_string();
                    self.tool_buf.push_str(&moved);
                    self.buf.drain(..cut);
                    return;
                }
            }
        }
    }

    /// `call:NAME{…}` 원문을 OpenAI `tool_calls[]` 항목 JSON 문자열로 바꾼다(실패 시 `None`).
    fn tool_call_json(&mut self, raw: &str) -> Option<String> {
        let (name, args) = parse_gemma4_tool_call(raw)?;
        let id = format!("call_{}", self.next_id);
        self.next_id += 1;
        Some(format!(
            "{{\"id\":{},\"type\":\"function\",\"function\":{{\"name\":{},\"arguments\":{}}}}}",
            json_str(&id),
            json_str(&name),
            json_str(&args)
        ))
    }
}

/// JSON 문자열 리터럴.
fn json_str(s: &str) -> String {
    serde_json::Value::String(s.to_string()).to_string()
}

/// `call:NAME{key:value,…}`를 `(NAME, 인자 JSON 문자열)`로 파싱한다. 인자 키 순서는 원문 그대로다.
pub fn parse_gemma4_tool_call(raw: &str) -> Option<(String, String)> {
    let body = raw.trim();
    let body = body.strip_prefix("call:").unwrap_or(body).trim_start();
    let brace = body.find('{')?;
    let name = body[..brace].trim();
    if name.is_empty() || name.chars().any(|c| c.is_whitespace() || c == '<' || c == '>') {
        return None;
    }
    let mut p = ArgParser { s: &body[brace..], i: 0 };
    let args = p.value(0)?;
    p.ws();
    if p.i != p.s.len() {
        return None;
    }
    if !args.starts_with('{') {
        return None;
    }
    Some((name.to_string(), args))
}

/// Gemma 4 `format_argument` 문법 → 압축 JSON 텍스트.
struct ArgParser<'a> {
    s: &'a str,
    i: usize,
}

impl ArgParser<'_> {
    fn rest(&self) -> &str {
        &self.s[self.i..]
    }

    fn ws(&mut self) {
        while let Some(c) = self.rest().chars().next() {
            if c.is_whitespace() {
                self.i += c.len_utf8();
            } else {
                break;
            }
        }
    }

    fn eat(&mut self, lit: &str) -> bool {
        if self.rest().starts_with(lit) {
            self.i += lit.len();
            true
        } else {
            false
        }
    }

    fn value(&mut self, depth: usize) -> Option<String> {
        if depth > 64 {
            return None;
        }
        self.ws();
        if self.eat(ESCAPE_QUOTE) {
            let end = self.rest().find(ESCAPE_QUOTE)?;
            let text = self.rest()[..end].to_string();
            self.i += end + ESCAPE_QUOTE.len();
            return Some(json_str(&text));
        }
        let c = self.rest().chars().next()?;
        match c {
            '{' => {
                self.i += 1;
                let mut out = String::from("{");
                self.ws();
                if self.eat("}") {
                    out.push('}');
                    return Some(out);
                }
                let mut first = true;
                loop {
                    self.ws();
                    let key = if self.eat(ESCAPE_QUOTE) {
                        let end = self.rest().find(ESCAPE_QUOTE)?;
                        let k = self.rest()[..end].to_string();
                        self.i += end + ESCAPE_QUOTE.len();
                        k
                    } else if self.rest().starts_with('"') {
                        // 관용: JSON 따옴표 키.
                        let v: serde_json::Value = {
                            let tail = self.rest();
                            let mut de = serde_json::Deserializer::from_str(tail).into_iter::<serde_json::Value>();
                            let v = de.next()?.ok()?;
                            self.i += de.byte_offset();
                            v
                        };
                        v.as_str()?.to_string()
                    } else {
                        let end = self.rest().find(':')?;
                        let k = self.rest()[..end].trim().to_string();
                        if k.is_empty() || k.contains(['{', '}', ',', '[', ']']) {
                            return None;
                        }
                        self.i += end;
                        k
                    };
                    self.ws();
                    if !self.eat(":") {
                        return None;
                    }
                    let v = self.value(depth + 1)?;
                    if !first {
                        out.push(',');
                    }
                    first = false;
                    out.push_str(&json_str(&key));
                    out.push(':');
                    out.push_str(&v);
                    self.ws();
                    if self.eat(",") {
                        continue;
                    }
                    if self.eat("}") {
                        out.push('}');
                        return Some(out);
                    }
                    return None;
                }
            }
            '[' => {
                self.i += 1;
                let mut out = String::from("[");
                self.ws();
                if self.eat("]") {
                    out.push(']');
                    return Some(out);
                }
                let mut first = true;
                loop {
                    let v = self.value(depth + 1)?;
                    if !first {
                        out.push(',');
                    }
                    first = false;
                    out.push_str(&v);
                    self.ws();
                    if self.eat(",") {
                        continue;
                    }
                    if self.eat("]") {
                        out.push(']');
                        return Some(out);
                    }
                    return None;
                }
            }
            '"' => {
                // 관용: JSON 문자열.
                let tail = self.rest();
                let mut de = serde_json::Deserializer::from_str(tail).into_iter::<serde_json::Value>();
                let v = de.next()?.ok()?;
                self.i += de.byte_offset();
                v.is_string().then(|| v.to_string())
            }
            _ => {
                // 숫자·true/false/null, 또는 따옴표 없는 단어(관용: 문자열).
                let end = self
                    .rest()
                    .find(|ch: char| ch == ',' || ch == '}' || ch == ']')
                    .unwrap_or(self.rest().len());
                let word = self.rest()[..end].trim().to_string();
                if word.is_empty() {
                    return None;
                }
                self.i += end;
                match word.as_str() {
                    "true" | "false" | "null" => Some(word),
                    _ => match serde_json::from_str::<serde_json::Value>(&word) {
                        Ok(v) if v.is_number() => Some(word),
                        _ => Some(json_str(&word)),
                    },
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn collect(deltas: Vec<ChannelDelta>) -> (String, String, Vec<String>) {
        let (mut r, mut c, mut t) = (String::new(), String::new(), Vec::new());
        for d in deltas {
            match d.channel {
                OutputChannel::Reasoning => r.push_str(&d.text),
                OutputChannel::Content => c.push_str(&d.text),
                OutputChannel::Tool => t.push(d.text),
            }
        }
        (r, c, t)
    }

    fn run(pieces: &[&str]) -> (String, String, Vec<String>) {
        let mut p = Gemma4StreamParser::new();
        let mut all = Vec::new();
        for piece in pieces {
            all.extend(p.feed(piece));
        }
        all.extend(p.finish());
        collect(all)
    }

    #[test]
    fn splits_thought_channel_and_content_across_piece_boundaries() {
        let (r, c, t) = run(&["<|chan", "nel>thou", "ght\n단계별로 ", "생각<chan", "nel|>서울", "입니다."]);
        assert_eq!(r, "단계별로 생각");
        assert_eq!(c, "서울입니다.");
        assert!(t.is_empty());
        // 사고 꺼짐: 본문만, 종료 태그는 버린다.
        let (r, c, _) = run(&["안녕하세요", "<turn|>"]);
        assert_eq!((r.as_str(), c.as_str()), ("", "안녕하세요"));
        // 태그 접두사처럼 보이지만 태그가 아닌 본문은 끝에서 그대로 살린다.
        let (_, c, _) = run(&["a < b <|ch"]);
        assert_eq!(c, "a < b <|ch");
    }

    #[test]
    fn parses_tool_call_with_ordered_keys_and_escaped_strings() {
        let (r, c, t) = run(&[
            "<|channel>thought\n도구가 필요<channel|>",
            "<|tool_call>call:get_weather{city:<|\"|>Seoul, KR<|\"|>,unit:<|\"|>c<|\"|>,days:3,",
            "opts:{hourly:true,tags:[<|\"|>a<|\"|>,2]},x:null}<tool_call|>",
        ]);
        assert_eq!(r, "도구가 필요");
        assert_eq!(c, "");
        assert_eq!(t.len(), 1);
        let v: serde_json::Value = serde_json::from_str(&t[0]).unwrap();
        assert_eq!(v["id"], "call_0");
        assert_eq!(v["type"], "function");
        assert_eq!(v["function"]["name"], "get_weather");
        let args = v["function"]["arguments"].as_str().unwrap();
        assert_eq!(
            args,
            r#"{"city":"Seoul, KR","unit":"c","days":3,"opts":{"hourly":true,"tags":["a",2]},"x":null}"#
        );
    }

    #[test]
    fn multiple_calls_get_sequential_ids_and_malformed_call_falls_back_to_content() {
        let (_, _, t) = run(&["<|tool_call>call:a{}<tool_call|><|tool_call>call:b{k:1}<tool_call|>"]);
        assert_eq!(t.len(), 2);
        assert!(t[0].contains("\"call_0\"") && t[1].contains("\"call_1\""));
        assert!(t[1].contains(r#"\"k\":1"#));
        let (_, c, t) = run(&["<|tool_call>call:broken{city:<tool_call|>"]);
        assert!(t.is_empty());
        assert!(c.contains("broken"));
        // 닫힘 태그 없이 끝났어도 문법이 완결이면 호출로 인정한다.
        let (_, _, t) = run(&["<|tool_call>call:ping{}"]);
        assert_eq!(t.len(), 1);
    }

    #[test]
    fn drops_bare_channel_close_tag_in_content() {
        let (r, c, t) = run(&["<channel|>배포 담당자는 김하늘입니다."]);
        assert_eq!(r, "");
        assert_eq!(c, "배포 담당자는 김하늘입니다.");
        assert!(t.is_empty());
        // `<|channel>`도 Content 본문에 노출되지 않는다.
        let (_, c, _) = run(&["<|channel>thought\n생각<channel|>답변"]);
        assert_eq!(c, "답변");
    }

    #[test]
    fn strips_channel_close_around_tool_call() {
        let (r, c, t) = run(&[
            "<channel|>",
            "<|tool_call>call:get_weather{city:<|\"|>Seoul<|\"|>}<tool_call|>",
            "<channel|>",
        ]);
        assert_eq!(r, "");
        assert_eq!(c, "");
        assert_eq!(t.len(), 1);
        let v: serde_json::Value = serde_json::from_str(&t[0]).unwrap();
        assert_eq!(v["function"]["name"], "get_weather");
        assert_eq!(v["function"]["arguments"], r#"{"city":"Seoul"}"#);
    }

    #[test]
    fn streaming_one_token_at_a_time_never_leaks_channel_tags() {
        for text in [
            "<channel|>배포 담당자는 김하늘입니다.",
            "<channel|><|tool_call>call:ping{}<tool_call|><channel|>완료",
            "<|channel>thought\n생각<channel|>답변<channel|>추가",
        ] {
            let pieces: Vec<String> = text.chars().map(|ch| ch.to_string()).collect();
            let refs: Vec<&str> = pieces.iter().map(|s| s.as_str()).collect();
            let (_, c, _) = run(&refs);
            assert!(!c.contains("<channel|>"), "누출: {c:?} <- {text}");
            assert!(!c.contains("<|channel>"), "누출: {c:?} <- {text}");
        }
        let pieces: Vec<String> = "<channel|>배포 담당자는 김하늘입니다."
            .chars()
            .map(|ch| ch.to_string())
            .collect();
        let refs: Vec<&str> = pieces.iter().map(|s| s.as_str()).collect();
        let (_, c, _) = run(&refs);
        assert_eq!(c, "배포 담당자는 김하늘입니다.");
    }

    #[test]
    fn tool_call_parser_rejects_garbage() {
        assert!(parse_gemma4_tool_call("call:{a:1}").is_none());
        assert!(parse_gemma4_tool_call("call:f[1]").is_none());
        assert!(parse_gemma4_tool_call("call:f{a:1} trailing").is_none());
        assert_eq!(
            parse_gemma4_tool_call("call:f{\"q\":\"x\",n:-1.5e3}").unwrap().1,
            r#"{"q":"x","n":-1.5e3}"#
        );
    }
}
