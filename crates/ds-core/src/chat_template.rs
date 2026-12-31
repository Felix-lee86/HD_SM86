//! 공용 출력 채널 타입과 Reasoning 수준 정책.

/// 요청의 Reasoning 조절 수준. 기본값은 `None`(Off).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum ReasoningEffort {
    #[default]
    None,
    Low,
    Medium,
    High,
    XHigh,
}

impl ReasoningEffort {
    /// CLI/API에서 허용하는 전체 수준.
    pub const ALL: [Self; 5] = [Self::None, Self::Low, Self::Medium, Self::High, Self::XHigh];

    /// 소문자/공백을 정리한 API 문자열을 해석한다.
    pub fn parse(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "none" => Some(Self::None),
            "low" | "minimal" => Some(Self::Low),
            "medium" => Some(Self::Medium),
            "high" => Some(Self::High),
            "xhigh" => Some(Self::XHigh),
            _ => None,
        }
    }

    /// API 응답·로그용 표준 표기.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::None => "none",
            Self::Low => "low",
            Self::Medium => "medium",
            Self::High => "high",
            Self::XHigh => "xhigh",
        }
    }

    /// 사고 채널 생성 여부.
    pub fn is_enabled(self) -> bool {
        !matches!(self, Self::None)
    }
}

/// 스트리밍 출력이 속한 채널.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OutputChannel {
    /// 사고 과정(OpenAI `delta.reasoning_content`).
    Reasoning,
    /// 최종·중간 답변(`delta.content`).
    Content,
    /// 도구 호출용 채널.
    Tool,
}

/// 채널별 확정 텍스트 조각.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ChannelDelta {
    pub channel: OutputChannel,
    pub text: String,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reasoning_effort_parse_and_display_roundtrip() {
        for effort in ReasoningEffort::ALL {
            assert_eq!(ReasoningEffort::parse(effort.as_str()), Some(effort));
        }
        assert_eq!(ReasoningEffort::parse("minimal"), Some(ReasoningEffort::Low));
        assert_eq!(ReasoningEffort::parse("invalid"), None);
        assert!(!ReasoningEffort::None.is_enabled());
        assert!(ReasoningEffort::High.is_enabled());
    }
}
