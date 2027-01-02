//! Deterministic arithmetic / aggregation evaluator for vision answers (`DS_VISION_CALC`).
//!
//! VLMs read table cells and chart labels well but make mental-arithmetic slips when
//! they aggregate many values without a thinking budget. This module moves the
//! arithmetic out of the model: the model writes `=<expr>` (for example
//! `=5754+1471+675` or `=count(-3.2, -1.5)`) and [`rewrite_calc`] replaces it with the
//! exact result, and it re-checks equations the model already wrote (`a+b = r`),
//! correcting a wrong `r`. Pure CPU;
//! typical answers evaluate in microseconds.
//!
//! Grammar: `+ - * / × ÷`, parentheses, unary minus, numbers with thousands commas,
//! optional currency prefix (`₩ $ € ¥ £`) and `%` suffix (kept as the plain number),
//! and functions `sum count avg|mean|average min max round(x[,n]) abs`.
//! Inside function calls, `, ` / `;` separate arguments; a comma immediately followed
//! by exactly three digits is a thousands separator.

/// Horizontal guides on light backgrounds. Keep ink pixels untouched.
pub fn grid(rgb: &mut [u8], w: usize, h: usize) {
    if w == 0 || h < 20 || rgb.len() != w.saturating_mul(h).saturating_mul(3) {
        return;
    }
    for row in (1..20).map(|i| i * h / 20) {
        for px in rgb[row * w * 3..(row + 1) * w * 3].chunks_exact_mut(3) {
            if px.iter().all(|v| *v >= 210) {
                px[0] -= 32;
                px[1] -= 16;
            }
        }
    }
}

/// One evaluated or corrected expression (server trace / report evidence).
#[derive(Debug, Clone, PartialEq)]
pub struct CalcTrace {
    /// `"eval"` (explicit `=expr`) or `"check_ok"` / `"corrected"` (`expr = given`).
    pub kind: &'static str,
    pub expr: String,
    pub result: String,
    pub given: Option<String>,
}

/// Result of [`rewrite_calc`].
#[derive(Debug, Clone, PartialEq, Default)]
pub struct CalcRewrite {
    pub text: String,
    pub trace: Vec<CalcTrace>,
}

impl CalcRewrite {
    pub fn evaluated(&self) -> usize {
        self.trace.iter().filter(|t| t.kind == "eval").count()
    }
    pub fn corrected(&self) -> usize {
        self.trace.iter().filter(|t| t.kind == "corrected").count()
    }
}

/// Evaluated number plus formatting hints taken from the literals it came from.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CalcValue {
    pub value: f64,
    /// Decimal places to print (max literal decimals; division adds precision).
    pub decimals: u32,
    /// Any literal used thousands separators.
    pub grouped: bool,
}

impl CalcValue {
    pub fn format(&self) -> String {
        format_number(self.value, self.decimals, self.grouped)
    }
}

/// Instruction appended to the system prompt when `DS_VISION_CALC` is active.
pub const CALC_INSTRUCTION: &str = "[계산 규칙] 합계·차이·곱·평균·개수처럼 계산이 필요한 답은 암산하지 말고 \
값 자리에 `=식`으로 적어라(예: \"=12+34+56\", \"=count(-2, -5)\", \"=avg(12, 15, 18)\"). \
식의 숫자는 이미지에서 읽은 값을 그대로 쓰고 인수는 \", \"로 구분한다. 서버가 식을 정확히 계산해 결과로 바꾼다. \
계산이 필요 없는 답은 평소처럼 적어라.";

/// Evaluate a complete expression (leading `=` optional). Errors if anything is left over.
pub fn eval_expr(src: &str) -> Result<CalcValue, String> {
    let s = src.trim();
    let s = s.strip_prefix('=').unwrap_or(s);
    let mut p = Parser::new(s, 0);
    let v = p.expr()?;
    p.skip_ws();
    if p.pos != s.len() {
        return Err(format!("trailing input at {}: {:?}", p.pos, &s[p.pos..]));
    }
    Ok(v.value)
}

/// Rewrite `=expr` occurrences with their exact result (`"<result> (=<expr>)"`) and
/// correct wrong results in `expr = number` equations. Text without calculations is
/// returned unchanged.
pub fn rewrite_calc(text: &str) -> CalcRewrite {
    let bytes = text.as_bytes();
    let mut out = String::with_capacity(text.len() + 32);
    let mut trace = Vec::new();
    let mut copied = 0usize; // bytes of `text` already emitted
    let mut i = 0usize;
    let mut quoted = false;
    while i < bytes.len() {
        // A colon inside a string ("subtotal: =1+2") is not a JSON field
        // separator. Only quote a bare JSON expression outside a string.
        if quoted && bytes[i] == b'\\' {
            i += 2;
            continue;
        }
        if bytes[i] == b'"' {
            quoted = !quoted;
        }
        if bytes[i] != b'=' || is_comparison_eq(bytes, i) {
            i += 1;
            continue;
        }
        // Pattern B: `<expr> = <number>` → verify / correct the number.
        let left = expr_ending_at(text, copied, i);
        let left_is_expr = left.is_some();
        if let Some((expr_v, expr_txt)) = left {
            let mut r = Parser::new(text, i + 1);
            r.skip_ws();
            let num_start = r.pos;
            if let Ok(given) = r.number_literal() {
                if !r.peek_operator_continues() {
                    let num_end = r.pos;
                    let given_txt = text[num_start..num_end].to_string();
                    let tol = 0.5 * 10f64.powi(-(given.decimals as i32)) + 1e-9;
                    let ok =
                        (expr_v.value - given.value).abs() <= tol.max(expr_v.value.abs() * 1e-12);
                    let shown = CalcValue {
                        decimals: given.decimals.max(expr_v.decimals),
                        grouped: given.grouped || expr_v.grouped,
                        ..expr_v
                    };
                    if ok {
                        trace.push(CalcTrace {
                            kind: "check_ok",
                            expr: expr_txt,
                            result: shown.format(),
                            given: Some(given_txt),
                        });
                    } else {
                        out.push_str(&text[copied..num_start]);
                        let lit = &text[num_start..num_end];
                        let cur = ["₩", "$", "€", "¥", "£"]
                            .into_iter()
                            .find(|c| lit.starts_with(c))
                            .unwrap_or("");
                        let pct = if lit.ends_with('%') { "%" } else { "" };
                        let fixed = shown.format();
                        out.push_str(cur);
                        out.push_str(&fixed);
                        out.push_str(pct);
                        trace.push(CalcTrace {
                            kind: "corrected",
                            expr: expr_txt,
                            result: fixed,
                            given: Some(given_txt),
                        });
                        copied = num_end;
                    }
                    i = num_end;
                    continue;
                }
            }
        }
        // Pattern A: `=<expr>` with at least one operator or function → replace
        // (skipped when both sides are expressions, e.g. `1+2 = 3+4`).
        if left_is_expr {
            i += 1;
            continue;
        }
        let mut p = Parser::new(text, i + 1);
        p.skip_ws();
        let e0 = p.pos;
        if let Ok(v) = p.expr() {
            if p.saw_op && v.value.value.is_finite() && !p.peek_operator_continues() {
                let e1 = p.trim_back_ws();
                let expr_txt = text[e0..e1].to_string();
                let json_value = !quoted && prev_non_ws(bytes, i) == Some(b':');
                out.push_str(&text[copied..i]);
                let res = v.value.format();
                if json_value {
                    out.push('"');
                }
                out.push_str(&res);
                out.push_str(" (=");
                out.push_str(&expr_txt);
                out.push(')');
                if json_value {
                    out.push('"');
                }
                trace.push(CalcTrace {
                    kind: "eval",
                    expr: expr_txt,
                    result: res,
                    given: None,
                });
                copied = e1;
                i = e1;
                continue;
            }
        }
        i += 1;
    }
    out.push_str(&text[copied..]);
    CalcRewrite { text: out, trace }
}

fn is_comparison_eq(b: &[u8], i: usize) -> bool {
    let prev = if i > 0 { b[i - 1] } else { 0 };
    let next = b.get(i + 1).copied().unwrap_or(0);
    matches!(prev, b'=' | b'<' | b'>' | b'!') || next == b'='
}

fn prev_non_ws(b: &[u8], i: usize) -> Option<u8> {
    b[..i]
        .iter()
        .rev()
        .copied()
        .find(|c| !c.is_ascii_whitespace())
}

/// Longest expression (with an operator/function) that ends right before `eq`
/// (ignoring whitespace) and starts at or after `floor`.
fn expr_ending_at(text: &str, floor: usize, eq: usize) -> Option<(CalcValue, String)> {
    const MAX_LOOKBACK: usize = 512;
    let floor = floor.max(eq.saturating_sub(MAX_LOOKBACK));
    let b = text.as_bytes();
    let mut end = eq;
    while end > floor && b[end - 1].is_ascii_whitespace() {
        end -= 1;
    }
    if end == floor {
        return None;
    }
    // Candidate region: contiguous expression-ish bytes (ASCII subset + multibyte ops/currency).
    let mut start = end;
    while start > floor {
        let c = b[start - 1];
        let ok = c.is_ascii_digit()
            || matches!(
                c,
                b'.' | b',' | b'+' | b'-' | b'*' | b'/' | b'(' | b')' | b' ' | b'%' | b'$' | b';'
            )
            || c.is_ascii_lowercase()
            || c >= 0x80; // ×, ÷, ₩ … (validated by the parser)
        if !ok {
            break;
        }
        start -= 1;
    }
    // Leftmost start that parses exactly to `end` with an operator wins (longest expression).
    let mut k = start;
    while k < end {
        if text.is_char_boundary(k) {
            let c = b[k];
            let starts_token = c.is_ascii_digit()
                || matches!(c, b'(' | b'-' | b'+' | b'$')
                || c.is_ascii_lowercase()
                || c >= 0x80;
            let boundary_ok = k == 0
                || !b[k - 1].is_ascii_digit() && b[k - 1] != b'.' && !b[k - 1].is_ascii_lowercase();
            if starts_token && boundary_ok {
                let mut p = Parser::new(text, k);
                if let Ok(v) = p.expr() {
                    let pe = p.trim_back_ws();
                    if pe == end && p.saw_op {
                        return Some((v.value, text[k..end].to_string()));
                    }
                }
            }
        }
        k += 1;
    }
    None
}

struct Parsed {
    value: CalcValue,
}

struct Parser<'a> {
    s: &'a str,
    b: &'a [u8],
    pos: usize,
    depth: usize,
    saw_op: bool,
}

impl<'a> Parser<'a> {
    fn new(s: &'a str, pos: usize) -> Self {
        Self {
            s,
            b: s.as_bytes(),
            pos,
            depth: 0,
            saw_op: false,
        }
    }

    fn skip_ws(&mut self) {
        while self.pos < self.b.len() && matches!(self.b[self.pos], b' ' | b'\t') {
            self.pos += 1;
        }
    }

    fn trim_back_ws(&self) -> usize {
        let mut e = self.pos;
        while e > 0 && matches!(self.b[e - 1], b' ' | b'\t') {
            e -= 1;
        }
        e
    }

    fn rest(&self) -> &'a str {
        &self.s[self.pos..]
    }

    /// After a number: does an arithmetic operator follow (then it is not a plain result)?
    fn peek_operator_continues(&self) -> bool {
        let mut p = self.pos;
        while p < self.b.len() && matches!(self.b[p], b' ' | b'\t') {
            p += 1;
        }
        let r = &self.s[p..];
        let c = r.as_bytes().first().copied().unwrap_or(0);
        if matches!(c, b'*' | b'/') || r.starts_with('×') || r.starts_with('÷') {
            return true;
        }
        if matches!(c, b'+' | b'-') {
            return r[1..]
                .trim_start()
                .as_bytes()
                .first()
                .is_some_and(|d| d.is_ascii_digit());
        }
        false
    }

    fn expr(&mut self) -> Result<Parsed, String> {
        self.depth += 1;
        if self.depth > 64 {
            return Err("expression too deep".into());
        }
        let mut acc = self.term()?;
        loop {
            self.skip_ws();
            let c = self.b.get(self.pos).copied().unwrap_or(0);
            if c != b'+' && c != b'-' {
                break;
            }
            let save = self.pos;
            self.pos += 1;
            self.skip_ws();
            match self.term() {
                Ok(rhs) => {
                    self.saw_op = true;
                    let v = if c == b'+' {
                        acc.value.value + rhs.value.value
                    } else {
                        acc.value.value - rhs.value.value
                    };
                    acc.value = merge(acc.value, rhs.value, v, 0);
                }
                Err(_) => {
                    self.pos = save;
                    break;
                }
            }
        }
        if !acc.value.value.is_finite() {
            return Err("non-finite".into());
        }
        self.depth -= 1;
        Ok(acc)
    }

    fn term(&mut self) -> Result<Parsed, String> {
        let mut acc = self.factor()?;
        loop {
            self.skip_ws();
            let r = self.rest();
            let (op, len) = if r.starts_with('*') {
                ('*', 1)
            } else if r.starts_with('/') {
                ('/', 1)
            } else if r.starts_with('×') {
                ('*', '×'.len_utf8())
            } else if r.starts_with('÷') {
                ('/', '÷'.len_utf8())
            } else {
                break;
            };
            let save = self.pos;
            self.pos += len;
            self.skip_ws();
            match self.factor() {
                Ok(rhs) => {
                    self.saw_op = true;
                    if op == '*' {
                        let v = acc.value.value * rhs.value.value;
                        acc.value = merge(
                            acc.value,
                            rhs.value,
                            v,
                            acc.value.decimals + rhs.value.decimals,
                        );
                        acc.value.decimals = (acc.value.decimals).min(6);
                    } else {
                        if rhs.value.value == 0.0 {
                            return Err("division by zero".into());
                        }
                        let v = acc.value.value / rhs.value.value;
                        acc.value = merge(acc.value, rhs.value, v, 0);
                        acc.value.decimals = acc.value.decimals.max(2);
                    }
                }
                Err(_) => {
                    self.pos = save;
                    break;
                }
            }
        }
        Ok(acc)
    }

    fn factor(&mut self) -> Result<Parsed, String> {
        self.skip_ws();
        let c = self.b.get(self.pos).copied().unwrap_or(0);
        if c == b'-' || c == b'+' {
            self.pos += 1;
            self.skip_ws();
            if self.depth >= 64 {
                return Err("unary chain too deep".into());
            }
            self.depth += 1;
            let mut f = self.factor()?;
            self.depth -= 1;
            if c == b'-' {
                f.value.value = -f.value.value;
            }
            return Ok(f);
        }
        if c == b'(' {
            self.pos += 1;
            let inner = self.expr()?;
            self.skip_ws();
            if self.b.get(self.pos) != Some(&b')') {
                return Err("missing )".into());
            }
            self.pos += 1;
            return Ok(inner);
        }
        if c.is_ascii_alphabetic() {
            return self.function();
        }
        let v = self.number_literal()?;
        Ok(Parsed { value: v })
    }

    fn function(&mut self) -> Result<Parsed, String> {
        let st = self.pos;
        while self.pos < self.b.len() && self.b[self.pos].is_ascii_alphabetic() {
            self.pos += 1;
        }
        let name = self.s[st..self.pos].to_ascii_lowercase();
        self.skip_ws();
        if self.b.get(self.pos) != Some(&b'(') {
            self.pos = st;
            return Err(format!("unknown token {name}"));
        }
        self.pos += 1;
        // A chart legend may contain labels rather than numeric observations.
        // Accept only a flat list of unambiguous labels, never arbitrary text
        // or incomplete nested functions. Numeric arguments keep their grammar.
        if matches!(name.as_str(), "count" | "cnt") {
            if let Some((list, _)) = self.rest().split_once(')') {
                let labels = list.split([',', ';']).map(str::trim);
                let count = labels.clone().count();
                if count > 1
                    && labels.into_iter().all(|s| {
                        s.chars().any(char::is_alphabetic)
                            && s.chars()
                                .all(|c| c.is_alphanumeric() || c == ' ' || c == '_')
                    })
                {
                    self.pos += list.len() + 1;
                    self.saw_op = true;
                    return Ok(Parsed {
                        value: CalcValue {
                            value: count as f64,
                            decimals: 0,
                            grouped: false,
                        },
                    });
                }
            }
        }
        let mut args: Vec<CalcValue> = Vec::new();
        loop {
            self.skip_ws();
            if self.b.get(self.pos) == Some(&b')') && args.is_empty() {
                break;
            }
            let a = self.expr()?;
            args.push(a.value);
            self.skip_ws();
            match self.b.get(self.pos) {
                Some(b',') | Some(b';') => self.pos += 1,
                Some(b')') => break,
                _ => return Err("bad argument list".into()),
            }
        }
        self.pos += 1; // ')'
        let dec = args.iter().map(|a| a.decimals).max().unwrap_or(0);
        let grouped = args.iter().any(|a| a.grouped);
        let mk = |value: f64, decimals: u32| CalcValue {
            value,
            decimals,
            grouped,
        };
        let v = match name.as_str() {
            "sum" | "total" => mk(args.iter().map(|a| a.value).sum(), dec),
            "count" | "cnt" => CalcValue {
                value: args.len() as f64,
                decimals: 0,
                grouped: false,
            },
            "avg" | "mean" | "average" => {
                if args.is_empty() {
                    return Err("avg of nothing".into());
                }
                mk(
                    args.iter().map(|a| a.value).sum::<f64>() / args.len() as f64,
                    dec.max(2),
                )
            }
            "min" => mk(
                args.iter().map(|a| a.value).fold(f64::INFINITY, f64::min),
                dec,
            ),
            "max" => mk(
                args.iter()
                    .map(|a| a.value)
                    .fold(f64::NEG_INFINITY, f64::max),
                dec,
            ),
            "abs" if args.len() == 1 => mk(args[0].value.abs(), dec),
            "round" if !args.is_empty() && args.len() <= 2 => {
                let n = args.get(1).map_or(0.0, |a| a.value).clamp(0.0, 10.0) as u32;
                let f = 10f64.powi(n as i32);
                CalcValue {
                    value: (args[0].value * f).round() / f,
                    decimals: n,
                    grouped: args[0].grouped,
                }
            }
            _ => {
                self.pos = st;
                return Err(format!("unknown function {name}"));
            }
        };
        if !v.value.is_finite() {
            return Err("non-finite".into());
        }
        self.saw_op = true;
        Ok(Parsed { value: v })
    }

    /// Number with optional currency prefix, thousands commas, decimals and `%` suffix.
    fn number_literal(&mut self) -> Result<CalcValue, String> {
        let st = self.pos;
        for cur in ["₩", "$", "€", "¥", "£"] {
            if self.rest().starts_with(cur) {
                self.pos += cur.len();
                break;
            }
        }
        let b = self.b;
        let d0 = self.pos;
        while self.pos < b.len() && b[self.pos].is_ascii_digit() {
            self.pos += 1;
        }
        if self.pos == d0 {
            self.pos = st;
            return Err("expected number".into());
        }
        let mut grouped = false;
        // Thousands groups: ",ddd" not followed by another digit; lead group ≤ 3 digits.
        if self.pos - d0 <= 3 {
            while self.pos + 4 <= b.len()
                && b[self.pos] == b','
                && b[self.pos + 1..self.pos + 4].iter().all(u8::is_ascii_digit)
                && !b.get(self.pos + 4).is_some_and(u8::is_ascii_digit)
            {
                grouped = true;
                self.pos += 4;
            }
        }
        let mut decimals = 0u32;
        if self.pos + 1 < b.len() && b[self.pos] == b'.' && b[self.pos + 1].is_ascii_digit() {
            self.pos += 1;
            while self.pos < b.len() && b[self.pos].is_ascii_digit() {
                self.pos += 1;
                decimals += 1;
            }
        }
        let digits: String = self.s[d0..self.pos].chars().filter(|c| *c != ',').collect();
        let value: f64 = digits.parse().map_err(|_| "bad number".to_string())?;
        if !value.is_finite() {
            return Err("non-finite".into());
        }
        if self.b.get(self.pos) == Some(&b'%') {
            self.pos += 1;
        }
        Ok(CalcValue {
            value,
            decimals: decimals.min(10),
            grouped,
        })
    }
}

fn merge(a: CalcValue, b: CalcValue, value: f64, extra_dec: u32) -> CalcValue {
    CalcValue {
        value,
        decimals: a.decimals.max(b.decimals).max(extra_dec).min(10),
        grouped: a.grouped || b.grouped,
    }
}

/// Fixed-point formatting (round half away from zero), optional thousands grouping.
pub fn format_number(value: f64, decimals: u32, grouped: bool) -> String {
    let f = 10f64.powi(decimals as i32);
    let r = (value * f).round() / f;
    let r = if r == 0.0 { 0.0 } else { r }; // no "-0"
    let s = format!("{:.*}", decimals as usize, r);
    if !grouped {
        return s;
    }
    let (sign, body) = s.strip_prefix('-').map_or(("", s.as_str()), |b| ("-", b));
    let (int, frac) = body
        .split_once('.')
        .map_or((body, None), |(i, f)| (i, Some(f)));
    let mut g = String::with_capacity(int.len() + int.len() / 3);
    for (k, ch) in int.chars().enumerate() {
        if k > 0 && (int.len() - k) % 3 == 0 {
            g.push(',');
        }
        g.push(ch);
    }
    match frac {
        Some(fr) => format!("{sign}{g}.{fr}"),
        None => format!("{sign}{g}"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn guides_preserve_ink_and_unmarked_rows() {
        let mut rgb = vec![255u8; 40 * 2 * 3];
        rgb[12..15].copy_from_slice(&[10, 20, 30]);
        grid(&mut rgb, 2, 40);
        assert_eq!(&rgb[12..15], &[10, 20, 30]);
        assert_eq!(&rgb[15..18], &[223, 239, 255]);
        assert_eq!(&rgb[18..24], &[255; 6]);
    }

    #[test]
    fn eval_basic_grammar_and_formatting() {
        assert_eq!(eval_expr("=5754+1471+675").unwrap().format(), "7900");
        assert_eq!(eval_expr("38,800 + 3,880").unwrap().format(), "42,680");
        assert_eq!(eval_expr("(2+3)*4 - 10/4").unwrap().format(), "17.50");
        assert_eq!(eval_expr("-1,329.90 + 1,000").unwrap().format(), "-329.90");
        assert_eq!(eval_expr("₩1,000 × 3").unwrap().format(), "3,000");
        assert_eq!(eval_expr("count(-3.2, -1.5, -0.7)").unwrap().format(), "3");
        assert_eq!(eval_expr("sum(1,234.5, 100)").unwrap().format(), "1,334.5");
        assert_eq!(eval_expr("avg(12, 15, 18)").unwrap().format(), "15.00");
        assert_eq!(
            eval_expr("max(4.6%, -110.5%, 12.25%)").unwrap().format(),
            "12.25"
        );
        assert_eq!(eval_expr("round(10/3, 1)").unwrap().format(), "3.3");
        assert_eq!(eval_expr("895.0+89.5+0.5").unwrap().format(), "985.0");
        assert_eq!(eval_expr("count(사과, 배, 포도)").unwrap().format(), "3");
        assert!(eval_expr("count(사과, , 포도)").is_err());
        assert!(eval_expr("1/0").is_err());
        assert!(eval_expr(&format!("{}1", "-".repeat(10000))).is_err());
        assert_eq!(eval_expr("1.2 * 1.2").unwrap().format(), "1.44");
        assert_eq!(rewrite_calc("=2+3/0").text, "=2+3/0");
        assert!(eval_expr("foo(1)").is_err());
        assert!(eval_expr("1 + ").is_err());
        // Float noise is rounded away to literal precision (18 two-decimal values).
        let many = (0..18)
            .map(|k| format!("{}.{:02}", 1000 + k * 37, (k * 13) % 100))
            .collect::<Vec<_>>()
            .join("+");
        let exact: i64 = (0..18)
            .map(|k| (1000 + k * 37) as i64 * 100 + ((k * 13) % 100) as i64)
            .sum();
        assert_eq!(
            eval_expr(&many).unwrap().format(),
            format!("{}.{:02}", exact / 100, exact % 100)
        );
    }

    #[test]
    fn rewrite_explicit_expressions_keep_result_first() {
        let r = rewrite_calc(
            r#"{"answers":{"q1":"=5754+1471+675","q2":"China 합계 =5754+298+1226 TWh","q3":"교대역"}}"#,
        );
        assert_eq!(
            r.text,
            r#"{"answers":{"q1":"7900 (=5754+1471+675)","q2":"China 합계 7278 (=5754+298+1226) TWh","q3":"교대역"}}"#
        );
        assert_eq!(r.evaluated(), 2);
        // Bare JSON value (outside quotes) becomes a quoted string.
        let j = rewrite_calc(r#"{"q1": =count(-1, -2, -3), "q2": "x"}"#);
        assert_eq!(j.text, r#"{"q1": "3 (=count(-1, -2, -3))", "q2": "x"}"#);
        // No operator → untouched; comparisons untouched.
        let n = rewrite_calc("a = 5, if x >= 3 && y == 2 { z != 1 }");
        assert_eq!(n.text, "a = 5, if x >= 3 && y == 2 { z != 1 }");
        assert!(n.trace.is_empty());
    }

    #[test]
    fn receipt_labels_inside_strings_do_not_create_nested_quotes() {
        let r = rewrite_calc(
            r#"{"q1":"항목 가격 합계: =108.0+198.0, \"요금\": =306.0*0.1","q2": =2+3}"#,
        );
        assert_eq!(
            r.text,
            r#"{"q1":"항목 가격 합계: 306.0 (=108.0+198.0), \"요금\": 30.60 (=306.0*0.1)","q2": "5 (=2+3)"}"#
        );
        assert_eq!(r.evaluated(), 3);
    }

    #[test]
    fn rewrite_checks_and_corrects_written_equations() {
        let ok = rewrite_calc("항목합계 895.0 + 89.5 + 0.5 = 985.0");
        assert_eq!(ok.text, "항목합계 895.0 + 89.5 + 0.5 = 985.0");
        assert_eq!(ok.trace[0].kind, "check_ok");
        let bad = rewrite_calc("\"q2\":\"5754 + 1471 + 675 = 7800 TWh\"");
        assert_eq!(bad.text, "\"q2\":\"5754 + 1471 + 675 = 7900 TWh\"");
        assert_eq!(bad.corrected(), 1);
        let grouped = rewrite_calc("38,800 + 3,880 = ₩42,580원");
        assert_eq!(grouped.text, "38,800 + 3,880 = ₩42,680원");
        let pct = rewrite_calc("4.6% + 1.2% = 5.9%");
        assert_eq!(pct.text, "4.6% + 1.2% = 5.8%");
        // A result that continues an expression is not treated as a result.
        let chain = rewrite_calc("1+2 = 3+4");
        assert_eq!(chain.text, "1+2 = 3+4");
        // Dates / phone numbers are never touched.
        let d = rewrite_calc("시행일 2026-01-11, 전화 02-000-1100");
        assert_eq!(d.text, "시행일 2026-01-11, 전화 02-000-1100");
    }

    #[test]
    fn format_number_grouping_and_sign() {
        assert_eq!(format_number(221741.43, 2, true), "221,741.43");
        assert_eq!(format_number(-1234567.0, 0, true), "-1,234,567");
        assert_eq!(format_number(-0.001, 2, false), "0.00");
        assert_eq!(format_number(999.0, 0, true), "999");
    }
}
