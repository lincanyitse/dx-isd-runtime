//! 预处理结果与槽位抽取：规则必须与 training/src/intent_training/preprocessing.py 保持一致。
//!
//! 流水线（一次线性扫描，不做多次字符串替换）：
//!   NFKC 近似（全角 ASCII → 半角、全角空格 → 空格）→ 小写 → 去 emoji → 压缩空白
//!   → 按顺序占位符替换：phone → url → order_id → amount
//!
//! 说明：Rust `regex` 不支持 lookaround，因此边界（数字/字母前后）在匹配回调里手工检查。
//! 槽位抽取（slot_spans）基于同一组正则与边界规则。

use std::collections::HashMap;
use std::sync::{Mutex, OnceLock};

use regex::Regex;
use serde::{Deserialize, Serialize};

const EMOJI_PATTERN: &str = r"[\x{1F300}-\x{1FAFF}\x{2600}-\x{27BF}\x{FE0F}]";
const PHONE_PATTERN: &str = r"1[3-9][0-9]{9}";
const URL_PATTERN: &str = r"https?://[^\s\u4e00-\u9fff]+";
const ORDER_ID_PATTERN: &str = r"[A-Za-z]{0,3}[0-9]{10,}";
const AMOUNT_PATTERN: &str = r"[0-9]+(?:\.[0-9]+)?\s*元";

struct Patterns {
    emoji: Regex,
    phone: Regex,
    url: Regex,
    order_id: Regex,
    amount: Regex,
}

fn patterns() -> &'static Patterns {
    static PATTERNS: OnceLock<Patterns> = OnceLock::new();
    PATTERNS.get_or_init(|| Patterns {
        emoji: Regex::new(EMOJI_PATTERN).expect("emoji regex"),
        phone: Regex::new(PHONE_PATTERN).expect("phone regex"),
        url: Regex::new(URL_PATTERN).expect("url regex"),
        order_id: Regex::new(ORDER_ID_PATTERN).expect("order_id regex"),
        amount: Regex::new(AMOUNT_PATTERN).expect("amount regex"),
    })
}

/// 槽位（原文字符偏移；`start`/`end` 为字符下标，`text` 为原文片段）。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Slot {
    pub slot: String,
    pub text: String,
    pub start: usize,
    pub end: usize,
}

/// 按 agent 配置的槽位抽取规则：`pattern` 可写内置类型（phone/url/order_id/amount）或正则表达式。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SlotRule {
    pub name: String,
    pub pattern: String,
}

fn resolve_pattern(pat: &str) -> String {
    match pat {
        "phone" => PHONE_PATTERN.to_string(),
        "url" => URL_PATTERN.to_string(),
        "order_id" => ORDER_ID_PATTERN.to_string(),
        "amount" => AMOUNT_PATTERN.to_string(),
        other => other.to_string(),
    }
}

pub fn validate_slot_rules(rules: &[SlotRule]) -> Result<(), String> {
    if rules.len() > 50 {
        return Err("at most 50 slot rules per agent".into());
    }
    for r in rules {
        if r.name.trim().is_empty() || r.name.len() > 64 {
            return Err(format!("invalid slot name {:?}", r.name));
        }
        if r.pattern.trim().is_empty() || r.pattern.len() > 512 {
            return Err(format!("invalid pattern for slot '{}'", r.name));
        }
        let pat = resolve_pattern(&r.pattern);
        Regex::new(&pat).map_err(|e| format!("invalid regex for slot '{}': {e}", r.name))?;
    }
    Ok(())
}

fn compiled_regex(pat: &str) -> Result<Regex, String> {
    static CACHE: OnceLock<Mutex<HashMap<String, Regex>>> = OnceLock::new();
    let cache = CACHE.get_or_init(|| Mutex::new(HashMap::new()));
    if let Some(re) = cache.lock().unwrap().get(pat) {
        return Ok(re.clone());
    }
    let resolved = resolve_pattern(pat);
    let re = Regex::new(&resolved).map_err(|e| format!("invalid regex: {e}"))?;
    cache.lock().unwrap().insert(pat.to_string(), re.clone());
    Ok(re)
}

/// 按给定规则在原文上抽取槽位（不配置规则时不抽取任何槽位）。
pub fn extract_slots(text: &str, rules: &[SlotRule]) -> Vec<Slot> {
    let mut out: Vec<Slot> = Vec::new();
    for rule in rules {
        let Ok(re) = compiled_regex(&rule.pattern) else {
            continue;
        };
        for m in re.find_iter(text) {
            if m.is_empty() {
                continue;
            }
            let (start, end) = (m.start(), m.end());
            let (cs, ce) = (text[..start].chars().count(), text[..end].chars().count());
            if out.iter().any(|s| cs < s.end && ce > s.start) {
                continue;
            }
            out.push(Slot {
                slot: rule.name.clone(),
                text: m.as_str().to_string(),
                start: cs,
                end: ce,
            });
        }
    }
    out.sort_by_key(|s| s.start);
    out
}

/// 预处理的产出：归一化文本 + 原文坐标的槽位。
pub struct Processed {
    pub text: String,
    pub slots: Vec<Slot>,
}

/// 模型级文本预处理配置（来自模型目录的 preprocess.json；字段缺失时沿用默认）。
#[derive(Debug, Clone)]
pub struct PreprocessOptions {
    pub lowercase: bool,
    pub normalize_fullwidth: bool,
    pub collapse_whitespace: bool,
    pub strip_emoji: bool,
    /// None 表示配置文件里没写 placeholders（用默认四项）；Some(空列表) 表示显式不做占位符替换。
    pub placeholders: Option<Vec<String>>,
}

impl Default for PreprocessOptions {
    fn default() -> Self {
        Self {
            lowercase: true,
            normalize_fullwidth: true,
            collapse_whitespace: true,
            strip_emoji: true,
            placeholders: None,
        }
    }
}

impl PreprocessOptions {
    pub fn from_model_dir(dir: &std::path::Path) -> Self {
        let mut opts = Self::default();
        let Ok(raw) = std::fs::read_to_string(dir.join("preprocess.json")) else {
            return opts;
        };
        let Ok(v) = serde_json::from_str::<serde_json::Value>(&raw) else {
            return opts;
        };
        if let Some(b) = v.get("lowercase").and_then(|x| x.as_bool()) {
            opts.lowercase = b;
        }
        if let Some(b) = v.get("normalize_fullwidth").and_then(|x| x.as_bool()) {
            opts.normalize_fullwidth = b;
        }
        if let Some(b) = v.get("collapse_whitespace").and_then(|x| x.as_bool()) {
            opts.collapse_whitespace = b;
        }
        if let Some(b) = v.get("strip_emoji").and_then(|x| x.as_bool()) {
            opts.strip_emoji = b;
        }
        if let Some(obj) = v.get("placeholders").and_then(|x| x.as_object()) {
            let order = ["phone", "url", "order_id", "amount"];
            let mut list: Vec<String> = order
                .iter()
                .filter(|k| obj.contains_key(**k))
                .map(|s| s.to_string())
                .collect();
            for k in obj.keys() {
                if !list.contains(k) {
                    list.push(k.clone());
                }
            }
            opts.placeholders = Some(list);
        }
        opts
    }
}

/// 归一化：按配置做全角转半角 → 小写 → 去 emoji → 压缩空白。
pub fn normalize_with(text: &str, opts: &PreprocessOptions) -> String {
    let p = patterns();
    let step1 = if opts.normalize_fullwidth {
        text.chars()
            .map(|c| match c {
                '\u{3000}' => ' ',
                c if ('\u{FF01}'..='\u{FF5E}').contains(&c) => {
                    char::from_u32(c as u32 - 0xFEE0).unwrap_or(c)
                }
                c => c,
            })
            .collect::<String>()
    } else {
        text.to_string()
    };
    let step2 = if opts.lowercase {
        step1.to_lowercase()
    } else {
        step1
    };
    let step3 = if opts.strip_emoji {
        p.emoji.replace_all(&step2, "").into_owned()
    } else {
        step2
    };
    if opts.collapse_whitespace {
        step3.split_whitespace().collect::<Vec<_>>().join(" ")
    } else {
        step3
    }
}

/// 归一化：NFKC 近似 → 小写 → 去 emoji → 压缩空白。
pub fn normalize(text: &str) -> String {
    normalize_with(text, &PreprocessOptions::default())
}

/// 边界检查替换：仅当匹配两侧都不与 boundary 字符相邻时替换。
fn replace_bounded(text: &str, re: &Regex, token: &str, boundary: fn(char) -> bool) -> String {
    let mut out = String::with_capacity(text.len());
    let mut last = 0usize;
    for m in re.find_iter(text) {
        let (start, end) = (m.start(), m.end());
        let before = text[..start].chars().next_back();
        let after = text[end..].chars().next();
        let ok = before.is_none_or(|c| !boundary(c)) && after.is_none_or(|c| !boundary(c));
        if !ok {
            continue;
        }
        out.push_str(&text[last..start]);
        out.push_str(token);
        last = end;
    }
    out.push_str(&text[last..]);
    out
}

/// 归一化 → 占位符替换（默认规则，与 Python `preprocess` 等价）。
pub fn preprocess(text: &str) -> String {
    preprocess_with(text, &PreprocessOptions::default())
}

/// 按 PreprocessOptions 做预处理（供加载了 preprocess.json 的模型使用）。
pub fn preprocess_with(text: &str, opts: &PreprocessOptions) -> String {
    let p = patterns();
    let mut out = normalize_with(text, opts);
    let default_keys = ["phone", "url", "order_id", "amount"];
    let keys: Vec<&str> = match &opts.placeholders {
        Some(list) => list.iter().map(|s| s.as_str()).collect(),
        None => default_keys.to_vec(),
    };
    for key in keys {
        match key {
            "phone" => out = replace_bounded(&out, &p.phone, "<phone>", |c| c.is_ascii_digit()),
            "url" => out = p.url.replace_all(&out, "<url>").into_owned(),
            "order_id" => {
                out = replace_bounded(&out, &p.order_id, "<order_id>", |c| {
                    c.is_ascii_alphanumeric()
                })
            }
            "amount" => out = p.amount.replace_all(&out, "<amount>").into_owned(),
            _ => {}
        }
    }
    out
}

/// 预处理 + 槽位抽取（一次调用；槽位为原文坐标的字符偏移）。
pub fn process(text: &str) -> Processed {
    Processed {
        text: preprocess(text),
        slots: slot_spans(text),
    }
}

/// 规则版槽位抽取：按与 preprocess 相同的顺序与边界规则找占位符片段。
/// 同一区间只保留先出现的槽位（phone 优先于 order_id），避免同一片段被重复标注。
pub fn slot_spans(text: &str) -> Vec<Slot> {
    let p = patterns();
    let mut out: Vec<Slot> = Vec::new();
    for (slot, re, boundary) in [
        ("phone", &p.phone, is_digit as fn(char) -> bool),
        ("url", &p.url, is_never as fn(char) -> bool),
        ("order_id", &p.order_id, is_alnum as fn(char) -> bool),
        ("amount", &p.amount, is_never as fn(char) -> bool),
    ] {
        for m in re.find_iter(text) {
            let (start, end) = (m.start(), m.end());
            if !boundary_ok(text, start, end, boundary) {
                continue;
            }
            let (cs, ce) = (text[..start].chars().count(), text[..end].chars().count());
            if out.iter().any(|s| s.start == cs && s.end == ce) {
                continue;
            }
            out.push(Slot {
                slot: slot.to_string(),
                text: m.as_str().to_string(),
                start: cs,
                end: ce,
            });
        }
    }
    out.sort_by_key(|s| s.start);
    out
}

fn is_digit(c: char) -> bool {
    c.is_ascii_digit()
}

fn is_alnum(c: char) -> bool {
    c.is_ascii_alphanumeric()
}

fn is_never(_: char) -> bool {
    false
}

fn boundary_ok(text: &str, start: usize, end: usize, boundary: fn(char) -> bool) -> bool {
    let before = text[..start].chars().next_back();
    let after = text[end..].chars().next();
    before.is_none_or(|c| !boundary(c)) && after.is_none_or(|c| !boundary(c))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn normalizes_fullwidth_and_whitespace() {
        assert_eq!(normalize("ＡＢＣ　１２３"), "abc 123");
        assert_eq!(normalize("  你好  世界  "), "你好 世界");
    }

    #[test]
    fn masks_phone_before_order_id() {
        let out = preprocess("手机号 13812345678，订单号 20261231001234，金额 99元");
        assert!(out.contains("<phone>"), "{out}");
        assert!(out.contains("<order_id>"), "{out}");
        assert!(out.contains("<amount>"), "{out}");
        assert!(!out.contains("13812345678"));
    }

    #[test]
    fn is_idempotent() {
        let once = preprocess("请帮我退掉订单 20261231001234");
        assert_eq!(preprocess(&once), once);
    }

    #[test]
    fn does_not_mask_inside_longer_digit_run() {
        // 12 位数字不是手机号，应被识别为 order_id 而不是 phone
        let out = preprocess("单号 202612310012");
        assert!(out.contains("<order_id>"), "{out}");
        assert!(!out.contains("<phone>"), "{out}");
    }

    #[test]
    fn slot_spans_respect_boundaries_and_char_offsets() {
        let text = "退订单 20261231001234，手机 13812345678";
        let out = slot_spans(text);
        assert_eq!(out.len(), 2, "{out:?}");
        let order = out.iter().find(|s| s.slot == "order_id").unwrap();
        assert_eq!(order.text, "20261231001234");
        let chars: Vec<char> = text.chars().collect();
        let slice: String = chars[order.start..order.end].iter().collect();
        assert_eq!(slice, order.text);
        assert!(out
            .iter()
            .all(|s| s.slot != "phone" || s.text == "13812345678"));
        assert_eq!(out.iter().filter(|s| s.slot == "phone").count(), 1);
    }
}

#[cfg(test)]
mod preprocess_opts_tests {
    use super::*;

    #[test]
    fn default_options_match_legacy_preprocess() {
        let s = "联系电话：１３８１２３４５６７８，HELLO 😀  https://a.com";
        assert_eq!(
            preprocess(s),
            preprocess_with(s, &PreprocessOptions::default())
        );
    }

    #[test]
    fn custom_options_disable_lowercase_and_placeholders() {
        let opts = PreprocessOptions {
            lowercase: false,
            placeholders: Some(Vec::new()),
            ..PreprocessOptions::default()
        };
        let out = preprocess_with("Call 13812345678 Now", &opts);
        assert_eq!(out, "Call 13812345678 Now", "{out}");
    }

    #[test]
    fn from_model_dir_reads_json() {
        let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("target/test-tmp/preprocess_json_test");
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(
            dir.join("preprocess.json"),
            r#"{"lowercase":false,"placeholders":{}}"#,
        )
        .unwrap();
        let opts = PreprocessOptions::from_model_dir(&dir);
        assert!(!opts.lowercase);
        assert_eq!(
            preprocess_with("HELLO 13812345678", &opts),
            "HELLO 13812345678"
        );
        std::fs::remove_dir_all(&dir).ok();
    }
}
