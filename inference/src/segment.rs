//! 分句：multi_segment 模式下把输入切成句子（保留原文偏移）。
//!
//! 切分符：`。！？；!?;\n`（含全角变体）；纯标点 / 空白段丢弃。
//! 偏移为原文 char 下标（与 `preprocess::slot_spans` 的坐标约定一致）。

/// 一句话片段：文本 + 原文 char 偏移 [start, end)。
#[derive(Debug, Clone, PartialEq)]
pub struct SentenceSpan {
    pub text: String,
    pub start: usize,
    pub end: usize,
}

fn is_terminator(c: char) -> bool {
    matches!(c, '。' | '！' | '？' | '；' | '!' | '?' | ';' | '\n' | '\r')
}

/// 按终止符切分；返回非空（去首尾空白）片段。
pub fn split_sentences(text: &str) -> Vec<SentenceSpan> {
    let chars: Vec<char> = text.chars().collect();
    let mut out = Vec::new();
    let mut seg_start: Option<usize> = None;

    for (i, c) in chars.iter().enumerate() {
        if is_terminator(*c) {
            if let Some(s) = seg_start.take() {
                push_span(&chars, s, i, &mut out);
            }
        } else if seg_start.is_none() {
            seg_start = Some(i);
        }
    }
    // 冲刷最后一段（无终止符结尾的输入）
    if let Some(s) = seg_start {
        push_span(&chars, s, chars.len(), &mut out);
    }
    out
}

/// 去掉首尾空白后入列；纯空白段丢弃。
fn push_span(chars: &[char], start: usize, end: usize, out: &mut Vec<SentenceSpan>) {
    let lead = chars[start..end]
        .iter()
        .take_while(|c| c.is_whitespace())
        .count();
    let trail = chars[start..end]
        .iter()
        .rev()
        .take_while(|c| c.is_whitespace())
        .count();
    if lead + trail >= end - start {
        return;
    }
    let (ts, te) = (start + lead, end - trail);
    out.push(SentenceSpan {
        text: chars[ts..te].iter().collect(),
        start: ts,
        end: te,
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn splits_two_chinese_sentences() {
        let spans = split_sentences("今天天气怎么样。顺便看看时间。");
        assert_eq!(spans.len(), 2, "{spans:?}");
        assert_eq!(spans[0].text, "今天天气怎么样");
        assert_eq!(spans[1].text, "顺便看看时间");
        assert_eq!(spans[0].start, 0);
        assert_eq!(spans[0].end, 7);
        assert_eq!(spans[1].start, 8);
        assert_eq!(spans[1].end, 14);
    }

    #[test]
    fn keeps_char_offsets_with_leading_whitespace() {
        let spans = split_sentences("退订单 20261231001234。查天气!");
        assert_eq!(spans.len(), 2, "{spans:?}");
        let chars: Vec<char> = "退订单 20261231001234。查天气".chars().collect();
        for s in &spans {
            let slice: String = chars[s.start..s.end].iter().collect();
            assert_eq!(slice, s.text, "{s:?}");
        }
    }

    #[test]
    fn drops_empty_and_punct_only_segments() {
        assert!(split_sentences("。！？   \n").is_empty());
        assert!(split_sentences("").is_empty());
    }

    #[test]
    fn handles_consecutive_terminators_and_mixed_scripts() {
        let spans = split_sentences("在吗！！好吧；ok! bye?\n再见。");
        let texts: Vec<&str> = spans.iter().map(|s| s.text.as_str()).collect();
        assert_eq!(
            texts,
            vec!["在吗", "好吧", "ok", "bye", "再见"],
            "{spans:?}"
        );
    }

    #[test]
    fn single_sentence_without_terminator() {
        let spans = split_sentences("明天北京会下雨吗");
        assert_eq!(spans.len(), 1);
        assert_eq!(spans[0].text, "明天北京会下雨吗");
        assert_eq!(spans[0].start, 0);
    }
}
