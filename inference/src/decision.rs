//! 决策层：阈值、margin、拒识 / 澄清判定。

use crate::model::Candidate;

#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize)]
#[serde(rename_all = "lowercase")]
pub enum Decision {
    Accept,
    Clarify,
    Fallback,
}

impl Decision {
    pub fn as_str(&self) -> &'static str {
        match self {
            Decision::Accept => "accept",
            Decision::Clarify => "clarify",
            Decision::Fallback => "fallback",
        }
    }
}

#[derive(Debug, Clone, Copy)]
pub struct Thresholds {
    pub accept: f32,
    pub margin: f32,
}

impl Default for Thresholds {
    fn default() -> Self {
        Self {
            accept: 0.85,
            margin: 0.10,
        }
    }
}

pub const TOP_K_MIN: usize = 1;
pub const TOP_K_MAX: usize = 10;

/// 请求的 top_k 归一化：缺省用默认值，越界夹到 [TOP_K_MIN, TOP_K_MAX]。
pub fn clamp_top_k(top_k: Option<usize>, default: usize) -> usize {
    top_k.unwrap_or(default).clamp(TOP_K_MIN, TOP_K_MAX)
}

/// 决策规则（与企划 4.3 一致）：
/// - 最高分 < accept 阈值 → fallback（未知 / 兜底）
/// - 最高分 ≥ accept 阈值，但 top1 - top2 < margin → clarify（歧义，需澄清）
/// - 否则 accept
pub fn decide(candidates: &[Candidate], thresholds: Thresholds) -> Decision {
    let Some(top) = candidates.first() else {
        return Decision::Fallback;
    };
    if top.score < thresholds.accept {
        return Decision::Fallback;
    }
    if candidates.len() > 1 && (top.score - candidates[1].score) < thresholds.margin {
        return Decision::Clarify;
    }
    Decision::Accept
}

/// 多段决策汇总：任一段 fallback → fallback；全 accept → accept；其余 → clarify。
pub fn aggregate_decisions(segments: &[Decision]) -> Decision {
    if segments.is_empty() {
        return Decision::Fallback;
    }
    if segments.contains(&Decision::Fallback) {
        return Decision::Fallback;
    }
    if segments.iter().all(|d| *d == Decision::Accept) {
        return Decision::Accept;
    }
    Decision::Clarify
}

#[cfg(test)]
mod tests {
    use super::*;

    fn c(scores: &[(&str, f32)]) -> Vec<Candidate> {
        scores
            .iter()
            .map(|(i, s)| Candidate {
                intent: (*i).to_string(),
                score: *s,
            })
            .collect()
    }

    const T: Thresholds = Thresholds {
        accept: 0.85,
        margin: 0.10,
    };

    #[test]
    fn high_confidence_accept() {
        assert_eq!(decide(&c(&[("a", 0.95), ("b", 0.03)]), T), Decision::Accept);
    }

    #[test]
    fn low_confidence_fallback() {
        assert_eq!(
            decide(&c(&[("a", 0.60), ("b", 0.30)]), T),
            Decision::Fallback
        );
    }

    #[test]
    fn close_runners_clarify() {
        assert_eq!(
            decide(&c(&[("a", 0.90), ("b", 0.85)]), T),
            Decision::Clarify
        );
    }

    #[test]
    fn single_candidate_accepts() {
        assert_eq!(decide(&c(&[("a", 0.9)]), T), Decision::Accept);
    }

    #[test]
    fn empty_is_fallback() {
        assert_eq!(decide(&[], T), Decision::Fallback);
    }

    #[test]
    fn aggregate_fallback_wins() {
        use Decision::{Accept, Clarify, Fallback};
        assert_eq!(aggregate_decisions(&[Accept, Fallback]), Fallback);
        assert_eq!(aggregate_decisions(&[Accept, Accept]), Accept);
        assert_eq!(aggregate_decisions(&[Accept, Clarify]), Clarify);
        assert_eq!(aggregate_decisions(&[]), Fallback);
    }
}
