//! 模型加载与推理。
//!
//! 首期用可插拔的 `Predictor` trait 抽象；默认提供 `RulePredictor`（关键词打分，
//! 无外部模型依赖时跑通服务与契约测试）。正式版用 ONNX Runtime 实现同一 trait。

use std::collections::HashMap;
use std::path::Path;

use serde::Deserialize;

use crate::preprocess::preprocess;

/// 单个候选（意图 ID + 概率）。
#[derive(Debug, Clone, PartialEq, serde::Serialize)]
pub struct Candidate {
    pub intent: String,
    pub score: f32,
}

#[derive(Debug, Clone)]
pub struct Prediction {
    pub candidates: Vec<Candidate>,
}

/// 推理后端抽象：输入原文，输出按分数降序的候选列表。
pub trait Predictor: Send + Sync {
    fn predict(&self, text: &str) -> Result<Prediction, String>;
    /// 模型版本号（写入响应）。
    fn version(&self) -> &str;
    /// 意图对应的工具名：fallback 类为 None，其余查 tool_map，缺省回退 `.` → `_`。
    fn tool_for(&self, intent: &str) -> Option<String> {
        default_tool(intent, &HashMap::new())
    }
}

pub fn default_tool(intent: &str, tools: &HashMap<String, String>) -> Option<String> {
    if intent.starts_with("fallback.") {
        return None;
    }
    if let Some(tool) = tools.get(intent).filter(|t| !t.is_empty()) {
        return Some(tool.clone());
    }
    Some(intent.replace('.', "_"))
}

/// 从模型目录读取工具映射：manifest.json.tool_map → labels.json 中各项 tool → tool_map.json（优先级递增）。
pub fn load_tool_map(model_dir: &Path) -> HashMap<String, String> {
    let mut out = HashMap::new();

    if let Ok(raw) = std::fs::read_to_string(model_dir.join("manifest.json")) {
        if let Ok(v) = serde_json::from_str::<serde_json::Value>(&raw) {
            if let Some(obj) = v.get("tool_map").and_then(|t| t.as_object()) {
                for (k, val) in obj {
                    if let Some(s) = val.as_str() {
                        out.insert(k.clone(), s.to_string());
                    }
                }
            }
        }
    }

    if let Ok(raw) = std::fs::read_to_string(model_dir.join("labels.json")) {
        if let Ok(v) = serde_json::from_str::<serde_json::Value>(&raw) {
            let list = v
                .get("intents")
                .and_then(|i| i.as_array())
                .or_else(|| v.as_array());
            if let Some(items) = list {
                for item in items {
                    if let (Some(id), Some(tool)) = (
                        item.get("id").and_then(|x| x.as_str()),
                        item.get("tool").and_then(|x| x.as_str()),
                    ) {
                        out.insert(id.to_string(), tool.to_string());
                    }
                }
            }
        }
    }

    if let Ok(raw) = std::fs::read_to_string(model_dir.join("tool_map.json")) {
        if let Ok(map) = serde_json::from_str::<HashMap<String, String>>(&raw) {
            for (k, v) in map {
                out.insert(k, v);
            }
        }
    }

    out
}

/// 从 labels.json 文件读取标签（支持 {"intents": [{"id": ...}]} 与纯数组）。
pub fn load_labels_file(path: &Path) -> Result<Vec<String>, String> {
    let raw = std::fs::read_to_string(path)
        .map_err(|e| format!("cannot read {}: {e}", path.display()))?;
    let value: serde_json::Value =
        serde_json::from_str(&raw).map_err(|e| format!("invalid {}: {e}", path.display()))?;
    let intents = value
        .get("intents")
        .and_then(|v| v.as_array())
        .or_else(|| value.as_array())
        .ok_or_else(|| format!("{}: no intents array", path.display()))?;
    let mut out = Vec::with_capacity(intents.len());
    for item in intents {
        let id = item
            .as_str()
            .or_else(|| item.get("id").and_then(|v| v.as_str()))
            .ok_or_else(|| format!("{}: invalid intent entry", path.display()))?;
        out.push(id.to_string());
    }
    if out.is_empty() {
        return Err(format!("{}: empty label table", path.display()));
    }
    Ok(out)
}

/// 从导出目录读取 labels.json。
pub fn load_labels(model_dir: &Path) -> Result<Vec<String>, String> {
    load_labels_file(&model_dir.join("labels.json"))
}

/// 关键词规则预测器：每个意图一组关键词，命中率 → softmax 概率。
/// 仅用于跑通服务与契约测试，正式模型请替换为 ONNX Predictor。
pub struct RulePredictor {
    labels: Vec<String>,
    keywords: HashMap<String, Vec<String>>,
    tools: HashMap<String, String>,
    version: String,
}

#[derive(Debug, Deserialize)]
struct RuleFile {
    #[serde(default)]
    rules: HashMap<String, Vec<String>>,
}

impl RulePredictor {
    /// 从标签表 + 规则文件构造（示例数据 / 导出产物）。
    pub fn from_files(
        labels_path: &Path,
        rules_path: &Path,
        version: &str,
    ) -> Result<Self, String> {
        let labels = load_labels_file(labels_path)?;
        let raw = std::fs::read_to_string(rules_path)
            .map_err(|e| format!("cannot read {}: {e}", rules_path.display()))?;
        let parsed: RuleFile = serde_json::from_str(&raw)
            .map_err(|e| format!("invalid {}: {e}", rules_path.display()))?;
        Ok(Self {
            tools: load_tool_map(labels_path.parent().unwrap_or(Path::new("."))),
            labels,
            keywords: parsed.rules,
            version: version.to_string(),
        })
    }

    /// 从模型目录构造：labels.json 必须存在，rules.json 可选（缺失时无关键词规则）。
    pub fn from_dir(model_dir: &Path, version: &str) -> Result<Self, String> {
        let labels = load_labels(model_dir)?;
        let rules_path = model_dir.join("rules.json");
        let keywords = if rules_path.exists() {
            let raw = std::fs::read_to_string(&rules_path)
                .map_err(|e| format!("cannot read {}: {e}", rules_path.display()))?;
            let parsed: RuleFile = serde_json::from_str(&raw)
                .map_err(|e| format!("invalid {}: {e}", rules_path.display()))?;
            parsed.rules
        } else {
            HashMap::new()
        };
        Ok(Self {
            tools: load_tool_map(model_dir),
            labels,
            keywords,
            version: version.to_string(),
        })
    }

    fn hit_ratio(&self, intent: &str, text: &str) -> f32 {
        match self.keywords.get(intent) {
            Some(words) if !words.is_empty() => {
                let hits = words.iter().filter(|w| text.contains(w.as_str())).count();
                hits as f32 / words.len() as f32
            }
            _ => 0.0,
        }
    }
}

/// 由标签表 + 概率构建按分数降序的 Prediction（两个 predictor 共用）。
pub fn build_prediction(labels: &[String], probs: &[f32]) -> Prediction {
    let mut candidates: Vec<Candidate> = labels
        .iter()
        .zip(probs)
        .map(|(intent, score)| Candidate {
            intent: intent.clone(),
            score: round4(*score),
        })
        .collect();
    candidates.sort_by(|a, b| {
        b.score
            .partial_cmp(&a.score)
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    Prediction { candidates }
}

impl Predictor for RulePredictor {
    fn predict(&self, text: &str) -> Result<Prediction, String> {
        let processed = preprocess(text);
        // 占位打分：命中任何关键词给 4.0，命中率再做小幅加成；无命中记 0（→ fallback）。
        let scaled: Vec<f32> = self
            .labels
            .iter()
            .map(|intent| {
                let r = self.hit_ratio(intent, &processed);
                if r > 0.0 {
                    4.0 + r
                } else {
                    0.0
                }
            })
            .collect();
        let probs = softmax(&scaled);
        Ok(build_prediction(&self.labels, &probs))
    }

    fn version(&self) -> &str {
        &self.version
    }

    fn tool_for(&self, intent: &str) -> Option<String> {
        default_tool(intent, &self.tools)
    }
}

pub fn round4(v: f32) -> f32 {
    (v * 10_000.0).round() / 10_000.0
}

/// Softmax：原始分数 → 概率（数值稳定）。
pub fn softmax(scores: &[f32]) -> Vec<f32> {
    if scores.is_empty() {
        return Vec::new();
    }
    let max = scores.iter().cloned().fold(f32::MIN, f32::max);
    let exp: Vec<f32> = scores.iter().map(|s| (s - max).exp()).collect();
    let sum: f32 = exp.iter().sum();
    exp.into_iter().map(|e| e / sum).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn softmax_sums_to_one() {
        let p = softmax(&[1.0, 2.0, 3.0]);
        let sum: f32 = p.iter().sum();
        assert!((sum - 1.0).abs() < 1e-5);
        assert!(p[2] > p[0]);
    }

    fn demo_dir() -> std::path::PathBuf {
        std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("..")
            .join("training")
            .join("data")
    }

    #[test]
    fn rule_predictor_ranks_weather_first() {
        let dir = demo_dir();
        let p =
            RulePredictor::from_files(&dir.join("labels.json"), &dir.join("rules.json"), "test")
                .unwrap();
        let out = p.predict("明天会下雨吗").unwrap();
        assert_eq!(out.candidates[0].intent, "weather.query");
        assert!(out.candidates[0].score > 0.9);
    }

    #[test]
    fn unknown_text_falls_back_to_low_scores() {
        let dir = demo_dir();
        let p =
            RulePredictor::from_files(&dir.join("labels.json"), &dir.join("rules.json"), "test")
                .unwrap();
        let out = p.predict("今天适合做什么").unwrap();
        assert!(out.candidates[0].score < 0.85, "{:?}", out.candidates);
    }

    #[test]
    fn missing_labels_is_error() {
        let dir = demo_dir().join("does-not-exist");
        assert!(load_labels(&dir).is_err());
    }
}
