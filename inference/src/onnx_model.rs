//! ONNX 真实推理：加载训练侧导出的 model.onnx + tokenizer.json，实现 `Predictor` trait。
//!
//! 输入：input_ids / attention_mask / token_type_ids（int64，[1, seq]）
//! 输出：logits（f32）→ softmax → 按分数降序的候选列表。
//! 调用侧（server）已用 spawn_blocking 包裹，本模块全部为同步 CPU 计算。
//!
//! `ort` 使用 `load-dynamic`：运行时加载 onnxruntime.dll（随仓库 lib/ 分发，
//! 取自 Python onnxruntime 包的 capi 目录）。

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, OnceLock};

use ndarray::Array2;
use ort::environment::Environment;
use ort::session::{builder::GraphOptimizationLevel, Session};
use ort::value::Value;
use tokenizers::Tokenizer;

use crate::model::{build_prediction, default_tool, load_labels, load_tool_map, Prediction};
use crate::preprocess::{preprocess_with, PreprocessOptions};

pub struct OnnxPredictor {
    session: Mutex<Session>,
    tokenizer: Tokenizer,
    labels: Vec<String>,
    tools: HashMap<String, String>,
    preprocess_opts: PreprocessOptions,
    input_names: Vec<String>,
    output_name: String,
    version: String,
    max_length: usize,
}

impl OnnxPredictor {
    /// 从导出目录加载：model.onnx + tokenizer.json + labels.json。
    ///
    /// `ort_dylib` 指定 ONNX Runtime 动态库路径（必须显式指定：系统 System32
    /// 里有 Edge 附带的旧版 onnxruntime.dll，默认搜索会命中它）。
    pub fn from_dir(
        model_dir: &Path,
        version: &str,
        max_length: usize,
        ort_dylib: &Path,
        intra_threads: usize,
    ) -> Result<Self, String> {
        // ort 限制每进程只能有一个 Environment：全局复用同一个实例
        let environment = shared_environment(ort_dylib)?;
        let onnx_path = model_dir.join("model.onnx");
        let session = Session::builder(&environment)
            .map_err(|e| format!("ort session builder: {e}"))?
            .with_optimization_level(GraphOptimizationLevel::Level3)
            .map_err(|e| format!("ort optimization: {e}"))?
            .with_intra_threads(intra_threads)
            .map_err(|e| format!("ort threads: {e}"))?
            .commit_from_file(&onnx_path)
            .map_err(|e| format!("cannot load {}: {e}", onnx_path.display()))?;

        let tokenizer_path = model_dir.join("tokenizer.json");
        let tokenizer = Tokenizer::from_file(&tokenizer_path)
            .map_err(|e| format!("cannot load {}: {e}", tokenizer_path.display()))?;

        let input_names: Vec<String> = session
            .inputs()
            .iter()
            .map(|i| i.name().to_string())
            .collect();
        let output_name = session
            .outputs()
            .iter()
            .find(|o| o.name() == "logits")
            .or_else(|| session.outputs().first())
            .map(|o| o.name().to_string())
            .ok_or_else(|| "model has no outputs".to_string())?;

        let labels = load_labels(model_dir)?;

        // manifest.json 里可记录训练时的 max_length，优先于全局环境变量
        let effective_max_len = std::fs::read_to_string(model_dir.join("manifest.json"))
            .ok()
            .and_then(|s| serde_json::from_str::<serde_json::Value>(&s).ok())
            .and_then(|v| v.get("max_length").and_then(|m| m.as_u64()))
            .map(|m| m as usize)
            .filter(|m| *m > 0 && *m <= 512)
            .unwrap_or(max_length);

        Ok(Self {
            session: Mutex::new(session),
            tokenizer,
            labels,
            tools: load_tool_map(model_dir),
            preprocess_opts: PreprocessOptions::from_model_dir(model_dir),
            input_names,
            output_name,
            version: version.to_string(),
            max_length: effective_max_len,
        })
    }

    fn encode(&self, text: &str) -> Result<[Array2<i64>; 3], String> {
        let encoding = self
            .tokenizer
            .encode(text, true)
            .map_err(|e| format!("tokenizer: {e}"))?;
        let seq = encoding.get_ids().len().min(self.max_length);

        let mut input_ids = Array2::<i64>::zeros((1, seq));
        let mut attention = Array2::<i64>::zeros((1, seq));
        let mut token_types = Array2::<i64>::zeros((1, seq));
        for (i, id) in encoding.get_ids().iter().take(seq).enumerate() {
            input_ids[[0, i]] = *id as i64;
            attention[[0, i]] = *encoding.get_attention_mask().get(i).unwrap_or(&0) as i64;
            token_types[[0, i]] = *encoding.get_type_ids().get(i).unwrap_or(&0) as i64;
        }
        Ok([input_ids, attention, token_types])
    }
}

impl crate::model::Predictor for OnnxPredictor {
    fn predict(&self, text: &str) -> Result<Prediction, String> {
        let processed = preprocess_with(text, &self.preprocess_opts);
        let [input_ids, attention, token_types] = self.encode(&processed)?;

        let mut feeds: Vec<(String, Value)> = Vec::with_capacity(self.input_names.len());
        for name in &self.input_names {
            let arr = match name.as_str() {
                "input_ids" => input_ids.clone(),
                "attention_mask" => attention.clone(),
                "token_type_ids" => token_types.clone(),
                other => {
                    return Err(format!(
                        "unsupported model input '{other}' (supported: input_ids, attention_mask, token_type_ids)"
                    ))
                }
            };
            let value: ort::value::DynValue = Value::from_array(arr)
                .map(|v| v.into())
                .map_err(|e| format!("convert input {name}: {e}"))?;
            feeds.push((name.clone(), value));
        }

        let mut session = self.session.lock().map_err(|_| "session poisoned")?;
        let outputs = session
            .run(feeds)
            .map_err(|e| format!("ort run (inputs {:?}): {e}", self.input_names))?;

        let extracted = outputs
            .get(self.output_name.as_str())
            .ok_or_else(|| format!("output '{}' not found in session outputs", self.output_name))?
            .try_extract_tensor::<f32>()
            .map_err(|e| format!("ort extract {}: {e}", self.output_name))?;
        let (_shape, logits) = extracted;
        if logits.is_empty() {
            return Err("ort: empty logits".into());
        }

        let probs = crate::model::softmax(logits);
        Ok(build_prediction(&self.labels, &probs))
    }

    fn version(&self) -> &str {
        &self.version
    }

    fn tool_for(&self, intent: &str) -> Option<String> {
        default_tool(intent, &self.tools)
    }
}

/// 进程级共享的 ONNX Runtime Environment（ort 限制每进程只能有一个）。
fn shared_environment(ort_dylib: &Path) -> Result<Arc<Environment>, String> {
    static ENV: OnceLock<Arc<Environment>> = OnceLock::new();
    if let Some(env) = ENV.get() {
        return Ok(env.clone());
    }
    let env = Arc::new(
        ort::init_from(ort_dylib)
            .map_err(|e| format!("cannot load {}: {e}", ort_dylib.display()))?
            .with_name("intent-inference")
            .build()
            .map_err(|e| format!("ort environment: {e}"))?,
    );
    let _ = ENV.set(env.clone());
    Ok(env)
}

/// 默认 ONNX Runtime DLL 路径：可执行文件旁的 lib/（部署），
/// 回退到 crate 的 lib/（开发/测试）。
pub fn default_ort_dylib() -> PathBuf {
    let name = default_ort_lib_name();
    if let Ok(exe) = std::env::current_exe() {
        let candidate = exe.parent().unwrap().join("lib").join(name);
        if candidate.exists() {
            return candidate;
        }
    }
    Path::new(env!("CARGO_MANIFEST_DIR")).join("lib").join(name)
}

fn default_ort_lib_name() -> &'static str {
    if cfg!(target_os = "linux") {
        "libonnxruntime.so"
    } else if cfg!(target_os = "macos") {
        "libonnxruntime.dylib"
    } else {
        "onnxruntime.dll"
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::Predictor;

    fn export_dir() -> PathBuf {
        Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("..")
            .join("training")
            .join("exports")
            .join("intent-2027.01.01")
    }

    #[test]
    fn onnx_predictor_loads_and_predicts_weather() {
        let dir = export_dir();
        if !dir.join("model.onnx").exists() {
            eprintln!("skip: export dir not present");
            return;
        }
        let p = OnnxPredictor::from_dir(&dir, "intent-2027.01.01", 64, &default_ort_dylib(), 4)
            .unwrap();
        let out = p.predict("明天北京会下雨吗").unwrap();
        assert_eq!(out.candidates[0].intent, "weather.query", "{out:?}");
    }

    #[test]
    fn onnx_predictor_returns_all_classes() {
        let dir = export_dir();
        if !dir.join("model.onnx").exists() {
            eprintln!("skip: export dir not present");
            return;
        }
        let p = OnnxPredictor::from_dir(&dir, "intent-2027.01.01", 64, &default_ort_dylib(), 4)
            .unwrap();
        let out = p.predict("嗯嗯随便说说看看").unwrap();
        assert!(out.candidates[0].score < 1.0);
        assert_eq!(out.candidates.len(), 6);
    }
}
