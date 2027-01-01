//! 配置：环境变量加载 + 启动时校验。

use std::net::SocketAddr;

use crate::decision::{Thresholds, TOP_K_MAX, TOP_K_MIN};

#[derive(Debug, Clone)]
pub struct Config {
    pub addr: SocketAddr,
    pub model_dir: String,
    pub model_version: String,
    pub thresholds: Thresholds,
    pub top_k: usize,
    pub max_body_bytes: usize,
    /// ONNX Runtime 动态库路径（仅 ONNX 模式使用）。
    pub ort_dylib: String,
    /// ONNX 模式 tokenizer 截断长度。
    pub tokenizer_max_length: usize,
    /// ONNX 模式 session intra-op 线程数。
    pub intra_threads: usize,
    /// agent 本地数据与模型记录目录
    pub data_root: std::path::PathBuf,
    /// 可选：training/src 路径，设置后启用进程内 Python 训练器
    pub training_src: Option<std::path::PathBuf>,
    pub hf_home: std::path::PathBuf,
    pub python_home: std::path::PathBuf,
    pub python_site: Option<String>,
    /// 按 model_version 指定的非激活模型内存缓存上限（LRU 淘汰）。
    pub model_cache_max: usize,
}

impl Config {
    /// 从环境变量读取，缺省使用安全默认值。
    pub fn from_env() -> Result<Self, String> {
        let defaults = Thresholds::default();
        let addr: SocketAddr = env_or("INFERENCE_ADDR", "0.0.0.0:8080")
            .parse()
            .map_err(|e| format!("invalid INFERENCE_ADDR: {e}"))?;
        let accept_threshold = parse_f32("INFERENCE_ACCEPT_THRESHOLD", defaults.accept)?;
        let margin_threshold = parse_f32("INFERENCE_MARGIN_THRESHOLD", defaults.margin)?;
        let top_k = env_or("INFERENCE_TOP_K", "3")
            .parse::<usize>()
            .map_err(|e| format!("invalid INFERENCE_TOP_K: {e}"))?;
        let max_body_bytes = env_or("INFERENCE_MAX_BODY_BYTES", "8388608")
            .parse::<usize>()
            .map_err(|e| format!("invalid INFERENCE_MAX_BODY_BYTES: {e}"))?;
        let tokenizer_max_length = env_or("INFERENCE_TOKENIZER_MAX_LENGTH", "64")
            .parse::<usize>()
            .map_err(|e| format!("invalid INFERENCE_TOKENIZER_MAX_LENGTH: {e}"))?;
        let intra_threads = env_or("INFERENCE_INTRA_THREADS", "4")
            .parse::<usize>()
            .map_err(|e| format!("invalid INFERENCE_INTRA_THREADS: {e}"))?;
        let ort_dylib = env_or(
            "INFERENCE_ORT_DYLIB",
            &crate::onnx_model::default_ort_dylib().display().to_string(),
        );

        let training_src = std::env::var("INFERENCE_TRAINING_SRC")
            .ok()
            .map(std::path::PathBuf::from);
        let data_root =
            std::path::PathBuf::from(env_or("INFERENCE_DATA_ROOT", "target/agent-data"));
        let hf_home = std::path::PathBuf::from(env_or("INFERENCE_HF_HOME", "target/hf-cache"));
        let python_home = std::env::var("INFERENCE_PYTHON_HOME")
            .ok()
            .map(std::path::PathBuf::from)
            .or_else(|| {
                std::env::var("PYTHONHOME")
                    .ok()
                    .map(std::path::PathBuf::from)
            })
            .unwrap_or_else(|| std::path::PathBuf::from("target/pyhome"));

        let cfg = Self {
            addr,
            model_dir: env_or("INFERENCE_MODEL_DIR", "exports/latest"),
            model_version: env_or("INFERENCE_MODEL_VERSION", "intent-dev"),
            thresholds: Thresholds {
                accept: accept_threshold,
                margin: margin_threshold,
            },
            top_k,
            max_body_bytes,
            ort_dylib,
            tokenizer_max_length,
            intra_threads,
            data_root,
            training_src,
            hf_home,
            python_home,
            python_site: std::env::var("INFERENCE_PYTHON_SITE").ok(),
            model_cache_max: env_or(
                "INFERENCE_MODEL_CACHE_MAX",
                &crate::model_registry::DEFAULT_MODEL_CACHE_MAX.to_string(),
            )
            .parse::<usize>()
            .map_err(|e| format!("invalid INFERENCE_MODEL_CACHE_MAX: {e}"))?,
        };
        cfg.validate()?;
        Ok(cfg)
    }

    pub fn validate(&self) -> Result<(), String> {
        if self.model_version.trim().is_empty() {
            return Err("INFERENCE_MODEL_VERSION must not be empty".into());
        }
        if !(0.0..=1.0).contains(&self.thresholds.accept) {
            return Err("INFERENCE_ACCEPT_THRESHOLD must be in [0, 1]".into());
        }
        if !(0.0..=1.0).contains(&self.thresholds.margin) {
            return Err("INFERENCE_MARGIN_THRESHOLD must be in [0, 1]".into());
        }
        if self.top_k < TOP_K_MIN || self.top_k > TOP_K_MAX {
            return Err(format!(
                "INFERENCE_TOP_K must be in [{TOP_K_MIN}, {TOP_K_MAX}]"
            ));
        }
        if self.max_body_bytes == 0 {
            return Err("INFERENCE_MAX_BODY_BYTES must be > 0".into());
        }
        if self.tokenizer_max_length == 0 || self.tokenizer_max_length > 512 {
            return Err("INFERENCE_TOKENIZER_MAX_LENGTH must be in [1, 512]".into());
        }
        if self.intra_threads == 0 || self.intra_threads > 32 {
            return Err("INFERENCE_INTRA_THREADS must be in [1, 32]".into());
        }
        if self.model_cache_max == 0 || self.model_cache_max > 128 {
            return Err("INFERENCE_MODEL_CACHE_MAX must be in [1, 128]".into());
        }
        Ok(())
    }
}

fn env_or(key: &str, default: &str) -> String {
    std::env::var(key).unwrap_or_else(|_| default.to_string())
}

fn parse_f32(key: &str, default: f32) -> Result<f32, String> {
    env_or(key, &default.to_string())
        .parse::<f32>()
        .map_err(|e| format!("invalid {key}: {e}"))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn base() -> Config {
        Config {
            addr: "127.0.0.1:0".parse().unwrap(),
            model_dir: "exports/latest".into(),
            model_version: "v1".into(),
            thresholds: Thresholds {
                accept: 0.85,
                margin: 0.10,
            },
            top_k: 3,
            max_body_bytes: 65536,
            ort_dylib: "lib/onnxruntime.dll".into(),
            tokenizer_max_length: 64,
            intra_threads: 4,
            data_root: "target/agent-data".into(),
            training_src: None,
            hf_home: "target/hf-cache".into(),
            python_home: "target/pyhome".into(),
            python_site: None,
            model_cache_max: 8,
        }
    }

    #[test]
    fn valid_config_passes() {
        assert!(base().validate().is_ok());
    }

    #[test]
    fn rejects_out_of_range_threshold() {
        let mut c = base();
        c.thresholds.accept = 1.5;
        assert!(c.validate().is_err());
    }

    #[test]
    fn rejects_bad_top_k() {
        let mut c = base();
        c.top_k = 0;
        assert!(c.validate().is_err());
        c.top_k = 11;
        assert!(c.validate().is_err());
        c.top_k = 10;
        assert!(c.validate().is_ok());
    }

    #[test]
    fn default_thresholds_are_sane() {
        let t = Thresholds::default();
        assert!(t.accept > 0.0 && t.accept <= 1.0);
        assert!(t.margin > 0.0 && t.margin < 1.0);
    }

    #[test]
    fn rejects_empty_version() {
        let mut c = base();
        c.model_version = "  ".into();
        assert!(c.validate().is_err());
    }
}
