//! 启动入口：读配置 → 加载模型 → 可选启动进程内 Python 训练器 → 启动 HTTP 服务 → 优雅退出。

use std::path::{Path, PathBuf};
use std::sync::Arc;

use intent_inference::config::Config;
use intent_inference::model::Predictor;
use intent_inference::model_registry::ModelRegistry;
use intent_inference::onnx_model::OnnxPredictor;
use intent_inference::server::{build_router, AppState};
use intent_inference::trainer_embedded::EmbeddedTrainer;
use tokio::net::TcpListener;
use tracing_subscriber::EnvFilter;

#[tokio::main]
async fn main() {
    tracing_subscriber::fmt()
        .with_env_filter(EnvFilter::try_from_default_env().unwrap_or_else(|_| "info".into()))
        .init();

    let cfg = match Config::from_env() {
        Ok(c) => c,
        Err(e) => {
            eprintln!("config error: {e}");
            std::process::exit(2);
        }
    };

    let registry = Arc::new(ModelRegistry::with_cache_capacity(
        &cfg.data_root,
        &cfg.ort_dylib,
        cfg.tokenizer_max_length,
        cfg.intra_threads,
        cfg.model_cache_max,
    ));

    // 启动默认模型（仅当配置了 INFERENCE_MODEL_DIR 且存在 model.onnx），再恢复各 agent 持久化的 active 模型
    match load_default_predictor(&cfg) {
        Ok(Some(p)) => registry.set_default(p),
        Ok(None) => {}
        Err(e) => {
            eprintln!("model load error: {e}");
            std::process::exit(2);
        }
    }
    registry.restore_active();

    // 可选：进程内 Python 训练器（配置了 INFERENCE_TRAINING_SRC 时启用）
    let trainer = match &cfg.training_src {
        Some(training_src) => {
            let src_path = resolve_src(&training_src.to_string_lossy());
            match EmbeddedTrainer::start(
                src_path,
                cfg.hf_home.clone(),
                cfg.python_home.clone(),
                cfg.python_site.clone(),
                registry.clone(),
            ) {
                Ok(t) => {
                    tracing::info!("embedded python trainer started");
                    Some(t)
                }
                Err(e) => {
                    tracing::error!(error = %e, "failed to start embedded trainer (training endpoints disabled)");
                    None
                }
            }
        }
        None => None,
    };
    let state = AppState::with_parts(&cfg, registry, trainer);

    let app = build_router(state, cfg.max_body_bytes);
    let listener = match TcpListener::bind(cfg.addr).await {
        Ok(l) => l,
        Err(e) => {
            eprintln!("cannot bind {}: {e}", cfg.addr);
            std::process::exit(3);
        }
    };
    tracing::info!(addr = %cfg.addr, "inference service listening");

    if let Err(e) = axum::serve(listener, app)
        .with_graceful_shutdown(shutdown_signal())
        .await
    {
        eprintln!("server error: {e}");
        std::process::exit(4);
    }
}

/// 启动默认预测器：仅当 INFERENCE_MODEL_DIR 下存在 model.onnx 时加载；
/// 否则不设置默认模型（无 agent 模型时 predict 返回 503 MODEL_NOT_READY，直到导入或训练模型）。
fn load_default_predictor(cfg: &Config) -> Result<Option<Arc<dyn Predictor>>, String> {
    let dir = Path::new(&cfg.model_dir);
    if dir.join("model.onnx").is_file() {
        let p = OnnxPredictor::from_dir(
            dir,
            &cfg.model_version,
            cfg.tokenizer_max_length,
            Path::new(&cfg.ort_dylib),
            cfg.intra_threads,
        )?;
        tracing::info!(model_dir = %cfg.model_dir, "loaded default ONNX model");
        return Ok(Some(Arc::new(p)));
    }
    tracing::info!("no default model configured; import a model or run training to enable predict");
    Ok(None)
}

fn resolve_src(p: &str) -> PathBuf {
    let pb = PathBuf::from(p);
    if pb.is_absolute() {
        pb
    } else {
        std::env::current_dir().unwrap_or_default().join(pb)
    }
}

async fn shutdown_signal() {
    let ctrl_c = async {
        if let Err(e) = tokio::signal::ctrl_c().await {
            eprintln!("failed to install Ctrl+C handler: {e}");
        }
    };
    #[cfg(unix)]
    let terminate = async {
        if let Ok(mut sig) =
            tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate())
        {
            sig.recv().await;
        }
    };
    #[cfg(not(unix))]
    let terminate = std::future::pending::<()>();
    tokio::select! {
        _ = ctrl_c => {},
        _ = terminate => {},
    }
    tracing::info!("shutdown signal received");
}
