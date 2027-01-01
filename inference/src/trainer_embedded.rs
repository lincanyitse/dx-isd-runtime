//! 进程内 Python 训练执行器（pyo3）：
//!
//! - 单一专用工作线程使用 Python 解释器，训练任务串行消费（mpsc 队列）
//! - 训练完成后调用 ModelRegistry 自动加载并切换模型（闭环）
//! - Python 环境初始化统一交给 Python 侧 `intent_training.embedded.setup`（单一职责点）；
//!   Rust 只在解释器启动前设置 `PYTHONHOME`（必须在首次 with_gil 之前）

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{mpsc, Arc, RwLock};

use pyo3::prelude::*;
use serde::{Deserialize, Serialize};

use crate::model_registry::{epoch_secs, timestamp_now, ModelRegistry};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum RunStatus {
    Queued,
    Running,
    Succeeded,
    Failed,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TrainingRun {
    pub run_id: String,
    pub agent_id: String,
    pub status: RunStatus,
    pub model_version: Option<String>,
    pub metrics: Option<serde_json::Value>,
    pub error: Option<String>,
    pub created_at: String,
    pub updated_at: String,
}

struct TrainJob {
    run_id: String,
    agent_id: String,
    payload: serde_json::Value,
}

#[derive(Clone)]
pub struct EmbeddedTrainer {
    tx: mpsc::Sender<TrainJob>,
    runs: Arc<RwLock<HashMap<String, TrainingRun>>>,
}

fn read_runs(
    m: &Arc<RwLock<HashMap<String, TrainingRun>>>,
) -> std::sync::RwLockReadGuard<'_, HashMap<String, TrainingRun>> {
    m.read().unwrap_or_else(|e| e.into_inner())
}

fn write_runs(
    m: &Arc<RwLock<HashMap<String, TrainingRun>>>,
) -> std::sync::RwLockWriteGuard<'_, HashMap<String, TrainingRun>> {
    m.write().unwrap_or_else(|e| e.into_inner())
}

impl EmbeddedTrainer {
    pub fn start(
        training_src: PathBuf,
        hf_home: PathBuf,
        python_home: PathBuf,
        python_site: Option<String>,
        registry: Arc<ModelRegistry>,
    ) -> Result<Self, String> {
        // 统一转为绝对路径：PYTHONHOME 与 os.add_dll_directory 都不接受不可靠的相对路径
        let python_home = absolutize(&python_home);
        let hf_home = absolutize(&hf_home);
        std::env::set_var("PYTHONHOME", &python_home);
        std::env::set_var("HF_HOME", &hf_home);

        let (tx, rx) = mpsc::channel::<TrainJob>();
        let (init_tx, init_rx) = mpsc::channel::<Result<(), String>>();
        let runs: Arc<RwLock<HashMap<String, TrainingRun>>> = Arc::new(RwLock::new(HashMap::new()));
        let runs_for_thread = runs.clone();

        std::thread::Builder::new()
            .name("python-train-worker".into())
            .spawn(move || {
                let setup = init_python_env(&training_src, &hf_home, &python_home, python_site);
                let ok = setup.is_ok();
                let _ = init_tx.send(setup);
                if ok {
                    run_loop(&rx, &runs_for_thread, &registry);
                }
            })
            .map_err(|e| format!("spawn python worker failed: {e}"))?;

        match init_rx.recv() {
            Ok(Ok(())) => Ok(Self { tx, runs }),
            Ok(Err(e)) => Err(format!("python worker init failed: {e}")),
            Err(e) => Err(format!("python worker channel closed: {e}")),
        }
    }

    pub fn submit(&self, agent_id: &str, payload: serde_json::Value) -> TrainingRun {
        static SEQ: AtomicU64 = AtomicU64::new(1);
        let now = timestamp_now();
        let run_id = format!(
            "run-{}-{}",
            epoch_secs(),
            SEQ.fetch_add(1, Ordering::Relaxed)
        );
        let run = TrainingRun {
            run_id: run_id.clone(),
            agent_id: agent_id.to_string(),
            status: RunStatus::Queued,
            model_version: None,
            metrics: None,
            error: None,
            created_at: now.clone(),
            updated_at: now,
        };
        write_runs(&self.runs).insert(run_id.clone(), run.clone());

        let job = TrainJob {
            run_id: run.run_id.clone(),
            agent_id: agent_id.to_string(),
            payload,
        };
        if self.tx.send(job).is_err() {
            update_run(
                &self.runs,
                &run.run_id,
                RunStatus::Failed,
                None,
                None,
                Some("training worker stopped".into()),
            );
        }
        run
    }

    pub fn get(&self, run_id: &str) -> Option<TrainingRun> {
        read_runs(&self.runs).get(run_id).cloned()
    }

    pub fn list_for_agent(&self, agent_id: &str) -> Vec<TrainingRun> {
        read_runs(&self.runs)
            .values()
            .filter(|r| r.agent_id == agent_id)
            .cloned()
            .collect()
    }
}

fn absolutize(p: &Path) -> PathBuf {
    if let Ok(c) = p.canonicalize() {
        return c;
    }
    if p.is_absolute() {
        p.to_path_buf()
    } else {
        std::env::current_dir().unwrap_or_default().join(p)
    }
}

fn init_python_env(
    training_src: &Path,
    hf_home: &Path,
    python_home: &Path,
    python_site: Option<String>,
) -> Result<(), String> {
    Python::with_gil(|py| {
        // 此时解释器尚未初始化（首次 with_gil 自动初始化，PYTHONHOME 已在前面设置好）。
        // 仅先把 training_src 加到 sys.path 以便 import intent_training.embedded，其余交给 setup()。
        let sys = py.import("sys").map_err(|e| e.to_string())?;
        let path: Bound<pyo3::types::PyList> = sys
            .getattr("path")
            .map_err(|e| e.to_string())?
            .downcast_into()
            .map_err(|e| e.to_string())?;
        path.insert(0, training_src.display().to_string())
            .map_err(|e| e.to_string())?;

        let module = py
            .import("intent_training.embedded")
            .map_err(|e| format!("import intent_training.embedded failed: {e}"))?;
        let raw: String = module
            .getattr("setup")
            .map_err(|e| e.to_string())?
            .call1((
                training_src.display().to_string(),
                hf_home.display().to_string(),
                python_home.display().to_string(),
                python_site.unwrap_or_default(),
            ))
            .map_err(|e| format!("embedded.setup call failed: {e}"))?
            .extract()
            .map_err(|e| format!("embedded.setup bad return: {e}"))?;
        let value: serde_json::Value =
            serde_json::from_str(&raw).map_err(|e| format!("embedded.setup json: {e}"))?;
        if value.get("ok").and_then(|v| v.as_bool()) != Some(true) {
            return Err(value
                .get("error")
                .and_then(|v| v.as_str())
                .unwrap_or("unknown setup error")
                .to_string());
        }
        Ok(())
    })
}

fn run_loop(
    rx: &mpsc::Receiver<TrainJob>,
    runs: &Arc<RwLock<HashMap<String, TrainingRun>>>,
    registry: &Arc<ModelRegistry>,
) {
    while let Ok(job) = rx.recv() {
        update_run(runs, &job.run_id, RunStatus::Running, None, None, None);

        let payload_json = serde_json::to_string(&job.payload).unwrap_or_else(|_| "{}".into());
        let result: Result<serde_json::Value, String> = Python::with_gil(|py| {
            let module = py
                .import("intent_training.embedded")
                .map_err(|e| e.to_string())?;
            let raw: String = module
                .getattr("train_and_export")
                .map_err(|e| e.to_string())?
                .call1((payload_json.as_str(),))
                .map_err(|e| e.to_string())?
                .extract()
                .map_err(|e| e.to_string())?;
            serde_json::from_str(&raw).map_err(|e| e.to_string())
        });

        match result {
            Ok(v) => {
                if let Some(err) = v.get("error").and_then(|e| e.as_str()) {
                    update_run(
                        runs,
                        &job.run_id,
                        RunStatus::Failed,
                        None,
                        None,
                        Some(err.to_string()),
                    );
                    continue;
                }
                let model_dir = v
                    .get("model_dir")
                    .and_then(|x| x.as_str())
                    .unwrap_or("")
                    .to_string();
                let version = v
                    .get("version")
                    .and_then(|x| x.as_str())
                    .unwrap_or(&job.run_id)
                    .to_string();
                let metrics = v.get("metrics").cloned().unwrap_or(serde_json::json!({}));
                match registry.activate(
                    &job.agent_id,
                    Path::new(&model_dir),
                    &version,
                    metrics.clone(),
                ) {
                    Ok(_) => update_run(
                        runs,
                        &job.run_id,
                        RunStatus::Succeeded,
                        Some(version),
                        Some(metrics),
                        None,
                    ),
                    Err(e) => update_run(
                        runs,
                        &job.run_id,
                        RunStatus::Failed,
                        Some(version),
                        None,
                        Some(format!("trained ok but hot-load failed: {e}")),
                    ),
                }
            }
            Err(e) => update_run(
                runs,
                &job.run_id,
                RunStatus::Failed,
                None,
                None,
                Some(format!("python call failed: {e}")),
            ),
        }
    }
}

fn update_run(
    runs: &Arc<RwLock<HashMap<String, TrainingRun>>>,
    run_id: &str,
    status: RunStatus,
    model_version: Option<String>,
    metrics: Option<serde_json::Value>,
    error: Option<String>,
) {
    let mut map = write_runs(runs);
    if let Some(r) = map.get_mut(run_id) {
        if r.status == status && error.is_none() {
            return;
        }
        r.status = status;
        if model_version.is_some() {
            r.model_version = model_version;
        }
        if metrics.is_some() {
            r.metrics = metrics;
        }
        r.error = error;
        r.updated_at = timestamp_now();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn run_status_serializes_lowercase() {
        assert_eq!(
            serde_json::to_string(&RunStatus::Succeeded).unwrap(),
            "\"succeeded\""
        );
        assert_eq!(
            serde_json::to_string(&RunStatus::Running).unwrap(),
            "\"running\""
        );
    }
}
