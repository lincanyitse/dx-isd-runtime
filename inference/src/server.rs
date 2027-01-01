//! HTTP 服务：路由与 handler。
//!
//! 接口契约见 contracts/single-program.openapi.yaml（tags: single-program）。

use std::path::{Path as FsPath, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, RwLock};
use std::time::Instant;

use axum::body::Body;
use axum::extract::DefaultBodyLimit;
use axum::extract::{Extension, Path, Query, Request, State};
use axum::http::{header, HeaderMap, StatusCode};
use axum::middleware::{self, Next};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use serde::{Deserialize, Serialize};

use crate::config::Config;
use crate::decision::{aggregate_decisions, clamp_top_k, decide, Decision, Thresholds};
use crate::model::Candidate;
use crate::model_registry::{ModelRecord, ModelRegistry};
use crate::preprocess::{extract_slots, validate_slot_rules, Slot, SlotRule};
use crate::segment::split_sentences;
use crate::trainer_embedded::{EmbeddedTrainer, TrainingRun};

#[derive(Clone)]
pub struct AppState {
    pub registry: Arc<ModelRegistry>,
    pub trainer: Option<EmbeddedTrainer>,
    pub data_root: PathBuf,
    pub thresholds: Arc<RwLock<Thresholds>>,
    pub default_top_k: usize,
    pub metrics: Arc<Metrics>,
}

impl AppState {
    fn current_thresholds(&self) -> Thresholds {
        *self.thresholds.read().unwrap_or_else(|e| e.into_inner())
    }
}

#[derive(Default)]
pub struct Metrics {
    pub requests: AtomicU64,
    pub errors: AtomicU64,
    pub total_latency_ms: AtomicU64,
}

impl Metrics {
    fn observe(&self, latency_ms: u64, error: bool) {
        self.requests.fetch_add(1, Ordering::Relaxed);
        if error {
            self.errors.fetch_add(1, Ordering::Relaxed);
        }
        self.total_latency_ms
            .fetch_add(latency_ms, Ordering::Relaxed);
    }
}

/// 每个请求的关联 ID（由中间件注入，写入响应与错误体）。
#[derive(Clone)]
pub struct RequestId(pub String);

fn next_request_id() -> String {
    static SEQ: AtomicU64 = AtomicU64::new(1);
    format!("req-{}", SEQ.fetch_add(1, Ordering::Relaxed))
}

pub fn build_router(state: AppState, max_body_bytes: usize) -> Router {
    let json_routes = Router::new()
        .route("/healthz", get(healthz))
        .route("/metrics", get(metrics))
        .route("/v1/agents/{id}/predict", post(predict))
        .route("/v1/config", post(update_config))
        .route("/v1/training-runs/{run_id}", get(get_training_run))
        .route(
            "/v1/agents/{id}/training-runs",
            post(submit_training_run).get(list_training_runs),
        )
        .route("/v1/agents/{id}/labels", axum::routing::put(put_labels))
        .route(
            "/v1/agents/{id}/slots",
            axum::routing::get(get_slots).put(put_slots),
        )
        .route("/v1/agents/{id}/samples", post(add_samples))
        .layer(DefaultBodyLimit::max(max_body_bytes))
        .layer(tower_http::limit::RequestBodyLimitLayer::new(
            max_body_bytes,
        ));

    json_routes
        .merge(model_routes())
        .layer(middleware::from_fn(request_id_mw))
        .with_state(state)
}

/// 模型导入（含大模型包上传）与下载路由，单独放宽 DefaultBodyLimit 与 RequestBodyLimit。
fn model_routes() -> Router<AppState> {
    let max_pkg = crate::model_package::MAX_PACKAGE_BYTES as usize;
    Router::new()
        .route(
            "/v1/agents/{id}/models",
            get(list_models).post(import_model),
        )
        .route(
            "/v1/agents/{id}/models/{version}/activate",
            post(activate_model),
        )
        .route(
            "/v1/agents/{id}/models/{version}/package",
            get(download_model),
        )
        .layer(DefaultBodyLimit::max(max_pkg))
        .layer(tower_http::limit::RequestBodyLimitLayer::new(max_pkg))
}

async fn request_id_mw(mut req: Request, next: Next) -> Response {
    let id = RequestId(next_request_id());
    let value = id.0.clone();
    req.extensions_mut().insert(id);
    let mut resp = next.run(req).await;
    if let Ok(v) = axum::http::HeaderValue::from_str(&value) {
        resp.headers_mut().insert("x-request-id", v);
    }
    resp
}

#[derive(Debug, Serialize)]
pub struct ErrorBody {
    pub code: String,
    pub message: String,
    pub request_id: String,
}

/// 统一错误响应；`code` 为 UPPER_SNAKE。
pub struct ApiError {
    pub status: StatusCode,
    pub code: &'static str,
    pub message: String,
}

impl ApiError {
    pub fn new(status: StatusCode, code: &'static str, message: impl Into<String>) -> Self {
        Self {
            status,
            code,
            message: message.into(),
        }
    }

    pub fn bad_request(message: impl Into<String>) -> Self {
        Self {
            status: StatusCode::BAD_REQUEST,
            code: "INVALID_ARGUMENT",
            message: message.into(),
        }
    }

    pub fn into_response(self, request_id: &str) -> Response {
        let body = ErrorBody {
            code: self.code.to_string(),
            message: self.message,
            request_id: request_id.to_string(),
        };
        (self.status, Json(body)).into_response()
    }
}

async fn healthz(State(state): State<AppState>) -> Json<serde_json::Value> {
    Json(serde_json::json!({
        "status": "ok",
        "model_version": state.registry.get("__default__").map(|p| p.version().to_string()).unwrap_or_else(|| "none".into()),
    }))
}

async fn metrics(State(state): State<AppState>) -> Response {
    let requests = state.metrics.requests.load(Ordering::Relaxed);
    let errors = state.metrics.errors.load(Ordering::Relaxed);
    let latency = state.metrics.total_latency_ms.load(Ordering::Relaxed);
    let body = format!(
        "# TYPE inference_requests_total counter\ninference_requests_total {requests}\n\
         # TYPE inference_errors_total counter\ninference_errors_total {errors}\n\
         # TYPE inference_latency_ms_total counter\ninference_latency_ms_total {latency}\n"
    );
    ([(header::CONTENT_TYPE, "text/plain; version=0.0.4")], body).into_response()
}

#[derive(Debug, Deserialize)]
pub struct PredictRequest {
    pub text: String,
    #[serde(default)]
    pub top_k: Option<usize>,
    #[serde(default)]
    pub multi_intent: Option<bool>,
    #[serde(default)]
    pub multi_segment: Option<bool>,
    /// 可选：指定已登记的模型版本（全局查找，自动加载并缓存）；缺省用该 agent 当前生效的模型。
    #[serde(default)]
    pub model_version: Option<String>,
}

#[derive(Debug, Serialize)]
pub struct PredictResponse {
    pub intent: String,
    pub confidence: f32,
    pub candidates: Vec<Candidate>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub intents: Option<Vec<IntentResult>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub segments: Option<Vec<SegmentResult>>,
    pub slots: Vec<Slot>,
    pub decision: &'static str,
    pub tool: Option<String>,
    pub model_version: String,
    pub request_id: String,
}

#[derive(Debug, Serialize)]
pub struct IntentResult {
    pub intent: String,
    pub confidence: f32,
    pub tool: Option<String>,
}

#[derive(Debug, Serialize)]
pub struct SegmentResult {
    pub text: String,
    pub start: usize,
    pub end: usize,
    pub intent: String,
    pub confidence: f32,
    pub slots: Vec<Slot>,
    pub decision: Decision,
}

async fn predict(
    State(state): State<AppState>,
    Extension(request_id): Extension<RequestId>,
    Path(agent_id): Path<String>,
    Json(req): Json<PredictRequest>,
) -> Response {
    let started = Instant::now();
    let state_for_task = state.clone();
    // 推理是 CPU 计算：放到 blocking 线程池，避免阻塞 Tokio worker。
    let result =
        tokio::task::spawn_blocking(move || predict_inner(&state_for_task, &agent_id, req)).await;
    let elapsed = started.elapsed().as_millis() as u64;
    match result {
        Ok(Ok(mut resp)) => {
            state.metrics.observe(elapsed, false);
            resp.request_id = request_id.0;
            Json(resp).into_response()
        }
        Ok(Err(err)) => {
            state.metrics.observe(elapsed, true);
            err.into_response(&request_id.0)
        }
        Err(join_err) => {
            state.metrics.observe(elapsed, true);
            ApiError {
                status: StatusCode::INTERNAL_SERVER_ERROR,
                code: "INTERNAL",
                message: format!("inference task failed: {join_err}"),
            }
            .into_response(&request_id.0)
        }
    }
}

fn predict_inner(
    state: &AppState,
    agent_id: &str,
    req: PredictRequest,
) -> Result<PredictResponse, ApiError> {
    if req.text.trim().is_empty() {
        return Err(ApiError::bad_request("text must not be empty"));
    }
    let predictor = match req.model_version.as_deref().map(str::trim) {
        Some("") => {
            return Err(ApiError::bad_request(
                "model_version must not be blank when provided",
            ))
        }
        Some(v) => state.registry.get_by_version(v).map_err(|e| match e {
            crate::model_registry::VersionLookupError::NotFound(ver) => ApiError {
                status: StatusCode::NOT_FOUND,
                code: "MODEL_VERSION_NOT_FOUND",
                message: format!("model version '{ver}' not found"),
            },
            crate::model_registry::VersionLookupError::LoadFailed(msg) => ApiError {
                status: StatusCode::SERVICE_UNAVAILABLE,
                code: "MODEL_LOAD_FAILED",
                message: format!("failed to load model version '{v}': {msg}"),
            },
        })?,
        None => state.registry.get(agent_id).ok_or(ApiError {
            status: StatusCode::SERVICE_UNAVAILABLE,
            code: "MODEL_NOT_READY",
            message: format!("no active model for agent '{agent_id}'"),
        })?,
    };
    let thresholds = state.current_thresholds();
    let top_k = clamp_top_k(req.top_k, state.default_top_k);

    let segments = if req.multi_segment.unwrap_or(false) {
        let spans = split_sentences(&req.text);
        if spans.len() >= 2 {
            let slot_rules = state.registry.slot_rules(agent_id);
            Some(
                spans
                    .iter()
                    .map(|sp| segment_result(predictor.as_ref(), thresholds, sp, &slot_rules))
                    .collect::<Result<Vec<SegmentResult>, ApiError>>()?,
            )
        } else {
            None
        }
    } else {
        None
    };

    let (mut candidates, top_decision, top) =
        predict_and_decide(predictor.as_ref(), thresholds, &req.text)?;
    let decision = match &segments {
        Some(segs) => aggregate_decisions(&segs.iter().map(|s| s.decision).collect::<Vec<_>>()),
        None => Decision::Fallback, // 覆盖：无段时下方用 top_decision
    };
    let decision = if segments.is_some() {
        decision
    } else {
        top_decision
    };
    candidates.truncate(top_k);

    // 工具映射：来自当前生效模型包（tool_map.json / labels.json / manifest.json）。
    let tool = predictor.tool_for(&top.intent);

    let intents = if req.multi_intent.unwrap_or(false) {
        let hits: Vec<IntentResult> = candidates
            .iter()
            .filter(|c| c.score >= thresholds.accept)
            .map(|c| IntentResult {
                intent: c.intent.clone(),
                confidence: c.score,
                tool: predictor.tool_for(&c.intent),
            })
            .collect();
        if hits.len() > 1 {
            Some(hits)
        } else {
            None
        }
    } else {
        None
    };

    let slots = extract_slots(&req.text, &state.registry.slot_rules(agent_id));

    Ok(PredictResponse {
        intent: top.intent,
        confidence: top.score,
        candidates,
        intents,
        segments,
        slots,
        decision: decision.as_str(),
        tool,
        model_version: predictor.version().to_string(),
        request_id: String::new(),
    })
}

fn predict_and_decide(
    predictor: &dyn crate::model::Predictor,
    thresholds: Thresholds,
    text: &str,
) -> Result<(Vec<Candidate>, Decision, Candidate), ApiError> {
    let prediction = predictor.predict(text).map_err(|e| ApiError {
        status: StatusCode::INTERNAL_SERVER_ERROR,
        code: "INFERENCE_ERROR",
        message: e,
    })?;
    let decision = decide(&prediction.candidates, thresholds);
    let top = prediction.candidates.first().cloned().unwrap_or(Candidate {
        intent: "fallback.unknown".into(),
        score: 0.0,
    });
    Ok((prediction.candidates, decision, top))
}

/// 逐段识别：对每个分句做意图预测 + 原文偏移槽位。
fn segment_result(
    predictor: &dyn crate::model::Predictor,
    thresholds: Thresholds,
    span: &crate::segment::SentenceSpan,
    slot_rules: &[SlotRule],
) -> Result<SegmentResult, ApiError> {
    let (_candidates, decision, top) = predict_and_decide(predictor, thresholds, &span.text)?;
    // 槽位按该段在原文中的偏移平移（extract_slots 返回的是段内偏移）。
    let slots: Vec<Slot> = extract_slots(&span.text, slot_rules)
        .into_iter()
        .map(|mut s| {
            s.start += span.start;
            s.end += span.start;
            s
        })
        .collect();
    Ok(SegmentResult {
        text: span.text.clone(),
        start: span.start,
        end: span.end,
        intent: top.intent,
        confidence: top.score,
        slots,
        decision,
    })
}

impl AppState {
    pub fn with_parts(
        cfg: &Config,
        registry: Arc<ModelRegistry>,
        trainer: Option<EmbeddedTrainer>,
    ) -> Self {
        Self {
            data_root: registry.data_root.clone(),
            registry,
            trainer,
            thresholds: Arc::new(RwLock::new(cfg.thresholds)),
            default_top_k: cfg.top_k,
            metrics: Arc::new(Metrics::default()),
        }
    }
}

/// 测试用便捷构造：默认 registry + 给定默认模型，不启用进程内训练器。
pub fn state_from_config(cfg: &Config, predictor: Arc<dyn crate::model::Predictor>) -> AppState {
    let registry = Arc::new(ModelRegistry::new(
        &cfg.data_root,
        &cfg.ort_dylib,
        cfg.tokenizer_max_length,
        cfg.intra_threads,
    ));
    registry.set_default(predictor);
    AppState::with_parts(cfg, registry, None)
}

fn io_error_response(msg: String, request_id: &str) -> Response {
    ApiError {
        status: StatusCode::INTERNAL_SERVER_ERROR,
        code: "IO_ERROR",
        message: msg,
    }
    .into_response(request_id)
}

/// 阈值热更新。
#[derive(Debug, Deserialize)]
struct ThresholdUpdateRequest {
    #[serde(default)]
    accept_threshold: Option<f32>,
    #[serde(default)]
    margin_threshold: Option<f32>,
}

async fn update_config(
    State(state): State<AppState>,
    Extension(request_id): Extension<RequestId>,
    Json(req): Json<ThresholdUpdateRequest>,
) -> Response {
    let mut guard = state.thresholds.write().unwrap_or_else(|e| e.into_inner());
    if let Some(v) = req.accept_threshold {
        if !(0.0..=1.0).contains(&v) {
            return ApiError::bad_request("accept_threshold must be in [0, 1]")
                .into_response(&request_id.0);
        }
        guard.accept = v;
    }
    if let Some(v) = req.margin_threshold {
        if !(0.0..=1.0).contains(&v) {
            return ApiError::bad_request("margin_threshold must be in [0, 1]")
                .into_response(&request_id.0);
        }
        guard.margin = v;
    }
    Json(serde_json::json!({
        "accept_threshold": guard.accept,
        "margin_threshold": guard.margin,
    }))
    .into_response()
}

async fn get_training_run(
    State(state): State<AppState>,
    Extension(request_id): Extension<RequestId>,
    Path(run_id): Path<String>,
) -> Response {
    match &state.trainer {
        Some(t) => match t.get(&run_id) {
            Some(run) => Json(run).into_response(),
            None => ApiError {
                status: StatusCode::NOT_FOUND,
                code: "NOT_FOUND",
                message: format!("training run '{run_id}' not found"),
            }
            .into_response(&request_id.0),
        },
        None => trainer_unavailable(&request_id.0),
    }
}

#[derive(Debug, Deserialize)]
struct TrainingRunBody {
    #[serde(default)]
    notes: Option<String>,
    #[serde(default)]
    samples: Option<serde_json::Value>,
    #[serde(default)]
    labels: Option<Vec<String>>,
    #[serde(default)]
    epochs: Option<u32>,
    #[serde(default)]
    batch_size: Option<usize>,
    #[serde(default)]
    base_model: Option<String>,
    #[serde(default)]
    tool_map: Option<std::collections::HashMap<String, String>>,
}

async fn submit_training_run(
    State(state): State<AppState>,
    Extension(request_id): Extension<RequestId>,
    Path(agent_id): Path<String>,
    Json(body): Json<TrainingRunBody>,
) -> Response {
    let Some(trainer) = &state.trainer else {
        return trainer_unavailable(&request_id.0);
    };
    let mut payload = serde_json::json!({
        "notes": body.notes.unwrap_or_default(),
        "labels": body.labels,
        "samples": body.samples,
        "export_dir": state.data_root.join("exports"),
        "version": format!("{}-{}", agent_id, crate::model_registry::epoch_secs()),
        "export_onnx": true,
        "epochs": body.epochs.unwrap_or(2),
        "batch_size": body.batch_size.unwrap_or(16),
    });
    if let Some(m) = body.base_model {
        payload["base_model"] = serde_json::json!(m);
    }
    if let Some(tm) = body.tool_map {
        payload["tool_map"] = serde_json::json!(tm);
    }
    fill_from_local_samples(&state.data_root, &agent_id, &mut payload);
    let need_labels = payload
        .get("labels")
        .and_then(|l| l.as_array())
        .map(|a| a.is_empty())
        .unwrap_or(true);
    if need_labels {
        payload["labels"] = serde_json::json!(infer_labels(&payload));
    }
    if payload
        .get("samples")
        .and_then(|s| s.as_array())
        .map(|a| a.is_empty())
        .unwrap_or(true)
    {
        return ApiError::bad_request("no samples provided").into_response(&request_id.0);
    }
    let run: TrainingRun = trainer.submit(&agent_id, payload);
    (StatusCode::ACCEPTED, Json(run)).into_response()
}

fn trainer_unavailable(request_id: &str) -> Response {
    ApiError {
        status: StatusCode::SERVICE_UNAVAILABLE,
        code: "TRAINER_UNAVAILABLE",
        message: "embedded python trainer is not enabled".into(),
    }
    .into_response(request_id)
}

fn fill_from_local_samples(
    data_root: &std::path::Path,
    agent_id: &str,
    payload: &mut serde_json::Value,
) {
    if payload
        .get("samples")
        .map(|v| !v.is_null())
        .unwrap_or(false)
    {
        return;
    }
    let p = data_root
        .join("agents")
        .join(agent_id)
        .join("samples.jsonl");
    if let Ok(raw) = std::fs::read_to_string(&p) {
        let rows: Vec<serde_json::Value> = raw
            .lines()
            .filter_map(|l| serde_json::from_str(l.trim()).ok())
            .collect();
        if !rows.is_empty() {
            payload["samples"] = serde_json::json!(rows);
        }
    }
    // 未显式传 labels 时，读取 PUT /labels 写入的本地标签表
    if payload
        .get("labels")
        .and_then(|v| v.as_array())
        .map(|a| !a.is_empty())
        .unwrap_or(false)
    {
        return;
    }
    let lp = data_root.join("agents").join(agent_id).join("labels.json");
    if let Ok(raw) = std::fs::read_to_string(&lp) {
        if let Ok(v) = serde_json::from_str::<serde_json::Value>(&raw) {
            if let Some(arr) = v.get("intents").and_then(|i| i.as_array()) {
                let labels: Vec<serde_json::Value> = arr
                    .iter()
                    .filter_map(|x| {
                        x.as_str()
                            .map(|s| serde_json::Value::String(s.to_string()))
                            .or_else(|| x.get("id").cloned())
                    })
                    .collect();
                if !labels.is_empty() {
                    payload["labels"] = serde_json::Value::Array(labels);
                }
            }
        }
    }
}

fn infer_labels(payload: &serde_json::Value) -> Vec<String> {
    let mut seen: Vec<String> = Vec::new();
    if let Some(rows) = payload.get("samples").and_then(|v| v.as_array()) {
        for r in rows {
            if let Some(l) = r.get("label").and_then(|x| x.as_str()) {
                if !seen.iter().any(|s| s == l) {
                    seen.push(l.to_string());
                }
            }
        }
    }
    seen
}

async fn list_training_runs(
    State(state): State<AppState>,
    Path(agent_id): Path<String>,
) -> Json<serde_json::Value> {
    let items = state
        .trainer
        .as_ref()
        .map(|t| t.list_for_agent(&agent_id))
        .unwrap_or_default();
    Json(serde_json::json!({ "items": items }))
}

#[derive(Debug, Deserialize, Default)]
struct ImportModelBody {
    #[serde(default)]
    version: Option<String>,
    #[serde(default)]
    model_dir: Option<String>,
    #[serde(default)]
    url: Option<String>,
    #[serde(default)]
    sha256: Option<String>,
    #[serde(default)]
    activate: Option<bool>,
}

#[derive(Debug, Deserialize, Default)]
struct ImportQuery {
    #[serde(default)]
    version: Option<String>,
    #[serde(default)]
    activate: Option<bool>,
    #[serde(default)]
    sha256: Option<String>,
}

fn abs_path(p: &FsPath) -> PathBuf {
    if p.is_absolute() {
        p.to_path_buf()
    } else {
        std::env::current_dir()
            .unwrap_or_else(|_| PathBuf::from("."))
            .join(p)
    }
}

/// 导入模型：支持本机目录（model_dir）、远程 URL（url）或上传 tar.gz（application/gzip）。
async fn import_model(
    State(state): State<AppState>,
    Extension(request_id): Extension<RequestId>,
    Path(agent_id): Path<String>,
    headers: HeaderMap,
    Query(q): Query<ImportQuery>,
    body: axum::body::Bytes,
) -> Response {
    if let Err(e) = crate::model_package::validate_agent_id(&agent_id) {
        return ApiError::bad_request(e).into_response(&request_id.0);
    }

    let content_type = headers
        .get(header::CONTENT_TYPE)
        .and_then(|v| v.to_str().ok())
        .unwrap_or("application/json")
        .to_ascii_lowercase();
    let is_archive = content_type.starts_with("application/gzip")
        || content_type.starts_with("application/x-gzip")
        || content_type.starts_with("application/octet-stream");

    let reg = state.registry.clone();
    let data_root = state.data_root.clone();
    let result =
        tokio::task::spawn_blocking(move || -> Result<(serde_json::Value, bool), ApiError> {
            if is_archive {
                let activate = q.activate.unwrap_or(true);
                let sha256 = q.sha256.clone();
                let raw_dir = data_root.join("tmp");
                std::fs::create_dir_all(&raw_dir).map_err(|e| {
                    ApiError::new(StatusCode::INTERNAL_SERVER_ERROR, "IO_ERROR", e.to_string())
                })?;
                let archive_path = raw_dir.join(format!(
                    "upload-{}-{}.tar.gz",
                    std::process::id(),
                    crate::model_registry::epoch_secs()
                ));
                crate::model_package::write_upload_bytes(&body, &archive_path, sha256.as_deref())
                    .map_err(ApiError::bad_request)?;
                let installed = crate::model_package::install_archive(
                    &archive_path,
                    &data_root,
                    &agent_id,
                    q.version.as_deref(),
                );
                let _ = std::fs::remove_file(&archive_path);
                let (version, dir, metrics) = installed.map_err(ApiError::bad_request)?;
                let record = apply_import(&reg, &agent_id, &dir, &version, metrics, activate)
                    .map_err(import_failed)?;
                Ok((record_json(&record), activate))
            } else {
                let parsed: ImportModelBody = serde_json::from_slice(&body).map_err(|e| {
                    ApiError::bad_request(format!(
                    "invalid JSON body ({e}); to upload a tar.gz set Content-Type: application/gzip"
                ))
                })?;
                let activate = parsed.activate.unwrap_or(true);
                if let Some(url) = parsed.url.filter(|u| !u.trim().is_empty()) {
                    let raw_dir = data_root.join("tmp");
                    std::fs::create_dir_all(&raw_dir).map_err(|e| {
                        ApiError::new(StatusCode::INTERNAL_SERVER_ERROR, "IO_ERROR", e.to_string())
                    })?;
                    let archive_path = raw_dir.join(format!(
                        "dl-{}-{}.tar.gz",
                        std::process::id(),
                        crate::model_registry::epoch_secs()
                    ));
                    crate::model_package::download_url_to_file(
                        &url,
                        &archive_path,
                        parsed.sha256.as_deref(),
                        crate::model_package::MAX_PACKAGE_BYTES,
                    )
                    .map_err(ApiError::bad_request)?;
                    let installed = crate::model_package::install_archive(
                        &archive_path,
                        &data_root,
                        &agent_id,
                        parsed.version.as_deref(),
                    );
                    let _ = std::fs::remove_file(&archive_path);
                    let (version, dir, metrics) = installed.map_err(ApiError::bad_request)?;
                    let record = apply_import(&reg, &agent_id, &dir, &version, metrics, activate)
                        .map_err(import_failed)?;
                    Ok((record_json(&record), activate))
                } else if let Some(model_dir) = parsed.model_dir.filter(|d| !d.trim().is_empty()) {
                    let dir = abs_path(FsPath::new(model_dir.trim()));
                    if !dir.join("model.onnx").is_file() {
                        return Err(ApiError::bad_request(format!(
                            "model.onnx not found in {}",
                            dir.display()
                        )));
                    }
                    let version = parsed
                        .version
                        .map(|v| v.trim().to_string())
                        .filter(|v| !v.is_empty())
                        .ok_or_else(|| {
                            ApiError::bad_request("version is required with model_dir")
                        })?;
                    crate::model_package::validate_version(&version)
                        .map_err(ApiError::bad_request)?;
                    let record = apply_import(
                        &reg,
                        &agent_id,
                        &dir,
                        &version,
                        serde_json::json!({}),
                        activate,
                    )
                    .map_err(import_failed)?;
                    Ok((record_json(&record), activate))
                } else {
                    Err(ApiError::bad_request(
                        "one of model_dir, url, or a .tar.gz upload is required",
                    ))
                }
            }
        })
        .await;

    match result {
        Ok(Ok((json, activated))) => {
            if activated {
                Json(json).into_response()
            } else {
                (StatusCode::CREATED, Json(json)).into_response()
            }
        }
        Ok(Err(err)) => err.into_response(&request_id.0),
        Err(e) => ApiError::new(
            StatusCode::INTERNAL_SERVER_ERROR,
            "INTERNAL",
            format!("import task failed: {e}"),
        )
        .into_response(&request_id.0),
    }
}

fn import_failed(msg: String) -> ApiError {
    ApiError {
        status: StatusCode::BAD_REQUEST,
        code: "IMPORT_FAILED",
        message: msg,
    }
}

fn apply_import(
    reg: &ModelRegistry,
    agent_id: &str,
    dir: &FsPath,
    version: &str,
    metrics: serde_json::Value,
    activate: bool,
) -> Result<ModelRecord, String> {
    if activate {
        reg.activate(agent_id, dir, version, metrics)
    } else {
        reg.register_imported(agent_id, dir, version, metrics)
    }
}

fn record_json(rec: &ModelRecord) -> serde_json::Value {
    serde_json::json!({
        "agent_id": rec.agent_id,
        "version": rec.version,
        "model_dir": rec.model_dir,
        "status": rec.status,
        "metrics": rec.metrics,
    })
}

/// 下载指定版本的模型目录打包为 .tar.gz（供外部管理端或其它节点拉取）。
async fn download_model(
    State(state): State<AppState>,
    Extension(request_id): Extension<RequestId>,
    Path((agent_id, version)): Path<(String, String)>,
) -> Response {
    if crate::model_package::validate_version(&version).is_err()
        || crate::model_package::validate_agent_id(&agent_id).is_err()
    {
        return ApiError::bad_request("invalid agent_id or version").into_response(&request_id.0);
    }
    let Some(rec) = state.registry.find_record(&agent_id, &version) else {
        return ApiError {
            status: StatusCode::NOT_FOUND,
            code: "NOT_FOUND",
            message: format!("model version '{version}' not found for agent '{agent_id}'"),
        }
        .into_response(&request_id.0);
    };
    let model_dir = PathBuf::from(&rec.model_dir);
    let (tx, rx) = tokio::sync::mpsc::channel::<Result<Vec<u8>, std::io::Error>>(4);
    let filename = format!("{agent_id}-{version}.tar.gz");

    tokio::task::spawn_blocking(move || {
        struct ChannelWriter {
            tx: tokio::sync::mpsc::Sender<Result<Vec<u8>, std::io::Error>>,
        }
        impl std::io::Write for ChannelWriter {
            fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
                self.tx.blocking_send(Ok(buf.to_vec())).map_err(|_| {
                    std::io::Error::new(std::io::ErrorKind::BrokenPipe, "client gone")
                })?;
                Ok(buf.len())
            }
            fn flush(&mut self) -> std::io::Result<()> {
                Ok(())
            }
        }
        if let Err(e) =
            crate::model_package::write_model_archive(&model_dir, ChannelWriter { tx: tx.clone() })
        {
            let _ = tx.blocking_send(Err(std::io::Error::other(e)));
        }
    });

    let stream = tokio_stream::wrappers::ReceiverStream::new(rx);
    let body = Body::from_stream(stream);
    (
        [
            (header::CONTENT_TYPE, "application/gzip".to_string()),
            (
                header::CONTENT_DISPOSITION,
                format!("attachment; filename=\"{filename}\""),
            ),
        ],
        body,
    )
        .into_response()
}

async fn list_models(
    State(state): State<AppState>,
    Path(agent_id): Path<String>,
) -> Json<serde_json::Value> {
    let records: Vec<ModelRecord> = state.registry.list(&agent_id);
    let active_version = state
        .registry
        .get(&agent_id)
        .map(|p| p.version().to_string());
    Json(serde_json::json!({
        "items": records,
        "active_model_version": active_version,
    }))
}

async fn activate_model(
    State(state): State<AppState>,
    Extension(request_id): Extension<RequestId>,
    Path((agent_id, version)): Path<(String, String)>,
) -> Response {
    let Some(rec) = state.registry.find_record(&agent_id, &version) else {
        return ApiError {
            status: StatusCode::NOT_FOUND,
            code: "NOT_FOUND",
            message: format!("model version '{version}' not found for agent '{agent_id}'"),
        }
        .into_response(&request_id.0);
    };
    let dir = PathBuf::from(&rec.model_dir);
    let metrics = rec.metrics.clone();
    let reg = state.registry.clone();
    let result =
        tokio::task::spawn_blocking(move || reg.activate(&agent_id, &dir, &version, metrics)).await;
    match result {
        Ok(Ok(rec)) => Json(serde_json::json!({
            "agent_id": rec.agent_id,
            "version": rec.version,
            "status": rec.status,
        }))
        .into_response(),
        Ok(Err(e)) => ApiError {
            status: StatusCode::BAD_REQUEST,
            code: "ACTIVATE_FAILED",
            message: e,
        }
        .into_response(&request_id.0),
        Err(e) => ApiError {
            status: StatusCode::INTERNAL_SERVER_ERROR,
            code: "INTERNAL",
            message: e.to_string(),
        }
        .into_response(&request_id.0),
    }
}

#[derive(Debug, Deserialize)]
struct LabelsBody {
    labels: Vec<String>,
}

async fn put_labels(
    State(state): State<AppState>,
    Extension(request_id): Extension<RequestId>,
    Path(agent_id): Path<String>,
    Json(body): Json<LabelsBody>,
) -> Response {
    if body.labels.is_empty() {
        return ApiError::bad_request("labels must not be empty").into_response(&request_id.0);
    }
    let dir = state.registry.agent_dir(&agent_id);
    if let Err(e) = std::fs::create_dir_all(&dir) {
        return io_error_response(e.to_string(), &request_id.0);
    }
    let content = serde_json::json!({ "intents": body.labels }).to_string();
    if let Err(e) = std::fs::write(dir.join("labels.json"), content) {
        return io_error_response(e.to_string(), &request_id.0);
    }
    Json(serde_json::json!({ "agent_id": agent_id, "labels": body.labels })).into_response()
}

#[derive(Debug, Deserialize)]
struct SlotRulesBody {
    slots: Vec<SlotRule>,
}

async fn get_slots(
    State(state): State<AppState>,
    Path(agent_id): Path<String>,
) -> Json<serde_json::Value> {
    let rules = state.registry.slot_rules(&agent_id);
    Json(serde_json::json!({ "agent_id": agent_id, "slots": rules }))
}

async fn put_slots(
    State(state): State<AppState>,
    Extension(request_id): Extension<RequestId>,
    Path(agent_id): Path<String>,
    Json(body): Json<SlotRulesBody>,
) -> Response {
    if let Err(e) = validate_slot_rules(&body.slots) {
        return ApiError::bad_request(e).into_response(&request_id.0);
    }
    match state
        .registry
        .set_slot_rules(&agent_id, body.slots.clone(), true)
    {
        Ok(()) => Json(serde_json::json!({
            "agent_id": agent_id,
            "slots": body.slots,
        }))
        .into_response(),
        Err(e) => io_error_response(e, &request_id.0),
    }
}

#[derive(Debug, Deserialize)]
struct SamplesBody {
    samples: Vec<serde_json::Value>,
}

async fn add_samples(
    State(state): State<AppState>,
    Extension(request_id): Extension<RequestId>,
    Path(agent_id): Path<String>,
    Json(body): Json<SamplesBody>,
) -> Response {
    if body.samples.is_empty() {
        return ApiError::bad_request("samples must not be empty").into_response(&request_id.0);
    }
    let dir = state.registry.agent_dir(&agent_id);
    if let Err(e) = std::fs::create_dir_all(&dir) {
        return io_error_response(e.to_string(), &request_id.0);
    }
    let mut out = String::new();
    for r in &body.samples {
        out.push_str(&r.to_string());
        out.push('\n');
    }
    let file = dir.join("samples.jsonl");
    let res = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(&file);
    match res {
        Ok(mut f) => {
            use std::io::Write;
            if let Err(e) = f.write_all(out.as_bytes()) {
                return io_error_response(e.to_string(), &request_id.0);
            }
        }
        Err(e) => return io_error_response(e.to_string(), &request_id.0),
    }
    Json(serde_json::json!({
        "accepted": body.samples.len(),
        "path": file.display().to_string(),
    }))
    .into_response()
}
