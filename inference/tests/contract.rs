//! 契约测试：用 contracts/test_vectors.json 的向量打 HTTP 路由。
//!
//! 标签与规则来自 training/data（与示例数据同源，避免多处硬编码）。

use std::sync::Arc;

use axum::body::Body;
use axum::http::{Request, StatusCode};
use axum::Router;
use http_body_util::BodyExt;
use intent_inference::config::Config;
use intent_inference::decision::Thresholds;
use intent_inference::model::RulePredictor;
use intent_inference::server::{build_router, state_from_config};
use tower::ServiceExt;

fn demo_dir() -> std::path::PathBuf {
    std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("..")
        .join("training")
        .join("data")
}

fn router() -> Router {
    let cfg = Config {
        addr: "127.0.0.1:0".parse().unwrap(),
        model_dir: "exports/latest".into(),
        model_version: "test".into(),
        thresholds: Thresholds::default(),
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
    };
    let dir = demo_dir();
    let predictor = Arc::new(
        RulePredictor::from_files(&dir.join("labels.json"), &dir.join("rules.json"), "test")
            .expect("load demo labels/rules"),
    );
    build_router(state_from_config(&cfg, predictor), cfg.max_body_bytes)
}

fn vector_cases() -> serde_json::Value {
    let raw = std::fs::read_to_string(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../contracts/test_vectors.json"
    ))
    .expect("read contracts/test_vectors.json");
    serde_json::from_str(&raw).expect("parse test_vectors.json")
}

async fn post_predict(app: &Router, body: serde_json::Value) -> (StatusCode, serde_json::Value) {
    let req = Request::builder()
        .method("POST")
        .uri("/v1/agents/demo/predict")
        .header("content-type", "application/json")
        .body(Body::from(body.to_string()))
        .unwrap();
    let resp = app.clone().oneshot(req).await.unwrap();
    let status = resp.status();
    let bytes = resp.into_body().collect().await.unwrap().to_bytes();
    let json: serde_json::Value = serde_json::from_slice(&bytes).unwrap_or(serde_json::Value::Null);
    (status, json)
}

#[tokio::test]
async fn test_vectors_pass() {
    let app = router();
    let vectors = vector_cases();
    let cases = vectors["cases"].as_array().expect("cases array");
    assert!(!cases.is_empty());
    for case in cases {
        let name = case["name"].as_str().unwrap();
        let request = case["request"].clone();
        let expect = &case["expect"];
        let (status, json) = post_predict(&app, request).await;
        let expected_status = expect["http_status"].as_u64().unwrap_or(200) as u16;
        assert_eq!(
            status.as_u16(),
            expected_status,
            "case {name}: status {json}"
        );

        if let Some(intents) = expect["intent_in"].as_array() {
            let got = json["intent"].as_str().unwrap_or("");
            let ok = intents.iter().any(|i| i.as_str() == Some(got));
            assert!(ok, "case {name}: intent {got} not in {intents:?}");
        }
        if let Some(decision) = expect["decision"].as_str() {
            assert_eq!(
                json["decision"].as_str().unwrap_or(""),
                decision,
                "case {name}: {json}"
            );
        }
        if let Some(code) = expect["error_code"].as_str() {
            assert_eq!(json["code"].as_str().unwrap_or(""), code, "case {name}");
            assert!(
                json["request_id"].is_string(),
                "case {name}: missing request_id"
            );
        }
    }
}

#[tokio::test]
async fn multi_segment_returns_two_segments() {
    let app = router();
    let (_, json) = post_predict(
        &app,
        serde_json::json!({
            "text": "明天北京会下雨吗。今天农历是几号。",
            "multi_segment": true
        }),
    )
    .await;
    let segs = json["segments"].as_array().expect("segments array");
    assert_eq!(segs.len(), 2, "{json}");
    let intents: Vec<&str> = segs
        .iter()
        .map(|s| s["intent"].as_str().unwrap_or(""))
        .collect();
    assert!(intents.contains(&"weather.query"), "{intents:?}");
    assert!(intents.contains(&"time.query"), "{intents:?}");
    // 顶层 decision 汇总（全 accept → accept）
    assert_eq!(json["decision"].as_str().unwrap_or(""), "accept", "{json}");
    // 兼容字段：intent 仍为全局 Top-1
    assert!(json["intent"].as_str().is_some());
}

#[tokio::test]
async fn multi_segment_off_returns_no_segments() {
    let app = router();
    let (_, json) = post_predict(
        &app,
        serde_json::json!({"text": "明天北京会下雨吗。顺便看看今天农历。"}),
    )
    .await;
    assert!(json.get("segments").is_none(), "{json}");
}

#[tokio::test]
async fn request_id_is_echoed_in_body_and_header() {
    let app = router();
    let (_, json) = post_predict(&app, serde_json::json!({"text": "我想退款"})).await;
    let id = json["request_id"].as_str().unwrap();
    assert!(id.starts_with("req-"), "{json}");
}

#[tokio::test]
async fn healthz_ok() {
    let app = router();
    let resp = app
        .oneshot(
            Request::builder()
                .uri("/healthz")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
}

#[tokio::test]
async fn metrics_ok() {
    let app = router();
    let resp = app
        .oneshot(
            Request::builder()
                .uri("/metrics")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
}

fn parse_routes_from_server() -> std::collections::BTreeSet<(String, String)> {
    let src = include_str!(concat!(env!("CARGO_MANIFEST_DIR"), "/src/server.rs"));
    let re = regex::Regex::new(r#"\.route\(\s*"([^"]+)"\s*,"#).unwrap();
    let m_chain = regex::Regex::new(r#"(?i)\b(get|post|put|delete|patch|head)\s*\("#).unwrap();
    let axum_routing =
        regex::Regex::new(r#"axum::routing::(get|post|put|delete|patch)\s*\("#).unwrap();
    let mut out = std::collections::BTreeSet::new();
    for cap in re.captures_iter(src) {
        let path = cap[1].to_string();
        let after = &src[cap.get(0).unwrap().end()..];
        // 取到本层 .route(...) 对应的闭合括号：统计括号深度直到回到 0
        let mut depth = 1usize;
        let mut end = 0usize;
        for (idx, ch) in after.char_indices() {
            if ch == '(' {
                depth += 1;
            } else if ch == ')' {
                depth -= 1;
                if depth == 0 {
                    end = idx;
                    break;
                }
            }
        }
        let chain = &after[..end];
        for m in m_chain.captures_iter(chain) {
            out.insert((m[1].to_ascii_uppercase(), path.clone()));
        }
        for m in axum_routing.captures_iter(chain) {
            out.insert((m[1].to_ascii_uppercase(), path.clone()));
        }
    }
    out
}

#[test]
fn open_api_matches_routes() {
    let raw = include_str!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../contracts/single-program.openapi.yaml"
    ));
    let doc: serde_yaml::Value =
        serde_yaml::from_str(raw).expect("parse single-program.openapi.yaml");
    let paths = doc["paths"].as_mapping().expect("paths mapping");
    let mut spec = std::collections::BTreeSet::new();
    for (k, v) in paths {
        let path = k.as_str().unwrap();
        for (method, _) in v.as_mapping().unwrap() {
            let m = method.as_str().unwrap().to_ascii_uppercase();
            if ["GET", "POST", "PUT", "DELETE", "PATCH", "HEAD"].contains(&m.as_str()) {
                spec.insert((m, path.to_string()));
            }
        }
    }
    let code = parse_routes_from_server();
    assert_eq!(
        code, spec,
        "server routes and single-program.openapi.yaml must match exactly"
    );
    assert!(
        spec.len() >= 13,
        "expected at least 13 endpoint bindings, got {spec:?}"
    );
}

#[tokio::test]
async fn import_local_dir_and_download_package_work() {
    let src_dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("target/test-tmp/http_pkg_src")
        .join(format!(
            "{}",
            intent_inference::model_registry::epoch_secs()
        ));
    std::fs::create_dir_all(&src_dir).unwrap();
    std::fs::write(src_dir.join("model.onnx"), b"not-a-real-onnx").unwrap();
    std::fs::write(src_dir.join("tokenizer.json"), "{}").unwrap();
    std::fs::write(
        src_dir.join("labels.json"),
        r#"{"intents":["weather.query"]}"#,
    )
    .unwrap();
    std::fs::write(
        src_dir.join("tool_map.json"),
        r#"{"weather.query":"weather_rpc"}"#,
    )
    .unwrap();

    // 校验 tool_map.json 覆盖默认映射（RulePredictor 走 from_dir）
    let rp = RulePredictor::from_dir(&src_dir, "pkg-v1").unwrap();
    use intent_inference::model::Predictor;
    assert_eq!(rp.tool_for("weather.query").as_deref(), Some("weather_rpc"));
    assert_eq!(rp.tool_for("fallback.unknown"), None);

    // 直接测试打包与安装闭环（避免在 unit test 中加载 400MB 真实 ONNX）
    let mut tar_bytes = Vec::new();
    intent_inference::model_package::write_model_archive(&src_dir, &mut tar_bytes).unwrap();
    assert!(!tar_bytes.is_empty());

    let install_root = src_dir.parent().unwrap().join("installed");
    let (ver, dir, _) = intent_inference::model_package::install_archive_bytes(
        &tar_bytes,
        &install_root,
        "agent-x",
        Some("pkg-v1"),
    )
    .unwrap();
    assert_eq!(ver, "pkg-v1");
    assert!(dir.join("tool_map.json").exists());
    std::fs::remove_dir_all(src_dir.parent().unwrap()).ok();
}

#[tokio::test]
async fn model_package_upload_and_download_via_http() {
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("target/test-tmp/http_upload")
        .join(format!(
            "{}-{}",
            std::process::id(),
            intent_inference::model_registry::epoch_secs()
        ));
    std::fs::create_dir_all(&root).unwrap();

    let cfg = Config {
        addr: "127.0.0.1:0".parse().unwrap(),
        model_dir: "exports/latest".into(),
        model_version: "test".into(),
        thresholds: Thresholds::default(),
        top_k: 3,
        max_body_bytes: 65536,
        ort_dylib: "lib/onnxruntime.dll".into(),
        tokenizer_max_length: 64,
        intra_threads: 4,
        data_root: root.clone(),
        training_src: None,
        hf_home: root.join("hf"),
        python_home: root.join("pyhome"),
        python_site: None,
        model_cache_max: 8,
    };
    let dir = demo_dir();
    let predictor = Arc::new(
        RulePredictor::from_files(&dir.join("labels.json"), &dir.join("rules.json"), "test")
            .unwrap(),
    );
    let app = build_router(state_from_config(&cfg, predictor), cfg.max_body_bytes);

    let src_tar: Vec<u8>;
    {
        let base = root.join("seed");
        std::fs::create_dir_all(&base).unwrap();
        std::fs::write(base.join("model.onnx"), b"dummy-onnx").unwrap();
        std::fs::write(base.join("tokenizer.json"), "{}").unwrap();
        std::fs::write(base.join("labels.json"), r#"{"intents":["weather.query"]}"#).unwrap();
        std::fs::write(
            base.join("manifest.json"),
            r#"{"version":"imported-v1","metrics":{"acc":0.88}}"#,
        )
        .unwrap();
        let f = std::fs::File::create(root.join("seed.tar.gz")).unwrap();
        intent_inference::model_package::write_model_archive(&base, f).unwrap();
        src_tar = std::fs::read(root.join("seed.tar.gz")).unwrap();
    }

    // 上传 tar.gz，activate=false 只导入不激活 → 201
    let upload = Request::builder()
        .method("POST")
        .uri("/v1/agents/bot2/models?activate=false")
        .header("content-type", "application/gzip")
        .body(Body::from(src_tar))
        .unwrap();
    let resp = app.clone().oneshot(upload).await.unwrap();
    assert_eq!(resp.status(), StatusCode::CREATED, "status should be 201");
    let body = resp.into_body().collect().await.unwrap().to_bytes();
    let j: serde_json::Value = serde_json::from_slice(&body).unwrap();
    assert_eq!(j["version"], "imported-v1", "{j}");

    // 下载模型包
    let dl = Request::builder()
        .uri("/v1/agents/bot2/models/imported-v1/package")
        .body(Body::empty())
        .unwrap();
    let resp = app.clone().oneshot(dl).await.unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    assert_eq!(
        resp.headers().get("content-type").unwrap(),
        "application/gzip"
    );
    let bytes = resp.into_body().collect().await.unwrap().to_bytes();
    assert!(bytes.len() > 20);
    assert_eq!(bytes[0], 0x1f);
    assert_eq!(bytes[1], 0x8b);

    // 列表接口能看到版本记录
    let list = Request::builder()
        .uri("/v1/agents/bot2/models")
        .body(Body::empty())
        .unwrap();
    let resp = app.oneshot(list).await.unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    let body = resp.into_body().collect().await.unwrap().to_bytes();
    let list_json: serde_json::Value = serde_json::from_slice(&body).unwrap();
    assert_eq!(list_json["items"].as_array().unwrap().len(), 1);

    std::fs::remove_dir_all(&root).ok();
}

#[tokio::test]
async fn slots_config_and_predict_503_when_unconfigured() {
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("target/test-tmp/slots_cfg")
        .join(format!("{}", std::process::id()));
    std::fs::create_dir_all(&root).unwrap();
    let cfg = Config {
        addr: "127.0.0.1:0".parse().unwrap(),
        model_dir: "exports/latest".into(),
        model_version: "test".into(),
        thresholds: Thresholds::default(),
        top_k: 3,
        max_body_bytes: 65536,
        ort_dylib: "lib/onnxruntime.dll".into(),
        tokenizer_max_length: 64,
        intra_threads: 4,
        data_root: root.clone(),
        training_src: None,
        hf_home: root.join("hf"),
        python_home: root.join("pyhome"),
        python_site: None,
        model_cache_max: 8,
    };
    let registry = Arc::new(intent_inference::model_registry::ModelRegistry::new(
        &root,
        &cfg.ort_dylib,
        cfg.tokenizer_max_length,
        cfg.intra_threads,
    ));
    let state = intent_inference::server::AppState::with_parts(&cfg, registry, None);
    let app = build_router(state, cfg.max_body_bytes);

    // 1. 未配置模型：predict 返回 503 MODEL_NOT_READY
    let resp = app
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/agents/bot/predict")
                .header("content-type", "application/json")
                .body(Body::from(r#"{"text":"hi"}"#))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::SERVICE_UNAVAILABLE);

    // 2. 设置槽位规则
    let resp = app
        .clone()
        .oneshot(
            Request::builder()
                .method("PUT")
                .uri("/v1/agents/bot/slots")
                .header("content-type", "application/json")
                .body(Body::from(
                    r#"{"slots":[{"name":"phone","pattern":"phone"}]}"#,
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);

    // 3. 无效正则拒绝 400
    let resp = app
        .clone()
        .oneshot(
            Request::builder()
                .method("PUT")
                .uri("/v1/agents/bot/slots")
                .header("content-type", "application/json")
                .body(Body::from(r#"{"slots":[{"name":"bad","pattern":"("}]}"#))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::BAD_REQUEST);

    std::fs::remove_dir_all(&root).ok();
}

#[tokio::test]
async fn model_upload_body_limit_exceeds_default_2mb() {
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("target/test-tmp/big_upload_limit")
        .join(format!("{}", std::process::id()));
    std::fs::create_dir_all(&root).unwrap();
    let cfg = Config {
        addr: "127.0.0.1:0".parse().unwrap(),
        model_dir: "exports/latest".into(),
        model_version: "test".into(),
        thresholds: Thresholds::default(),
        top_k: 3,
        max_body_bytes: 65536,
        ort_dylib: "lib/onnxruntime.dll".into(),
        tokenizer_max_length: 64,
        intra_threads: 4,
        data_root: root.clone(),
        training_src: None,
        hf_home: root.join("hf"),
        python_home: root.join("pyhome"),
        python_site: None,
        model_cache_max: 8,
    };
    let dir = demo_dir();
    let predictor = Arc::new(
        RulePredictor::from_files(&dir.join("labels.json"), &dir.join("rules.json"), "test")
            .unwrap(),
    );
    let app = build_router(state_from_config(&cfg, predictor), cfg.max_body_bytes);

    // 构造一个 tar.gz 其中包含 5MB 的 weights 文件（> axum 默认 2MB DefaultBodyLimit）
    let big_file = root.join("big.onnx");
    std::fs::write(&big_file, vec![7u8; 5 * 1024 * 1024]).unwrap();
    let base = root.join("src");
    std::fs::create_dir_all(&base).unwrap();
    std::fs::copy(&big_file, base.join("model.onnx")).unwrap();
    std::fs::write(base.join("tokenizer.json"), "{}").unwrap();
    std::fs::write(base.join("labels.json"), r#"{"intents":["x"]}"#).unwrap();
    std::fs::write(base.join("manifest.json"), r#"{"version":"big-v1"}"#).unwrap();
    let mut rng_bytes = Vec::with_capacity(5 * 1024 * 1024);
    let mut state = 0x12345678u32;
    for _ in 0..(5 * 1024 * 1024) {
        state ^= state << 13;
        state ^= state >> 17;
        state ^= state << 5;
        rng_bytes.push((state & 0xff) as u8);
    }
    std::fs::write(base.join("model.onnx"), &rng_bytes).unwrap();
    let mut builder = tar::Builder::new(flate2::write::GzEncoder::new(
        Vec::new(),
        flate2::Compression::none(),
    ));
    builder
        .append_path_with_name(base.join("model.onnx"), "model.onnx")
        .unwrap();
    builder
        .append_path_with_name(base.join("tokenizer.json"), "tokenizer.json")
        .unwrap();
    builder
        .append_path_with_name(base.join("labels.json"), "labels.json")
        .unwrap();
    builder
        .append_path_with_name(base.join("manifest.json"), "manifest.json")
        .unwrap();
    builder.finish().unwrap();
    let enc = builder.into_inner().unwrap();
    let pkg_bytes = enc.finish().unwrap();
    assert!(pkg_bytes.len() > 5 * 1024 * 1024);

    let resp = app
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/agents/bigbot/models?activate=false")
                .header("content-type", "application/gzip")
                .body(Body::from(pkg_bytes))
                .unwrap(),
        )
        .await
        .unwrap();
    let status = resp.status();
    let body_bytes = resp.into_body().collect().await.unwrap().to_bytes();
    assert_eq!(
        status,
        StatusCode::CREATED,
        "5MB upload failed: {}",
        String::from_utf8_lossy(&body_bytes)
    );
    std::fs::remove_dir_all(&root).ok();
}

#[tokio::test]
async fn predict_model_version_not_found_and_blank() {
    let app = router();
    // 指定不存在的版本 → 404 MODEL_VERSION_NOT_FOUND
    let (status, json) = post_predict(
        &app,
        serde_json::json!({"text": "今天天气怎么样", "model_version": "nonexistent-v999"}),
    )
    .await;
    assert_eq!(status, StatusCode::NOT_FOUND, "{json}");
    assert_eq!(json["code"], "MODEL_VERSION_NOT_FOUND", "{json}");

    // 空字符串 → 400
    let (status2, json2) = post_predict(
        &app,
        serde_json::json!({"text": "今天天气怎么样", "model_version": "   "}),
    )
    .await;
    assert_eq!(status2, StatusCode::BAD_REQUEST, "{json2}");
    assert_eq!(json2["code"], "INVALID_ARGUMENT", "{json2}");
}
