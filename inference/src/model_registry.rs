//! 模型注册表：按 agent 维护「当前生效预测器」，支持热切换与本地记录。
//!
//! - 预测侧：`get(agent_id)` 返回 Arc 快照，在途请求不受切换影响
//! - 切换侧：`activate` 先加载 + 预热新模型，成功后再替换；失败不改现状
//! - 模型记录内存缓存，变更时持久化到 `<data_root>/agents/<agent_id>/models.json`（tmp + rename）

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, RwLock};

use serde::{Deserialize, Serialize};

use crate::model::Predictor;
use crate::onnx_model::OnnxPredictor;

pub const DEFAULT_KEY: &str = "__default__";
pub const DEFAULT_MODEL_CACHE_MAX: usize = 8;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ModelStatus {
    Active,
    Deprecated,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModelRecord {
    pub agent_id: String,
    pub version: String,
    pub model_dir: String,
    pub status: ModelStatus,
    pub metrics: serde_json::Value,
    pub created_at: String,
}

struct CachedModel {
    predictor: Arc<dyn Predictor>,
    last_used_tick: u64,
}

#[derive(Debug)]
pub enum VersionLookupError {
    NotFound(String),
    LoadFailed(String),
}

pub struct ModelRegistry {
    slots: RwLock<HashMap<String, Arc<dyn Predictor>>>,
    records: RwLock<HashMap<String, Vec<ModelRecord>>>,
    slot_rules: RwLock<HashMap<String, Vec<crate::preprocess::SlotRule>>>,
    version_cache: Mutex<HashMap<String, CachedModel>>,
    cache_capacity: usize,
    cache_tick: std::sync::atomic::AtomicU64,
    pub data_root: PathBuf,
    ort_dylib: PathBuf,
    tokenizer_max_length: usize,
    intra_threads: usize,
}

impl ModelRegistry {
    pub fn new(
        data_root: impl Into<PathBuf>,
        ort_dylib: impl Into<PathBuf>,
        tokenizer_max_length: usize,
        intra_threads: usize,
    ) -> Self {
        Self::with_cache_capacity(
            data_root,
            ort_dylib,
            tokenizer_max_length,
            intra_threads,
            DEFAULT_MODEL_CACHE_MAX,
        )
    }

    pub fn with_cache_capacity(
        data_root: impl Into<PathBuf>,
        ort_dylib: impl Into<PathBuf>,
        tokenizer_max_length: usize,
        intra_threads: usize,
        cache_capacity: usize,
    ) -> Self {
        Self {
            slots: RwLock::new(HashMap::new()),
            records: RwLock::new(HashMap::new()),
            slot_rules: RwLock::new(HashMap::new()),
            version_cache: Mutex::new(HashMap::new()),
            cache_capacity: cache_capacity.max(1),
            cache_tick: std::sync::atomic::AtomicU64::new(1),
            data_root: data_root.into(),
            ort_dylib: ort_dylib.into(),
            tokenizer_max_length,
            intra_threads,
        }
    }

    pub fn slot_rules(&self, agent_id: &str) -> Vec<crate::preprocess::SlotRule> {
        if let Some(r) = self
            .slot_rules
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .get(agent_id)
        {
            return r.clone();
        }
        if let Some(r) = self
            .slot_rules
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .get(DEFAULT_KEY)
        {
            return r.clone();
        }
        let p = self.agent_dir(agent_id).join("slots.json");
        if let Ok(raw) = std::fs::read_to_string(&p) {
            if let Ok(rules) = serde_json::from_str::<Vec<crate::preprocess::SlotRule>>(&raw) {
                self.slot_rules
                    .write()
                    .unwrap_or_else(|e| e.into_inner())
                    .insert(agent_id.to_string(), rules.clone());
                return rules;
            }
        }
        Vec::new()
    }

    pub fn set_slot_rules(
        &self,
        agent_id: &str,
        rules: Vec<crate::preprocess::SlotRule>,
        persist: bool,
    ) -> Result<(), String> {
        if persist {
            let dir = self.agent_dir(agent_id);
            std::fs::create_dir_all(&dir).map_err(|e| format!("create {}: {e}", dir.display()))?;
            let tmp = dir.join("slots.json.tmp");
            std::fs::write(&tmp, serde_json::to_string_pretty(&rules).unwrap())
                .map_err(|e| format!("write slots.json: {e}"))?;
            std::fs::rename(&tmp, dir.join("slots.json"))
                .map_err(|e| format!("rename slots.json: {e}"))?;
        }
        self.slot_rules
            .write()
            .unwrap_or_else(|e| e.into_inner())
            .insert(agent_id.to_string(), rules);
        Ok(())
    }

    pub fn agent_dir(&self, agent_id: &str) -> PathBuf {
        self.data_root.join("agents").join(agent_id)
    }

    pub fn set_default(&self, predictor: Arc<dyn Predictor>) {
        self.write_slots()
            .insert(DEFAULT_KEY.to_string(), predictor);
    }

    pub fn get(&self, agent_id: &str) -> Option<Arc<dyn Predictor>> {
        let map = self.slots.read().unwrap_or_else(|e| e.into_inner());
        map.get(agent_id).or_else(|| map.get(DEFAULT_KEY)).cloned()
    }

    /// 按全局模型版本号取模型：命中缓存直接返回；未命中则从本地模型记录查找并自动加载（带 LRU 淘汰）。
    pub fn get_by_version(&self, version: &str) -> Result<Arc<dyn Predictor>, VersionLookupError> {
        self.get_by_version_with(version, |dir, ver| {
            let p: Arc<dyn Predictor> = Arc::new(OnnxPredictor::from_dir(
                dir,
                ver,
                self.tokenizer_max_length,
                &self.ort_dylib,
                self.intra_threads,
            )?);
            p.predict("预热")
                .map_err(|e| format!("warmup failed: {e}"))?;
            Ok(p)
        })
    }

    /// 可注入 loader 的版本查询实现（供单元测试使用）。
    pub fn get_by_version_with<F>(
        &self,
        version: &str,
        mut loader: F,
    ) -> Result<Arc<dyn Predictor>, VersionLookupError>
    where
        F: FnMut(&Path, &str) -> Result<Arc<dyn Predictor>, String>,
    {
        let version = version.trim();
        if version.is_empty() {
            return Err(VersionLookupError::NotFound("(empty)".into()));
        }

        // 1. 先查内存缓存
        {
            let mut cache = self.version_cache.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(entry) = cache.get_mut(version) {
                entry.last_used_tick = self
                    .cache_tick
                    .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                return Ok(entry.predictor.clone());
            }
        }

        // 2. 查模型记录（先查内存 records，再扫磁盘 agents/*/models.json）
        let record = self.find_record_any_agent(version);

        // 3. 用全局加载互斥串行化「双检缓存 → 加载 → 入缓存」，避免并发重复加载大模型
        static LOAD_MUTEX: std::sync::OnceLock<Mutex<()>> = std::sync::OnceLock::new();
        let _guard = LOAD_MUTEX
            .get_or_init(|| Mutex::new(()))
            .lock()
            .unwrap_or_else(|e| e.into_inner());

        // 双检缓存
        {
            let mut cache = self.version_cache.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(entry) = cache.get_mut(version) {
                entry.last_used_tick = self
                    .cache_tick
                    .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                return Ok(entry.predictor.clone());
            }
        }

        let rec = record.ok_or_else(|| VersionLookupError::NotFound(version.to_string()))?;
        let dir = PathBuf::from(&rec.model_dir);
        let predictor = loader(&dir, version).map_err(VersionLookupError::LoadFailed)?;

        let mut cache = self.version_cache.lock().unwrap_or_else(|e| e.into_inner());
        let now_tick = self
            .cache_tick
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        cache.insert(
            version.to_string(),
            CachedModel {
                predictor: predictor.clone(),
                last_used_tick: now_tick,
            },
        );
        // 超出容量时按 LRU 淘汰（不会动 slots 里的 active 模型）
        while cache.len() > self.cache_capacity {
            let oldest_key = cache
                .iter()
                .min_by_key(|(_, v)| v.last_used_tick)
                .map(|(k, _)| k.clone());
            if let Some(k) = oldest_key {
                cache.remove(&k);
            } else {
                break;
            }
        }
        Ok(predictor)
    }

    fn find_record_any_agent(&self, version: &str) -> Option<ModelRecord> {
        // 先查内存缓存的 records
        {
            let all = self.records.read().unwrap_or_else(|e| e.into_inner());
            for list in all.values() {
                if let Some(r) = list.iter().find(|r| r.version == version) {
                    return Some(r.clone());
                }
            }
        }
        // 再扫描磁盘上各 agent 的 models.json
        let agents_dir = self.data_root.join("agents");
        let entries = std::fs::read_dir(&agents_dir).ok()?;
        for entry in entries.flatten() {
            if !entry.path().is_dir() {
                continue;
            }
            let agent_id = entry.file_name().to_string_lossy().to_string();
            for rec in self.load_from_disk(&agent_id) {
                if rec.version == version {
                    return Some(rec);
                }
            }
        }
        None
    }

    fn write_slots(&self) -> std::sync::RwLockWriteGuard<'_, HashMap<String, Arc<dyn Predictor>>> {
        self.slots.write().unwrap_or_else(|e| e.into_inner())
    }

    /// 加载新 ONNX 模型并切换为 agent 的生效版本（失败不改现状）。
    pub fn activate(
        &self,
        agent_id: &str,
        model_dir: &Path,
        version: &str,
        metrics: serde_json::Value,
    ) -> Result<ModelRecord, String> {
        let predictor: Arc<dyn Predictor> = Arc::new(OnnxPredictor::from_dir(
            model_dir,
            version,
            self.tokenizer_max_length,
            &self.ort_dylib,
            self.intra_threads,
        )?);
        predictor
            .predict("预热")
            .map_err(|e| format!("warmup failed: {e}"))?;
        self.write_slots().insert(agent_id.to_string(), predictor);
        // 模型包自带 slots.json 时，加载为该 agent 的默认槽位规则（持久化）
        let bundled_slots = model_dir.join("slots.json");
        if bundled_slots.is_file() {
            if let Ok(raw) = std::fs::read_to_string(&bundled_slots) {
                if let Ok(rules) = serde_json::from_str::<Vec<crate::preprocess::SlotRule>>(&raw) {
                    let _ = self.set_slot_rules(agent_id, rules, true);
                }
            }
        }
        self.record_model(agent_id, model_dir, version, metrics, ModelStatus::Active)
    }

    fn record_model(
        &self,
        agent_id: &str,
        model_dir: &Path,
        version: &str,
        metrics: serde_json::Value,
        status: ModelStatus,
    ) -> Result<ModelRecord, String> {
        let mut all = self.records.write().unwrap_or_else(|e| e.into_inner());
        let list = all.entry(agent_id.to_string()).or_default();
        if status == ModelStatus::Active {
            for r in list.iter_mut() {
                r.status = ModelStatus::Deprecated;
            }
        }
        let record = ModelRecord {
            agent_id: agent_id.to_string(),
            version: version.to_string(),
            model_dir: model_dir.display().to_string(),
            status,
            metrics,
            created_at: timestamp_now(),
        };
        if let Some(existing) = list.iter_mut().find(|r| r.version == version) {
            *existing = record.clone();
        } else {
            list.push(record.clone());
        }
        let snapshot = list.clone();
        drop(all);
        self.persist_records(agent_id, &snapshot)?;
        Ok(record)
    }

    /// 登记已导入但未立即激活的模型版本（不改动当前生效预测器）。
    pub fn register_imported(
        &self,
        agent_id: &str,
        model_dir: &Path,
        version: &str,
        metrics: serde_json::Value,
    ) -> Result<ModelRecord, String> {
        let already_active = self
            .list(agent_id)
            .into_iter()
            .any(|r| r.version == version && r.status == ModelStatus::Active);
        let status = if already_active {
            ModelStatus::Active
        } else {
            ModelStatus::Deprecated
        };
        self.record_model(agent_id, model_dir, version, metrics, status)
    }

    /// 启动时从磁盘恢复各 agent 记录的 active 模型到内存槽位（单个失败只告警不影响其它）。
    pub fn restore_active(&self) {
        self.restore_active_with(|agent_id, rec| {
            self.activate(
                agent_id,
                Path::new(&rec.model_dir),
                &rec.version,
                rec.metrics.clone(),
            )
            .map(|_| ())
        });
    }

    pub fn restore_active_with<F>(&self, mut loader: F)
    where
        F: FnMut(&str, &ModelRecord) -> Result<(), String>,
    {
        let agents_dir = self.data_root.join("agents");
        let Ok(entries) = std::fs::read_dir(&agents_dir) else {
            return;
        };
        for entry in entries.flatten() {
            if !entry.path().is_dir() {
                continue;
            }
            let agent_id = entry.file_name().to_string_lossy().to_string();
            let active: Vec<ModelRecord> = self
                .load_from_disk(&agent_id)
                .into_iter()
                .filter(|r| r.status == ModelStatus::Active)
                .collect();
            for rec in active {
                if let Err(e) = loader(&agent_id, &rec) {
                    tracing::warn!(
                        agent_id = %agent_id,
                        version = %rec.version,
                        error = %e,
                        "failed to restore active model on startup; falling back"
                    );
                } else {
                    tracing::info!(agent_id = %agent_id, version = %rec.version, "restored active model");
                    self.records
                        .write()
                        .unwrap_or_else(|e| e.into_inner())
                        .insert(agent_id.clone(), self.load_from_disk(&agent_id));
                }
            }
        }
    }

    pub fn list(&self, agent_id: &str) -> Vec<ModelRecord> {
        let all = self.records.read().unwrap_or_else(|e| e.into_inner());
        if let Some(list) = all.get(agent_id) {
            return list.clone();
        }
        drop(all);
        let disk = self.load_from_disk(agent_id);
        self.records
            .write()
            .unwrap_or_else(|e| e.into_inner())
            .insert(agent_id.to_string(), disk.clone());
        disk
    }

    pub fn find_record(&self, agent_id: &str, version: &str) -> Option<ModelRecord> {
        self.list(agent_id)
            .into_iter()
            .find(|r| r.version == version)
    }

    fn records_path(&self, agent_id: &str) -> PathBuf {
        self.agent_dir(agent_id).join("models.json")
    }

    fn load_from_disk(&self, agent_id: &str) -> Vec<ModelRecord> {
        let raw: Vec<ModelRecord> = std::fs::read_to_string(self.records_path(agent_id))
            .ok()
            .and_then(|s| serde_json::from_str(&s).ok())
            .unwrap_or_default();
        let mut out: Vec<ModelRecord> = Vec::with_capacity(raw.len());
        for rec in raw {
            if let Some(existing) = out.iter_mut().find(|r| r.version == rec.version) {
                *existing = rec;
            } else {
                out.push(rec);
            }
        }
        out
    }

    fn persist_records(&self, agent_id: &str, list: &[ModelRecord]) -> Result<(), String> {
        let p = self.records_path(agent_id);
        if let Some(parent) = p.parent() {
            std::fs::create_dir_all(parent).map_err(|e| e.to_string())?;
        }
        let tmp = p.with_extension("json.tmp");
        let body = serde_json::to_string_pretty(list).map_err(|e| e.to_string())?;
        std::fs::write(&tmp, body).map_err(|e| format!("write {}: {e}", tmp.display()))?;
        std::fs::rename(&tmp, &p).map_err(|e| format!("rename to {}: {e}", p.display()))?;
        Ok(())
    }
}

pub fn timestamp_now() -> String {
    format!("epoch:{}", epoch_secs())
}

pub fn epoch_secs() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::{Candidate, Prediction};

    struct FakePredictor;
    impl Predictor for FakePredictor {
        fn predict(&self, _text: &str) -> Result<Prediction, String> {
            Ok(Prediction {
                candidates: vec![Candidate {
                    intent: "test".into(),
                    score: 0.99,
                }],
            })
        }
        fn version(&self) -> &str {
            "fake"
        }
    }

    #[test]
    fn fallback_to_default_when_agent_has_none() {
        let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("target/test-tmp/reg_a");
        std::fs::create_dir_all(&root).unwrap();
        let reg = ModelRegistry::new(&root, "lib/onnxruntime.dll", 64, 2);
        assert!(reg.get("a").is_none());
        reg.set_default(Arc::new(FakePredictor));
        assert!(reg.get("a").unwrap().version() == "fake");
    }

    #[test]
    fn activate_missing_model_keeps_previous() {
        let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("target/test-tmp/reg_b");
        std::fs::create_dir_all(&root).unwrap();
        let reg = ModelRegistry::new(&root, "lib/onnxruntime.dll", 64, 2);
        reg.set_default(Arc::new(FakePredictor));
        let err = reg.activate(
            "a",
            Path::new("nonexistent-dir"),
            "v1",
            serde_json::json!({}),
        );
        assert!(err.is_err());
        assert_eq!(reg.get("a").unwrap().version(), "fake");
    }

    #[test]
    fn restore_active_restores_persisted_records() {
        let root = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("target/test-tmp/reg_restore")
            .join(crate::model_registry::epoch_secs().to_string() + "-" + &next_seq().to_string());
        let reg = ModelRegistry::new(&root, "lib/onnxruntime.dll", 64, 2);
        reg.register_imported(
            "bot",
            Path::new("data/models/bot/v1"),
            "v1",
            serde_json::json!({}),
        )
        .unwrap();
        reg.activate("bot", Path::new("nonexistent"), "v1", serde_json::json!({}))
            .unwrap_err();
        // 手工模拟一次曾激活成功留下的 active 记录
        let dir = root.join("agents/bot");
        let records = vec![ModelRecord {
            agent_id: "bot".into(),
            version: "v-restored".into(),
            model_dir: "data/models/bot/v-restored".into(),
            status: ModelStatus::Active,
            metrics: serde_json::json!({"acc": 0.95}),
            created_at: timestamp_now(),
        }];
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(
            dir.join("models.json"),
            serde_json::to_string_pretty(&records).unwrap(),
        )
        .unwrap();

        let reg2 = ModelRegistry::new(&root, "lib/onnxruntime.dll", 64, 2);
        let called = std::cell::RefCell::new(Vec::new());
        reg2.restore_active_with(|agent_id, rec| {
            called
                .borrow_mut()
                .push((agent_id.to_string(), rec.version.clone()));
            Ok(())
        });
        assert_eq!(
            called.into_inner(),
            vec![("bot".to_string(), "v-restored".to_string())]
        );
        std::fs::remove_dir_all(&root).ok();
    }

    fn next_seq() -> u64 {
        static S: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);
        S.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
    }
}

#[cfg(test)]
mod version_cache_tests {
    use super::*;
    use crate::model::{Candidate, Prediction};
    use std::sync::atomic::{AtomicUsize, Ordering};

    struct VerPredictor(String);
    impl Predictor for VerPredictor {
        fn predict(&self, _text: &str) -> Result<Prediction, String> {
            Ok(Prediction {
                candidates: vec![Candidate {
                    intent: self.0.clone(),
                    score: 0.99,
                }],
            })
        }
        fn version(&self) -> &str {
            &self.0
        }
    }

    fn reg_with(cap: usize, name: &str) -> ModelRegistry {
        let root = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("target/test-tmp/ver_cache")
            .join(format!("{}-{}", name, crate::model_registry::epoch_secs()));
        std::fs::remove_dir_all(&root).ok();
        ModelRegistry::with_cache_capacity(&root, "lib/dummy", 64, 1, cap)
    }

    fn persist_record(reg: &ModelRegistry, agent: &str, version: &str) {
        reg.register_imported(
            agent,
            Path::new("dummy_dir"),
            version,
            serde_json::json!({}),
        )
        .unwrap();
    }

    #[test]
    fn loads_once_and_caches_across_agents() {
        let reg = reg_with(2, "once");
        persist_record(&reg, "owner-agent", "v-cross");
        let calls = AtomicUsize::new(0);
        let p1 = reg
            .get_by_version_with("v-cross", |_, ver| {
                calls.fetch_add(1, Ordering::SeqCst);
                Ok(Arc::new(VerPredictor(ver.to_string())))
            })
            .unwrap();
        let p2 = reg
            .get_by_version_with("v-cross", |_, ver| {
                calls.fetch_add(1, Ordering::SeqCst);
                Ok(Arc::new(VerPredictor(ver.to_string())))
            })
            .unwrap();
        assert_eq!(p1.version(), "v-cross");
        assert_eq!(p2.version(), "v-cross");
        assert_eq!(calls.load(Ordering::SeqCst), 1);
    }

    #[test]
    fn evicts_lru_when_exceeding_capacity() {
        let reg = reg_with(2, "lru");
        for v in ["v1", "v2", "v3"] {
            persist_record(&reg, "owner", v);
        }
        let calls = AtomicUsize::new(0);
        let load = |calls: &AtomicUsize| {
            reg.get_by_version_with("v1", |_, ver| {
                calls.fetch_add(1, Ordering::SeqCst);
                Ok(Arc::new(VerPredictor(ver.to_string())))
            })
            .unwrap();
        };
        // v1, v2 -> touch v1 -> insert v3 应淘汰 v2
        load(&calls);
        reg.get_by_version_with("v2", |_, ver| {
            calls.fetch_add(1, Ordering::SeqCst);
            Ok(Arc::new(VerPredictor(ver.to_string())))
        })
        .unwrap();
        load(&calls);
        reg.get_by_version_with("v3", |_, ver| {
            calls.fetch_add(1, Ordering::SeqCst);
            Ok(Arc::new(VerPredictor(ver.to_string())))
        })
        .unwrap();
        assert_eq!(calls.load(Ordering::SeqCst), 3);
        // v2 被淘汰，重新加载次数 +1
        reg.get_by_version_with("v2", |_, ver| {
            calls.fetch_add(1, Ordering::SeqCst);
            Ok(Arc::new(VerPredictor(ver.to_string())))
        })
        .unwrap();
        assert_eq!(calls.load(Ordering::SeqCst), 4);
    }

    #[test]
    fn missing_version_returns_not_found() {
        let reg = reg_with(2, "nf");
        match reg.get_by_version_with("no-such-version", |_, _| unreachable!()) {
            Err(e) => assert!(matches!(e, VersionLookupError::NotFound(_))),
            Ok(_) => panic!("expected NotFound error"),
        }
    }

    #[test]
    fn querying_by_version_does_not_change_active_slot() {
        let reg = reg_with(2, "active-safe");
        reg.set_default(Arc::new(VerPredictor("default-v".into())));
        persist_record(&reg, "botA", "other-v");
        let _ = reg
            .get_by_version_with("other-v", |_, ver| {
                Ok(Arc::new(VerPredictor(ver.to_string())))
            })
            .unwrap();
        assert_eq!(reg.get("botA").unwrap().version(), "default-v");
    }
}
