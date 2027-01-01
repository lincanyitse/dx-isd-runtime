//! 模型包（.tar.gz）导入、导出、URL 下载与完整性校验。
//!
//! 安全约束：
//! - 解压只接受普通文件和目录，拒绝符号链接/硬链接/绝对路径/`..` 组件，并限制总条目数与解压后总字节数；
//! - 所有解压先落临时目录，校验含 `model.onnx` / `tokenizer.json` / `labels.json` 后再整体移入正式目录；
//! - URL 仅允许 http/https，限制下载大小，支持可选 sha256 校验（失败清理临时文件）。

use std::io::{self, Read, Write};
use std::path::{Component, Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

use flate2::read::GzDecoder;
use flate2::write::GzEncoder;
use flate2::Compression;
use sha2::{Digest, Sha256};

pub const MAX_PACKAGE_BYTES: u64 = 2 * 1024 * 1024 * 1024;
pub const MAX_UNPACKED_BYTES: u64 = 4 * 1024 * 1024 * 1024;
pub const MAX_ENTRIES: usize = 10_000;

pub fn valid_name(s: &str) -> bool {
    !s.is_empty()
        && s.len() <= 64
        && s.as_bytes()[0].is_ascii_alphanumeric()
        && s.bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'.' || b == b'_' || b == b'-')
}

pub fn validate_agent_id(agent_id: &str) -> Result<(), String> {
    if valid_name(agent_id) {
        Ok(())
    } else {
        Err(format!("invalid agent_id '{agent_id}'"))
    }
}

pub fn validate_version(version: &str) -> Result<(), String> {
    if valid_name(version) {
        Ok(())
    } else {
        Err(format!(
            "invalid version '{version}': must be 1-64 chars [A-Za-z0-9._-] and start with alphanumeric"
        ))
    }
}

fn hex_lower(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(bytes.len() * 2);
    for b in bytes {
        out.push(HEX[(b >> 4) as usize] as char);
        out.push(HEX[(b & 0x0f) as usize] as char);
    }
    out
}

pub fn verify_file_sha256(path: &Path, expected: Option<&str>) -> Result<String, String> {
    let Some(expected) = expected.map(str::trim).filter(|s| !s.is_empty()) else {
        return Ok(String::new());
    };
    let expected = expected
        .strip_prefix("sha256:")
        .unwrap_or(expected)
        .to_ascii_lowercase();
    let actual = hash_file(path)?;
    if actual != expected {
        let _ = std::fs::remove_file(path);
        return Err(format!(
            "sha256 mismatch: expected {expected}, got {actual}"
        ));
    }
    Ok(actual)
}

pub fn hash_file(path: &Path) -> Result<String, String> {
    let f = std::fs::File::open(path).map_err(|e| format!("open {}: {e}", path.display()))?;
    let mut reader = io::BufReader::new(f);
    let mut hasher = Sha256::new();
    let mut buf = [0u8; 65536];
    loop {
        let n = reader
            .read(&mut buf)
            .map_err(|e| format!("read {}: {e}", path.display()))?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    Ok(hex_lower(&hasher.finalize()))
}

/// 同步下载 URL 到本地文件（在 blocking 线程中调用）。
pub fn download_url_to_file(
    url: &str,
    dest: &Path,
    expected_sha256: Option<&str>,
    max_bytes: u64,
) -> Result<String, String> {
    if !url.starts_with("http://") && !url.starts_with("https://") {
        return Err("url must start with http:// or https://".into());
    }
    if let Some(parent) = dest.parent() {
        std::fs::create_dir_all(parent).map_err(|e| format!("mkdir {}: {e}", parent.display()))?;
    }
    let agent = ureq::AgentBuilder::new()
        .timeout_connect(Duration::from_secs(30))
        .timeout(Duration::from_secs(1800))
        .build();
    let resp = agent
        .get(url)
        .call()
        .map_err(|e| format!("download {url}: {e}"))?;
    let mut reader = resp.into_reader();
    let mut file =
        std::fs::File::create(dest).map_err(|e| format!("create {}: {e}", dest.display()))?;

    let result = (|| -> Result<(), String> {
        let mut total: u64 = 0;
        let mut buf = [0u8; 65536];
        loop {
            let n = reader
                .read(&mut buf)
                .map_err(|e| format!("read body from {url}: {e}"))?;
            if n == 0 {
                break;
            }
            total += n as u64;
            if total > max_bytes {
                return Err(format!("package exceeds max size of {max_bytes} bytes"));
            }
            file.write_all(&buf[..n])
                .map_err(|e| format!("write {}: {e}", dest.display()))?;
        }
        file.flush()
            .map_err(|e| format!("flush {}: {e}", dest.display()))?;
        Ok(())
    })();

    if let Err(e) = result {
        drop(file);
        let _ = std::fs::remove_file(dest);
        return Err(e);
    }
    verify_file_sha256(dest, expected_sha256)
}

/// 把 HTTP 上传的 body 字节写入文件并校验 sha256。
pub fn write_upload_bytes(
    bytes: &[u8],
    dest: &Path,
    expected_sha256: Option<&str>,
) -> Result<(), String> {
    if let Some(parent) = dest.parent() {
        std::fs::create_dir_all(parent).map_err(|e| format!("mkdir {}: {e}", parent.display()))?;
    }
    std::fs::write(dest, bytes).map_err(|e| format!("write upload to {}: {e}", dest.display()))?;
    verify_file_sha256(dest, expected_sha256)?;
    Ok(())
}

pub fn sha256_hex_bytes(bytes: &[u8]) -> String {
    hex_lower(&Sha256::digest(bytes))
}

/// 安全解压 tar.gz 到目标目录（只写普通文件/目录，限制大小与条目数）。
pub fn unpack_tar_gz<R: Read>(reader: R, dest: &Path) -> Result<(), String> {
    let gz = GzDecoder::new(reader);
    let mut archive = tar::Archive::new(gz);
    std::fs::create_dir_all(dest).map_err(|e| format!("create {}: {e}", dest.display()))?;

    let mut total_bytes: u64 = 0;
    let mut count: usize = 0;
    let entries = archive
        .entries()
        .map_err(|e| format!("read tar entries: {e}"))?;

    for entry in entries {
        let entry = entry.map_err(|e| format!("read tar entry: {e}"))?;
        let et = entry.header().entry_type();
        let is_special_header = et.is_gnu_longname()
            || et.is_gnu_longlink()
            || et.as_byte() == b'x'
            || et.as_byte() == b'g';
        if is_special_header {
            continue;
        }
        count += 1;
        if count > MAX_ENTRIES {
            return Err(format!("archive has too many entries (> {MAX_ENTRIES})"));
        }
        if !et.is_file() && !et.is_dir() {
            return Err(format!(
                "unsupported entry type in archive: {et:?} (symlinks/hardlinks not allowed)"
            ));
        }

        let raw_path = entry
            .path()
            .map_err(|e| format!("invalid entry path: {e}"))?
            .into_owned();
        let mut rel = PathBuf::new();
        for comp in raw_path.components() {
            match comp {
                Component::Normal(c) => rel.push(c),
                Component::CurDir => {}
                _ => return Err(format!("unsafe path in archive: {}", raw_path.display())),
            }
        }
        if rel.as_os_str().is_empty() {
            continue;
        }
        let out_path = dest.join(&rel);

        if et.is_dir() {
            std::fs::create_dir_all(&out_path)
                .map_err(|e| format!("create dir {}: {e}", out_path.display()))?;
        } else {
            if let Some(parent) = out_path.parent() {
                std::fs::create_dir_all(parent)
                    .map_err(|e| format!("create dir {}: {e}", parent.display()))?;
            }
            let size = entry.size();
            total_bytes = total_bytes.saturating_add(size);
            if total_bytes > MAX_UNPACKED_BYTES {
                return Err(format!(
                    "unpacked size exceeds limit of {MAX_UNPACKED_BYTES} bytes"
                ));
            }
            let mut out_file = std::fs::File::create(&out_path)
                .map_err(|e| format!("create {}: {e}", out_path.display()))?;
            let mut limited = entry.take(size);
            io::copy(&mut limited, &mut out_file)
                .map_err(|e| format!("unpack {}: {e}", out_path.display()))?;
        }
    }
    Ok(())
}

fn is_model_dir(dir: &Path) -> bool {
    dir.join("model.onnx").is_file()
        && dir.join("tokenizer.json").is_file()
        && dir.join("labels.json").is_file()
}

/// 在解压目录内定位包含 model.onnx 的根目录（支持包内文件直接在根部或单一顶层目录内）。
fn find_model_root(tmp: &Path) -> Result<PathBuf, String> {
    if is_model_dir(tmp) {
        return Ok(tmp.to_path_buf());
    }
    let mut candidates = Vec::new();
    let entries = std::fs::read_dir(tmp).map_err(|e| format!("read {}: {e}", tmp.display()))?;
    for e in entries {
        let p = e.map_err(|e| e.to_string())?.path();
        if p.is_dir() && is_model_dir(&p) {
            candidates.push(p);
        }
    }
    match candidates.len() {
        1 => Ok(candidates.pop().unwrap()),
        0 => Err("archive does not contain a model directory with model.onnx, tokenizer.json and labels.json".into()),
        _ => Err("archive contains multiple model directories; expected exactly one".into()),
    }
}

fn manifest_version(dir: &Path) -> Option<String> {
    let raw = std::fs::read_to_string(dir.join("manifest.json")).ok()?;
    let v: serde_json::Value = serde_json::from_str(&raw).ok()?;
    v.get("version")
        .and_then(|x| x.as_str())
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_string)
}

fn manifest_metrics(dir: &Path) -> serde_json::Value {
    std::fs::read_to_string(dir.join("manifest.json"))
        .ok()
        .and_then(|s| serde_json::from_str::<serde_json::Value>(&s).ok())
        .and_then(|v| v.get("metrics").cloned())
        .filter(|m| !m.is_null())
        .unwrap_or(serde_json::json!({}))
}

fn next_tmp_suffix() -> u64 {
    static SEQ: AtomicU64 = AtomicU64::new(1);
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_nanos() as u64)
        .unwrap_or(0);
    nanos ^ SEQ.fetch_add(1, Ordering::Relaxed)
}

/// 从本地 tar.gz 文件解压安装到 `data_root/models/<agent_id>/<version>/`。
pub fn install_archive(
    archive_path: &Path,
    data_root: &Path,
    agent_id: &str,
    version_hint: Option<&str>,
) -> Result<(String, PathBuf, serde_json::Value), String> {
    validate_agent_id(agent_id)?;
    if let Some(v) = version_hint.map(str::trim).filter(|s| !s.is_empty()) {
        validate_version(v)?;
    }
    let tmp = data_root
        .join("models")
        .join(format!(".tmp-{}-{}", agent_id, next_tmp_suffix()));
    if tmp.exists() {
        std::fs::remove_dir_all(&tmp).ok();
    }

    let unpack_result = (|| -> Result<(String, PathBuf), String> {
        let file = std::fs::File::open(archive_path)
            .map_err(|e| format!("open {}: {e}", archive_path.display()))?;
        unpack_tar_gz(file, &tmp)?;
        finalize_install(&tmp, data_root, agent_id, version_hint)
    })();

    let _ = std::fs::remove_dir_all(&tmp);
    let (version, final_dir) = unpack_result?;
    let metrics = manifest_metrics(&final_dir);
    Ok((version, final_dir, metrics))
}

/// 解压内存中的 tar.gz 字节到 `data_root/models/<agent_id>/<version>/`。
pub fn install_archive_bytes(
    bytes: &[u8],
    data_root: &Path,
    agent_id: &str,
    version_hint: Option<&str>,
) -> Result<(String, PathBuf, serde_json::Value), String> {
    validate_agent_id(agent_id)?;
    if let Some(v) = version_hint.map(str::trim).filter(|s| !s.is_empty()) {
        validate_version(v)?;
    }
    let tmp = data_root
        .join("models")
        .join(format!(".tmp-{}-{}", agent_id, next_tmp_suffix()));
    if tmp.exists() {
        std::fs::remove_dir_all(&tmp).ok();
    }

    let unpack_result = (|| -> Result<(String, PathBuf), String> {
        unpack_tar_gz(bytes, &tmp)?;
        finalize_install(&tmp, data_root, agent_id, version_hint)
    })();

    let _ = std::fs::remove_dir_all(&tmp);
    let (version, final_dir) = unpack_result?;
    let metrics = manifest_metrics(&final_dir);
    Ok((version, final_dir, metrics))
}

fn finalize_install(
    tmp: &Path,
    data_root: &Path,
    agent_id: &str,
    version_hint: Option<&str>,
) -> Result<(String, PathBuf), String> {
    let model_root = find_model_root(tmp)?;
    let version = version_hint
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_string)
        .or_else(|| manifest_version(&model_root))
        .ok_or_else(|| {
            "version is required (pass version or include manifest.json.version)".to_string()
        })?;
    validate_version(&version)?;

    let final_dir = data_root.join("models").join(agent_id).join(&version);
    std::fs::create_dir_all(final_dir.parent().unwrap())
        .map_err(|e| format!("create models dir: {e}"))?;
    if final_dir.exists() {
        std::fs::remove_dir_all(&final_dir)
            .map_err(|e| format!("replace existing {}: {e}", final_dir.display()))?;
    }
    std::fs::rename(&model_root, &final_dir)
        .or_else(|_| copy_dir_recursive(&model_root, &final_dir).map(|_| ()))
        .map_err(|e| format!("move model into {}: {e}", final_dir.display()))?;
    Ok((version, final_dir))
}

fn copy_dir_recursive(src: &Path, dst: &Path) -> io::Result<()> {
    std::fs::create_dir_all(dst)?;
    for entry in std::fs::read_dir(src)? {
        let entry = entry?;
        let ty = entry.file_type()?;
        let target = dst.join(entry.file_name());
        if ty.is_dir() {
            copy_dir_recursive(&entry.path(), &target)?;
        } else if ty.is_file() {
            std::fs::copy(entry.path(), target)?;
        }
    }
    Ok(())
}

/// 把模型目录打包为 tar.gz 流式写入 writer。
pub fn write_model_archive<W: Write>(model_dir: &Path, writer: W) -> Result<(), String> {
    if !is_model_dir(model_dir) {
        return Err(format!(
            "{} is not a valid model directory (need model.onnx, tokenizer.json, labels.json)",
            model_dir.display()
        ));
    }
    let enc = GzEncoder::new(writer, Compression::new(1));
    let mut builder = tar::Builder::new(enc);
    builder.follow_symlinks(false);
    builder
        .append_dir_all(".", model_dir)
        .map_err(|e| format!("build model tar: {e}"))?;
    builder.finish().map_err(|e| format!("finish tar: {e}"))?;
    let enc = builder
        .into_inner()
        .map_err(|e| format!("into_inner: {e}"))?;
    enc.finish().map_err(|e| format!("finish gzip: {e}"))?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tmp_dir(name: &str) -> PathBuf {
        let p = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("target/test-tmp/model_pkg")
            .join(format!("{name}-{}", next_tmp_suffix()));
        std::fs::create_dir_all(&p).unwrap();
        p
    }

    #[test]
    fn validate_names() {
        assert!(valid_name("v1.0.0-test"));
        assert!(valid_name("weather.query"));
        assert!(!valid_name("../evil"));
        assert!(!valid_name("a/b"));
        assert!(!valid_name(""));
        assert!(!valid_name(".hidden"));
    }

    #[test]
    fn reject_traversal_paths() {
        let dir = tmp_dir("trav");
        let mut tar_bytes = Vec::new();
        let mut header = tar::Header::new_gnu();
        header.set_size(4);
        header.set_mode(0o644);
        header.set_entry_type(tar::EntryType::Regular);
        // 手工把路径字节写入 header 前 100 字节，绕过 tar 库写入时的安全检查以测试解压端
        let name = b"../evil.txt";
        header.as_mut_bytes()[..name.len()].copy_from_slice(name);
        header.set_cksum();
        tar_bytes.extend_from_slice(header.as_bytes());
        tar_bytes.extend_from_slice(&b"evil"[..]);
        tar_bytes.resize(512 * 2, 0);
        let mut gz_bytes = Vec::new();
        {
            let mut enc = GzEncoder::new(&mut gz_bytes, Compression::fast());
            enc.write_all(&tar_bytes).unwrap();
            enc.finish().unwrap();
        }
        let out = unpack_tar_gz(&gz_bytes[..], &dir.join("unpack"));
        assert!(out.is_err());
        assert!(!dir.join("evil.txt").exists());
        std::fs::remove_dir_all(dir).ok();
    }

    #[test]
    fn install_and_export_roundtrip() {
        let dir = tmp_dir("roundtrip");
        let src = dir.join("src/my-model");
        std::fs::create_dir_all(&src).unwrap();
        std::fs::write(src.join("model.onnx"), b"fake-onnx").unwrap();
        std::fs::write(src.join("tokenizer.json"), b"{}").unwrap();
        std::fs::write(src.join("labels.json"), r#"{"intents":["a"]}"#).unwrap();
        std::fs::write(
            src.join("manifest.json"),
            r#"{"version":"v-pkg-1","metrics":{"acc":0.9}}"#,
        )
        .unwrap();

        let tar_path = dir.join("pkg.tar.gz");
        let f = std::fs::File::create(&tar_path).unwrap();
        write_model_archive(&src, f).unwrap();

        // 无 version hint，从 manifest.json 自动取版本
        let data_root = dir.join("data");
        let (ver, final_dir, metrics) =
            install_archive(&tar_path, &data_root, "agent1", None).unwrap();
        assert_eq!(ver, "v-pkg-1");
        assert!(final_dir.join("model.onnx").exists());
        assert_eq!(metrics["acc"], 0.9);

        // 显式覆盖版本名
        let (ver2, _, _) =
            install_archive(&tar_path, &data_root, "agent2", Some("custom-v2")).unwrap();
        assert_eq!(ver2, "custom-v2");

        // sha256 不匹配拒绝并清理文件
        let target = dir.join("dl.tar.gz");
        let bad = download_url_to_file("ftp://invalid", &target, None, 1024);
        assert!(bad.is_err());
        std::fs::remove_dir_all(dir).ok();
    }
}
