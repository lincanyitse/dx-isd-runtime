//! 单文件启动器核心逻辑（仅在 `--features bundled-runtime` 编译时链接进 `dx-isd` 二进制）。
//!
//! 工作方式：把内嵌的运行时包（核心二进制、libonnxruntime、libpython、Python 标准库、
//! 训练源码）解压到本地缓存目录（带并发锁与 `.complete` 标记），设置好动态库与默认资产
//! 环境变量后启动核心二进制（Unix 下 exec 替换当前进程，PID 不变）。
//!
//! 若本机已具备 Python 3.12 训练依赖（torch/transformers）或运行过 `setup_trainer_env.py`，
//! 自动开启进程内训练；否则训练接口保持 503，推理与模型管理正常工作。

use std::fs;
use std::io;
use std::path::{Component, Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

use flate2::read::GzDecoder;
use sha2::{Digest, Sha256};

pub const BUNDLE_TAR_GZ: &[u8] =
    include_bytes!(concat!(env!("OUT_DIR"), "/dx_isd_runtime_bundle.tar.gz"));

fn digest_hex(bytes: &[u8]) -> String {
    hex_lower(&Sha256::digest(bytes))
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

fn cache_root() -> PathBuf {
    if let Some(dir) = std::env::var_os("DX_ISD_RUNTIME_DIR") {
        return PathBuf::from(dir);
    }
    if cfg!(target_os = "windows") {
        if let Some(local) = std::env::var_os("LOCALAPPDATA") {
            return PathBuf::from(local).join("dx-isd");
        }
    } else if cfg!(target_os = "macos") {
        if let Some(home) = std::env::var_os("HOME") {
            return PathBuf::from(home).join("Library/Caches/dx-isd");
        }
    }
    if let Some(home) = std::env::var_os("HOME") {
        return PathBuf::from(home).join(".cache/dx-isd");
    }
    std::env::temp_dir().join("dx-isd-cache")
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

fn safe_unpack<R: io::Read>(reader: R, dest: &Path) -> io::Result<()> {
    let mut archive = tar::Archive::new(GzDecoder::new(reader));
    fs::create_dir_all(dest)?;
    for entry in archive.entries()? {
        let mut entry = entry?;
        let et = entry.header().entry_type();
        if et.is_gnu_longname()
            || et.is_gnu_longlink()
            || et.as_byte() == b'x'
            || et.as_byte() == b'g'
        {
            continue;
        }
        if !et.is_file() && !et.is_dir() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("unsupported entry type in bundle: {et:?}"),
            ));
        }
        let raw = entry.path()?.into_owned();
        let mut rel = PathBuf::new();
        for comp in raw.components() {
            match comp {
                Component::Normal(c) => rel.push(c),
                Component::CurDir => {}
                _ => {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidData,
                        format!("unsafe path in bundle: {}", raw.display()),
                    ))
                }
            }
        }
        if rel.as_os_str().is_empty() {
            continue;
        }
        let out = dest.join(&rel);
        if et.is_dir() {
            fs::create_dir_all(&out)?;
        } else {
            if let Some(p) = out.parent() {
                fs::create_dir_all(p)?;
            }
            let mut f = fs::File::create(&out)?;
            io::copy(&mut entry, &mut f)?;
            #[cfg(unix)]
            if let Ok(mode) = entry.header().mode() {
                use std::os::unix::fs::PermissionsExt;
                let _ = fs::set_permissions(&out, fs::Permissions::from_mode(mode | 0o500));
            }
        }
    }
    Ok(())
}

fn ensure_extracted(cache_dir: &Path, lock_path: &Path) -> io::Result<()> {
    let marker = cache_dir.join(".complete");
    if marker.is_file() {
        return Ok(());
    }
    let parent = cache_dir.parent().unwrap_or(Path::new("."));
    fs::create_dir_all(parent)?;

    let deadline = Instant::now() + Duration::from_secs(300);
    let lock_file = loop {
        match fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(lock_path)
        {
            Ok(f) => break f,
            Err(e) if e.kind() == io::ErrorKind::AlreadyExists => {
                if marker.is_file() {
                    return Ok(());
                }
                if Instant::now() > deadline {
                    return Err(io::Error::new(
                        io::ErrorKind::TimedOut,
                        format!(
                            "timed out waiting for runtime extraction lock {}",
                            lock_path.display()
                        ),
                    ));
                }
                std::thread::sleep(Duration::from_millis(300));
            }
            Err(e) => return Err(e),
        }
    };

    let result = (|| {
        if marker.is_file() {
            return Ok(());
        }
        let tmp = parent.join(format!(
            ".extracting-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_millis())
                .unwrap_or(0)
        ));
        if tmp.exists() {
            let _ = fs::remove_dir_all(&tmp);
        }
        eprintln!(
            "[dx-isd] extracting embedded runtime to {} ...",
            cache_dir.display()
        );
        safe_unpack(BUNDLE_TAR_GZ, &tmp)?;
        fs::write(tmp.join(".complete"), b"ok\n")?;
        if cache_dir.exists() {
            let _ = fs::remove_dir_all(cache_dir);
        }
        fs::rename(&tmp, cache_dir)?;
        Ok(())
    })();

    drop(lock_file);
    let _ = fs::remove_file(lock_path);
    result
}

fn venv_site_in(venv_root: &Path) -> Option<PathBuf> {
    let candidates = if cfg!(target_os = "windows") {
        vec![venv_root.join("Lib/site-packages")]
    } else {
        vec![
            venv_root.join("lib/python3.12/site-packages"),
            venv_root.join("lib64/python3.12/site-packages"),
        ]
    };
    candidates.into_iter().find(|p| p.is_dir())
}

fn has_torch(site: &Path) -> bool {
    site.join("torch").is_dir() && site.join("transformers").is_dir()
}

fn find_site_packages(rt: &Path) -> Option<PathBuf> {
    if let Some(site) = std::env::var_os("INFERENCE_PYTHON_SITE").map(PathBuf::from) {
        if has_torch(&site) {
            return Some(site);
        }
    }
    let bundled_venv = rt.join("train-venv");
    if let Some(site) = venv_site_in(&bundled_venv).filter(|s| has_torch(s)) {
        return Some(site);
    }
    if let Some(venv) = std::env::var_os("VIRTUAL_ENV").map(PathBuf::from) {
        if let Some(site) = venv_site_in(&venv).filter(|s| has_torch(s)) {
            return Some(site);
        }
    }
    // 通过 PATH 中的 python 命令探测 site-packages（仅在前面都未命中时执行一次）
    let python_candidates: &[&str] = if cfg!(target_os = "windows") {
        &["python3.12.exe", "python.exe"]
    } else {
        &["python3.12", "python3"]
    };
    for py in python_candidates {
        let probe = Command::new(py)
            .args([
                "-c",
                "import sysconfig; print(sysconfig.get_paths().get('purelib') or '')",
            ])
            .stdin(Stdio::null())
            .stderr(Stdio::null())
            .output();
        if let Ok(out) = probe {
            if out.status.success() {
                let s = String::from_utf8_lossy(&out.stdout).trim().to_string();
                if !s.is_empty() {
                    let pb = PathBuf::from(s);
                    if has_torch(&pb) {
                        return Some(pb);
                    }
                }
            }
        }
    }
    None
}

#[cfg(unix)]
fn prepend_env_path(key: &str, dir: &Path) {
    let mut parts = vec![dir.to_path_buf()];
    if let Some(old) = std::env::var_os(key) {
        parts.extend(std::env::split_paths(&old));
    }
    if let Ok(joined) = std::env::join_paths(parts) {
        std::env::set_var(key, joined);
    }
}

pub fn run_single_binary() -> ! {
    let hash = digest_hex(BUNDLE_TAR_GZ);
    let short = &hash[..16];
    let root = cache_root();
    let cache_dir = root.join(format!("runtime-{short}"));
    let lock_path = root.join(format!("runtime-{short}.lock"));

    if let Err(e) = ensure_extracted(&cache_dir, &lock_path) {
        eprintln!("dx-isd: failed to unpack embedded runtime: {e}");
        std::process::exit(70);
    }

    let exe_name = if cfg!(target_os = "windows") {
        "intent-inference.exe"
    } else {
        "intent-inference"
    };
    let core_bin = cache_dir.join("bin").join(exe_name);
    if !core_bin.is_file() {
        eprintln!("dx-isd: core binary missing at {}", core_bin.display());
        std::process::exit(71);
    }

    if std::env::var_os("INFERENCE_ORT_DYLIB").is_none() {
        std::env::set_var(
            "INFERENCE_ORT_DYLIB",
            cache_dir.join("lib").join(default_ort_lib_name()),
        );
    }
    if std::env::var_os("INFERENCE_DATA_ROOT").is_none() {
        let cwd = std::env::current_dir().unwrap_or_else(|_| PathBuf::from("."));
        std::env::set_var("INFERENCE_DATA_ROOT", cwd.join("data"));
    }

    #[cfg(target_os = "linux")]
    prepend_env_path("LD_LIBRARY_PATH", &cache_dir.join("lib"));
    #[cfg(target_os = "macos")]
    prepend_env_path("DYLD_LIBRARY_PATH", &cache_dir.join("lib"));

    let pyhome = cache_dir.join("pyhome");
    let pyhome_stdlib_ok = if cfg!(target_os = "windows") {
        pyhome.join("Lib").is_dir()
    } else {
        pyhome.join("lib/python3.12").is_dir()
    };
    if std::env::var_os("PYTHONHOME").is_none() && pyhome_stdlib_ok {
        std::env::set_var("PYTHONHOME", &pyhome);
    }

    if std::env::var_os("INFERENCE_TRAINING_SRC").is_none() {
        let default_src = cache_dir.join("python-src");
        if default_src.join("intent_training").is_dir() {
            if let Some(site) = find_site_packages(&cache_dir) {
                std::env::set_var("INFERENCE_PYTHON_SITE", &site);
                std::env::set_var("INFERENCE_TRAINING_SRC", &default_src);
            } else {
                let script = cache_dir.join("tools/setup_trainer_env.py");
                eprintln!(
                    "[dx-isd] embedded training disabled (no torch/transformers environment found).\n\
                     [dx-isd] inference & model management are available. To enable in-process training, run:\n\
                     [dx-isd]   python {} --dir {}\n\
                     [dx-isd] then restart this binary (it will auto-detect <runtime>/train-venv).",
                    script.display(),
                    cache_dir.display()
                );
            }
        }
    }

    let mut cmd = Command::new(&core_bin);
    cmd.args(std::env::args_os().skip(1));
    cmd.stdin(Stdio::inherit())
        .stdout(Stdio::inherit())
        .stderr(Stdio::inherit());

    #[cfg(unix)]
    {
        use std::os::unix::process::CommandExt;
        let err = cmd.exec();
        eprintln!("dx-isd: failed to exec core binary: {err}");
        std::process::exit(72);
    }

    #[cfg(not(unix))]
    {
        match spawn_windows_with_job(&core_bin, &mut cmd) {
            Ok(code) => std::process::exit(code),
            Err(e) => {
                eprintln!("dx-isd: failed to start core binary: {e}");
                std::process::exit(73);
            }
        }
    }
}

/// Windows 下将核心进程绑定到 KILL_ON_JOB_CLOSE 的 Job Object：
/// 当启动器进程退出或被终止（含 taskkill / 关闭控制台）时，核心进程自动一并结束，不残留孤儿进程。
#[cfg(windows)]
fn spawn_windows_with_job(_core_bin: &Path, cmd: &mut Command) -> io::Result<i32> {
    use std::os::windows::io::AsRawHandle;
    use windows_sys::Win32::Foundation::CloseHandle;
    use windows_sys::Win32::System::JobObjects::{
        AssignProcessToJobObject, CreateJobObjectW, JobObjectExtendedLimitInformation,
        SetInformationJobObject, JOBOBJECT_EXTENDED_LIMIT_INFORMATION,
        JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE,
    };

    unsafe {
        let job = CreateJobObjectW(std::ptr::null(), std::ptr::null());
        if job.is_null() {
            return Err(io::Error::last_os_error());
        }
        let mut info: JOBOBJECT_EXTENDED_LIMIT_INFORMATION = std::mem::zeroed();
        info.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
        let ok = SetInformationJobObject(
            job,
            JobObjectExtendedLimitInformation,
            &info as *const _ as *const std::ffi::c_void,
            std::mem::size_of::<JOBOBJECT_EXTENDED_LIMIT_INFORMATION>() as u32,
        );
        if ok == 0 {
            let err = io::Error::last_os_error();
            CloseHandle(job);
            return Err(err);
        }

        let child = cmd.spawn()?;
        if AssignProcessToJobObject(job, child.as_raw_handle() as _) == 0 {
            // Job 赋值失败（例如外层进程受更严格 Job 约束时）：改为前台等待兜底
            let _ = CloseHandle(job);
            let status = child.wait_with_output();
            return match status {
                Ok(out) => Ok(out.status.code().unwrap_or(1)),
                Err(e) => Err(e),
            };
        }

        // Job handle 随启动器进程退出关闭，内核自动终止核心进程
        let result = child.wait_with_output();
        let _ = CloseHandle(job);
        match result {
            Ok(out) => Ok(out.status.code().unwrap_or(1)),
            Err(e) => Err(e),
        }
    }
}
