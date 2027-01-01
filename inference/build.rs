//! 将 python3.dll / python312.dll 放到 exe 所在目录（及 deps），保证测试与运行时能加载到。

use std::path::PathBuf;
use std::process::Command;

fn main() {
    println!("cargo:rerun-if-env-changed=PYO3_PYTHON");
    println!("cargo:rerun-if-env-changed=DX_ISD_BUNDLE_TAR");
    let out_dir = PathBuf::from(std::env::var("OUT_DIR").unwrap());
    // OUT_DIR = target/<profile>/build/<pkg>-<hash>/out → profile_dir = 上三级
    let profile_dir = match out_dir.ancestors().nth(3) {
        Some(p) => p.to_path_buf(),
        None => return,
    };
    let deps_dir = profile_dir.join("deps");

    let py = std::env::var("PYO3_PYTHON").unwrap_or_else(|_| "python".into());
    let base = Command::new(&py)
        .args(["-c", "import sys; print(sys.base_prefix)"])
        .output()
        .ok()
        .filter(|o| o.status.success())
        .and_then(|o| String::from_utf8(o.stdout).ok())
        .map(|s| s.trim().to_string());

    if let Some(base) = base {
        for dll in ["python3.dll", "python312.dll"] {
            let src = PathBuf::from(&base).join(dll);
            if src.exists() {
                for dir in [&profile_dir, &deps_dir] {
                    let dst = dir.join(dll);
                    if !dst.exists()
                        || std::fs::metadata(&src).map(|m| m.len()).ok()
                            != std::fs::metadata(&dst).map(|m| m.len()).ok()
                    {
                        let _ = std::fs::copy(&src, &dst);
                    }
                }
            }
        }
        // 同时记录 base_prefix 供运行时配置 PYTHONHOME 使用
        println!("cargo:rustc-env=INTENT_PYTHON_BASE_PREFIX={}", base);
    }

    if std::env::var_os("CARGO_FEATURE_BUNDLED_RUNTIME").is_some() {
        let tar = std::env::var("DX_ISD_BUNDLE_TAR").expect(
            "DX_ISD_BUNDLE_TAR (path to runtime .tar.gz) is required for feature bundled-runtime",
        );
        let bytes = std::fs::read(&tar)
            .unwrap_or_else(|e| panic!("cannot read DX_ISD_BUNDLE_TAR {tar}: {e}"));
        let out_file = out_dir.join("dx_isd_runtime_bundle.tar.gz");
        std::fs::write(&out_file, bytes).expect("write embedded bundle to OUT_DIR");
        println!("cargo:rerun-if-changed={tar}");
    }
}
