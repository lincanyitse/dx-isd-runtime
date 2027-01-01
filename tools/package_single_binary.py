#!/usr/bin/env python3
"""构建单文件 dx-isd 可执行程序（先编核心二进制 → 打运行时包 → 再编内嵌启动器）。

用法示例：
    python tools/package_single_binary.py --target x86_64-unknown-linux-gnu --name dx-isd-linux-x86_64
    python tools/package_single_binary.py --target x86_64-pc-windows-msvc --name dx-isd-windows-x86_64.exe
"""

from __future__ import annotations

import argparse
import hashlib
import os
import shutil
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
ORT_VERSION = "1.32.0"

ORT_ASSETS = {
    "x86_64-unknown-linux-gnu": (
        "onnxruntime-linux-x64-{ver}.tgz",
        "lib/libonnxruntime.so",
    ),
    "aarch64-unknown-linux-gnu": (
        "onnxruntime-linux-aarch64-{ver}.tgz",
        "lib/libonnxruntime.so",
    ),
    "x86_64-pc-windows-msvc": ("onnxruntime-win-x64-{ver}.zip", "lib/onnxruntime.dll"),
    "aarch64-pc-windows-msvc": (
        "onnxruntime-win-arm64-{ver}.zip",
        "lib/onnxruntime.dll",
    ),
    "aarch64-apple-darwin": (
        "onnxruntime-osx-arm64-{ver}.tgz",
        "lib/libonnxruntime.dylib",
    ),
}


def run(cmd: list[str], env: dict[str, str] | None = None, cwd: Path | None = None):
    print("+", " ".join(str(c) for c in cmd), flush=True)
    subprocess.run([str(c) for c in cmd], env=env, cwd=str(cwd) if cwd else None, check=True)


def ensure_ort(target: str) -> Path:
    archive_tpl, rel_lib = ORT_ASSETS[target]
    archive_name = archive_tpl.format(ver=ORT_VERSION)
    dest_dir = ROOT / "inference" / "lib"
    dest_dir.mkdir(parents=True, exist_ok=True)
    lib_name = Path(rel_lib).name
    local = dest_dir / lib_name
    if local.is_file() and local.stat().st_size > 1_000_000:
        print(f"using existing {local}")
        return local

    cache_dir = ROOT / "dist" / "ort-cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    archive_path = cache_dir / archive_name
    url = (
        f"https://github.com/microsoft/onnxruntime/releases/download/v{ORT_VERSION}/{archive_name}"
    )
    if not archive_path.is_file():
        import urllib.request

        print(f"downloading {url} ...")
        req = urllib.request.Request(url, headers={"User-Agent": "dx-isd-build"})
        with urllib.request.urlopen(req, timeout=180) as resp:
            archive_path.write_bytes(resp.read())

    import tarfile
    import zipfile

    if archive_name.endswith(".zip"):
        with zipfile.ZipFile(archive_path) as zf:
            data = zf.read(
                f"onnxruntime-win-x64-{ORT_VERSION}/{rel_lib}"
                if "x64" in archive_name
                else f"onnxruntime-win-arm64-{ORT_VERSION}/{rel_lib}"
            )
    else:
        with tarfile.open(archive_path, "r:gz") as tf:
            candidates = [
                m
                for m in tf.getmembers()
                if m.isfile()
                and (
                    (f"/{rel_lib}." in m.name and m.size > 1_000_000)
                    or m.name.endswith(f"/{rel_lib}")
                )
            ]
            if not candidates:
                raise RuntimeError(f"{rel_lib} not found in {archive_path}")
            data = tf.extractfile(candidates[0]).read()
    local.write_bytes(data)
    print(f"extracted {local} ({len(data)} bytes)")
    return local


def find_python(target: str) -> str:
    candidates = ["python3.12", "python3", "python"]
    for name in candidates:
        exe = shutil.which(name)
        if exe:
            out = subprocess.run(
                [
                    exe,
                    "-c",
                    "import sys; assert sys.version_info[:2]==(3,12), sys.version; print(sys.base_prefix)",
                ],
                capture_output=True,
                text=True,
            )
            if out.returncode == 0:
                return exe
    raise RuntimeError(
        "Python 3.12 interpreter not found on PATH; run actions/setup-python with 3.12 first"
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="Build dx-isd single binary")
    parser.add_argument("--target", required=True, choices=list(ORT_ASSETS.keys()))
    parser.add_argument("--name", required=True, help="Final output file name in dist/")
    args = parser.parse_args()

    py = find_python(args.target)
    base_prefix = subprocess.check_output(
        [py, "-c", "import sys; print(sys.base_prefix)"], text=True
    ).strip()
    ort_lib = ensure_ort(args.target)

    cargo = shutil.which("cargo") or "cargo"
    env = dict(os.environ, PYO3_PYTHON=py)
    inf_dir = ROOT / "inference"

    # 1. 核心二进制（不带 bundled-runtime feature，因此单测和普通逻辑不变）
    run(
        [
            cargo,
            "build",
            "--release",
            "--target",
            args.target,
            "--bin",
            "intent-inference",
        ],
        env=env,
        cwd=inf_dir,
    )

    core_bin = (
        inf_dir
        / "target"
        / args.target
        / "release"
        / ("intent-inference.exe" if "windows" in args.target else "intent-inference")
    )
    if not core_bin.is_file():
        raise RuntimeError(f"core binary not found at {core_bin}")

    # 2. 组装运行时 tar.gz
    bundle = ROOT / "dist" / f"runtime-{args.target}.tar.gz"
    run(
        [
            py,
            str(ROOT / "tools" / "build_runtime_bundle.py"),
            "--target",
            args.target,
            "--out",
            str(bundle),
            "--core-bin",
            str(core_bin),
            "--ort-lib",
            str(ort_lib),
            "--python-home",
            base_prefix,
            "--repo-root",
            str(ROOT),
        ],
        env=env,
    )

    # 3. 编译内嵌运行时包的启动器（最终交付的单文件）
    launcher_env = dict(env, DX_ISD_BUNDLE_TAR=str(bundle.resolve()))
    run(
        [
            cargo,
            "build",
            "--release",
            "--target",
            args.target,
            "--features",
            "bundled-runtime",
            "--bin",
            "dx-isd",
        ],
        env=launcher_env,
        cwd=inf_dir,
    )

    launcher_bin = (
        inf_dir
        / "target"
        / args.target
        / "release"
        / ("dx-isd.exe" if "windows" in args.target else "dx-isd")
    )
    dist_dir = ROOT / "dist"
    dist_dir.mkdir(parents=True, exist_ok=True)
    out_file = dist_dir / args.name
    shutil.copy2(launcher_bin, out_file)
    if "windows" not in args.target:
        out_file.chmod(0o755)

    sha = hashlib.sha256(out_file.read_bytes()).hexdigest()
    sha_file = Path(str(out_file) + ".sha256")
    sha_file.write_text(f"{sha}  {out_file.name}\n", "utf-8")
    print(f"\nsingle binary ready: {out_file} ({out_file.stat().st_size / 1024 / 1024:.1f} MB)")
    print(f"sha256: {sha}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
