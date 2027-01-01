#!/usr/bin/env python3
"""为单文件 dx-isd 搭建进程内训练环境（Python 3.12 + CPU torch + transformers 等）。

用法（任意装有 Python 3.10+ 的终端运行即可）：
    python tools/setup_trainer_env.py [--dir <安装目录>] [--mirror <pypi镜像>] [--torch-index <torch源>]

行为：
  1. 下载单文件 uv 到 <安装目录>/tools/（如本机已有 uv 则直接使用）；
  2. 在 <安装目录>/train-venv 创建隔离 Python 3.12 环境并安装 CPU torch 与 requirements.txt；
  3. 若 --dir 指向单文件释放的运行时根目录，下次启动单文件会自动探测 train-venv 并开启训练。
"""

from __future__ import annotations

import argparse
import io
import os
import platform
import shutil
import subprocess
import sys
import tarfile
import urllib.request
import zipfile
from pathlib import Path

UV_VERSION = "0.8.11"


def uv_asset_name() -> str:
    sysname = sys.platform
    machine = platform.machine().lower()
    arch = "aarch64" if machine in ("arm64", "aarch64") else "x86_64"
    if sysname == "win32":
        return f"uv-{arch}-pc-windows-msvc.zip"
    if sysname == "darwin":
        return f"uv-{arch}-apple-darwin.tar.gz"
    return f"uv-{arch}-unknown-linux-gnu.tar.gz"


def download(url: str) -> bytes:
    print(f"downloading {url} ...")
    req = urllib.request.Request(url, headers={"User-Agent": "dx-isd-setup-trainer"})
    with urllib.request.urlopen(req, timeout=120) as resp:
        return resp.read()


def ensure_uv(tools_dir: Path) -> Path:
    exe_name = "uv.exe" if sys.platform == "win32" else "uv"
    local = tools_dir / exe_name
    if local.is_file():
        return local
    found = shutil.which("uv")
    if found:
        return Path(found)
    tools_dir.mkdir(parents=True, exist_ok=True)
    asset = uv_asset_name()
    url = f"https://github.com/astral-sh/uv/releases/download/{UV_VERSION}/{asset}"
    data = download(url)
    if asset.endswith(".zip"):
        with zipfile.ZipFile(io.BytesIO(data)) as zf:
            member = next(n for n in zf.namelist() if n.endswith(exe_name))
            local.write_bytes(zf.read(member))
    else:
        with tarfile.open(fileobj=io.BytesIO(data), mode="r:gz") as tf:
            member = next(
                m for m in tf.getmembers() if m.name.endswith("/" + exe_name) or m.name == exe_name
            )
            f = tf.extractfile(member)
            if f is None:
                raise RuntimeError("failed to extract uv binary")
            local.write_bytes(f.read())
    local.chmod(0o755)
    return local


def find_requirements(install_dir: Path) -> Path:
    here = Path(__file__).resolve().parent
    candidates = [
        install_dir / "python-src" / "requirements.txt",
        install_dir.parent / "python-src" / "requirements.txt",
        here.parent / "training" / "requirements.txt",
        here / "requirements.txt",
    ]
    for c in candidates:
        if c.is_file():
            return c
    fallback = install_dir / "requirements.txt"
    fallback.write_text(
        "torch>=2.4\ntransformers>=4.45\nscikit-learn>=1.5\nnumpy>=1.26\npyyaml>=6.0\n"
        "onnx>=1.16\nonnxscript>=0.1\ndatasets>=2.20\naccelerate>=1.1\n",
        "utf-8",
    )
    return fallback


def site_packages_of(venv: Path) -> Path:
    py = venv / ("Scripts/python.exe" if sys.platform == "win32" else "bin/python")
    out = subprocess.check_output(
        [str(py), "-c", "import sysconfig; print(sysconfig.get_paths()['purelib'])"],
        text=True,
    ).strip()
    return Path(out)


def find_embedded_python(install_dir: Path) -> tuple[Path | None, Path | None]:
    here = Path(__file__).resolve().parent
    for rt in (install_dir, here.parent):
        if sys.platform == "win32":
            exe = rt / "pyhome" / "python.exe"
            if exe.is_file():
                return exe, rt / "pyhome"
        else:
            exe = rt / "pyhome" / "bin" / "python3.12"
            lib = rt / "pyhome" / "lib" / "python3.12"
            if exe.is_file() and lib.is_dir():
                return exe, rt / "pyhome"
    return None, None


def main() -> int:
    parser = argparse.ArgumentParser(description="Setup dx-isd embedded training environment")
    parser.add_argument("--dir", default=None, help="安装目录（默认当前目录下的 dx-isd-trainer）")
    mirror_default = os.environ.get("PIP_INDEX", "https://pypi.org/simple")
    parser.add_argument("--mirror", default=mirror_default)
    is_arm64 = platform.machine().lower() in ("arm64", "aarch64")
    default_torch_idx = mirror_default if is_arm64 else "https://download.pytorch.org/whl/cpu"
    parser.add_argument(
        "--torch-index",
        default=default_torch_idx,
        help="torch wheel 索引（Linux aarch64 默认 PyPI）",
    )
    args = parser.parse_args()

    install_dir = (
        Path(args.dir).resolve() if args.dir else (Path.cwd() / "dx-isd-trainer").resolve()
    )
    install_dir.mkdir(parents=True, exist_ok=True)
    uv = ensure_uv(install_dir / "tools")

    venv = install_dir / "train-venv"
    env = dict(os.environ)
    py_exe, py_home_dir = find_embedded_python(install_dir)
    if py_exe is not None and py_home_dir is not None:
        print(f"using embedded Python 3.12 at {py_exe} (PYTHONHOME={py_home_dir})")
        env["PYTHONHOME"] = str(py_home_dir)
        if sys.platform == "win32":
            dlls = py_home_dir / "DLLs"
            env["PATH"] = (
                str(py_home_dir) + os.pathsep + str(dlls) + os.pathsep + env.get("PATH", "")
            )
        print(f"creating venv at {venv} ...")
        subprocess.run([str(py_exe), "-m", "venv", str(venv)], check=True, env=env)
    else:
        print(f"creating venv at {venv} (python 3.12 via uv) ...")
        subprocess.run([str(uv), "venv", "--python", "3.12", str(venv)], check=True, env=env)

    req_file = find_requirements(install_dir)
    install_env = dict(os.environ)
    install_env.pop("PYTHONHOME", None)
    install_env["UV_PYTHON"] = str(
        venv / ("Scripts/python.exe" if sys.platform == "win32" else "bin/python")
    )
    print("installing CPU torch ...")
    subprocess.run(
        [
            str(uv),
            "pip",
            "install",
            "--python",
            str(venv),
            "--index-url",
            args.torch_index,
            "torch>=2.4",
        ],
        check=True,
        env=install_env,
    )
    print(f"installing training deps from {req_file} via {args.mirror} ...")
    subprocess.run(
        [
            str(uv),
            "pip",
            "install",
            "--python",
            str(venv),
            "--default-index",
            args.mirror,
            "-r",
            str(req_file),
        ],
        check=True,
        env=install_env,
    )

    site = site_packages_of(venv)
    print("\nTrainer environment ready!")
    print(f"site-packages: {site}")
    print("Start single-file binary with:")
    print(f"  export INFERENCE_PYTHON_SITE={site}  # Windows: set INFERENCE_PYTHON_SITE={site}")
    print("(or put train-venv under the runtime directory to enable auto-detection)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
