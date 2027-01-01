#!/usr/bin/env python3
"""组装 dx-isd 单文件二进制内嵌的运行时包（.tar.gz）。

包内容（解压后目录结构）：
  bin/intent-inference[.exe]   核心 Rust 推理/训练服务
  lib/libonnxruntime.*         ONNX Runtime 官方动态库
  lib/libpython3.12.*          Python 3.12 共享库（Windows 为 python3.dll + python312.dll 于 bin/）
  pyhome/lib/python3.12/...    Python 3.12 标准库（剔除测试/示例/第三方包以减小体积）
  python-src/intent_training/  训练 Python 源码包
  python-src/requirements.txt  训练依赖清单（供 setup_trainer_env.py 使用）
  assets/labels.json, rules.json  默认规则兜底资产
  tools/setup_trainer_env.py   训练环境一键搭建脚本
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import tarfile
from pathlib import Path

STDLIB_EXCLUDE = {
    "__pycache__",
    "test",
    "tests",
    "site-packages",
    "dist-packages",
    "tkinter",
    "idlelib",
    "turtledemo",
    "pydoc_data",
    "ensurepip",
}


def copy_filtered_stdlib(src: Path, dst: Path) -> None:
    dst.mkdir(parents=True, exist_ok=True)
    for item in src.iterdir():
        if item.name in STDLIB_EXCLUDE or item.name.endswith(".pyc"):
            continue
        if item.is_symlink():
            continue
        target = dst / item.name
        try:
            if item.is_dir():
                copy_filtered_stdlib(item, target)
            elif item.is_file():
                shutil.copyfile(item, target)
        except OSError as exc:
            raise RuntimeError(f"failed to copy stdlib entry {item} -> {target}: {exc}") from exc


def copy_ignore(_dir: str, names: list[str]) -> set[str]:
    return {n for n in names if n in ("__pycache__", ".pytest_cache") or n.endswith(".pyc")}


def run(cmd: list[str], cwd: Path | None = None) -> None:
    print("+", " ".join(str(c) for c in cmd))
    subprocess.run([str(c) for c in cmd], cwd=str(cwd) if cwd else None, check=True)


def main() -> int:
    parser = argparse.ArgumentParser(description="Build embedded runtime bundle tar.gz")
    parser.add_argument("--target", required=True, help="Rust target triple")
    parser.add_argument("--out", required=True, help="Output .tar.gz path")
    parser.add_argument("--core-bin", required=True, help="Compiled intent-inference binary path")
    parser.add_argument("--ort-lib", required=True, help="Path to libonnxruntime (.so/.dll/.dylib)")
    parser.add_argument("--python-home", required=True, help="Python 3.12 base_prefix directory")
    parser.add_argument("--repo-root", default=str(Path(__file__).resolve().parent.parent))
    args = parser.parse_args()

    repo = Path(args.repo_root).resolve()
    pyhome = Path(args.python_home).resolve()
    out = Path(args.out).resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    stage = out.parent / f"stage-{args.target.replace('/', '_')}"
    if stage.exists():
        shutil.rmtree(stage)
    (stage / "bin").mkdir(parents=True)
    (stage / "lib").mkdir(parents=True)
    (stage / "tools").mkdir(parents=True)
    (stage / "python-src").mkdir(parents=True)

    # 1. 核心二进制（Unix 上去符号减小体积）
    is_win = args.target.endswith("windows-msvc") or "windows-gnu" in args.target
    core_name = "intent-inference.exe" if is_win else "intent-inference"
    shutil.copy2(args.core_bin, stage / "bin" / core_name)
    if not is_win and args.target in (
        "x86_64-unknown-linux-gnu",
        "aarch64-unknown-linux-gnu",
        "aarch64-apple-darwin",
    ):
        strip_tool = "strip"
        run([strip_tool, str(stage / "bin" / core_name)]) if shutil.which(strip_tool) else None
    # 2. onnxruntime 动态库与 libpython
    shutil.copy2(args.ort_lib, stage / "lib" / Path(args.ort_lib).name)
    if is_win:
        for dll in ("python3.dll", "python312.dll"):
            src = pyhome / dll
            if src.is_file():
                shutil.copy2(src, stage / "bin" / dll)
        py_exe = pyhome / "python.exe"
        if py_exe.is_file() and not py_exe.is_symlink():
            py_dst_dir = stage / "pyhome"
            py_dst_dir.mkdir(parents=True, exist_ok=True)
            shutil.copy2(py_exe, py_dst_dir / "python.exe")
    else:
        lib_candidates: list[Path] = []
        for pattern in ("libpython3.12.so*", "libpython3.12.dylib"):
            lib_candidates.extend((pyhome / "lib").glob(pattern))
        if "darwin" in args.target and (pyhome / "Python").is_file():
            # Python.framework 根部的 Python 即 libpython3.12 实体（或 lib/libpython3.12.dylib 指向它）
            lib_candidates.append(pyhome / "Python")
        if not lib_candidates:
            for pattern in ("libpython3.12.so*", "libpython3.12.dylib"):
                lib_candidates.extend(pyhome.parent.glob(f"lib/{pattern}"))

        copied_soname = False
        seen_targets: set[str] = set()
        for src in lib_candidates:
            if not src.exists():
                continue
            resolved = src.resolve()
            if "darwin" in args.target:
                # macOS 只内嵌一份实体 libpython3.12.dylib
                if resolved.name != "Python" and "libpython3.12" not in resolved.name:
                    continue
                out_name = "libpython3.12.dylib"
                if (
                    not (pyhome / "lib" / "libpython3.12.dylib").exists()
                    and resolved == (pyhome / "Python").resolve()
                ):
                    resolved = pyhome / "Python"
            else:
                out_name = src.name
            target_lib = stage / "lib" / out_name
            if str(target_lib) in seen_targets:
                continue
            seen_targets.add(str(target_lib))
            shutil.copyfile(resolved, target_lib)
            if out_name.endswith(".so.1.0"):
                copied_soname = True
        if not is_win and not list((stage / "lib").glob("libpython3.12*")):
            raise RuntimeError(f"libpython3.12 shared library not found under {pyhome}")
        if "linux" in args.target and not copied_soname:
            print(
                "warning: libpython3.12.so.1.0 not found, bundled libpython files:",
                [p.name for p in (stage / "lib").iterdir()],
            )

        # libpython 放在 lib/ 下，与 core 的 SONAME 对应（若 core NEEDED libpython3.12.so.1.0）
        for so in (stage / "lib").glob("libpython3.12.so"):
            target = so.with_name("libpython3.12.so.1.0")
            if not target.exists():
                shutil.copy2(so, target)

        # 内嵌同版本 python 可执行文件到 pyhome/bin，供 setup_trainer_env.py 创建完全同版本 venv
        py_bin_dir = pyhome / "bin"
        py_dst_bin = stage / "pyhome" / "bin"
        py_dst_bin.mkdir(parents=True, exist_ok=True)
        for cand in (py_bin_dir / "python3.12", py_bin_dir / "python3", py_bin_dir / "python"):
            if cand.is_file() and not cand.is_symlink():
                shutil.copy2(cand, py_dst_bin / "python3.12")
                break

        # macOS：libpython3.12.dylib 常是指向 ../Python 的软链接，跟随链接复制实体并修正 install_name/rpath
        if "darwin" in args.target:
            for dylib in list((stage / "lib").glob("libpython3.12*.dylib")):
                subprocess.run(
                    [
                        "install_name_tool",
                        "-id",
                        "@rpath/libpython3.12.dylib",
                        str(dylib),
                    ],
                    check=False,
                )
            core_path = stage / "bin" / core_name
            otool_out = subprocess.check_output(["otool", "-L", str(core_path)], text=True)
            for line in otool_out.splitlines()[1:]:
                lib_ref = line.strip().split(" ")[0]
                if "python3.12" in lib_ref or "/Python" in lib_ref:
                    subprocess.run(
                        [
                            "install_name_tool",
                            "-change",
                            lib_ref,
                            "@rpath/libpython3.12.dylib",
                            str(core_path),
                        ],
                        check=True,
                    )
            subprocess.run(
                ["install_name_tool", "-add_rpath", "@loader_path/../lib", str(core_path)],
                check=False,
            )
            # strip / install_name_tool 会破坏 Apple 代码签名，统一重新 ad-hoc 签名
            for signed in list((stage / "lib").glob("libpython3.12*.dylib")) + [core_path]:
                run(["codesign", "--force", "--sign", "-", str(signed)])

    # 3. Python 3.12 标准库
    stdlib_candidates = [
        pyhome / "lib" / "python3.12",
        pyhome / "Lib",
    ]
    stdlib_src = next((p for p in stdlib_candidates if p.is_dir()), None)
    if stdlib_src is None:
        raise RuntimeError(f"python3.12 stdlib directory not found under {pyhome}")
    if is_win:
        # Windows 的 PYTHONHOME 期望 Lib/ 目录（或 python312.zip）
        copy_filtered_stdlib(stdlib_src, stage / "pyhome" / "Lib")
        dlls = pyhome / "DLLs"
        if dlls.is_dir():
            shutil.copytree(dlls, stage / "pyhome" / "DLLs", ignore=copy_ignore)
    else:
        copy_filtered_stdlib(stdlib_src, stage / "pyhome" / "lib" / "python3.12")
        # pyo3 / libpython 也依赖 lib-dynload / lib-dynload 在 lib/python3.12/lib-dynload（已包含在子目录拷贝中）

    # 4. 训练源码与依赖文件
    shutil.copytree(
        repo / "training" / "src" / "intent_training",
        stage / "python-src" / "intent_training",
        ignore=copy_ignore,
    )
    shutil.copy2(
        repo / "training" / "requirements.txt",
        stage / "python-src" / "requirements.txt",
    )
    shutil.copy2(
        repo / "tools" / "setup_trainer_env.py",
        stage / "tools" / "setup_trainer_env.py",
    )

    # 5. 打成 .tar.gz（统一设置 mode，保证脚本与二进制可执行）
    with tarfile.open(out, "w:gz") as tf:
        for path in sorted(stage.rglob("*")):
            rel = path.relative_to(stage).as_posix()
            info = tf.gettarinfo(str(path), arcname=rel)
            info.mode = (
                0o755
                if path.is_dir()
                or path.suffix in (".sh", ".py")
                or "bin/" in rel
                or "lib" in rel
                and not is_win
                else 0o644
            )
            if path.is_file():
                with open(path, "rb") as f:
                    tf.addfile(info, f)
            else:
                tf.addfile(info)
    shutil.rmtree(stage)
    print(f"runtime bundle written: {out} ({out.stat().st_size / 1024 / 1024:.1f} MB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
