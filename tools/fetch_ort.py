#!/usr/bin/env python3
"""下载对应平台的官方 onnxruntime 动态库到 inference/lib/（仅标准库）。

用法：
    python tools/fetch_ort.py [--version 1.32.0] [--platform auto]
"""

from __future__ import annotations

import argparse
import io
import platform
import sys
import tarfile
import urllib.request
import zipfile
from pathlib import Path

PLATFORMS = {
    "win-x64": ("onnxruntime-win-x64-{ver}.zip", "onnxruntime.dll"),
    "win-arm64": ("onnxruntime-win-arm64-{ver}.zip", "onnxruntime.dll"),
    "linux-x64": ("onnxruntime-linux-x64-{ver}.tgz", "libonnxruntime.so"),
    "linux-aarch64": ("onnxruntime-linux-aarch64-{ver}.tgz", "libonnxruntime.so"),
    "osx-arm64": ("onnxruntime-osx-arm64-{ver}.tgz", "libonnxruntime.dylib"),
}


def detect_platform() -> str:
    sysname = sys.platform
    machine = platform.machine().lower()
    arch = "aarch64" if machine in ("arm64", "aarch64") else "x64"
    if sysname == "win32":
        return f"win-{arch}"
    if sysname == "darwin":
        return f"osx-{arch}"
    return f"linux-{arch}"


def fetch(url: str) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": "dx-isd-fetch-ort"})
    with urllib.request.urlopen(req, timeout=120) as resp:
        return resp.read()


def extract_lib(data: bytes, archive_name: str, lib_name: str) -> bytes:
    if archive_name.endswith(".zip"):
        with zipfile.ZipFile(io.BytesIO(data)) as zf:
            for name in zf.namelist():
                if name.endswith(f"/lib/{lib_name}") or name.endswith(f"/lib/{lib_name}.1.32"):
                    return zf.read(name)
                if name.endswith(lib_name) and "/lib/" in name:
                    return zf.read(name)
    else:
        with tarfile.open(fileobj=io.BytesIO(data), mode="r:gz") as tf:
            # 官方 tar 包内 lib/libonnxruntime.so 是符号链接，实体是 libonnxruntime.so.1.32.0
            for member in tf.getmembers():
                if (
                    member.isfile()
                    and f"/lib/{lib_name}." in member.name
                    and member.size > 1_000_000
                ):
                    f = tf.extractfile(member)
                    if f:
                        return f.read()
            for member in tf.getmembers():
                if member.isfile() and member.name.endswith(f"/lib/{lib_name}"):
                    f = tf.extractfile(member)
                    if f:
                        return f.read()
    raise RuntimeError(f"{lib_name} not found in {archive_name}")


def main() -> int:
    parser = argparse.ArgumentParser(description="Download official libonnxruntime")
    parser.add_argument("--version", default="1.32.0")
    parser.add_argument("--platform", default="auto", choices=["auto", *PLATFORMS.keys()])
    parser.add_argument("--out", default="inference/lib")
    args = parser.parse_args()

    plat = detect_platform() if args.platform == "auto" else args.platform
    archive_tpl, lib_name = PLATFORMS[plat]
    archive_name = archive_tpl.format(ver=args.version)
    url = (
        f"https://github.com/microsoft/onnxruntime/releases/download/v{args.version}/{archive_name}"
    )

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / lib_name
    if out_path.is_file() and out_path.stat().st_size > 1_000_000:
        print(f"already present: {out_path} ({out_path.stat().st_size} bytes)")
        return 0

    print(f"downloading {url} ...")
    data = fetch(url)
    blob = extract_lib(data, archive_name, lib_name)
    out_path.write_bytes(blob)
    print(f"saved {out_path} ({len(blob)} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
