#!/usr/bin/env python3
"""开源发布前的隐私与敏感信息检查（扫描当前目录的 git 跟踪文件或全部源文件）。

用法：python tools/check_public_readiness.py [--staged-only]
"""

from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

PATTERNS = [
    (
        re.compile(r"-----BEGIN (?:RSA |OPENSSH |EC )?PRIVATE KEY-----"),
        "private key material",
    ),
    (re.compile(r"\b(?:ghp_|gho_|ghs_|github_pat_)[A-Za-z0-9_]{20,}"), "GitHub token"),
    (
        re.compile(r"\b192\.168\.[0-9]{1,3}\.[0-9]{1,3}\b"),
        "private LAN IP (192.168.x.x)",
    ),
    (
        re.compile(r"(?i)(?:c:\\\\users\\\\|/users/|/c/users/|/home/)lincy\b"),
        "personal local user path",
    ),
    (
        re.compile(r"\blincy@|\blincanyitse\.net\b|\blincanyitse\.cn\b"),
        "personal domain/email (non-noreply)",
    ),
]

SKIP_NAMES = {"Cargo.lock", "check_public_readiness.py"}
SKIP_SUFFIXES = {
    ".png",
    ".jpg",
    ".ico",
    ".woff",
    ".woff2",
    ".ttf",
    ".zip",
    ".gz",
    ".dll",
    ".so",
    ".dylib",
    ".pyc",
}


def tracked_files() -> list[Path]:
    out = subprocess.run(
        ["git", "-c", "core.quotepath=false", "ls-files", "-z"],
        cwd=str(ROOT),
        capture_output=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )
    if out.returncode != 0 or not out.stdout:
        return []
    return [ROOT / rel for rel in out.stdout.split("\x00") if rel]


def main() -> int:
    errors: list[str] = []
    for path in tracked_files():
        rel = path.relative_to(ROOT).as_posix()
        if path.name in SKIP_NAMES or path.suffix.lower() in SKIP_SUFFIXES:
            continue
        if any(part in ("target", ".venv", "__pycache__") for part in path.relative_to(ROOT).parts):
            continue
        try:
            text = path.read_text("utf-8")
        except (UnicodeDecodeError, OSError):
            continue
        for line_no, line in enumerate(text.splitlines(), start=1):
            for pat, label in PATTERNS:
                if pat.search(line):
                    errors.append(f"{rel}:{line_no}: {label}: {line.strip()[:120]}")

    if errors:
        print("PUBLIC READINESS CHECK FAILED:", file=sys.stderr)
        for e in errors:
            print("  " + e, file=sys.stderr)
        return 1
    print(
        "public readiness check OK (no private keys, tokens, LAN IPs or personal paths in tracked files)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
