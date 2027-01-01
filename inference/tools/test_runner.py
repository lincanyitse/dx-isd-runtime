"""Cargo target runner：运行前把 python3.dll / python312.dll 复制到测试可执行文件目录。"""
import os
import shutil
import subprocess
import sys


def resolve_base_prefix() -> str:
    py = os.environ.get("PYO3_PYTHON", "python")
    try:
        out = subprocess.check_output([py, "-c", "import sys; print(sys.base_prefix)"], stderr=subprocess.DEVNULL)
        return out.decode().strip()
    except Exception:
        out = subprocess.check_output(["py", "-3.12", "-c", "import sys; print(sys.base_prefix)"])
        return out.decode().strip()


def main():
    exe = sys.argv[1]
    dst_dir = os.path.dirname(os.path.abspath(exe))
    base = os.environ.get("INTENT_PYTHON_BASE_PREFIX") or resolve_base_prefix()
    for dll in ("python3.dll", "python312.dll"):
        src = os.path.join(base, dll)
        dst = os.path.join(dst_dir, dll)
        if os.path.exists(src):
            try:
                shutil.copy2(src, dst)
            except OSError:
                pass
    sys.exit(subprocess.call([os.path.abspath(exe)] + sys.argv[2:]))


if __name__ == "__main__":
    main()
