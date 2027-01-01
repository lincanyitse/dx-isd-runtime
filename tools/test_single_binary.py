#!/usr/bin/env python3
"""跨平台验证 dx-isd 单文件二进制（无外部 shell 依赖，Windows/Linux/macOS 通用）。

三种模式（--mode 可多次传入）：
  infer-only   无 Python/torch 环境变量下直接启动单文件：/healthz 200、predict 正常、训练接口 503
  train        调用 setup_trainer_env.py 搭建环境后启动单文件：进程内训练 -> 热加载 -> predict 返回新版本
  pkg          模型包上传 / URL 拉取(含 sha256 正反例) / activate / 重启恢复 active 闭环（需已有模型目录，或用假目录测非激活导入）
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import socket
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path


def free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def http(
    method: str,
    url: str,
    body: bytes | None = None,
    headers: dict | None = None,
    timeout: int = 30,
):
    req = urllib.request.Request(url, data=body, method=method, headers=headers or {})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read()
            try:
                data = json.loads(raw.decode("utf-8"))
            except Exception:
                data = raw
            return resp.status, data
    except urllib.error.HTTPError as e:
        raw = e.read()
        try:
            data = json.loads(raw.decode("utf-8"))
        except Exception:
            data = raw.decode("utf-8", "replace")
        return e.code, data


def clean_env(extra: dict[str, str] | None = None) -> dict[str, str]:
    keep = {}
    for k in (
        "SystemRoot",
        "SYSTEMROOT",
        "WINDIR",
        "TMP",
        "TEMP",
        "USERPROFILE",
        "HOME",
        "LOCALAPPDATA",
        "APPDATA",
        "ProgramData",
    ):
        if os.environ.get(k) is not None:
            keep[k] = os.environ[k]
    keep["PATH"] = os.environ.get("PATH", "")
    if extra:
        keep.update(extra)
    return keep


class ProcGuard:
    def __init__(self, binary: Path, env: dict[str, str], workdir: Path):
        self.binary = binary
        self.env = env
        self.workdir = workdir
        self.proc: subprocess.Popen | None = None
        self.log_file = None

    def start(self, port: int):
        self.workdir.mkdir(parents=True, exist_ok=True)
        log_path = self.workdir / f"server-{port}-{int(time.time())}.log"
        self.log_file = open(log_path, "wb")
        env = dict(self.env, INFERENCE_ADDR=f"127.0.0.1:{port}")
        self.proc = subprocess.Popen(
            [str(self.binary)],
            cwd=str(self.workdir),
            env=env,
            stdout=self.log_file,
            stderr=subprocess.STDOUT,
        )
        url = f"http://127.0.0.1:{port}"
        deadline = time.time() + 60
        while time.time() < deadline:
            if self.proc.poll() is not None:
                self.stop()
                raise RuntimeError(
                    f"server exited early with code {self.proc.returncode}; see {log_path}\n{log_path.read_text(errors='replace')[-3000:]}"
                )
            try:
                st, body = http("GET", f"{url}/healthz", timeout=3)
                if st == 200:
                    print(f"[ok] server listening on {url}: {body}")
                    return url
            except Exception:
                pass
            time.sleep(0.5)
        self.stop()
        raise RuntimeError(
            f"server did not become healthy; last logs:\n{log_path.read_text(errors='replace')[-3000:]}"
        )

    def stop(self):
        if self.proc and self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=15)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait(timeout=5)
        if self.log_file:
            self.log_file.close()


def mode_infer(binary: Path, workdir: Path, port: int):
    print(
        "\n=== mode: infer-only (empty runtime: predict 503 until model imported, train 503 without torch) ==="
    )
    empty_bin = workdir / "empty-bin"
    empty_bin.mkdir(parents=True, exist_ok=True)
    env = clean_env(
        {
            "PATH": f"{empty_bin}{os.pathsep}/usr/bin",
            "DX_ISD_RUNTIME_DIR": str(workdir / "rt-cache"),
        }
    )
    g = ProcGuard(binary, env, workdir / "run-infer")
    url = g.start(port)
    try:
        st, body = http("GET", f"{url}/healthz")
        assert st == 200 and body.get("status") == "ok", body
        st, pred = http(
            "POST",
            f"{url}/v1/agents/demo/predict",
            json.dumps({"text": "明天北京天气怎么样", "top_k": 3}).encode("utf-8"),
            {"Content-Type": "application/json; charset=utf-8"},
        )
        assert st == 503 and pred.get("code") == "MODEL_NOT_READY", (
            f"expected 503 MODEL_NOT_READY on clean binary, got {st} {pred}"
        )
        print(
            "[ok] clean single binary returns 503 MODEL_NOT_READY for predict until a model is imported or trained"
        )
        st, err = http(
            "POST",
            f"{url}/v1/agents/demo/training-runs",
            b'{"samples":[{"text":"a","label":"x"}]}',
            {"Content-Type": "application/json"},
        )
        assert st == 503 and err.get("code") == "TRAINER_UNAVAILABLE", (
            f"expected 503 trainer unavailable, got {st} {err}"
        )
        print(
            "[ok] training endpoint returns 503 TRAINER_UNAVAILABLE when Python training env is absent"
        )
    finally:
        g.stop()


def mode_train(binary: Path, workdir: Path, port: int):
    print("\n=== mode: train (setup_trainer_env.py -> embedded training + hot-swap) ===")
    script = Path(__file__).resolve().parent / "setup_trainer_env.py"
    trainer_dir = workdir / "trainer-env"
    subprocess.run([sys.executable, str(script), "--dir", str(trainer_dir)], check=True)
    site = subprocess.check_output(
        [
            str(
                trainer_dir
                / (
                    "train-venv/Scripts/python.exe"
                    if sys.platform == "win32"
                    else "train-venv/bin/python"
                )
            ),
            "-c",
            "import sysconfig; print(sysconfig.get_paths()['purelib'])",
        ],
        text=True,
    ).strip()
    print(f"[ok] site-packages: {site}")

    env = clean_env(
        {
            "INFERENCE_PYTHON_SITE": site,
            "DX_ISD_RUNTIME_DIR": str(workdir / "rt-cache-train"),
            "HF_HOME": str(workdir / "hf"),
        }
    )
    # 如果 test_single_binary.py 是从仓库里直接运行的，内嵌 release 包里有 python-src；
    # 为了让本地非单文件普通测试也能用，这里不强设 INFERENCE_TRAINING_SRC（bundled 模式自动用内嵌的）。
    g = ProcGuard(binary, env, workdir / "run-train")
    url = g.start(port)
    try:
        labels = ["weather.query", "chat.exit", "fallback.unknown"]
        samples = []
        for w in [
            "北京明天天气怎么样",
            "今天会下雨吗",
            "上海气温多少度",
            "广州刮风了吗",
            "杭州天气预报",
            "周末冷不冷",
            "深圳今天多少度",
        ]:
            samples.append({"text": w, "label": "weather.query"})
        for w in [
            "不聊了退出吧",
            "结束对话",
            "先退下了",
            "拜拜关闭对话",
            "退出助手",
            "不用了再见",
            "关闭窗口退出",
        ]:
            samples.append({"text": w, "label": "chat.exit"})
        for w in [
            "asdfgh",
            "嗯嗯啊啊",
            "blah blah",
            "随便哈哈哈",
            "无意义测试",
            "嗯？？",
            "233333",
        ]:
            samples.append({"text": w, "label": "fallback.unknown"})
        # 先通过接口配置标签表与槽位规则（不硬编码在请求里，验证本地配置生效）
        st, _ = http(
            "PUT",
            f"{url}/v1/agents/loop-agent/labels",
            json.dumps({"labels": labels}).encode(),
            {"Content-Type": "application/json"},
        )
        assert st == 200, "put labels failed"
        st, _ = http(
            "PUT",
            f"{url}/v1/agents/loop-agent/slots",
            json.dumps({"slots": [{"name": "phone", "pattern": "phone"}]}).encode(),
            {"Content-Type": "application/json"},
        )
        assert st == 200, "put slots failed"
        body = json.dumps(
            {
                "samples": samples,
                "epochs": 1,
                "tool_map": {"weather.query": "query_weather"},
            }
        ).encode("utf-8")
        st, res = http(
            "POST",
            f"{url}/v1/agents/loop-agent/training-runs",
            body,
            {"Content-Type": "application/json"},
        )
        assert st == 202, f"submit training failed: {st} {res}"
        run_id = res["run_id"]
        print(f"[ok] training submitted: {run_id}")
        deadline = time.time() + 300
        while time.time() < deadline:
            time.sleep(3)
            st, stj = http("GET", f"{url}/v1/training-runs/{run_id}")
            assert st == 200, stj
            if stj["status"] in ("succeeded", "failed"):
                assert stj["status"] == "succeeded", f"training failed: {stj}"
                break
        else:
            raise RuntimeError("training timed out after 300s")
        ver = stj["model_version"]
        print(f"[ok] training succeeded, version={ver}")

        # predict 使用刚激活的模型版本
        st, pred = http(
            "POST",
            f"{url}/v1/agents/loop-agent/predict",
            json.dumps({"text": "电话13812345678，明天上海天气如何"}).encode("utf-8"),
            {"Content-Type": "application/json; charset=utf-8"},
        )
        assert st == 200 and pred["model_version"] == ver, (
            f"hot-swap failed: {pred} expected version {ver}"
        )
        assert any(s["slot"] == "phone" for s in pred.get("slots", [])), (
            f"configured phone slot missing: {pred}"
        )
        print(
            f"[ok] hot-swap predict: model_version={pred['model_version']} tool={pred.get('tool')} slots={pred['slots']}"
        )

        # 导出模型包下载
        st, pkg = http("GET", f"{url}/v1/agents/loop-agent/models/{ver}/package")
        assert st == 200 and isinstance(pkg, (bytes, bytearray)) and len(pkg) > 1000, (
            f"download package failed: {st}"
        )
        pkg_path = workdir / f"{ver}.tar.gz"
        pkg_path.write_bytes(pkg)
        print(f"[ok] downloaded model package: {len(pkg)} bytes")
        return pkg_path, ver
    finally:
        g.stop()


def mode_pkg(binary: Path, workdir: Path, port: int, pkg_path: Path, expected_version: str):
    print("\n=== mode: pkg (upload tar.gz / URL+sha256 / restart restore active) ===")
    env = clean_env({"DX_ISD_RUNTIME_DIR": str(workdir / "rt-cache-train")})
    g = ProcGuard(
        binary, env, workdir / "run-train"
    )  # 复用同一个 INFERENCE_DATA_ROOT（默认 workdir/run-train/data）
    url = g.start(port)
    try:
        pkg_bytes = pkg_path.read_bytes()
        sha = hashlib.sha256(pkg_bytes).hexdigest()

        # 1. 直接上传 tar.gz 并激活
        st, up = http(
            "POST",
            f"{url}/v1/agents/bot-upload/models",
            pkg_bytes,
            {"Content-Type": "application/gzip"},
        )
        assert st == 200 and up.get("version") == expected_version, f"upload failed: {st} {up}"
        st, pred = http(
            "POST",
            f"{url}/v1/agents/bot-upload/predict",
            json.dumps({"text": "明天上海天气"}).encode("utf-8"),
            {"Content-Type": "application/json; charset=utf-8"},
        )
        assert st == 200 and pred["model_version"] == expected_version, pred
        print(
            f"[ok] upload .tar.gz import + predict OK (version={pred['model_version']}, tool={pred.get('tool')})"
        )

        # 2. URL 拉取 + 正确 sha256
        class Handler(BaseHTTPRequestHandler):
            def do_GET(self):
                body = pkg_bytes
                self.send_response(200)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, *args):
                pass

        srv = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        try:
            pkg_url = f"http://127.0.0.1:{srv.server_port}/model.tar.gz"
            st, bad = http(
                "POST",
                f"{url}/v1/agents/bot-url/models",
                json.dumps(
                    {
                        "url": pkg_url,
                        "sha256": "0" * 64,
                        "version": "bad-sha",
                        "activate": False,
                    }
                ).encode(),
                {"Content-Type": "application/json"},
            )
            assert st == 400, f"bad sha256 should be rejected, got {st} {bad}"
            print("[ok] URL download with wrong sha256 rejected (400)")

            st, ok = http(
                "POST",
                f"{url}/v1/agents/bot-url/models",
                json.dumps({"url": pkg_url, "sha256": sha, "activate": True}).encode(),
                {"Content-Type": "application/json"},
                timeout=120,
            )
            assert st == 200 and ok.get("version") == expected_version, (
                f"url import failed: {st} {ok}"
            )
            print(f"[ok] URL download with valid sha256 OK (version={ok['version']})")
        finally:
            srv.shutdown()

        # 3. 重启进程验证 active 模型恢复
        g.stop()
        time.sleep(1)
        url = g.start(port)
        for agent in ("bot-upload", "bot-url"):
            st, pred = http(
                "POST",
                f"{url}/v1/agents/{agent}/predict",
                json.dumps({"text": "上海明天冷不冷"}).encode("utf-8"),
                {"Content-Type": "application/json; charset=utf-8"},
            )
            assert st == 200 and pred["model_version"] == expected_version, (
                f"restart restore failed for {agent}: {st} {pred}"
            )
        print(f"[ok] after restart, both agents restored active model {expected_version}")
    finally:
        g.stop()


def main() -> int:
    parser = argparse.ArgumentParser(description="Test dx-isd single binary end-to-end")
    parser.add_argument("--binary", required=True)
    parser.add_argument(
        "--mode", action="append", choices=["infer-only", "train", "pkg"], default=None
    )
    parser.add_argument("--workdir", default=None)
    args = parser.parse_args()

    binary = Path(args.binary).resolve()
    workdir = (
        Path(args.workdir).resolve()
        if args.workdir
        else Path(tempfile.mkdtemp(prefix="dx-isd-test-"))
    )
    workdir.mkdir(parents=True, exist_ok=True)
    modes = args.mode or ["infer-only"]

    mode_infer(binary, workdir, free_port()) if "infer-only" in modes else None
    pkg_info = mode_train(binary, workdir, free_port()) if "train" in modes else None
    if "pkg" in modes:
        if pkg_info is None:
            raise SystemExit(
                "pkg mode requires train mode to run first (or pass --mode train --mode pkg)"
            )
        mode_pkg(binary, workdir, free_port(), pkg_info[0], pkg_info[1])
    print("\nALL SINGLE-BINARY TESTS PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
