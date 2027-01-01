#!/usr/bin/env python3
"""在 Docker 宿主机上（如 GitHub Actions runner）端到端验证 dx-isd 容器镜像。

覆盖：
  1. 完整镜像：健康检查 → 默认规则推理 → 进程内训练 → 自动热加载 → 训练接口返回新版本；
  2. 模型包分发：从完整镜像 GET 下载模型包 .tar.gz → HTTP 上传导入轻量推理镜像 → 推理镜像返回真实 ONNX 预测（与训练版本一致）；
  3. 推理镜像：默认未导入模型时训练接口返回 503，导入模型后正常推理。

用法：
    python tools/test_docker.py --full-image ghcr.io/.../dx-isd:ci-full --inference-image ghcr.io/.../dx-isd:ci-inf
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
import urllib.error
import urllib.request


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
                return resp.status, json.loads(raw.decode("utf-8"))
            except Exception:
                return resp.status, raw
    except urllib.error.HTTPError as e:
        raw = e.read()
        try:
            return e.code, json.loads(raw.decode("utf-8"))
        except Exception:
            return e.code, raw.decode("utf-8", "replace")


def run(cmd: list[str], check: bool = True) -> str:
    print("+", " ".join(cmd), flush=True)
    out = subprocess.run(cmd, capture_output=True, text=True)
    if check and out.returncode != 0:
        raise RuntimeError(f"command failed ({out.returncode}): {cmd}\n{out.stdout}\n{out.stderr}")
    return out.stdout.strip()


def start_container(name: str, image: str, host_port: int, volume: str) -> str:
    run(["docker", "rm", "-f", name], check=False)
    run(["docker", "volume", "rm", volume], check=False)
    run(
        [
            "docker",
            "run",
            "-d",
            "--name",
            name,
            "-p",
            f"127.0.0.1:{host_port}:8091",
            "-v",
            f"{volume}:/data",
            image,
        ]
    )
    url = f"http://127.0.0.1:{host_port}"
    deadline = time.time() + 60
    while time.time() < deadline:
        try:
            st, body = http("GET", f"{url}/healthz", timeout=3)
            if st == 200:
                print(f"[ok] container {name} healthy: {body}")
                return url
        except Exception:
            pass
        time.sleep(1)
    logs = run(["docker", "logs", name], check=False)
    raise RuntimeError(f"container {name} did not become healthy:\n{logs}")


def stop_containers(names: list[str], volumes: list[str]):
    for n in names:
        subprocess.run(["docker", "rm", "-f", n], capture_output=True)
    for v in volumes:
        subprocess.run(["docker", "volume", "rm", v], capture_output=True)


def main() -> int:
    parser = argparse.ArgumentParser(description="Test dx-isd Docker images")
    parser.add_argument("--full-image", required=True)
    parser.add_argument("--inference-image", required=True)
    parser.add_argument(
        "--train",
        action="store_true",
        default=True,
        help="在完整镜像里跑真实训练（默认开）",
    )
    args = parser.parse_args()

    names = ["dx-isd-ci-full", "dx-isd-ci-inf"]
    vols = ["dx-isd-ci-full-vol", "dx-isd-ci-inf-vol"]
    try:
        # 1. 轻量推理镜像独立测试（干净镜像未配模型：predict 返回 503 MODEL_NOT_READY，训练接口返回 503）
        url_inf = start_container(names[1], args.inference_image, 18092, vols[1])
        st, np_err = http(
            "POST",
            f"{url_inf}/v1/agents/demo/predict",
            b'{"text":"hello"}',
            {"Content-Type": "application/json"},
        )
        assert st == 503 and np_err.get("code") == "MODEL_NOT_READY", (
            f"empty inference image should return 503 MODEL_NOT_READY, got {st} {np_err}"
        )
        print(
            "[ok] empty inference image predict returns 503 MODEL_NOT_READY until a model is imported"
        )
        st, err = http(
            "POST",
            f"{url_inf}/v1/agents/demo/training-runs",
            b'{"samples":[{"text":"a","label":"x"}]}',
            {"Content-Type": "application/json"},
        )
        assert st == 503 and err.get("code") == "TRAINER_UNAVAILABLE", (
            f"inference-only image should return 503 for training, got {st} {err}"
        )
        print("[ok] inference image rejects training with 503 TRAINER_UNAVAILABLE")

        # 2. 完整镜像测试（初始 predict 返回 503，配置槽位 + 进程内训练后可用）
        url_full = start_container(names[0], args.full_image, 18091, vols[0])
        st, np_full = http(
            "POST",
            f"{url_full}/v1/agents/agent1/predict",
            b'{"text":"hello"}',
            {"Content-Type": "application/json"},
        )
        assert st == 503 and np_full.get("code") == "MODEL_NOT_READY", (
            f"empty full image should return 503, got {st} {np_full}"
        )
        print("[ok] empty full image predict returns 503 MODEL_NOT_READY")

        st, sl = http(
            "PUT",
            f"{url_full}/v1/agents/agent1/slots",
            json.dumps(
                {
                    "slots": [
                        {"name": "phone", "pattern": "phone"},
                        {"name": "amount", "pattern": "amount"},
                    ]
                }
            ).encode("utf-8"),
            {"Content-Type": "application/json"},
        )
        assert st == 200, f"put slots failed: {st} {sl}"

        version = "docker-base-v1"
        pkg_bytes = b""
        if args.train:
            labels = ["weather.query", "chat.exit", "fallback.unknown"]
            samples = []
            for w in [
                "北京明天天气怎么样",
                "今天会下雨吗",
                "上海气温多少度",
                "广州刮风了吗",
                "杭州天气预报",
                "周末冷不冷",
            ]:
                samples.append({"text": w, "label": "weather.query"})
            for w in [
                "不聊了退出吧",
                "结束对话",
                "先退下了",
                "拜拜关闭对话",
                "退出助手",
                "不用了再见",
            ]:
                samples.append({"text": w, "label": "chat.exit"})
            for w in [
                "asdfgh",
                "嗯嗯啊啊",
                "blah blah",
                "随便哈哈哈",
                "无意义测试",
                "嗯？？",
            ]:
                samples.append({"text": w, "label": "fallback.unknown"})
            req = json.dumps(
                {
                    "labels": labels,
                    "samples": samples,
                    "epochs": 1,
                    "tool_map": {"weather.query": "weather_tool"},
                }
            ).encode("utf-8")
            st, res = http(
                "POST",
                f"{url_full}/v1/agents/agent1/training-runs",
                req,
                {"Content-Type": "application/json"},
            )
            assert st == 202, f"submit training failed: {st} {res}"
            run_id = res["run_id"]
            print(f"[ok] training started in container: {run_id}", flush=True)
            deadline = time.time() + 300
            while time.time() < deadline:
                time.sleep(4)
                st, stj = http("GET", f"{url_full}/v1/training-runs/{run_id}")
                if stj.get("status") in ("succeeded", "failed"):
                    if stj.get("status") != "succeeded":
                        logs = run(["docker", "logs", names[0]], check=False)
                        raise RuntimeError(
                            f"training failed: {stj}\ncontainer logs tail:\n{logs[-3000:]}"
                        )
                    break
            else:
                raise RuntimeError("training timed out in container")
            version = stj["model_version"]
            print(f"[ok] embedded training in container succeeded: {version}")

            st, pred = http(
                "POST",
                f"{url_full}/v1/agents/agent1/predict",
                json.dumps({"text": "我的手机是13812345678，明天上海天气"}).encode("utf-8"),
                {"Content-Type": "application/json; charset=utf-8"},
            )
            assert st == 200 and pred["model_version"] == version, (
                f"hot-swap predict failed: {pred}"
            )
            assert any(s["slot"] == "phone" for s in pred.get("slots", [])), (
                f"configured phone slot not extracted: {pred}"
            )
            print(
                f"[ok] hot-swap predict in full container: {pred['intent']} model_version={pred['model_version']} slots={pred.get('slots')}"
            )

            st, pkg_bytes = http(
                "GET",
                f"{url_full}/v1/agents/agent1/models/{version}/package",
                timeout=120,
            )
            assert (
                st == 200 and isinstance(pkg_bytes, (bytes, bytearray)) and len(pkg_bytes) > 100_000
            ), "downloaded package invalid"

            # 3. 把模型包导入轻量推理镜像，验证纯推理镜像用真实 ONNX 服务
            st, imp = http(
                "POST",
                f"{url_inf}/v1/agents/agent1/models",
                pkg_bytes,
                {"Content-Type": "application/gzip"},
                timeout=120,
            )
            assert st == 200 and imp.get("version") == version, (
                f"import into inference image failed: {st} {imp}"
            )
            st, pred_inf = http(
                "POST",
                f"{url_inf}/v1/agents/agent1/predict",
                json.dumps({"text": "明天上海天气"}).encode("utf-8"),
                {"Content-Type": "application/json; charset=utf-8"},
            )
            assert (
                st == 200
                and pred_inf["model_version"] == version
                and "score" in (pred_inf.get("candidates") or [{}])[0]
            ), f"ONNX predict in inference image failed: {pred_inf}"
            print(
                f"[ok] inference image serving exported ONNX model: intent={pred_inf['intent']} model_version={pred_inf['model_version']} tool={pred_inf.get('tool')}"
            )

        print("\nALL DOCKER IMAGE TESTS PASSED")
        return 0
    except Exception as e:
        for n in names:
            logs = run(["docker", "logs", "--tail", "80", n], check=False)
            print(f"--- logs of {n} ---\n{logs}", file=sys.stderr)
        print(f"DOCKER TEST FAILED: {e}", file=sys.stderr)
        return 1
    finally:
        stop_containers(names, vols)


if __name__ == "__main__":
    raise SystemExit(main())
