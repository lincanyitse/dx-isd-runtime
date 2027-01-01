#!/usr/bin/env python3
"""校验 contracts/ 下两份 OpenAPI 契约与测试向量，并检查 operationId 跨文件唯一。"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import yaml

HTTP_METHODS = {"get", "put", "post", "delete", "patch", "head", "options"}
SINGLE_ALLOWED_TAGS = {"single-program"}


def resolve_pointer(doc: dict, ref: str) -> object:
    node: object = doc
    for raw in ref.removeprefix("#/").split("/"):
        key = raw.replace("~1", "/").replace("~0", "~")
        if not isinstance(node, dict) or key not in node:
            raise KeyError(ref)
        node = node[key]
    return node


def check_openapi(
    path: Path,
    errors: list[str],
    allowed_tags: set[str] | None = None,
) -> tuple[int, int, set[str]]:
    if not path.exists():
        errors.append(f"{path}: file not found")
        return 0, 0, set()
    try:
        doc = yaml.safe_load(path.read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:
        errors.append(f"{path}: invalid YAML: {exc}")
        return 0, 0, set()
    if not isinstance(doc, dict) or "openapi" not in doc:
        errors.append(f"{path}: missing openapi version field")
        return 0, 0, set()
    if not isinstance(doc.get("info"), dict) or not doc["info"].get("version"):
        errors.append(f"{path}: info.version is required")

    paths = doc.get("paths") or {}
    schemas = (doc.get("components") or {}).get("schemas") or {}
    if not paths or not schemas:
        errors.append(f"{path}: paths and components.schemas must be non-empty")

    declared_tags = {t.get("name") for t in doc.get("tags", []) if isinstance(t, dict)}
    if allowed_tags is not None and declared_tags != allowed_tags:
        errors.append(
            f"{path}: tags must be exactly {sorted(allowed_tags)}, got {sorted(declared_tags)}"
        )

    operation_ids: set[str] = set()

    def walk(node: object) -> None:
        if isinstance(node, dict):
            ref = node.get("$ref")
            if isinstance(ref, str):
                if not ref.startswith("#/"):
                    errors.append(f"{path}: external $ref is not allowed: {ref}")
                else:
                    try:
                        resolve_pointer(doc, ref)
                    except KeyError:
                        errors.append(f"{path}: unresolved $ref: {ref}")
            for value in node.values():
                walk(value)
        elif isinstance(node, list):
            for item in node:
                walk(item)

    for route, item in paths.items():
        if not isinstance(item, dict):
            errors.append(f"{path}: path {route} must be a mapping")
            continue
        for method, op in item.items():
            if method not in HTTP_METHODS:
                continue
            if not isinstance(op, dict):
                errors.append(f"{path}: {method.upper()} {route}: operation must be a mapping")
                continue
            op_id = op.get("operationId")
            if not op_id:
                errors.append(f"{path}: {method.upper()} {route}: missing operationId")
            elif op_id in operation_ids:
                errors.append(f"{path}: duplicate operationId: {op_id}")
            else:
                operation_ids.add(op_id)
            tags = op.get("tags", [])
            for tag in tags:
                if declared_tags and tag not in declared_tags:
                    errors.append(f"{path}: {method.upper()} {route}: undeclared tag {tag}")
                if allowed_tags is not None and tag not in allowed_tags:
                    errors.append(f"{path}: {method.upper()} {route}: forbidden tag {tag}")
            if not op.get("responses"):
                errors.append(f"{path}: {method.upper()} {route}: responses must not be empty")
            walk(op)

    walk(schemas)
    return len(paths), len(schemas), operation_ids


def check_vectors(path: Path, errors: list[str]) -> int:
    try:
        doc = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        errors.append(f"{path}: invalid JSON: {exc}")
        return 0
    cases = doc.get("cases") if isinstance(doc, dict) else None
    if not isinstance(cases, list) or not cases:
        errors.append(f"{path}: cases must be a non-empty list")
        return 0
    names: set[str] = set()
    valid_decisions = {"accept", "clarify", "fallback"}
    for case in cases:
        name = case.get("name") if isinstance(case, dict) else None
        if not name or name in names:
            errors.append(f"{path}: duplicate or missing case name: {name!r}")
        names.add(name)
        req = case.get("request") or {}
        expect = case.get("expect") or {}
        if "text" not in req:
            errors.append(f"case {name}: request.text is required")
        status = expect.get("http_status")
        if not isinstance(status, int) or not (200 <= status < 500):
            errors.append(f"case {name}: invalid expect.http_status {status!r}")
        decision = expect.get("decision")
        if decision is not None and decision not in valid_decisions:
            errors.append(f"case {name}: invalid expect.decision {decision!r}")
        if status and status >= 400 and not expect.get("error_code"):
            errors.append(f"case {name}: error case must specify expect.error_code")
    return len(cases)


def main(argv: list[str] | None = None) -> int:
    args = argv if argv is not None else sys.argv[1:]
    root = Path(args[0]) if args else Path("contracts")
    errors: list[str] = []

    p1, s1, ops1 = check_openapi(
        root / "single-program.openapi.yaml", errors, allowed_tags=SINGLE_ALLOWED_TAGS
    )
    p2, s2, ops2 = check_openapi(root / "datamanage.openapi.yaml", errors)
    overlap = ops1 & ops2
    if overlap:
        errors.append(f"operationId collision between contracts: {sorted(overlap)}")
    legacy = root / "openapi.yaml"
    if legacy.exists():
        errors.append(
            f"{legacy} still exists; contracts are split into single-program / datamanage files"
        )

    n_cases = check_vectors(root / "test_vectors.json", errors)
    if errors:
        for err in errors:
            print(f"ERROR: {err}", file=sys.stderr)
        return 1
    print(
        f"contract OK: single-program ({p1} paths, {s1} schemas), "
        f"datamanage ref ({p2} paths, {s2} schemas), {n_cases} test vectors"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
