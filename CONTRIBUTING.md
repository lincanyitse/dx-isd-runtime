# Contributing to dx-isd

Thanks for your interest in dx-isd. This project is an agent-facing intent routing runtime: Rust HTTP + ONNX Runtime inference with an optional pyo3-embedded Python 3.12 trainer. Please keep changes scoped to deployment and runtime concerns — sample pool governance, human labeling, dataset versioning, and release approval belong to an external management system.

## Development environment

| Tool | Version | Notes |
| --- | --- | --- |
| Python | 3.12 | `python3.12` / `py -3.12`; training dependencies installed via `uv` or `make setup` |
| Rust | stable | `rustfmt` and `clippy` components |
| libonnxruntime | 1.32.0 | Downloaded into `inference/lib/` by `python tools/fetch_ort.py`; `ort` uses `load-dynamic` |

```bash
# Fetch the platform ONNX Runtime shared library into inference/lib/
python tools/fetch_ort.py

# Create training venv (CPU torch), fetch ORT, and run all checks
make setup
make check
```

### Windows GNU toolchain notes

If you build with `x86_64-pc-windows-gnu` (e.g. w64devkit on `PATH`), `ort` has no prebuilt GNU binary, so it uses `load-dynamic` and requires the official `onnxruntime.dll` in `inference/lib/` (or `INFERENCE_ORT_DYLIB`). Set `TMP`/`TEMP` to a writable, non-restricted directory before `cargo build` / `cargo test`, and copy `python3.dll` / `python312.dll` next to the test binary; `tools/test_runner.py` handles this automatically when configured as the Cargo runner. `PYO3_PYTHON` should point at the Python 3.12 interpreter used for linking.

## Quality gates

| Command | What it checks |
| --- | --- |
| `make lint` | `ruff check` + `ruff format --check` on Python sources, `cargo fmt --check`, `cargo clippy --all-targets -- -D warnings` |
| `make test` | `pytest training/tests -q` and `cargo test` (set `PYO3_PYTHON` if needed) |
| `make contract-check` | `python deploy/verify_contract.py contracts` — validates both OpenAPI contracts and `contracts/test_vectors.json` |
| `make check` | Runs all three above (same gates as CI `.github/workflows/ci.yml`) |

Before opening a PR, run:

```bash
python tools/check_public_readiness.py
```

It rejects private keys, GitHub tokens, private LAN IPs, personal local user paths, and personal domains/emails in tracked source files. Use RFC 5737 documentation addresses (`203.0.113.0/24`, `198.51.100.0/24`, `192.0.2.0/24`) in any examples.

## Contract discipline

- [`contracts/single-program.openapi.yaml`](contracts/single-program.openapi.yaml) is the single source of truth for endpoints implemented by this binary (tag `single-program`).
- [`contracts/datamanage.openapi.yaml`](contracts/datamanage.openapi.yaml) is a **reference contract for the external management system** and is **not** implemented here. Do not add its paths to `inference/src/server.rs`.
- `inference/tests/contract.rs::open_api_matches_routes` automatically compares the routes in `server.rs` against `single-program.openapi.yaml`. **Any route change in `server.rs` must be synchronized in `contracts/single-program.openapi.yaml` in the same commit**, or CI fails.
- When a request/response schema changes, update the OpenAPI schema and, where relevant, `contracts/test_vectors.json` and the contract tests together.

## Pull requests and commits

- `main` is protected; submit changes via PR. Branch names: `feat/<scope>-<summary>`, `fix/<scope>-<summary>`, `docs/<summary>`, `chore/<summary>`.
- Use [Conventional Commits](https://www.conventionalcommits.org/): `feat:`, `fix:`, `docs:`, `refactor:`, `test:`, `chore:`.
- Keep PRs focused. For cross-cutting changes, prefer separate PRs in the order contract → implementation → documentation.
- Describe how you verified the change (`make check`, single-binary smoke test, Docker smoke test) and call out any API or model-package format changes.
- Do not commit pre-trained business models, business label sets, or large binaries. The runtime intentionally ships with zero business presets.

## Security and privacy

- Never commit credentials, tokens, private keys, internal hostnames/IPs, or personal filesystem paths.
- The HTTP API has no built-in authentication; changes to model import, archive extraction, or upload limits must preserve path-traversal protection and size caps (8 MB default JSON body, 2 GB model package limit).
- Report security vulnerabilities privately via GitHub Security Advisories, not public issues. See [SECURITY.md](SECURITY.md).
