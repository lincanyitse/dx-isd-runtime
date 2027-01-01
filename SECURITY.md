# Security Policy

## Reporting a vulnerability

Please report security vulnerabilities **privately** using [GitHub Security Advisories](https://github.com/lincanyitse/dx-isd-runtime/security/advisories/new) for this repository. Do not open a public issue for a security report, and do not include live credentials or production data in a report.

Include, where possible:

- Affected version, platform (single-file binary / Docker image tag / source build), and deployment topology.
- Steps to reproduce and the security impact.
- Any suggested mitigation.

We will acknowledge reports and coordinate disclosure and a fix before publishing details.

## Deployment security guidance

**No built-in authentication or TLS.** The HTTP API serves plain HTTP with no authentication, authorization, or rate limiting. Bind it to a trusted internal network only, or put an authenticating, TLS-terminating reverse proxy in front of it. **Never expose an unauthenticated `INFERENCE_ADDR` port directly to the public Internet.** If you deploy with systemd, keep `INFERENCE_ADDR` bound to a private interface when appropriate.

**Trust boundary for model packages.** Anyone able to call `POST /v1/agents/{id}/models`, `/v1/agents/{id}/labels`, `/v1/agents/{id}/slots`, `/v1/agents/{id}/samples`, `POST /v1/config`, or `POST /v1/agents/{id}/training-runs` can change runtime behavior and which tool an agent invokes. Treat these endpoints as privileged: restrict them to the external management system or trusted operators, and only import model packages from sources you trust.

**Archive extraction and size limits.** Model packages are `.tar.gz` archives. Extraction rejects unsafe path components (`..`, absolute paths, symlinks/hardlinks and other non-regular entry types) and enforces a 2 GB package cap; regular requests are capped by `INFERENCE_MAX_BODY_BYTES` (default 8 MB, 8388608 bytes). Do not raise these limits without reviewing the memory and disk impact. When pulling a package by URL, supply `sha256` to verify integrity, and prefer HTTPS URLs from trusted hosts.

**URL pull SSRF considerations.** `{"url": "..."}` import causes the server to fetch an arbitrary URL. Restrict network egress from the runtime (firewall / proxy allowlist) so this endpoint cannot reach internal metadata or admin services.

**Supply-chain hygiene.** Release binaries and `.sha256` / `SHA256SUMS` are published on GitHub Releases; verify checksums before running. Docker images are published to `ghcr.io/lincanyitse/dx-isd-runtime` with `:latest` and `:latest-inference` tags; prefer immutable version tags in production. The runtime embeds no business labels, rules, or pre-trained models — supply your own model packages and keep them under the same access controls as the service.

**Data at rest.** `INFERENCE_DATA_ROOT` (default `target/agent-data`, `/data` in Docker) holds per-agent `samples.jsonl`, labels, slot rules, model registry, and model files. Protect the volume with filesystem permissions and backups appropriate to the sensitivity of your utterances; samples may contain personal or business data.
