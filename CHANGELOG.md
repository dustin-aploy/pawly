# Changelog

All notable changes to `pawly` are documented in this file.

## [0.8.6] - 2026-12-27

### Universal Multi-Domain Generalization, OpenAI `/responses` Support & Multi-Arg Prefetching
- **Native OpenAI `/responses` API support**: `pawly.models` now auto-detects Responses-only models (e.g. `gpt-6*`, `gpt-5.6*`, or explicit `protocol="openai_responses"`) and transparently falls back from `/chat/completions` to `/responses` on HTTP 400/404, eliminating the need for custom `llm=` adapters.
- **Full JSON Schema extraction for any domain**: `pawly.local_registry` now extracts full nested JSON Schema from `Literal`, `TypedDict`, `dataclass`, Pydantic v2 models, OpenAPI 3.1 `requestBody`/`$ref`, and MCP `inputSchema` (including `from __future__ import annotations` resolution), with accurate read/write classification and `user_tool_names` / `discoverable_tool_names` propagation.
- **Automatic lightweight outcome feedback**: `app.run()` / `_drive_session` now supports `auto_feedback: bool = True` to report implicit session outcome calibration signals to Pawly Cloud without requiring manual `app.feedback()` calls.
- **Cloud Engine improvements**: Non-hardcoded multi-domain routing calibration (cold-start isolation and cost convergence), generic commerce-field detection, KB-grounded escalation guards, and Stage 1 (Same-Record Co-Occurrence) + Stage 2 (PASTE / cost-aware trajectory-mined) multi-argument zero-LLM prefetching.

## [0.8.5] - 2026-12-26

### Cloud Version, Account Level & Public Naming Cleanup
- `pawly status` now queries Pawly Cloud (`GET /api/pawly/cli/status`) to display `cloud_version`, your account `level` (`Starter`, `Pro`, or `Team`), and active `quota` (daily test cap before card binding, monthly Action Credits after), with `--offline` support for local-only checks.
- Removed internal `engine_mode` (`pawly-leaderboard-cloud`) and internal `"Leaderboard Engine"` strings from CLI output, help text, and error messages.

## [0.8.4] - 2026-12-25

### CLI Post-Login Funnel & Loopback Framing
- Added explicit `Content-Length`, `Connection: close`, `Access-Control-Allow-Headers: Accept, Content-Type`, JSON response support (`Accept: application/json` / `?format=json`), and a brief `0.35s` graceful shutdown delay on the `pawly login` loopback callback server so browsers reliably confirm `200 OK` without premature TCP resets.
- Replaced raw JSON output on `pawly login` with a human-friendly authenticated summary and guided next steps (`pawly status`, `pawly mcp --print-config`, `pawly register`, `pawly run`), while adding `--json` for scripting.

## [0.8.3] - 2026-12-25

### CLI Auth & Reliability
- Extended `pawly login` browser loopback timeout from 180s to 600s (10 minutes).
- Added CORS and Private Network Access (`Access-Control-Allow-Private-Network: true`, `OPTIONS` preflight) headers plus explicit response flushing on the local `127.0.0.1` callback server for reliable browser handoff.

## [0.8.2] - 2026-12-24

### Ergonomics & Alignment
- Added `PreparedRequest.wire_model` property for direct provider-stripped model IDs (`model=req.wire_model`) in custom OpenAI/Anthropic/vLLM `app.session()` loops while keeping `req.model` backwards-compatible.
- Resolved `__version__` from adjacent `VERSION` in source checkouts before falling back to installed distribution metadata.
- Unified `PaymentMethodRequiredError` defaults, docs, and AI coding references (`README.md`, `PYPI_README.md`, `llms.txt`) around the live **50,000 free Action Credits/month** Starter tier (`$0.10/1K` PAYG, `$29/mo` Pro 400K, `$149/mo` Team 3M).

## [0.8.1] - 2026-12-19

### Hygiene & Hardening
- Removed unused legacy local telemetry/calibration code from the public thin SDK so routing and guard intelligence remain strictly server-side in Pawly Cloud.
- Normalized default `router_profile` to `"auto"` and `ReviewVerdict.guard_event` to clean public naming.
- Kept only standalone zero-dependency tests in the public package and sdist.

## [0.8.0] - 2026-12-19

### Highlights
- **Unified Leaderboard Engine SDK**: Single canonical thin client (`pawly.register`, `app.tools()`, `app.run()`, `app.session()`, `app.approve()`, `app.remember()`) backed by Pawly Cloud's unified 3-Plane Engine (Plane 1 Cache-Locked BYOM Router, Plane 2 Static Tool Contracts, Plane 3 Hygiene/Guards/0-LLM Instant Read Chaining & Hybrid RRF Knowledge Base).
- **Direct Full-Tool Exposure**: Every registered tool is exposed directly to the host LLM with Plane-2 Static Tool Contracts and Plane-3 Guards (replacing legacy 2-tool hiding).
- **Human & AI-Coding Ergonomics**:
  - Added PEP 561 `py.typed` marker and `llms.txt` AI-coding reference.
  - Added `pawly --version` / `-V`, `pawly list`, and `pawly mcp --print-config`.
  - Flexible `pawly.register(skills=...)` accepting a single function, path, list, or existing LangChain/LangGraph/CrewAI tool objects.
  - Full Python 3.10+ type annotation support (`T | None`, `Optional[T]`, `list[T]`, `dict[K, V]`), `async def` skill execution, positional & keyword calls on `app.tools()`, and LangGraph-style `provider:model` specs.
  - Persistent knowledge manifests (`.pawly/knowledge.json`) so `pawly register --knowledge ./policies` is automatically available to `pawly mcp`, `pawly doctor`, `pawly list`, and `pawly run`.
  - Smart `app.approve()` continuation: executes approved writes locally without extra internal LLM calls when paused from `app.tools()`, and resumes BYOM turns when paused from `app.run()`.
- **Standard PyPI Packaging**: Migrated from custom build backend to standard PEP 517 `setuptools.build_meta`, dedicated pure-Markdown `PYPI_README.md`, complete PyPI classifiers, keywords, and project URLs.
