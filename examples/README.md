# [OSS Examples] Pawly SDK & CLI Examples

## Unified Pawly v0.8.2 Examples

All v0.8.2 examples target the unified **Pawly v0.8.2** 3-Plane Engine (*Cloud AWM · Zero Source Upload*, 0-byte system-prompt invasion):

- [`byom_quickstart.py`](byom_quickstart.py) — End-to-end `pawly.register(...)` → `app.run(...)` → `app.approve(...)` with local `@pawly.skill` handlers, mounted policy knowledge base, and BYOM model pool.
- [`langgraph_integration.py`](langgraph_integration.py) — Drop-in `app.tools()` integration for LangGraph, OpenAI Agents SDK, and CrewAI (exposes every registered tool with Plane-2 Static Contracts and Plane-3 Guards).
- [`openai_session_loop.py`](openai_session_loop.py) — Custom OpenAI / Anthropic / vLLM loop using `app.session()` (`prepare()` → LLM with `model=req.wire_model` → `review()` → `run_tools()` → `approve()`).
- [`quickstart_cloud.py`](quickstart_cloud.py) — Minimal Pawly Cloud quickstart with write-approval resumption.
- [`pawly.yaml`](pawly.yaml) — Declarative config for `pawly register --config`, `pawly doctor --config`, `pawly run --config`, and `pawly mcp --config`.
- [`specs/`](specs/) — Multi-spec skill examples across Python (`@pawly.skill`), OpenAPI 3.1 JSON, MCP JSON, `SKILL.md`, and Pawprint YAML.
