<div align="center">

<img src="https://raw.githubusercontent.com/dustin-aploy/pawly/main/docs/assets/icon.png" alt="Pawly" width="84" />

<h1>Pawly</h1>

<p>
  <strong>Think once. Execute many.</strong><br />
  <strong>Agent System 1</strong> — the <strong>~20ms action co-processor</strong> (Core AWM) for your LLM.<br />
  Stop waking a flagship model on every tool step: make lightweight models beat bare <code>gpt-6.1-sol</code> at <strong>8× lower model API spend</strong> and <strong>2.7× faster latency</strong> — with <strong>0-byte prompt invasion</strong> and <strong>zero dependencies</strong>.
</p>

<p>
  <a href="https://pypi.org/project/pawly/"><img src="https://img.shields.io/pypi/v/pawly?color=a3e635&labelColor=0f172a&style=flat-square" alt="PyPI version" /></a>
  <a href="https://pypi.org/project/pawly/"><img src="https://img.shields.io/pypi/pyversions/pawly?color=38bdf8&labelColor=0f172a&style=flat-square" alt="Python versions" /></a>
  <a href="https://github.com/dustin-aploy/pawly/blob/main/LICENSE"><img src="https://img.shields.io/badge/license-Apache--2.0-818cf8?labelColor=0f172a&style=flat-square" alt="Apache-2.0" /></a>
  <a href="https://github.com/sierra-research/tau2-bench/pull/902"><img src="https://img.shields.io/badge/%CF%84%C2%B3--bench-Submitted%20%231%20(PR%20%23902%20under%20review)-a3e635?labelColor=0f172a&style=flat-square" alt="Submitted #1 on tau3-bench (PR #902 under review)" /></a>
  <a href="https://pypi.org/project/pawly/"><img src="https://img.shields.io/badge/dependencies-0-34d399?labelColor=0f172a&style=flat-square" alt="Zero dependencies" /></a>
  <a href="https://developer.aploy.ai/awm"><img src="https://img.shields.io/badge/Live%20AWM%20Demo-developer.aploy.ai-38bdf8?labelColor=0f172a&style=flat-square" alt="Live AWM Demo" /></a>
  <a href="https://developer.aploy.ai/docs"><img src="https://img.shields.io/badge/Docs-developer.aploy.ai-94a3b8?labelColor=0f172a&style=flat-square" alt="Pawly Docs" /></a>
  <a href="https://developer.aploy.ai/pawly/onboarding"><img src="https://img.shields.io/badge/Starter%20%240-50K%20Free%20Action%20Credits%2Fmo-a3e635?labelColor=0f172a&style=flat-square" alt="Get Free API Key" /></a>
</p>

<p>
  <a href="#quickstart">Quickstart</a> &nbsp;·&nbsp;
  <a href="#benchmarks">Benchmarks</a> &nbsp;·&nbsp;
  <a href="#why-pawly">Why Pawly</a> &nbsp;·&nbsp;
  <a href="#architecture">Architecture</a> &nbsp;·&nbsp;
  <a href="#integrations">Integrations</a> &nbsp;·&nbsp;
  <a href="#cli-reference">CLI</a> &nbsp;·&nbsp;
  <a href="https://developer.aploy.ai/awm">Live AWM Demo</a> &nbsp;·&nbsp;
  <a href="https://developer.aploy.ai/docs">Docs</a> &nbsp;·&nbsp;
  <a href="https://developer.aploy.ai/pawly/onboarding">Get Free API Key</a> &nbsp;·&nbsp;
  <a href="https://developer.aploy.ai/pawly">Pawly Cloud</a>
</p>

<br />

<img src="https://raw.githubusercontent.com/dustin-aploy/pawly/main/docs/assets/pawly_github_hero.png?v=6" alt="Pawly — Agent System 1 powered by Core AWM" width="100%" />

</div>

---

## Quickstart

Zero external dependencies · Pure Python 3.10+ · **Zero YAML required** · Bring Your Own Models (BYOM) from OpenAI, Anthropic, Gemini, DeepSeek, Qwen, Ollama, or vLLM.

> **Pricing**: **Starter $0** (`50,000` free Action Credits/month, no credit card required) · **PAYG $0.10/1K** Action Credits · **Pro $29/mo** (`400K` credits) · **Team $149/mo** (`3M` credits) — [Get your free API key in 1 minute →](https://developer.aploy.ai/pawly/onboarding)

### Recommended Path — Add Agent System 1 to Your Python Agent (3 Steps)

```bash
# 1. Install & sign in (Starter $0 · 50,000 free Action Credits/month, no credit card required)
pip install -U pawly && pawly login
```

```python
import pawly
from langgraph.prebuilt import create_react_agent  # Also works with OpenAI Agents / CrewAI

@pawly.skill(description="Look up a customer profile and order_ids by email.")
def find_user_by_email(email: str) -> dict: ...

@pawly.skill(
    description="Issue a refund for a delivered order.",
    write=True,
    require_approval=True,
    approval_reason="Confirm order ID and refund amount with the user.",
)
def issue_refund(order_id: str, amount: float) -> dict: ...

# 2. Register skills & policies once (zero YAML — Python, folders, OpenAPI, MCP, SKILL.md)
app = pawly.register(
    skills=[find_user_by_email, issue_refund],
    knowledge="./policies",
    models=["openai/gpt-6-luna", "anthropic/claude-sonnet-4.5", "openai/gpt-6.1-sol"],
)

# 3. Plug ALL registered tools wrapped with Plane 2 Contracts + Plane 3 Guards into your Agent (0-byte prompt delta)
agent = create_react_agent(
    model="openai:gpt-6-luna",               # Lightweight model + Pawly beats bare Sol (8× lower LLM API spend)
    tools=app.tools(),                       # Every registered tool directly visible with Plane-2/Plane-3 protection
    prompt=YOUR_SYSTEM_PROMPT,
)
res = agent.invoke({"messages": [("user", "Refund Alice's latest delivered order")]})
```

<details>
<summary><strong>Other Hosts: Raw OpenAI/Anthropic Loop · Cursor/Claude MCP (Zero YAML) · Standalone Test</strong></summary>

- **Raw OpenAI / Anthropic / vLLM loop**: use `sess = app.session(user_id="usr_alice")` → `req = sess.prepare()` (Plane 1 Router + Plane 2 Contract Tools) → call your LLM with `model=req.wire_model` → `verdict = sess.review(resp)` → `sess.run_tools(verdict.tool_calls)` (`~20 ms` Core AWM paths + Plane 3 risk guards).
- **Cursor / Claude Code / Codex MCP (Zero YAML)**: run `pawly register ./skills --knowledge ./policies` (optional), then print or paste `pawly mcp --print-config` (see the full [Pawly MCP Guide](https://developer.aploy.ai/mcp)):
  ```json
  {
    "mcpServers": {
      "pawly": { "command": "pawly", "args": ["mcp"] }
    }
  }
  ```
- **AI Coding Assistants (Cursor / Claude Code / Codex / Copilot)**: `pawly` ships PEP 561 inline types (`py.typed`) and a compact machine-readable [`llms.txt`](https://raw.githubusercontent.com/dustin-aploy/pawly/main/llms.txt) spec for accurate 1-shot integration.
- **Standalone Python test (without a host Agent)**:
  ```python
  out = app.run("Refund Alice's latest delivered order", user_id="usr_alice")
  if out.needs_approval and out.approval:
      out = app.approve(out.approval.id, approved=True)
  ```

</details>

> Want to explore complete runnable examples for every integration pattern?
> ```bash
> git clone https://github.com/dustin-aploy/pawly.git && cd pawly
> python3 examples/byom_quickstart.py         # End-to-end app.run() + write approval
> python3 examples/langgraph_integration.py   # Drop-in app.tools() for LangGraph / OpenAI Agents / CrewAI
> python3 examples/openai_session_loop.py     # Custom OpenAI / Anthropic / vLLM loop with app.session()
> ```

---

## Benchmarks

**Submitted #1 on τ³-bench (PR #902 under review, reproducible eval traces included)** — evaluated on the full **τ³-bench** benchmark (**1,500 episodes** across 4 enterprise domains, official 4-trial protocol, **0-byte system-prompt invasion**, official model API tariffs · [Leaderboard PR #902](https://github.com/sierra-research/tau2-bench/pull/902) · [Full Benchmark Breakdown](https://developer.aploy.ai/benchmarks/tau3-bench)):

<p align="center">
  <img src="https://raw.githubusercontent.com/dustin-aploy/pawly/main/docs/assets/pawly_github_benchmarks.png?v=5" alt="Pawly Agent System 1 — Submitted #1 on tau3-bench (PR #902 under review) Pareto Frontier and All-4 Domain Breakdown" width="100%" />
</p>

| System | Airline | Retail | Telecom | **Core-3 Avg** | Banking KB *(700 docs)* | **All-4 Avg** | Core-3 LLM Cost *(per 1k solved)* | Core-3 Step Latency *(incl. LLM)* |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Bare `gpt-6-luna` | 78.0% | 78.1% | 61.4% | 72.5% | 20.6% | 59.5% | `$5.6` | 1.57s |
| Bare `gpt-6.1-terra` | 82.0% | 74.6% | 84.2% | 80.3% | 28.9% | 67.4% | `$18.9` | 1.98s |
| Bare `gpt-6.1-sol` | 78.0% | 71.1% | 93.9% | 81.0% | 40.2% | 70.8% | `$47.1` | 2.75s |
| **★ `gpt-6-luna + Pawly`** | 78.0% | 78.9% | 91.2% | **82.7%** *(+10.2pp)* | 29.9% | **69.5%** *(+10.0pp)* | **`$5.9` (`8×` lower LLM API)** | **`1.02s` (`2.7×` faster)** |
| **◆ `BYOM Pool + Pawly Router`** | **85.5%†** | **81.4%** | **98.5%†** | **88.4%†** | **52.3%** | **79.4%†** | **`$22.6` (`-52%` LLM API)** | **1.43s (`1.9×` faster)** |

*† Submitted #1 on τ³-bench ([PR #902 under review](https://github.com/sierra-research/tau2-bench/pull/902), reproducible eval traces included; [interactive benchmark breakdown](https://developer.aploy.ai/benchmarks/tau3-bench)).*

- **Submitted #1 on τ³-bench (PR #902 under review, reproducible eval traces included)** — **79.4%** All-4 Avg and **88.4%** Core-3 Ops (`+7.4pp` Core-3 and `+8.6pp` All-4 over bare `gpt-6.1-sol` at `26%–52%` lower model API spend, and `+7.8pp` above prior leaderboard leader `GPT-5.2`).
- **Lightweight beats flagship**: single-model `gpt-6-luna + Pawly` (`82.7%`) surpasses bare `gpt-6.1-sol` (`81.0%`) at **`8×` lower model API spend** and **`2.7×` faster end-to-end latency** (`1.02s` vs `2.75s`/step incl. external LLM, powered by `~20 ms` Core AWM multi-step execution cutting 5-step workflows from `5.0` to `1.8` LLM trips).
- **Fast ~20ms Agent System 1**: Pawly's core **AWM (Action World Model)**, BYOM router, and deterministic write guards plan &amp; route in **`~20 ms`** with zero source code upload.

---

## Why Pawly

Today's AI agents run like a computer without a co-processor: every routine tool step interrupts the slowest, most expensive reasoning LLM for another round-trip (`find_user` → wait 2s → `get_order` → wait 2s → `check_policy` → wait 2s).

**Think once. Execute many.** Your LLM is **System 2** (the reasoning CPU); **Pawly is Agent System 1** (the **~20ms action co-processor**, powered by its core **AWM — Action World Model**) — eliminating all four production walls without touching a single byte of your prompts:

| Production Pain Point | Raw Agent Loop | With Pawly (Agent System 1) |
| :--- | :--- | :--- |
| **Zero-drift tool contracts** | Unstructured tool schemas & long SOP prompts stuffed into every turn | **Plane 2 Static Tool Contracts** wrap every registered tool directly — **0-byte prompt invasion** & **~94.5% KV cache hit** |
| **Slow multi-step latency** | `find_user` → wait for LLM → `get_order` → wait for LLM (`2.75s`/step incl. LLM) | **Core AWM (`~20 ms`)** executes routine multi-step paths directly — **`2.7×` faster E2E** (`1.02s`/step incl. LLM) |
| **High LLM bill & cache busts** | Either overpay `gpt-6.1-sol` on simple lookups or thrash KV cache | **Cache-Locked Router** commits at Turn 0 & escalates upward only when complexity spikes (**`52%–87%`** lower model API spend) |
| **Risky writes & bad math** | Silent duplicate refunds, parameter drift & wrong totals | **6-Rule Startup Contract**, deterministic write approval gates, dedup & exact-math digests |

---

## Architecture

<p align="center">
  <img src="https://raw.githubusercontent.com/dustin-aploy/pawly/main/docs/assets/pawly_github_architecture.png?v=7" alt="Pawly Cloud Agent System 1 Core AWM Architecture and End-to-End Latency Comparison (incl. LLM)" width="100%" />
</p>

1. **Core AWM (`~20 ms`) Fast Action Paths**: Introspects your registered tool schemas at startup (`find_user_by_email --(order_id)--> get_order_details`, `kb_search --(doc_id)--> kb_read`) and executes routine downstream steps immediately — slashing step latency `2.7×` and cutting wasted LLM round-trips.
2. **Cache-Locked BYOM Compute Router**: Tracks per-tier KV-cache watermarks across your model ladder (`basic → standard → advanced`) and applies sticky one-way escalation so prefix caching stays intact.
3. **6-Rule Startup Skill Contract**: Fails fast at `pawly register` when any tool has a generic name, weak description, opaque `*args/**kwargs`, unguarded sensitive write, or hardcoded credential.
4. **Deterministic Action Guards**: Enforces explicit human confirmation before financial/external mutations, blocks duplicate writes & 2× loops, and injects exact arithmetic summaries.

---

## Integrations

| Layer | Supported Out of the Box |
| :--- | :--- |
| **BYOM Models** *(30+ pre-calibrated)* | OpenAI · Anthropic Claude · Google Gemini · DeepSeek · Qwen · OpenRouter · Ollama · vLLM · any OpenAI/Anthropic-compatible endpoint |
| **Agent Runtimes & MCP Hosts** | LangGraph · OpenAI Agents SDK · CrewAI · Claude Code · Cursor · Codex · OpenClaw · Dify · Custom Python loops ([MCP Integration Guide](https://developer.aploy.ai/mcp)) |
| **Skill & Knowledge Specs** | `@pawly.skill` Python · OpenAPI 3.1 JSON · MCP JSON · `SKILL.md` · Pawprint YAML · Local `.md/.txt/.json/.csv` folders · Custom RAG / Vector DBs |

---

## CLI Reference

| Command | What it does |
| :--- | :--- |
| `pawly --version` | Print installed `pawly` SDK version |
| `pawly login` / `pawly logout` | 1-click browser login (or `--api-key`) to connect **Pawly Cloud** with zero source upload |
| `pawly status` *(alias: `whoami`)* | Check Pawly Cloud authentication, workspace path, and registered skill count |
| `pawly register ./skills --knowledge ./policies` | Validate &amp; register local skills (`.py`, OpenAPI, MCP, `SKILL.md`, Pawprint) &amp; KB docs — zero YAML required |
| `pawly list` | List locally registered skills, approval gates, and mounted knowledge documents |
| `pawly doctor` *(alias: `validate`)* | Verify registered skills against the Pawly Skill Contract (`--strict` for CI) |
| `pawly run "<task>" --user-id u1` | Execute a multi-step task end-to-end through the unified Pawly Leaderboard Engine |
| `pawly mcp` | Launch the [MCP JSON-RPC 2.0 server](https://developer.aploy.ai/mcp) exposing all Plane-2/Plane-3 wrapped tools, KB search &amp; approval gate (`--print-config` outputs ready-to-paste client JSON) |
| `pawly models` | Inspect the 30+ pre-calibrated BYOM model catalog |
| `pawly memory list\|set\|delete\|clear --user-id u1` | Manage persistent cross-session user preferences in Pawly Cloud |

---

## Community & Contributing

Contributions, benchmark reproductions, new skill spec adapters, and bug reports are warmly welcome!

- **Pawly Cloud & Platform Overview**: [developer.aploy.ai/pawly](https://developer.aploy.ai/pawly)
- **Try the Live ~20ms AWM Explorer**: [developer.aploy.ai/awm](https://developer.aploy.ai/awm)
- **1-Minute Onboarding (Free Starter API Key — 50,000 Action Credits/mo)**: [developer.aploy.ai/pawly/onboarding](https://developer.aploy.ai/pawly/onboarding)
- **Developer Documentation**: [developer.aploy.ai/docs](https://developer.aploy.ai/docs)
- **τ³-bench Benchmarks & Eval Traces (PR #902 under review)**: [developer.aploy.ai/benchmarks/tau3-bench](https://developer.aploy.ai/benchmarks/tau3-bench)
- **MCP Integration Guide (Cursor / Claude Code / Codex)**: [developer.aploy.ai/mcp](https://developer.aploy.ai/mcp)
- **Explore Examples**: [`examples/byom_quickstart.py`](https://github.com/dustin-aploy/pawly/blob/main/examples/byom_quickstart.py) · [`examples/langgraph_integration.py`](https://github.com/dustin-aploy/pawly/blob/main/examples/langgraph_integration.py) · [`examples/openai_session_loop.py`](https://github.com/dustin-aploy/pawly/blob/main/examples/openai_session_loop.py) · [`examples/pawly.yaml`](https://github.com/dustin-aploy/pawly/blob/main/examples/pawly.yaml) · [`examples/specs/`](https://github.com/dustin-aploy/pawly/tree/main/examples/specs)
- **Found Pawly useful?** Give the repo a **⭐ Star** — it helps more builders discover **Agent System 1**!

<div align="center">
  <a href="https://star-history.com/#dustin-aploy/pawly&Date">
    <img src="https://api.star-history.com/svg?repos=dustin-aploy/pawly&type=Date" alt="Star History Chart" width="600" />
  </a>
</div>

---

<div align="center">
  <sub>Apache-2.0 License · Built by <a href="https://developer.aploy.ai/pawly">Aploy (Neuma AI)</a></sub>
</div>

<details>
<summary><strong>Monorepo Legacy v0.1.x Compatibility Layer</strong></summary>

Inside `anybots_platform`, `aploy/developer/pawly/open_pawly/src/pawly/` ships the unified **Pawly v0.8.1** SDK byte-for-byte alongside co-resident v0.1.x local **Action Layer** compatibility modules used by monorepo services (`pawly_cloud`, `pawly_skill_bridge`, and legacy tests).

- Legacy local entrypoint `pawly.achieve(...)` evaluates a local Policy across all registered Skill actions without requiring Pawly Cloud.
- That legacy local Action Layer compatibility mode does not provide Skill Discovery, Skill Selection, or Progressive Disclosure; for new integrations use the unified v0.8.1 API (`pawly.register`, `app.tools`, `app.run`, `app.session`).

</details>
