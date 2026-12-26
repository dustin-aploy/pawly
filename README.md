<div align="center">

<img src="docs/assets/icon.png" alt="Pawly" width="72" />

<h1>Pawly</h1>

<p>
  <strong>Think once. Execute many.</strong><br />
  Agent System 1 — a <code>~20ms</code> action co-processor (Action World Model) for LLM agents.<br />
  Zero external dependencies · 0-byte prompt delta · 50%+ lower System 2 spend · local tool execution.
</p>

<p>
  <a href="https://pypi.org/project/pawly/"><img src="https://img.shields.io/pypi/v/pawly?color=a3e635&labelColor=0f172a&style=flat-square" alt="PyPI version" /></a>
  <a href="https://pypi.org/project/pawly/"><img src="https://img.shields.io/pypi/pyversions/pawly?color=38bdf8&labelColor=0f172a&style=flat-square" alt="Python versions" /></a>
  <a href="https://github.com/dustin-aploy/pawly/blob/main/LICENSE"><img src="https://img.shields.io/badge/license-Apache--2.0-818cf8?labelColor=0f172a&style=flat-square" alt="Apache-2.0" /></a>
  <a href="https://pypi.org/project/pawly/"><img src="https://img.shields.io/badge/dependencies-0-34d399?labelColor=0f172a&style=flat-square" alt="Zero dependencies" /></a>
  <a href="https://github.com/sierra-research/tau2-bench/pull/902"><img src="https://img.shields.io/badge/%CF%84%C2%B3--bench-Submitted%20%231%20(PR%20%23902%20under%20review)-a3e635?labelColor=0f172a&style=flat-square" alt="Submitted #1 on tau3-bench (PR #902 under review)" /></a>
</p>

<p>
  <a href="#why-pawly">Why Pawly</a> &nbsp;·&nbsp;
  <a href="#quickstart">Quickstart</a> &nbsp;·&nbsp;
  <a href="#how-it-works">How It Works</a> &nbsp;·&nbsp;
  <a href="#cost-savings">Cost Savings</a> &nbsp;·&nbsp;
  <a href="#benchmarks-τ³-bench">Benchmarks</a> &nbsp;·&nbsp;
  <a href="#integrations">Integrations</a> &nbsp;·&nbsp;
  <a href="#cli-reference">CLI</a> &nbsp;·&nbsp;
  <a href="#development--contributing">Contributing</a> &nbsp;·&nbsp;
  <a href="https://developer.aploy.ai/docs?utm_source=github&utm_medium=readme&utm_campaign=oss_funnel">Docs</a>
</p>

<br />

<img src="docs/assets/pawly_github_hero.png" alt="Pawly — Agent System 1 Action Co-processor" width="100%" />

</div>

---

## Why Pawly

In a typical ReAct agent loop, every routine tool step interrupts the LLM for another full round-trip (`find_user` → wait 1–3s → `get_order` → wait 1–3s → `read_policy` → wait 1–3s). That adds latency, drives up token spend, invalidates prefix KV-caches when models switch, and leaves risk judgment and human handover to fragile system prompts.

Pawly separates **reasoning** from **action execution**:

- Your LLM acts as **System 2** (planning, ambiguity resolution, multimodal perception).
- Pawly acts as **System 1** — a `~20ms` action co-processor powered by its **Action World Model (AWM)** — handling routine multi-step transitions, model routing, and a model-driven Risk Gate without modifying your system prompt.

| Concern | Raw Agent Loop | With Pawly |
| :--- | :--- | :--- |
| **Tool contracts** | Long SOP prompts stuffed into every turn | Static tool wrappers — **0-byte prompt delta** & ~94.5% KV-cache hit |
| **Multi-step latency** | System 2 round-trip between every lookup (`2.75s`/step incl. System 2) | `~20ms` Core AWM read-chaining — **2.7× faster end-to-end** (`1.02s`/step incl. System 2) |
| **Model spend & caching** | Overpay frontier models on simple lookups or thrash prefix cache | Cache-locked BYOM router commits early and escalates only when needed (`50%+` lower System 2 spend) |
| **Risk Gate** | Prompt-only guardrails, silent bad writes, runaway support loops | Model-driven **Risk Gate** calibrated by long-term user habits — judges when to pause or escalate any action or live reply, plus dedup & exact-math digests |

---

## Quickstart

Requires Python 3.10+ with zero external runtime dependencies. Bring your own models (OpenAI, Anthropic, Gemini, DeepSeek, Qwen, Ollama, or vLLM).

```bash
pip install -U pawly
pawly login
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

# Register Python callables, folders, OpenAPI 3.1, MCP JSON, or SKILL.md (no YAML required)
app = pawly.register(
    skills=[find_user_by_email, issue_refund],
    knowledge="./policies",
    models=["openai/gpt-6-luna", "anthropic/claude-sonnet-4.5", "openai/gpt-6.1-sol"],
)

# Pass wrapped tools directly into your existing agent
agent = create_react_agent(
    model="openai:gpt-6-luna",
    tools=app.tools(),
    prompt=YOUR_SYSTEM_PROMPT,
)
res = agent.invoke({"messages": [("user", "Refund Alice's latest delivered order")]})
```

When a write tool marked `require_approval=True` is called, it pauses and returns `{"status": "needs_approval", "approval": {"id": "apr_..."}}`. After user confirmation, execute the local handler with `app.approve(approval_id, approved=True)`.

<details>
<summary><strong>Other integration patterns: OpenAI/Anthropic loop · MCP stdio · Standalone run</strong></summary>

- **Custom OpenAI / Anthropic / vLLM loop**: call `sess = app.session(user_id="usr_alice")` → `req = sess.prepare()` → call your LLM with `model=req.wire_model` → `verdict = sess.review(resp)` → `sess.run_tools(verdict.tool_calls)`.
- **Cursor / Claude Code / Codex MCP**: run `pawly register ./skills --knowledge ./policies` (optional), then `pawly mcp --print-config` (see the [MCP Integration Guide](https://developer.aploy.ai/mcp?utm_source=github&utm_medium=readme&utm_campaign=oss_funnel)):
  ```json
  {
    "mcpServers": {
      "pawly": { "command": "pawly", "args": ["mcp"] }
    }
  }
  ```
- **Coding assistants**: ships PEP 561 inline types (`py.typed`) and a compact [`llms.txt`](https://raw.githubusercontent.com/dustin-aploy/pawly/main/llms.txt) spec.
- **Standalone test**:
  ```python
  out = app.run("Refund Alice's latest delivered order", user_id="usr_alice")
  if out.needs_approval and out.approval:
      out = app.approve(out.approval.id, approved=True)
  ```

</details>

Runnable examples:

```bash
git clone https://github.com/dustin-aploy/pawly.git && cd pawly
python3 examples/byom_quickstart.py         # End-to-end app.run() + Risk Gate
python3 examples/langgraph_integration.py   # Drop-in app.tools() for LangGraph / OpenAI Agents / CrewAI
python3 examples/openai_session_loop.py     # Custom OpenAI / Anthropic / vLLM loop with app.session()
```

---

## How It Works

<p align="center">
  <img src="docs/assets/pawly_github_architecture.png" alt="Pawly 3-plane architecture, latency, and cost comparison" width="100%" />
</p>

Pawly wraps your agent runtime with three lightweight layers:

1. **Cache-Locked BYOM Router**: Tracks per-tier prefix-cache watermarks across your model ladder (`basic → standard → advanced`) and escalates monotonically so KV-caches stay warm — cutting System 2 spend by `50%+` without thrashing prefix caches.
2. **Static Tool Contracts & 6-Rule Validator**: Wraps every registered tool schema with zero system-prompt injection. `pawly register` / `pawly doctor --strict` fails fast on generic names, weak descriptions, opaque `*args/**kwargs`, unguarded sensitive writes, or hardcoded credentials.
3. **Core AWM (`~20ms`) & Model-Driven Risk Gate**: Infers typed read transitions at startup (`find_user_by_email --(order_id)--> get_order_details`, `kb_search --(doc_id)--> kb_read`), chains routine reads without extra System 2 calls, blocks duplicate writes / loops, attaches exact arithmetic digests, and runs a model-driven **Risk Gate** calibrated by long-term user habits — judging not only risky writes, but even plain support replies when the agent should pause and hand over to a human.

### Local Execution & Privacy

- **Runs locally in your process**: the Apache-2.0 SDK, CLI, MCP stdio server, `pawly doctor` static validator, your tool handler code, local policy files/DBs, and all BYOM LLM API keys and requests.
- **Hosted AWM backend**: evaluates `~20ms` state transitions and model routing from lightweight tool schemas and session turns — handler source code is never uploaded. Includes a free developer tier (`50,000 free Action Credits/month`, no card required); authenticate via `pawly login` or generate a key at [developer.aploy.ai/pawly/onboarding](https://developer.aploy.ai/pawly/onboarding?utm_source=github&utm_medium=readme&utm_campaign=oss_funnel).

---

## Cost Savings

Pawly cuts System 2 spend by **50%+** without modifying your system prompt:

- **Fewer System 2 calls (avg `1.8`, down from `5` per workflow)**: `~20ms` Core AWM read-chaining resolves predictable lookups without waking System 2 on every step.
- **Warm prefix caches (`94.5%` KV-cache hit)**: Static tool contracts (`0-byte` prompt delta) + cache-locked routing keep prefix caches hot across turns.
- **Right-sized models beat flagships**: Lightweight `gpt-6-luna + Pawly` surpasses bare `gpt-6.1-sol` on Core-3 (`82.7%` vs `81.0%`) at **`-87%` lower System 2 cost**.

| Setup *(per 1,000 solved tasks, official API tariffs)* | All-4 Avg | Core-3 Avg | Core-3 System 2 Cost | All-4 System 2 Cost |
| :--- | :---: | :---: | :---: | :---: |
| Bare `gpt-6.1-sol` *(baseline)* | 70.8% | 81.0% | `$47.1` *(baseline)* | `$148.5` *(baseline)* |
| **◆ `gpt-6-luna + Pawly Router`** *(routes `luna → sol`)* | **79.4%** *(+8.6pp)* | **88.4%** *(+7.4pp)* | **`$22.6` (`-52%`)** | **`$110.6` (`-26%`)** |
| **★ `gpt-6-luna + Pawly`** *(single model)* | **69.5%** *(+10.0pp vs luna)* | **82.7%** *(+1.7pp vs Sol)* | **`$5.9` (`-87%`)** | **`$18.2` (`-87%`)** |

**Single-workflow trace (Retail #77 — order exchange + PayPal refund):**
- **Bare `gpt-6.1-sol`**: 9 System 2 calls · `31.2s` · `$0.0121` System 2
- **With Pawly (`gpt-6-luna` + Core AWM + Risk Gate)**: 6 System 2 calls · `17.3s` (`1.8×` faster) · `$0.00083` System 2 (**`-93%`**) + `$0.00050` Pawly credits = **`$0.0013` all-in (`-89%` total cost)**

*Hosted Pawly credits: `50,000 free Action Credits/month` (no card required); `$0.0002`/AWM step, `$0.0001`/Risk Gate check, `$0` BYOM router & managed OAuth.*

---

## Benchmarks (τ³-bench)

**Submitted #1 on τ³-bench (PR #902 under review, reproducible eval traces included)** — full 4-trial protocol across **1,500 episodes** in 4 domains, 0-byte system-prompt invasion, official model API tariffs ([PR #902](https://github.com/sierra-research/tau2-bench/pull/902) · [detailed breakdown](https://developer.aploy.ai/benchmarks/tau3-bench?utm_source=github&utm_medium=readme&utm_campaign=oss_funnel)):

<p align="center">
  <img src="docs/assets/pawly_github_benchmarks.png" alt="Pawly tau3-bench Pareto frontier and domain breakdown (PR #902 under review)" width="100%" />
</p>

| System | Airline | Retail | Telecom | **Core-3 Avg** | Banking KB *(700 docs)* | **All-4 Avg** | Core-3 System 2 Cost *(per 1k solved)* | Core-3 Step Latency *(incl. System 2)* |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Bare `gpt-6-luna` | 78.0% | 78.1% | 61.4% | 72.5% | 20.6% | 59.5% | `$5.6` | 1.57s |
| Bare `gpt-6.1-terra` | 82.0% | 74.6% | 84.2% | 80.3% | 28.9% | 67.4% | `$18.9` | 1.98s |
| Bare `gpt-6.1-sol` | 78.0% | 71.1% | 93.9% | 81.0% | 40.2% | 70.8% | `$47.1` | 2.75s |
| **★ `gpt-6-luna + Pawly`** | 78.0% | 78.9% | 91.2% | **82.7%** *(+10.2pp)* | 29.9% | **69.5%** *(+10.0pp)* | **`$5.9` (`-87%` System 2)** | **`1.02s` (`2.7×` faster)** |
| **◆ `gpt-6-luna + Pawly Router`** *(routes `luna → sol`)* | **85.5%†** | **81.4%** | **98.5%†** | **88.4%†** | **52.3%** | **79.4%†** | **`$22.6` (`-52%` System 2)** | **1.43s (`1.9×` faster)** |

*† Submitted #1 on τ³-bench ([PR #902 under review](https://github.com/sierra-research/tau2-bench/pull/902), reproducible eval traces included).*

- `gpt-6-luna + Pawly Router` (escalating `luna → terra → sol` only when needed) reaches **79.4%** All-4 Avg and **88.4%** Core-3 Avg (`+7.4pp` Core-3 and `+8.6pp` All-4 over bare `gpt-6.1-sol` at `52%` lower System 2 spend).
- Single-model `gpt-6-luna + Pawly` (`82.7%` Core-3) exceeds bare `gpt-6.1-sol` (`81.0%`) at `87%` lower System 2 spend and `2.7×` faster end-to-end step latency (`1.02s` vs `2.75s`, cutting avg System 2 calls from `5` down to `1.8` per workflow).

---

## Integrations

| Layer | Supported |
| :--- | :--- |
| **BYOM Models** *(30+ calibrated)* | OpenAI · Anthropic Claude · Google Gemini · DeepSeek · Qwen · OpenRouter · Ollama · vLLM · OpenAI/Anthropic-compatible endpoints |
| **Runtimes & MCP Hosts** | LangGraph · OpenAI Agents SDK · CrewAI · Claude Code · Cursor · Codex · OpenClaw · Dify · Custom Python loops ([MCP guide](https://developer.aploy.ai/mcp?utm_source=github&utm_medium=readme&utm_campaign=oss_funnel)) |
| **Skill & Knowledge Specs** | `@pawly.skill` Python · OpenAPI 3.1 JSON · MCP JSON · `SKILL.md` · Pawprint YAML · Local `.md/.txt/.json/.csv` · Custom RAG / Vector DBs |

---

## CLI Reference

| Command | Description |
| :--- | :--- |
| `pawly --version` | Print installed `pawly` SDK version |
| `pawly login` / `pawly logout` | Sign in via browser or `--api-key`, or remove `~/.pawly/credentials.json` |
| `pawly status` *(alias: `whoami`)* | Check auth status, workspace path, and registered skill count |
| `pawly register ./skills --knowledge ./policies` | Validate & persist local skills and KB docs to `.pawly/` |
| `pawly list` | List registered skills, Risk Gate rules, and knowledge docs |
| `pawly doctor` *(alias: `validate`)* | Run the 6-rule Skill Contract check (`--strict` for CI) |
| `pawly run "<task>" --user-id u1` | Execute a multi-step task end-to-end with BYOM models |
| `pawly mcp [--print-config]` | Run MCP JSON-RPC 2.0 stdio server or print client JSON ([guide](https://developer.aploy.ai/mcp?utm_source=github&utm_medium=readme&utm_campaign=oss_funnel)) |
| `pawly models` | List pre-calibrated BYOM model profiles |
| `pawly memory list\|set\|delete\|clear --user-id u1` | Manage per-user preferences |

---

## Development & Contributing

Contributions are welcome — bug reports, RFCs, skill spec adapters, framework examples, `pawly doctor` lint rules, and benchmark reproductions.

```bash
git clone https://github.com/dustin-aploy/pawly.git
cd pawly
pip install -e ".[dev]"
pytest -q
```

Please open an issue before submitting large API changes, and keep runtime dependencies at zero (`pyproject.toml` `dependencies = []`).

### References

- [Documentation](https://developer.aploy.ai/docs?utm_source=github&utm_medium=readme&utm_campaign=oss_funnel)
- [Interactive AWM Explorer](https://developer.aploy.ai/awm?utm_source=github&utm_medium=readme&utm_campaign=oss_funnel)
- [MCP Integration Guide](https://developer.aploy.ai/mcp?utm_source=github&utm_medium=readme&utm_campaign=oss_funnel)
- [τ³-bench Evaluation Breakdown (PR #902 under review)](https://developer.aploy.ai/benchmarks/tau3-bench?utm_source=github&utm_medium=readme&utm_campaign=oss_funnel)
- [API Key Setup](https://developer.aploy.ai/pawly/onboarding?utm_source=github&utm_medium=readme&utm_campaign=oss_funnel)
- [Platform Overview](https://developer.aploy.ai/pawly?utm_source=github&utm_medium=readme&utm_campaign=oss_funnel)
- [Runnable Examples](https://github.com/dustin-aploy/pawly/tree/main/examples) · [Issue Tracker](https://github.com/dustin-aploy/pawly/issues)

---

## License

Apache-2.0 — see [LICENSE](https://github.com/dustin-aploy/pawly/blob/main/LICENSE).

<details>
<summary><strong>Monorepo Legacy v0.1.x Compatibility Layer</strong></summary>

Inside `anybots_platform`, `aploy/developer/pawly/open_pawly/src/pawly/` ships the unified **Pawly v0.8.6** SDK alongside co-resident v0.1.x local **Action Layer** compatibility modules used by monorepo services (`pawly_cloud`, `pawly_skill_bridge`, and legacy tests).

- Legacy local entrypoint `pawly.achieve(...)` evaluates a local Policy across all registered Skill actions without requiring Pawly Cloud.
- That legacy local Action Layer compatibility mode does not provide Skill Discovery, Skill Selection, or Progressive Disclosure; for new integrations use the unified API (`pawly.register`, `app.tools`, `app.run`, `app.session`).

</details>
