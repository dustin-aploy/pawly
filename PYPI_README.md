# pawly

**Think once. Execute many.** Python SDK, CLI, and MCP server for **Pawly** — Agent System 1, a `~20ms` action co-processor (Action World Model) for LLM agents.

- **Zero external dependencies** · Pure Python 3.10+ · Inline types (`py.typed`)
- **Local execution & privacy**: handler source code, local data, and BYOM LLM API keys stay in your environment; only lightweight tool schemas and session turns are sent to the hosted AWM backend.
- **0-byte prompt delta**: wraps registered tools directly with static contracts (`Plane 2`) and deterministic guards (`Plane 3`: pre-call hygiene, duplicate-write/payment checks, System 1 instant read chaining, a model-driven Risk Gate calibrated by user habits to pause or hand over risky actions and replies).
- **50%+ lower System 2 spend & 2.7× faster end-to-end**: cache-locked BYOM routing + `~20ms` read chaining cut avg System 2 calls from `5` down to `1.8` per workflow (Core-3 `$47.1` → `$5.9` single-model / `$22.6` BYOM pool).
- **Submitted #1 on τ³-bench ([PR #902 under review](https://github.com/sierra-research/tau2-bench/pull/902), reproducible eval traces included)** — see the [evaluation breakdown](https://developer.aploy.ai/benchmarks/tau3-bench?utm_source=pypi&utm_medium=package&utm_campaign=oss_funnel).

## Installation

```bash
pip install pawly
```

Authenticate with the hosted AWM backend (includes `50,000 free Action Credits/month`, no card required; or generate an API key at [API key setup](https://developer.aploy.ai/pawly/onboarding?utm_source=pypi&utm_medium=package&utm_campaign=oss_funnel)):

```bash
pawly login
```

Or pass a key directly via `pawly login --api-key <key>` or `export PAWLY_API_KEY=<key>`.

## Quickstart

### 1. Drop Into LangGraph, OpenAI Agents SDK, or CrewAI (`app.tools()`)

```python
import pawly
from langgraph.prebuilt import create_react_agent  # Works with OpenAI Agents / CrewAI too

@pawly.skill(description="Look up a customer profile and order_ids by email address.")
def find_user_by_email(email: str) -> dict:
    return {"user_id": "usr_alice", "order_ids": ["#W1001"]}

@pawly.skill(
    description="Issue a refund for a delivered order.",
    write=True,
    require_approval=True,
    approval_reason="Confirm exact order_id and refund amount with the user.",
)
def issue_refund(order_id: str, amount: float) -> dict:
    return {"status": "refunded", "order_id": order_id, "amount": amount}

app = pawly.register(
    skills=[find_user_by_email, issue_refund],   # Functions, folders, OpenAPI, MCP, SKILL.md, or LangChain/CrewAI tools
    knowledge="./policies",                       # Local .md/.txt/.json/.csv folder or dict
)

agent = create_react_agent(
    model="openai:gpt-6-luna",
    tools=app.tools(user_id="usr_alice"),
    prompt="You are a helpful customer support assistant.",
)
```

When a write tool pauses for confirmation, it returns `{"status": "needs_approval", "approval": {"id": "apr_..."}}`. Execute the local handler after confirmation:

```python
out = app.approve(approval_id, approved=True)
```

### 2. Managed Multi-Turn Execution (`app.run()`)

Bring your own models from OpenAI, Anthropic, Google Gemini, DeepSeek, Qwen, OpenRouter, Ollama, or vLLM using standard environment variables (`OPENAI_API_KEY`, `ANTHROPIC_API_KEY`, etc.):

```python
app = pawly.register(
    skills=[find_user_by_email, issue_refund],
    knowledge="./policies",
    models=["openai/gpt-6-luna", "anthropic/claude-sonnet-4.5", "openai/gpt-6.1-sol"],
)

out = app.run("Refund alice@example.com's latest delivered order", user_id="usr_alice")
if out.needs_approval and out.approval:
    out = app.approve(out.approval.id, approved=True)
print(out.reply)
```

### 3. Custom OpenAI / Anthropic / vLLM Loop (`app.session()`)

```python
sess = app.session(user_id="usr_alice", system_prompt="You are a support specialist.")
sess.add_user_message("Check order #W1001 and refund it if eligible.")

for _ in range(15):
    req = sess.prepare()                   # Plane 1 router -> req.wire_model, req.messages, req.tools
    resp = call_your_llm(req)              # OpenAI/Anthropic SDK (model=req.wire_model) or dict
    verdict = sess.review(resp)            # Plane 3 hygiene, guards & model-driven Risk Gate (actions & replies)
    if verdict.should_retry:
        continue
    if verdict.tool_calls:
        sess.run_tools(verdict.tool_calls) # Local handlers + automatic System 1 read chaining
    if verdict.needs_approval and verdict.approval:
        sess.approve(verdict.approval.id, approved=True)
        continue
    if verdict.is_final:
        print(verdict.reply)
        break
```

### 4. Cursor, Claude Code & Codex MCP Server (`pawly mcp`)

Register local skills and policies (persisted to `.pawly/`), then print the client configuration (see the [MCP Integration Guide](https://developer.aploy.ai/mcp?utm_source=pypi&utm_medium=package&utm_campaign=oss_funnel)):

```bash
pawly register ./skills --knowledge ./policies
pawly mcp --print-config
```

```json
{
  "mcpServers": {
    "pawly": {
      "command": "pawly",
      "args": ["mcp"]
    }
  }
}
```

## Cost Savings

Pawly cuts System 2 spend by **50%+** with zero system-prompt changes (avg `1.8` System 2 calls, down from `5` per workflow, `94.5%` KV-cache hit):

| Setup (per 1,000 solved tasks) | All-4 Avg | Core-3 Avg | Core-3 System 2 Cost | All-4 System 2 Cost |
| --- | --- | --- | --- | --- |
| Bare `gpt-6.1-sol` (baseline) | 70.8% | 81.0% | `$47.1` (baseline) | `$148.5` (baseline) |
| `BYOM Pool + Pawly Router` | **79.4%** (+8.6pp) | **88.4%** (+7.4pp) | **`$22.6` (-52%)** | **`$110.6` (-26%)** |
| `gpt-6-luna + Pawly` (single model) | **69.5%** | **82.7%** (+1.7pp) | **`$5.9` (-87%)** | **`$18.2` (-87%)** |

Real trace (Retail #77 — exchange + PayPal refund): Bare `gpt-6.1-sol` `$0.0121` (9 calls, `31.2s`) vs Pawly `$0.00083` LLM (**`-93%`**) + `$0.00050` Pawly credits = **`$0.0013` all-in (`-89%` total, `17.3s` / `1.8×` faster)**.

## CLI Reference

| Command | Description |
| --- | --- |
| `pawly --version` | Show installed SDK version |
| `pawly login` / `pawly logout` | Sign in via browser or `--api-key`, or clear local credentials |
| `pawly status` *(alias: `whoami`)* | Inspect authentication, workspace, and registered skill count |
| `pawly register ./skills --knowledge ./policies` | Validate and register local skills (`.py`, OpenAPI, MCP, `SKILL.md`, Pawprint) and KB docs |
| `pawly list` | List locally registered skills, Risk Gate rules, and mounted KB documents |
| `pawly doctor` *(alias: `validate`)* | Validate skills against the 6-rule Skill Contract (`--strict` for CI) |
| `pawly run "<task>" --user-id u1` | Execute a multi-step task end-to-end with BYOM models |
| `pawly mcp [--print-config]` | Launch the MCP JSON-RPC 2.0 stdio server (or print client JSON config) |
| `pawly models` | List pre-calibrated BYOM model profiles |
| `pawly memory list\|set\|delete\|clear --user-id u1` | Manage per-user preferences |

## AI Coding Support

- Ships PEP 561 inline type annotations (`py.typed`) for Cursor, VS Code/Pylance, Pyright, and Mypy.
- Machine-readable API specification: [`llms.txt`](https://raw.githubusercontent.com/dustin-aploy/pawly/main/llms.txt).
- Run `pawly mcp --print-config` to generate a ready-to-paste MCP server config.

## Links

- **Source Code & Examples**: https://github.com/dustin-aploy/pawly
- **Issue Tracker**: https://github.com/dustin-aploy/pawly/issues
- **Changelog**: https://github.com/dustin-aploy/pawly/blob/main/CHANGELOG.md
- **Documentation**: https://developer.aploy.ai/docs?utm_source=pypi&utm_medium=package&utm_campaign=oss_funnel
- **Interactive AWM Explorer**: https://developer.aploy.ai/awm?utm_source=pypi&utm_medium=package&utm_campaign=oss_funnel
- **API Key Setup**: https://developer.aploy.ai/pawly/onboarding?utm_source=pypi&utm_medium=package&utm_campaign=oss_funnel
- **τ³-bench Evaluation (PR #902 under review)**: https://developer.aploy.ai/benchmarks/tau3-bench?utm_source=pypi&utm_medium=package&utm_campaign=oss_funnel
- **MCP Integration Guide**: https://developer.aploy.ai/mcp?utm_source=pypi&utm_medium=package&utm_campaign=oss_funnel
- **Platform Overview**: https://developer.aploy.ai/pawly?utm_source=pypi&utm_medium=package&utm_campaign=oss_funnel
- **License**: Apache-2.0
