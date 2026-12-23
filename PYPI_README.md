# pawly

**Think once. Execute many.** Official Python SDK, CLI, and MCP server for **Pawly** — **Agent System 1**, the **~20ms action co-processor** (Core Action World Model) for your LLM.

Your LLM is System 2 (the reasoning CPU). Pawly is System 1 (the ~20ms action co-processor) — stop waking a flagship model on every routine tool step, cut LLM API spend up to 8×, and run 2.7× faster with 0-byte prompt invasion.

- **Zero external dependencies** · Pure Python 3.10+ · Typed (`py.typed`)
- **Cloud AWM · Zero Source Upload**: only lightweight tool schemas and session turns are sent to Pawly Cloud; your agent's handler source code, local data, and BYOM LLM keys stay in your environment.
- **Direct full-tool visibility**: wraps every registered tool with Plane-2 Static Tool Contracts (0-byte system-prompt invasion) and Plane-3 Guards (pre-call hygiene, duplicate-write/payment guards, 0-LLM instant read chaining, and explicit human write approval gates).
- **Submitted #1 on τ³-bench ([PR #902 under review](https://github.com/sierra-research/tau2-bench/pull/902), reproducible eval traces included)** — see the [full benchmark & eval trace breakdown](https://developer.aploy.ai/benchmarks/tau3-bench).

## Installation

```bash
pip install pawly
```

Authenticate once with Pawly Cloud (**Starter $0** — **50,000 free Action Credits/month**, no credit card required · **PAYG $0.10/1K** Action Credits · **Pro $29/mo** (`400K` credits) · **Team $149/mo** (`3M` credits) — or [get your free API key in 1 minute](https://developer.aploy.ai/pawly/onboarding)):

```bash
pawly login
```

Or pass an API key directly via `pawly login --api-key <key>` or `export PAWLY_API_KEY=<key>`.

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
    tools=app.tools(user_id="usr_alice"),         # Every tool wrapped with Plane-2 Contracts + Plane-3 Guards
    prompt="You are a helpful customer support assistant.",
)
```

When a sensitive write tool pauses at the Pawly Write Gate, it returns `{"status": "needs_approval", "approval": {"id": "apr_..."}}`. After confirming with the user, execute it locally:

```python
out = app.approve(approval_id, approved=True)
```

### 2. Managed Multi-Turn Execution (`app.run()`)

Bring Your Own Models (BYOM) from OpenAI, Anthropic, Google Gemini, DeepSeek, Qwen, OpenRouter, Ollama, or vLLM using standard provider environment variables (`OPENAI_API_KEY`, `ANTHROPIC_API_KEY`, etc.):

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
    verdict = sess.review(resp)            # Plane 3 hygiene, guards & write approval gate
    if verdict.should_retry:
        continue
    if verdict.tool_calls:
        sess.run_tools(verdict.tool_calls) # Local handlers + automatic 0-LLM instant read chaining
    if verdict.needs_approval and verdict.approval:
        sess.approve(verdict.approval.id, approved=True)
        continue
    if verdict.is_final:
        print(verdict.reply)
        break
```

### 4. Cursor, Claude Code & Codex MCP Server (`pawly mcp`)

Register local skills and policies once (persisted to `.pawly/`), then print or paste the MCP configuration (see the full [Pawly MCP Guide](https://developer.aploy.ai/mcp)):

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

## CLI Reference

| Command | Description |
| --- | --- |
| `pawly --version` | Show installed SDK version |
| `pawly login` / `pawly logout` | Sign in via browser or `--api-key`, or clear local credentials |
| `pawly status` *(alias: `whoami`)* | Inspect authentication, workspace, and registered skill count |
| `pawly register ./skills --knowledge ./policies` | Validate and register local skills (`.py`, OpenAPI, MCP, `SKILL.md`, Pawprint) and KB docs |
| `pawly list` | List locally registered skills, approval gates, and mounted KB documents |
| `pawly doctor` *(alias: `validate`)* | Validate skills against the Pawly Skill Contract (`--strict` for CI) |
| `pawly run "<task>" --user-id u1` | Execute a multi-step task end-to-end with BYOM models |
| `pawly mcp [--print-config]` | Launch the MCP JSON-RPC 2.0 stdio server (or print client JSON config) |
| `pawly models` | List 30+ pre-calibrated BYOM model profiles |
| `pawly memory list\|set\|delete\|clear --user-id u1` | Manage persistent cross-session user preferences |

## AI Coding Support

- Ships PEP 561 inline type annotations (`py.typed`) for Cursor, VS Code/Pylance, Pyright, and Mypy.
- Machine-readable API specification available in [`llms.txt`](https://raw.githubusercontent.com/dustin-aploy/pawly/main/llms.txt).
- Run `pawly mcp --print-config` to generate a ready-to-paste MCP server block.

## Links

- **Pawly Cloud & Overview**: https://developer.aploy.ai/pawly
- **Live ~20ms AWM Explorer**: https://developer.aploy.ai/awm
- **1-Minute Onboarding (Starter $0 · 50,000 Free Action Credits/mo)**: https://developer.aploy.ai/pawly/onboarding
- **Developer Documentation**: https://developer.aploy.ai/docs
- **τ³-bench Benchmarks (PR #902 under review)**: https://developer.aploy.ai/benchmarks/tau3-bench
- **MCP Integration Guide**: https://developer.aploy.ai/mcp
- **Source Code & Examples**: https://github.com/dustin-aploy/pawly
- **Issue Tracker**: https://github.com/dustin-aploy/pawly/issues
- **Changelog**: https://github.com/dustin-aploy/pawly/blob/main/CHANGELOG.md
- **License**: Apache-2.0
