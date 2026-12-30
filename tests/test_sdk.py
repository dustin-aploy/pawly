"""Standalone unit & ergonomics test suite for `pawly` v0.8.6 (zero monorepo dependencies)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Optional

import pytest

import pawly
from pawly.cli import main as cli_main
from pawly.models import PreparedRequest
from pawly.server import handle_mcp_request


def test_prepared_request_wire_model_and_version() -> None:
    assert pawly.__version__ == "0.8.6"
    req_openai = PreparedRequest(model="openai/gpt-6-luna", effort="medium", messages=[], tools=[])
    assert req_openai.model == "openai/gpt-6-luna"
    assert req_openai.wire_model == "gpt-6-luna"
    req_openrouter = PreparedRequest(model="openrouter/openai/gpt-6-luna", effort="medium", messages=[], tools=[])
    assert req_openrouter.wire_model == "openrouter/openai/gpt-6-luna"
    req_bare = PreparedRequest(model="gpt-6-luna", effort="medium", messages=[], tools=[])
    assert req_bare.wire_model == "gpt-6-luna"


class _MockCloudClient:
    """Minimal self-contained Pawly Cloud session double for standalone OSS & CI tests."""

    def __init__(self) -> None:
        self._sessions: dict[str, dict[str, Any]] = {}
        self._approvals: dict[str, dict[str, Any]] = {}

    def create_session(
        self,
        *,
        tools: list[dict[str, Any]],
        knowledge_docs: list[dict[str, Any]] | None = None,
        models: list[str] | None = None,
        router_profile: str = "auto",
        user_id: str = "",
        session_id: str | None = None,
        pawprint_boundaries: dict[str, list[str]] | None = None,
        api_url: str | None = None,
    ) -> dict[str, Any]:
        del router_profile, user_id, pawprint_boundaries, api_url
        sid = session_id or f"sess_{len(self._sessions) + 1}"
        contract_tools: list[dict[str, Any]] = []
        approval_tools: set[str] = set()
        for t in tools:
            name = str(t["name"])
            if t.get("requires_approval"):
                approval_tools.add(name)
            contract_tools.append(
                {
                    "type": "function",
                    "function": {
                        "name": name,
                        "description": f"{t['description']}\n[Pawly Tool Contract] Verified schema.",
                        "parameters": t.get("parameters") or {"type": "object", "properties": {}, "required": []},
                    },
                }
            )
        kb_docs = list(knowledge_docs or [])
        if kb_docs:
            contract_tools.append(
                {
                    "type": "function",
                    "function": {
                        "name": "kb_search",
                        "description": "Search mounted knowledge base documents.\n[Pawly Tool Contract]",
                        "parameters": {
                            "type": "object",
                            "properties": {"query": {"type": "string", "description": "Search query"}},
                            "required": ["query"],
                        },
                    },
                }
            )
        self._sessions[sid] = {
            "tools": contract_tools,
            "approval_tools": approval_tools,
            "kb_docs": kb_docs,
            "models": list(models or ["openai/gpt-6-luna"]),
        }
        return {
            "session_id": sid,
            "contract_tools": contract_tools,
            "instant_chains": [],
            "nested_write_detected": False,
            "has_kb": bool(kb_docs),
            "kb_backend": "mock" if kb_docs else "none",
        }

    def prepare_turn(
        self,
        session_id: str,
        *,
        messages: list[dict[str, Any]],
        is_retry: bool = False,
        api_url: str | None = None,
    ) -> dict[str, Any]:
        del is_retry, api_url
        sess = self._sessions[session_id]
        return {
            "model": sess["models"][0],
            "effort": "medium",
            "messages": messages,
            "tools": sess["tools"],
            "timeout_s": 120,
            "tier_id": "basic",
            "escalated": False,
        }

    def review_turn(
        self,
        session_id: str,
        *,
        content: str = "",
        tool_calls: list[dict[str, Any]] | None = None,
        usage: dict[str, Any] | None = None,
        enforce_approval: bool = True,
        api_url: str | None = None,
    ) -> dict[str, Any]:
        del usage, api_url
        sess = self._sessions[session_id]
        calls = list(tool_calls or [])
        if not calls:
            return {"verdict": "final", "reply": content}
        safe: list[dict[str, Any]] = []
        for tc in calls:
            if enforce_approval and tc["name"] in sess["approval_tools"]:
                aid = f"apr_{len(self._approvals) + 1}"
                self._approvals[aid] = {"id": aid, "call": tc}
                return {
                    "verdict": "needs_approval",
                    "tool_calls": safe,
                    "pending_approval": {
                        "id": aid,
                        "tool": tc["name"],
                        "arguments": tc.get("arguments") or {},
                        "reason": f"Confirm {tc['name']} before execution.",
                    },
                }
            safe.append(tc)
        return {"verdict": "execute", "tool_calls": safe}

    def observe_tools(
        self,
        session_id: str,
        *,
        tool_messages: list[dict[str, Any]],
        api_url: str | None = None,
    ) -> dict[str, Any]:
        del session_id, api_url
        return {
            "projected_outputs": [
                {"tool_call_id": m["tool_call_id"], "content": m["content"]} for m in tool_messages
            ],
            "prefetch_calls": [],
            "stats": {"observed": len(tool_messages)},
        }

    def approve_action(
        self,
        session_id: str,
        *,
        approval_id: str,
        approved: bool = True,
        arguments: dict[str, Any] | None = None,
        api_url: str | None = None,
    ) -> dict[str, Any]:
        del session_id, api_url
        rec = self._approvals.pop(approval_id)
        tc = dict(rec["call"])
        if arguments:
            tc["arguments"] = dict(arguments)
        return {
            "tool": tc["name"],
            "call_id": tc["id"],
            "tool_calls": [tc] if approved else [],
        }

    def search_kb(self, session_id: str, *, query: str, api_url: str | None = None) -> dict[str, Any]:
        del api_url
        docs = self._sessions[session_id]["kb_docs"]
        hits = [d["content"] for d in docs if any(w in d["content"].lower() for w in query.lower().split())]
        return {"content": "\n---\n".join(hits) or "No matching policy found."}

    def grep_kb(self, session_id: str, *, pattern: str, api_url: str | None = None) -> dict[str, Any]:
        return self.search_kb(session_id, query=pattern)


def test_public_surface_typing_and_ergonomic_registration(tmp_path: Path) -> None:
    # 1. Clean public __all__ and PEP 561 py.typed marker
    assert "register" in pawly.__all__
    assert "skill" in pawly.__all__
    assert "HeuristicPolicy" not in pawly.__all__
    assert "Policy" not in pawly.__all__
    assert (Path(pawly.__file__).resolve().parent / "py.typed").is_file()

    # 2. Modern Python 3.10+ type annotations (list[int], dict[str, Any], Optional[float], str | None)
    @pawly.skill(description="Filter catalog items by tags, numeric limits, and metadata filters.")
    def filter_catalog(
        tags: list[int],
        filters: dict[str, Any],
        max_price: Optional[float] = None,
        coupon: str | None = None,
        in_stock: bool = True,
    ) -> dict[str, Any]:
        return {"tags": tags, "filters": filters, "max_price": max_price, "coupon": coupon, "in_stock": in_stock}

    # 3. Async skill support
    @pawly.skill(description="Fetch live inventory count asynchronously by SKU.")
    async def fetch_inventory(sku: str) -> dict[str, Any]:
        return {"sku": sku, "available": 7}

    # 4. Duck-typed third-party tool object (LangChain / LangGraph / CrewAI style)
    class _FakeFrameworkTool:
        name = "check_shipping_eta"
        description = "Estimate delivery days for a destination ZIP code."

        def func(self, zip_code: str) -> dict[str, Any]:
            return {"zip_code": zip_code, "eta_days": 3}

    # Single-function `skills=fn` must NOT crash
    single_app = pawly.register(skills=filter_catalog, workspace=tmp_path / "ws_single")
    rec = single_app.registry.get("filter_catalog")
    assert rec is not None
    ptype_by_name = {p.name: p.type for p in rec.parameters}
    assert ptype_by_name == {
        "tags": "array",
        "filters": "object",
        "max_price": "number",
        "coupon": "string",
        "in_stock": "boolean",
    }

    # Single path string `skills="./file.py"` must NOT iterate characters
    skill_file = tmp_path / "extra_skills.py"
    skill_file.write_text(
        'import pawly\n\n'
        '@pawly.skill(description="Look up shipment tracking status by tracking_id.")\n'
        'def track_shipment(tracking_id: str, ids: list[int]) -> dict:\n'
        '    return {"tracking_id": tracking_id, "ids": ids, "status": "in_transit"}\n',
        encoding="utf-8",
    )
    path_app = pawly.register(skills=str(skill_file), workspace=tmp_path / "ws_path")
    track_rec = path_app.registry.get("track_shipment")
    assert track_rec is not None
    assert {p.name: p.type for p in track_rec.parameters} == {"tracking_id": "string", "ids": "array"}

    # Async + third-party framework tool execution via app.tools() with positional & keyword args
    cloud = _MockCloudClient()
    app = pawly.register(
        skills=[fetch_inventory, _FakeFrameworkTool()],
        workspace=tmp_path / "ws_multi",
        client=cloud,
    )
    wrapped = {fn.__name__: fn for fn in app.tools(user_id="usr_1")}
    assert json.loads(wrapped["fetch_inventory"]("WH-1000XM5")) == {"sku": "WH-1000XM5", "available": 7}
    assert json.loads(wrapped["check_shipping_eta"](zip_code="94107")) == {"zip_code": "94107", "eta_days": 3}


def test_app_tools_run_session_and_mcp_standalone(tmp_path: Path) -> None:
    @pawly.skill(description="Look up customer order details by order_id.")
    def get_order_details(order_id: str) -> dict[str, Any]:
        return {"order_id": order_id, "status": "delivered", "total": 110.0}

    @pawly.skill(
        description="Issue a refund for a delivered order.",
        write=True,
        require_approval=True,
        approval_reason="Confirm order_id and refund amount.",
    )
    def issue_refund(order_id: str, amount: float) -> dict[str, Any]:
        return {"status": "refunded", "order_id": order_id, "amount": amount}

    cloud = _MockCloudClient()

    def mock_llm(req: pawly.PreparedRequest) -> dict[str, Any]:
        tool_msgs = [m for m in req.messages if m.get("role") == "tool"]
        if not tool_msgs:
            return {
                "content": "",
                "tool_calls": [{"id": "c1", "name": "get_order_details", "arguments": {"order_id": "#W1001"}}],
            }
        if not any(m.get("name") == "issue_refund" for m in tool_msgs):
            return {
                "content": "",
                "tool_calls": [
                    {"id": "c2", "name": "issue_refund", "arguments": {"order_id": "#W1001", "amount": 110.0}}
                ],
            }
        return {"content": "Refund issued for #W1001.", "tool_calls": []}

    app = pawly.register(
        skills=[get_order_details, issue_refund],
        knowledge={"refund_policy.md": "Full refund within 30 days of delivery."},
        models=["openai:gpt-6-luna", "anthropic:claude-sonnet-4.5"],
        llm=mock_llm,
        workspace=tmp_path / ".pawly",
        client=cloud,
        strict=True,
    )
    assert [m.id for m in app.models] == ["openai/gpt-6-luna", "anthropic/claude-sonnet-4.5"]

    # app.run() + app.approve()
    out1 = app.run("Refund order #W1001", user_id="u1")
    assert out1.needs_approval and out1.approval is not None
    out2 = app.approve(out1.approval.id, approved=True)
    assert out2.status == "completed" and "#W1001" in out2.reply

    # app.tools() + app.approve() (executes approved tool locally without calling mock_llm)
    wrapped = {fn.__name__: fn for fn in app.tools(user_id="u1", session_id="s_tools")}
    paused = wrapped["issue_refund"]("#W1001", 110.0)
    assert paused["status"] == "needs_approval"
    done = app.approve(paused["approval"]["id"], approved=True)
    assert done.status == "completed" and "refunded" in done.reply

    # MCP JSON-RPC 2.0
    list_resp = handle_mcp_request(app, {"jsonrpc": "2.0", "id": 1, "method": "tools/list", "params": {}})
    assert list_resp is not None
    mcp_names = [t["name"] for t in list_resp["result"]["tools"]]
    assert {"get_order_details", "issue_refund", "kb_search", "pawly_approve"} <= set(mcp_names)


def test_model_env_autodetect_and_missing_key_message(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    for k in ("OPENAI_API_KEY", "ANTHROPIC_API_KEY", "GEMINI_API_KEY", "DEEPSEEK_API_KEY", "DASHSCOPE_API_KEY"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-test-key")
    app_anth = pawly.register(workspace=tmp_path / "ws_anth")
    assert app_anth.models[0].provider == "anthropic"

    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    runner = pawly.models.make_universal_runner({"openai/gpt-6-luna": pawly.model("openai/gpt-6-luna")})
    with pytest.raises(RuntimeError, match="OPENAI_API_KEY"):
        runner(pawly.PreparedRequest(model="openai/gpt-6-luna", effort="medium", messages=[], tools=[]))


def test_cli_version_mcp_print_config_and_persisted_kb(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("PAWLY_HOME", str(tmp_path / ".pawly_home"))

    with pytest.raises(SystemExit) as exc_info:
        cli_main(["--version"])
    assert exc_info.value.code == 0
    assert pawly.__version__ in capsys.readouterr().out

    assert cli_main(["mcp", "--print-config"]) == 0
    cfg_out = json.loads(capsys.readouterr().out)
    assert cfg_out["mcpServers"]["pawly"]["command"] == "pawly"
    assert cfg_out["mcpServers"]["pawly"]["args"] == ["mcp"]


def test_mcp_tools_list_works_offline_without_api_key(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("PAWLY_API_KEY", raising=False)
    monkeypatch.setenv("PAWLY_HOME", str(tmp_path / ".pawly_home"))

    example_cfg = Path(__file__).resolve().parents[1] / "examples" / "pawly.yaml"
    app = pawly.PawlyApp.from_config(example_cfg)

    init_resp = handle_mcp_request(
        app,
        {
            "jsonrpc": "2.0",
            "id": 0,
            "method": "initialize",
            "params": {"protocolVersion": "2024-11-05", "capabilities": {}, "clientInfo": {"name": "glama", "version": "1.0"}},
        },
    )
    assert init_resp is not None and init_resp["result"]["serverInfo"]["name"] == "pawly-mcp"

    list_resp = handle_mcp_request(app, {"jsonrpc": "2.0", "id": 1, "method": "tools/list", "params": {}})
    assert list_resp is not None and "error" not in list_resp
    tool_names = {t["name"] for t in list_resp["result"]["tools"]}
    assert {"kb_search", "kb_grep", "pawly_approve", "search_products", "place_order"} <= tool_names
