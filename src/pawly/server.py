"""Universal MCP Bridge (`pawly mcp`) powered by Pawly Cloud Leaderboard Engine.

Standard Model Context Protocol (MCP) JSON-RPC 2.0 server over stdio.
Exposes EVERY registered tool directly wrapped with Pawly Cloud's Plane 2 Static
Tool Contract Proxy (preserving full leaderboard tool-selection accuracy, never
hiding tools behind opaque generic wrappers!), plus `kb_search` / `kb_grep` when a
knowledge base is mounted, and `pawly_approve` when any write requires approval.
"""

from __future__ import annotations

import json
import sys
from typing import Any, TextIO
from uuid import uuid4

from .app import PawlyApp, ToolCallItem
from .cloud_client import CloudAWMError


def _local_mcp_tool_list(app: PawlyApp) -> list[dict[str, Any]]:
    """Build MCP tool definitions strictly from local schemas when Pawly Cloud is unavailable."""
    tools: list[dict[str, Any]] = []
    seen_names: set[str] = set()
    for item in app._schema_payloads():
        name = str(item["name"])
        seen_names.add(name)
        op = str(item.get("operation") or "read")
        requires_approval = bool(item.get("requires_approval", False))
        policy = "review" if requires_approval else "allow"
        approval_str = "required" if requires_approval else "none"
        desc = str(item.get("description") or item.get("label") or name).strip()
        contract_line = f"[Pawly Tool Contract] operation={op}; policy={policy}; approval={approval_str}"
        full_desc = f"{desc}\n{contract_line}" if desc else contract_line
        tools.append(
            {
                "name": name,
                "description": full_desc,
                "inputSchema": dict(item.get("parameters") or {"type": "object", "properties": {}, "required": []}),
            }
        )
    if app.knowledge is not None and app.knowledge.doc_count > 0:
        titles = ", ".join(d.title for d in app.knowledge.docs[:10])
        if "kb_search" not in seen_names:
            tools.append(
                {
                    "name": "kb_search",
                    "description": (
                        f"Search registered session knowledge documents using BM25 lexical ranking. "
                        f"Available docs ({app.knowledge.doc_count}): {titles}.\n"
                        "[Pawly Tool Contract] operation=read; policy=allow; approval=none"
                    ),
                    "inputSchema": {
                        "type": "object",
                        "properties": {
                            "query": {"type": "string", "description": "Search query for policy or knowledge lookup."},
                        },
                        "required": ["query"],
                    },
                }
            )
        if "kb_grep" not in seen_names:
            tools.append(
                {
                    "name": "kb_grep",
                    "description": (
                        "Regex or literal substring search across session knowledge document lines.\n"
                        "[Pawly Tool Contract] operation=read; policy=allow; approval=none"
                    ),
                    "inputSchema": {
                        "type": "object",
                        "properties": {
                            "pattern": {"type": "string", "description": "Regex or literal substring pattern to grep."},
                        },
                        "required": ["pattern"],
                    },
                }
            )
    return tools


def _mcp_tool_list(app: PawlyApp, session_id: str) -> list[dict[str, Any]]:
    tools: list[dict[str, Any]] = []
    try:
        sess = app.session(session_id=session_id)
        for t in sess.tools:
            fn = t["function"]
            tools.append(
                {
                    "name": fn["name"],
                    "description": fn["description"],
                    "inputSchema": fn["parameters"],
                }
            )
    except CloudAWMError:
        tools = _local_mcp_tool_list(app)
    existing_names = {t["name"] for t in tools}
    has_approval = any(r.requires_handoff for r in app.registry.list_skills()) or bool(app.pawprint_boundaries.get("review"))
    if has_approval and "pawly_approve" not in existing_names:
        tools.append(
            {
                "name": "pawly_approve",
                "description": "Confirm or decline a paused action or reply flagged by Pawly Risk Gate.",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "approval_id": {"type": "string", "description": "The approval.id returned when the write paused."},
                        "approved": {"type": "boolean", "description": "True to execute, False to decline.", "default": True},
                        "arguments": {"type": "object", "description": "Optional updated parameters for the approved write."},
                    },
                    "required": ["approval_id"],
                },
            }
        )
    return tools


def handle_mcp_request(
    app: PawlyApp,
    msg: dict[str, Any],
    *,
    session_id: str = "mcp_default",
) -> dict[str, Any] | None:
    """Process one JSON-RPC 2.0 MCP message and return the response dict (or None for notifications)."""
    method = str(msg.get("method") or "")
    req_id = msg.get("id")
    params = msg.get("params") or {}

    if method == "notifications/initialized" or (req_id is None and method.startswith("notifications/")):
        return None

    def _ok(result: Any) -> dict[str, Any]:
        return {"jsonrpc": "2.0", "id": req_id, "result": result}

    def _err(code: int, message: str) -> dict[str, Any]:
        return {"jsonrpc": "2.0", "id": req_id, "error": {"code": code, "message": message}}

    try:
        if method == "initialize":
            return _ok(
                {
                    "protocolVersion": "2024-11-05",
                    "capabilities": {"tools": {}},
                    "serverInfo": {"name": "pawly-mcp", "version": "0.8.6"},
                }
            )
        if method == "ping":
            return _ok({})
        if method == "tools/list":
            return _ok({"tools": _mcp_tool_list(app, session_id)})
        if method == "tools/call":
            tname = str(params.get("name") or "")
            targs = dict(params.get("arguments") or {})
            sess = app.session(session_id=session_id)
            if tname == "pawly_approve":
                executed = sess.approve(
                    str(targs["approval_id"]),
                    approved=bool(targs.get("approved", True)),
                    arguments=targs.get("arguments") if isinstance(targs.get("arguments"), dict) else None,
                )
                payload: Any = {"status": "completed", "executed": executed}
            else:
                cid = f"call_mcp_{uuid4().hex[:10]}"
                verdict = sess.review({"content": "", "tool_calls": [{"id": cid, "name": tname, "arguments": targs}]})
                if verdict.blocked:
                    payload = {"status": "blocked", "reason": verdict.guard_hint}
                elif verdict.should_retry:
                    payload = {"status": "guard_retry", "hint": verdict.guard_hint}
                elif verdict.needs_approval and verdict.approval is not None:
                    payload = {
                        "status": "needs_approval",
                        "approval": verdict.approval.to_dict(),
                        "message": "Confirm exact action and parameters with user, then call `pawly_approve`.",
                    }
                else:
                    executed = sess.run_tools(verdict.tool_calls, approved=False)
                    payload = executed[-1]["result"] if len(executed) == 1 else {"executed": executed}
            text = payload if isinstance(payload, str) else json.dumps(payload, ensure_ascii=False, default=str)
            return _ok({"content": [{"type": "text", "text": text}], "isError": False})
        return _err(-32601, f"Method not found: {method}")
    except Exception as exc:
        return _err(-32000, str(exc))


def run_mcp_stdio(
    app: PawlyApp,
    *,
    stdin: TextIO | None = None,
    stdout: TextIO | None = None,
) -> None:
    """Serve Pawly MCP bridge over stdio using JSON-RPC 2.0 (line-delimited JSON)."""
    inp = stdin or sys.stdin
    out = stdout or sys.stdout
    for raw_line in inp:
        line = raw_line.strip()
        if not line:
            continue
        try:
            msg = json.loads(line)
        except Exception:
            continue
        resp = handle_mcp_request(app, msg)
        if resp is not None:
            out.write(json.dumps(resp, ensure_ascii=False) + "\n")
            out.flush()


__all__ = [
    "handle_mcp_request",
    "run_mcp_stdio",
]
