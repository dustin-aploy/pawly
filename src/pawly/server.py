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


def _mcp_tool_list(app: PawlyApp, session_id: str) -> list[dict[str, Any]]:
    sess = app.session(session_id=session_id)
    tools: list[dict[str, Any]] = []
    for t in sess.tools:
        fn = t["function"]
        tools.append(
            {
                "name": fn["name"],
                "description": fn["description"],
                "inputSchema": fn["parameters"],
            }
        )
    has_approval = any(r.requires_handoff for r in app.registry.list_skills()) or bool(app.pawprint_boundaries.get("review"))
    if has_approval:
        tools.append(
            {
                "name": "pawly_approve",
                "description": "Confirm or decline a paused sensitive write action returned by a Pawly write gate.",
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
                    "serverInfo": {"name": "pawly-mcp", "version": "0.8.2"},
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
