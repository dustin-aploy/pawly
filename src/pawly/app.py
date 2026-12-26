"""Unified Thin Open-Source Pawly SDK (`pawly` v0.8.6 — Cloud Brain, Local Hands).

ONE canonical developer interface backed by Pawly Cloud's unified 3-Plane Engine:
  - The developer's LLM ALWAYS sees ALL registered tools wrapped by Pawly Cloud's
    Plane 2 Static Tool Contract Proxy (0-byte system-prompt invasion, ~94.5% KV cache hit).
  - Pawly Cloud runs the unified Engine (Plane 1 Cache-Locked BYOM Compute Router,
    Plane 2 Static Contract Proxy, Plane 3 Pre-Call Hygiene, Pre-Write, Payment & Safety
    Guards, 0-LLM Instant Read Chaining, Exact Arithmetic/Rate Digests & Hybrid Cloud KB).
  - Local Python handlers, credentials, and BYOM LLM calls NEVER leave the developer's machine.

Quickstart:
    import pawly

    @pawly.skill(description="Search local catalog products by query and max price.")
    def search_products(query: str, max_price: float = 350.0) -> dict:
        return {"results": [{"sku": "WH-1000XM5", "price": 298.0}]}

    @pawly.skill(
        description="Place a checkout order (pauses for user approval).",
        write=True,
        require_approval=True,
    )
    def place_order(sku: str, quantity: int = 1) -> dict:
        return {"status": "order_submitted", "sku": sku, "quantity": quantity}

    # 1. Register skills, knowledge base & BYOM model pool
    app = pawly.register(
        skills=[search_products, place_order],
        knowledge="./policies",
        models=["openai/gpt-6-luna", "openai/gpt-6.1-terra", "openai/gpt-6.1-sol"],
    )

    # 2A. Run end-to-end with your BYOM models (full tools + Plane 1/2/3 Cloud Engine):
    out = app.run("Find wireless headphones under $350 and place an order", user_id="u1")
    if out.needs_approval:
        out = app.approve(out.approval.id, approved=True)

    # 2B. Or drop directly into LangGraph / OpenAI Agents / CrewAI / custom loops:
    tools = app.tools()                 # ALL registered tools with Plane-2 Contracts + Plane-3 Guards
    session = app.session(user_id="u1") # Full Plane 1/2/3 step-by-step control
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from functools import wraps
import inspect
import json
import os
from pathlib import Path
import re
from typing import Any, Callable, Iterable, Mapping, Sequence
from urllib import error as urllib_error, parse as urllib_parse, request as urllib_request
from uuid import uuid4

from .cloud_client import CloudAWMClient, DEFAULT_CLOUD_API_URL
from .knowledge import Knowledge, build_knowledge
from .local_registry import LocalRegistry, LocalSkillRecord, _slug_name
from .models import Model, ModelTelemetry, PreparedRequest, make_universal_runner, parse_model_spec

_GENERIC_NAMES = frozenset({"run", "helper", "handle", "execute", "process", "do_it", "do_stuff", "test", "main", "fn", "func"})
_SECRET_LEAK_RE = re.compile(
    r"(sk-[A-Za-z0-9]{16,}|ghp_[A-Za-z0-9]{16,}|pawly_live_[A-Za-z0-9_-]{10,}|pypi-[A-Za-z0-9_-]{20,}|password\s*=\s*['\"][^'\"]+['\"])",
    re.IGNORECASE,
)
_SENSITIVE_WRITE_RE = re.compile(
    r"\b(pay|payment|checkout|refund|cancel|delete|charge|transfer|payout|wire|send|order|submit)\b",
    re.IGNORECASE,
)


@dataclass(slots=True)
class SkillValidationIssue:
    skill: str
    severity: str  # error | warning
    rule: str
    message: str

    def to_dict(self) -> dict[str, str]:
        return asdict(self)


@dataclass(slots=True)
class RegistrationReport:
    passed: bool
    skill_count: int
    knowledge_count: int
    approval_protected: list[str] = field(default_factory=list)
    issues: list[SkillValidationIssue] = field(default_factory=list)

    @property
    def error_count(self) -> int:
        return sum(1 for i in self.issues if i.severity == "error")

    @property
    def warning_count(self) -> int:
        return sum(1 for i in self.issues if i.severity == "warning")

    def to_dict(self) -> dict[str, Any]:
        return {
            "passed": self.passed,
            "skill_count": self.skill_count,
            "knowledge_count": self.knowledge_count,
            "error_count": self.error_count,
            "warning_count": self.warning_count,
            "approval_protected": list(self.approval_protected),
            "issues": [i.to_dict() for i in self.issues],
        }

    def summary(self) -> str:
        status = "PASSED" if self.passed else "FAILED"
        lines = [
            f"Pawly Registration [{status}]: {self.skill_count} skill(s), {self.knowledge_count} knowledge doc(s), "
            f"{self.error_count} error(s), {self.warning_count} warning(s)."
        ]
        if self.approval_protected:
            lines.append(f"  Approval-protected writes: {', '.join(self.approval_protected)}")
        for issue in self.issues:
            tag = "ERROR" if issue.severity == "error" else "WARN "
            lines.append(f"  [{tag}] {issue.skill} ({issue.rule}): {issue.message}")
        return "\n".join(lines)


@dataclass(slots=True)
class ToolCallItem:
    id: str
    name: str
    arguments: dict[str, Any] = field(default_factory=dict)
    zero_llm: bool = False

    def to_openai_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "type": "function",
            "function": {
                "name": self.name,
                "arguments": json.dumps(self.arguments, ensure_ascii=False, sort_keys=True),
            },
        }


@dataclass(slots=True)
class PendingApproval:
    id: str
    tool: str
    arguments: dict[str, Any] = field(default_factory=dict)
    reason: str = ""
    session_id: str = ""
    kind: str = "action"  # "action" | "reply"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class ReviewVerdict:
    verdict: str  # "execute" | "retry" | "needs_approval" | "blocked" | "final"
    is_final: bool = False
    should_retry: bool = False
    needs_approval: bool = False
    blocked: bool = False
    guard_hint: str = ""
    reply: str = ""
    tool_calls: list[ToolCallItem] = field(default_factory=list)
    approval: PendingApproval | None = None
    guard_event: dict[str, Any] | None = None
    risk_gate: dict[str, Any] | None = None


@dataclass(slots=True)
class RunOutcome:
    status: str  # "completed" | "needs_approval" | "blocked" | "max_turns"
    reply: str = ""
    session_id: str = ""
    approval: PendingApproval | None = None
    executed_steps: list[dict[str, Any]] = field(default_factory=list)
    stats: dict[str, Any] = field(default_factory=dict)
    risk_gate: dict[str, Any] | None = None

    @property
    def needs_approval(self) -> bool:
        return self.status == "needs_approval"

    def to_dict(self) -> dict[str, Any]:
        return {
            "status": self.status,
            "reply": self.reply,
            "session_id": self.session_id,
            "needs_approval": self.needs_approval,
            "approval": self.approval.to_dict() if self.approval else None,
            "executed_steps": list(self.executed_steps),
            "stats": dict(self.stats),
            "risk_gate": self.risk_gate,
        }


class PawlyApprovalRequiredError(RuntimeError):
    """Raised when a wrapped tool callable requires explicit user approval before write execution."""

    def __init__(self, *, approval: PendingApproval) -> None:
        super().__init__(f'Approval required ({approval.id}) before running "{approval.tool}": {approval.reason}')
        self.approval = approval


def validate_local_skills(records: Iterable[LocalSkillRecord]) -> list[SkillValidationIssue]:
    """Validate locally registered skill schemas against the Pawly Skill Contract."""
    issues: list[SkillValidationIssue] = []
    for rec in records:
        if rec.operation == "knowledge":
            continue
        if rec.name in _GENERIC_NAMES or "_" not in rec.name:
            issues.append(
                SkillValidationIssue(
                    skill=rec.name,
                    severity="warning",
                    rule="verb_noun_name",
                    message=f'Use a descriptive verb_noun snake_case name instead of "{rec.name}".',
                )
            )
        if len((rec.description or "").strip()) < 16 or rec.description.strip().lower() == rec.label.strip().lower():
            issues.append(
                SkillValidationIssue(
                    skill=rec.name,
                    severity="error",
                    rule="clear_description",
                    message="Add a clear 1-sentence description stating what the skill does and returns.",
                )
            )
        if rec.format in {"python_skill", "mcp_tool"} and not rec.parameters:
            issues.append(
                SkillValidationIssue(
                    skill=rec.name,
                    severity="warning",
                    rule="typed_parameters",
                    message="Declare typed parameters so Pawly Cloud and your LLM can bind inputs cleanly.",
                )
            )
        if rec.operation == "write" and _SENSITIVE_WRITE_RE.search(f"{rec.name} {rec.description}") and not rec.requires_handoff:
            issues.append(
                SkillValidationIssue(
                    skill=rec.name,
                    severity="error",
                    rule="write_requires_handoff",
                    message="Sensitive write/financial skills must declare `require_approval=True`.",
                )
            )
        if _SECRET_LEAK_RE.search(f"{rec.description} {rec.handoff_reason or ''}"):
            issues.append(
                SkillValidationIssue(
                    skill=rec.name,
                    severity="error",
                    rule="no_secret_in_metadata",
                    message="Potential secret/token detected in skill metadata! Keep credentials in env vars only.",
                )
            )
    return issues


def _extract_llm_response_parts(response: Any) -> tuple[str, list[dict[str, Any]], dict[str, Any]]:
    """Parse OpenAI SDK objects, Anthropic-like dicts, or simple `{'content': ..., 'tool_calls': ...}` dicts."""
    content = ""
    raw_tcs: list[Any] = []
    usage: dict[str, Any] = {}

    if isinstance(response, Mapping):
        content = str(response.get("content") or "")
        raw_tcs = list(response.get("tool_calls") or [])
        u = response.get("usage")
        if isinstance(u, Mapping):
            usage = dict(u)
    else:
        if hasattr(response, "choices") and response.choices:
            msg = response.choices[0].message
            content = str(getattr(msg, "content", "") or "")
            raw_tcs = list(getattr(msg, "tool_calls", None) or [])
        else:
            content = str(getattr(response, "content", "") or "")
            raw_tcs = list(getattr(response, "tool_calls", None) or [])
        u = getattr(response, "usage", None)
        if u is not None:
            pt = int(getattr(u, "prompt_tokens", None) or getattr(u, "input_tokens", None) or 0)
            det = getattr(u, "prompt_tokens_details", None) or getattr(u, "input_tokens_details", None)
            ct = int(getattr(det, "cached_tokens", 0) or 0) if det is not None else 0
            usage = {"prompt_tokens": pt, "cached_tokens": ct}

    normalized_tcs: list[dict[str, Any]] = []
    for tc in raw_tcs:
        if isinstance(tc, ToolCallItem):
            normalized_tcs.append({"id": tc.id, "name": tc.name, "arguments": tc.arguments})
            continue
        if isinstance(tc, Mapping):
            fn = tc.get("function") if isinstance(tc.get("function"), Mapping) else tc
            name = str(fn.get("name") or "")
            raw_args = fn.get("arguments") if "arguments" in fn else tc.get("arguments")
            tc_id = str(tc.get("call_id") or tc.get("id") or f"call_{uuid4().hex[:10]}")
        else:
            fn = getattr(tc, "function", tc)
            name = str(getattr(fn, "name", "") or "")
            raw_args = getattr(fn, "arguments", None)
            tc_id = str(getattr(tc, "call_id", None) or getattr(tc, "id", None) or f"call_{uuid4().hex[:10]}")
        if isinstance(raw_args, str):
            try:
                args = json.loads(raw_args) if raw_args.strip() else {}
            except Exception:
                args = {}
        elif isinstance(raw_args, Mapping):
            args = dict(raw_args)
        else:
            args = {}
        if name:
            normalized_tcs.append({"id": tc_id, "name": name, "arguments": args})

    return content, normalized_tcs, usage


def _execute_openapi_http(rec: LocalSkillRecord, provided_args: dict[str, Any], *, timeout: float = 15.0) -> Any:
    spec_path = Path(rec.source_path) if rec.source_path else None
    if spec_path is None or not spec_path.exists():
        return {"error": f"OpenAPI spec file not found for {rec.name}"}
    spec = json.loads(spec_path.read_text(encoding="utf-8", errors="ignore"))
    servers = spec.get("servers") or []
    base_url = str((servers[0] or {}).get("url") or "").strip().rstrip("/") if servers else ""
    if not base_url.startswith(("http://", "https://")):
        return {"error": f"OpenAPI spec for {rec.name} has no http(s) servers[0].url"}
    matched_method = matched_path = ""
    for rpath, methods in (spec.get("paths") or {}).items():
        if not isinstance(methods, dict):
            continue
        for method, op_obj in methods.items():
            if not isinstance(op_obj, dict):
                continue
            op_id = str(op_obj.get("operationId") or f"{method}_{rpath}").strip()
            if _slug_name(op_id) == rec.name:
                matched_method = method.upper()
                matched_path = str(rpath)
                break
        if matched_method:
            break
    if not matched_method:
        return {"error": f"Operation {rec.name} not found in {spec_path.name}"}

    args = dict(provided_args or {})
    final_path = matched_path
    for pname in re.findall(r"\{([^}]+)\}", matched_path):
        if pname in args:
            final_path = final_path.replace("{" + pname + "}", urllib_parse.quote(str(args.pop(pname)), safe=""))
    url = f"{base_url}{final_path}"
    body_bytes = None
    headers = {"Accept": "application/json", "User-Agent": "pawly-sdk/0.8.6"}
    if matched_method in {"GET", "DELETE", "HEAD"}:
        if args:
            url = f"{url}?{urllib_parse.urlencode({k: str(v) for k, v in args.items()})}"
    else:
        body_bytes = json.dumps(args, ensure_ascii=False).encode("utf-8")
        headers["Content-Type"] = "application/json"
    req = urllib_request.Request(url, data=body_bytes, headers=headers, method=matched_method)
    try:
        with urllib_request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read().decode("utf-8", errors="replace")
            try:
                return json.loads(raw)
            except Exception:
                return {"status": resp.status, "text": raw[:2000]}
    except urllib_error.HTTPError as exc:
        return {"error": f"HTTP {exc.code}", "body": exc.read().decode("utf-8", errors="ignore")[:500]}
    except Exception as exc:
        return {"error": str(exc)}


def _parse_simple_config(path: Path) -> dict[str, Any]:
    raw = path.read_text(encoding="utf-8")
    if path.suffix.lower() == ".json":
        data = json.loads(raw)
        if not isinstance(data, dict):
            raise ValueError(f"Config file must contain a JSON object: {path}")
        return data
    result: dict[str, Any] = {}
    current_key: str | None = None
    for raw_line in raw.splitlines():
        line = raw_line.split("#", 1)[0].rstrip()
        if not line.strip():
            continue
        stripped = line.strip()
        if stripped.startswith("- ") and current_key is not None:
            val = stripped[2:].strip().strip('"').strip("'")
            existing = result.get(current_key)
            if not isinstance(existing, list):
                existing = []
                result[current_key] = existing
            existing.append(val)
            continue
        if ":" in stripped and not line.startswith((" ", "\t")):
            key, _, rest = stripped.partition(":")
            key = key.strip()
            val = rest.strip().strip('"').strip("'")
            current_key = key
            if val == "":
                result[key] = []
            elif val.lower() in {"true", "false"}:
                result[key] = val.lower() == "true"
            elif val.startswith("[") and val.endswith("]"):
                result[key] = [x.strip().strip('"').strip("'") for x in val[1:-1].split(",") if x.strip()]
            else:
                result[key] = val
    return result


class PawlySession:
    """Drop-in stateful 3-Plane Leaderboard Session backed by Pawly Cloud (`/v1/engine/sessions/*`)."""

    def __init__(
        self,
        app: "PawlyApp",
        *,
        user_id: str = "",
        session_id: str | None = None,
        system_prompt: str = "",
    ) -> None:
        self.app = app
        self.user_id = user_id
        self.messages: list[dict[str, Any]] = []
        if system_prompt:
            self.messages.append({"role": "system", "content": system_prompt})

        init_resp = app._create_cloud_session(user_id=user_id, session_id=session_id)
        self.session_id: str = str(init_resp["session_id"])
        self.tools: list[dict[str, Any]] = list(init_resp.get("contract_tools") or [])
        self.instant_chains: list[str] = list(init_resp.get("instant_chains") or [])
        self.nested_write_detected: bool = bool(init_resp.get("nested_write_detected", False))
        self.has_kb: bool = bool(init_resp.get("has_kb", False))
        self.kb_backend: str = str(init_resp.get("kb_backend") or "none")
        self.executed_steps: list[dict[str, Any]] = []
        self._last_stats: dict[str, Any] = {}
        self._pending_remaining_calls: dict[str, list[dict[str, Any]]] = {}

    def add_user_message(self, content: str) -> None:
        text = str(content or "").strip()
        if text:
            self.messages.append({"role": "user", "content": text})

    def prepare(self, *, is_retry: bool = False) -> PreparedRequest:
        """Plane 1 + Plane 3C: Ask Pawly Cloud Leaderboard Engine for optimal `(model, effort)` & projected messages."""
        resp = self.app._cloud_client().prepare_turn(
            self.session_id,
            messages=self.messages,
            is_retry=is_retry,
            api_url=self.app.api_url,
        )
        return PreparedRequest(
            model=str(resp.get("model") or (self.app.models[0].id if self.app.models else "openai/gpt-6-luna")),
            effort=str(resp.get("effort") or "medium"),
            messages=list(resp.get("messages") or self.messages),
            tools=list(resp.get("tools") or self.tools),
            timeout_s=int(resp.get("timeout_s") or 180),
            tier_id=str(resp.get("tier_id") or ""),
            escalated_this_turn=bool(resp.get("escalated", False)),
        )

    def review(self, response: Any, *, enforce_approval: bool = True) -> ReviewVerdict:
        """Plane 3A + 3B: Validate LLM output via Pawly Cloud (pre-call hygiene, safety guards, Risk Gate)."""
        content, tool_calls, usage = _extract_llm_response_parts(response)
        resp = self.app._cloud_client().review_turn(
            self.session_id,
            content=content,
            tool_calls=tool_calls,
            usage=usage,
            enforce_approval=enforce_approval,
            api_url=self.app.api_url,
        )
        verdict = str(resp.get("verdict") or "final")
        risk_gate = resp.get("risk_gate") if isinstance(resp.get("risk_gate"), Mapping) else None
        rg_dict = dict(risk_gate) if risk_gate is not None else None
        parsed_calls = [
            ToolCallItem(
                id=str(c["id"]),
                name=str(c["name"]),
                arguments=dict(c.get("arguments") or {}),
                zero_llm=bool(c.get("zero_llm", False)),
            )
            for c in (resp.get("tool_calls") or [])
        ]
        pa = resp.get("pending_approval")
        approval = (
            PendingApproval(
                id=str(pa["id"]),
                tool=str(pa["tool"]),
                arguments=dict(pa.get("arguments") or {}),
                reason=str(pa.get("reason") or ""),
                session_id=self.session_id,
                kind=str(pa.get("kind") or ("reply" if str(pa["tool"]) == "agent_reply" else "action")),
            )
            if isinstance(pa, Mapping)
            else None
        )
        if verdict == "retry":
            hint = str(resp.get("guard_hint") or "")
            if hint:
                self.messages.append({"role": "user", "content": hint})
            return ReviewVerdict(
                verdict="retry",
                should_retry=True,
                guard_hint=hint,
                reply=content,
                guard_event=resp.get("guard_event"),
                risk_gate=rg_dict,
            )
        if verdict == "final":
            self.messages.append({"role": "assistant", "content": content})
            return ReviewVerdict(verdict="final", is_final=True, reply=content, risk_gate=rg_dict)
        if verdict == "blocked":
            return ReviewVerdict(
                verdict="blocked",
                blocked=True,
                guard_hint=str(resp.get("guard_hint") or ""),
                reply=content,
                tool_calls=parsed_calls,
                guard_event=resp.get("guard_event"),
                risk_gate=rg_dict,
            )
        if verdict == "needs_approval":
            # Execute any safe preceding calls before pausing on Risk Gate
            if parsed_calls:
                self.messages.append(
                    {
                        "role": "assistant",
                        "content": content or None,
                        "tool_calls": [tc.to_openai_dict() for tc in parsed_calls],
                    }
                )
            return ReviewVerdict(
                verdict="needs_approval",
                needs_approval=True,
                reply=content,
                tool_calls=parsed_calls,
                approval=approval,
                guard_event=resp.get("guard_event"),
                risk_gate=rg_dict,
            )
        # verdict == "execute"
        self.messages.append(
            {
                "role": "assistant",
                "content": content or None,
                "tool_calls": [tc.to_openai_dict() for tc in parsed_calls],
            }
        )
        return ReviewVerdict(
            verdict="execute",
            reply=content,
            tool_calls=parsed_calls,
            guard_event=resp.get("guard_event"),
            risk_gate=rg_dict,
        )

    def _exec_one_local(self, tc: ToolCallItem, *, approved: bool = False) -> str:
        """Execute one tool strictly locally (or Cloud KB search/grep for registered KB docs)."""
        tname = tc.name
        args = dict(tc.arguments or {})
        if tname == "kb_search":
            kb_res = self.app._cloud_client().search_kb(
                self.session_id,
                query=str(args.get("query") or ""),
                api_url=self.app.api_url,
            )
            return str(kb_res.get("content") or "")
        if tname in {"kb_grep", "grep"}:
            kb_res = self.app._cloud_client().grep_kb(
                self.session_id,
                pattern=str(args.get("pattern") or ""),
                api_url=self.app.api_url,
            )
            return str(kb_res.get("content") or "")
        if tname == "transfer_to_human_agents":
            custom_handler = self.app.registry._live_handlers.get(tname)
            if custom_handler is not None:
                try:
                    out = custom_handler(**args)
                    return out if isinstance(out, str) else json.dumps(out, ensure_ascii=False, default=str)
                except Exception as exc:
                    return f"Error executing {tname}: {exc}"
            return json.dumps(
                {
                    "status": "transferred_to_human",
                    "handover": True,
                    "summary": str(args.get("summary") or ""),
                    "reason": str(args.get("reason") or ""),
                    "session_id": self.session_id,
                },
                ensure_ascii=False,
            )

        rec = self.app.registry.get(tname)
        if rec is None:
            return json.dumps({"error": f"Tool '{tname}' is not registered locally."})
        has_bound = rec.name in self.app.registry._live_handlers or tname in self.app.registry._live_handlers
        if rec.format == "python_skill" or has_bound:
            try:
                out = self.app.registry.run(rec.name, args, approved=approved)
                res = out.get("result")
                return res if isinstance(res, str) else json.dumps(res, ensure_ascii=False, default=str)
            except Exception as exc:
                return f"Error executing {tname}: {exc}"
        if rec.format == "openapi_http":
            res = _execute_openapi_http(rec, args)
            return json.dumps(res, ensure_ascii=False, default=str)
        if rec.format == "skill_md" and rec.source_path and Path(rec.source_path).exists():
            return Path(rec.source_path).read_text(encoding="utf-8", errors="ignore")[:3000]
        return json.dumps({"skill": tname, "status": "unbound_spec", "arguments": args})

    def run_tools(
        self,
        tool_calls: Sequence[ToolCallItem],
        *,
        approved: bool = False,
        max_chain_hops: int = 2,
    ) -> list[dict[str, Any]]:
        """Execute local tools + automatically run Cloud Plane 3C 0-LLM Instant Chained read hops."""
        if not tool_calls:
            return []
        executed: list[dict[str, Any]] = []
        current_calls = list(tool_calls)

        for hop in range(max_chain_hops + 1):
            wave_msgs: list[dict[str, Any]] = []
            wave_steps: list[dict[str, Any]] = []
            for tc in current_calls:
                raw_out = self._exec_one_local(tc, approved=approved)
                tmsg = {"role": "tool", "tool_call_id": tc.id, "name": tc.name, "content": raw_out}
                wave_msgs.append(tmsg)
                step_rec = {
                    "id": tc.id,
                    "skill": tc.name,
                    "arguments": tc.arguments,
                    "zero_llm": tc.zero_llm or (hop > 0),
                    "result": raw_out,
                }
                wave_steps.append(step_rec)
                executed.append(step_rec)
                self.executed_steps.append(step_rec)

            obs = self.app._cloud_client().observe_tools(
                self.session_id,
                tool_messages=wave_msgs,
                api_url=self.app.api_url,
            )
            self._last_stats = dict(obs.get("stats") or {})
            proj_by_id = {
                str(p["tool_call_id"]): str(p["content"])
                for p in (obs.get("projected_outputs") or [])
                if isinstance(p, Mapping) and p.get("tool_call_id")
            }
            for tmsg, step_rec in zip(wave_msgs, wave_steps):
                projected = proj_by_id.get(tmsg["tool_call_id"], tmsg["content"])
                tmsg["content"] = projected
                step_rec["result"] = projected
                self.messages.append(tmsg)

            prefetch_raw = list(obs.get("prefetch_calls") or [])
            if not prefetch_raw or hop >= max_chain_hops:
                break
            chained = [
                ToolCallItem(
                    id=str(c["id"]),
                    name=str(c["name"]),
                    arguments=dict(c.get("arguments") or {}),
                    zero_llm=True,
                )
                for c in prefetch_raw
            ]
            # Append synthetic 0-LLM assistant turn so OpenAI/Anthropic message history stays valid
            self.messages.append(
                {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [c.to_openai_dict() for c in chained],
                }
            )
            current_calls = chained

        return executed

    def approve(
        self,
        approval_id: str,
        *,
        approved: bool = True,
        arguments: dict[str, Any] | None = None,
    ) -> list[dict[str, Any]]:
        """Resolve a paused Risk Gate intervention (action or reply) via Pawly Cloud."""
        res = self.app._cloud_client().approve_action(
            self.session_id,
            approval_id=approval_id,
            approved=approved,
            arguments=arguments,
            api_url=self.app.api_url,
        )
        tname = str(res.get("tool") or "")
        item_kind = str(res.get("kind") or ("reply" if tname == "agent_reply" else "action"))
        call_id = str(res.get("call_id") or f"call_apr_{uuid4().hex[:8]}")
        if item_kind == "reply":
            if approved:
                reply_text = str(res.get("reply") or "")
                self.messages.append({"role": "assistant", "content": reply_text})
                return [{"tool": tname, "kind": "reply", "status": "approved", "reply": reply_text}]
            self.messages.append(
                {
                    "role": "assistant",
                    "content": "Paused at Pawly Risk Gate — conversation handed off for human review.",
                }
            )
            return []
        if not approved:
            self.messages.append(
                {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [ToolCallItem(id=call_id, name=tname, arguments={}).to_openai_dict()],
                }
            )
            self.messages.append(
                {
                    "role": "tool",
                    "tool_call_id": call_id,
                    "name": tname,
                    "content": json.dumps({"status": "declined_by_user", "message": "User declined this action at Risk Gate."}),
                }
            )
            return []

        calls = [
            ToolCallItem(id=str(c["id"]), name=str(c["name"]), arguments=dict(c.get("arguments") or {}))
            for c in (res.get("tool_calls") or [])
        ]
        if calls:
            self.messages.append(
                {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [c.to_openai_dict() for c in calls],
                }
            )
        return self.run_tools(calls, approved=True)

    def stats(self) -> dict[str, Any]:
        return dict(self._last_stats)

    def record_outcome(
        self,
        *,
        success: bool,
        csat: float | None = None,
        output_tokens: int | None = None,
        weight: float = 1.0,
    ) -> dict[str, Any]:
        """Report task outcome back to Pawly Cloud to calibrate Plane 1 Compute Router online."""
        return self.app._cloud_client().record_session_feedback(
            self.session_id,
            success=success,
            csat=csat,
            output_tokens=output_tokens,
            weight=weight,
            api_url=self.app.api_url,
        )


def _default_models_from_env() -> list[str]:
    """Auto-select a sensible BYOM model ladder from whichever provider key is set in the environment."""
    if os.environ.get("OPENAI_API_KEY", "").strip():
        return ["openai/gpt-6-luna", "openai/gpt-6.1-terra", "openai/gpt-6.1-sol"]
    if os.environ.get("ANTHROPIC_API_KEY", "").strip():
        return ["anthropic/claude-haiku-4", "anthropic/claude-sonnet-4.5", "anthropic/claude-opus-4.5"]
    if os.environ.get("GEMINI_API_KEY", "").strip():
        return ["google/gemini-2.5-flash", "google/gemini-2.5-pro"]
    if os.environ.get("DEEPSEEK_API_KEY", "").strip():
        return ["deepseek/deepseek-chat", "deepseek/deepseek-reasoner"]
    if os.environ.get("DASHSCOPE_API_KEY", "").strip():
        return ["qwen/qwen-turbo", "qwen/qwen-plus", "qwen/qwen-max"]
    return ["openai/gpt-6-luna", "openai/gpt-6.1-terra", "openai/gpt-6.1-sol"]


def _iter_skill_items(value: Any) -> list[Any]:
    """Normalize a single function/path/tool object or an iterable of them into a flat list."""
    if value is None:
        return []
    if isinstance(value, (str, Path)) or callable(value):
        return [value]
    if isinstance(getattr(value, "name", None), str) and any(
        callable(getattr(value, attr, None)) for attr in ("func", "_run", "run", "invoke")
    ):
        return [value]
    if isinstance(value, Mapping):
        return [v for v in value.values() if v is not None]
    return list(value)


def _load_pawprint_boundaries(path: str | Path) -> dict[str, list[str]]:
    """Parse allow/review/block/smart action boundaries from a `.pawprint.yaml` or JSON contract."""
    try:
        from .pawprint_loader import load_pawprint_file  # type: ignore[import-not-found]

        loaded = load_pawprint_file(path)
        cfg = loaded.config
        return {
            "allow": list(cfg.allowed_actions),
            "review": list(cfg.review_actions),
            "block": list(cfg.blocked_actions),
            "smart": list(getattr(cfg, "smart_actions", ()) or ()),
        }
    except OSError:
        raise
    except Exception:
        pass

    file_path = Path(path)
    raw = file_path.read_text(encoding="utf-8")
    if file_path.suffix.lower() == ".json":
        data = json.loads(raw)
        if not isinstance(data, Mapping):
            raise ValueError(f"Pawprint JSON must be a mapping, got {type(data).__name__}")
        actions_block = data.get("actions")
        actions = actions_block if isinstance(actions_block, Mapping) else data

        def _json_bucket(*keys: str) -> list[str]:
            items: list[str] = []
            for k in keys:
                val = actions.get(k)
                if isinstance(val, (list, tuple)):
                    for item in val:
                        if isinstance(item, str) and item.strip():
                            items.append(item.strip())
                    if items:
                        return items
            return items

        return {
            "allow": _json_bucket("allow", "allowed_actions"),
            "review": _json_bucket("review", "review_actions"),
            "block": _json_bucket("block", "blocked_actions"),
            "smart": _json_bucket("smart", "smart_actions"),
        }

    buckets: dict[str, list[str]] = {"allow": [], "review": [], "block": [], "smart": []}
    key_map = {
        "allow": "allow",
        "allowed_actions": "allow",
        "review": "review",
        "review_actions": "review",
        "block": "block",
        "blocked_actions": "block",
        "smart": "smart",
        "smart_actions": "smart",
    }
    current: str | None = None
    current_indent: int | None = None
    for raw_line in raw.splitlines():
        line = raw_line.split("#", 1)[0].rstrip()
        if not line.strip():
            continue
        indent = len(line) - len(line.lstrip(" \t"))
        stripped = line.strip()
        if stripped.startswith("- "):
            if current is not None:
                if current_indent is None or indent >= current_indent:
                    val = stripped[2:].strip().strip('"').strip("'")
                    if val:
                        buckets[current].append(val)
                else:
                    current = None
                    current_indent = None
            continue
        if ":" in stripped:
            k, _, rest = stripped.partition(":")
            mapped = key_map.get(k.strip().lower())
            if mapped is not None:
                val = rest.strip()
                if val.startswith("[") and val.endswith("]"):
                    for item in val[1:-1].split(","):
                        cleaned = item.strip().strip('"').strip("'")
                        if cleaned:
                            buckets[mapped].append(cleaned)
                    current = None
                    current_indent = None
                elif val == "" or val.startswith("#"):
                    current = mapped
                    current_indent = indent
                else:
                    current = None
                    current_indent = None
            else:
                current = None
                current_indent = None
            continue
        if current is not None and indent <= (current_indent or 0):
            current = None
            current_indent = None
    return buckets


class PawlyApp:
    """Unified Thin Pawly SDK Client powered by Pawly Cloud Engine."""

    def __init__(
        self,
        *,
        skills: Iterable[Any] | None = None,
        skills_dir: str | Path | None = None,
        knowledge: Any = None,
        handlers: Mapping[str, Callable[..., Any]] | None = None,
        models: str | Model | Sequence[str | Model | Mapping[str, Any]] | None = None,
        pawprint: str | Path | None = None,
        router_profile: str = "auto",
        instructions: str = "",
        llm: Callable[[PreparedRequest], Any] | None = None,
        workspace: str | Path = ".pawly",
        api_key: str | None = None,
        cloud_url: str | None = None,
        api_url: str | None = None,
        client: CloudAWMClient | None = None,
        classify_domains: bool = True,
        domain_classifier: Callable[[list[dict[str, Any]]], dict[str, str]] | None = None,
        user_tool_names: Sequence[str] | None = None,
        discoverable_tool_names: Sequence[str] | None = None,
        auto_feedback: bool = True,
    ) -> None:
        self.registry = LocalRegistry(workspace)
        self.api_key = api_key
        self.cloud_url = cloud_url
        self.api_url = ((api_url or "").strip() or os.environ.get("PAWLY_API_URL", "").strip() or DEFAULT_CLOUD_API_URL).rstrip("/")
        self._client = client
        self._custom_llm = llm
        self._classify_domains = bool(classify_domains)
        self._domain_classifier = domain_classifier
        self.user_tool_names: list[str] = [str(x).strip() for x in (user_tool_names or ()) if str(x).strip()]
        self.discoverable_tool_names: list[str] = [str(x).strip() for x in (discoverable_tool_names or ()) if str(x).strip()]
        self.auto_feedback = bool(auto_feedback)
        self.router_profile = router_profile
        self.instructions = instructions
        self.telemetry = ModelTelemetry(Path(workspace) / "model_telemetry.json")

        raw_models: list[Any] = []
        if models is not None:
            if isinstance(models, (str, Model, Mapping)):
                raw_models.append(models)
            else:
                raw_models.extend(models)
        if not raw_models:
            raw_models = _default_models_from_env()
        self.models: list[Model] = [parse_model_spec(m) for m in raw_models]
        self._model_by_id: dict[str, Model] = {m.id: m for m in self.models}
        self._llm_runner = make_universal_runner(self._model_by_id, custom_llm=llm, telemetry=self.telemetry)

        self.knowledge: Knowledge | None = None
        self.pawprint_boundaries: dict[str, list[str]] = {}
        self._sessions: dict[str, PawlySession] = {}
        self._approval_to_session: dict[str, str] = {}
        self._approval_origin: dict[str, str] = {}
        self._knowledge_manifest_path: Path = self.registry.workspace_dir / "knowledge.json"

        if skills_dir is not None:
            self.registry.register_path(skills_dir)
        if skills is not None:
            for item in _iter_skill_items(skills):
                self._register_one_skill(item)
        self._maybe_classify_domains()
        if knowledge is not None:
            self.register_knowledge(knowledge)
        else:
            self._load_persisted_knowledge()
        if handlers:
            for name, fn in handlers.items():
                self.bind(name, fn)
        if pawprint is not None:
            self.load_pawprint(pawprint)

    def _maybe_classify_domains(self) -> None:
        """Run LLM domain classification ONLY when explicitly supplied or real env key present & not mock llm."""
        if self._domain_classifier is not None:
            self.registry.classify_domains_with_llm(domain_classifier=self._domain_classifier)
            return
        if not self._classify_domains or self._custom_llm is not None:
            return
        if os.environ.get("PAWLY_LLM_DOMAIN_CLASSIFY", "1") == "0":
            return
        if not (
            os.environ.get("PAWLY_DOMAIN_LLM_API_KEY", "").strip()
            or os.environ.get("OPENAI_API_KEY", "").strip()
        ):
            return
        self.registry.classify_domains_with_llm()

    def _cloud_client(self) -> CloudAWMClient:
        if self._client is None:
            self._client = CloudAWMClient(api_key=self.api_key, cloud_url=self.cloud_url)
        return self._client

    def bind(self, skill_name: str, handler: Callable[..., Any]) -> "PawlyApp":
        """Bind a local Python callable to any registered skill spec (MCP/OpenAPI/SKILL.md/Pawprint)."""
        if not callable(handler):
            raise TypeError(f"Handler for '{skill_name}' must be callable.")
        self.registry._live_handlers[_slug_name(skill_name)] = handler
        self.registry._live_handlers[skill_name] = handler
        return self

    def load_pawprint(self, path: str | Path) -> dict[str, list[str]]:
        """Load allow/review/block/smart action boundaries from a `.pawprint.yaml` contract."""
        self.pawprint_boundaries = _load_pawprint_boundaries(path)
        return self.pawprint_boundaries

    def _register_one_skill(self, item: Any) -> Any:
        if callable(item):
            return self.registry.register_function(item)
        if isinstance(item, (str, Path)):
            return self.registry.register_path(item)
        # Duck-typed support for LangChain / LangGraph / CrewAI / OpenAI Agents tool objects
        tool_name = getattr(item, "name", None)
        if isinstance(tool_name, str) and tool_name.strip():
            for attr in ("func", "_run", "run", "invoke"):
                fn = getattr(item, attr, None)
                if callable(fn):
                    desc = getattr(item, "description", None)
                    return self.registry.register_function(
                        fn,
                        name=tool_name.strip(),
                        description=str(desc).strip() if isinstance(desc, str) and desc.strip() else None,
                    )
        raise TypeError(f"Unsupported skill item type: {type(item).__name__}")

    def register(
        self,
        func_or_path: Callable[..., Any] | str | Path | None = None,
        *,
        skills: Any = None,
        knowledge: Any = None,
        strict: bool = False,
    ) -> RegistrationReport:
        if func_or_path is not None:
            for item in _iter_skill_items(func_or_path):
                self._register_one_skill(item)
        if skills is not None:
            for item in _iter_skill_items(skills):
                self._register_one_skill(item)
        if knowledge is not None:
            self.register_knowledge(knowledge)
        self._maybe_classify_domains()
        report = self.registration_report()
        if strict and not report.passed:
            raise ValueError(report.summary())
        return report

    def _load_persisted_knowledge(self) -> None:
        if not self._knowledge_manifest_path.is_file():
            return
        try:
            payload = json.loads(self._knowledge_manifest_path.read_text(encoding="utf-8"))
        except Exception:
            return
        raw_docs = payload.get("docs") if isinstance(payload, dict) else None
        if isinstance(raw_docs, dict) and raw_docs:
            self.knowledge = build_knowledge(raw_docs)

    def _save_persisted_knowledge(self) -> None:
        if self.knowledge is None or not self.knowledge.docs:
            return
        try:
            self.registry.workspace_dir.mkdir(parents=True, exist_ok=True)
            docs_map = {doc.doc_id: doc.content for doc in self.knowledge.docs}
            self._knowledge_manifest_path.write_text(
                json.dumps(
                    {
                        "schema_version": "pawly.knowledge_manifest.v1",
                        "doc_count": len(docs_map),
                        "docs": docs_map,
                    },
                    indent=2,
                    ensure_ascii=False,
                )
                + "\n",
                encoding="utf-8",
            )
        except Exception:
            pass

    def register_knowledge(self, source: Any) -> Knowledge:
        kb = build_knowledge(source)
        if kb is not None:
            if self.knowledge is None:
                self.knowledge = kb
            else:
                self.knowledge.add(kb)
            self._save_persisted_knowledge()
        assert self.knowledge is not None
        return self.knowledge

    @classmethod
    def from_config(
        cls,
        config_path: str | Path,
        *,
        llm: Callable[[PreparedRequest], Any] | None = None,
        handlers: Mapping[str, Callable[..., Any]] | None = None,
        api_key: str | None = None,
        cloud_url: str | None = None,
        api_url: str | None = None,
        client: CloudAWMClient | None = None,
        strict: bool = False,
    ) -> "PawlyApp":
        cfg_file = Path(config_path).resolve()
        cfg = _parse_simple_config(cfg_file)
        base_dir = cfg_file.parent
        ws_path = Path(cfg.get("workspace") or (base_dir / ".pawly"))
        if not ws_path.is_absolute():
            ws_path = (base_dir / ws_path).resolve()

        raw_models = cfg.get("models") or cfg.get("model")
        models = [raw_models] if isinstance(raw_models, str) else list(raw_models or [])
        pawprint = cfg.get("pawprint")
        pawprint_path = (Path(pawprint) if Path(pawprint).is_absolute() else (base_dir / pawprint)) if isinstance(pawprint, str) and pawprint else None

        app = cls(
            models=models or None,
            pawprint=pawprint_path,
            instructions=str(cfg.get("instructions") or ""),
            handlers=handlers,
            llm=llm,
            workspace=ws_path,
            api_key=api_key,
            cloud_url=cloud_url,
            api_url=api_url,
            client=client,
        )
        raw_skills = cfg.get("skills")
        for sp in ([raw_skills] if isinstance(raw_skills, str) else list(raw_skills or [])):
            resolved = Path(sp) if Path(sp).is_absolute() else (base_dir / sp)
            if resolved.exists():
                app.registry.register_path(resolved)
        raw_kb = cfg.get("knowledge")
        for kp in ([raw_kb] if isinstance(raw_kb, str) else list(raw_kb or [])):
            resolved = Path(kp) if Path(kp).is_absolute() else (base_dir / kp)
            if resolved.exists():
                app.register_knowledge(resolved)
        if strict:
            report = app.registration_report()
            if not report.passed:
                raise ValueError(report.summary())
        return app

    def validate(self) -> list[SkillValidationIssue]:
        return validate_local_skills(self.registry.list_skills())

    def registration_report(self) -> RegistrationReport:
        records = self.registry.list_skills()
        skill_records = [r for r in records if r.operation != "knowledge"]
        kb_count = self.knowledge.doc_count if self.knowledge is not None else 0
        issues = validate_local_skills(skill_records)
        protected = [r.name for r in skill_records if r.requires_handoff]
        return RegistrationReport(
            passed=not any(i.severity == "error" for i in issues),
            skill_count=len(skill_records),
            knowledge_count=kb_count,
            approval_protected=protected,
            issues=issues,
        )

    def _schema_payloads(self) -> list[dict[str, Any]]:
        import copy as _copy

        out: list[dict[str, Any]] = []
        for rec in self.registry.list_skills():
            if rec.operation == "knowledge":
                continue
            if isinstance(rec.parameters_schema, dict) and rec.parameters_schema.get("type") == "object":
                params_obj = _copy.deepcopy(rec.parameters_schema)
            else:
                props: dict[str, Any] = {}
                req: list[str] = []
                for p in rec.parameters:
                    props[p.name] = {"type": p.type, "description": p.description or p.name}
                    if p.required:
                        req.append(p.name)
                params_obj = {"type": "object", "properties": props, "required": req}
            out.append(
                {
                    "name": rec.name,
                    "label": rec.label,
                    "domain": rec.domain,
                    "domain_explicit": rec.domain_explicit,
                    "operation": rec.operation,
                    "requires_approval": rec.requires_handoff,
                    "approval_reason": rec.handoff_reason or "",
                    "description": rec.description,
                    "parameters": params_obj,
                }
            )
        return out

    def _create_cloud_session(self, *, user_id: str = "", session_id: str | None = None) -> dict[str, Any]:
        kb_docs = self.knowledge.to_cloud_docs() if self.knowledge is not None else []
        kwargs: dict[str, Any] = {
            "tools": self._schema_payloads(),
            "knowledge_docs": kb_docs,
            "models": [m.id for m in self.models],
            "router_profile": self.router_profile,
            "user_id": user_id,
            "session_id": session_id,
            "pawprint_boundaries": self.pawprint_boundaries or None,
            "api_url": self.api_url,
        }
        if self.user_tool_names:
            kwargs["user_tool_names"] = list(self.user_tool_names)
        if self.discoverable_tool_names:
            kwargs["discoverable_tool_names"] = list(self.discoverable_tool_names)
        return self._cloud_client().create_session(**kwargs)

    # ------------------------------------------------------------------
    # ONE Canonical Leaderboard Developer Interface
    # ------------------------------------------------------------------

    def session(
        self,
        *,
        user_id: str = "",
        session_id: str | None = None,
        system_prompt: str | None = None,
    ) -> PawlySession:
        """Create or fetch a stateful 3-Plane Leaderboard Session (zero-prompt-invasion, full tools)."""
        if session_id and session_id in self._sessions:
            return self._sessions[session_id]
        prompt = self.instructions if system_prompt is None else system_prompt
        sess = PawlySession(self, user_id=user_id, session_id=session_id, system_prompt=prompt)
        self._sessions[sess.session_id] = sess
        if session_id:
            self._sessions[session_id] = sess
        return sess

    def _drive_session(self, sess: PawlySession, *, max_turns: int = 20) -> RunOutcome:
        for _ in range(max_turns):
            req = sess.prepare()
            resp = self._llm_runner(req)
            verdict = sess.review(resp)
            if verdict.should_retry:
                continue
            if verdict.blocked:
                if self.auto_feedback:
                    try:
                        sess.record_outcome(success=False, weight=0.3)
                    except Exception:
                        pass
                return RunOutcome(
                    status="blocked",
                    reply=verdict.guard_hint or verdict.reply,
                    session_id=sess.session_id,
                    executed_steps=list(sess.executed_steps),
                    stats=sess.stats(),
                    risk_gate=verdict.risk_gate,
                )
            if verdict.is_final:
                if self.auto_feedback:
                    try:
                        sess.record_outcome(success=bool((verdict.reply or "").strip()), weight=0.3)
                    except Exception:
                        pass
                return RunOutcome(
                    status="completed",
                    reply=verdict.reply,
                    session_id=sess.session_id,
                    executed_steps=list(sess.executed_steps),
                    stats=sess.stats(),
                    risk_gate=verdict.risk_gate,
                )
            if verdict.tool_calls:
                sess.run_tools(verdict.tool_calls, approved=False)
            if verdict.needs_approval and verdict.approval is not None:
                self._approval_to_session[verdict.approval.id] = sess.session_id
                self._approval_origin[verdict.approval.id] = "run"
                return RunOutcome(
                    status="needs_approval",
                    reply=verdict.reply or verdict.approval.reason,
                    session_id=sess.session_id,
                    approval=verdict.approval,
                    executed_steps=list(sess.executed_steps),
                    stats=sess.stats(),
                    risk_gate=verdict.risk_gate,
                )
        if self.auto_feedback:
            try:
                sess.record_outcome(success=False, weight=0.3)
            except Exception:
                pass
        return RunOutcome(
            status="max_turns",
            reply="",
            session_id=sess.session_id,
            executed_steps=list(sess.executed_steps),
            stats=sess.stats(),
        )

    def run(
        self,
        task: str,
        *,
        user_id: str = "",
        session_id: str | None = None,
        max_turns: int = 20,
    ) -> RunOutcome:
        """Run a multi-step task end-to-end on the Cloud Leaderboard Engine + local BYOM LLM + local tools."""
        sess = self.session(user_id=user_id, session_id=session_id)
        sess.add_user_message(task)
        return self._drive_session(sess, max_turns=max_turns)

    def approve(
        self,
        approval_id: str,
        *,
        approved: bool = True,
        arguments: dict[str, Any] | None = None,
        max_turns: int = 20,
        continue_llm: bool | None = None,
    ) -> RunOutcome:
        """Approve or decline a paused sensitive write action and resume the exact Leaderboard session.

        When the paused write came from `app.run(...)`, `continue_llm` defaults to `True` so the
        BYOM LLM finishes the conversation cleanly. When the paused write came from `app.tools()`
        (e.g. LangGraph / OpenAI Agents / CrewAI), `continue_llm` defaults to `False` so the
        approved local tool runs immediately without triggering an extra internal LLM call.
        """
        sid = self._approval_to_session.pop(approval_id, None)
        origin = self._approval_origin.pop(approval_id, "run")
        if sid is None or sid not in self._sessions:
            raise KeyError(f'Unknown or already resolved approval_id: "{approval_id}"')
        sess = self._sessions[sid]
        executed = sess.approve(approval_id, approved=approved, arguments=arguments)
        should_continue = (origin == "run") if continue_llm is None else bool(continue_llm)
        if should_continue:
            return self._drive_session(sess, max_turns=max_turns)
        reply = (
            str(executed[-1].get("result") or "Approved action executed.")
            if (approved and executed)
            else "Action declined by user."
        )
        return RunOutcome(
            status="completed",
            reply=reply,
            session_id=sess.session_id,
            executed_steps=list(sess.executed_steps),
            stats=sess.stats(),
        )

    def openai_tools(self, *, session_id: str | None = None) -> list[dict[str, Any]]:
        """Return ALL registered tools wrapped by Cloud Plane 2 Static Contract Proxy (OpenAI schema)."""
        return list(self.session(session_id=session_id).tools)

    def anthropic_tools(self, *, session_id: str | None = None) -> list[dict[str, Any]]:
        """Return ALL registered tools wrapped by Cloud Plane 2 Static Contract Proxy (Anthropic schema)."""
        return [
            {
                "name": t["function"]["name"],
                "description": t["function"]["description"],
                "input_schema": t["function"]["parameters"],
            }
            for t in self.openai_tools(session_id=session_id)
        ]

    def tools(self, *, user_id: str = "", session_id: str | None = None) -> list[Callable[..., Any]]:
        """Return ALL registered tools as Plane-2/Plane-3 wrapped Python callables (for LangGraph/CrewAI/OpenAI Agents).

        Unlike legacy 2-tool hiding, the LLM sees EVERY registered tool directly with its static
        Plane 2 contract description while each invocation executes through Cloud Plane 3 Guards & 0-LLM Chaining!
        """
        sess = self.session(user_id=user_id, session_id=session_id)
        wrapped_callables: list[Callable[..., Any]] = []

        for schema in sess.tools:
            fn_spec = schema["function"]
            tname = str(fn_spec["name"])
            contract_desc = str(fn_spec["description"])
            rec = self.registry.get(tname)

            def _make_callable(
                name: str,
                desc: str,
                record: LocalSkillRecord | None,
                spec: Mapping[str, Any],
            ) -> Callable[..., Any]:
                orig_fn = (
                    self.registry._live_handlers.get(record.name) or self.registry._live_handlers.get(name)
                    if record is not None
                    else None
                )

                tool_sig: inspect.Signature | None = None
                tool_ann: dict[str, Any] = {}
                if orig_fn is not None:
                    try:
                        tool_sig = inspect.signature(orig_fn)
                        tool_ann = dict(getattr(orig_fn, "__annotations__", {}))
                    except Exception:
                        tool_sig = None
                else:
                    params_schema = spec.get("parameters") or {}
                    props = params_schema.get("properties") or {}
                    req_set = set(params_schema.get("required") or [])
                    sig_params: list[inspect.Parameter] = []
                    type_map = {"string": str, "integer": int, "number": float, "boolean": bool, "array": list, "object": dict}
                    for pname, pobj in props.items():
                        pt = type_map.get(str((pobj or {}).get("type") or "string"), str) if isinstance(pobj, Mapping) else str
                        tool_ann[pname] = pt
                        sig_params.append(
                            inspect.Parameter(
                                pname,
                                inspect.Parameter.POSITIONAL_OR_KEYWORD,
                                default=inspect.Parameter.empty if pname in req_set else None,
                                annotation=pt,
                            )
                        )
                    if sig_params:
                        tool_sig = inspect.Signature(sig_params)

                def _guarded_tool(*args: Any, **kwargs: Any) -> Any:
                    call_args = dict(kwargs)
                    if args and tool_sig is not None:
                        bound = tool_sig.bind(*args, **kwargs)
                        bound.apply_defaults()
                        call_args = dict(bound.arguments)
                    elif args:
                        raise TypeError(f"{name}() accepts keyword arguments only.")
                    cid = f"call_{uuid4().hex[:10]}"
                    verdict = sess.review({"content": "", "tool_calls": [{"id": cid, "name": name, "arguments": call_args}]})
                    if verdict.blocked:
                        return {"status": "blocked", "reason": verdict.guard_hint}
                    if verdict.should_retry:
                        return {"status": "guard_retry", "hint": verdict.guard_hint}
                    if verdict.needs_approval and verdict.approval is not None:
                        self._approval_to_session[verdict.approval.id] = sess.session_id
                        self._approval_origin[verdict.approval.id] = "tools"
                        return {
                            "status": "needs_approval",
                            "approval": verdict.approval.to_dict(),
                            "message": f"Paused at Pawly Risk Gate: confirm with user and call app.approve('{verdict.approval.id}', approved=True).",
                        }
                    out = sess.run_tools(verdict.tool_calls, approved=False)
                    return out[-1]["result"] if len(out) == 1 else {"executed": out}

                _guarded_tool.__name__ = name
                _guarded_tool.__doc__ = desc
                if tool_sig is not None:
                    _guarded_tool.__signature__ = tool_sig  # type: ignore[attr-defined]
                if tool_ann:
                    _guarded_tool.__annotations__ = tool_ann
                return _guarded_tool

            wrapped_callables.append(_make_callable(tname, contract_desc, rec, fn_spec))

        return wrapped_callables

    # Persistent user preference memory APIs & online router calibration feedback
    def record_outcome(
        self,
        session_id: str,
        *,
        success: bool,
        csat: float | None = None,
        output_tokens: int | None = None,
        weight: float = 1.0,
    ) -> dict[str, Any]:
        """Report task outcome back to Pawly Cloud to calibrate Plane 1 Compute Router online."""
        return self._cloud_client().record_session_feedback(
            session_id,
            success=success,
            csat=csat,
            output_tokens=output_tokens,
            weight=weight,
            api_url=self.api_url,
        )

    def remember(self, user_id: str, key: str, value: Any, *, category: str = "preference") -> dict[str, Any]:
        return self._cloud_client().manage_memory(action="set", user_id=user_id, key=key, value=value, category=category)

    def memories(self, user_id: str) -> dict[str, Any]:
        return self._cloud_client().manage_memory(action="list", user_id=user_id)

    def forget(self, user_id: str, *, key: str = "", memory_id: str = "", clear_all: bool = False) -> dict[str, Any]:
        return self._cloud_client().manage_memory(
            action="clear" if clear_all else "delete",
            user_id=user_id,
            key=key,
            memory_id=memory_id,
        )


def register(
    skills_or_path: Any = None,
    *,
    skills: Any = None,
    skills_dir: str | Path | None = None,
    knowledge: Any = None,
    handlers: Mapping[str, Callable[..., Any]] | None = None,
    models: str | Model | Sequence[str | Model | Mapping[str, Any]] | None = None,
    pawprint: str | Path | None = None,
    router_profile: str = "auto",
    instructions: str = "",
    llm: Callable[[PreparedRequest], Any] | None = None,
    workspace: str | Path = ".pawly",
    api_key: str | None = None,
    cloud_url: str | None = None,
    api_url: str | None = None,
    client: CloudAWMClient | None = None,
    strict: bool = False,
    classify_domains: bool = True,
    domain_classifier: Callable[[list[dict[str, Any]]], dict[str, str]] | None = None,
    user_tool_names: Sequence[str] | None = None,
    discoverable_tool_names: Sequence[str] | None = None,
    auto_feedback: bool = True,
) -> PawlyApp:
    """Canonical unified entry point: register local skills, knowledge & BYOM models onto Pawly Leaderboard Engine."""
    merged: list[Any] = _iter_skill_items(skills_or_path) + _iter_skill_items(skills)

    app = PawlyApp(
        skills=merged or None,
        skills_dir=skills_dir,
        knowledge=knowledge,
        handlers=handlers,
        models=models,
        pawprint=pawprint,
        router_profile=router_profile,
        instructions=instructions,
        llm=llm,
        workspace=workspace,
        api_key=api_key,
        cloud_url=cloud_url,
        api_url=api_url,
        client=client,
        classify_domains=classify_domains,
        domain_classifier=domain_classifier,
        user_tool_names=user_tool_names,
        discoverable_tool_names=discoverable_tool_names,
        auto_feedback=auto_feedback,
    )
    if strict:
        report = app.registration_report()
        if not report.passed:
            raise ValueError(report.summary())
    return app


__all__ = [
    "PawlyApp",
    "PawlyApprovalRequiredError",
    "PawlySession",
    "PendingApproval",
    "RegistrationReport",
    "ReviewVerdict",
    "RunOutcome",
    "SkillValidationIssue",
    "ToolCallItem",
    "register",
    "validate_local_skills",
]
