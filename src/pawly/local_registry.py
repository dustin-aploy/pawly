"""Local Multi-Spec Skill Registry, @pawly.skill SDK decorator, and Cloud AWM client bridge.

Cloud Brain, Local Hands:
  - Parses & registers local Python `@pawly.skill` functions (safe AST parsing),
    MCP tool JSON, OpenAPI 3.1 JSON, `SKILL.md` workflows, Pawprint YAML, and policy docs
    into `.pawly/registry.json` with zero source upload.
  - Routes natural-language goals via Pawly Cloud AWM (sending ONLY lightweight tool
    schemas, never source code or credentials).
  - Executes local Python skill handlers under local safety handoff boundaries and
    writes auditable JSONL receipts to `.pawly/receipts.jsonl`.
"""

from __future__ import annotations

import ast
import asyncio
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from functools import wraps
from hashlib import sha256
import importlib.util
import inspect
import json
from pathlib import Path
import re
from time import perf_counter
import types
from typing import Any, Callable, Mapping, Sequence, TypeVar, Union, get_args, get_origin

from .cloud_client import CloudAWMClient, PaymentMethodRequiredError, TrialLimitReachedError

F = TypeVar("F", bound=Callable[..., Any])

_TOKEN_RE = re.compile(r"[a-z0-9_]+")
_WRITE_RE = re.compile(
    r"\b(create|update|modify|cancel|delete|remove|submit|apply|issue|refund|exchange|return|send|book|reserve|pay|checkout|dispute|negotiate|write|post|put|patch|charge|transfer)\b",
    re.IGNORECASE,
)
_SENSITIVE_RE = re.compile(
    r"\b(pay|payment|checkout|refund|cancel|dispute|delete|2fa|otp|password|charge|transfer|authorization|sign-off|irreversible|send)\b",
    re.IGNORECASE,
)
_DOMAIN_HINTS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("Commerce", re.compile(r"\b(shop|product|cart|checkout|order|refund|return|coupon|price|flight|hotel|trip|travel|retail|sku|warranty|headphones)\b", re.I)),
    ("Finance", re.compile(r"\b(invoice|billing|stripe|payment|subscription|renewal|dispute|budget|bank|tax|payout|spend|contract|saas|discount)\b", re.I)),
    ("Email", re.compile(r"\b(email|gmail|outlook|inbox|newsletter|reply|draft|mail)\b", re.I)),
    ("Workspace", re.compile(r"\b(calendar|meeting|schedule|notion|drive|doc|note|task|linear|jira|ticket)\b", re.I)),
    ("Messaging", re.compile(r"\b(slack|telegram|whatsapp|sms|chat|dm|message|notify|alert|handoff|support)\b", re.I)),
    ("Identity", re.compile(r"\b(auth|oauth|2fa|otp|login|password|token|credential|kyc|identity|verify)\b", re.I)),
    ("Developer", re.compile(r"\b(github|repo|pull request|deploy|ci|build|code|api|webhook|endpoint|openapi|mcp|sql|postgres|supabase)\b", re.I)),
    ("Documents", re.compile(r"\b(pdf|ocr|parse|document|contract|sop|policy|manual|extract)\b", re.I)),
    ("Data", re.compile(r"\b(sql|database|query|analytics|metric|dashboard|table|csv|report)\b", re.I)),
    ("Operations", re.compile(r"\b(shipment|tracking|inventory|incident|oncall|monitor|ops|sla)\b", re.I)),
)
_STOPWORDS = frozenset({
    "a", "an", "the", "to", "of", "for", "in", "on", "at", "by", "and", "or",
    "my", "me", "i", "please", "can", "you", "help", "want", "need", "with",
    "this", "that", "it", "is", "are", "if", "not", "yet", "has", "have",
})
_SYNONYMS: dict[str, tuple[str, ...]] = {
    "find": ("search", "lookup", "list", "get"),
    "search": ("find", "lookup", "browse", "query"),
    "lookup": ("search", "find", "get", "fetch"),
    "buy": ("order", "checkout", "purchase", "cart"),
    "purchase": ("order", "checkout", "buy"),
    "checkout": ("order", "pay", "purchase"),
    "under": ("price", "max_price", "budget"),
    "cheap": ("price", "discount", "coupon"),
    "discount": ("coupon", "promo", "price"),
    "refund": ("return", "cancel", "reimburse"),
    "invoice": ("billing", "payment", "receipt"),
    "mail": ("email", "inbox", "reply"),
    "send": ("email", "notify", "message"),
}

# Process-local in-memory registry populated by `@pawly.skill`
_DECORATED_SKILLS: dict[str, tuple[Callable[..., Any], dict[str, Any]]] = {}


@dataclass(slots=True)
class LocalSkillParam:
    name: str
    type: str = "string"
    required: bool = True
    description: str = ""


@dataclass(slots=True)
class LocalSkillRecord:
    skill_id: str
    name: str
    label: str
    format: str  # python_skill | mcp_tool | openapi_http | skill_md | pawprint_yaml | knowledge_doc
    domain: str
    operation: str  # read | write | knowledge
    risk_level: str  # low | medium | high
    requires_handoff: bool
    handoff_reason: str | None
    description: str
    parameters: list[LocalSkillParam] = field(default_factory=list)
    source_path: str = ""
    callable_ref: str | None = None  # e.g. "skills/shop.py:apply_coupon"
    content_hash: str = ""
    registered_at: str = ""

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["parameters"] = [asdict(p) for p in self.parameters]
        return payload

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "LocalSkillRecord":
        params = [
            LocalSkillParam(
                name=str(p.get("name") or ""),
                type=str(p.get("type") or "string"),
                required=bool(p.get("required", True)),
                description=str(p.get("description") or ""),
            )
            for p in (data.get("parameters") or [])
            if isinstance(p, dict) and p.get("name")
        ]
        return cls(
            skill_id=str(data.get("skill_id") or ""),
            name=str(data.get("name") or ""),
            label=str(data.get("label") or data.get("name") or ""),
            format=str(data.get("format") or "python_skill"),
            domain=str(data.get("domain") or "Developer"),
            operation=str(data.get("operation") or "read"),
            risk_level=str(data.get("risk_level") or "low"),
            requires_handoff=bool(data.get("requires_handoff", False)),
            handoff_reason=str(data["handoff_reason"]) if data.get("handoff_reason") else None,
            description=str(data.get("description") or ""),
            parameters=params,
            source_path=str(data.get("source_path") or ""),
            callable_ref=str(data["callable_ref"]) if data.get("callable_ref") else None,
            content_hash=str(data.get("content_hash") or ""),
            registered_at=str(data.get("registered_at") or ""),
        )


def _humanize_name(raw: str) -> str:
    cleaned = re.sub(r"\.[^.]+$", "", raw)
    cleaned = cleaned.split(".")[-1]
    cleaned = re.sub(r"[_-]+", " ", cleaned).strip()
    if not cleaned:
        return "Local Skill"
    return " ".join(w[0].upper() + w[1:] for w in cleaned.split() if w)[:60]


def _slug_name(raw: str) -> str:
    slug = re.sub(r"[^a-z0-9_]+", "_", raw.strip().lower()).strip("_")
    return slug or "local_skill"


def _infer_domain(text: str, explicit: str | None = None) -> str:
    if explicit and explicit.strip():
        return explicit.strip()
    for domain, pat in _DOMAIN_HINTS:
        if pat.search(text):
            return domain
    return "Developer"


def _classify_risk(
    name: str,
    description: str,
    *,
    explicit_operation: str | None = None,
    explicit_handoff: bool | None = None,
    explicit_risk: str | None = None,
) -> tuple[str, str, bool, str | None]:
    text = f"{name} {description}"
    operation = (
        explicit_operation
        if explicit_operation in {"read", "write", "knowledge"}
        else ("write" if _WRITE_RE.search(text) else "read")
    )
    sensitive = bool(_SENSITIVE_RE.search(text))
    risk_level = (
        explicit_risk
        if explicit_risk in {"low", "medium", "high"}
        else ("high" if operation == "write" and sensitive else "medium" if operation == "write" or sensitive else "low")
    )
    requires_handoff = explicit_handoff if explicit_handoff is not None else (risk_level == "high")
    handoff_reason = (
        f'Paused before "{_humanize_name(name)}" because it performs a sensitive {operation} action requiring explicit user approval.'
        if requires_handoff
        else None
    )
    return operation, risk_level, requires_handoff, handoff_reason


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _parse_yaml_scalar(text: str, key: str) -> str | None:
    match = re.search(rf"^\s*{re.escape(key)}\s*:\s*[\"']?([^\"'\n#]+)[\"']?", text, re.IGNORECASE | re.MULTILINE)
    return match.group(1).strip() if match else None


def _annotation_to_json_type(ann: Any) -> str:
    """Convert a Python runtime type annotation or stringified/AST annotation to a JSON Schema type."""
    if ann is inspect.Parameter.empty or ann is None:
        return "string"
    if isinstance(ann, str):
        raw = ann.strip()
        if not raw:
            return "string"
        # Strip Optional[...] or `... | None` wrappers first
        low = raw.lower()
        if low.startswith("optional[") and low.endswith("]"):
            return _annotation_to_json_type(raw[9:-1])
        if "|" in raw:
            parts = [p.strip() for p in raw.split("|") if p.strip().lower() != "none"]
            if parts:
                return _annotation_to_json_type(parts[0])
        outer = low.split("[", 1)[0].split(".")[-1].strip()
        if outer in {"list", "tuple", "set", "frozenset", "sequence", "iterable", "collection"}:
            return "array"
        if outer in {"dict", "mapping", "mutablemapping"}:
            return "object"
        if outer in {"bool", "boolean"}:
            return "boolean"
        if outer in {"int", "integer"}:
            return "integer"
        if outer in {"float", "number", "decimal"}:
            return "number"
        if outer in {"str", "string", "any", "object"}:
            return "string"
        return "string"

    origin = get_origin(ann)
    if origin in (Union, getattr(types, "UnionType", Union)):
        non_none = [a for a in get_args(ann) if a is not type(None)]
        return _annotation_to_json_type(non_none[0]) if non_none else "string"
    if origin in (list, tuple, set, frozenset, Sequence) or ann in (list, tuple, set, frozenset):
        return "array"
    if origin in (dict, Mapping) or ann is dict:
        return "object"
    if ann is bool:
        return "boolean"
    if ann is int:
        return "integer"
    if ann is float:
        return "number"
    return "string"


def _invoke_callable(handler: Callable[..., Any], kwargs: dict[str, Any]) -> Any:
    """Invoke a sync or async Python handler cleanly from synchronous SDK execution."""
    result = handler(**kwargs)
    if not inspect.isawaitable(result):
        return result
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(result)
    with ThreadPoolExecutor(max_workers=1) as pool:
        return pool.submit(asyncio.run, result).result()


def skill(
    func: F | None = None,
    *,
    name: str | None = None,
    domain: str | None = None,
    description: str | None = None,
    operation: str | None = None,
    write: bool | None = None,
    risk: str | None = None,
    requires_handoff: bool | None = None,
    require_approval: bool | None = None,
    handoff_reason: str | None = None,
    approval_reason: str | None = None,
) -> Any:
    """Decorator to mark a local Python function as a Pawly skill.

    Works both bare (`@pawly.skill`) and parameterized:
        @pawly.skill(description="Issue a refund", write=True, require_approval=True)
    """
    resolved_operation = operation if operation is not None else ("write" if write is True else "read" if write is False else None)
    resolved_handoff = require_approval if require_approval is not None else requires_handoff
    resolved_reason = approval_reason if approval_reason is not None else handoff_reason

    def _decorate(fn: F) -> F:
        skill_name = _slug_name(name or fn.__name__)
        doc = (description or inspect.getdoc(fn) or _humanize_name(skill_name)).strip()
        sig = inspect.signature(fn)
        params: list[LocalSkillParam] = []
        for pname, param in sig.parameters.items():
            if pname in {"self", "cls", "context", "ctx"}:
                continue
            params.append(
                LocalSkillParam(
                    name=pname,
                    type=_annotation_to_json_type(param.annotation),
                    required=param.default is inspect.Parameter.empty,
                )
            )
        op, risk_level, handoff, default_hr = _classify_risk(
            skill_name,
            doc,
            explicit_operation=resolved_operation,
            explicit_handoff=resolved_handoff,
            explicit_risk=risk,
        )
        meta = {
            "name": skill_name,
            "label": _humanize_name(skill_name),
            "domain": _infer_domain(f"{skill_name} {doc}", domain),
            "description": doc,
            "operation": op,
            "risk_level": risk_level,
            "requires_handoff": handoff,
            "explicit_approval_declared": resolved_handoff is not None,
            "handoff_reason": resolved_reason or default_hr,
            "parameters": params,
        }
        target_fn: Any = fn
        try:
            setattr(target_fn, "__pawly_skill__", meta)
        except (AttributeError, TypeError):
            @wraps(fn)
            def _wrapped(*args: Any, **kwargs: Any) -> Any:
                return fn(*args, **kwargs)

            _wrapped.__signature__ = sig  # type: ignore[attr-defined]
            setattr(_wrapped, "__pawly_skill__", meta)
            target_fn = _wrapped
        _DECORATED_SKILLS[skill_name] = (target_fn, meta)
        return target_fn

    if func is not None:
        return _decorate(func)
    return _decorate


def _extract_python_skills_ast(path: Path) -> list[LocalSkillRecord]:
    raw = path.read_text(encoding="utf-8", errors="ignore")
    try:
        tree = ast.parse(raw, filename=str(path))
    except SyntaxError:
        return []

    records: list[LocalSkillRecord] = []
    decorated_nodes: list[tuple[ast.FunctionDef | ast.AsyncFunctionDef, dict[str, Any]]] = []
    plain_public_nodes: list[ast.FunctionDef | ast.AsyncFunctionDef] = []

    for node in tree.body:
        if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        if node.name.startswith("_"):
            continue
        matched_kwargs: dict[str, Any] | None = None
        for dec in node.decorator_list:
            dec_name = ""
            kwargs: dict[str, Any] = {}
            if isinstance(dec, ast.Name):
                dec_name = dec.id
            elif isinstance(dec, ast.Attribute):
                dec_name = dec.attr
            elif isinstance(dec, ast.Call):
                if isinstance(dec.func, ast.Name):
                    dec_name = dec.func.id
                elif isinstance(dec.func, ast.Attribute):
                    dec_name = dec.func.attr
                for kw in dec.keywords:
                    if kw.arg and isinstance(kw.value, ast.Constant):
                        kwargs[kw.arg] = kw.value.value
            if dec_name == "skill":
                matched_kwargs = kwargs
                break
        if matched_kwargs is not None:
            decorated_nodes.append((node, matched_kwargs))
        else:
            plain_public_nodes.append(node)

    targets = decorated_nodes if decorated_nodes else [(n, {}) for n in plain_public_nodes if ast.get_docstring(n)]
    content_hash = sha256(raw.encode("utf-8")).hexdigest()[:12]

    for fn_node, kw in targets:
        skill_name = _slug_name(str(kw.get("name") or fn_node.name))
        doc = str(kw.get("description") or ast.get_docstring(fn_node) or _humanize_name(skill_name)).strip()
        doc_first = " ".join(doc.splitlines()[:3]).strip()[:220]
        args = fn_node.args
        defaults_offset = len(args.args) - len(args.defaults)
        params: list[LocalSkillParam] = []
        for idx, arg in enumerate(args.args):
            if arg.arg in {"self", "cls", "context", "ctx"}:
                continue
            ann_str = ast.unparse(arg.annotation) if arg.annotation is not None else "str"
            ptype = _annotation_to_json_type(ann_str)
            params.append(LocalSkillParam(name=arg.arg, type=ptype, required=idx < defaults_offset))

        raw_write = kw.get("write")
        explicit_op = (
            str(kw["operation"]) if kw.get("operation")
            else ("write" if raw_write is True else "read" if raw_write is False else None)
        )
        explicit_handoff = (
            kw.get("require_approval") if isinstance(kw.get("require_approval"), bool)
            else kw.get("requires_handoff") if isinstance(kw.get("requires_handoff"), bool)
            else None
        )
        op, risk_level, req_handoff, default_hr = _classify_risk(
            skill_name,
            doc_first,
            explicit_operation=explicit_op,
            explicit_handoff=explicit_handoff,
            explicit_risk=str(kw["risk"]) if kw.get("risk") else None,
        )
        domain = _infer_domain(f"{skill_name} {doc_first}", str(kw["domain"]) if kw.get("domain") else None)
        hr = (
            str(kw["approval_reason"]) if kw.get("approval_reason")
            else str(kw["handoff_reason"]) if kw.get("handoff_reason")
            else default_hr
        )
        records.append(
            LocalSkillRecord(
                skill_id=f"local:{skill_name}",
                name=skill_name,
                label=_humanize_name(skill_name),
                format="python_skill",
                domain=domain,
                operation=op,
                risk_level=risk_level,
                requires_handoff=req_handoff,
                handoff_reason=hr,
                description=doc_first,
                parameters=params,
                source_path=str(path),
                callable_ref=f"{path.resolve()}:{fn_node.name}",
                content_hash=content_hash,
                registered_at=_now_iso(),
            )
        )
    return records


def _extract_json_skills(path: Path) -> list[LocalSkillRecord]:
    raw = path.read_text(encoding="utf-8", errors="ignore")
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError:
        return []
    content_hash = sha256(raw.encode("utf-8")).hexdigest()[:12]
    records: list[LocalSkillRecord] = []

    if isinstance(parsed, dict) and isinstance(parsed.get("paths"), dict):
        # OpenAPI spec
        info_title = str((parsed.get("info") or {}).get("title") or path.stem)
        for route_path, methods in parsed["paths"].items():
            if not isinstance(methods, dict):
                continue
            for method, op_obj in methods.items():
                if not isinstance(op_obj, dict):
                    continue
                op_id = str(op_obj.get("operationId") or f"{method}_{route_path}").strip()
                skill_name = _slug_name(op_id)
                desc = str(op_obj.get("summary") or op_obj.get("description") or f"{method.upper()} {route_path} ({info_title})").strip()[:220]
                explicit_op = "write" if method.lower() in {"post", "put", "patch", "delete"} else "read"
                params = [
                    LocalSkillParam(
                        name=str(p.get("name")),
                        type=str((p.get("schema") or {}).get("type") or "string"),
                        required=bool(p.get("required", False)),
                    )
                    for p in (op_obj.get("parameters") or [])
                    if isinstance(p, dict) and p.get("name")
                ]
                explicit_handoff = (
                    op_obj.get("x-pawly-require-approval")
                    if isinstance(op_obj.get("x-pawly-require-approval"), bool)
                    else None
                )
                op, risk, handoff, default_hr = _classify_risk(
                    skill_name,
                    desc,
                    explicit_operation=explicit_op,
                    explicit_handoff=explicit_handoff,
                )
                hr = str(op_obj.get("x-pawly-approval-reason") or "").strip() or default_hr
                records.append(
                    LocalSkillRecord(
                        skill_id=f"local:{skill_name}",
                        name=skill_name,
                        label=_humanize_name(skill_name),
                        format="openapi_http",
                        domain=_infer_domain(f"{info_title} {skill_name} {desc}"),
                        operation=op,
                        risk_level=risk,
                        requires_handoff=handoff,
                        handoff_reason=hr,
                        description=desc,
                        parameters=params,
                        source_path=str(path),
                        content_hash=content_hash,
                        registered_at=_now_iso(),
                    )
                )
        return records

    # MCP single tool or {"tools": [...]}
    tool_objs: list[dict[str, Any]] = []
    if isinstance(parsed, dict) and isinstance(parsed.get("tools"), list):
        tool_objs = [t for t in parsed["tools"] if isinstance(t, dict) and t.get("name")]
    elif isinstance(parsed, dict) and parsed.get("name"):
        tool_objs = [parsed]
    elif isinstance(parsed, list):
        tool_objs = [t for t in parsed if isinstance(t, dict) and t.get("name")]

    for tool in tool_objs:
        skill_name = _slug_name(str(tool["name"]))
        desc = str(tool.get("description") or _humanize_name(skill_name)).strip()[:220]
        schema = tool.get("inputSchema") or tool.get("parameters") or {}
        req_set = set(schema.get("required") or []) if isinstance(schema, dict) else set()
        props = schema.get("properties") if isinstance(schema, dict) else {}
        params = [
            LocalSkillParam(
                name=str(pname),
                type=str((pobj or {}).get("type") or "string") if isinstance(pobj, dict) else "string",
                required=pname in req_set,
                description=str((pobj or {}).get("description") or "") if isinstance(pobj, dict) else "",
            )
            for pname, pobj in (props.items() if isinstance(props, dict) else [])
        ]
        explicit_handoff = (
            tool.get("require_approval") if isinstance(tool.get("require_approval"), bool)
            else tool.get("requires_handoff") if isinstance(tool.get("requires_handoff"), bool)
            else None
        )
        op, risk, handoff, default_hr = _classify_risk(
            skill_name,
            desc,
            explicit_handoff=explicit_handoff,
        )
        hr = (
            str(tool.get("approval_reason") or "").strip()
            or str(tool.get("handoff_reason") or "").strip()
            or default_hr
        )
        records.append(
            LocalSkillRecord(
                skill_id=f"local:{skill_name}",
                name=skill_name,
                label=_humanize_name(skill_name),
                format="mcp_tool",
                domain=_infer_domain(f"{skill_name} {desc}"),
                operation=op,
                risk_level=risk,
                requires_handoff=handoff,
                handoff_reason=hr,
                description=desc,
                parameters=params,
                source_path=str(path),
                content_hash=content_hash,
                registered_at=_now_iso(),
            )
        )
    return records


def _extract_yaml_or_markdown_skill(path: Path) -> list[LocalSkillRecord]:
    raw = path.read_text(encoding="utf-8", errors="ignore").strip()
    if len(raw) < 12:
        return []
    content_hash = sha256(raw.encode("utf-8")).hexdigest()[:12]
    suffix = path.suffix.lower()

    if suffix in {".yaml", ".yml"}:
        raw_name = _parse_yaml_scalar(raw, "name") or _parse_yaml_scalar(raw, "id") or path.stem
        skill_name = _slug_name(raw_name)
        desc = _parse_yaml_scalar(raw, "description") or _humanize_name(skill_name)
        explicit_dom = _parse_yaml_scalar(raw, "category")
        explicit_op = (_parse_yaml_scalar(raw, "operation") or "").lower() or None
        req_confirm = _parse_yaml_scalar(raw, "require_user_confirmation")
        explicit_handoff = True if (req_confirm or "").lower() == "true" else None
        input_names = re.findall(r"^\s*-\s*name\s*:\s*([A-Za-z0-9_.-]+)", raw, re.MULTILINE)
        params = [LocalSkillParam(name=n, type="string", required=True) for n in input_names[:10]]
        op, risk, handoff, hr = _classify_risk(
            skill_name,
            f"{desc} {raw[:500]}",
            explicit_operation=explicit_op,
            explicit_handoff=explicit_handoff,
        )
        return [
            LocalSkillRecord(
                skill_id=f"local:{skill_name}",
                name=skill_name,
                label=_humanize_name(raw_name),
                format="pawprint_yaml",
                domain=_infer_domain(f"{raw_name} {desc} {raw[:400]}", explicit_dom),
                operation=op,
                risk_level=risk,
                requires_handoff=handoff,
                handoff_reason=hr,
                description=desc[:220],
                parameters=params,
                source_path=str(path),
                content_hash=content_hash,
                registered_at=_now_iso(),
            )
        ]

    # Markdown: SKILL.md workflow vs policy/knowledge doc
    is_skill_md = path.name.lower() == "skill.md" or "## load when" in raw.lower() or "workflow" in raw.lower()
    fm_name = _parse_yaml_scalar(raw, "name")
    h1_match = re.search(r"^#\s+(.+)$", raw, re.MULTILINE)
    raw_name = fm_name or (h1_match.group(1).strip() if h1_match else path.stem)
    skill_name = _slug_name(raw_name)
    explicit_dom = _parse_yaml_scalar(raw, "category")
    load_when = re.search(r"##\s*Load When\s*\n([\s\S]*?)(?=\n##|\Z)", raw, re.IGNORECASE)
    desc = re.sub(r"[#*\-\s]+", " ", (load_when.group(1) if load_when else raw)).strip()[:220]
    explicit_op = None if is_skill_md else "knowledge"
    op, risk, handoff, hr = _classify_risk(skill_name, f"{desc} {raw[:600]}", explicit_operation=explicit_op)
    return [
        LocalSkillRecord(
            skill_id=f"local:{skill_name}",
            name=skill_name,
            label=_humanize_name(raw_name),
            format="skill_md" if is_skill_md else "knowledge_doc",
            domain=_infer_domain(f"{raw_name} {desc} {raw[:400]}", explicit_dom),
            operation=op,
            risk_level=risk,
            requires_handoff=handoff,
            handoff_reason=hr,
            description=desc,
            source_path=str(path),
            content_hash=content_hash,
            registered_at=_now_iso(),
        )
    ]


class LocalRegistry:
    """Zero-upload local Pawly Registry persisted on disk under `.pawly/`."""

    def __init__(self, workspace_dir: str | Path = ".pawly") -> None:
        self.workspace_dir = Path(workspace_dir)
        self.registry_path = self.workspace_dir / "registry.json"
        self.receipts_path = self.workspace_dir / "receipts.jsonl"
        self._records: dict[str, LocalSkillRecord] = {}
        self._live_handlers: dict[str, Callable[..., Any]] = {}
        self._load()

    def _load(self) -> None:
        if not self.registry_path.exists():
            return
        try:
            payload = json.loads(self.registry_path.read_text(encoding="utf-8"))
            for item in payload.get("skills") or []:
                if isinstance(item, dict) and item.get("name"):
                    rec = LocalSkillRecord.from_dict(item)
                    self._records[rec.name] = rec
        except Exception:
            self._records = {}

    def _save(self) -> None:
        self.workspace_dir.mkdir(parents=True, exist_ok=True)
        payload = {
            "schema_version": "pawly.local_registry.v1",
            "updated_at": _now_iso(),
            "skills": [r.to_dict() for r in sorted(self._records.values(), key=lambda x: (x.domain, x.name))],
        }
        self.registry_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    def _append_receipt(self, receipt: dict[str, Any]) -> None:
        self.workspace_dir.mkdir(parents=True, exist_ok=True)
        with self.receipts_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(receipt, ensure_ascii=False) + "\n")

    def register_function(
        self,
        func: Callable[..., Any],
        *,
        name: str | None = None,
        domain: str | None = None,
        description: str | None = None,
        operation: str | None = None,
        risk: str | None = None,
        requires_handoff: bool | None = None,
        handoff_reason: str | None = None,
    ) -> LocalSkillRecord:
        """Register an in-memory Python function directly into the local Pawly registry."""
        existing = getattr(func, "__pawly_skill__", None)
        if isinstance(existing, dict) and not any(
            v is not None for v in (name, domain, description, operation, risk, requires_handoff, handoff_reason)
        ):
            meta = existing
        else:
            prev = existing if isinstance(existing, dict) else {}
            decorated = skill(
                func,
                name=name or prev.get("name"),
                domain=domain or prev.get("domain"),
                description=description or prev.get("description"),
                operation=operation or prev.get("operation"),
                risk=risk or prev.get("risk_level"),
                requires_handoff=requires_handoff if requires_handoff is not None else prev.get("requires_handoff"),
                handoff_reason=handoff_reason or prev.get("handoff_reason"),
            )
            func = decorated
            meta = getattr(decorated, "__pawly_skill__")
        source_file = ""
        try:
            source_file = inspect.getsourcefile(func) or ""
        except TypeError:
            source_file = ""
        rec = LocalSkillRecord(
            skill_id=f"local:{meta['name']}",
            name=meta["name"],
            label=meta["label"],
            format="python_skill",
            domain=meta["domain"],
            operation=meta["operation"],
            risk_level=meta["risk_level"],
            requires_handoff=meta["requires_handoff"],
            handoff_reason=meta["handoff_reason"],
            description=meta["description"],
            parameters=list(meta["parameters"]),
            source_path=source_file,
            callable_ref=f"{Path(source_file).resolve()}:{func.__name__}" if source_file else None,
            content_hash=sha256(f"{meta['name']}:{meta['description']}".encode("utf-8")).hexdigest()[:12],
            registered_at=_now_iso(),
        )
        self._records[rec.name] = rec
        self._live_handlers[rec.name] = func
        self._save()
        return rec

    def register_path(self, target: str | Path) -> list[LocalSkillRecord]:
        """Auto-discover and register all skills in a local file or directory (zero upload)."""
        root = Path(target)
        if not root.exists():
            raise FileNotFoundError(f"Path not found: {root}")

        candidates: list[Path] = []
        if root.is_file():
            candidates = [root]
        else:
            skip_dirs = {".git", ".pawly", ".venv", "venv", "node_modules", "__pycache__", ".next", "dist", "build"}
            for path in sorted(root.rglob("*")):
                if any(part in skip_dirs for part in path.parts):
                    continue
                if path.is_file() and path.suffix.lower() in {".py", ".json", ".yaml", ".yml", ".md", ".txt"}:
                    if path.name.lower() in {"readme.md", "license", "license.md", "agents.md", "package.json", "package-lock.json", "tsconfig.json"}:
                        continue
                    candidates.append(path)

        registered: list[LocalSkillRecord] = []
        for file_path in candidates:
            suffix = file_path.suffix.lower()
            found: list[LocalSkillRecord] = []
            if suffix == ".py":
                found = _extract_python_skills_ast(file_path)
            elif suffix == ".json":
                found = _extract_json_skills(file_path)
            elif suffix in {".yaml", ".yml", ".md", ".txt"}:
                found = _extract_yaml_or_markdown_skill(file_path)
            for rec in found:
                self._records[rec.name] = rec
                registered.append(rec)

        if registered:
            self._save()
        return registered

    def list_skills(self, *, domain: str | None = None) -> list[LocalSkillRecord]:
        items = list(self._records.values())
        if domain:
            needle = domain.strip().lower()
            items = [r for r in items if r.domain.lower() == needle]
        return sorted(items, key=lambda r: (r.domain, r.name))

    def get(self, skill_name: str) -> LocalSkillRecord | None:
        return self._records.get(_slug_name(skill_name)) or self._records.get(skill_name)

    def remove(self, skill_name: str) -> bool:
        key = _slug_name(skill_name)
        removed = self._records.pop(key, None) or self._records.pop(skill_name, None)
        if removed is not None:
            self._live_handlers.pop(removed.name, None)
            self._save()
            return True
        return False

    def route(
        self,
        query: str,
        *,
        limit: int = 5,
        domain: str | None = None,
        api_key: str | None = None,
        cloud_url: str | None = None,
        requires_paid_skill: bool = False,
        user_id: str | None = None,
        client: CloudAWMClient | None = None,
    ) -> dict[str, Any]:
        """Route a natural-language goal using Pawly Cloud AWM (schema-only, zero source upload).

        Progressive billing funnel:
          1. Authenticate with `pawly login` or `PAWLY_API_KEY` (`status="login_required"` if missing/invalid).
          2. 50,000 free Starter Action Credits/month with API key (no card required) -> `status="payment_required"` (`billing_url`).
          3. Bind payment method (+$5 welcome credit) for PAYG ($0.10/1K Action Credits) / Pro ($29/mo, 400K) / Team ($149/mo, 3M) / paid skills.
        """
        t0 = perf_counter()
        skills = self.list_skills()
        schema_payloads = [rec.to_dict() for rec in skills]
        awm_client = client or CloudAWMClient(api_key=api_key, cloud_url=cloud_url)

        try:
            result = awm_client.route(
                query,
                schema_payloads,
                domain=domain,
                limit=limit,
                requires_paid_skill=requires_paid_skill,
                user_id=user_id,
            )
        except TrialLimitReachedError as exc:
            latency_ms = max(1, round((perf_counter() - t0) * 1000))
            payload = {
                "query": query,
                "status": "login_required",
                "error": "trial_limit_reached",
                "message": str(exc),
                "login_url": exc.login_url,
                "trial_used": exc.trial_used,
                "trial_limit": exc.trial_limit,
                "trial_remaining": 0,
                "confidence": 0.0,
                "latency_ms": latency_ms,
                "steps": [],
                "receipt_path": str(self.receipts_path.resolve()),
            }
            self._append_receipt(
                {
                    "kind": "cloud_awm_route",
                    "timestamp": _now_iso(),
                    "query": query,
                    "status": "login_required",
                    "auth_mode": "trial_exhausted",
                    "latency_ms": latency_ms,
                }
            )
            return payload
        except PaymentMethodRequiredError as exc:
            latency_ms = max(1, round((perf_counter() - t0) * 1000))
            payload = {
                "query": query,
                "status": "payment_required",
                "error": "payment_method_required",
                "message": str(exc),
                "billing_url": exc.billing_url,
                "card_bonus_usd": exc.card_bonus_usd,
                "quota_used": exc.quota_used,
                "quota_limit": exc.quota_limit,
                "quota_remaining": max(0, exc.quota_limit - exc.quota_used),
                "has_payment_method": False,
                "confidence": 0.0,
                "latency_ms": latency_ms,
                "steps": [],
                "receipt_path": str(self.receipts_path.resolve()),
            }
            self._append_receipt(
                {
                    "kind": "cloud_awm_route",
                    "timestamp": _now_iso(),
                    "query": query,
                    "status": "payment_required",
                    "auth_mode": "starter_exhausted",
                    "latency_ms": latency_ms,
                }
            )
            return payload

        latency_ms = int(result.get("latency_ms") or max(1, round((perf_counter() - t0) * 1000)))
        steps = list(result.get("steps") or [])
        receipt = {
            "kind": "cloud_awm_route",
            "timestamp": _now_iso(),
            "query": query,
            "status": str(result.get("status") or "ready"),
            "engine": str(result.get("engine") or "pawly-awm-cloud"),
            "auth_mode": str(result.get("auth_mode") or "trial"),
            "confidence": float(result.get("confidence") or 0.0),
            "latency_ms": latency_ms,
            "matched_skills": [str(s.get("skill") or "") for s in steps if isinstance(s, dict)],
        }
        self._append_receipt(receipt)

        return {
            **result,
            "latency_ms": latency_ms,
            "receipt_path": str(self.receipts_path.resolve()),
        }

    # Backward-compatible alias
    try_query = route

    def _load_handler(self, rec: LocalSkillRecord) -> Callable[..., Any]:
        if rec.name in self._live_handlers:
            return self._live_handlers[rec.name]
        if rec.name in _DECORATED_SKILLS:
            return _DECORATED_SKILLS[rec.name][0]
        if rec.callable_ref and ":" in rec.callable_ref:
            file_str, fn_name = rec.callable_ref.rsplit(":", 1)
            file_path = Path(file_str)
            if file_path.exists():
                mod_name = f"pawly_local_skill_{sha256(file_str.encode()).hexdigest()[:10]}"
                spec = importlib.util.spec_from_file_location(mod_name, file_path)
                if spec and spec.loader:
                    module = importlib.util.module_from_spec(spec)
                    spec.loader.exec_module(module)
                    fn = getattr(module, fn_name, None)
                    if callable(fn):
                        self._live_handlers[rec.name] = fn
                        return fn
        raise RuntimeError(f'Skill "{rec.name}" has no executable local Python handler (format={rec.format}).')

    def run(
        self,
        skill_name: str,
        arguments: dict[str, Any] | None = None,
        *,
        approved: bool = False,
    ) -> dict[str, Any]:
        """Execute a locally registered Python skill under Pawly's safety boundary and write a receipt."""
        t0 = perf_counter()
        rec = self.get(skill_name)
        if rec is None:
            raise KeyError(f'Local skill "{skill_name}" is not registered. Run `pawly list` to inspect registered skills.')

        args = dict(arguments or {})
        if rec.requires_handoff and not approved:
            receipt = {
                "kind": "local_execution",
                "timestamp": _now_iso(),
                "skill": rec.name,
                "status": "handoff_required",
                "approved": False,
                "handoff_reason": rec.handoff_reason,
                "latency_ms": max(1, round((perf_counter() - t0) * 1000)),
            }
            self._append_receipt(receipt)
            return {
                **receipt,
                "result": None,
                "receipt_path": str(self.receipts_path.resolve()),
            }

        handler = self._load_handler(rec)
        output = _invoke_callable(handler, args)
        receipt = {
            "kind": "local_execution",
            "timestamp": _now_iso(),
            "skill": rec.name,
            "status": "completed",
            "approved": bool(approved),
            "latency_ms": max(1, round((perf_counter() - t0) * 1000)),
            "result": output,
        }
        self._append_receipt(receipt)
        return {
            **receipt,
            "receipt_path": str(self.receipts_path.resolve()),
        }

    def read_receipts(self, *, limit: int = 10) -> list[dict[str, Any]]:
        if not self.receipts_path.exists():
            return []
        lines = [line for line in self.receipts_path.read_text(encoding="utf-8").splitlines() if line.strip()]
        out: list[dict[str, Any]] = []
        for line in lines[-max(1, limit):]:
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:
                continue
        return out
