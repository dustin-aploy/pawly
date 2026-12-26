"""Pawly Cloud AWM client & 1-click CLI OAuth loopback login (zero source upload).

Cloud Brain, Local Hands:
  - Sends ONLY lightweight skill metadata/schemas (name, description, input schema, risk tag)
    plus the user goal to Pawly Cloud AWM (`https://developer.aploy.ai/api/pawly/cli/route`).
  - Never uploads Python handler source code, internal prompts, or local credentials.
  - Supports 3 free anonymous cloud AWM trial calls per device, then guides `pawly login`
    to issue and persist a free Pawly Cloud API key in `~/.pawly/credentials.json` (0600).
"""

from __future__ import annotations

from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, HTTPServer
import json
import os
from pathlib import Path
import secrets
import threading
import time
from typing import Any, Sequence
from urllib import error as urllib_error
from urllib import parse as urllib_parse
from urllib import request as urllib_request
import uuid
import webbrowser

DEFAULT_CLOUD_URL = "https://developer.aploy.ai"
DEFAULT_CLOUD_API_URL = "https://api.aploy.ai/api"
DEFAULT_LOGIN_URL = f"{DEFAULT_CLOUD_URL}/pawly/cli-auth"
DEFAULT_BILLING_URL = f"{DEFAULT_CLOUD_URL}/billing/payment-methods?from=cli&bonus=5"


class CloudAWMError(RuntimeError):
    """Raised when Pawly Cloud AWM returns an HTTP or network error."""

    def __init__(
        self,
        message: str,
        *,
        status_code: int = 0,
        code: str = "cloud_error",
        login_url: str | None = None,
        billing_url: str | None = None,
    ) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.code = code
        self.login_url = login_url
        self.billing_url = billing_url


class TrialLimitReachedError(CloudAWMError):
    """Raised when the 3 free anonymous Pawly Cloud AWM runs have been used."""

    def __init__(
        self,
        message: str,
        *,
        login_url: str = DEFAULT_LOGIN_URL,
        trial_used: int = 3,
        trial_limit: int = 3,
    ) -> None:
        super().__init__(message, status_code=402, code="trial_limit_reached", login_url=login_url)
        self.trial_used = trial_used
        self.trial_limit = trial_limit


def _parse_int_field(data: dict[str, Any], key: str, default: int) -> int:
    raw = data.get(key)
    if raw is None or isinstance(raw, bool):
        return default
    try:
        return int(raw)
    except (TypeError, ValueError, OverflowError):
        return default


class PaymentMethodRequiredError(CloudAWMError):
    """Raised when the 50,000 free Starter Action Credits/month are used or a paid skill requires a card on file."""

    def __init__(
        self,
        message: str,
        *,
        billing_url: str = DEFAULT_BILLING_URL,
        card_bonus_usd: int = 5,
        quota_used: int = 50_000,
        quota_limit: int = 50_000,
    ) -> None:
        super().__init__(message, status_code=402, code="payment_method_required", billing_url=billing_url)
        self.billing_url = billing_url
        self.card_bonus_usd = card_bonus_usd
        self.quota_used = quota_used
        self.quota_limit = quota_limit


def get_pawly_home() -> Path:
    override = os.environ.get("PAWLY_HOME", "").strip()
    if override:
        return Path(override).expanduser()
    return Path.home() / ".pawly"


def credentials_file_path() -> Path:
    return get_pawly_home() / "credentials.json"


def get_or_create_device_id() -> str:
    home = get_pawly_home()
    dev_file = home / "device_id"
    try:
        if dev_file.exists():
            existing = dev_file.read_text(encoding="utf-8").strip()
            if existing:
                return existing
        home.mkdir(parents=True, exist_ok=True)
        device_id = f"dev_{uuid.uuid4().hex[:20]}"
        dev_file.write_text(device_id + "\n", encoding="utf-8")
        return device_id
    except OSError:
        return f"dev_{uuid.uuid4().hex[:20]}"


def trial_token_file_path() -> Path:
    return get_pawly_home() / "trial_token"


def load_trial_token() -> str | None:
    path = trial_token_file_path()
    try:
        if path.exists():
            val = path.read_text(encoding="utf-8").strip()
            return val or None
    except OSError:
        return None
    return None


def save_trial_token(token: str) -> None:
    path = trial_token_file_path()
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(token.strip() + "\n", encoding="utf-8")
    except OSError:
        pass


def usage_token_file_path() -> Path:
    return get_pawly_home() / "usage_token"


def load_usage_token() -> str | None:
    path = usage_token_file_path()
    try:
        if path.exists():
            val = path.read_text(encoding="utf-8").strip()
            return val or None
    except OSError:
        return None
    return None


def save_usage_token(token: str) -> None:
    path = usage_token_file_path()
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(token.strip() + "\n", encoding="utf-8")
    except OSError:
        pass


def load_credentials() -> dict[str, Any]:
    path = credentials_file_path()
    if not path.exists():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def save_credentials(
    api_key: str,
    *,
    email: str | None = None,
    project: str | None = None,
    cloud_url: str | None = None,
) -> Path:
    path = credentials_file_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {
        "api_key": api_key.strip(),
        "cloud_url": resolve_cloud_url(cloud_url),
        "logged_in_at": datetime.now(timezone.utc).isoformat(),
    }
    if email:
        payload["email"] = email.strip()
    if project:
        payload["project"] = project.strip()
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    try:
        os.chmod(path, 0o600)
    except OSError:
        pass
    return path


def clear_credentials() -> bool:
    path = credentials_file_path()
    if path.exists():
        path.unlink()
        return True
    return False


def resolve_cloud_url(explicit: str | None = None) -> str:
    if explicit and explicit.strip():
        return explicit.strip().rstrip("/")
    env_url = os.environ.get("PAWLY_CLOUD_URL", "").strip()
    if env_url:
        return env_url.rstrip("/")
    saved = load_credentials().get("cloud_url")
    if isinstance(saved, str) and saved.strip():
        return saved.strip().rstrip("/")
    return DEFAULT_CLOUD_URL


def resolve_api_key(explicit: str | None = None) -> tuple[str | None, str]:
    """Return `(api_key, source)` where source is `'argument' | 'env' | 'credentials_file' | 'none'`."""
    if explicit and explicit.strip():
        return explicit.strip(), "argument"
    env_key = os.environ.get("PAWLY_API_KEY", "").strip()
    if env_key:
        return env_key, "env"
    saved = load_credentials().get("api_key")
    if isinstance(saved, str) and saved.strip():
        return saved.strip(), "credentials_file"
    return None, "none"


def mask_api_key(key: str) -> str:
    clean = key.strip()
    if len(clean) <= 12:
        return "***"
    return f"{clean[:11]}...{clean[-4:]}"


class CloudAWMClient:
    """Thin HTTP client connecting local Open Pawly specs to Pawly Cloud AWM."""

    def __init__(
        self,
        *,
        api_key: str | None = None,
        cloud_url: str | None = None,
        timeout: float = 20.0,
    ) -> None:
        resolved_key, _ = resolve_api_key(api_key)
        self.api_key = resolved_key
        self.cloud_url = resolve_cloud_url(cloud_url)
        self.timeout = timeout

    def route(
        self,
        query: str,
        skills: list[dict[str, Any]],
        *,
        domain: str | None = None,
        limit: int = 5,
        requires_paid_skill: bool = False,
        user_id: str | None = None,
    ) -> dict[str, Any]:
        """Send ONLY lightweight skill metadata schemas + user goal to Pawly Cloud AWM."""
        schema_only_skills = [
            {
                "name": str(s.get("name") or ""),
                "label": str(s.get("label") or s.get("name") or ""),
                "format": str(s.get("format") or "python_skill"),
                "domain": str(s.get("domain") or "Developer"),
                "operation": str(s.get("operation") or "read"),
                "risk_level": str(s.get("risk_level") or "low"),
                "requires_handoff": bool(s.get("requires_handoff", False)),
                "handoff_reason": s.get("handoff_reason"),
                "description": str(s.get("description") or ""),
                "source_path": str(s.get("source_path") or ""),
                "parameters": s.get("parameters") or [],
            }
            for s in skills
            if isinstance(s, dict) and s.get("name")
        ]

        payload: dict[str, Any] = {
            "query": query,
            "domain": domain,
            "limit": limit,
            "device_id": get_or_create_device_id(),
            "skills": schema_only_skills,
            "requires_paid_skill": bool(requires_paid_skill),
        }
        if user_id and str(user_id).strip():
            payload["user_id"] = str(user_id).strip()

        headers = {
            "Content-Type": "application/json",
            "Accept": "application/json",
            "User-Agent": "pawly-sdk/0.8.6",
        }
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
            headers["X-Pawly-Key"] = self.api_key
            existing_usage_token = load_usage_token()
            if existing_usage_token:
                headers["X-Pawly-Usage-Token"] = existing_usage_token
        else:
            existing_trial_token = load_trial_token()
            if existing_trial_token:
                headers["X-Pawly-Trial-Token"] = existing_trial_token

        url = f"{self.cloud_url}/api/pawly/cli/route"
        req = urllib_request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers=headers,
            method="POST",
        )
        try:
            with urllib_request.urlopen(req, timeout=self.timeout) as resp:
                raw = resp.read().decode("utf-8")
                parsed = json.loads(raw)
                if isinstance(parsed, dict):
                    if not self.api_key and isinstance(parsed.get("trial_token"), str):
                        save_trial_token(parsed["trial_token"])
                    if self.api_key and isinstance(parsed.get("usage_token"), str):
                        save_usage_token(parsed["usage_token"])
                return parsed
        except urllib_error.HTTPError as exc:
            body_text = exc.read().decode("utf-8", errors="ignore")
            try:
                err_data = json.loads(body_text) if body_text else {}
            except json.JSONDecodeError:
                err_data = {}
            if not isinstance(err_data, dict):
                err_data = {}
            err_code = str(err_data.get("error") or f"http_{exc.code}")
            err_msg = str(err_data.get("message") or body_text or f"HTTP {exc.code}")
            login_url = str(err_data.get("login_url") or f"{self.cloud_url}/pawly/cli-auth")
            billing_url = str(err_data.get("billing_url") or f"{self.cloud_url}/billing/payment-methods?from=cli&bonus=5")
            if err_code == "payment_method_required":
                raise PaymentMethodRequiredError(
                    err_msg,
                    billing_url=billing_url,
                    card_bonus_usd=_parse_int_field(err_data, "card_bonus_usd", 5),
                    quota_used=_parse_int_field(err_data, "quota_used", 50_000),
                    quota_limit=_parse_int_field(err_data, "quota_limit", 50_000),
                ) from exc
            if exc.code == 402 or err_code == "trial_limit_reached":
                raise TrialLimitReachedError(
                    err_msg,
                    login_url=login_url,
                    trial_used=_parse_int_field(err_data, "trial_used", 3),
                    trial_limit=_parse_int_field(err_data, "trial_limit", 3),
                ) from exc
            raise CloudAWMError(err_msg, status_code=exc.code, code=err_code, login_url=login_url, billing_url=billing_url) from exc
        except urllib_error.URLError as exc:
            raise CloudAWMError(
                f"Could not reach Pawly Cloud AWM at {url}: {exc.reason}",
                status_code=0,
                code="network_error",
            ) from exc

    def get_status(self, *, timeout: float = 2.5) -> dict[str, Any] | None:
        """Fetch Pawly Cloud version and authenticated user level/quota (best-effort, never raises)."""
        url = f"{self.cloud_url}/api/pawly/cli/status"
        headers: dict[str, str] = {
            "Accept": "application/json",
            "User-Agent": "pawly-sdk/0.8.6",
        }
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
            headers["X-Pawly-Key"] = self.api_key
        req = urllib_request.Request(url, headers=headers, method="GET")
        try:
            with urllib_request.urlopen(req, timeout=timeout) as resp:
                if not (200 <= resp.status < 300):
                    return None
                raw = resp.read().decode("utf-8", errors="replace")
                parsed = json.loads(raw) if raw.strip() else {}
                return parsed if isinstance(parsed, dict) else None
        except Exception:
            return None

    def manage_memory(
        self,
        *,
        action: str,
        user_id: str,
        key: str = "",
        value: Any = "",
        category: str = "preference",
        memory_id: str = "",
    ) -> dict[str, Any]:
        """Manage persistent per-user routing memories in Pawly Cloud (API-key authenticated)."""
        if not self.api_key:
            raise CloudAWMError(
                "Persistent per-user memory requires a Pawly API key. Run `pawly login` first.",
                status_code=401,
                code="api_key_required",
                login_url=f"{self.cloud_url}/pawly/cli-auth",
            )
        url = f"{self.cloud_url}/api/pawly/cli/memory"
        payload = {
            "action": action,
            "user_id": user_id,
            "key": key,
            "value": value,
            "category": category,
            "memory_id": memory_id,
        }
        headers = {
            "Content-Type": "application/json",
            "Accept": "application/json",
            "User-Agent": "pawly-sdk/0.8.6",
            "Authorization": f"Bearer {self.api_key}",
            "X-Pawly-Key": self.api_key,
        }
        req = urllib_request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers=headers,
            method="POST",
        )
        try:
            with urllib_request.urlopen(req, timeout=self.timeout) as resp:
                raw = resp.read().decode("utf-8")
                return json.loads(raw) if raw.strip() else {"ok": True}
        except urllib_error.HTTPError as exc:
            body_text = exc.read().decode("utf-8", errors="ignore")
            try:
                err_data = json.loads(body_text) if body_text else {}
            except json.JSONDecodeError:
                err_data = {}
            if not isinstance(err_data, dict):
                err_data = {}
            raise CloudAWMError(
                str(err_data.get("message") or err_data.get("detail") or body_text or f"HTTP {exc.code}"),
                status_code=exc.code,
                code=str(err_data.get("error") or f"http_{exc.code}"),
                login_url=str(err_data.get("login_url") or f"{self.cloud_url}/pawly/cli-auth"),
            ) from exc
        except urllib_error.URLError as exc:
            raise CloudAWMError(
                f"Could not reach Pawly Cloud at {url}: {exc.reason}",
                status_code=0,
                code="network_error",
            ) from exc

    def awm_decide(
        self,
        *,
        goal: str,
        skills: list[dict[str, Any]],
        models: list[str] | None = None,
        has_kb: bool = False,
        has_nested_write_schema: bool = False,
        has_dual_actor: bool = False,
        turn_index: int = 0,
        current_tier_rank: int = 0,
        write_error_count: int = 0,
        guard_blocks: int = 0,
        user_id: str | None = None,
        api_url: str | None = None,
        timeout: float = 2.0,
    ) -> dict[str, Any] | None:
        """Call Pawly Cloud hosted AWM decision endpoint (schema-only, fail-open).

        Returns tier recommendation, ranked candidate skills, and safety guard signals.
        Returns None cleanly on any timeout/auth error so local BYOM execution never stalls.
        """
        if not self.api_key:
            return None
        url = f"{self._resolve_api_base(api_url)}/v1/awm:decide"
        payload: dict[str, Any] = {
            "goal": str(goal or "")[:1200],
            "skills": skills[:80],
            "models": list(models or [])[:12],
            "has_kb": bool(has_kb),
            "has_nested_write_schema": bool(has_nested_write_schema),
            "has_dual_actor": bool(has_dual_actor),
            "turn_index": int(turn_index),
            "current_tier_rank": int(current_tier_rank),
            "write_error_count": int(write_error_count),
            "guard_blocks": int(guard_blocks),
        }
        if user_id and str(user_id).strip():
            payload["user_id"] = str(user_id).strip()[:128]
        req = urllib_request.Request(
            url,
            data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "Accept": "application/json",
                "Authorization": f"Bearer {self.api_key}",
                "X-Pawly-Key": self.api_key,
                "User-Agent": "pawly-sdk/0.8.6",
            },
            method="POST",
        )
        try:
            with urllib_request.urlopen(req, timeout=timeout) as resp:
                parsed = json.loads(resp.read().decode("utf-8", errors="replace"))
                return parsed if isinstance(parsed, dict) else None
        except Exception:
            return None

    def ingest_action_receipt(
        self,
        *,
        action_name: str,
        outcome: str = "allowed",
        event_type: str = "runner_execution",
        user_id: str | None = None,
        session_id: str = "default",
        metadata: dict[str, Any] | None = None,
        api_url: str | None = None,
        timeout: float = 1.5,
    ) -> bool:
        """Best-effort metadata-only action receipt sync to Pawly Cloud Dashboard."""
        if not self.api_key:
            return False
        url = f"{self._resolve_api_base(api_url)}/v1/actions:ingest"
        payload = {
            "event_type": event_type,
            "outcome": outcome,
            "action": {"name": action_name},
            "user_id": str(user_id or ""),
            "session_id": str(session_id or "default"),
            "metadata": dict(metadata or {}),
        }
        req = urllib_request.Request(
            url,
            data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.api_key}",
                "X-Pawly-Key": self.api_key,
                "User-Agent": "pawly-sdk/0.8.6",
            },
            method="POST",
        )
        try:
            with urllib_request.urlopen(req, timeout=timeout) as resp:
                return 200 <= resp.status < 300
        except Exception:
            return False

    # ------------------------------------------------------------------
    # Unified Cloud Leaderboard Session RPCs (`/v1/engine/sessions/*`)
    # ------------------------------------------------------------------

    def _resolve_api_base(self, api_url: str | None = None) -> str:
        raw = (api_url or "").strip() or os.environ.get("PAWLY_API_URL", "").strip() or DEFAULT_CLOUD_API_URL
        base = raw.rstrip("/")
        if base.endswith("/v1"):
            base = base[:-3].rstrip("/")
        return base

    def _engine_post(
        self,
        path: str,
        payload: dict[str, Any],
        *,
        api_url: str | None = None,
        timeout: float | None = None,
    ) -> dict[str, Any]:
        if not self.api_key:
            raise CloudAWMError(
                "Pawly Cloud API key required. Run `pawly login` or set PAWLY_API_KEY.",
                status_code=401,
                code="api_key_required",
                login_url=f"{self.cloud_url}/pawly/cli-auth",
            )
        url = f"{self._resolve_api_base(api_url)}{path}"
        req = urllib_request.Request(
            url,
            data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "Accept": "application/json",
                "Authorization": f"Bearer {self.api_key}",
                "X-Pawly-Key": self.api_key,
                "User-Agent": "pawly-sdk/0.8.6",
            },
            method="POST",
        )
        try:
            with urllib_request.urlopen(req, timeout=timeout or self.timeout) as resp:
                raw = resp.read().decode("utf-8", errors="replace")
                return json.loads(raw) if raw.strip() else {}
        except urllib_error.HTTPError as exc:
            body_text = exc.read().decode("utf-8", errors="ignore")
            try:
                err_data = json.loads(body_text) if body_text else {}
            except json.JSONDecodeError:
                err_data = {}
            if not isinstance(err_data, dict):
                err_data = {}
            err_code = str(err_data.get("error") or f"http_{exc.code}")
            err_msg = str(err_data.get("detail") or err_data.get("message") or body_text or f"HTTP {exc.code}")
            login_url = str(err_data.get("login_url") or f"{self.cloud_url}/pawly/cli-auth")
            billing_url_raw = err_data.get("billing_url")
            default_billing_url = f"{self.cloud_url}/billing/payment-methods?from=cli&bonus=5"
            if err_code == "payment_method_required" or exc.code == 402:
                raise PaymentMethodRequiredError(
                    err_msg,
                    billing_url=str(billing_url_raw or default_billing_url),
                    card_bonus_usd=_parse_int_field(err_data, "card_bonus_usd", 5),
                    quota_used=_parse_int_field(err_data, "quota_used", 50_000),
                    quota_limit=_parse_int_field(err_data, "quota_limit", 50_000),
                ) from exc
            raise CloudAWMError(
                err_msg,
                status_code=exc.code,
                code=err_code,
                login_url=login_url,
                billing_url=str(billing_url_raw) if billing_url_raw else None,
            ) from exc
        except urllib_error.URLError as exc:
            raise CloudAWMError(
                f"Could not reach Pawly Cloud at {url}: {exc.reason}",
                status_code=0,
                code="network_error",
            ) from exc

    def create_session(
        self,
        *,
        tools: list[dict[str, Any]],
        knowledge_docs: list[dict[str, str]] | None = None,
        models: list[str] | None = None,
        router_profile: str = "auto",
        user_id: str = "",
        session_id: str | None = None,
        pawprint_boundaries: dict[str, list[str]] | None = None,
        user_tool_names: Sequence[str] | None = None,
        discoverable_tool_names: Sequence[str] | None = None,
        api_url: str | None = None,
    ) -> dict[str, Any]:
        body: dict[str, Any] = {
            "session_id": session_id,
            "tools": tools,
            "knowledge_docs": list(knowledge_docs or []),
            "models": list(models or []),
            "router_profile": router_profile,
            "user_id": user_id,
            "pawprint_boundaries": dict(pawprint_boundaries or {}),
        }
        if user_tool_names:
            body["user_tool_names"] = [str(x) for x in user_tool_names if str(x).strip()]
        if discoverable_tool_names:
            body["discoverable_tool_names"] = [str(x) for x in discoverable_tool_names if str(x).strip()]
        return self._engine_post(
            "/v1/engine/sessions",
            body,
            api_url=api_url,
        )

    def prepare_turn(
        self,
        session_id: str,
        *,
        messages: list[dict[str, Any]],
        is_retry: bool = False,
        api_url: str | None = None,
    ) -> dict[str, Any]:
        return self._engine_post(
            f"/v1/engine/sessions/{urllib_parse.quote(session_id, safe='')}/prepare",
            {"messages": messages, "is_retry": bool(is_retry)},
            api_url=api_url,
        )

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
        return self._engine_post(
            f"/v1/engine/sessions/{urllib_parse.quote(session_id, safe='')}/review",
            {
                "content": content,
                "tool_calls": list(tool_calls or []),
                "usage": dict(usage or {}),
                "enforce_approval": bool(enforce_approval),
            },
            api_url=api_url,
        )

    def observe_tools(
        self,
        session_id: str,
        *,
        tool_messages: list[dict[str, Any]],
        api_url: str | None = None,
    ) -> dict[str, Any]:
        return self._engine_post(
            f"/v1/engine/sessions/{urllib_parse.quote(session_id, safe='')}/observe",
            {"tool_messages": tool_messages},
            api_url=api_url,
        )

    def approve_action(
        self,
        session_id: str,
        *,
        approval_id: str,
        approved: bool = True,
        arguments: dict[str, Any] | None = None,
        api_url: str | None = None,
    ) -> dict[str, Any]:
        return self._engine_post(
            f"/v1/engine/sessions/{urllib_parse.quote(session_id, safe='')}/approve",
            {"approval_id": approval_id, "approved": bool(approved), "arguments": arguments},
            api_url=api_url,
        )

    def search_kb(
        self,
        session_id: str,
        *,
        query: str,
        max_new_docs: int = 8,
        api_url: str | None = None,
    ) -> dict[str, Any]:
        return self._engine_post(
            f"/v1/engine/sessions/{urllib_parse.quote(session_id, safe='')}/kb/search",
            {"query": query, "max_new_docs": int(max_new_docs)},
            api_url=api_url,
        )

    def grep_kb(
        self,
        session_id: str,
        *,
        pattern: str,
        max_matches: int = 8,
        api_url: str | None = None,
    ) -> dict[str, Any]:
        return self._engine_post(
            f"/v1/engine/sessions/{urllib_parse.quote(session_id, safe='')}/kb/grep",
            {"pattern": pattern, "max_matches": int(max_matches)},
            api_url=api_url,
        )

    def record_session_feedback(
        self,
        session_id: str,
        *,
        success: bool,
        csat: float | None = None,
        tier_rank: int | None = None,
        output_tokens: int | None = None,
        domain: str = "",
        regime: str = "",
        friction_flag: str = "",
        weight: float = 1.0,
        api_url: str | None = None,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "success": bool(success),
            "weight": float(weight),
        }
        if csat is not None:
            payload["csat"] = float(csat)
        if tier_rank is not None:
            payload["tier_rank"] = int(tier_rank)
        if output_tokens is not None:
            payload["output_tokens"] = int(output_tokens)
        if domain:
            payload["domain"] = str(domain)
        if regime:
            payload["regime"] = str(regime)
        if friction_flag:
            payload["friction_flag"] = str(friction_flag)
        return self._engine_post(
            f"/v1/engine/sessions/{urllib_parse.quote(session_id, safe='')}/feedback",
            payload,
            api_url=api_url,
        )


CloudEngineClient = CloudAWMClient


_CALLBACK_HTML = """<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <title>Pawly CLI Authorized</title>
  <style>
    body { margin:0; font-family: system-ui, -apple-system, sans-serif; background:#030912; color:#fff;
           display:flex; align-items:center; justify-content:center; min-height:100vh; }
    .card { max-width:440px; padding:32px; border-radius:20px; border:1px solid rgba(163,230,53,.35);
            background:rgba(15,23,42,.92); text-align:center; box-shadow:0 24px 60px rgba(0,0,0,.6); }
    .badge { display:inline-block; padding:4px 12px; border-radius:999px; background:rgba(163,230,53,.15);
             color:#bef264; font-size:12px; font-weight:700; }
    h1 { font-size:22px; margin:16px 0 8px; }
    p { font-size:14px; color:#cbd5e1; line-height:1.5; margin:0; }
  </style>
</head>
<body>
  <div class="card">
    <div class="badge">Pawly CLI</div>
    <h1>Authorized &amp; Connected</h1>
    <p>Your free Pawly Cloud API key has been saved locally to <code>~/.pawly/credentials.json</code>.<br/>You can close this tab and return to your terminal.</p>
  </div>
</body>
</html>
"""


def run_browser_login(
    *,
    cloud_url: str | None = None,
    timeout: float = 600.0,
    open_browser: bool = True,
    on_url_ready: Any = None,
) -> dict[str, Any]:
    """Run 1-click browser loopback OAuth flow and save the issued API key locally."""
    base_url = resolve_cloud_url(cloud_url)
    state = secrets.token_urlsafe(24)
    result_box: dict[str, Any] = {}
    done_event = threading.Event()

    class _CallbackHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

        def _send_cors_headers(self) -> None:
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Access-Control-Allow-Methods", "GET, OPTIONS")
            self.send_header("Access-Control-Allow-Headers", "Accept, Content-Type")
            self.send_header("Access-Control-Allow-Private-Network", "true")

        def do_OPTIONS(self) -> None:  # noqa: N802
            self.send_response(204)
            self._send_cors_headers()
            self.send_header("Content-Length", "0")
            self.send_header("Connection", "close")
            self.end_headers()

        def do_GET(self) -> None:
            parsed = urllib_parse.urlparse(self.path)
            if parsed.path != "/callback":
                self.send_response(404)
                self.send_header("Content-Length", "0")
                self.send_header("Connection", "close")
                self.end_headers()
                return
            qs = urllib_parse.parse_qs(parsed.query)
            got_state = (qs.get("state") or [""])[0]
            api_key = (qs.get("api_key") or [""])[0].strip()
            email = (qs.get("email") or [""])[0].strip() or None
            project = (qs.get("project") or [""])[0].strip() or None

            if got_state != state or not api_key:
                body = b"Invalid state or missing api_key."
                self.send_response(400)
                self.send_header("Content-Type", "text/plain; charset=utf-8")
                self._send_cors_headers()
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Connection", "close")
                self.end_headers()
                self.wfile.write(body)
                self.wfile.flush()
                return

            cred_path = save_credentials(api_key, email=email, project=project, cloud_url=base_url)
            result_box.update(
                {
                    "status": "authenticated",
                    "api_key_masked": mask_api_key(api_key),
                    "email": email,
                    "project": project,
                    "cloud_url": base_url,
                    "credentials_path": str(cred_path),
                }
            )
            wants_json = qs.get("format") == ["json"] or "application/json" in (
                self.headers.get("Accept") or ""
            ).lower()
            if wants_json:
                content_type = "application/json; charset=utf-8"
                body = json.dumps(result_box).encode("utf-8")
            else:
                content_type = "text/html; charset=utf-8"
                body = _CALLBACK_HTML.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", content_type)
            self._send_cors_headers()
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(body)
            self.wfile.flush()
            done_event.set()

    server = HTTPServer(("127.0.0.1", 0), _CallbackHandler)
    port = server.server_address[1]
    callback_url = f"http://127.0.0.1:{port}/callback"
    auth_url = f"{base_url}/pawly/cli-auth?{urllib_parse.urlencode({'callback': callback_url, 'state': state})}"

    server_thread = threading.Thread(target=server.serve_forever, daemon=True)
    server_thread.start()

    try:
        if callable(on_url_ready):
            on_url_ready(auth_url)
        if open_browser:
            webbrowser.open(auth_url, new=2)
        completed = done_event.wait(timeout=timeout)
        if not completed:
            raise TimeoutError(
                f"Timed out waiting for browser authorization. Open {auth_url} or run `pawly login --api-key <key>`."
            )
        time.sleep(0.35)
        return result_box
    finally:
        server.shutdown()
        server.server_close()
