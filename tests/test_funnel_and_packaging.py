"""Standalone zero-dependency tests for Pawly packaging, cloud client hardening, and SDK parity."""

from __future__ import annotations

from http.server import BaseHTTPRequestHandler, HTTPServer
import json
from pathlib import Path
import threading
from typing import Any

import pytest

import pawly
from pawly.app import PawlyApp, _load_pawprint_boundaries
from pawly.cli import main as cli_main
from pawly.cloud_client import (
    DEFAULT_BILLING_URL,
    DEFAULT_CLOUD_API_URL,
    DEFAULT_CLOUD_URL,
    DEFAULT_LOGIN_URL,
    CloudAWMClient,
    CloudAWMError,
    PaymentMethodRequiredError,
    _parse_int_field,
)
from pawly.local_registry import LocalRegistry

REPO_ROOT = Path(__file__).resolve().parents[1]

def _start_local_http_server(
    responder: Any,
) -> tuple[HTTPServer, str, list[dict[str, Any]]]:
    recorded: list[dict[str, Any]] = []

    class _Handler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:  # noqa: N802
            length = int(self.headers.get("Content-Length") or 0)
            raw_body = self.rfile.read(length).decode("utf-8", errors="replace") if length else ""
            recorded.append({"method": "POST", "path": self.path, "body": raw_body})
            status, payload = responder(self.path, raw_body)
            encoded = payload if isinstance(payload, bytes) else json.dumps(payload).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(encoded)))
            self.end_headers()
            self.wfile.write(encoded)

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            del format, args

    server = HTTPServer(("127.0.0.1", 0), _Handler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, f"http://127.0.0.1:{port}", recorded


def test_cloud_client_constants_and_starter_50000_defaults() -> None:
    assert DEFAULT_CLOUD_URL == "https://developer.aploy.ai"
    assert DEFAULT_CLOUD_API_URL == "https://api.aploy.ai/api"
    assert DEFAULT_LOGIN_URL == "https://developer.aploy.ai/pawly/cli-auth"
    assert DEFAULT_BILLING_URL == "https://developer.aploy.ai/billing/payment-methods?from=cli&bonus=5"

    err = PaymentMethodRequiredError("Starter monthly quota reached.")
    assert isinstance(err, CloudAWMError)
    assert err.status_code == 402
    assert err.code == "payment_method_required"
    assert err.quota_used == 50_000
    assert err.quota_limit == 50_000
    assert err.card_bonus_usd == 5
    assert err.billing_url == DEFAULT_BILLING_URL


def test_cloud_client_awm_decide_strips_trailing_v1_and_engine_post_402_handling(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("PAWLY_HOME", str(tmp_path / ".pawly_home"))

    def responder(path: str, raw_body: str) -> tuple[int, dict[str, Any]]:
        if path == "/api/v1/awm:decide":
            return 200, {"ok": True, "recommended_model": "openai/gpt-6-luna", "quota": {"limit": 500}}
        if path == "/api/v1/engine/sessions":
            data = json.loads(raw_body)
            if data.get("user_id") == "zero_used":
                return 402, {
                    "error": "payment_method_required",
                    "detail": "Paid skill requires a payment method.",
                    "billing_url": DEFAULT_BILLING_URL,
                    "card_bonus_usd": 0,
                    "quota_used": 0,
                    "quota_limit": 500,
                }
            return 402, {
                "error": "payment_method_required",
                "detail": "500 free Starter Task Runs/month used.",
                "billing_url": DEFAULT_BILLING_URL,
                "card_bonus_usd": 5,
                "quota_used": 500,
                "quota_limit": 500,
            }
        if path == "/api/pawly/cli/route":
            data = json.loads(raw_body)
            if data.get("query") == "zero_case":
                return 402, {
                    "error": "payment_method_required",
                    "message": "Card required for paid skill.",
                    "card_bonus_usd": 0,
                    "quota_used": 0,
                    "quota_limit": 500,
                }
            return 402, {"error": "payment_method_required", "message": "Starter quota reached."}
        return 404, {"error": "not_found", "detail": f"unexpected path {path}"}

    server, base_url, recorded = _start_local_http_server(responder)
    try:
        client = CloudAWMClient(api_key="pawly_test_key_123456", cloud_url=base_url, timeout=5.0)

        # Bug #1 regression: trailing /v1 must NOT become /api/v1/v1/awm:decide
        decided = client.awm_decide(
            goal="Check order status",
            skills=[{"name": "get_order", "description": "Read order"}],
            api_url=f"{base_url}/api/v1",
            timeout=5.0,
        )
        assert decided is not None
        assert decided["ok"] is True
        assert recorded[-1]["path"] == "/api/v1/awm:decide"

        # Bug #3 regression: _engine_post 402 raises PaymentMethodRequiredError (subclass of CloudAWMError)
        with pytest.raises(PaymentMethodRequiredError) as exc_500:
            client.create_session(tools=[], user_id="quota_full", api_url=f"{base_url}/api/v1")
        assert exc_500.value.status_code == 402
        assert exc_500.value.code == "payment_method_required"
        assert exc_500.value.quota_used == 500
        assert exc_500.value.quota_limit == 500
        assert exc_500.value.card_bonus_usd == 5
        assert exc_500.value.billing_url == DEFAULT_BILLING_URL

        # Bug #2 regression: explicit 0 values are preserved (not clobbered with defaults)
        with pytest.raises(PaymentMethodRequiredError) as exc_zero:
            client.create_session(tools=[], user_id="zero_used", api_url=f"{base_url}/api/v1")
        assert exc_zero.value.quota_used == 0
        assert exc_zero.value.quota_limit == 500
        assert exc_zero.value.card_bonus_usd == 0

        with pytest.raises(PaymentMethodRequiredError) as route_zero:
            client.route("zero_case", [])
        assert route_zero.value.quota_used == 0
        assert route_zero.value.quota_limit == 500
        assert route_zero.value.card_bonus_usd == 0

        with pytest.raises(PaymentMethodRequiredError) as route_default:
            client.route("default_case", [])
        assert route_default.value.quota_used == 50_000
        assert route_default.value.quota_limit == 50_000
        assert route_default.value.card_bonus_usd == 5
        assert route_default.value.billing_url == f"{base_url}/billing/payment-methods?from=cli&bonus=5"
    finally:
        server.shutdown()
        server.server_close()


def test_lazy_legacy_getattr_and_scoring_policy_error_identity() -> None:
    from pawly import ScoringPolicyUnavailableError

    assert issubclass(ScoringPolicyUnavailableError, RuntimeError)
    assert pawly.ScoringPolicyUnavailableError is ScoringPolicyUnavailableError
    assert hasattr(pawly, "definitely_nonexistent_symbol_xyz") is False

    pkg_dir = Path(pawly.__file__).resolve().parent
    if (pkg_dir / "contracts.py").is_file():
        assert hasattr(pawly, "Action") is True
        import pawly.policy.base as policy_base

        assert pawly.ScoringPolicyUnavailableError is policy_base.ScoringPolicyUnavailableError
    else:
        assert hasattr(pawly, "Action") is False
        with pytest.raises(AttributeError):
            getattr(pawly, "Action")


def test_load_pawprint_boundaries_yaml_and_json_hardening(tmp_path: Path) -> None:
    minimal = tmp_path / "minimal.pawprint.yaml"
    minimal.write_text(
        "allow:\n  - read_order\nreview:\n  - issue_refund\nblock:\n  - drop_table\n",
        encoding="utf-8",
    )
    boundaries = _load_pawprint_boundaries(minimal)
    assert boundaries["allow"] == ["read_order"]
    assert boundaries["review"] == ["issue_refund"]
    assert boundaries["block"] == ["drop_table"]

    # D1(a): indented sibling key MUST reset active bucket (zero bleed into allow)
    nested_sibling = tmp_path / "nested_sibling.yaml"
    nested_sibling.write_text(
        "actions:\n"
        "  allow:\n"
        "    - read_order\n"
        "  metadata:\n"
        "    - not_an_action\n"
        "  review: [issue_refund, cancel_order]\n"
        "    - stray_after_inline\n"
        "  block: scalar_not_list\n"
        "    - stray_after_scalar\n",
        encoding="utf-8",
    )
    nested = _load_pawprint_boundaries(nested_sibling)
    assert nested == {
        "allow": ["read_order"],
        "review": ["issue_refund", "cancel_order"],
        "block": [],
        "smart": [],
    }

    # D1(b): non-dict JSON raises ValueError (never AttributeError), scalar str never explodes to chars
    list_json = tmp_path / "list.json"
    list_json.write_text('["not", "a", "dict"]', encoding="utf-8")
    with pytest.raises(ValueError, match="mapping"):
        _load_pawprint_boundaries(list_json)

    scalar_json = tmp_path / "scalar.json"
    scalar_json.write_text(
        json.dumps({"actions": {"allow": "read_order", "review": ["issue_refund", 123, ""]}}),
        encoding="utf-8",
    )
    scalar_parsed = _load_pawprint_boundaries(scalar_json)
    assert scalar_parsed == {"allow": [], "review": ["issue_refund"], "block": [], "smart": []}

    with pytest.raises(FileNotFoundError):
        _load_pawprint_boundaries(tmp_path / "does_not_exist.pawprint.yaml")


def test_cloud_client_hardening_and_local_registry_quota_remaining(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("PAWLY_HOME", str(tmp_path / ".pawly_home"))

    # D2(b): _parse_int_field handles float inf / -inf / nan cleanly without OverflowError
    assert _parse_int_field({"quota_used": float("inf")}, "quota_used", 500) == 500
    assert _parse_int_field({"quota_used": float("-inf")}, "quota_used", 500) == 500
    assert _parse_int_field({"quota_used": float("nan")}, "quota_used", 500) == 500
    assert _parse_int_field({"quota_used": 0}, "quota_used", 500) == 0

    # D2(c): whitespace-only api_url / PAWLY_API_URL fall back cleanly to DEFAULT_CLOUD_API_URL
    monkeypatch.setenv("PAWLY_API_URL", "   ")
    ws_client = CloudAWMClient(api_key="pawly_test_key_123456")
    assert ws_client._resolve_api_base(None) == DEFAULT_CLOUD_API_URL
    assert ws_client._resolve_api_base("   ") == DEFAULT_CLOUD_API_URL
    app_ws = PawlyApp(workspace=tmp_path / "ws_url", api_url="   ")
    assert app_ws.api_url == DEFAULT_CLOUD_API_URL

    def responder(path: str, raw_body: str) -> tuple[int, Any]:
        if path == "/api/v1/engine/sessions":
            return 402, b'{"error":"payment_method_required","quota_used":1e999,"quota_limit":500,"card_bonus_usd":5}'
        if path == "/api/pawly/cli/route":
            data = json.loads(raw_body)
            if data.get("query") == "inf_case":
                return 402, b'{"error":"payment_method_required","quota_used":1e999,"quota_limit":500,"card_bonus_usd":5}'
            if data.get("query") == "paid_skill_zero_used":
                return 402, {
                    "error": "payment_method_required",
                    "message": "Card required for paid skill.",
                    "card_bonus_usd": 5,
                    "quota_used": 0,
                    "quota_limit": 500,
                }
            return 402, {
                "error": "payment_method_required",
                "message": "Starter quota reached.",
                "card_bonus_usd": 5,
                "quota_used": 500,
                "quota_limit": 500,
            }
        if path == "/api/pawly/cli/memory":
            data = json.loads(raw_body)
            uid = data.get("user_id")
            if uid == "list_err":
                return 402, ["oops"]
            if uid == "str_err":
                return 500, "just a string"
            if uid == "null_err":
                return 400, None
            return 200, {"ok": True}
        return 404, {"error": "not_found"}

    server, base_url, _ = _start_local_http_server(responder)
    try:
        client = CloudAWMClient(api_key="pawly_test_key_123456", cloud_url=base_url, timeout=5.0)

        # D2(b): HTTP 402 with JSON 1e999 falls back cleanly to defaults (no OverflowError)
        with pytest.raises(PaymentMethodRequiredError) as eng_inf:
            client.create_session(tools=[], api_url=f"{base_url}/api/v1")
        assert eng_inf.value.quota_used == 50_000
        assert eng_inf.value.quota_limit == 500

        with pytest.raises(PaymentMethodRequiredError) as route_inf:
            client.route("inf_case", [])
        assert route_inf.value.quota_used == 50_000
        assert route_inf.value.quota_limit == 500

        # D2(a): manage_memory() non-dict JSON HTTP errors raise CloudAWMError cleanly (no AttributeError)
        for uid, expected_status in (("list_err", 402), ("str_err", 500), ("null_err", 400)):
            with pytest.raises(CloudAWMError) as mem_exc:
                client.manage_memory(action="list", user_id=uid)
            assert mem_exc.value.status_code == expected_status

        # N1: LocalRegistry.route() computes quota_remaining = max(0, quota_limit - quota_used)
        reg = LocalRegistry(tmp_path / "ws_reg")
        zero_payload = reg.route("paid_skill_zero_used", client=client)
        assert zero_payload["status"] == "payment_required"
        assert zero_payload["quota_used"] == 0
        assert zero_payload["quota_limit"] == 500
        assert zero_payload["quota_remaining"] == 500

        full_payload = reg.route("full_case", client=client)
        assert full_payload["status"] == "payment_required"
        assert full_payload["quota_used"] == 500
        assert full_payload["quota_limit"] == 500
        assert full_payload["quota_remaining"] == 0
    finally:
        server.shutdown()
        server.server_close()


def test_cli_doctor_and_validate_strict_mode(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("PAWLY_HOME", str(tmp_path / ".pawly_home"))

    # Clean skill (verb_noun name + typed param + clear description -> 0 errors, 0 warnings)
    clean_ws = tmp_path / "ws_clean"
    clean_py = tmp_path / "clean_skill.py"
    clean_py.write_text(
        'import pawly\n\n'
        '@pawly.skill(description="Read warehouse stock level for a product SKU.")\n'
        'def check_stock(sku: str) -> dict:\n'
        '    return {"sku": sku, "qty": 10}\n',
        encoding="utf-8",
    )
    assert cli_main(["--workspace", str(clean_ws), "register", str(clean_py)]) == 0
    _ = capsys.readouterr()

    assert cli_main(["--workspace", str(clean_ws), "doctor", "--strict", "--json"]) == 0
    clean_json = json.loads(capsys.readouterr().out)
    assert clean_json["passed"] is True
    assert clean_json["strict"] is True
    assert clean_json["error_count"] == 0
    assert clean_json["warning_count"] == 0

    assert cli_main(["--workspace", str(clean_ws), "validate", "--strict"]) == 0
    _ = capsys.readouterr()

    # Skill with warning (single-word name + no typed params -> 0 errors, >=1 warnings)
    warn_ws = tmp_path / "ws_warn"
    warn_py = tmp_path / "warn_skill.py"
    warn_py.write_text(
        'import pawly\n\n'
        '@pawly.skill(description="Fetch the current operational status summary from the local service.")\n'
        'def status() -> dict:\n'
        '    return {"ok": True}\n',
        encoding="utf-8",
    )
    assert cli_main(["--workspace", str(warn_ws), "register", str(warn_py)]) == 0
    _ = capsys.readouterr()

    # Without --strict: passes with exit code 0 despite warnings
    assert cli_main(["--workspace", str(warn_ws), "doctor", "--json"]) == 0
    non_strict = json.loads(capsys.readouterr().out)
    assert non_strict["passed"] is True
    assert non_strict["error_count"] == 0
    assert non_strict["warning_count"] >= 1

    # With --strict: fails with exit code 1 (both doctor and validate aliases, JSON and text)
    assert cli_main(["--workspace", str(warn_ws), "doctor", "--strict", "--json"]) == 1
    strict_json = json.loads(capsys.readouterr().out)
    assert strict_json["passed"] is False
    assert strict_json["strict"] is True
    assert strict_json["warning_count"] >= 1

    assert cli_main(["--workspace", str(warn_ws), "validate", "--strict"]) == 1
    strict_text = capsys.readouterr().out
    assert "FAILED" in strict_text
    assert "--strict" in strict_text

    # When repo examples exist (outside stripped sdist), verify examples/pawly.yaml passes --strict
    example_cfg = REPO_ROOT / "examples" / "pawly.yaml"
    if example_cfg.is_file():
        # Copy config/specs? No: avoid writing .pawly into repo by checking with temp workspace if needed,
        # or clean up examples/.pawly after validating a temp copy of pawly.yaml pointing to tmp workspace.
        cfg_text = example_cfg.read_text(encoding="utf-8")
        tmp_cfg = tmp_path / "pawly_example_copy.yaml"
        lines = [f"workspace: {tmp_path / 'ws_example'}"]
        for line in cfg_text.splitlines():
            stripped = line.strip()
            if stripped.startswith("- ./"):
                rel_target = (example_cfg.parent / stripped[4:]).resolve()
                lines.append(f"  - {rel_target}")
            else:
                lines.append(line)
        tmp_cfg.write_text("\n".join(lines) + "\n", encoding="utf-8")
        assert cli_main(["doctor", "--strict", "--config", str(tmp_cfg)]) == 0
        _ = capsys.readouterr()


def test_run_browser_login_default_timeout_and_pna_headers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import inspect
    import urllib.parse
    import urllib.request
    from pawly.cloud_client import run_browser_login

    monkeypatch.setenv("PAWLY_HOME", str(tmp_path / ".pawly_home"))

    sig = inspect.signature(run_browser_login)
    assert sig.parameters["timeout"].default >= 600.0

    captured_url: list[str] = []
    ready = threading.Event()

    def _on_url(url: str) -> None:
        captured_url.append(url)
        ready.set()

    result_holder: dict[str, Any] = {}
    error_holder: list[BaseException] = []

    def _run() -> None:
        try:
            result_holder.update(
                run_browser_login(timeout=10.0, open_browser=False, on_url_ready=_on_url)
            )
        except BaseException as exc:  # noqa: BLE001
            error_holder.append(exc)

    thread = threading.Thread(target=_run, daemon=True)
    thread.start()
    assert ready.wait(timeout=5.0)

    outer_qs = urllib.parse.parse_qs(urllib.parse.urlparse(captured_url[0]).query)
    callback_url = outer_qs["callback"][0]
    state = outer_qs["state"][0]

    options_req = urllib.request.Request(callback_url, method="OPTIONS")
    with urllib.request.urlopen(options_req, timeout=5.0) as opt_resp:
        assert opt_resp.status == 204
        assert opt_resp.headers.get("Access-Control-Allow-Private-Network") == "true"

    full_callback = f"{callback_url}?{urllib.parse.urlencode({'state': state, 'api_key': 'pawly_test_cli_key_123'})}"
    json_req = urllib.request.Request(full_callback, headers={"Accept": "application/json"})
    with urllib.request.urlopen(json_req, timeout=5.0) as get_resp:
        assert get_resp.status == 200
        assert get_resp.headers.get("Access-Control-Allow-Private-Network") == "true"
        assert get_resp.headers.get("Content-Length") is not None
        assert "application/json" in (get_resp.headers.get("Content-Type") or "")
        body = json.loads(get_resp.read().decode("utf-8"))
        assert body["status"] == "authenticated"

    thread.join(timeout=5.0)
    assert not error_holder
    assert result_holder["status"] == "authenticated"


def test_cli_login_prints_next_steps_guidance(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("PAWLY_HOME", str(tmp_path / ".pawly_home"))
    assert cli_main(["login", "--api-key", "pawly_test_guidance_key_1234"]) == 0
    out = capsys.readouterr().out
    assert "Next steps" in out
    assert "pawly status" in out
    assert "pawly mcp --print-config" in out


def test_cli_status_shows_cloud_version_and_level_without_engine_mode(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    from http.server import ThreadingHTTPServer
    from pawly.cli import build_parser

    monkeypatch.setenv("PAWLY_HOME", str(tmp_path / ".pawly_home"))
    monkeypatch.delenv("PAWLY_STATUS_OFFLINE", raising=False)
    assert cli_main(["login", "--api-key", "pawly_test_status_key_1234"]) == 0
    capsys.readouterr()

    seen_headers: dict[str, str] = {}

    class _StatusHandler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:  # noqa: N802
            if self.path != "/api/pawly/cli/status":
                self.send_response(404)
                self.end_headers()
                return
            seen_headers["authorization"] = self.headers.get("Authorization") or ""
            seen_headers["x_pawly_key"] = self.headers.get("X-Pawly-Key") or ""
            body = json.dumps(
                {
                    "cloud_version": "2.1.0",
                    "authenticated": True,
                    "level": "Pro",
                    "has_payment_method": True,
                    "project": "Demo Project",
                    "quota": {"period": "monthly", "credits_used": 1200, "credits_limit": 400000},
                }
            ).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

    server = ThreadingHTTPServer(("127.0.0.1", 0), _StatusHandler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        url = f"http://127.0.0.1:{port}"
        assert cli_main(["--cloud-url", url, "status"]) == 0
        raw_out = capsys.readouterr().out
        data = json.loads(raw_out)
        assert data["cloud_version"] == "2.1.0"
        assert data["level"] == "Pro"
        assert data["has_payment_method"] is True
        assert data["project"] == "Demo Project"
        assert data["quota"]["credits_limit"] == 400000
        assert "engine_mode" not in data
        assert "pawly-leaderboard-cloud" not in raw_out
        assert seen_headers["authorization"] == "Bearer pawly_test_status_key_1234"
        assert seen_headers["x_pawly_key"] == "pawly_test_status_key_1234"
    finally:
        server.shutdown()
        server.server_close()

    # Offline flag skips network call cleanly
    assert cli_main(["--cloud-url", "http://127.0.0.1:1", "status", "--offline"]) == 0
    offline_raw = capsys.readouterr().out
    offline_data = json.loads(offline_raw)
    assert offline_data["cloud_version"] is None
    assert offline_data["api_key_masked"].startswith("pawly_test_")
    assert "engine_mode" not in offline_data
    assert "pawly-leaderboard-cloud" not in offline_raw

    # Unreachable cloud URL fails softly without crashing
    assert cli_main(["--cloud-url", "http://127.0.0.1:1", "status"]) == 0
    unreach_raw = capsys.readouterr().out
    unreach_data = json.loads(unreach_raw)
    assert unreach_data["cloud_version"] is None
    assert unreach_data["api_key_masked"].startswith("pawly_test_")
    assert "engine_mode" not in unreach_data
    assert "pawly-leaderboard-cloud" not in unreach_raw

    # CLI help text no longer exposes internal Leaderboard Engine naming
    assert "Leaderboard Engine" not in build_parser().format_help()


