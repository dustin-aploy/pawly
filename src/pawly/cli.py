"""Unified Pawly CLI (Cloud Brain, Local Hands)."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
from typing import Any, Sequence

from . import __version__
from .app import PawlyApp, register
from .cloud_client import (
    CloudAWMClient,
    clear_credentials,
    load_credentials,
    mask_api_key,
    resolve_api_key,
    resolve_cloud_url,
    run_browser_login,
    save_credentials,
)
from .local_registry import LocalRegistry
from .models import list_builtin_models
from .server import run_mcp_stdio


def _print_json(data: Any) -> None:
    print(json.dumps(data, indent=2, ensure_ascii=False, default=str))


def _print_login_next_steps(cloud_url: str) -> None:
    base = cloud_url.rstrip("/")
    print("")
    print("Next steps (choose one):")
    print("  1. Verify status:    pawly status")
    print("  2. Connect MCP:      pawly mcp --print-config   (Cursor / Claude Code / Codex)")
    print("  3. Register skills:  pawly register ./skills --knowledge ./policies")
    print('  4. Test a run:       pawly run "Check order #ORD-4821 and refund if delivered"')
    print("")
    print(f"Dashboard: {base}/agent/overview")


def _cmd_login(args: argparse.Namespace) -> int:
    as_json = bool(getattr(args, "json", False))
    if args.api_key:
        cloud_url = resolve_cloud_url(args.cloud_url)
        path = save_credentials(args.api_key, cloud_url=cloud_url)
        masked = mask_api_key(args.api_key)
        if as_json:
            _print_json(
                {
                    "status": "authenticated",
                    "api_key_masked": masked,
                    "cloud_url": cloud_url,
                    "credentials_path": str(path),
                }
            )
        else:
            print(f"✓ Saved Pawly API key ({masked}) to {path}")
            _print_login_next_steps(cloud_url)
        return 0
    print("Opening browser for Pawly Cloud authorization...")
    info = run_browser_login(
        cloud_url=args.cloud_url,
        open_browser=not args.no_browser,
        on_url_ready=lambda url: print(f"Authorization URL: {url}"),
    )
    if as_json:
        _print_json(info)
    else:
        print("✓ Pawly CLI authenticated!")
        print(f"  Account:     {info.get('email') or 'developer'}")
        print(f"  Project:     {info.get('project') or 'Pawly CLI Project'}")
        print(f"  Credentials: {info.get('credentials_path')} ({info.get('api_key_masked')})")
        _print_login_next_steps(str(info.get("cloud_url") or resolve_cloud_url(args.cloud_url)))
    return 0


def _cmd_logout(_args: argparse.Namespace) -> int:
    removed = clear_credentials()
    print("Cleared ~/.pawly/credentials.json." if removed else "No saved credentials found.")
    return 0


def _cmd_status(args: argparse.Namespace) -> int:
    key, source = resolve_api_key(args.api_key)
    reg = LocalRegistry(args.workspace)
    creds = load_credentials()
    cloud_url = resolve_cloud_url(args.cloud_url)
    skip_remote = bool(getattr(args, "offline", False)) or os.environ.get("PAWLY_STATUS_OFFLINE") == "1"
    remote: dict[str, Any] | None = None
    if not skip_remote:
        remote = CloudAWMClient(api_key=key, cloud_url=cloud_url).get_status(timeout=2.5)
    payload: dict[str, Any] = {
        "sdk_version": __version__,
        "cloud_version": (remote or {}).get("cloud_version"),
        "authenticated": bool(key),
        "level": (remote or {}).get("level") or creds.get("level"),
        "api_key_source": source,
        "api_key_masked": mask_api_key(key) if key else None,
        "cloud_url": cloud_url,
        "email": creds.get("email"),
        "project": (remote or {}).get("project") or creds.get("project"),
        "workspace": str(reg.workspace_dir.resolve()),
        "registered_skills": len(reg.list_skills()),
    }
    if isinstance(remote, dict):
        if "has_payment_method" in remote:
            payload["has_payment_method"] = bool(remote["has_payment_method"])
        if isinstance(remote.get("quota"), dict):
            payload["quota"] = remote["quota"]
    _print_json(payload)
    return 0


def _cmd_register(args: argparse.Namespace) -> int:
    if args.config:
        app = PawlyApp.from_config(args.config, strict=args.strict)
    else:
        app = register(
            skills=args.paths or None,
            knowledge=args.knowledge,
            workspace=args.workspace,
            strict=args.strict,
        )
    report = app.registration_report()
    if args.json:
        _print_json(report.to_dict())
    else:
        print(report.summary())
    return 0 if report.passed else 1


def _cmd_validate(args: argparse.Namespace) -> int:
    app = PawlyApp.from_config(args.config) if args.config else PawlyApp(workspace=args.workspace)
    report = app.registration_report()
    strict = bool(getattr(args, "strict", False))
    passed = report.passed and (not strict or report.warning_count == 0)
    if strict and report.passed and not passed:
        report.passed = False
    if args.json:
        payload = report.to_dict()
        if strict:
            payload["strict"] = True
        _print_json(payload)
    else:
        print(report.summary())
        if strict and not passed and report.error_count == 0 and report.warning_count > 0:
            print(f"Strict mode (--strict): failed due to {report.warning_count} warning(s).")
    return 0 if passed else 1


def _cmd_run(args: argparse.Namespace) -> int:
    app = (
        PawlyApp.from_config(args.config, api_key=args.api_key, cloud_url=args.cloud_url, api_url=args.api_url)
        if args.config
        else PawlyApp(
            models=args.models or None,
            knowledge=args.knowledge,
            workspace=args.workspace,
            api_key=args.api_key,
            cloud_url=args.cloud_url,
            api_url=args.api_url,
        )
    )
    out = app.run(args.task, user_id=args.user_id or "", session_id=args.session_id)
    if args.json:
        _print_json(out.to_dict())
    else:
        print(f"[{out.status}] {out.reply}")
        if out.needs_approval and out.approval is not None:
            print(f"Approval required: id={out.approval.id} tool={out.approval.tool} args={out.approval.arguments}")
    return 0


def _cmd_mcp(args: argparse.Namespace) -> int:
    if getattr(args, "print_config", False):
        mcp_args: list[str] = ["mcp"]
        if args.config:
            mcp_args.extend(["--config", str(Path(args.config).resolve())])
        elif args.workspace and args.workspace != ".pawly":
            mcp_args = ["--workspace", str(Path(args.workspace).resolve()), "mcp"]
        if args.knowledge:
            mcp_args.extend(["--knowledge", str(Path(args.knowledge).resolve())])
        _print_json({"mcpServers": {"pawly": {"command": "pawly", "args": mcp_args}}})
        return 0
    app = (
        PawlyApp.from_config(args.config, api_key=args.api_key, cloud_url=args.cloud_url, api_url=args.api_url)
        if args.config
        else PawlyApp(
            knowledge=args.knowledge,
            workspace=args.workspace,
            api_key=args.api_key,
            cloud_url=args.cloud_url,
            api_url=args.api_url,
        )
    )
    run_mcp_stdio(app)
    return 0


def _cmd_list(args: argparse.Namespace) -> int:
    app = PawlyApp.from_config(args.config) if args.config else PawlyApp(workspace=args.workspace)
    skills = [r.to_dict() for r in app.registry.list_skills() if r.operation != "knowledge"]
    kb_docs = [doc.doc_id for doc in (app.knowledge.docs if app.knowledge is not None else [])]
    payload = {
        "workspace": str(app.registry.workspace_dir.resolve()),
        "skill_count": len(skills),
        "knowledge_count": len(kb_docs),
        "skills": skills,
        "knowledge_docs": kb_docs,
    }
    if args.json:
        _print_json(payload)
    else:
        print(f"Workspace: {payload['workspace']} ({len(skills)} skill(s), {len(kb_docs)} knowledge doc(s))")
        for s in skills:
            gate = " [approval]" if s.get("requires_handoff") else ""
            print(f"  - {s['name']} ({s['operation']}{gate}): {s['description']}")
        for doc_id in kb_docs:
            print(f"  - [kb] {doc_id}")
    return 0


def _cmd_models(args: argparse.Namespace) -> int:
    rows = list(list_builtin_models())
    if getattr(args, "json", False):
        _print_json(rows)
    else:
        for row in rows:
            print(f"{row['family']:28s} tier={row['tier']:8s} effort={row['default_effort']}")
    return 0


def _cmd_memory(args: argparse.Namespace) -> int:
    client = CloudAWMClient(api_key=args.api_key, cloud_url=args.cloud_url)
    res = client.manage_memory(
        action=args.mem_action,
        user_id=args.user_id,
        key=args.key or "",
        value=args.value or "",
    )
    _print_json(res)
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="pawly",
        description="Pawly — Cloud Brain, Local Hands SDK & CLI.",
    )
    parser.add_argument("-V", "--version", action="version", version=f"pawly {__version__}")
    parser.add_argument("--workspace", default=".pawly", help="Local Pawly workspace dir (default: .pawly)")
    parser.add_argument("--api-key", default=None, help="Explicit Pawly Cloud API key")
    parser.add_argument("--cloud-url", default=None, help="Override Pawly Cloud URL")
    parser.add_argument("--api-url", default=None, help="Override Pawly Cloud API URL")

    sub = parser.add_subparsers(dest="command")

    p_login = sub.add_parser("login", help="Authenticate with Pawly Cloud")
    p_login.add_argument("--api-key", dest="api_key", default=None, help="Save API key directly without browser")
    p_login.add_argument("--no-browser", action="store_true", help="Print URL instead of launching browser")
    p_login.add_argument("--json", action="store_true", help="Print machine-readable JSON output")
    p_login.set_defaults(func=_cmd_login)

    p_logout = sub.add_parser("logout", help="Remove locally stored Pawly Cloud credentials")
    p_logout.set_defaults(func=_cmd_logout)

    p_status = sub.add_parser("status", aliases=["whoami"], help="Show Pawly Cloud auth and local skill registry status")
    p_status.add_argument(
        "--offline",
        action="store_true",
        help="Skip querying Pawly Cloud for cloud version and account level",
    )
    p_status.set_defaults(func=_cmd_status)

    p_reg = sub.add_parser("register", help="Register local skills and knowledge bases")
    p_reg.add_argument("paths", nargs="*", help="Skill files or directories to register")
    p_reg.add_argument("--knowledge", "-k", default=None, help="Knowledge base directory or file")
    p_reg.add_argument("--config", "-c", default=None, help="Load from pawly.yaml / pawly.json")
    p_reg.add_argument("--strict", action="store_true", help="Fail if any contract error exists")
    p_reg.add_argument("--json", action="store_true")
    p_reg.set_defaults(func=_cmd_register)

    p_val = sub.add_parser("validate", aliases=["doctor"], help="Validate registered skills against Pawly Skill Contract")
    p_val.add_argument("--config", "-c", default=None)
    p_val.add_argument("--strict", action="store_true", help="Fail on validation warnings as well as errors (CI mode)")
    p_val.add_argument("--json", action="store_true")
    p_val.set_defaults(func=_cmd_validate)

    p_list = sub.add_parser("list", help="List locally registered skills and knowledge documents")
    p_list.add_argument("--config", "-c", default=None)
    p_list.add_argument("--json", action="store_true")
    p_list.set_defaults(func=_cmd_list)

    p_models = sub.add_parser("models", help="List built-in BYOM model profiles")
    p_models.add_argument("--json", action="store_true")
    p_models.set_defaults(func=_cmd_models)

    p_run = sub.add_parser("run", help="Run a multi-step task with Pawly Cloud")
    p_run.add_argument("task", help="Natural-language task or goal")
    p_run.add_argument("--config", "-c", default=None)
    p_run.add_argument("--knowledge", "-k", default=None)
    p_run.add_argument("--model", dest="models", action="append", help="BYOM model ID (repeatable)")
    p_run.add_argument("--user-id", default="")
    p_run.add_argument("--session-id", default=None)
    p_run.add_argument("--json", action="store_true")
    p_run.set_defaults(func=_cmd_run)

    p_mcp = sub.add_parser("mcp", help="Launch MCP stdio server exposing Plane-2 contract-wrapped registered tools")
    p_mcp.add_argument("--config", "-c", default=None)
    p_mcp.add_argument("--knowledge", "-k", default=None)
    p_mcp.add_argument(
        "--print-config",
        action="store_true",
        help="Print ready-to-paste MCP server JSON for Cursor, Claude Code, or Codex",
    )
    p_mcp.set_defaults(func=_cmd_mcp)

    p_mem = sub.add_parser("memory", help="Manage persistent per-user preferences in Pawly Cloud")
    p_mem.add_argument("mem_action", choices=["list", "set", "delete", "clear"])
    p_mem.add_argument("--user-id", required=True)
    p_mem.add_argument("--key", default="")
    p_mem.add_argument("--value", default="")
    p_mem.set_defaults(func=_cmd_memory)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    fn = getattr(args, "func", None)
    if fn is None:
        parser.print_help()
        return 0
    try:
        return int(fn(args))
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
