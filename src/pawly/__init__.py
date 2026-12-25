"""Pawly — Agent System 1 Python SDK, CLI & MCP Client (v0.8.5, zero dependencies).

Quickstart:
    import pawly

    @pawly.skill(description="Search catalog products by query and max price.")
    def search_products(query: str, max_price: float = 350.0) -> dict:
        return {"results": [{"sku": "WH-1000XM5", "price": 298.0}]}

    @pawly.skill(description="Place a checkout order.", write=True, require_approval=True)
    def place_order(sku: str, quantity: int = 1) -> dict:
        return {"status": "order_submitted", "sku": sku, "quantity": quantity}

    app = pawly.register(
        skills=[search_products, place_order],
        knowledge="./policies",
        models=["openai/gpt-6-luna", "openai/gpt-6.1-terra", "openai/gpt-6.1-sol"],
    )

    # Drop into LangGraph / OpenAI Agents / CrewAI (every tool wrapped with Plane-2 Contracts + Plane-3 Guards):
    tools = app.tools(user_id="u1")

    # Or run end-to-end with your BYOM models:
    out = app.run("Find wireless headphones under $350 and place an order", user_id="u1")
    if out.needs_approval and out.approval:
        out = app.approve(out.approval.id, approved=True)
"""

from __future__ import annotations

from importlib.metadata import PackageNotFoundError, version as _pkg_version
from pathlib import Path
from typing import Any

_VERSION_FILE = Path(__file__).resolve().parents[2] / "VERSION"
if _VERSION_FILE.is_file():
    __version__ = _VERSION_FILE.read_text(encoding="utf-8").strip() or "0.8.5"
else:
    try:
        __version__ = _pkg_version("pawly")
    except PackageNotFoundError:  # pragma: no cover - source checkout fallback
        __version__ = "0.8.5"

from .app import (
    PawlyApp,
    PawlyApprovalRequiredError,
    PawlySession,
    PendingApproval,
    RegistrationReport,
    ReviewVerdict,
    RunOutcome,
    SkillValidationIssue,
    ToolCallItem,
    register,
    validate_local_skills,
)
from .cloud_client import (
    CloudAWMClient,
    CloudAWMError,
    PaymentMethodRequiredError,
    TrialLimitReachedError,
    clear_credentials,
    load_credentials,
    resolve_api_key,
    resolve_cloud_url,
    save_credentials,
)
from .knowledge import Knowledge, KnowledgeDoc, knowledge
from .local_registry import LocalRegistry, LocalSkillParam, LocalSkillRecord, skill
from .models import (
    MODEL_CATALOG,
    Model,
    ModelProfile,
    ModelTier,
    PreparedRequest,
    list_builtin_models,
    lookup_builtin_profile,
    model,
)
from .server import handle_mcp_request, run_mcp_stdio


class _FallbackScoringPolicyUnavailableError(RuntimeError):
    """Raised when hosted policy scoring cannot be reached."""


_FallbackScoringPolicyUnavailableError.__name__ = "ScoringPolicyUnavailableError"
_FallbackScoringPolicyUnavailableError.__qualname__ = "ScoringPolicyUnavailableError"


_LEGACY_EXPORTS: dict[str, tuple[str, str]] = {
    # Legacy v0.1.5 adapters
    "ClaudeSkillInvocation": (".adapters", "ClaudeSkillInvocation"),
    "ClaudeSkillsPawAdapter": (".adapters", "ClaudeSkillsPawAdapter"),
    "CrewAIPawAdapter": (".adapters", "CrewAIPawAdapter"),
    "CrewTaskAction": (".adapters", "CrewTaskAction"),
    "GraphTransition": (".adapters", "GraphTransition"),
    "InvokeRequest": (".adapters", "InvokeRequest"),
    "LangGraphPawAdapter": (".adapters", "LangGraphPawAdapter"),
    "OpenClawActionContext": (".adapters", "OpenClawActionContext"),
    "OpenClawPawAdapter": (".adapters", "OpenClawPawAdapter"),
    "OpenAIAgentAction": (".adapters", "OpenAIAgentAction"),
    "OpenAIAgentsPawAdapter": (".adapters", "OpenAIAgentsPawAdapter"),
    "SelfHostedHTTPAdapter": (".adapters", "SelfHostedHTTPAdapter"),
    "SelfHostedWorkerConfig": (".adapters", "SelfHostedWorkerConfig"),
    "wrap_claude_skill_executor": (".adapters", "wrap_claude_skill_executor"),
    "wrap_claude_skills": (".adapters", "wrap_claude_skills"),
    "wrap_crewai_task_executor": (".adapters", "wrap_crewai_task_executor"),
    "wrap_crewai_tasks": (".adapters", "wrap_crewai_tasks"),
    "wrap_langgraph_transition_executor": (".adapters", "wrap_langgraph_transition_executor"),
    "wrap_langgraph_transitions": (".adapters", "wrap_langgraph_transitions"),
    "wrap_openclaw_tool_executor": (".adapters", "wrap_openclaw_tool_executor"),
    "wrap_openclaw_tools": (".adapters", "wrap_openclaw_tools"),
    "wrap_openai_tool_executor": (".adapters", "wrap_openai_tool_executor"),
    "wrap_openai_tools": (".adapters", "wrap_openai_tools"),
    # Legacy v0.1.5 top-level API
    "achieve": (".api", "achieve"),
    "decide": (".api", "decide"),
    "run": (".api", "run"),
    "run_actions": (".api", "run_actions"),
    # Legacy v0.1.5 approval subsystem
    "ApprovalHandler": (".approval", "ApprovalHandler"),
    "ApprovalNotificationMessage": (".approval", "ApprovalNotificationMessage"),
    "ApprovalNotificationPlatform": (".approval", "ApprovalNotificationPlatform"),
    "ApprovalRecord": (".approval", "ApprovalRecord"),
    "ApprovalRequest": (".approval", "ApprovalRequest"),
    "ApprovalResponse": (".approval", "ApprovalResponse"),
    "ApprovalRouter": (".approval", "ApprovalRouter"),
    "ApprovalStatus": (".approval", "ApprovalStatus"),
    "CallbackApprovalNotifier": (".approval", "CallbackApprovalNotifier"),
    "DEFAULT_PLATFORMS": (".approval", "DEFAULT_PLATFORMS"),
    "EmailApprovalNotificationPlatform": (".approval", "EmailApprovalNotificationPlatform"),
    "FileApprovalQueue": (".approval", "FileApprovalQueue"),
    "InMemoryApprovalQueue": (".approval", "InMemoryApprovalQueue"),
    "MultiChannelApprovalNotifier": (".approval", "MultiChannelApprovalNotifier"),
    "NotificationDeliveryResult": (".approval", "NotificationDeliveryResult"),
    "SlackApprovalNotificationPlatform": (".approval", "SlackApprovalNotificationPlatform"),
    "StaticApprovalHandler": (".approval", "StaticApprovalHandler"),
    "TelegramApprovalNotificationPlatform": (".approval", "TelegramApprovalNotificationPlatform"),
    # Legacy v0.1.5 backends
    "AdvancedRiskProviderStub": (".backends", "AdvancedRiskProviderStub"),
    "ApprovalBackend": (".backends", "ApprovalBackend"),
    "AuditSink": (".backends", "AuditSink"),
    "CloudApprovalBackendStub": (".backends", "CloudApprovalBackendStub"),
    "CloudReviewer": (".backends", "CloudReviewer"),
    "CloudAuditSinkStub": (".backends", "CloudAuditSinkStub"),
    "CloudReviewerStub": (".backends", "CloudReviewerStub"),
    "CompositeAuditSink": (".backends", "CompositeAuditSink"),
    "HostedActionSyncAuditSink": (".backends", "HostedActionSyncAuditSink"),
    "LocalApprovalBackend": (".backends", "LocalApprovalBackend"),
    "LocalAuditSink": (".backends", "LocalAuditSink"),
    "LocalRiskProvider": (".backends", "LocalRiskProvider"),
    "ReviewerPolicy": (".backends", "ReviewerPolicy"),
    "ReviewerBackend": (".backends", "ReviewerBackend"),
    "RiskContext": (".backends", "RiskContext"),
    "RiskProvider": (".backends", "RiskProvider"),
    "RulePolicy": (".backends", "RulePolicy"),
    "RuleReviewer": (".backends", "RuleReviewer"),
    "build_default_audit_sink": (".backends", "build_default_audit_sink"),
    "resolve_policy": (".backends", "resolve_policy"),
    "resolve_reviewer_backend": (".backends", "resolve_reviewer_backend"),
    # Legacy v0.1.5 decision engine & gateway
    "ActionCandidate": (".decision_engine", "ActionCandidate"),
    "ActionDecision": (".decision_engine", "ActionDecision"),
    "DecisionEngine": (".decision_engine", "DecisionEngine"),
    "ExecutionGateway": (".gateway", "ExecutionGateway"),
    "GatewayProtocol": (".gateway", "GatewayProtocol"),
    "wrap_execute_fn": (".gateway", "wrap_execute_fn"),
    "wrap_executor": (".gateway", "wrap_executor"),
    "wrap_framework_adapter": (".gateway", "wrap_framework_adapter"),
    # Legacy v0.1.5 goal, managed access, skill runtime & loader
    "GoalExecutionResult": (".goal", "GoalExecutionResult"),
    "Pawly": (".goal", "Pawly"),
    "ManagedAccessClient": (".managed_access", "ManagedAccessClient"),
    "ManagedAccessError": (".managed_access", "ManagedAccessError"),
    "SkillRuntimeClient": (".skill_runtime", "SkillRuntimeClient"),
    "load_yaml_file": (".loader.yaml_loader", "load_yaml_file"),
    # Legacy v0.1.5 pawprint loader
    "PROTECTED_SKILL_WARNING": (".pawprint_loader", "PROTECTED_SKILL_WARNING"),
    "PawprintConfig": (".pawprint_loader", "PawprintConfig"),
    "SkillLicense": (".pawprint_loader", "SkillLicense"),
    "SkillMetadata": (".pawprint_loader", "SkillMetadata"),
    "SkillProtection": (".pawprint_loader", "SkillProtection"),
    "build_model_visible_skill_context": (".pawprint_loader", "build_model_visible_skill_context"),
    "load_pawprint_file": (".pawprint_loader", "load_pawprint_file"),
    "parse_pawprint_document": (".pawprint_loader", "parse_pawprint_document"),
    # Legacy v0.1.5 policy & policy engine
    "DefaultOssPolicy": (".policy", "DefaultOssPolicy"),
    "HeuristicPolicy": (".policy", "HeuristicPolicy"),
    "HeuristicSmartPolicy": (".policy", "HeuristicSmartPolicy"),
    "Policy": (".policy", "Policy"),
    "SmartPolicyDecision": (".policy", "SmartPolicyDecision"),
    "ScoringPolicyUnavailableError": (".policy.base", "ScoringPolicyUnavailableError"),
    "score_source": (".policy.base", "score_source"),
    "tag_scores": (".policy.base", "tag_scores"),
    "resolve_scoring_policy": (".policy.resolve", "resolve_scoring_policy"),
    "evaluate_pawprint": (".policy_engine.engine", "evaluate_pawprint"),
    # Legacy v0.1.5 protected OSS, runtime, registry, services & contracts
    "ProtectedAuditRedactingSink": (".protected_oss", "ProtectedAuditRedactingSink"),
    "detect_extraction_attempt": (".protected_oss", "detect_extraction_attempt"),
    "is_protected_skill": (".protected_oss", "is_protected_skill"),
    "redact_audit_event": (".protected_oss", "redact_audit_event"),
    "PawlyRuntime": (".runtime", "PawlyRuntime"),
    "RuntimeDecisionResult": (".runtime_result", "RuntimeDecisionResult"),
    "MissingSkillRegistryError": (".skill_registry", "MissingSkillRegistryError"),
    "SkillRegistry": (".skill_registry", "SkillRegistry"),
    "AuditService": (".services", "AuditService"),
    "CloudConnection": (".services", "CloudConnection"),
    "PolicyService": (".services", "PolicyService"),
    "SkillService": (".services", "SkillService"),
    "Action": (".contracts", "Action"),
    "Decision": (".contracts", "Decision"),
    "DecisionState": (".contracts", "DecisionState"),
    "Intent": (".contracts", "Intent"),
    "IntentSource": (".contracts", "IntentSource"),
    "PolicyScore": (".contracts", "PolicyScore"),
    # Legacy v0.7 aliases
    "CloudEngineClient": (".cloud_client", "CloudEngineClient"),
    "ModelTelemetry": (".models", "ModelTelemetry"),
}


def __getattr__(name: str) -> Any:
    target = _LEGACY_EXPORTS.get(name)
    if target is not None:
        mod_name, attr_name = target
        import importlib

        expected = f"{__name__}{mod_name}"
        try:
            mod = importlib.import_module(mod_name, __name__)
        except ModuleNotFoundError as exc:
            if exc.name == expected or (exc.name and expected.startswith(f"{exc.name}.")):
                if name == "ScoringPolicyUnavailableError":
                    globals()[name] = _FallbackScoringPolicyUnavailableError
                    return _FallbackScoringPolicyUnavailableError
                raise AttributeError(
                    f"module 'pawly' legacy symbol {name!r} requires the monorepo compatibility modules; "
                    "use the v0.8.5 API (pawly.register, app.tools, app.run, app.session)."
                ) from exc
            raise
        value = getattr(mod, attr_name)
        if name == "ScoringPolicyUnavailableError":
            globals()[name] = value
        return value
    raise AttributeError(f"module 'pawly' has no attribute {name!r}")


__all__ = [
    "__version__",
    # Primary SDK entrypoints
    "register",
    "skill",
    "knowledge",
    "model",
    # Core app, session & result models
    "PawlyApp",
    "PawlySession",
    "RunOutcome",
    "ReviewVerdict",
    "PendingApproval",
    "ToolCallItem",
    "PreparedRequest",
    "RegistrationReport",
    "SkillValidationIssue",
    "PawlyApprovalRequiredError",
    "validate_local_skills",
    # Local registry, knowledge & BYOM model catalog
    "LocalRegistry",
    "LocalSkillParam",
    "LocalSkillRecord",
    "Knowledge",
    "KnowledgeDoc",
    "Model",
    "ModelProfile",
    "ModelTier",
    "MODEL_CATALOG",
    "list_builtin_models",
    "lookup_builtin_profile",
    # Pawly Cloud client & auth helpers
    "CloudAWMClient",
    "CloudAWMError",
    "TrialLimitReachedError",
    "PaymentMethodRequiredError",
    "resolve_api_key",
    "resolve_cloud_url",
    "load_credentials",
    "save_credentials",
    "clear_credentials",
    # MCP stdio server
    "handle_mcp_request",
    "run_mcp_stdio",
]
