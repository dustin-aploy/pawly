"""Vendor-agnostic BYOM model specifications, built-in capability catalog, and online telemetry.

How Pawly knows what each model can do (3-Layer Hybrid Design):
  1. Built-in Model Profile Catalog (`MODEL_CATALOG`):
     Pre-populated priors (tier, tool-use/reasoning/KB strengths, KV-cache pricing,
     reasoning-effort support) for major OpenAI, Anthropic, Google Gemini, DeepSeek,
     and Qwen models — zero config required out of the box.
  2. Developer Tier & Override Declarations:
     Any brand-new or private/vLLM model works immediately: list order follows a
     single unified capability progression (`basic -> standard -> advanced`), or
     explicitly pass `pawly.model("vllm/my-32b", tier="standard", base_url="...", output_per_m=0.8)`.
  3. Lightweight Online Telemetry Self-Calibration (`ModelTelemetry`):
     Tracks real observed latency, tool-error rate, and KV-cache hit ratio locally
     in `.pawly/model_telemetry.json` (zero upload) so routing adapts to real workloads.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import inspect
import json
import os
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence
import urllib.error
import urllib.request


@dataclass(frozen=True, slots=True)
class ModelTier:
    """One model tier inside the developer's BYOM model pool."""

    model: str
    effort: str = "medium"
    rank: int | None = None
    cached_input_per_m: float = 0.10
    cache_write_per_m: float = 1.25
    output_per_m: float = 5.00
    est_output_tokens_std: float = 200.0
    est_output_tokens_kb: float = 350.0
    timeout_s: int = 180
    label: str = ""

    @property
    def tier_id(self) -> str:
        return self.label or f"{self.model}:{self.effort}"


@dataclass(slots=True)
class PreparedRequest:
    """Ready-to-send KV-cache-stable LLM request returned by Cloud Plane 1 `prepare_turn()`."""

    model: str
    effort: str
    messages: list[dict[str, Any]]
    tools: list[dict[str, Any]]
    timeout_s: int = 180
    tier_id: str = ""
    escalated_this_turn: bool = False

    @property
    def wire_model(self) -> str:
        """Provider-stripped model id ready for direct OpenAI/Anthropic SDK calls."""
        if "/" in self.model:
            prefix, rest = self.model.split("/", 1)
            if prefix.strip().lower() in _PROVIDER_DEFAULTS and prefix.strip().lower() != "openrouter":
                return rest.strip()
        return self.model.strip()


# Standard provider transport defaults (keys stay strictly in developer's environment)
_PROVIDER_DEFAULTS: dict[str, dict[str, str]] = {
    "openai": {
        "protocol": "openai",
        "base_url": "https://api.openai.com/v1",
        "base_url_env": "OPENAI_BASE_URL",
        "api_key_env": "OPENAI_API_KEY",
    },
    "anthropic": {
        "protocol": "anthropic",
        "base_url": "https://api.anthropic.com/v1",
        "base_url_env": "ANTHROPIC_BASE_URL",
        "api_key_env": "ANTHROPIC_API_KEY",
    },
    "claude": {
        "protocol": "anthropic",
        "base_url": "https://api.anthropic.com/v1",
        "base_url_env": "ANTHROPIC_BASE_URL",
        "api_key_env": "ANTHROPIC_API_KEY",
    },
    "google": {
        "protocol": "openai",
        "base_url": "https://generativelanguage.googleapis.com/v1beta/openai",
        "base_url_env": "GEMINI_BASE_URL",
        "api_key_env": "GEMINI_API_KEY",
    },
    "gemini": {
        "protocol": "openai",
        "base_url": "https://generativelanguage.googleapis.com/v1beta/openai",
        "base_url_env": "GEMINI_BASE_URL",
        "api_key_env": "GEMINI_API_KEY",
    },
    "deepseek": {
        "protocol": "openai",
        "base_url": "https://api.deepseek.com/v1",
        "base_url_env": "DEEPSEEK_BASE_URL",
        "api_key_env": "DEEPSEEK_API_KEY",
    },
    "qwen": {
        "protocol": "openai",
        "base_url": "https://dashscope.aliyuncs.com/compatible-mode/v1",
        "base_url_env": "DASHSCOPE_BASE_URL",
        "api_key_env": "DASHSCOPE_API_KEY",
    },
    "dashscope": {
        "protocol": "openai",
        "base_url": "https://dashscope.aliyuncs.com/compatible-mode/v1",
        "base_url_env": "DASHSCOPE_BASE_URL",
        "api_key_env": "DASHSCOPE_API_KEY",
    },
    "openrouter": {
        "protocol": "openai",
        "base_url": "https://openrouter.ai/api/v1",
        "base_url_env": "OPENROUTER_BASE_URL",
        "api_key_env": "OPENROUTER_API_KEY",
    },
    "ollama": {
        "protocol": "openai",
        "base_url": "http://localhost:11434/v1",
        "base_url_env": "OLLAMA_BASE_URL",
        "api_key_env": "OLLAMA_API_KEY",
    },
    "vllm": {
        "protocol": "openai",
        "base_url": "http://localhost:8000/v1",
        "base_url_env": "VLLM_BASE_URL",
        "api_key_env": "VLLM_API_KEY",
    },
}


@dataclass(frozen=True, slots=True)
class ModelProfile:
    """Built-in capability & cost prior for a known model family."""

    family: str
    tier: str  # "basic" | "standard" | "advanced"
    default_effort: str  # "low" | "medium" | "high"
    cached_input_per_m: float
    cache_write_per_m: float
    output_per_m: float
    tool_use_score: float  # 0.0 - 1.0 prior
    reasoning_score: float  # 0.0 - 1.0 prior
    kb_score: float  # 0.0 - 1.0 prior
    supports_prompt_cache: bool = True
    supports_reasoning_effort: bool = False


_TIER_ALIASES: dict[str, str] = {
    "basic": "basic",
    "light": "basic",
    "fast": "basic",
    "small": "basic",
    "standard": "standard",
    "balanced": "standard",
    "mid": "standard",
    "medium": "standard",
    "advanced": "advanced",
    "flagship": "advanced",
    "strong": "advanced",
    "frontier": "advanced",
    "large": "advanced",
}


def _normalize_tier(raw: str | None) -> str | None:
    if not raw:
        return None
    return _TIER_ALIASES.get(raw.strip().lower())


# Layer 1: Built-in Model Capability & Cache-Economics Catalog
# Unified single-dimension capability progression: basic -> standard -> advanced.
# Matched by normalized substring against the wire model name (longest pattern wins).
MODEL_CATALOG: dict[str, ModelProfile] = {
    # OpenAI GPT-6 / GPT-5 / GPT-4o / o-series
    "gpt-6-luna": ModelProfile("gpt-6-luna", "basic", "high", 0.05, 0.25, 1.50, 0.84, 0.78, 0.72, True, True),
    "gpt-6.1-terra": ModelProfile("gpt-6.1-terra", "standard", "medium", 0.25, 1.25, 7.50, 0.90, 0.88, 0.84, True, True),
    "gpt-6.1-sol": ModelProfile("gpt-6.1-sol", "advanced", "high", 0.50, 2.50, 15.00, 0.96, 0.97, 0.95, True, True),
    "gpt-5-nano": ModelProfile("gpt-5-nano", "basic", "high", 0.03, 0.15, 0.80, 0.78, 0.72, 0.68, True, True),
    "gpt-5-mini": ModelProfile("gpt-5-mini", "basic", "high", 0.05, 0.25, 2.00, 0.85, 0.80, 0.76, True, True),
    "gpt-5": ModelProfile("gpt-5", "advanced", "high", 0.30, 1.50, 10.00, 0.94, 0.94, 0.92, True, True),
    "gpt-4o-mini": ModelProfile("gpt-4o-mini", "basic", "high", 0.075, 0.15, 0.60, 0.78, 0.70, 0.68, True, False),
    "gpt-4o": ModelProfile("gpt-4o", "standard", "medium", 1.25, 2.50, 10.00, 0.88, 0.83, 0.82, True, False),
    "o3-mini": ModelProfile("o3-mini", "standard", "medium", 0.55, 1.10, 4.40, 0.86, 0.90, 0.83, True, True),
    "o3": ModelProfile("o3", "advanced", "high", 1.00, 2.00, 8.00, 0.93, 0.96, 0.91, True, True),
    # Anthropic Claude
    "claude-haiku-4": ModelProfile("claude-haiku-4", "basic", "high", 0.08, 1.00, 4.00, 0.84, 0.77, 0.75, True, False),
    "claude-3.5-haiku": ModelProfile("claude-3.5-haiku", "basic", "high", 0.08, 1.00, 4.00, 0.80, 0.73, 0.71, True, False),
    "claude-sonnet-4.5": ModelProfile("claude-sonnet-4.5", "standard", "medium", 0.30, 3.75, 15.00, 0.94, 0.91, 0.90, True, False),
    "claude-sonnet-4": ModelProfile("claude-sonnet-4", "standard", "medium", 0.30, 3.75, 15.00, 0.92, 0.89, 0.88, True, False),
    "claude-3.7-sonnet": ModelProfile("claude-3.7-sonnet", "standard", "medium", 0.30, 3.75, 15.00, 0.91, 0.89, 0.87, True, False),
    "claude-opus-4.5": ModelProfile("claude-opus-4.5", "advanced", "high", 0.50, 6.25, 25.00, 0.96, 0.97, 0.96, True, False),
    "claude-opus-4": ModelProfile("claude-opus-4", "advanced", "high", 1.50, 18.75, 75.00, 0.95, 0.96, 0.95, True, False),
    # Google Gemini
    "gemini-2.5-flash": ModelProfile("gemini-2.5-flash", "basic", "high", 0.04, 0.15, 0.60, 0.83, 0.79, 0.82, True, True),
    "gemini-3-flash": ModelProfile("gemini-3-flash", "basic", "high", 0.05, 0.20, 0.80, 0.86, 0.82, 0.85, True, True),
    "gemini-2.5-pro": ModelProfile("gemini-2.5-pro", "advanced", "high", 0.31, 1.25, 10.00, 0.92, 0.94, 0.95, True, True),
    "gemini-3-pro": ModelProfile("gemini-3-pro", "advanced", "high", 0.40, 1.60, 12.00, 0.95, 0.96, 0.96, True, True),
    # DeepSeek
    "deepseek-chat": ModelProfile("deepseek-chat", "basic", "high", 0.07, 0.27, 1.10, 0.83, 0.81, 0.79, True, False),
    "deepseek-v3": ModelProfile("deepseek-v3", "basic", "high", 0.07, 0.27, 1.10, 0.84, 0.82, 0.80, True, False),
    "deepseek-reasoner": ModelProfile("deepseek-reasoner", "standard", "high", 0.14, 0.55, 2.19, 0.87, 0.93, 0.88, True, False),
    "deepseek-r1": ModelProfile("deepseek-r1", "standard", "high", 0.14, 0.55, 2.19, 0.87, 0.93, 0.88, True, False),
    # Qwen
    "qwen-turbo": ModelProfile("qwen-turbo", "basic", "high", 0.02, 0.05, 0.20, 0.77, 0.71, 0.72, True, False),
    "qwen3-8b": ModelProfile("qwen3-8b", "basic", "high", 0.02, 0.05, 0.20, 0.76, 0.72, 0.70, True, False),
    "qwen-plus": ModelProfile("qwen-plus", "standard", "medium", 0.10, 0.40, 1.20, 0.86, 0.84, 0.84, True, False),
    "qwen3-32b": ModelProfile("qwen3-32b", "standard", "medium", 0.10, 0.35, 1.00, 0.86, 0.85, 0.83, True, False),
    "qwen-max": ModelProfile("qwen-max", "advanced", "high", 0.40, 1.60, 6.40, 0.92, 0.91, 0.90, True, False),
}

_TIER_DEFAULT_PROFILES: dict[str, ModelProfile] = {
    "basic": ModelProfile("custom-basic", "basic", "high", 0.05, 0.25, 1.50, 0.82, 0.76, 0.73, True, False),
    "standard": ModelProfile("custom-standard", "standard", "medium", 0.25, 1.25, 7.50, 0.89, 0.87, 0.85, True, False),
    "advanced": ModelProfile("custom-advanced", "advanced", "high", 0.50, 2.50, 15.00, 0.95, 0.96, 0.94, True, False),
}


def lookup_builtin_profile(model_id: str) -> ModelProfile | None:
    """Match a model ID against Pawly's built-in capability & pricing catalog."""
    low = model_id.strip().lower()
    if "/" in low:
        low = low.split("/", 1)[1]
    # Exact match first, then longest substring match so `gpt-5-mini` beats `gpt-5`
    if low in MODEL_CATALOG:
        return MODEL_CATALOG[low]
    matches = [(len(k), prof) for k, prof in MODEL_CATALOG.items() if k in low]
    if matches:
        matches.sort(key=lambda item: item[0], reverse=True)
        return matches[0][1]
    return None


def list_builtin_models() -> list[dict[str, Any]]:
    """List all pre-calibrated models in Pawly's built-in capability catalog."""
    return [asdict(p) for p in MODEL_CATALOG.values()]


@dataclass
class Model:
    """Universal, vendor-agnostic BYOM model specification.

    For mainstream models, Pawly automatically resolves capabilities & cache pricing
    from its built-in `MODEL_CATALOG`. For brand-new or private/vLLM models, declare
    `tier="basic" | "standard" | "advanced"` (or simply list them from basic -> advanced).
    """

    id: str
    tier: str | None = None  # "basic" | "standard" | "advanced" (unified capability progression)
    effort: str | None = None  # "low" | "medium" | "high" (auto-resolved if None)
    base_url: str | None = None
    api_key: str | None = None
    protocol: str = "auto"  # "auto" | "openai" | "openai_responses" | "anthropic"
    headers: dict[str, str] = field(default_factory=dict)
    timeout: float = 120.0
    # Optional explicit overrides (USD / 1M tokens)
    cached_input_per_m: float | None = None
    cache_write_per_m: float | None = None
    output_per_m: float | None = None
    # Optional capability hints (0.0-1.0) for custom / private models
    tool_use_score: float | None = None
    reasoning_score: float | None = None
    kb_score: float | None = None

    @property
    def provider(self) -> str:
        if "/" in self.id:
            prefix = self.id.split("/", 1)[0].strip().lower()
            if prefix in _PROVIDER_DEFAULTS:
                return prefix
        low = self.id.lower()
        if "claude" in low:
            return "anthropic"
        if "gemini" in low:
            return "google"
        if "deepseek" in low:
            return "deepseek"
        if "qwen" in low:
            return "qwen"
        return "openai"

    @property
    def wire_model(self) -> str:
        if "/" in self.id:
            prefix, rest = self.id.split("/", 1)
            if prefix.strip().lower() in _PROVIDER_DEFAULTS and prefix.strip().lower() != "openrouter":
                return rest.strip()
        return self.id.strip()

    @property
    def resolved_protocol(self) -> str:
        if self.protocol in {"openai", "openai_responses", "anthropic"}:
            return self.protocol
        return _PROVIDER_DEFAULTS.get(self.provider, {}).get("protocol", "openai")

    @property
    def resolved_base_url(self) -> str:
        if self.base_url:
            return self.base_url.rstrip("/")
        cfg = _PROVIDER_DEFAULTS.get(self.provider, _PROVIDER_DEFAULTS["openai"])
        env_url = os.environ.get(cfg["base_url_env"], "").strip()
        return (env_url or cfg["base_url"]).rstrip("/")

    @property
    def resolved_api_key(self) -> str:
        if self.api_key is not None:
            return self.api_key
        cfg = _PROVIDER_DEFAULTS.get(self.provider, _PROVIDER_DEFAULTS["openai"])
        return os.environ.get(cfg["api_key_env"], "").strip()

    def resolve_profile(self, *, ladder_index: int = 0, ladder_size: int = 1) -> tuple[ModelProfile, str]:
        """Resolve effective capability/pricing profile and report its source.

        Returns `(profile, source)` where `source` is one of:
          - `"builtin_catalog"` (matched pre-calibrated catalog)
          - `"user_declared"`   (developer set explicit `tier=...` or pricing)
          - `"ladder_inferred"` (unknown/private model inferred from list position)
        """
        builtin = lookup_builtin_profile(self.id)
        norm_tier = _normalize_tier(self.tier)
        if norm_tier in _TIER_DEFAULT_PROFILES:
            base = builtin or _TIER_DEFAULT_PROFILES[norm_tier]
            source = "user_declared"
            resolved_tier = norm_tier
        elif builtin is not None:
            base = builtin
            source = "builtin_catalog"
            resolved_tier = builtin.tier
        else:
            # Infer capability tier monotonically from list position: basic -> standard -> advanced
            if ladder_size <= 1 or ladder_index == 0:
                resolved_tier = "basic"
            elif ladder_index >= ladder_size - 1:
                resolved_tier = "advanced"
            else:
                resolved_tier = "standard"
            base = _TIER_DEFAULT_PROFILES[resolved_tier]
            source = "ladder_inferred"

        eff_profile = ModelProfile(
            family=base.family,
            tier=resolved_tier,
            default_effort=self.effort or base.default_effort,
            cached_input_per_m=self.cached_input_per_m if self.cached_input_per_m is not None else base.cached_input_per_m,
            cache_write_per_m=self.cache_write_per_m if self.cache_write_per_m is not None else base.cache_write_per_m,
            output_per_m=self.output_per_m if self.output_per_m is not None else base.output_per_m,
            tool_use_score=self.tool_use_score if self.tool_use_score is not None else base.tool_use_score,
            reasoning_score=self.reasoning_score if self.reasoning_score is not None else base.reasoning_score,
            kb_score=self.kb_score if self.kb_score is not None else base.kb_score,
            supports_prompt_cache=base.supports_prompt_cache,
            supports_reasoning_effort=base.supports_reasoning_effort,
        )
        return eff_profile, source

    def to_tier(self, *, ladder_index: int = 0, ladder_size: int = 1) -> ModelTier:
        prof, _ = self.resolve_profile(ladder_index=ladder_index, ladder_size=ladder_size)
        return ModelTier(
            model=self.id,
            effort=self.effort or prof.default_effort,
            cached_input_per_m=prof.cached_input_per_m,
            cache_write_per_m=prof.cache_write_per_m,
            output_per_m=prof.output_per_m,
        )


class ModelTelemetry:
    """Lightweight local per-model latency, error, and prompt-cache hit telemetry (stays local)."""

    def __init__(self, path: str | Path | None = None) -> None:
        self.path = Path(path) if path is not None else None
        self._stats: dict[str, dict[str, float]] = {}
        if self.path is not None and self.path.exists():
            try:
                loaded = json.loads(self.path.read_text(encoding="utf-8"))
                if isinstance(loaded, dict):
                    raw_models = loaded.get("models") if isinstance(loaded.get("models"), dict) else loaded
                    if isinstance(raw_models, dict):
                        self._stats = raw_models
            except Exception:
                pass

    def _persist(self) -> None:
        if self.path is None:
            return
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.path.write_text(json.dumps({"models": self._stats}, indent=2), encoding="utf-8")
        except Exception:
            pass

    def record(
        self,
        model_id: str,
        *,
        latency_ms: float,
        prompt_tokens: int = 0,
        cached_tokens: int = 0,
        had_error: bool = False,
    ) -> None:
        rec = self._stats.setdefault(
            model_id,
            {"calls": 0.0, "errors": 0.0, "ema_latency_ms": 0.0, "prompt_tokens": 0.0, "cached_tokens": 0.0},
        )
        alpha = 0.25 if rec["calls"] > 0 else 1.0
        rec["calls"] += 1.0
        if had_error:
            rec["errors"] += 1.0
        rec["ema_latency_ms"] = round((1.0 - alpha) * rec["ema_latency_ms"] + alpha * max(0.0, latency_ms), 2)
        rec["prompt_tokens"] += max(0, prompt_tokens)
        rec["cached_tokens"] += max(0, cached_tokens)
        self._persist()

    def snapshot(self) -> dict[str, dict[str, Any]]:
        out: dict[str, dict[str, Any]] = {}
        for mid, rec in self._stats.items():
            calls = max(1.0, rec["calls"])
            pt = rec["prompt_tokens"]
            out[mid] = {
                "calls": int(rec["calls"]),
                "error_rate": round(rec["errors"] / calls, 4),
                "ema_latency_ms": rec["ema_latency_ms"],
                "cache_hit_ratio": round(rec["cached_tokens"] / pt, 4) if pt > 0 else 0.0,
            }
        return out


def parse_model_spec(spec: str | Model | ModelTier | Mapping[str, Any]) -> Model:
    """Normalize a string, dict, ModelTier, or Model into a universal `Model`."""
    if isinstance(spec, Model):
        return spec
    if isinstance(spec, ModelTier):
        return Model(
            id=spec.model,
            effort=spec.effort,
            cached_input_per_m=spec.cached_input_per_m,
            cache_write_per_m=spec.cache_write_per_m,
            output_per_m=spec.output_per_m,
        )
    if isinstance(spec, str):
        raw = spec.strip()
        # Accept LangGraph-style `provider:model` (e.g. "openai:gpt-6-luna") in addition to `provider/model`
        if ":" in raw and "/" not in raw and not raw.startswith("http"):
            maybe_provider, rest = raw.split(":", 1)
            if maybe_provider.strip().lower() in _PROVIDER_DEFAULTS and rest.strip():
                raw = f"{maybe_provider.strip().lower()}/{rest.strip()}"
        effort: str | None = None
        if "@" in raw and not raw.startswith("http"):
            base, eff = raw.rsplit("@", 1)
            if eff.strip().lower() in {"low", "medium", "high"}:
                raw = base.strip()
                effort = eff.strip().lower()
        return Model(id=raw, effort=effort)
    if isinstance(spec, Mapping):
        mid = str(spec.get("id") or spec.get("model") or "").strip()
        if not mid:
            raise ValueError("Model config dict must include 'id' or 'model'.")
        return Model(
            id=mid,
            tier=str(spec["tier"]).strip().lower() if spec.get("tier") else None,
            effort=str(spec["effort"]).strip().lower() if spec.get("effort") else None,
            base_url=str(spec["base_url"]).strip() if spec.get("base_url") else None,
            api_key=str(spec["api_key"]) if spec.get("api_key") is not None else None,
            protocol=str(spec.get("protocol") or "auto").strip().lower(),
            headers=dict(spec.get("headers") or {}),
            timeout=float(spec.get("timeout") or 120.0),
            cached_input_per_m=float(spec["cached_input_per_m"]) if spec.get("cached_input_per_m") is not None else None,
            cache_write_per_m=float(spec["cache_write_per_m"]) if spec.get("cache_write_per_m") is not None else None,
            output_per_m=float(spec["output_per_m"]) if spec.get("output_per_m") is not None else None,
            tool_use_score=float(spec["tool_use_score"]) if spec.get("tool_use_score") is not None else None,
            reasoning_score=float(spec["reasoning_score"]) if spec.get("reasoning_score") is not None else None,
            kb_score=float(spec["kb_score"]) if spec.get("kb_score") is not None else None,
        )
    raise TypeError(f"Unsupported model spec: {type(spec).__name__}")


class _UpstreamHTTPError(RuntimeError):
    """RuntimeError subclass carrying HTTP status metadata for protocol auto-fallback."""

    def __init__(self, status_code: int, url: str, body: str) -> None:
        super().__init__(f"Upstream LLM HTTP {status_code} at {url}: {body}")
        self.status_code = int(status_code)
        self.url = url
        self.body = body


def _http_post_json(
    url: str,
    payload: dict[str, Any],
    headers: dict[str, str],
    *,
    timeout: float = 120.0,
) -> dict[str, Any]:
    body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    req = urllib.request.Request(url, data=body, headers=headers, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read().decode("utf-8", errors="replace")
            return json.loads(raw)
    except urllib.error.HTTPError as exc:
        err_body = exc.read().decode("utf-8", errors="replace")[:500]
        raise _UpstreamHTTPError(exc.code, url, err_body) from exc
    except urllib.error.URLError as exc:
        raise RuntimeError(f"Failed to reach upstream LLM at {url}: {exc.reason}") from exc


def _require_provider_api_key(model_cfg: Model) -> str:
    api_key = model_cfg.resolved_api_key
    if api_key:
        return api_key
    if model_cfg.provider in {"ollama", "vllm"} or model_cfg.base_url:
        return ""
    env_var = _PROVIDER_DEFAULTS.get(model_cfg.provider, _PROVIDER_DEFAULTS["openai"])["api_key_env"]
    raise RuntimeError(
        f"Missing API key for provider '{model_cfg.provider}' (model '{model_cfg.id}'). "
        f"Export {env_var}, pass pawly.model('{model_cfg.id}', api_key='...'), "
        f"or plug app.tools() into your own agent framework."
    )


def _uses_openai_responses_api(model_cfg: Model) -> bool:
    if model_cfg.resolved_protocol == "openai_responses":
        return True
    return model_cfg.provider == "openai" and model_cfg.wire_model.lower().startswith(("gpt-6", "gpt-5.6"))


def _to_openai_responses_payload(
    model_cfg: Model,
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]],
    effort: str | None,
) -> dict[str, Any]:
    resp_input: list[dict[str, Any]] = []
    for msg in messages:
        role = str(msg.get("role") or "")
        if role in {"system", "user"}:
            resp_input.append({"role": role, "content": str(msg.get("content") or "")})
        elif role == "assistant":
            content_txt = str(msg.get("content") or "")
            if content_txt:
                resp_input.append({"role": "assistant", "content": content_txt})
            for tc in msg.get("tool_calls") or []:
                fn_blk = tc.get("function") if isinstance(tc.get("function"), dict) else tc
                raw_args = fn_blk.get("arguments")
                args_str = (
                    raw_args
                    if isinstance(raw_args, str)
                    else json.dumps(raw_args or {}, ensure_ascii=False)
                )
                resp_input.append(
                    {
                        "type": "function_call",
                        "call_id": str(tc.get("id") or tc.get("call_id") or ""),
                        "name": str(fn_blk.get("name") or ""),
                        "arguments": args_str,
                    }
                )
        elif role == "tool":
            resp_input.append(
                {
                    "type": "function_call_output",
                    "call_id": str(msg.get("tool_call_id") or ""),
                    "output": str(msg.get("content") or ""),
                }
            )

    payload: dict[str, Any] = {
        "model": model_cfg.wire_model,
        "input": resp_input,
    }
    if tools:
        resp_tools: list[dict[str, Any]] = []
        for t in tools:
            fn_blk = t.get("function") if isinstance(t.get("function"), dict) else t
            resp_tools.append(
                {
                    "type": "function",
                    "name": str(fn_blk.get("name") or ""),
                    "description": str(fn_blk.get("description") or ""),
                    "parameters": dict(fn_blk.get("parameters") or {"type": "object", "properties": {}}),
                }
            )
        payload["tools"] = resp_tools

    prof, _ = model_cfg.resolve_profile()
    if effort and effort in {"low", "medium", "high"} and prof.supports_reasoning_effort:
        payload["reasoning"] = {"effort": effort}
    return payload


def _parse_openai_responses_data(data: dict[str, Any]) -> dict[str, Any]:
    text_parts: list[str] = []
    tool_calls: list[dict[str, Any]] = []
    for item in data.get("output") or []:
        if not isinstance(item, dict):
            continue
        itype = item.get("type")
        if itype == "message":
            for part in item.get("content") or []:
                if isinstance(part, dict) and isinstance(part.get("text"), str):
                    text_parts.append(part["text"])
        elif itype == "function_call":
            tool_calls.append(
                {
                    "id": str(item.get("call_id") or item.get("id") or f"call_{len(tool_calls)}"),
                    "type": "function",
                    "function": {
                        "name": str(item.get("name") or ""),
                        "arguments": str(item.get("arguments") or "{}"),
                    },
                }
            )
    usage = data.get("usage") or {}
    in_details = usage.get("input_tokens_details") or {}
    return {
        "content": "\n".join(text_parts).strip(),
        "tool_calls": tool_calls,
        "usage": {
            "prompt_tokens": int(usage.get("input_tokens") or usage.get("prompt_tokens") or 0),
            "completion_tokens": int(usage.get("output_tokens") or usage.get("completion_tokens") or 0),
            "cached_tokens": int((in_details.get("cached_tokens") if isinstance(in_details, dict) else 0) or 0),
        },
        "raw": data,
    }


def _call_openai_responses_protocol(
    model_cfg: Model,
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]],
    effort: str | None,
) -> dict[str, Any]:
    url = f"{model_cfg.resolved_base_url}/responses"
    headers = {"Content-Type": "application/json", **model_cfg.headers}
    api_key = _require_provider_api_key(model_cfg)
    if api_key:
        headers.setdefault("Authorization", f"Bearer {api_key}")
    payload = _to_openai_responses_payload(model_cfg, messages, tools, effort)
    data = _http_post_json(url, payload, headers, timeout=model_cfg.timeout)
    return _parse_openai_responses_data(data)


def _call_openai_protocol(
    model_cfg: Model,
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]],
    effort: str | None,
) -> dict[str, Any]:
    if _uses_openai_responses_api(model_cfg):
        return _call_openai_responses_protocol(model_cfg, messages, tools, effort)

    url = f"{model_cfg.resolved_base_url}/chat/completions"
    headers = {"Content-Type": "application/json", **model_cfg.headers}
    api_key = _require_provider_api_key(model_cfg)
    if api_key:
        headers.setdefault("Authorization", f"Bearer {api_key}")

    payload: dict[str, Any] = {
        "model": model_cfg.wire_model,
        "messages": messages,
    }
    if tools:
        payload["tools"] = tools
    prof, _ = model_cfg.resolve_profile()
    if effort and effort in {"low", "medium", "high"} and prof.supports_reasoning_effort:
        payload["reasoning_effort"] = effort

    try:
        data = _http_post_json(url, payload, headers, timeout=model_cfg.timeout)
    except _UpstreamHTTPError as exc:
        body_low = exc.body.lower()
        if exc.status_code in {400, 404} and any(
            tok in body_low for tok in ("responses", "not supported", "unsupported", "chat/completions")
        ):
            return _call_openai_responses_protocol(model_cfg, messages, tools, effort)
        raise
    choices = data.get("choices") or []
    msg = (choices[0].get("message") or {}) if choices else {}
    tool_calls = msg.get("tool_calls") or []
    usage = data.get("usage") or {}
    return {
        "content": msg.get("content") or "",
        "tool_calls": tool_calls,
        "usage": {
            "prompt_tokens": int(usage.get("prompt_tokens") or 0),
            "completion_tokens": int(usage.get("completion_tokens") or 0),
            "cached_tokens": int((usage.get("prompt_tokens_details") or {}).get("cached_tokens") or 0),
        },
        "raw": data,
    }


def _to_anthropic_messages(messages: list[dict[str, Any]]) -> tuple[str, list[dict[str, Any]]]:
    system_parts: list[str] = []
    out: list[dict[str, Any]] = []
    for msg in messages:
        role = str(msg.get("role") or "user")
        content = msg.get("content")
        if role == "system":
            if content:
                system_parts.append(str(content))
            continue
        if role == "tool":
            tool_result_block = {
                "type": "tool_result",
                "tool_use_id": str(msg.get("tool_call_id") or "call_0"),
                "content": str(content or ""),
            }
            if out and out[-1]["role"] == "user" and isinstance(out[-1]["content"], list):
                out[-1]["content"].append(tool_result_block)
            else:
                out.append({"role": "user", "content": [tool_result_block]})
            continue
        if role == "assistant":
            blocks: list[dict[str, Any]] = []
            if content:
                blocks.append({"type": "text", "text": str(content)})
            for tc in msg.get("tool_calls") or []:
                fn = tc.get("function") or {}
                raw_args = fn.get("arguments")
                if isinstance(raw_args, str):
                    try:
                        parsed_args = json.loads(raw_args) if raw_args.strip() else {}
                    except Exception:
                        parsed_args = {}
                elif isinstance(raw_args, dict):
                    parsed_args = raw_args
                else:
                    parsed_args = {}
                blocks.append({
                    "type": "tool_use",
                    "id": str(tc.get("id") or "call_0"),
                    "name": str(fn.get("name") or ""),
                    "input": parsed_args,
                })
            out.append({"role": "assistant", "content": blocks or [{"type": "text", "text": ""}]})
            continue
        out.append({"role": "user", "content": str(content or "")})
    return "\n\n".join(system_parts), out


def _to_anthropic_tools(tools: list[dict[str, Any]]) -> list[dict[str, Any]]:
    converted: list[dict[str, Any]] = []
    for t in tools:
        fn = t.get("function") if t.get("type") == "function" else t
        if not isinstance(fn, dict) or not fn.get("name"):
            continue
        converted.append({
            "name": str(fn["name"]),
            "description": str(fn.get("description") or ""),
            "input_schema": fn.get("parameters") or {"type": "object", "properties": {}},
        })
    return converted


def _call_anthropic_protocol(
    model_cfg: Model,
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]],
    effort: str | None,
) -> dict[str, Any]:
    url = f"{model_cfg.resolved_base_url}/messages"
    api_key = _require_provider_api_key(model_cfg)
    headers = {
        "Content-Type": "application/json",
        "anthropic-version": "2023-06-01",
        **model_cfg.headers,
    }
    if api_key:
        headers.setdefault("x-api-key", api_key)

    system_text, anth_messages = _to_anthropic_messages(messages)
    payload: dict[str, Any] = {
        "model": model_cfg.wire_model,
        "max_tokens": 4096,
        "messages": anth_messages,
    }
    if system_text:
        payload["system"] = system_text
    if tools:
        payload["tools"] = _to_anthropic_tools(tools)

    data = _http_post_json(url, payload, headers, timeout=model_cfg.timeout)
    text_parts: list[str] = []
    tool_calls: list[dict[str, Any]] = []
    for block in data.get("content") or []:
        if not isinstance(block, dict):
            continue
        btype = block.get("type")
        if btype == "text":
            text_parts.append(str(block.get("text") or ""))
        elif btype == "tool_use":
            tool_calls.append({
                "id": str(block.get("id") or f"call_{len(tool_calls)}"),
                "type": "function",
                "function": {
                    "name": str(block.get("name") or ""),
                    "arguments": json.dumps(block.get("input") or {}, ensure_ascii=False),
                },
            })
    usage = data.get("usage") or {}
    return {
        "content": "\n".join(text_parts).strip(),
        "tool_calls": tool_calls,
        "usage": {
            "prompt_tokens": int(usage.get("input_tokens") or 0),
            "completion_tokens": int(usage.get("output_tokens") or 0),
            "cached_tokens": int(usage.get("cache_read_input_tokens") or 0),
        },
        "raw": data,
    }


def make_universal_runner(
    model_registry: Mapping[str, Model],
    custom_llm: Callable[..., Any] | None = None,
    telemetry: ModelTelemetry | None = None,
) -> Callable[[PreparedRequest], Any]:
    """Create a vendor-agnostic runner with optional local online telemetry calibration."""
    from time import perf_counter

    def _wrap_with_telemetry(fn: Callable[[PreparedRequest], Any]) -> Callable[[PreparedRequest], Any]:
        if telemetry is None:
            return fn

        def _tracked(req: PreparedRequest) -> Any:
            t0 = perf_counter()
            had_err = False
            resp: Any = None
            try:
                resp = fn(req)
                return resp
            except Exception:
                had_err = True
                raise
            finally:
                dt_ms = (perf_counter() - t0) * 1000.0
                usage = resp.get("usage", {}) if isinstance(resp, dict) else {}
                telemetry.record(
                    req.model,
                    latency_ms=dt_ms,
                    prompt_tokens=int(usage.get("prompt_tokens") or 0),
                    cached_tokens=int(usage.get("cached_tokens") or 0),
                    had_error=had_err,
                )

        return _tracked

    if custom_llm is not None:
        sig = inspect.signature(custom_llm)
        positional = [
            p for p in sig.parameters.values()
            if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
        ]
        has_varargs = any(p.kind == inspect.Parameter.VAR_POSITIONAL for p in sig.parameters.values())
        has_varkw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values())
        param_names = set(sig.parameters.keys())

        def _custom_adapter(req: PreparedRequest) -> Any:
            if len(positional) == 1 and not has_varargs and "messages" not in param_names:
                return custom_llm(req)
            kwargs: dict[str, Any] = {}
            if "effort" in param_names or has_varkw:
                kwargs["effort"] = req.effort
            return custom_llm(req.model, req.messages, req.tools, **kwargs)

        return _wrap_with_telemetry(_custom_adapter)

    def _http_adapter(req: PreparedRequest) -> dict[str, Any]:
        cfg = model_registry.get(req.model) or parse_model_spec(req.model)
        if cfg.resolved_protocol == "anthropic":
            return _call_anthropic_protocol(cfg, req.messages, req.tools, req.effort)
        if cfg.resolved_protocol == "openai_responses":
            return _call_openai_responses_protocol(cfg, req.messages, req.tools, req.effort)
        return _call_openai_protocol(cfg, req.messages, req.tools, req.effort)

    return _wrap_with_telemetry(_http_adapter)


def model(
    id: str,
    *,
    tier: str | None = None,
    effort: str | None = None,
    base_url: str | None = None,
    api_key: str | None = None,
    protocol: str = "auto",
    headers: dict[str, str] | None = None,
    timeout: float = 120.0,
    cached_input_per_m: float | None = None,
    cache_write_per_m: float | None = None,
    output_per_m: float | None = None,
    tool_use_score: float | None = None,
    reasoning_score: float | None = None,
    kb_score: float | None = None,
) -> Model:
    """Create a vendor-agnostic BYOM `Model` specification (`tier`: 'basic' | 'standard' | 'advanced')."""
    return Model(
        id=id,
        tier=tier,
        effort=effort,
        base_url=base_url,
        api_key=api_key,
        protocol=protocol,
        headers=dict(headers or {}),
        timeout=timeout,
        cached_input_per_m=cached_input_per_m,
        cache_write_per_m=cache_write_per_m,
        output_per_m=output_per_m,
        tool_use_score=tool_use_score,
        reasoning_score=reasoning_score,
        kb_score=kb_score,
    )


__all__ = [
    "MODEL_CATALOG",
    "Model",
    "ModelProfile",
    "ModelTelemetry",
    "list_builtin_models",
    "lookup_builtin_profile",
    "make_universal_runner",
    "model",
    "parse_model_spec",
]
