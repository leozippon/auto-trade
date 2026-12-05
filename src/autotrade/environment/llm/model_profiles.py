"""Single model catalog and secure gateway factory for host-side LLM roles."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import cast

from autotrade.common.env import env_value

from . import lighting as _lighting
from .openai_compatible import (
    OpenAICompatibleConfig,
    OpenAICompatibleProxy,
)
from .pricing import FREE, TokenPrices
from .proxy import LLMProxy

LOCAL_QWEN_MODEL = "qwen-3.8-27b-fp8"
MODEL_CHOICES = (LOCAL_QWEN_MODEL, *_lighting.MODEL_CHOICES)


@dataclass(frozen=True)
class ModelProfile:
    provider: str
    api_key_env: str
    base_url_env: str | None
    default_base_url: str
    request_dialect: str
    # List prices the session's API spend cap charges (``pricing``); FREE
    # only for the locally served model.
    prices: TokenPrices
    # The longest reply one request may ask for, thinking tokens included:
    # the model's own maximum, unless a comment at the profile says
    # otherwise. A research session's conversations ask for exactly this
    # (``worker.LLMWorkerSettings.max_tokens_for``), so the host never cuts a
    # long answer short of what the model can give; the gateway lowers it per
    # request to what the window leaves beside the prompt.
    max_output_tokens: int
    context_window_tokens: int | None = None
    # Whether the output counts against ``context_window_tokens``: True where
    # the engine bounds prompt plus output by the window (the OpenAI-style
    # Responses and Chat models, DeepSeek, MiMo, the local vLLM), False where
    # the window bounds the prompt alone and ``max_output_tokens`` the output
    # (Gemini). Compaction thresholds and request pre-flight both read it.
    output_shares_context_window: bool = True


_VLLM_PROFILE = ModelProfile(
    provider="vllm",
    api_key_env="VLLM_API_KEY",
    base_url_env="VLLM_BASE_URL",
    default_base_url="http://127.0.0.1:8011/v1",
    request_dialect="vllm-qwen",
    prices=FREE,
    context_window_tokens=262_144,
    # The host's choice, not the model's: vLLM bounds prompt plus output by
    # the window and sets no output ceiling of its own, so the model's
    # maximum reply is the whole window, which would leave no room for a
    # prompt. 65,536 keeps 262,144 − 65,536 − 8,192 = 188,416 tokens for the
    # conversation before it compacts (``worker.COMPACTION_SAFETY_MARGIN_TOKENS``).
    max_output_tokens=65_536,
)
_LIGHTING_PROFILES = {
    model: ModelProfile(
        provider="lighting",
        api_key_env=_lighting.API_KEY_ENV,
        base_url_env=_lighting.BASE_URL_ENV,
        default_base_url=_lighting.DEFAULT_BASE_URL,
        request_dialect=dialect,
        prices=prices,
        context_window_tokens=context_window,
        max_output_tokens=max_output,
        output_shares_context_window=model not in _lighting.INPUT_ONLY_WINDOW_MODELS,
    )
    for model, dialect, context_window, max_output, prices in _lighting.MODEL_PROFILES
}

_PROFILES = (_VLLM_PROFILE, *_LIGHTING_PROFILES.values())

# The catalog model with the narrowest window (the local Qwen). A session
# assembled without the worker's per-role settings (tests) knows no model, so
# it takes this one's reply limit and a compaction threshold derived from its
# window; the worker replaces both with each role's own once the roles are
# resolved.
_NARROWEST_PROFILE = min(
    (profile for profile in _PROFILES if profile.context_window_tokens is not None),
    key=lambda profile: cast(int, profile.context_window_tokens),
)
MIN_CONTEXT_WINDOW_TOKENS = cast(int, _NARROWEST_PROFILE.context_window_tokens)
MIN_CONTEXT_WINDOW_MAX_OUTPUT_TOKENS = _NARROWEST_PROFILE.max_output_tokens

# Transient provider failures (HTTP 429/500/503, transport timeouts, an empty
# or cut-off stream) are retried until the logical call's hard deadline, with
# exponential backoff from this base: 2 s, 4 s, 8 s ... up to
# ``RETRY_BACKOFF_CAP_SECONDS``. The context-overflow shrink path is not a
# transient error and never waits.
DEFAULT_LLM_RETRY_BACKOFF_SECONDS = 2.0


# An experiment's ``llm_key``: which relay credential its calls start on
# (``lighting.LLM_KEY_ENVS``). The local model has one key, so only
# ``primary`` applies to it.
LLM_KEYS = tuple(_lighting.LLM_KEY_ENVS)


def _api_key(key_env: str, model: str, env_file: str | Path, *, required: bool) -> str:
    """Resolve a credential from a name a trusted profile fixes."""

    key = env_value(key_env, env_file)
    if key or not required:
        return key
    raise ValueError(
        f"model {model} requires an API key: set {key_env} in the "
        f"environment or {env_file}"
    )


def gateway_env_names() -> tuple[str, ...]:
    """Every environment key a role gateway reads, each once: the profiles'
    credentials and endpoints and the relay's alternate key."""

    names = [_lighting.API_KEY_ALT_ENV]
    for profile in _PROFILES:
        names += [profile.api_key_env, profile.base_url_env or ""]
    return tuple(dict.fromkeys(name for name in names if name))


def model_profile(model: str) -> ModelProfile:
    if model == LOCAL_QWEN_MODEL:
        return _VLLM_PROFILE
    if model in _LIGHTING_PROFILES:
        return _LIGHTING_PROFILES[model]
    raise ValueError(
        f"unsupported model {model!r}; the catalog has {', '.join(MODEL_CHOICES)}"
    )


def token_prices(model: str) -> TokenPrices:
    """The list prices one role gateway's calls are charged at.

    Keyed on the gateway's configured catalog model, never on the model id a
    response reports. A gateway outside the catalog has no price and is
    refused, so no model call runs unmetered.
    """

    return model_profile(model).prices


def effective_max_output_tokens(model: str, requested: int | None) -> int:
    """Apply the trusted model profile's per-generation output ceiling; None
    asks for the ceiling itself."""

    limit = model_profile(model).max_output_tokens
    if requested is None:
        return limit
    if isinstance(requested, bool) or not isinstance(requested, int) or requested <= 0:
        raise ValueError("requested output tokens must be a positive integer")
    return min(requested, limit)


def build_model_gateway(
    model: str,
    *,
    env_file: str | Path = ".env",
    timeout_seconds: float = 600.0,
    retry_transient: bool = True,
    retry_backoff_seconds: float = DEFAULT_LLM_RETRY_BACKOFF_SECONDS,
    max_tokens: int = 1_200,
    temperature: float = 0.0,
    thinking_enabled: bool = False,
    reasoning_effort: str | None = None,
    conversation_log_dir: str | Path | None = "data/llm_conversations",
    require_credentials: bool = True,
    llm_key: str = "primary",
) -> LLMProxy:
    """Build one role gateway from a catalog model name.

    Endpoint and credential environment keys are fixed by the trusted model
    profile for every provider; neither can be supplied by experiment
    parameters, so no configuration can point the Authorization header at a
    secret the profile did not name. ``llm_key`` only chooses which of the
    relay's two fixed keys a relay gateway starts on; the local model
    refuses ``alternate``, having one key.
    """

    profile = model_profile(model)
    if llm_key not in LLM_KEYS:
        raise ValueError(f"llm_key must be one of {', '.join(LLM_KEYS)}, got {llm_key!r}")
    if llm_key != "primary" and profile.provider != "lighting":
        raise ValueError(
            f"llm_key {llm_key} chooses the relay's key, and model {model} is "
            f"served by {profile.provider}, which has one"
        )
    effective_max_tokens = effective_max_output_tokens(model, max_tokens)
    key_env = (
        _lighting.LLM_KEY_ENVS[llm_key]
        if profile.provider == "lighting"
        else profile.api_key_env
    )
    key = _api_key(key_env, model, env_file, required=require_credentials) or "preflight"
    base_url = (
        env_value(profile.base_url_env, env_file)
        if profile.base_url_env is not None
        else ""
    ) or profile.default_base_url
    if profile.provider == "lighting":
        return _lighting.build_gateway(
            profile=profile,
            model=model,
            api_key=key,
            base_url=base_url,
            env_file=env_file,
            timeout_seconds=timeout_seconds,
            retry_transient=retry_transient,
            retry_backoff_seconds=retry_backoff_seconds,
            max_tokens=effective_max_tokens,
            temperature=temperature,
            thinking_enabled=thinking_enabled,
            reasoning_effort=reasoning_effort,
            conversation_log_dir=conversation_log_dir,
            llm_key=llm_key,
        )
    return cast(
        LLMProxy,
        OpenAICompatibleProxy(
            OpenAICompatibleConfig(
                api_key=key,
                provider=profile.provider,
                model=model,
                base_url=base_url,
                request_dialect=profile.request_dialect,
                timeout_seconds=timeout_seconds,
                retry_transient=retry_transient,
                retry_backoff_seconds=retry_backoff_seconds,
                max_tokens=effective_max_tokens,
                max_output_tokens=profile.max_output_tokens,
                temperature=temperature,
                thinking_enabled=thinking_enabled,
                reasoning_effort=reasoning_effort,
                conversation_log_dir=conversation_log_dir,
                context_window_tokens=profile.context_window_tokens,
                output_shares_context_window=profile.output_shares_context_window,
            )
        ),
    )


__all__ = [
    "DEFAULT_LLM_RETRY_BACKOFF_SECONDS",
    "LLM_KEYS",
    "LOCAL_QWEN_MODEL",
    "MIN_CONTEXT_WINDOW_MAX_OUTPUT_TOKENS",
    "MIN_CONTEXT_WINDOW_TOKENS",
    "MODEL_CHOICES",
    "ModelProfile",
    "build_model_gateway",
    "effective_max_output_tokens",
    "gateway_env_names",
    "model_profile",
    "token_prices",
]
