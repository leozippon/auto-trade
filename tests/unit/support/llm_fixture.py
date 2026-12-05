"""Doubles for the model gateway: a transport and a scripted gateway."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence

from autotrade.environment.llm.model_profiles import LOCAL_QWEN_MODEL
from autotrade.environment.llm.proxy import ChatMessage, ProviderResponse


class FakeTransport:
    """Answers each ``post`` with the next outcome -- raised when it is an
    exception, returned when it is bytes, encoded as JSON otherwise -- and
    records every request as ``(url, headers, body, timeout)``."""

    def __init__(self, outcomes) -> None:
        self.outcomes = list(outcomes)
        self.requests: list[tuple[str, dict[str, str], dict[str, object], float]] = []

    @property
    def urls(self) -> list[str]:
        return [request[0] for request in self.requests]

    @property
    def headers(self) -> list[dict[str, str]]:
        return [request[1] for request in self.requests]

    @property
    def bodies(self) -> list[dict[str, object]]:
        return [request[2] for request in self.requests]

    def post(self, url, headers, body, timeout):
        self.requests.append((url, dict(headers), json.loads(body), timeout))
        outcome = self.outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome if isinstance(outcome, bytes) else json.dumps(outcome).encode()


class ScriptedLLM:
    """A gateway answering each call with the next scripted response and
    recording the request. It names the free local catalog model, so the
    session's spend cap prices it like any gateway."""

    provider = "scripted"
    model = LOCAL_QWEN_MODEL

    def __init__(
        self,
        responses: Sequence[ProviderResponse],
        *,
        context_window_tokens: int | None = None,
    ) -> None:
        self._responses = list(responses)
        self.calls: list[dict[str, object]] = []
        self.context_window_tokens = context_window_tokens

    def complete(
        self,
        messages: Sequence[ChatMessage],
        *,
        tools: Sequence[Mapping[str, object]] = (),
        tool_choice: str | Mapping[str, object] = "auto",
        max_tokens: int | None = None,
    ) -> ProviderResponse:
        self.calls.append(
            {
                "messages": tuple(messages),
                "tools": tuple(dict(item) for item in tools),
                "tool_choice": tool_choice,
                "max_tokens": max_tokens,
            }
        )
        if not self._responses:
            raise RuntimeError("ScriptedLLM has no response remaining")
        return self._responses.pop(0)
