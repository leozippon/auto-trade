"""Tool doubles and builders for the session-runner and sub-agent tests.

The research session ends through ``test`` (``pipelines/session_tools``),
whose real body replays a candidate; these tests are about the runner, so
``TerminalTool`` stands in: it ends the session with the node it is given and
refuses nothing, exactly the surface the runner's terminal rules read.
``make_runner`` and ``make_engine`` build a session runner and a sub-agent
engine over scripted replies, with the budgets the tests share
(``session_config``, ``session_meter``, ``subagent_config``): the pipeline
hands every session its experiment's own, so the classes carry none.
"""

from __future__ import annotations

import json
import tempfile
import threading
from collections.abc import Iterable, Mapping
from pathlib import Path
from types import SimpleNamespace

from autotrade.agent.compact import ContextCompactor
from autotrade.agent.experiment_facts import build_experiment_facts
from autotrade.agent.runner import AgentSessionConfig, AgentSessionRunner
from autotrade.agent.subagent import SubAgentConfig, SubAgentEngine
from autotrade.environment.broker import BrokerProfile
from autotrade.environment.data.snapshot_config import SnapshotConfig
from autotrade.environment.identity import AgentRefStore
from autotrade.environment.llm import (
    MIN_CONTEXT_WINDOW_MAX_OUTPUT_TOKENS,
    LLMProxy,
    ProviderResponse,
    ToolCall,
)
from autotrade.environment.step_tree import StepTree
from autotrade.environment.time_budget import InferenceTimeBudget
from autotrade.environment.tools.base import ToolRegistry, ToolResult, ToolSpec
from autotrade.pipelines.config import (
    WORKSPACE_STORAGE_ALLOWANCE_BYTES,
    AcceptanceRules,
)
from autotrade.pipelines.research_session import (
    SessionBudgetLLM,
    SessionCallBudget,
    acceptance_facts,
    research_geometry_record,
)
from tests.unit.support.llm_fixture import ScriptedLLM


class TerminalTool:
    spec = ToolSpec(
        "test",
        "terminal tool double: ends the session with the candidate it is given",
        {"type": "object", "properties": {}, "required": [], "additionalProperties": True},
        mutating=True,
    )

    def __init__(self, tree: StepTree | None = None) -> None:
        self.tree = tree
        self.calls: list[Mapping[str, object]] = []

    def invoke(self, arguments: Mapping[str, object]) -> ToolResult:
        self.calls.append(dict(arguments))
        node_id = str(arguments.get("candidate") or arguments.get("node_id") or "")
        if self.tree is not None and node_id:
            self.tree.set_position(node_id)
        return ToolResult(
            True,
            value={
                "status": "step_recorded",
                "outcome": "completed",
                "candidate": {"node_id": node_id},
            },
            finish=True,
        )


class DeclaredReadOnlyShell:
    """A ``shell`` that declares itself non-mutating and records its calls."""

    spec = ToolSpec(
        "shell",
        "Test-only shell declared non-mutating.",
        {
            "type": "object",
            "properties": {"argv": {"type": "array", "items": {"type": "string"}}},
            "required": ["argv"],
            "additionalProperties": False,
        },
    )

    def __init__(self) -> None:
        self.calls: list[Mapping[str, object]] = []

    def invoke(self, arguments: Mapping[str, object]) -> ToolResult:
        self.calls.append(arguments)
        return ToolResult(True, value={"stdout": "ok"})


def _scripted(responses: tuple[ProviderResponse, ...], llm: LLMProxy | None) -> LLMProxy:
    if llm is None:
        return ScriptedLLM(list(responses))
    if responses:
        raise TypeError("pass scripted responses or an llm, not both")
    return llm


def session_config(**budgets: object) -> AgentSessionConfig:
    """A session's budgets, roomy enough that a test meets only the one it
    names: a ten-minute wrap-up, replies up to the narrowest catalog model's
    limit."""
    values: dict[str, object] = {
        "deadline_grace_seconds": 600.0,
        "max_response_tokens": MIN_CONTEXT_WINDOW_MAX_OUTPUT_TOKENS,
    }
    return AgentSessionConfig(**{**values, **budgets})  # type: ignore[arg-type]


def session_meter(
    max_calls: int = 200, *, time_budget: InferenceTimeBudget | None = None
) -> SessionCallBudget:
    """A session's shared call and spend meter: 200 calls in twenty minutes
    unless named. It counts what goes through a ``SessionBudgetLLM`` bound to
    it: a test about the call budget wraps its gateways and hands the runner
    the same meter; any other runner gets one nothing claims from."""
    return SessionCallBudget(
        max_calls=max_calls,
        time_budget=time_budget or InferenceTimeBudget(duration_seconds=1_200.0),
    )


def silent_compactor(meter: SessionCallBudget) -> ContextCompactor:
    """A default-configured compactor on ``meter`` whose model has no reply:
    what a runner or an engine gets from these builders, because a test about
    compaction brings its own."""
    return ContextCompactor(SessionBudgetLLM(ScriptedLLM([]), budget=meter, role="compact"))


def subagent_config(**limits: object) -> SubAgentConfig:
    """A sub-agent engine's limits: replies up to the narrowest catalog
    model's limit, the engine's own turn budget and pool width unless named."""
    return SubAgentConfig(**{"max_tokens": MIN_CONTEXT_WINDOW_MAX_OUTPUT_TOKENS, **limits})  # type: ignore[arg-type]


def make_runner(
    *responses: ProviderResponse,
    llm: LLMProxy | None = None,
    tools: Iterable[object] = (),
    system_prompt: str = "research",
    config: AgentSessionConfig | None = None,
    **kwargs: object,
) -> AgentSessionRunner:
    """A session runner over ``responses`` (or ``llm``) and ``tools`` under
    ``config`` (``session_config()`` unless given). The session's clock is
    ``time_budget``, else its ``subagent`` engine's, else twenty minutes.
    Unless given, ``session_budget`` is a ``session_meter()`` on that clock
    and ``compactor`` a ``silent_compactor`` on the meter. Any other keyword
    goes to ``AgentSessionRunner`` unchanged."""
    time_budget = kwargs.pop("time_budget", None) or getattr(
        kwargs.get("subagent"), "time_budget", None
    )
    meter = kwargs.pop("session_budget", None) or session_meter(time_budget=time_budget)  # type: ignore[arg-type]
    compactor = kwargs.pop("compactor", None) or silent_compactor(meter)  # type: ignore[arg-type]
    return AgentSessionRunner(
        llm=_scripted(responses, llm),
        tools=ToolRegistry(list(tools)),
        system_prompt=system_prompt,
        config=config or session_config(),
        session_budget=meter,  # type: ignore[arg-type]
        time_budget=time_budget or meter.time_budget,  # type: ignore[arg-type,union-attr]
        compactor=compactor,  # type: ignore[arg-type]
        **kwargs,  # type: ignore[arg-type]
    )


def make_engine(
    *responses: ProviderResponse,
    llm: LLMProxy | None = None,
    tools: Iterable[object] | None = None,
    config: SubAgentConfig | None = None,
    **kwargs: object,
) -> SubAgentEngine:
    """A sub-agent engine over ``responses`` (or ``llm``) under ``config``
    (``subagent_config()`` unless given) whose tools default to one
    ``DeclaredReadOnlyShell``. The children's clock is ``time_budget``, else
    the ``compactor``'s, else twenty minutes; unless given, ``compactor`` is a
    ``silent_compactor`` on that clock. A test whose gateways share a meter
    hands in a compactor on the same meter. Any other keyword goes to
    ``SubAgentEngine`` unchanged."""
    time_budget = kwargs.pop("time_budget", None)
    compactor = kwargs.pop("compactor", None) or silent_compactor(
        session_meter(time_budget=time_budget)  # type: ignore[arg-type]
    )
    return SubAgentEngine(
        llm=_scripted(responses, llm),
        tools=ToolRegistry([DeclaredReadOnlyShell()] if tools is None else list(tools)),
        config=config or subagent_config(),
        time_budget=time_budget or compactor.session_time_budget,  # type: ignore[arg-type,union-attr]
        compactor=compactor,  # type: ignore[arg-type]
        **kwargs,  # type: ignore[arg-type]
    )


def shell_turns(count: int, *, prefix: str = "s") -> list[ProviderResponse]:
    return [
        ProviderResponse(tool_calls=(ToolCall(f"{prefix}{index}", "shell", {"argv": ["rg", str(index)]}),))
        for index in range(count)
    ]


# Every budget a research run manifest carries
# (``research_session.session_manifest_record``), at a current round's values.
RUN_BUDGETS: dict[str, object] = {
    "validates_per_step": 6,
    "max_null_controls": 36,
    "max_llm_calls": 19200,
    "max_api_spend_usd": 150.0,
    "deadline_seconds": 604800.0,
    "deadline_grace_seconds": 600.0,
    "strategy_inference_timeout_seconds": 900.0,
    "strategy_fit_timeout_seconds": 7200.0,
    "strategy_gpu_count": 0,
    "strategy_cpus": 8.0,
    "strategy_memory_bytes": 64 * 1024**3,
    "strategy_state_disk_bytes": 64 * 1024**3,
    "batch_validate_max_concurrency": 3,
    "workspace_storage_bytes": WORKSPACE_STORAGE_ALLOWANCE_BYTES,
}


# The compaction block a session's facts carry, at a current round's values.
CONTEXT_COMPACTION_FACTS: dict[str, object] = {
    "enabled": True,
    "token_threshold": 863_808,
    "max_calls": 10,
}


def run_facts(
    *,
    data_summary: dict[str, object] | None = None,
    acceptance_rules: dict[str, object] | None = None,
    **manifest_overrides: object,
) -> dict[str, object]:
    """A research session's run facts over a complete manifest: four research
    years to 2025-06-30 and one validation year after them, ``RUN_BUDGETS``
    and the acceptance facts of its rules unless ``acceptance_rules`` names
    others. A keyword replaces that manifest key whole."""

    years = [
        SimpleNamespace(label=f"Y{index}", start=f"{2020 + index}0701", end=f"{2021 + index}0630")
        for index in range(1, 6)
    ]
    rules = AcceptanceRules(alpha=0.05, research_years=4, validates_per_step=6).to_record()
    manifest: dict[str, object] = {
        "experiment_id": "exp",
        "run_id": "run_x",
        "epoch_id": "research",
        "fold_id": "s4",
        "kind": "research",
        "research": research_geometry_record(
            years, research_years=4, test_step_months=3, steps_tested=0, window_months=24
        ),
        "schedule": {"period": "day", "inference_time": "08:30"},
        "snapshot_config": SnapshotConfig().to_record(),
        "benchmark_index": "000300.SH",
        "broker_profile": BrokerProfile().to_record(),
        "acceptance_rules": rules,
        "budgets": dict(RUN_BUDGETS),
    }
    manifest.update(manifest_overrides)
    with tempfile.TemporaryDirectory() as tmp:
        return build_experiment_facts(
            manifest=manifest,
            ref_store=AgentRefStore(Path(tmp) / "experiment"),
            data_summary=data_summary,
            acceptance_rules=(
                acceptance_facts(manifest) if acceptance_rules is None else acceptance_rules
            ),
            context_compaction=CONTEXT_COMPACTION_FACTS,
            model_artifacts_empty=True,
        )


def prompt_facts(prompt: str) -> dict:
    """The run-facts JSON block the preview embeds in the system prompt."""
    body = prompt.split("```json\n", 1)[1].split("\n```", 1)[0]
    return json.loads(body)


class FakeClock:
    def __init__(self, value: float = 100.0) -> None:
        self.value = value
        self._lock = threading.Lock()

    def __call__(self) -> float:
        with self._lock:
            return self.value

    def advance(self, seconds: float) -> None:
        with self._lock:
            self.value += seconds
