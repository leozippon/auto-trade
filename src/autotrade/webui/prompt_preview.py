"""Pre-session Prompt preview for the research session.

The console shows this text before the session starts, so it has to be the
prompt the session will actually receive rather than a second description of
it. Nothing here restates prompt text, budgets or contract wording: the
experiment is resolved by the worker's own ``load_worker_options`` over the
persisted parameters, the research window comes from the experiment's own
``ResearchGeometry``, the run manifest is built by the session's own
``session_manifest`` from the session's own budgets (``session_budgets``) and
GPU allocation (``session_sandbox_spec``), the Agent-visible facts are the
shared ``build_experiment_facts`` projection of it, and the text is rendered
by ``build_system_prompt``. A change to ``prompts.py``, to a budget default,
to the manifest or to the facts projection therefore reaches this preview
with no edit here.

Only what comes into existence when the session starts is unavailable: the run,
snapshot and conversation ids, the gateway's provider, the sandbox runtime
environment and which PIT files the session's snapshot will carry. Those
render as ``RUNTIME_PLACEHOLDER`` instead of being invented (the run id stays
out of the manifest, so no reference is minted for it).

A session that has started is not previewed. What it was started with is on
record, the ``session_start`` event of its first attempt's trace
(``traces.first_initial_prompt``), and that text is returned as recorded.
Assembling it again would present today's prompt code, defaults and repository
as what the Agent received then, and would need files a finished experiment
does not keep: its reference workspace may have left the repository with its
round, its view cache may be pruned.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from autotrade.agent.experiment_facts import build_experiment_facts
from autotrade.agent.prompts import SESSION_DEFAULT_INSTRUCTION, build_system_prompt
from autotrade.common.records import read_json_object
from autotrade.environment.identity import AgentRefStore
from autotrade.pipelines.config import BudgetUsed
from autotrade.pipelines.hitl_state import (
    CONTROL_NAME,
    HITL_DIR_NAME,
    SCHEDULE_NAME,
    read_control,
)

from .registry import read_ledger_records
from .traces import first_initial_prompt

if TYPE_CHECKING:
    from autotrade.environment.sandbox import SandboxConfig
    from autotrade.pipelines.worker import InteractiveWorkerOptions

# Marks a fact that exists only once the session starts. Short and unmistakable
# inside the facts JSON, and explained by PREVIEW_NOTE above the preview.
RUNTIME_PLACEHOLDER = "<runtime>"

PREVIEW_NOTE = (
    "预览走 worker 同一条装配链：hitl/params.json → load_worker_options → "
    "build_experiment_facts → build_system_prompt。"
    "只有会话启动时才产生的事实（run id、沙箱 runtime env、快照实际挂载的数据）"
    f"显示为 {RUNTIME_PLACEHOLDER}。"
)
RECORDED_NOTE = (
    "该会话已启动：以下是它首次启动（{started_at}）时实际收到的系统提示词与开局消息，"
    "取自当次 Trace 的 session_start 记录；不是按当前仓库重新装配的预览，草稿指令不在其中。"
    "之后每次续跑收到的内容记在各自的 Trace 里。"
)

_SYSTEM_BANNER = "======== 系统提示词（build_system_prompt）========"
_USER_BANNER = "======== 开局用户消息 ========"


def build_prompt_preview(
    experiment_dir: Path, session_key: str, directive: str, *, repo_root: Path
) -> dict[str, object]:
    """Raises KeyError for an unknown session and ValueError for the forward replay."""
    directory = Path(experiment_dir)
    # The same store a session projects its identities through, constructed
    # before anything else so a corrupt experiment fails here exactly as a real
    # session would.
    ref_store = AgentRefStore(directory)
    _require_research_session(directory, session_key)
    recorded = first_initial_prompt(directory)
    if recorded is not None:
        system, instruction = (message["content"] for message in recorded["messages"])  # type: ignore[attr-defined]
        return {
            "prompt": _render(system, instruction),
            "note": RECORDED_NOTE.format(started_at=recorded["started_at"]),
        }
    # Deferred: pulls the pipeline/worker stack, which the console only needs
    # when a researcher actually opens a preview.
    from autotrade.pipelines.worker import load_worker_options

    options = load_worker_options(directory, repo_root=repo_root)
    control = read_control(directory / HITL_DIR_NAME / CONTROL_NAME)
    context = _SessionContext(
        options=options,
        ref_store=ref_store,
        records=read_ledger_records(directory),
        session_key=session_key,
    )
    system = _research_prompt(
        context,
        directive=directive,
        resource_override=control.resource_overrides.get(session_key, {}),
        sandbox_gpu_count=control.gpu_counts.get(session_key),
    )
    return {"prompt": _render(system, SESSION_DEFAULT_INSTRUCTION), "note": PREVIEW_NOTE}


def _render(system: str, instruction: str) -> str:
    return f"{_SYSTEM_BANNER}\n{system}\n\n{_USER_BANNER}\n{instruction}"


@dataclass(frozen=True)
class _SessionContext:
    options: InteractiveWorkerOptions
    ref_store: AgentRefStore
    records: list[dict[str, object]]
    session_key: str

    @property
    def experiment(self):
        return self.options.experiment

    @property
    def strategy_sandbox(self) -> SandboxConfig:
        """The formal executor's strategy boundary (wall clocks, CPUs, memory),
        from the worker's own sandbox derivation rather than a second copy of
        the defaults."""
        from autotrade.pipelines.worker import (
            strategy_boundary,
            strategy_sandbox_from_spec,
        )

        return strategy_sandbox_from_spec(
            self.options.agent_sandbox,
            **strategy_boundary(self.experiment),
        )

    @property
    def context_compaction(self) -> dict[str, object] | None:
        llm = self.options.llm
        if llm is None:
            return None
        return {
            "enabled": llm.compact_enabled,
            "token_threshold": llm.compaction.token_threshold,
            "max_calls": llm.compaction.max_calls,
        }


def _research_prompt(
    context: _SessionContext,
    *,
    directive: str,
    resource_override: object,
    sandbox_gpu_count: int | None,
) -> str:
    from autotrade.pipelines.experiment import session_budgets
    from autotrade.pipelines.research_session import (
        acceptance_facts,
        session_fact_blocks,
        session_manifest,
        session_sandbox_spec,
    )

    config = context.experiment
    llm = context.options.llm
    agent_sandbox = context.options.agent_sandbox
    budgets = session_budgets(config, resource_override)
    # What a first attempt's run manifest holds: no steps, nothing used, and
    # no run id, so the facts mint no reference for one.
    manifest = session_manifest(
        experiment_id=config.experiment_id,
        session_key=context.session_key,
        run_id="",
        conversation_id=RUNTIME_PLACEHOLDER,
        provider=RUNTIME_PLACEHOLDER,
        model=llm.model if llm is not None else RUNTIME_PLACEHOLDER,
        subagent_provider=RUNTIME_PLACEHOLDER,
        subagent_model=llm.subagent_model if llm is not None else RUNTIME_PLACEHOLDER,
        years=config.geometry.research_years,
        window_months=config.window_months,
        steps_tested=0,
        benchmark_index=config.benchmark_index,
        snapshot_config=context.options.snapshot_config.to_record(),
        snapshot_id=RUNTIME_PLACEHOLDER,
        steps=(),
        modification_constraints=config.step_constraints,
        acceptance_rules=config.acceptance.to_record(),
        schedule=config.schedule,
        broker_profile=config.broker_profile,
        attempt=1,
        sandbox_spec=(
            session_sandbox_spec(agent_sandbox, sandbox_gpu_count)
            if agent_sandbox is not None
            else None
        ),
        research_directive=config.research_directive,
        max_llm_calls=budgets["max_llm_calls"],
        max_api_spend_usd=budgets["max_api_spend_usd"],
        deadline_seconds=budgets["deadline_seconds"],
        deadline_grace_seconds=budgets["deadline_grace_seconds"],
        max_null_controls=config.max_null_controls,
        batch_validate_max_concurrency=config.batch_validate_max_concurrency,
        strategy_sandbox=context.strategy_sandbox,
        used=BudgetUsed(),
    )
    # The blocks LLMResearchDeveloper._session_facts adds beside the shared
    # projection: the fixed workspace/boundary index.
    blocks = session_fact_blocks(Path("/nonexistent/prompt-preview-workspace"))
    if config.workspace_reference:
        blocks["workspace"]["refs"] = "refs/"  # type: ignore[index]
    facts: dict[str, object] = {
        **build_experiment_facts(
            manifest=manifest,
            ref_store=context.ref_store,
            max_llm_calls=int(budgets["max_llm_calls"]),
            context_compaction=context.context_compaction,
            model_artifacts_empty=True,
            acceptance_rules=acceptance_facts(manifest),
        ),
        **blocks,
    }
    _mark_runtime_only(facts)
    return build_system_prompt(
        experiment_facts=facts,
        exploration_directive=config.research_directive,
        session_directive=directive,
    )


def _require_research_session(experiment_dir: Path, session_key: str) -> None:
    schedule_plan = read_json_object(experiment_dir / HITL_DIR_NAME / SCHEDULE_NAME, missing_ok=True)
    raw_sessions = schedule_plan.get("sessions")
    sessions: list[object] = raw_sessions if isinstance(raw_sessions, list) else []
    for item in sessions:
        if not isinstance(item, dict) or str(item.get("session_key") or "") != session_key:
            continue
        if str(item.get("kind") or "") != "research":
            raise ValueError("the forward replay has no agent session or system prompt")
        return
    raise KeyError(f"unknown session: {session_key}")


def _mark_runtime_only(facts: dict[str, object]) -> None:
    identity = facts.get("identity")
    if isinstance(identity, dict):
        identity["run_id"] = RUNTIME_PLACEHOLDER
    timeline = facts.get("visible_timeline")
    policy = timeline.get("execution_policy") if isinstance(timeline, dict) else None
    if isinstance(policy, dict):
        # Which PIT files the session can read is a property of the snapshot the
        # host builds at session start, not of anything readable now.
        for key in (
            "historical_minutes_available",
            "auction_available",
            "events_available",
            "text_available",
        ):
            policy[key] = RUNTIME_PLACEHOLDER
