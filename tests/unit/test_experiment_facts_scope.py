"""The run facts a session is told: values and structured definitions --
the research geometry with its research years, the budgets, the
decision-input windows, the universe screen and the call schedule -- with
every date after research end absent and none of the rules the system prompt
or a tool description states repeated as prose."""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

import pytest

from autotrade.agent.experiment_facts import (
    SEARCH_ROOT_SHELL_NOTE,
    build_experiment_facts,
)
from autotrade.agent.prompts import (
    PROTOCOL_INSTRUCTION,
    SESSION_BUDGET_ORIENTATION_BULLET,
    SESSION_GPU_ORIENTATION_BULLET,
    build_run_section,
    build_system_prompt,
    chinese_duration,
)
from autotrade.environment.broker import BrokerProfile
from autotrade.environment.data.snapshot_config import SnapshotConfig
from autotrade.environment.identity import AgentRefStore
from autotrade.environment.runtime import RunManifest
from autotrade.environment.sandbox import SandboxSpec
from autotrade.pipelines.research_session import acceptance_facts
from tests.unit.support.acceptance_fixture import REQUIRED_RULES
from tests.unit.support.agent_fixture import (
    CONTEXT_COMPACTION_FACTS,
    RUN_BUDGETS,
    run_facts,
)


def _data_summary(rows: dict[str, int]) -> dict[str, object]:
    """A snapshot view whose files carry the given row counts."""

    return {
        "views": {
            "snapshot": {
                "mount_path": "/mnt/snapshot",
                "files": [
                    {"path": name, "mount_path": f"/mnt/snapshot/{name}", "rows": count}
                    for name, count in rows.items()
                ],
            }
        }
    }


def test_the_session_facts_hold_values_and_leave_the_prompts_prose_out() -> None:
    """The process, the hidden periods, the failure causes, the clock pauses
    and the batch's clock scaling are the system prompt's and the tool
    descriptions'; the facts carry no second copy of them, and no date after
    the validation years."""

    facts = run_facts(
        budgets={**CONTAINER, "deadline_seconds": 43800.0, "batch_validate_max_concurrency": 3}
    )
    assert "research_scope" not in facts
    # The data view is the run section's, the strategy's read roots the
    # contract README's, the earlier Validations the Step tree's, and the
    # session ref rides in every node id.
    for absent in ("visibility_policy", "experiment"):
        assert absent not in facts
    assert set(facts["identity"]) <= {"experiment_id", "run_id"}
    # The budgets are numbers and the compaction map, never a sentence.
    budgets = facts["budgets"]
    assert budgets["batch_validate_max_concurrency"] == 3
    assert not [key for key, value in budgets.items() if isinstance(value, str)]
    rendered = json.dumps(facts, ensure_ascii=False)
    for later in ("2027", "202607", "2026-07"):
        assert later not in rendered
    assert '"s4"' not in rendered


def test_the_geometry_fact_lists_the_research_years_alone() -> None:
    """The validation years reach the session as ``validation_period`` and
    through ``test``; the facts' ``years`` are the years ``validate`` can
    replay, which the run section counts, while the manifest keeps every year."""

    from types import SimpleNamespace

    from autotrade.pipelines.config import AcceptanceRules
    from autotrade.pipelines.research_session import research_geometry_record

    years = [
        SimpleNamespace(label=f"Y{index}", start=f"{2014 + index}0701", end=f"{2015 + index}0630")
        for index in range(1, 6)
    ]
    record = research_geometry_record(
        years, research_years=3, test_step_months=3, steps_tested=0, window_months=24
    )
    assert [year["label"] for year in record["years"]] == ["Y1", "Y2", "Y3", "Y4", "Y5"]
    rules = AcceptanceRules(alpha=0.05, research_years=3).to_record()
    facts = run_facts(
        research=record,
        acceptance_rules=acceptance_facts({"acceptance_rules": rules, "research": record}),
    )
    geometry = facts["research_geometry"]
    assert [year["label"] for year in geometry["years"]] == ["Y1", "Y2", "Y3"]
    assert geometry["validation_period"] == "20180701..20200630"
    assert "validation_note" not in geometry
    # Two validation years beyond the three research years set the threshold.
    rules = facts["artifact_contract"]["acceptance_rules"]
    assert rules["significance"]["threshold_over_validation_period"] == 1.163
    assert "- 研究年：3 个，20150701..20180630。" in build_run_section(facts)


# A research run's manifest: three research years to 2024-06-30, the
# validation year after them, a session started from an earlier node.
RESEARCH_MANIFEST = {
    "experiment_id": "exp",
    "run_id": "run_x",
    "epoch_id": "research",
    "fold_id": "research",
    "kind": "research",
    "research": {
        "decision_time": "2024-06-30T23:59:59+08:00",
        "input_window": "20220701..20240630",
        "research_period": "20210701..20240630",
        "test_horizon": "20240630",
        "validation_period": "20240701..20250630",
        "step": "quarter",
        "steps": 4,
        "steps_tested": 0,
        "years": [
            {"label": "Y1", "start": "20210701", "end": "20220630"},
            {"label": "Y2", "start": "20220701", "end": "20230630"},
            {"label": "Y3", "start": "20230701", "end": "20240630"},
        ],
        "spans": "full (every year), one year such as Y1, or contiguous years such as Y1..Y3",
    },
    "start": {"kind": "step_node", "node_id": "research__session_ref_x__run_ref_y__valid_003"},
    "experiment": {"validations_to_date": 5, "full_span_validations_to_date": 2},
    "snapshot_config": {
        "decision_windows": {
            "daily_months": 24,
            "fundamentals_months": 24,
            "events_months": 24,
            "macro_months": 24,
            "text_months": 24,
            "intraday_trade_days": 21,
        }
    },
    "acceptance_rules": dict(REQUIRED_RULES),
    "budgets": {**RUN_BUDGETS, "max_null_controls": 3, "deadline_seconds": 43800.0},
    "benchmark_index": "000300.SH",
    "broker_profile": BrokerProfile().to_record(),
}


def _research_facts(**kwargs: object) -> dict[str, object]:
    with tempfile.TemporaryDirectory() as tmp:
        return build_experiment_facts(
            manifest=RESEARCH_MANIFEST,
            ref_store=AgentRefStore(Path(tmp) / "experiment"),
            context_compaction=CONTEXT_COMPACTION_FACTS,
            model_artifacts_empty=True,
            acceptance_rules=acceptance_facts(RESEARCH_MANIFEST),
            **kwargs,
        )


def test_the_prompt_carries_the_research_geometry_but_no_later_date() -> None:
    facts = _research_facts(
        data_summary={"views": {"snapshot": {"mount_path": "/mnt/snapshot", "files": []}}}
    )
    prompt = build_system_prompt(experiment_facts=facts)
    assert facts["research_geometry"] == RESEARCH_MANIFEST["research"]
    # The run by its opaque reference, never its raw id.
    assert facts["identity"]["experiment_id"] == "exp"
    assert facts["identity"]["run_id"].startswith("run_ref_")
    # The periods after the validation year exist and are sealed: no date of them.
    for later in ("2025-07", "202507", "2026", "20260630", "20260930"):
        assert later not in prompt
    execution = facts["visible_timeline"]["execution_policy"]
    assert execution["strategy_clock"] == "configured_schedule_only"
    assert execution["historical_minutes_drive_strategy"] is False
    assert facts["broker_replay"]["missing_exact_price"] == "reject"


def test_no_fact_key_names_a_fold_a_parent_or_a_hidden_stage() -> None:
    facts = _research_facts()

    def keys(value):
        if isinstance(value, dict):
            for key, item in value.items():
                yield str(key)
                yield from keys(item)
        elif isinstance(value, list):
            for item in value:
                yield from keys(item)

    names = set(keys(facts))
    for retired in (
        "fold",
        "fold_period",
        "validation_periods",
        "parent",
        "parent_control_available",
        "confirmation_fold",
        "test_visible",
        "heldout_visible",
        "development_window",
        "max_backtests_per_fold",
        "max_steps",
    ):
        assert retired not in names
    assert "data_profile" not in facts
    assert "paths" not in facts


def test_run_manifest_public_view_keeps_research_keys_and_drops_the_rest() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        public_path = Path(tmp) / "artifacts" / "run_manifest.json"
        manifest = RunManifest.create(
            public_path,
            {
                **RESEARCH_MANIFEST,
                "test_decision_time": "2025-07-04T09:25:00+08:00",
                "snapshots": {
                    "decision_input": {"snapshot_id": "decision"},
                    "heldout_replay": {"snapshot_id": "heldout_replay"},
                },
                "experiment_parameters": {"heldout_end": "20260930"},
                "backtest_summaries": [
                    {"mode": "valid", "span": "Y2", "total_return": 0.1},
                    {"mode": "heldout", "total_return": 0.2},
                ],
            },
            ref_store=AgentRefStore(Path(tmp) / "experiment"),
        )

        public = json.loads(public_path.read_text(encoding="utf-8"))
        host = json.loads(manifest.host_path.read_text(encoding="utf-8"))

    assert "test_decision_time" not in public
    assert "experiment_parameters" not in public
    assert "heldout_replay" not in public["snapshots"]
    assert public["backtest_summaries"] == [{"mode": "valid", "span": "Y2", "total_return": 0.1}]
    for key in ("research", "start", "experiment", "budgets"):
        assert public[key] == RESEARCH_MANIFEST[key], key
    # The raw rules record (Paper's kill limits among it) stays host-side;
    # the session reads only the run fact derived from it.
    assert "acceptance_rules" not in public
    assert host["acceptance_rules"] == RESEARCH_MANIFEST["acceptance_rules"]
    # The raw session id never crosses, only its opaque ref.
    assert str(public["session_ref"]).startswith("session_ref_")
    assert host["fold_id"] == "research"
    assert host["experiment_parameters"]["heldout_end"] == "20260930"


def test_the_signal_screen_path_is_a_fact_only_where_the_mount_exists() -> None:
    manifest = {
        "kind": "research",
        "experiment_id": "exp",
        "run_id": "run_x",
        "benchmark_index": "000300.SH",
        "broker_profile": BrokerProfile().to_record(),
    }
    with tempfile.TemporaryDirectory() as tmp:
        store = AgentRefStore(Path(tmp) / "experiment")
        docker_facts = build_experiment_facts(
            manifest=manifest,
            ref_store=store,
            acceptance_rules={},
            context_compaction=CONTEXT_COMPACTION_FACTS,
            model_artifacts_empty=True,
            runtime_env={"mode": "docker"},
        )
        local_facts = build_experiment_facts(
            manifest=manifest,
            ref_store=store,
            acceptance_rules={},
            context_compaction=CONTEXT_COMPACTION_FACTS,
            model_artifacts_empty=True,
            runtime_env={"mode": "local"},
        )
    screen = docker_facts["source_refs"]["signal_screen_ref"]
    assert screen["path"] == "/mnt/tools/screen.py"
    # Sub-agents kept handing the bare path to read_file; the fact now carries
    # the argv contract and says which tools cannot open it.
    assert '["python", "/mnt/tools/screen.py", "--help"]' in screen["usage"]
    assert "shell only" in screen["usage"]
    assert "read_file" in screen["usage"]
    assert "signal_screen_ref" not in local_facts["source_refs"]


def test_a_screened_universe_and_a_monthly_cadence_are_stated_as_values() -> None:
    """The screen the decision view is built under is a fact only when the
    experiment sets one, as its active settings; the call schedule is the
    broker's ``schedule``."""

    assert "universe_screen" not in run_facts()["visible_timeline"]
    screened = SnapshotConfig(
        screen_exclude_st=True, screen_exclude_new_listed_days=180, screen_boards=("main",)
    ).to_record()
    facts = run_facts(
        snapshot_config=screened,
        schedule={"period": "month", "inference_time": "09:00"},
    )
    assert facts["visible_timeline"]["universe_screen"] == {
        "exclude_st": True,
        "exclude_new_listed_days": 180,
        "boards": ["main"],
    }
    assert facts["broker_replay"]["schedule"] == {"period": "month", "inference_time": "09:00"}


def test_the_session_deadline_names_the_wrap_up_grace_inside_it() -> None:
    """``deadline_seconds`` is main deadline PLUS grace.

    Without the split the session plans against a wall clock ten minutes later
    than the one its directive names and the one hard finalization uses.
    """

    budgets = run_facts(
        budgets={"deadline_seconds": 43800.0, "deadline_grace_seconds": 600.0}
    )["budgets"]
    assert budgets["deadline_seconds"] == 43800.0
    assert budgets["deadline_grace_seconds"] == 600.0


def test_the_facts_say_where_the_session_started() -> None:
    """The template and a handed-on node are both stated; a later session
    sees the node id its working copy was seeded from."""

    template = run_facts(start={"kind": "template", "template_ref": "agent_output_template"})
    assert template["artifact_contract"]["start"]["kind"] == "template"
    node = run_facts(
        start={"kind": "step_node", "node_id": "research__session_ref_a__run_ref_b__valid_002"},
    )
    assert node["artifact_contract"]["start"] == {
        "kind": "step_node",
        "node_id": "research__session_ref_a__run_ref_b__valid_002",
        "model_artifacts_empty": True,
    }


def test_the_session_is_told_which_index_it_is_measured_against() -> None:
    """``benchmark_index`` is the key a reference workspace reads instead of
    restating an index, and the regression caliber names the same one."""

    facts = run_facts(benchmark_index="000905.SH")
    assert facts["benchmark_index"] == "000905.SH"
    assert "中证500" in facts["regression_method"]
    assert "沪深300" in run_facts()["regression_method"]
    # Every run manifest states the index; one that does not is refused.
    with tempfile.TemporaryDirectory() as tmp, pytest.raises(KeyError, match="benchmark_index"):
        build_experiment_facts(
            manifest={"kind": "research", "broker_profile": BrokerProfile().to_record()},
            ref_store=AgentRefStore(Path(tmp) / "experiment"),
            acceptance_rules={},
            context_compaction=CONTEXT_COMPACTION_FACTS,
            model_artifacts_empty=True,
        )


def test_the_intraday_lookback_is_named_only_when_minutes_are_built() -> None:
    """Without minute bars the execution policy reports none available, so no
    minute lookback window may be advertised either."""

    timeline = run_facts()["visible_timeline"]
    assert "intraday_trade_days" not in timeline["snapshot_windows"]
    assert "decision_snapshot_intraday_lookback_trade_days" not in timeline
    assert timeline["execution_policy"]["historical_minutes_available"] is False

    with_minutes = run_facts(
        snapshot_config=SnapshotConfig(include_intraday=True).to_record()
    )["visible_timeline"]
    assert with_minutes["snapshot_windows"]["intraday_trade_days"] == 21
    assert with_minutes["decision_snapshot_intraday_lookback_trade_days"] == 21


def test_a_zero_row_domain_file_is_reported_as_unavailable() -> None:
    """A switched-off domain (minutes) and a domain with nothing in the visible
    window (the auction before 2025) are still written as zero-row Parquet
    files. Reading availability off file presence told the session it could
    price orders at an exact minute or at the auction, and every such order was
    rejected as ``missing_execution_price``."""

    empty = run_facts(
        data_summary=_data_summary(
            {
                "intraday_1min.parquet": 0,
                "auction.parquet": 0,
                "events.parquet": 13_770_524,
                "text_index.parquet": 0,
            }
        )
    )["visible_timeline"]["execution_policy"]
    assert empty["historical_minutes_available"] is False
    assert empty["auction_available"] is False
    assert empty["text_available"] is False
    # A populated domain in the same summary still reports available.
    assert empty["events_available"] is True

    populated = run_facts(
        data_summary=_data_summary(
            {"intraday_1min.parquet": 4_800_000, "auction.parquet": 5_067}
        )
    )["visible_timeline"]["execution_policy"]
    assert populated["historical_minutes_available"] is True
    assert populated["auction_available"] is True
    assert populated["events_available"] is False


def test_a_cpu_only_experiment_still_states_its_strategy_gpu_count() -> None:
    """0 is the answer "every formal replay runs on CPU", not a missing fact:
    dropping it would leave the session unable to tell a CPU-only experiment from an
    older manifest that never published the field."""

    budgets = run_facts(
        budgets={
            "strategy_fit_timeout_seconds": 3600.0,
            "strategy_gpu_count": 0,
        }
    )["budgets"]
    assert budgets["strategy_gpu_count"] == 0
    assert "strategy_gpu_count" not in run_facts(budgets={}).get("budgets", {})


# The strategy container's boundary as the run manifest carries it: the
# evaluator's own strategy SandboxConfig, which is the experiment's (``strategy_cpus``,
# ``strategy_memory``), here at the executor's defaults.
CONTAINER = {"strategy_cpus": 8.0, "strategy_memory_bytes": 32 * 1024**3}


def test_the_facts_publish_the_strategy_containers_cpu_quota_and_batch_width() -> None:
    """A session sizing its own thread pools must not have to guess.

    The formal strategy container is started with the experiment's CPU quota and has
    its OMP/MKL/OPENBLAS/NUMEXPR variables set from it; one session guessed half
    of it and lost two backtest slots to fit timeouts. The quota and how many
    replays a batch runs at once both come from the run manifest, which carries
    the evaluator's own limits and the experiment's own width, so neither fact can
    drift from what the containers get; a manifest without the quota states
    none rather than a guessed default.
    """

    budgets = run_facts(
        budgets={**CONTAINER, "strategy_cpus": 16.0, "batch_validate_max_concurrency": 5}
    )["budgets"]
    assert budgets["strategy_cpus"] == 16.0
    assert budgets["batch_validate_max_concurrency"] == 5
    assert "strategy_cpus" in build_system_prompt(experiment_facts=run_facts())
    assert "strategy_cpus" not in run_facts(budgets={}).get("budgets", {})


def test_the_facts_publish_the_strategy_containers_memory_ceiling() -> None:
    """The ceiling a fit is measured against, published in the replay's unit.

    An experiment extrapolated a 7.34 GiB fit, compared it against a ceiling it had
    guessed, concluded the replay was swapping and spent hours on it. The
    strategy container carries the same limit as the session Sandbox, and the
    fact states the experiment's ceiling in the unit a replay reports its measured
    peak in, so the comparison needs no extrapolation at all.
    """

    budgets = run_facts(budgets={**CONTAINER, "strategy_memory_bytes": 64 * 1024**3})["budgets"]
    assert budgets["strategy_memory_bytes"] == 64 * 1024**3
    # How to probe a batch before sending it is advice a pack may give, not a
    # run fact.
    assert "smoke_backtest_probe_note" not in budgets


def test_the_facts_place_every_read_root_in_the_shell_filesystem() -> None:
    """Root names are a tool convention, not paths.

    Two experiments read ``steps`` as a shell path, failed, and concluded the Step
    tree was invisible to ``shell``; it is mounted, under /mnt/artifacts. The
    fact states where each root really is, and that ``trace`` is the one with
    no path in the container.
    """

    note = run_facts()["runtime_tools"]["file_root_shell_paths"]
    assert note == SEARCH_ROOT_SHELL_NOTE
    for path in ("/mnt/artifacts/steps", "/mnt/snapshot", "/mnt/agent/workspace"):
        assert path in note
    assert "trace" in note


def test_the_sandbox_gpus_are_one_fact_and_steer_the_orientation() -> None:
    """A session on an A100 could learn the card model only through nvidia-smi,
    and the card sat idle while LightGBM trained on CPU. The Sandbox's cards are
    one fact, count and model read off its own spec; with cards the orientation
    carries one bullet that says what the cards are for and what counts as
    using them, and names no card; without any it carries none."""

    a100 = run_facts(
        sandbox_spec=SandboxSpec(gpu=(0,), gpu_count=1, gpu_name_filter="A100").to_record()
    )
    assert a100["runtime_tools"]["sandbox_gpus"] == "1 × A100"
    prompt = build_system_prompt(experiment_facts=a100)
    orientation = prompt[prompt.index("# 研究取向") : prompt.index("# 读数")]
    assert SESSION_GPU_ORIENTATION_BULLET.startswith("- GPU 留给需要它的方法：")
    assert "\n" not in SESSION_GPU_ORIENTATION_BULLET
    assert orientation.count("\n" + SESSION_GPU_ORIENTATION_BULLET + "\n") == 1
    assert "A100" not in orientation

    # gpu_count 0 is a spec without a GPU request (worker.resolve_worker_options).
    cpu = run_facts(sandbox_spec=SandboxSpec(gpu=None, gpu_count=0).to_record())
    assert cpu["runtime_tools"]["sandbox_gpus"] == "none"
    assert SESSION_GPU_ORIENTATION_BULLET not in build_system_prompt(experiment_facts=cpu)


def _orientation(facts: dict[str, object]) -> str:
    prompt = build_system_prompt(experiment_facts=facts)
    return prompt[prompt.index("# 研究取向") : prompt.index("# 读数")].rstrip()


def test_the_orientation_states_the_strategy_limits_as_timeouts() -> None:
    """Replay results report each call's seconds, and the owner does not want
    them read as a cost to cut: the orientation states the experiment's own
    per-decision and per-fit limits as timeouts against a runaway call, never as
    a daily allowance, so it never claims an hour the experiment does not grant.
    With cards it follows the GPU bullet."""

    def limits(inference: float, fit: float, **overrides: object) -> dict[str, object]:
        return run_facts(
            budgets={
                **RUN_BUDGETS,
                "strategy_inference_timeout_seconds": inference,
                "strategy_fit_timeout_seconds": fit,
            },
            **overrides,
        )

    hour = _orientation(limits(3600.0, 7200))
    assert hour.endswith(
        "\n- 策略单次调用的超时：每个决策日的 `generate_orders` 至少 1 小时，每次 `fit` 至少 2 小时"
        "（`budgets` 的两项）。它们只拦下失控的调用，不是每天的额度或目标；"
        "不必为省时间简化方法，复杂度由研究需要决定。"
    )
    assert hour.count("\n- ") == 3
    quarter = _orientation(limits(900, 5400))
    assert quarter.endswith(SESSION_BUDGET_ORIENTATION_BULLET.format(inference="15 分钟", fit="1 小时 30 分钟"))
    assert [chinese_duration(s) for s in (90, 360, 3661.0)] == ["1 分钟 30 秒", "6 分钟", "1 小时 1 分钟 1 秒"]

    # The bullet is the only line the limits add to the static part.
    stable = build_system_prompt(experiment_facts=limits(3600, 7200)).split("# 环境")[0]
    bullet = SESSION_BUDGET_ORIENTATION_BULLET.format(inference="1 小时", fit="2 小时")
    assert stable.replace("\n" + bullet, "", 1) == PROTOCOL_INSTRUCTION + "\n\n"

    gpu = SandboxSpec(gpu=(0,), gpu_count=1, gpu_name_filter="A100").to_record()
    lines = _orientation(limits(3600, 7200, sandbox_spec=gpu)).splitlines()
    assert lines[-2:] == [SESSION_GPU_ORIENTATION_BULLET, bullet]
    assert len(lines) == 5


def test_an_early_research_year_does_not_advertise_history_before_the_store() -> None:
    from types import SimpleNamespace

    from autotrade.pipelines.research_session import research_geometry_record

    record = research_geometry_record(
        [
            SimpleNamespace(label="Y1", start="20170701", end="20180630"),
            SimpleNamespace(label="Y2", start="20180701", end="20190630"),
        ],
        research_years=1,
        test_step_months=3,
        steps_tested=0,
        window_months=108,
    )
    # 108 months before 2017-06-30 is 2008-07-01. Daily bars start in 2010.
    assert record["years"][0]["input_window"] == "20100101..20170630"
    # The macro floor is stated only for the backfilled series it is true of.
    assert record["history_floors"] == {
        "daily": "20100101",
        "macro": dict.fromkeys(("index_daily", "index_dailybasic", "index_weight", "sw_daily"), "20140701"),
    }
    later = research_geometry_record(
        [
            SimpleNamespace(label="Y1", start="20220701", end="20230630"),
            SimpleNamespace(label="Y2", start="20230701", end="20240630"),
        ],
        research_years=1,
        test_step_months=3,
        steps_tested=0,
        window_months=24,
    )
    assert later["years"][0]["input_window"] == "20200701..20220630"


def test_the_session_view_stays_at_the_research_end_while_the_test_horizon_moves() -> None:
    """The geometry fact states one data view, the research year's end, at
    every attempt; only the record's test horizon follows the steps tested."""

    from types import SimpleNamespace

    from autotrade.pipelines.research_session import research_geometry_record

    def record(steps_tested: int) -> dict[str, object]:
        return research_geometry_record(
            [
                SimpleNamespace(label="Y1", start="20220701", end="20230630"),
                SimpleNamespace(label="Y2", start="20230701", end="20240630"),
            ],
            research_years=1,
            test_step_months=3,
            steps_tested=steps_tested,
            window_months=24,
        )

    opening, resumed = record(0), record(2)
    for geometry in (opening, resumed):
        assert (geometry["decision_time"], geometry["input_window"]) == (
            "2023-06-30T23:59:59+08:00",
            "20210701..20230630",
        )
        assert "past the research years is refused" in geometry["spans"]
    assert (opening["test_horizon"], opening["steps_tested"]) == ("20230630", 0)
    assert (resumed["test_horizon"], resumed["steps_tested"], resumed["steps"]) == ("20231231", 2, 4)
    with pytest.raises(ValueError, match=r"steps_tested must be 0\.\.4"):
        record(5)
