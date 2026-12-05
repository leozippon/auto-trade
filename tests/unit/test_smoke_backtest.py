"""``smoke_backtest``: the unofficial rehearsal that must not lie.

Seven of nine official backtests died on their first decision because each Fold
hand-rolled a shell smoke test against the flat frozen snapshot and a fake
account object. These tests pin the two properties that make the real tool worth
using instead: it runs the REAL replay path, and it stays outside every official
accounting surface.
"""

from __future__ import annotations

import json
from dataclasses import replace
from functools import partial
from pathlib import Path

import pandas as pd
import pytest

from autotrade.environment.artifacts import readonly_baseline
from autotrade.environment.broker import BrokerProfile
from autotrade.environment.broker_core import BOARDS
from autotrade.environment.data.contracts import DEFAULT_BENCHMARK_INDEX
from autotrade.environment.data.snapshot_config import SnapshotConfig
from autotrade.environment.strategy import StrategySchedule
from autotrade.environment.time_budget import InferenceTimeBudget
from autotrade.environment.tools.base import ToolError, ToolRegistry
from autotrade.environment.tools.modification_check import ModificationCheckTool
from autotrade.environment.tools.workspace import SafeWorkspace
from autotrade.pipelines.config import ReplaySpan, ResearchSessionRequest
from autotrade.pipelines.pit_backend import PITDailyEvaluationBackend
from autotrade.pipelines.session_tools import SMOKE_BACKTEST_MAX_DAYS, SmokeBacktestTool
from tests.unit.support import synthetic_experiment
from tests.unit.support.acceptance_fixture import RULES
from tests.unit.support.agent_fixture import FakeClock
from tests.unit.support.synthetic_experiment import (
    SyntheticPITProvider,
    decision_anchor,
    research_year_spans,
)

# The research year of the synthetic release (``RULES`` researches on one).
RESEARCH_START, RESEARCH_END = "20220701", "20230630"
DAYS = [day for day in synthetic_experiment.DAYS if RESEARCH_START <= day <= RESEARCH_END]

WORKING_STRATEGY = """def generate_orders(context):
    # The real ABI: AccountSnapshot is an object, not a mapping.
    cash = context.account.cash
    held = dict(context.account.positions)
    if cash <= 0 or held:
        return []
    return [{
        "symbol": "000001.SZ",
        "action": "buy",
        "quantity": 100,
        "execute_at": context.inference_at.replace(hour=15, minute=0).isoformat(),
    }]
"""

SUBSCRIPT_STRATEGY = """def generate_orders(context):
    cash = context.account["cash"]
    return []
"""

TEMPLATE_README = "# Strategy output contract\n\nRead-only template text.\n"


@pytest.fixture(scope="module")
def research_years(tmp_path_factory: pytest.TempPathFactory) -> tuple[ReplaySpan, ...]:
    """The synthetic PIT release's two years, prepared once: every rehearsal of
    this module replays the first through the real PIT backend."""

    provider = SyntheticPITProvider(
        experiment_dir=tmp_path_factory.mktemp("release"), config=SnapshotConfig()
    )
    return research_year_spans(provider)


@pytest.fixture
def smoke_tool(research_years: tuple[ReplaySpan, ...]):
    """``_tool`` over the prepared release: ``smoke_tool(root, strategy, ...)``."""

    return partial(_tool, years=research_years)


def _tool(
    root: Path,
    strategy: str,
    *,
    years: tuple[ReplaySpan, ...],
    check=None,
    evaluator=None,
    time_budget: InferenceTimeBudget | None = None,
) -> SmokeBacktestTool:
    output = root / "output"
    output.mkdir(parents=True)
    (output / "main.py").write_text(strategy, encoding="utf-8")
    (output / "README.md").write_text(TEMPLATE_README, encoding="utf-8")
    models = root / "models"
    models.mkdir()
    request = ResearchSessionRequest(
        experiment_id="exp",
        run_id="run_x",
        snapshot=years[0].snapshot,
        decision_time=decision_anchor(RESEARCH_END),
        years=years,
        validation=replace(years[1], label="validation"),
        window_months=24,
        max_llm_calls=200,
        deadline_seconds=1200.0,
        benchmark_index=DEFAULT_BENCHMARK_INDEX,
        acceptance_rules=RULES.to_record(),
    )
    seeded = readonly_baseline(output)
    return SmokeBacktestTool(
        request=request,
        # The workspace root holds output/ and models/, as in a session.
        workspace=SafeWorkspace(root),
        models_dir=models,
        modification_check_factory=(
            (lambda _directory: check)
            if check is not None
            else lambda directory: ModificationCheckTool(
                directory, models_dir=models, readonly_baseline=seeded
            )
        ),
        evaluator=evaluator
        or PITDailyEvaluationBackend(
            root / "results", execution_mode="trusted", benchmark_index=DEFAULT_BENCHMARK_INDEX
        ),
        schedule=StrategySchedule("day", "09:00"),
        broker_profile=BrokerProfile(initial_cash=100_000, permitted_boards=BOARDS),
        # Host-only in production; a sibling of the workspace here.
        scratch_root=root / "runtime" / "smoke",
        time_budget=time_budget or InferenceTimeBudget(duration_seconds=1200.0),
    )


def test_a_session_interrupt_aborts_the_session_instead_of_reading_as_a_bad_strategy(
    tmp_path: Path,
    smoke_tool,
) -> None:
    """Every other smoke failure is an observation the Agent can act on. A
    session interrupt is not: the session is over, so it must leave the tool as
    an interrupt rather than a strategy the Agent could try to fix."""
    from autotrade.environment.tools.base import SessionInterrupt

    class InterruptedEvaluator:
        def evaluate(self, _request, max_days=None, start_day=None):
            raise SessionInterrupt("the session was interrupted")

    tool = smoke_tool(tmp_path, WORKING_STRATEGY, evaluator=InterruptedEvaluator())
    with pytest.raises(SessionInterrupt):
        tool.invoke({"days": 1})
    # The rehearsal copy is still cleaned up on the way out.
    assert list((tmp_path / "runtime" / "smoke").iterdir()) == []


def test_the_rehearsal_replays_a_snapshot_the_agent_cannot_reach(
    tmp_path: Path,
    smoke_tool,
) -> None:
    """The session is not frozen during a rehearsal, so what runs must be a copy
    outside the Agent's mounts: a write to output/ while the replay is running
    reaches neither the replayed bytes nor the next call's result."""
    replayed: list[str] = []

    class RecordingEvaluator:
        def __init__(self, inner) -> None:
            self.inner = inner

        def evaluate(self, request, max_days=None, start_day=None):
            main = Path(request.revision.output_path) / "main.py"
            replayed.append(main.read_text(encoding="utf-8"))
            # The Agent keeps working while the rehearsal runs.
            (tmp_path / "output" / "main.py").write_text(
                SUBSCRIPT_STRATEGY, encoding="utf-8"
            )
            return self.inner.evaluate(request, max_days=max_days, start_day=start_day)

    tool = smoke_tool(tmp_path, WORKING_STRATEGY)
    tool.evaluator = RecordingEvaluator(tool.evaluator)
    result = tool.invoke({"days": 2})

    assert result.value["status"] == "ok", result.value
    # The replay read the approved bytes, not the ones written underneath it.
    assert replayed == [WORKING_STRATEGY]
    assert (tmp_path / "output" / "main.py").read_text(encoding="utf-8") == (
        SUBSCRIPT_STRATEGY
    )


def test_smoke_runs_the_real_replay_over_a_short_window(tmp_path: Path, smoke_tool) -> None:
    tool = smoke_tool(tmp_path, WORKING_STRATEGY)
    result = tool.invoke({"days": 3})

    assert result.ok
    value = result.value
    assert value["status"] == "ok"
    # The report is a projection: no echo of the request, no constant prose,
    # no raw host instrumentation.
    assert list(value) == [
        "path", "status", "start", "last_day", "replayed_trade_days", "orders",
        "reject_counts", "seconds_per_day", "window_build_seconds", "asof_date_ranges",
    ]
    # The replay really was truncated, not the whole 12-day window, and says
    # which day it replayed to.
    assert value["replayed_trade_days"] == 3
    assert value["last_day"] == DAYS[2]
    assert all(set(counts) == {"filled", "rejected"} for counts in value["orders"].values())
    assert sum(sum(counts.values()) for counts in value["orders"].values()) >= 1
    # Per-day timing is the number the 30 s per-decision cap is judged against,
    # and only the strategy's own cost scales with the days a span replays.
    assert set(value["seconds_per_day"]) == {"strategy"}
    assert all(seconds >= 0.0 for seconds in value["seconds_per_day"].values())


def test_smoke_is_outside_every_official_accounting_surface(tmp_path: Path, smoke_tool) -> None:
    tool = smoke_tool(tmp_path, WORKING_STRATEGY)
    value = tool.invoke({}).value

    assert value["status"] == "ok"
    # No revision was committed and no result survived for a ledger or a freeze
    # to pick up: the tool owns no artifact store and no step tree at all.
    assert not hasattr(tool, "tree")
    assert not hasattr(tool, "artifact_store")
    results = tmp_path / "results"
    assert not results.exists() or not any(results.iterdir())


def test_a_failing_strategy_returns_the_exact_exception_text(tmp_path: Path, smoke_tool) -> None:
    tool = smoke_tool(tmp_path, SUBSCRIPT_STRATEGY)
    result = tool.invoke({"days": 2})

    # The point of the tool: the Agent reads the real failure instead of a
    # green hand-rolled script followed by a dead official backtest.
    assert result.ok, "a failed rehearsal is a reportable result, not a tool error"
    assert result.value["status"] == "failed"
    assert "AccountSnapshot" in str(result.value["error"])
    assert "not subscriptable" in str(result.value["error"])


def test_days_argument_is_bounded(tmp_path: Path, smoke_tool) -> None:
    """The spec bounds the window, and the registry every session and
    sub-agent calls the tool through holds a call to it."""

    registry = ToolRegistry([smoke_tool(tmp_path, WORKING_STRATEGY)])
    for days, refusal in (
        (0, "below its minimum 1"),
        (SMOKE_BACKTEST_MAX_DAYS + 1, f"above its maximum {SMOKE_BACKTEST_MAX_DAYS}"),
        ("3", "days must be integer"),
    ):
        result = registry.invoke("smoke_backtest", {"days": days})
        assert not result.ok and refusal in result.error
    assert registry.invoke("smoke_backtest", {"days": 1}).value["status"] == "ok"


def test_smoke_enforces_the_same_static_gate_as_the_official_run(tmp_path: Path, smoke_tool) -> None:
    class RejectingCheck:
        def invoke(self, _arguments):
            from autotrade.environment.tools.base import ToolResult

            return ToolResult(False, error="formal output exceeds 8 files")

    tool = smoke_tool(tmp_path, WORKING_STRATEGY, check=RejectingCheck())
    with pytest.raises(ToolError, match="blocked by modification_check"):
        tool.invoke({})


def test_modification_check_rejects_reading_an_asof_domain_as_a_flat_file(
    tmp_path: Path,
) -> None:
    output = tmp_path / "output"
    output.mkdir()
    check = ModificationCheckTool(output)

    (output / "main.py").write_text(
        'import pandas as pd\n\n'
        'def generate_orders(context):\n'
        '    daily = pd.read_parquet(context.asof_dir + "/daily.parquet")\n'
        '    return []\n',
        encoding="utf-8",
    )
    with pytest.raises(ToolError) as caught:
        check.invoke({})
    message = str(caught.value)
    assert "context.asof_dir/daily.parquet" in message
    # The message has to carry the correct spelling, or it only says "no".
    assert 'pd.read_parquet(context.asof_dir + "/daily")' in message
    assert "point-in-time violation" in message

    # The directory form, the flat SNAPSHOT form, and text_library shards are
    # all legitimate and must not be caught.
    (output / "main.py").write_text(
        'import pandas as pd\n\n'
        'def generate_orders(context):\n'
        '    daily = pd.read_parquet(context.asof_dir + "/daily")\n'
        '    frozen = pd.read_parquet(context.snapshot_dir + "/daily.parquet")\n'
        '    body = pd.read_parquet(context.asof_dir + "/text_library/news.parquet")\n'
        '    return []\n',
        encoding="utf-8",
    )
    assert check.invoke({}).ok


def test_a_rehearsal_does_not_spend_the_session_thinking_clock(tmp_path: Path, smoke_tool) -> None:
    """The negative path of the clock contract: a smoke costs no thinking time.

    A 5-day rehearsal is dominated by the same full ``fit`` a Validation runs,
    and the prompt requires one before every batch, so charging it to the
    session deadline priced the rehearsal in the one currency the session
    cannot refill while the formal verdict stayed free. The failure case is
    the one that hurt (an hour-long smoke dying at the fit cap), so it must
    both leave the clock alone and still hand the Agent the reason.
    """

    class FitCapEvaluator:
        """An hour of host wall clock, then the fit-cap failure."""

        def __init__(self, clock: FakeClock) -> None:
            self.clock = clock

        def evaluate(self, _request, max_days=None, start_day=None):
            self.clock.advance(3600.0)
            raise RuntimeError("strategy fit exceeded 3600s")

    clock = FakeClock()
    budget = InferenceTimeBudget(duration_seconds=1200.0, clock=clock)
    tool = smoke_tool(
        tmp_path,
        WORKING_STRATEGY,
        evaluator=FitCapEvaluator(clock),
        time_budget=budget,
    )
    assert tool.session_time_budget is budget

    remaining_before = budget.remaining()
    result = tool.invoke({"days": 5})

    # The hour the host spent is not taken out of the session's thinking time,
    # and the deadline the Runner checks moved with it.
    assert budget.remaining() == pytest.approx(remaining_before)
    assert budget.remaining() > 0.0
    # The failure is still the Agent's to read and act on.
    assert result.ok
    assert result.value["status"] == "failed"
    assert "fit exceeded 3600s" in str(result.value["error"])


def test_smoke_backtest_is_registered_for_fold_sessions() -> None:
    from autotrade.agent.runner import _SESSION_TOOLS

    assert SmokeBacktestTool.spec.name == "smoke_backtest"
    assert SmokeBacktestTool.spec.name in _SESSION_TOOLS
    # mutating: it must dispatch in order with write/check/backtest, never in a
    # read-only parallel batch alongside an edit.
    assert SmokeBacktestTool.spec.mutating is True
    description = SmokeBacktestTool.spec.description
    assert "Unofficial" in description
    assert "context.asof_dir/<domain>/ is a directory of parquet parts" in description
    assert "before a full-span validate" in description


def test_result_json_is_not_left_behind_for_a_ledger_to_find(tmp_path: Path, smoke_tool) -> None:
    tool = smoke_tool(tmp_path, WORKING_STRATEGY)
    tool.invoke({"days": 2})
    leftovers = list((tmp_path / "results").rglob("result.json"))
    assert leftovers == [], f"smoke run left {leftovers} behind"
    assert json.dumps(tool.invoke({"days": 2}).value)  # strict-JSON serialisable


def test_start_probes_a_later_window_inside_the_research_period(tmp_path: Path, smoke_tool) -> None:
    """A rehearsal at the start of the span does not size a fit deep inside it.

    alpha158_lgbm read 335.7 s off a 3-day smoke at the start of a four-year
    period and then lost 12 replay-years to fits that ran past the cap late in
    the same period. ``start`` is how that reading is taken where it matters, so
    the window really has to open there: asking for five days from the second-last
    trading day can only return the days that are actually left.
    """

    tool = smoke_tool(tmp_path, WORKING_STRATEGY)
    value = tool.invoke({"days": 5, "start": DAYS[-2]}).value

    assert value["status"] == "ok", value
    assert value["start"] == DAYS[-2]
    assert value["replayed_trade_days"] == 2
    assert value["last_day"] == DAYS[-1]
    # The default window opens at the start of the research period.
    assert tool.invoke({"days": 2}).value["start"] == tool.request.full_span.start


def test_start_outside_the_research_period_is_refused(tmp_path: Path, smoke_tool) -> None:
    """The session may measure a fit anywhere it researches, and nowhere else."""

    tool = smoke_tool(tmp_path, WORKING_STRATEGY)
    for outside in ("20250101", "20260101"):
        with pytest.raises(ToolError, match="outside the research years"):
            tool.invoke({"start": outside})
    # An impossible calendar date is refused as one, not read as a bound.
    for garbage in ("not-a-day", "20251032"):
        with pytest.raises(ToolError, match="is not a date"):
            tool.invoke({"start": garbage})


def test_the_example_a_shape_error_returns_is_a_call_the_tool_accepts(tmp_path: Path, smoke_tool) -> None:
    """A shape error answers with the spec's example as one correct call. Every
    experiment shares the spec, so the example names no date: one inside an
    experiment's research period is outside another's."""

    example = dict(SmokeBacktestTool.spec.example)
    tool = smoke_tool(tmp_path, WORKING_STRATEGY)
    candidate = tmp_path / str(example["path"])
    candidate.mkdir(parents=True)
    (candidate / "main.py").write_text(WORKING_STRATEGY, encoding="utf-8")
    assert tool.invoke(example).value["status"] == "ok"


def test_the_one_off_window_build_is_never_reported_per_day(tmp_path: Path, smoke_tool) -> None:
    """Opening a late window publishes the whole as-of prefix once, on the
    window's first day, and costs minutes of host wall clock. Divided by the
    probe's days it reads as a per-day rate, and an audited session sized a
    full span on that number: it is reported as the whole-run figure it is,
    and the per-day block carries only what scales with the days replayed."""

    class LateWindowEvaluator:
        def evaluate(self, _request, max_days=None, start_day=None):
            del max_days, start_day
            from autotrade.pipelines.config import EvaluationResult

            return EvaluationResult(
                {
                    "replayed_trade_days": 3,
                    "decision_calls": 3,
                    # A cold late window: 279 s of the 335 s is day one.
                    "phase_seconds": {
                        "strategy": 4.5,
                        "data_view": 335.7,
                        "timeview_refresh": 279.3,
                    },
                },
                str(tmp_path / "gone" / "result.json"),
            )

    value = smoke_tool(tmp_path, WORKING_STRATEGY, evaluator=LateWindowEvaluator()).invoke(
        {"days": 3, "start": DAYS[-10]}
    ).value
    assert value["seconds_per_day"] == {"strategy": 1.5}
    assert value["window_build_seconds"] == 335.7
    # The raw instrumentation, whose phases overlap, stays with the host.
    assert "phase_seconds" not in value
    description = SmokeBacktestTool.spec.description
    assert "window_build_seconds is the one-off opening of a late window" in description


def test_a_rehearsal_reports_what_it_cost_its_container(tmp_path: Path, smoke_tool) -> None:
    """The rehearsal is where a batch is sized, so it carries the telemetry.

    An experiment that profiled its fit under ``shell`` concluded the replay was
    swapping against a ceiling it had guessed at. Here the numbers come from
    the container that actually ran the replay.
    """

    usage = {
        "peak_memory_bytes": 7_883_149_312,
        "memory_limit_bytes": 17_179_869_184,
        "fit_seconds": [335.7],
        "decision_seconds": [22.4, 0.4],
        "fit_timeout_seconds": 3600.0,
        "decision_timeout_seconds": 360.0,
    }

    class MeasuredEvaluator:
        def evaluate(self, _request, max_days=None, start_day=None):
            del max_days, start_day
            from autotrade.pipelines.config import EvaluationResult

            return EvaluationResult(
                {
                    "replayed_trade_days": 2,
                    "decision_calls": 2,
                    "phase_seconds": {"strategy": 1.0, "data_view": 0.5},
                    "resources": dict(usage),
                },
                str(tmp_path / "gone" / "result.json"),
            )

    tool = smoke_tool(tmp_path, WORKING_STRATEGY, evaluator=MeasuredEvaluator())
    # Measured readings as validate rows carry them; the limits are facts.
    assert tool.invoke({"days": 2}).value["resources"] == {
        "peak_memory_bytes": 7_883_149_312,
        "fit_seconds": {"count": 1, "p50": 335.7, "p95": 335.7, "max": 335.7},
        "decision_seconds": {"count": 2, "p50": 0.4, "p95": 22.4, "max": 22.4},
    }


def test_a_failed_rehearsal_still_reports_what_it_was_using(tmp_path: Path, smoke_tool) -> None:
    """A fit that died on its clock is exactly the run worth measuring."""

    from types import SimpleNamespace

    from autotrade.environment.executor import attach_strategy_resources

    usage = {"peak_memory_bytes": 30_064_771_072, "fit_timeout_seconds": 3600.0}

    class FitCapEvaluator:
        def evaluate(self, _request, max_days=None, start_day=None):
            del max_days, start_day
            error = RuntimeError("strategy fit exceeded 3600s")
            attach_strategy_resources(
                error, SimpleNamespace(resource_usage=lambda: dict(usage))
            )
            raise error

    tool = smoke_tool(tmp_path, WORKING_STRATEGY, evaluator=FitCapEvaluator())
    value = tool.invoke({"days": 1}).value
    assert value["status"] == "failed"
    assert list(value) == ["path", "status", "start", "error", "resources"]
    assert value["resources"] == {"peak_memory_bytes": 30_064_771_072}
    # A replay that reported nothing carries no empty block.
    plain = tmp_path / "plain"
    plain.mkdir()
    assert "resources" not in smoke_tool(plain, WORKING_STRATEGY).invoke({"days": 1}).value


def test_a_candidate_directory_is_smoked_by_its_path(tmp_path: Path, smoke_tool) -> None:
    """Sessions keep several candidates under ``candidates/<name>/``; smoking
    one must not mean copying it over the working copy. The path is the one a
    batch_validate candidate names, and the read-only template is supplied the
    same way."""

    tool = smoke_tool(tmp_path, SUBSCRIPT_STRATEGY)
    candidate = tmp_path / "candidates" / "good"
    candidate.mkdir(parents=True)
    (candidate / "main.py").write_text(WORKING_STRATEGY, encoding="utf-8")

    value = tool.invoke({"days": 2, "path": "candidates/good"}).value

    assert value["status"] == "ok", value
    assert value["path"] == "candidates/good"
    assert (candidate / "README.md").read_text(encoding="utf-8") == TEMPLATE_README
    # The working copy was neither replayed nor touched; by default it is.
    assert (tmp_path / "output" / "main.py").read_text(encoding="utf-8") == SUBSCRIPT_STRATEGY
    default = tool.invoke({"days": 1}).value
    assert (default["status"], default["path"]) == ("failed", "output")
    assert "not subscriptable" in str(default["error"])
    # The working copy named outright is the same thing as the default.
    assert tool.invoke({"days": 1, "path": "output"}).value["status"] == "failed"
    assert "laid out and checked like a validate candidate's" in SmokeBacktestTool.spec.description


def test_a_smoked_path_is_held_to_the_batch_candidate_rules(tmp_path: Path, smoke_tool) -> None:
    tool = smoke_tool(tmp_path, WORKING_STRATEGY)
    for reserved in ("models", "."):
        with pytest.raises(ToolError, match="reserved workspace root") as caught:
            tool.invoke({"path": reserved})
        assert caught.value.error_type == "path_error"
    with pytest.raises(ToolError, match="stay within the workspace"):
        tool.invoke({"path": "../output"})
    with pytest.raises(ToolError):
        tool.invoke({"path": "candidates/missing"})
    with pytest.raises(ToolError, match="non-empty relative path"):
        tool.invoke({"path": "  "})
    # A candidate carrying its own edit of the read-only contract is refused,
    # not corrected: only the host-seeded working copy is restored.
    edited = tmp_path / "candidates" / "edited"
    edited.mkdir(parents=True)
    (edited / "main.py").write_text(WORKING_STRATEGY, encoding="utf-8")
    (edited / "README.md").write_text("# my own contract\n", encoding="utf-8")
    with pytest.raises(ToolError, match=r"README\.md"):
        tool.invoke({"path": "candidates/edited"})
    assert (edited / "README.md").read_text(encoding="utf-8") == "# my own contract\n"


def test_a_rehearsal_states_how_far_back_each_domain_reaches(tmp_path: Path, smoke_tool) -> None:
    """A session ran five debug smokes to learn the as-of view's date
    coverage, and its notes first recorded it wrongly. The rehearsal now says,
    per domain, its rows and the first and last of each date column on the
    last day it replayed -- from the parts' statistics, or the column itself
    where a part wrote none."""

    from autotrade.pipelines.pit_backend import asof_date_ranges

    asof = tmp_path / "asof"
    for domain in ("daily", "fundamentals", "universe"):
        (asof / domain).mkdir(parents=True)
    pd.DataFrame({"trade_date": ["20100104", "20170630"], "close": [1.0, 2.0]}).to_parquet(
        asof / "daily" / "part-000000.parquet", index=False
    )
    pd.DataFrame({"trade_date": ["20170703"], "close": [3.0]}).to_parquet(
        asof / "daily" / "part-000001.parquet", index=False
    )
    pd.DataFrame(
        {
            "available_at": ["2016-01-01 18:00:00+08:00", "2017-06-30 18:00:00+08:00"],
            "end_date": ["20151231", "20170331"],
        }
    ).to_parquet(asof / "fundamentals" / "part-000000.parquet", index=False, write_statistics=False)
    pd.DataFrame({"ts_code": ["000001.SZ"]}).to_parquet(
        asof / "universe" / "part-000000.parquet", index=False
    )
    ranges = asof_date_ranges(asof)
    assert ranges == {
        "daily": {"rows": 3, "trade_date": ["20100104", "20170703"]},
        "fundamentals": {
            "rows": 2,
            "available_at": ["2016-01-01 18:00:00+08:00", "2017-06-30 18:00:00+08:00"],
        },
        "universe": {"rows": 1},
    }

    # The rehearsal reports the view of the last decision it replayed: every
    # domain of the replay, the daily bars up to the day before that decision.
    root = tmp_path / "session"
    root.mkdir()
    value = smoke_tool(root, WORKING_STRATEGY).invoke({"days": 2}).value
    assert value["last_day"] == DAYS[1]
    reported = value["asof_date_ranges"]
    assert {"daily", "macro", "universe"} <= set(reported)
    assert reported["daily"]["trade_date"][1] == DAYS[0]
    assert reported["universe"] == {"rows": len(synthetic_experiment.SYMBOLS)}
