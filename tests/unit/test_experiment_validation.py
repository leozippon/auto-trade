"""The validation lived through in steps: ``test``, the test horizon, the
per-interval ``validate`` allowance, the research-years bound on ``validate``
and what reaches the agent."""

from __future__ import annotations

import hashlib
import json
import re
import shutil
import uuid
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from autotrade.common.records import write_json_atomic
from autotrade.environment.executor import (
    GpuMemoryContention,
    StrategyExecutionError,
    StrategyRaised,
    StrategyTimedOut,
    attach_strategy_resources,
)
from autotrade.environment.sandbox import SandboxConfig, SandboxSpec
from autotrade.pipelines import session_tools, validation_record
from autotrade.pipelines.config import (
    DEFAULT_BATCH_VALIDATE_MAX_CONCURRENCY,
    EvaluationResult,
)
from autotrade.pipelines.experiment import replay_and_analysis
from autotrade.pipelines.session_tools import EnvironmentBlocked, ToolError
from autotrade.pipelines.validation_record import (
    SOURCE_TEST,
    ValidationSteps,
    candidate_changes,
    step_entry,
)
from autotrade.pipelines.verdict import versus_control
from tests.unit.support.pipeline_fixture import CannedBackend
from tests.unit.support.validate_session_fixture import _Session, _strategy

DATE = re.compile(
    r"(?<![0-9a-fA-F.])(20\d{2}(?:0[1-9]|1[0-2])(?:0[1-9]|[12]\d|3[01]))(?![0-9a-fA-F])"
)


def _seeded(seed: int) -> str:
    return f"SEED_BASE = {seed}\n\n\n{_strategy('1')}"


class _WindowEvaluator(CannedBackend):
    """A deterministic replay over the request's window.

    Every day's returns are a function of the candidate's bytes and the day
    alone, so the same candidate reads the same on any window that covers the
    day: what makes a record completed by one whole replay equal the record
    of successive tests. ``raise_for`` maps a marker in ``main.py`` to the
    error its replay raises; ``validation_raise_for`` does so only for a
    replay stopped at a horizon, one over the validation period. ``drift``
    maps a marker to a day whose book return a replay of a source holding it
    moves: a strategy that does not repeat itself on that day.
    """

    def __init__(self, results_root: Path, *, raise_for: dict[str, Exception] | None = None) -> None:
        self.results_root = results_root
        self.raise_for = raise_for or {}
        self.validation_raise_for: dict[str, Exception] = {}
        self.drift: dict[str, str] = {}
        # A strategy that ignores its seed line: every seed replays one book.
        self.seedless = False
        self.requests: list[tuple[str, str, str | None]] = []
        # Each replay's source, card and (inference, fit) clocks as it ran.
        self.legs: list[tuple[str, tuple[int, ...] | None, tuple[float, float]]] = []
        self.sandbox = SandboxConfig()

    def evaluate(self, request, max_days=None, start_day=None, end_day=None):
        source = (Path(request.revision.output_path) / "main.py").read_text(encoding="utf-8")
        self.requests.append((request.start, request.end, end_day))
        clocks = (self.sandbox.timeout_seconds, self.sandbox.fit_timeout_seconds)
        self.legs.append((source, request.gpu_devices, clocks))
        for marker, error in {**self.raise_for, **(self.validation_raise_for if end_day else {})}.items():
            if marker in source:
                raise error
        drawn = source.partition("\n")[2] if self.seedless and source.startswith("SEED_BASE") else source
        seed = int(hashlib.sha256(drawn.encode()).hexdigest()[:8], 16)
        end = min(request.end, end_day) if end_day else request.end
        days = [day.strftime("%Y%m%d") for day in pd.bdate_range(request.start, end)]
        rows = []
        for day in days:
            rng = np.random.default_rng([seed, int(day)])
            market = rng.normal(0.0003, 0.008)
            rows.append((day, market, rng.normal(0.0, 0.003), rng.normal(0.0, 0.003), market + rng.normal(0.0, 0.002), rng.normal(0.0, 0.004)))
        moved = {day for marker, day in self.drift.items() if marker in source}
        strategy = [
            market + 0.0015 + noise + 0.0 * baselines + (1e-4 if day in moved else 0.0)
            for day, market, _s, _v, baselines, noise in rows
        ]
        equity, curve, executions = 100_000.0, [], []
        for index, ((day, *_rest), value) in enumerate(zip(rows, strategy, strict=True)):
            equity *= 1.0 + value
            curve.append({"trade_date": day, "equity": equity, "cash": equity * 0.3, "initial_equity": 100_000.0})
            if index % 10 == 0:
                executions.append({"status": "filled", "action": "buy", "matched_at": f"{day[:4]}-{day[4:6]}-{day[6:]}T09:30:00+08:00", "price": 10.0, "quantity": 500, "commission": 5.0, "stamp_duty": 0.0})
        peak, drawdown = 100_000.0, 0.0
        for row in curve:
            peak = max(peak, row["equity"])
            drawdown = max(drawdown, (peak - row["equity"]) / peak)
        summary = {
            "total_return": equity / 100_000.0 - 1.0,
            "sharpe": 1.0,
            "max_drawdown": drawdown,
            "turnover": 0.5,
            "trade_count": len(executions),
            "replayed_trade_days": len(days),
            "sub_windows": [{"label": f"{days[0][:6]}-{days[-1][:6]}", "start": days[0], "end": days[-1], "return": summary_return} for summary_return in (equity / 100_000.0 - 1.0,)],
        }
        directory = self.results_root / f"valid_{uuid.uuid4().hex}"
        directory.mkdir(parents=True)
        write_json_atomic(directory / "result.json", {"equity_curve": curve, "executions": executions, "stats": summary, "start": days[0], "end": days[-1]})
        write_json_atomic(
            directory / "style_analysis.json",
            {
                "strategy_daily": [[day, float(value)] for (day, *_r), value in zip(rows, strategy, strict=True)],
                "baseline_daily": [[day, float(baselines)] for day, _m, _s, _v, baselines, _n in rows],
                "benchmark_daily": [[day, float(market)] for day, market, *_r in rows],
                "size_factor_daily": [[day, float(size)] for day, _m, size, *_r in rows],
                "value_factor_daily": [[day, float(value)] for day, _m, _s, value, *_r in rows],
            },
        )
        return EvaluationResult(summary, str(directory / "result.json"))


class _Harness:
    """A session with a real tree, revisions and tools over the deterministic replay."""

    def __init__(
        self,
        root: Path,
        *,
        raise_for: dict[str, Exception] | None = None,
        max_concurrency: int = DEFAULT_BATCH_VALIDATE_MAX_CONCURRENCY,
        **rules: object,
    ) -> None:
        self.session = _Session(root, acceptance_rules={"max_drawdown": 0.25, **rules}, max_concurrency=max_concurrency)
        backtest = self.session.backtest
        self.evaluator = _WindowEvaluator(self.session.evaluator.results_root, raise_for=raise_for)
        backtest.evaluator = self.evaluator
        # Through the module: pytest would otherwise collect the class by its name.
        self.test = session_tools.TestTool(backtest, max_concurrency=max_concurrency)

    @property
    def backtest(self):
        return self.session.backtest

    def node(self, name: str, marker: str, *, span: str = "full", control: bool = False) -> str:
        return self.validated(name, _strategy(marker), span=span, control=control)

    def seeded(self, name: str, seed: int) -> str:
        """A full-span node of one strategy body on the training seed ``seed``:
        nodes of different seeds are each other's seed replicates."""

        return self.validated(name, _seeded(seed))

    def validated(self, name: str, source: str, *, span: str = "full", control: bool = False) -> str:
        self.session.candidate(name, source)
        result = self.session.call(name, span=span, controls=(name,) if control else ())
        assert result.ok, result.error
        return self.node_of(result.value["candidates"][0])

    def node_of(self, row: dict[str, object]) -> str:
        """A row's full node id: rows name their node by handle, by node_id
        only where the handle is shared."""

        if "node_id" in row:
            return str(row["node_id"])
        [node_id] = [
            str(node["node_id"])
            for node in self.backtest.tree.nodes()
            if str(node["node_id"]).endswith(f"__{row['handle']}")
        ]
        return node_id

    def steps(self) -> ValidationSteps:
        return self.backtest.steps_plan

    def records(self):
        return validation_record.test_step_records(self.backtest.ledger.read())


def test_a_test_advances_the_test_horizon_one_step_and_records_it_once() -> None:
    with TemporaryDirectory() as tmp:
        harness = _Harness(Path(tmp))
        steps = harness.steps()
        assert (steps.count, harness.backtest.test_horizon) == (4, "20250630")
        node = harness.node("a", "1")
        first = harness.test.invoke({"candidate": node})
        assert first.ok and not first.finish
        value = first.value
        assert (value["step"], value["steps"], value["steps_left"], value["test_horizon"]) == (1, 4, 3, "20250930")
        assert harness.backtest.test_horizon == "20250930"
        # Durable before the result returned: the ledger holds the step.
        [record] = harness.records()
        assert (record["step"], record["test_horizon"], record["source"]) == (1, "20250930", SOURCE_TEST)
        assert record["candidate"]["step_id"] == node and record["entry"]["start"] == "20250701"
        # No seed replicate named: the record and every row keep the candidate's shape alone.
        assert "replicates" not in record
        assert all("seed_replicates" not in row for row in (*value["candidate_by_step"], *value["record"]))
        # The result is a projection: each block once, nothing the call or the
        # facts already state.
        assert list(value) == [
            "status", "step", "steps", "steps_left", "test_horizon", "candidate", "replay",
            "whole_replay", "candidate_by_step", "record", "significance",
        ]
        assert value["candidate"] == {"handle": "valid_001", "node_id": node}
        assert list(value["whole_replay"]) == ["active", "book"]
        assert "threshold" not in value["whole_replay"]["active"]
        assert value["candidate_by_step"] == [
            {"step": 1, "active_return": pytest.approx(value["record"][0]["active_return"], abs=1e-6),
             "return": pytest.approx(value["record"][0]["return"], abs=1e-6)}
        ]
        assert list(value["record"][0]) == [
            "step", "start", "end", "days", "candidate", "return", "active_return", "index_return",
            "max_drawdown", "turnover", "fees",
        ]
        assert list(value["significance"]) == [
            "residual_information_ratio", "threshold", "excess", "significant", "p_value", "residual_excess",
            "residual_tracking_error", "market_beta", "size_beta", "value_beta", "days", "years",
        ]
        # The replay ran from the validation start to the new test horizon.
        assert harness.evaluator.requests[-1] == ("20250701", "20260630", "20250930")
        assert harness.backtest.test_replays == 1
        second = harness.test.invoke({"candidate": node})
        assert second.value["test_horizon"] == "20251231" and [row["step"] for row in harness.records()] == [1, 2]
        assert harness.evaluator.requests[-1] == ("20250701", "20260630", "20251231")
        # The record to date lists both steps with their candidate; the
        # significance test reads them stitched.
        record_rows = second.value["record"]
        assert [(row["step"], row["candidate"], row["start"], row["end"]) for row in record_rows] == [
            (1, "valid_001", "20250701", "20250930"),
            (2, "valid_001", "20251001", "20251231"),
        ]
        assert second.value["significance"]["days"] == sum(row["days"] for row in record_rows)
        # This replay's view has one row per quarterly step tested.
        assert [row["step"] for row in second.value["candidate_by_step"]] == [1, 2]
        assert "months" not in second.value
        horizons = [row["test_horizon"] for row in harness.records()]
        assert horizons == sorted(horizons) and len(set(horizons)) == len(horizons)


def test_an_unregistrable_candidate_is_refused_without_advancing_or_counting() -> None:
    with TemporaryDirectory() as tmp:
        harness = _Harness(Path(tmp))
        control = harness.node("c", "7", control=True)
        partial = harness.node("p", "8", span="Y1")
        for node, reason in ((control, "registration_nominee_is_control"), (partial, "registration_needs_full_span_validation")):
            with pytest.raises(ToolError) as refused:
                harness.test.invoke({"candidate": node})
            assert refused.value.error_type == "test_registration_refused"
            assert reason in str(refused.value) and "test horizon did not move" in str(refused.value)
        assert harness.records() == [] and harness.backtest.test_horizon == "20250630"
        assert harness.backtest.test_replays == 0
        # Nothing was replayed for a refused candidate.
        assert all(end_day is None for _s, _e, end_day in harness.evaluator.requests)


def test_validate_is_bounded_per_interval_freed_by_a_test_and_kept_to_the_research_years() -> None:
    with TemporaryDirectory() as tmp:
        harness = _Harness(Path(tmp), validates_per_step=2)
        node = harness.node("a", "1")
        harness.node("b", "2")
        harness.session.candidate("c", _strategy("3"))
        with pytest.raises(ToolError) as refused:
            harness.session.call("c")
        assert refused.value.error_type == "validates_per_step_exhausted"
        assert "validates_per_step allows 2" in str(refused.value) and "0 remain" in str(refused.value)
        assert harness.backtest.validates_in_interval == 2
        harness.test.invoke({"candidate": node})
        assert harness.backtest.validates_in_interval == 0
        result = harness.session.call("c")
        assert result.ok and result.value["validates_in_step"] == 1 and result.value["validates_per_step"] == 2
        # The view does not move with the test horizon: a span reaching into the
        # validation year is refused by name after a test as before it, and
        # the refusal neither replays nor counts.
        harness.session.candidate("d", _strategy("4"))
        replays = len(harness.evaluator.requests)
        for span in ("Y5", "Y4..Y5"):
            with pytest.raises(ToolError) as refused:
                harness.session.call("d", span=span)
            assert refused.value.error_type == "schema_error"
            assert "past the end of the research years 20250630" in str(refused.value)
            assert "span revealed replays the steps tested so far" in str(refused.value)
        assert len(harness.evaluator.requests) == replays and harness.backtest.validates_in_interval == 1


def test_validate_revealed_replays_exactly_the_tested_steps_and_nothing_before_a_test() -> None:
    """Span revealed is the validation span as a test replays it, through the
    steps tested so far: refused before the first test, then one fresh book
    from the validation start stopped at the end of the last tested step --
    the request the last test made -- read step by step as that test read
    its candidate. No span names a step past it, and it counts against the
    interval's allowance like any validate call."""

    with TemporaryDirectory() as tmp:
        harness = _Harness(Path(tmp))
        node = harness.node("a", "1")
        harness.session.candidate("b", _strategy("2"))
        replays = len(harness.evaluator.requests)
        with pytest.raises(ToolError) as refused:
            harness.session.call("b", span="revealed")
        assert refused.value.error_type == "schema_error" and "no step is tested yet" in str(refused.value)
        assert len(harness.evaluator.requests) == replays and harness.backtest.validates_in_interval == 1

        tested = harness.test.invoke({"candidate": node}).value
        # The tested candidate's own bytes over the revealed span: the test's
        # request, and the test's reading of it.
        same = harness.session.call("a", span="revealed").value
        assert harness.evaluator.requests[-2:] == [("20250701", "20260630", "20250930")] * 2
        assert same["span"] == {"label": "revealed:1", "start": "20250701", "end": "20250930", "years": 0.25, "steps": 1, "days": 66}
        [row] = same["candidates"]
        assert row["by_step"] == tested["candidate_by_step"] and "by_year" not in row and "concentration" not in row
        assert (row["active"], row["book"]) == (tested["whole_replay"]["active"], tested["whole_replay"]["book"])
        assert same["validates_in_step"] == 1
        dates = set(DATE.findall(json.dumps(same)))
        assert dates and max(dates) <= "20250930", sorted(dates)[-3:]
        # Nothing names a later step: there is no step sub-range, and a year
        # span into the validation year is refused.
        for span in ("revealed:2", "Y5"):
            with pytest.raises(ToolError) as refused:
                harness.session.call("b", span=span)
            assert refused.value.error_type == "schema_error", span
        assert harness.backtest.validates_in_interval == 1 and len(harness.evaluator.requests) == replays + 2

        harness.test.invoke({"candidate": node})
        other = harness.session.call("b", span="revealed").value
        assert harness.evaluator.requests[-1] == ("20250701", "20260630", "20251231")
        assert (other["span"]["label"], other["span"]["end"], other["span"]["steps"], other["span"]["years"]) == (
            "revealed:2", "20251231", 2, 0.5
        )
        assert [step["step"] for step in other["candidates"][0]["by_step"]] == [1, 2]
        # Counted as any call is, live and as a resumed attempt reads it.
        assert other["validates_in_step"] == harness.backtest.validates_in_interval == 1
        since = harness.records()[-1]["recorded_at"]
        assert session_tools._validates_since(harness.backtest.tree, since) == 1


def test_a_revealed_validation_changes_no_record_and_never_registers() -> None:
    """A revealed-span node is a reading: the validation record, the tested
    candidate and the test horizon stay as they were, test takes it neither
    as a candidate nor as a seed replicate, and the null control, which
    ranks a node over research years, refuses it before charging."""

    with TemporaryDirectory() as tmp:
        harness = _Harness(Path(tmp))
        nominee = harness.seeded("a", 1000)
        harness.test.invoke({"candidate": nominee})
        ledger = harness.backtest.ledger.path
        before = (ledger.read_bytes(), json.dumps(harness.backtest.tests), harness.backtest.test_horizon)
        harness.session.candidate("b", _seeded(2000))
        revealed = harness.node_of(harness.session.call("b", span="revealed").value["candidates"][0])
        assert (ledger.read_bytes(), json.dumps(harness.backtest.tests), harness.backtest.test_horizon) == before
        for arguments, reason in (
            ({"candidate": revealed}, "registration_needs_full_span_validation"),
            ({"candidate": nominee, "seed_replicates": [revealed]}, "registration_seed_replicate_invalid"),
        ):
            with pytest.raises(ToolError) as refused:
                harness.test.invoke(arguments)
            assert refused.value.error_type == "test_registration_refused" and reason in str(refused.value)
        null_control = session_tools.NullControlTool(harness.backtest, max_calls=1)
        with pytest.raises(ToolError, match="replayed span revealed:1"):
            null_control.invoke({"node_id": revealed})
        assert null_control.used == 0
        assert (ledger.read_bytes(), json.dumps(harness.backtest.tests), harness.backtest.test_horizon) == before


def test_versus_control_reads_every_other_row_against_the_batchs_one_control_leg() -> None:
    """A batch that names exactly one control leg reads every other completed
    row against it, as ``verdict.versus_control`` reads the two replays'
    sidecars: over the research years and, once a step is tested, over the
    revealed steps, in ``revealed`` beside a full-span row and on a span
    revealed row alike. The control's own row carries no block, and no row
    does in a batch with no control leg, with two, or whose one control leg
    failed. The control leg resubmitted unchanged is accepted in every batch:
    its row names the earlier nodes of its bytes and the call counts once."""

    with TemporaryDirectory() as tmp:
        harness = _Harness(
            Path(tmp), raise_for={"_ = 9": StrategyRaised("KeyError: 'close'")}, validates_per_step=4
        )
        for name, marker in (("a", "1"), ("b", "2"), ("plain", "3"), ("other", "4"), ("broken", "9")):
            harness.session.candidate(name, _strategy(marker))

        def call(*names: str, controls: tuple[str, ...] = (), span: str = "full") -> dict[str, dict[str, object]]:
            value = harness.session.call(*names, span=span, controls=controls).value
            return {row["name"]: row for row in value["candidates"]}

        def block(book: int, control: int) -> dict[str, object]:
            """What the batch just recorded reads of its candidate at place
            ``book`` against the one at ``control``, off their sidecars."""

            sidecars = [replay_and_analysis(step.validation.result_ref)[1] for step in harness.backtest.steps]
            reading = versus_control(sidecars[book], sidecars[control], alpha=harness.backtest.rules.alpha)
            return session_tools._rounded_row({"control": "plain", **reading})

        rows = call("a", "plain", "b", controls=("plain",))
        assert (rows["a"]["versus_control"], rows["b"]["versus_control"]) == (block(-3, -2), block(-1, -2))
        assert list(rows["a"]["versus_control"]) == [
            "control", "excess", "beta", "residual_excess", "residual_information_ratio", "threshold", "significant",
        ]
        assert "versus_control" not in rows["plain"]
        for names, controls in (
            (("a", "plain"), ()),
            (("a", "plain", "other"), ("plain", "other")),
            (("a", "broken"), ("broken",)),
        ):
            assert all("versus_control" not in row for row in call(*names, controls=controls).values()), controls
        assert harness.backtest.validates_in_interval == 4

        harness.test.invoke({"candidate": harness.node_of(rows["a"])})
        full = call("a", "plain", controls=("plain",))
        assert len(full["plain"]["same_bytes_as"]) == 3 and harness.backtest.validates_in_interval == 1
        assert full["a"]["versus_control"] == rows["a"]["versus_control"]
        revealed = call("a", "plain", controls=("plain",), span="revealed")
        assert revealed["a"]["versus_control"] == block(-2, -1) != rows["a"]["versus_control"]
        assert full["a"]["revealed"]["versus_control"] == revealed["a"]["versus_control"]
        assert "versus_control" not in revealed["plain"] and "versus_control" not in full["plain"]["revealed"]


def test_a_validate_call_counts_only_when_a_candidate_completes_its_replay() -> None:
    """The allowance rations readings: a call none of whose candidates
    completed its replay is not counted, whether their own code raised or the
    host failed them, and a call with one completed candidate counts once
    however many failed beside it. A resumed attempt reads the same count off
    the step tree."""

    with TemporaryDirectory() as tmp:
        harness = _Harness(
            Path(tmp),
            validates_per_step=2,
            raise_for={
                "_ = 5": StrategyRaised("KeyError: 'close'"),
                "_ = 6": StrategyExecutionError("Docker generate_orders failed: timeout"),
            },
        )
        harness.session.candidate("s", _strategy("5"))
        harness.session.candidate("e", _strategy("6"))
        for name in ("s", "e"):
            with pytest.raises(ToolError) as failed:
                harness.session.call(name)
            assert failed.value.error_type == "validation_failed"
            assert "the call was not counted" in str(failed.value)
        assert harness.backtest.validates_in_interval == 0
        # Both dead ends are in the tree; neither batch counts on resume either.
        assert len(harness.backtest.tree.nodes()) == 2
        assert session_tools._validates_since(harness.backtest.tree, None) == 0
        harness.session.candidate("a", _strategy("1"))
        mixed = harness.session.call("a", "s", "e")
        assert mixed.ok and mixed.value["failed"] == 2 and mixed.value["validates_in_step"] == 1
        harness.node("b", "2")
        assert harness.backtest.validates_in_interval == 2
        assert session_tools._validates_since(harness.backtest.tree, None) == 2
        harness.session.candidate("c", _strategy("3"))
        with pytest.raises(ToolError) as refused:
            harness.session.call("c")
        assert refused.value.error_type == "validates_per_step_exhausted"
        assert "next test" not in str(refused.value)


def test_the_last_test_finishes_the_session_with_its_candidate() -> None:
    with TemporaryDirectory() as tmp:
        harness = _Harness(Path(tmp))
        a, b = harness.node("a", "1"), harness.node("b", "2")
        for step, node in enumerate((a, a, b, b), start=1):
            result = harness.test.invoke({"candidate": node})
            assert result.finish is (step == 4), step
        assert result.value["outcome"] == "completed" and result.value["candidate"]["node_id"] == b
        assert "registered strategy" in result.value["pipeline_outcome"]
        records = harness.records()
        assert [row["candidate"]["step_id"] for row in records] == [a, a, b, b]
        assert candidate_changes(harness.backtest.ledger.read()) == 1
        with pytest.raises(ToolError, match="validation period is complete"):
            harness.test.invoke({"candidate": b})


def test_nothing_returned_to_the_agent_dates_past_the_test_horizon() -> None:
    with TemporaryDirectory() as tmp:
        harness = _Harness(Path(tmp), test_step_months=1)
        node = harness.node("a", "1")
        result = harness.test.invoke({"candidate": node})
        test_horizon = result.value["test_horizon"]
        assert test_horizon == "20250731"
        dates = set(DATE.findall(json.dumps(result.value)))
        assert dates and max(dates) <= test_horizon, sorted(dates)[-3:]
        # The replay stopped at the test horizon, and its table has one monthly row.
        assert harness.evaluator.requests[-1][2] == test_horizon
        assert [(row["step"], row["start"], row["end"]) for row in result.value["record"]] == [
            (1, "20250701", "20250731")
        ]
        assert [row["step"] for row in result.value["candidate_by_step"]] == [1]


# What a strategy could write into a failure on data the record has not taken:
# a marker, a number, a day inside the first step, the exception's type and the
# worker's stderr; the number is also its container reading.
LEAKS = ("LEAKMARK", "918273645", "20250815", "ValueError", "StrategyRaised", "StrategyTimedOut", "stderr")


def _leaky(kind: type[Exception]) -> Exception:
    error = kind("ValueError: LEAKMARK 918273645.5 on 20250815; worker stderr: LEAKMARK")
    attach_strategy_resources(error, SimpleNamespace(resource_usage=lambda: {"peak_memory_bytes": 918273645}))
    return error


def _agent_readable(harness: _Harness, *returned: object) -> str:
    """What the session can read: the tool results as the dispatcher renders
    them (the transcript copies that rendering), the step tree and the run
    manifest."""

    parts = [
        f"{item} {json.dumps(item.to_record())}" if isinstance(item, ToolError) else json.dumps(item, default=str)
        for item in returned
    ]
    parts += [
        path.read_text(encoding="utf-8", errors="ignore")
        for path in (*harness.backtest.tree.root.rglob("*"), harness.session.root / "run_manifest.json")
        if path.is_file()
    ]
    return "\n".join(parts)


def test_a_failed_test_tells_the_session_its_class_alone() -> None:
    """A test whose replay fails records nothing and leaves the horizon where
    it was, and the session reads only the failure's class: the strategy's
    own message, its type, the day it failed, the worker's stderr and the
    container readings, all the strategy's to shape on a step not yet
    recorded, stay with the host, which keeps them whole. A second host
    failure in a row ends the attempt with a reason as bare, since a resumed
    attempt reads it."""

    with TemporaryDirectory() as tmp:
        harness = _Harness(Path(tmp), validates_per_step=4)
        good = harness.node("a", "1")
        raised, slow, environment = harness.node("s", "5"), harness.node("t", "7"), harness.node("e", "6")
        harness.evaluator.raise_for = {
            "_ = 5": _leaky(StrategyRaised),
            "_ = 7": _leaky(StrategyTimedOut),
            "_ = 6": _leaky(StrategyExecutionError),
        }
        returned: list[object] = []
        for node, cause, sentence in (
            (raised, "strategy", "The candidate failed on the validation data: its own code raised."),
            (slow, "environment", "a fit or generate_orders call ran past its clock (cause environment)"),
        ):
            with pytest.raises(ToolError) as failed:
                harness.test.invoke({"candidate": node})
            assert failed.value.error_type == "test_replay_failed" and failed.value.details == {"cause": cause}
            assert "test horizon did not move" in str(failed.value) and sentence in str(failed.value)
            returned.append(failed.value)
        with pytest.raises(EnvironmentBlocked, match="2 replays failed on the environment") as blocked:
            harness.test.invoke({"candidate": environment})
        returned.append(blocked.value.reason)
        assert harness.records() == [] and harness.backtest.test_horizon == "20250630"
        assert harness.backtest.test_replays == 3
        readable = _agent_readable(harness, *returned)
        assert [leak for leak in LEAKS if leak in readable] == []
        kept = session_tools.validation_period_failures(harness.backtest.experiment_dir)
        assert [(row["tool"], row["step"], row["leg"], row["cause"]) for row in kept] == [
            ("test", 1, raised, "strategy"), ("test", 1, slow, "environment"), ("test", 1, environment, "environment")
        ]
        assert all("LEAKMARK 918273645.5 on 20250815" in row["error"] for row in kept)
        assert all(row["resources"] == {"peak_memory_bytes": 918273645} for row in kept)
        # A good candidate still advances.
        assert harness.test.invoke({"candidate": good}).value["step"] == 1


def test_a_failed_revealed_validation_tells_the_session_its_class_alone() -> None:
    """Over the revealed steps a failed candidate is reported as a failed test
    is: its row, its dead end and its run-manifest line carry its class alone,
    no readings and no wall clock, and the host keeps the rest. A batch none of
    whose candidates completed is not counted and leaves the record alone, and
    a second batch the environment failed whole on the same span ends the
    attempt, as on any span."""

    with TemporaryDirectory() as tmp:
        harness = _Harness(Path(tmp))
        harness.test.invoke({"candidate": harness.node("a", "1")})
        harness.session.candidate("s", _strategy("5"))
        harness.session.candidate("e", _strategy("6"))
        harness.evaluator.raise_for = {"_ = 5": _leaky(StrategyRaised), "_ = 6": _leaky(StrategyExecutionError)}
        ledger = harness.backtest.ledger.path
        before = (ledger.read_bytes(), json.dumps(harness.backtest.tests), harness.backtest.test_horizon)
        with pytest.raises(ToolError) as mixed:
            harness.session.call("s", "e", span="revealed")
        assert mixed.value.error_type == "validation_failed" and "not counted" in str(mixed.value)
        assert [(row["name"], row["cause"], row["error"]) for row in mixed.value.details["candidates"]] == [
            ("s", "strategy", "daily Validation failed: its own code raised"),
            ("e", "environment", "daily Validation failed: the host failed the replay"),
        ]
        assert all(set(row) == {"name", "control", "status", "cause", "error"} for row in mixed.value.details["candidates"])
        with pytest.raises(ToolError) as hosted:
            harness.session.call("e", span="revealed")
        with pytest.raises(EnvironmentBlocked, match="span revealed:1: 2 batches") as blocked:
            harness.session.call("e", span="revealed")
        assert harness.backtest.validates_in_interval == 0
        assert (ledger.read_bytes(), json.dumps(harness.backtest.tests), harness.backtest.test_horizon) == before
        readable = _agent_readable(harness, mixed.value, hosted.value, blocked.value.reason)
        assert [leak for leak in LEAKS if leak in readable] == []
        kept = session_tools.validation_period_failures(harness.backtest.experiment_dir)
        assert [(row["tool"], row["span"], row["candidate"], row["cause"]) for row in kept] == [
            ("validate", "revealed:1", "s", "strategy"),
            ("validate", "revealed:1", "e", "environment"),
            ("validate", "revealed:1", "e", "environment"),
            ("validate", "revealed:1", "e", "environment"),
        ]
        assert all("LEAKMARK 918273645.5 on 20250815" in row["error"] for row in kept)
        # Nor does a card that ran out name the siblings that shared it: the
        # note would say what the class does not.
        contended = session_tools._Replayed(None, GpuMemoryContention("CUDA out of memory"), 0.0, 1.0, 0)
        assert session_tools.leg_row(
            contended, period=True, experiment_dir=harness.backtest.experiment_dir, sharers=["s"], tool="validate"
        ) == {"status": "failed", "cause": "environment", "error": "the host failed the replay"}


def test_a_revealed_node_carries_what_a_test_returns() -> None:
    """A revealed node exposes what a test does and nothing day-level: its row
    has no result_ref and no container readings, the node no attachment and
    whole-span scalars alone, and so does its run-manifest line. The host
    keeps the full record."""

    with TemporaryDirectory() as tmp:
        harness = _Harness(Path(tmp))
        harness.test.invoke({"candidate": harness.node("a", "1")})
        replay = harness.evaluator.evaluate

        def measured(request, **kwargs):
            # A replay that read its container, as a real one does.
            result = replay(request, **kwargs)
            return EvaluationResult({**result.summary, "resources": {"peak_memory_bytes": 918273645}}, result.result_ref)

        harness.evaluator.evaluate = measured
        [row] = harness.session.call("a", span="revealed").value["candidates"]
        assert "result_ref" not in row and "resources" not in row
        node_id = harness.node_of(row)
        [node] = [item for item in harness.backtest.tree.nodes() if item["node_id"] == node_id]
        assert node["attachments"] == {} and not (harness.backtest.tree.root / node_id / "validation").exists()
        assert node["metrics"] and all(not isinstance(value, (dict, list)) for value in node["metrics"].values())
        readable = _agent_readable(harness, row)
        # The revealed window is the first step: no day strictly inside it is
        # anywhere the session reads, nor is the container reading.
        assert [day for day in DATE.findall(readable) if "20250701" < day < "20250930"] == []
        assert "918273645" not in readable
        assert Path(harness.backtest.steps[-1].validation.result_ref).is_file()


def _node_shape(harness: _Harness, node_id: str) -> tuple[object, ...]:
    """What a Step node is made of, its ids and values aside."""

    node = next(item for item in harness.backtest.tree.nodes() if item["node_id"] == node_id)
    return (sorted(node), sorted(node["attachments"]), sorted(node["metadata"]), sorted(node["metrics"]), node["metadata"]["span"])


def test_a_full_span_validate_reads_each_candidate_over_the_tested_steps_once_a_step_is_tested() -> None:
    """Before the first test a full-span call replays the research years
    alone, as it always did. Once k steps are tested it also replays each
    completed candidate over them as span revealed does, and the row carries
    that reading as revealed: what a revealed row and a test of the same bytes
    read, its own threshold kept, steps 1..k and no later. The node is the
    full-span node it always was -- same files, same research readings,
    restorable and testable --, the record and horizon stay, the call counts
    once, and no day inside the tested steps reaches what the session reads."""

    with TemporaryDirectory() as tmp:
        harness = _Harness(Path(tmp), validates_per_step=6)
        requests = harness.evaluator.requests
        harness.session.candidate("a", _strategy("1"))
        before = harness.session.call("a").value
        assert requests == [("20210701", "20250630", None)] and "revealed" not in json.dumps(before)
        first = before["candidates"][0]
        tested = harness.test.invoke({"candidate": harness.node_of(first)}).value

        ledger = harness.backtest.ledger.path
        record = (ledger.read_bytes(), harness.backtest.test_horizon)
        harness.session.candidate("b", _strategy("2"))
        requests.clear()
        after = harness.session.call("a", "b").value
        # The research replays as before, then each candidate over the tested step.
        assert requests == [("20210701", "20250630", None)] * 2 + [("20250701", "20260630", "20250930")] * 2
        assert (ledger.read_bytes(), harness.backtest.test_horizon) == record
        assert after["validates_in_step"] == harness.backtest.validates_in_interval == 1
        assert session_tools._validates_since(harness.backtest.tree, harness.records()[-1]["recorded_at"]) == 1
        assert after["span"] == before["span"] and after["threshold"] == before["threshold"]
        same, other = after["candidates"]
        assert {key: same[key] for key in ("active", "book", "by_year")} == {key: first[key] for key in ("active", "book", "by_year")}
        # The tested bytes read over the step what their test read ...
        assert list(same["revealed"]) == ["active", "book", "by_step"]
        assert same["revealed"]["by_step"] == tested["candidate_by_step"]
        assert same["revealed"]["book"] == tested["whole_replay"]["book"]
        active = dict(same["revealed"]["active"])
        threshold = active.pop("threshold")
        assert active == tested["whole_replay"]["active"]
        # ... and other bytes what span revealed reads of them.
        revealed = harness.session.call("b", span="revealed").value
        [row] = revealed["candidates"]
        assert other["revealed"] == {
            "active": {**row["active"], "threshold": revealed["threshold"]},
            "book": row["book"],
            "by_step": row["by_step"],
        }
        assert threshold == revealed["threshold"] != after["threshold"]

        # The node is a full-span node like one made before the first test.
        assert _node_shape(harness, harness.node_of(other)) == _node_shape(harness, harness.node_of(first))
        step = next(item for item in harness.backtest.steps if item.step_id == harness.node_of(other))
        assert step.span == "full" and json.loads(Path(step.validation.result_ref).read_text())["end"] == "20250630"
        assert harness.session.rollback.invoke({"node_id": harness.node_of(other)}).ok
        assert (harness.session.output / "main.py").read_text(encoding="utf-8") == _strategy("2")
        assert harness.test.invoke({"candidate": harness.node_of(other)}).value["candidate"]["node_id"] == harness.node_of(other)

        # Two steps tested: the reading covers both and stops at the second.
        harness.session.candidate("c", _strategy("3"))
        requests.clear()
        later = harness.session.call("c").value
        assert requests == [("20210701", "20250630", None), ("20250701", "20260630", "20251231")]
        assert [item["step"] for item in later["candidates"][0]["revealed"]["by_step"]] == [1, 2]
        # A year span is what it was.
        requests.clear()
        year = harness.session.call("c", span="Y1").value
        assert requests == [("20210701", "20220630", None)] and "revealed" not in json.dumps(year)
        readable = _agent_readable(harness, before, after, later, year)
        assert [day for day in DATE.findall(readable) if "20250701" < day < "20251231" and day != "20250930"] == []


def test_a_failed_reading_over_the_tested_steps_reports_its_class_and_leaves_the_node_testable() -> None:
    """A candidate whose research replay completed and whose replay over the
    tested steps failed is a full-span node like any other -- recorded,
    counted, testable -- and its revealed block is the failure's class alone,
    the host keeping the rest, as for a failed revealed candidate. A candidate
    whose research replay failed fails as it always did and is not replayed
    over the steps."""

    with TemporaryDirectory() as tmp:
        harness = _Harness(Path(tmp), raise_for={"_ = 9": StrategyRaised("KeyError: 'close'")})
        harness.test.invoke({"candidate": harness.node("a", "1")})
        harness.evaluator.validation_raise_for = {"_ = 5": _leaky(StrategyRaised), "_ = 6": _leaky(StrategyExecutionError)}
        for name, marker in (("s", "5"), ("e", "6"), ("r", "9"), ("b", "2")):
            harness.session.candidate(name, _strategy(marker))
        result = harness.session.call("s", "e")
        assert result.ok and result.value["failed"] == 0 and result.value["validates_in_step"] == 1
        raised, hosted = result.value["candidates"]
        assert raised["revealed"] == {"status": "failed", "cause": "strategy", "error": "its own code raised"}
        assert hosted["revealed"] == {"status": "failed", "cause": "environment", "error": "the host failed the replay"}
        readable = _agent_readable(harness, result.value)
        assert [leak for leak in LEAKS if leak in readable] == []
        kept = session_tools.validation_period_failures(harness.backtest.experiment_dir)
        assert [(row["tool"], row["span"], row["candidate"], row["cause"]) for row in kept] == [
            ("validate", "revealed:1", "s", "strategy"),
            ("validate", "revealed:1", "e", "environment"),
        ]
        assert all("LEAKMARK 918273645.5 on 20250815" in row["error"] for row in kept)

        harness.evaluator.requests.clear()
        mixed = harness.session.call("r", "b").value
        research, good = mixed["candidates"]
        assert research["status"] == "failed" and "KeyError: 'close'" in research["error"] and "revealed" not in research
        assert "by_step" in good["revealed"]
        assert [end_day for *_window, end_day in harness.evaluator.requests] == [None, None, "20250930"]

        # The candidates whose reading failed register and test as full-span nodes.
        harness.evaluator.validation_raise_for = {}
        for row in (raised, hosted):
            assert harness.test.invoke({"candidate": harness.node_of(row)}).value["candidate"]["node_id"] == harness.node_of(row)


def test_the_readings_over_the_tested_steps_replay_after_the_research_replays_at_the_call_width() -> None:
    """A full-span call replays the research years first, under the width,
    cards and clocks a call before any test has, and only then its candidates
    over the tested steps, at the same batch_validate_max_concurrency: a lone
    candidate's research replay still attaches every card under the base
    clocks."""

    with TemporaryDirectory() as tmp:
        harness = _Harness(Path(tmp), max_concurrency=2, validates_per_step=6)
        harness.test.invoke({"candidate": harness.node("a", "1")})
        cards = SandboxConfig(spec=SandboxSpec(gpu=(1, 4), gpu_count=2))
        base = (cards.timeout_seconds, cards.fit_timeout_seconds)
        widened = (2 * cards.timeout_seconds, 2 * cards.fit_timeout_seconds)
        harness.evaluator.sandbox = cards
        for name, marker in (("x", "21"), ("y", "22"), ("z", "23")):
            harness.session.candidate(name, _strategy(marker))
        legs, requests = harness.evaluator.legs, harness.evaluator.requests
        legs.clear()
        requests.clear()
        assert harness.session.call("x", "y").ok
        assert [end_day for *_window, end_day in requests] == [None, None, "20250930", "20250930"]
        assert {(card, clocks) for _source, card, clocks in legs} == {((1,), widened), ((4,), widened)}
        legs.clear()
        assert harness.session.call("z").ok
        assert legs == [(_strategy("23"), None, base)] * 2


def test_a_seed_replicate_whose_book_repeats_the_candidate_is_named_in_the_test_result() -> None:
    """A replicate registers on its bytes, one seed line from the candidate's,
    whatever the seed does. One whose book repeats the candidate's on every
    day of the test's replay is no other draw of the strategy: the result
    names it, and names none while the replicates differ."""

    with TemporaryDirectory() as tmp:
        harness = _Harness(Path(tmp))
        nominee, second = (harness.seeded(name, seed) for name, seed in (("a", 1000), ("b", 2000)))
        call = {"candidate": nominee, "seed_replicates": [second]}
        assert "seed_replicates_identical_to_candidate" not in harness.test.invoke(call).value
        harness.evaluator.seedless = True
        value = harness.test.invoke(call).value
        assert value["seed_replicates_identical_to_candidate"] == harness.backtest.named([second])


def test_seed_replicates_are_replayed_beside_the_candidate_and_read_step_by_step() -> None:
    """Every test that names seed replicates replays each beside the candidate
    from the validation start: each candidate_by_step row reads every
    replicate over its step, the record keeps their recorded entries beside
    the candidate's, and what the candidate reads -- its rows, its whole
    replay, the record's significance -- is what it reads alone."""

    with TemporaryDirectory() as tmp, TemporaryDirectory() as alone_tmp:
        harness = _Harness(Path(tmp))
        nominee, second, third = (harness.seeded(name, seed) for name, seed in (("a", 1000), ("b", 2000), ("c", 3000)))
        handles = harness.backtest.named([second, third])
        first = harness.test.invoke({"candidate": nominee, "seed_replicates": handles}).value
        # Three replays from the validation start to the new horizon, one per leg.
        assert harness.evaluator.requests[-3:] == [("20250701", "20260630", "20250930")] * 3
        [record] = harness.records()
        assert record["candidate"]["seed_replicates"] == [second, third]
        steps = {item.step_id: item for item in harness.backtest.steps}
        assert [(item["step_id"], item["revision_id"]) for item in record["replicates"]] == [
            (second, steps[second].revision_id),
            (third, steps[third].revision_id),
        ]
        assert all((item["entry"]["start"], item["entry"]["end"]) == ("20250701", "20250930") for item in record["replicates"])
        # Each replicate's row is its own replay's reading over the step.
        revision = harness.backtest.artifact_store.revision(steps[second].revision_id)
        own = harness.evaluator.evaluate(
            harness.backtest.validation_request(revision, harness.backtest.request.validation), end_day="20250930"
        )
        expected = step_entry(*replay_and_analysis(own.result_ref), start="20250701", end="20250930")
        # The host registers the last test's replicates by their full ids.
        assert first["candidate"]["seed_replicates"] == [second, third]
        [row] = first["candidate_by_step"]
        assert [cell["handle"] for cell in row["seed_replicates"]] == handles
        cell = row["seed_replicates"][0]
        assert list(cell) == ["handle", "active_return", "return"]
        for key in ("active_return", "return"):
            assert cell[key] == pytest.approx(expected[key], abs=1e-6), key
        assert cell["active_return"] != pytest.approx(row["active_return"], abs=1e-6)
        # The record carries the replicates' recorded entries, by handle.
        assert first["record"][0]["seed_replicates"] == [
            {
                "handle": handle,
                "active_return": pytest.approx(item["entry"]["active_return"], abs=1e-6),
                "return": pytest.approx(item["entry"]["return"], abs=1e-6),
            }
            for handle, item in zip(handles, record["replicates"], strict=True)
        ]
        # The next test, naming them by full id, reads them over every step so far.
        later = harness.test.invoke({"candidate": nominee, "seed_replicates": [second, third]}).value
        assert [row["step"] for row in later["candidate_by_step"]] == [1, 2]
        assert later["candidate_by_step"][0]["seed_replicates"] == row["seed_replicates"]
        assert [cell["handle"] for cell in later["candidate_by_step"][1]["seed_replicates"]] == handles
        assert [len(row["seed_replicates"]) for row in later["record"]] == [2, 2]

        # The same candidate tested alone reads the same as it did beside them.
        solo = _Harness(Path(alone_tmp))
        solo.seeded("a", 1000)
        alone = [solo.test.invoke({"candidate": solo.backtest.steps[0].step_id}).value for _ in range(2)][-1]
        assert [
            {k: v for k, v in row.items() if k != "seed_replicates"} for row in later["candidate_by_step"]
        ] == alone["candidate_by_step"]
        assert later["significance"] == alone["significance"] and later["whole_replay"] == alone["whole_replay"]


def test_a_replicate_that_raises_is_a_reading_and_one_the_host_fails_fails_the_step() -> None:
    """A replicate whose own code raises is recorded with its error and the
    step stands, as forward reads one, and the session reads that failure's
    class alone; a replicate the host failed measured nothing, so the whole
    step fails as a host failure of the candidate does: nothing is recorded,
    the horizon stays, and the call may be resent."""

    with TemporaryDirectory() as tmp:
        harness = _Harness(Path(tmp))
        nominee, raised, hosted = (harness.seeded(name, seed) for name, seed in (("a", 1000), ("b", 2000), ("c", 3000)))
        host_failure = StrategyExecutionError("Docker generate_orders failed: timeout")
        harness.evaluator.raise_for = {"SEED_BASE = 3000": host_failure}
        handle = harness.backtest.named([hosted])[0]
        with pytest.raises(ToolError) as failed:
            harness.test.invoke({"candidate": nominee, "seed_replicates": [raised, hosted]})
        assert failed.value.error_type == "test_replay_failed"
        assert failed.value.details["cause"] == "environment" and failed.value.details["seed_replicate"] == handle
        assert f"Seed replicate {handle} failed" in str(failed.value) and "resent unchanged" in str(failed.value)
        assert harness.records() == [] and harness.backtest.test_horizon == "20250630"
        # It counts toward ending the attempt like the candidate's own host failure.
        with pytest.raises(EnvironmentBlocked, match="2 replays failed on the environment"):
            harness.test.invoke({"candidate": nominee, "seed_replicates": [hosted]})
        assert harness.records() == []

        harness.evaluator.raise_for = {"SEED_BASE = 2000": StrategyRaised("KeyError: 'close'")}
        result = harness.test.invoke({"candidate": nominee, "seed_replicates": [raised, hosted]})
        assert result.ok and result.value["step"] == 1 and harness.backtest.test_horizon == "20250930"
        [record] = harness.records()
        error_row, completed = record["replicates"]
        assert (error_row["step_id"], error_row["result_ref"]) == (raised, None) and "entry" not in error_row
        assert "KeyError: 'close'" in error_row["strategy_error"]
        assert error_row["failure"] == "its own code raised"
        assert completed["step_id"] == hosted and completed["entry"]["end"] == "20250930"
        name = harness.backtest.named([raised])[0]
        [row] = result.value["candidate_by_step"]
        assert row["seed_replicates"][0] == {"handle": name, "strategy_error": "its own code raised"}
        assert "KeyError" not in json.dumps(result.value)
        assert result.value["record"][0]["seed_replicates"][0] == row["seed_replicates"][0]
        assert harness.backtest.test_replays == 3


def _bdays(start: str, end: str) -> int:
    return len(pd.bdate_range(start, end))


def test_a_test_of_bytes_tested_before_compares_its_book_with_that_replay() -> None:
    """A test of bytes an earlier test replayed reads its book beside the
    latest such replay over the days that replay covered, in the reply and in
    the step's ledger record. The first test of some bytes, and a switch to
    new bytes, carries no comparison; a return to earlier bytes compares with
    their latest test."""

    with TemporaryDirectory() as tmp:
        harness = _Harness(Path(tmp))
        a, b = harness.node("a", "1"), harness.node("b", "2")
        [handle] = harness.backtest.named([a])
        first = harness.test.invoke({"candidate": a}).value
        assert "reproduction" not in first and "reproduction" not in harness.records()[0]
        second = harness.test.invoke({"candidate": a}).value
        block = {"reproduced": True, "days": _bdays("20250701", "20250930"), "differing_days": 0, "against_step": 1}
        assert second["reproduction"] == [{"handle": handle, **block}]
        assert harness.records()[1]["reproduction"] == [{"step_id": a, **block}]
        assert list(second) == [
            "status", "step", "steps", "steps_left", "test_horizon", "candidate", "replay",
            "whole_replay", "candidate_by_step", "reproduction", "record", "significance",
        ]
        third = harness.test.invoke({"candidate": b}).value
        assert "reproduction" not in third and "reproduction" not in harness.records()[2]
        fourth = harness.test.invoke({"candidate": a}).value
        assert fourth["reproduction"] == [
            {"handle": handle, "reproduced": True, "days": _bdays("20250701", "20251231"), "differing_days": 0, "against_step": 2}
        ]


def test_a_leg_whose_book_moves_between_replays_reads_as_not_reproduced() -> None:
    """A replicate whose book moves on one day between two tests of its bytes
    reads as not reproduced, with that day and the earlier test's step, while
    the candidate beside it reproduces; a candidate that moves reads so
    against its own latest test. The step is recorded either way."""

    with TemporaryDirectory() as tmp:
        harness = _Harness(Path(tmp))
        nominee, second, third = (harness.seeded(name, seed) for name, seed in (("a", 1000), ("b", 2000), ("c", 3000)))
        handles = harness.backtest.named([nominee, second, third])
        harness.test.invoke({"candidate": nominee, "seed_replicates": [second, third]})
        harness.evaluator.drift = {"SEED_BASE = 2000": "20250805"}
        result = harness.test.invoke({"candidate": nominee, "seed_replicates": [second, third]})
        days = _bdays("20250701", "20250930")
        same = {"reproduced": True, "days": days, "differing_days": 0, "against_step": 1}
        assert result.value["reproduction"] == [
            {"handle": handles[0], **same},
            {"handle": handles[1], "reproduced": False, "days": days, "differing_days": 1, "against_step": 1},
            {"handle": handles[2], **same},
        ]
        assert [(row["step_id"], row["reproduced"]) for row in harness.records()[1]["reproduction"]] == [
            (nominee, True), (second, False), (third, True),
        ]
        harness.evaluator.drift = {"SEED_BASE = 1000": "20250805"}
        moved = harness.test.invoke({"candidate": nominee}).value
        assert moved["reproduction"] == [
            {"handle": handles[0], "reproduced": False, "days": _bdays("20250701", "20251231"), "differing_days": 1, "against_step": 2}
        ]
        assert [row["step"] for row in harness.records()] == [1, 2, 3]


def test_a_resumed_attempt_compares_with_tests_recorded_before_the_comparison_existed() -> None:
    """A test_step record written before tests compared replays carries no
    reproduction: a resumed attempt reads it as before, and a test of the
    same bytes compares with it. An earlier replay the record names but the
    disk lacks ends the attempt before the replay, as it ends a resume."""

    with TemporaryDirectory() as tmp:
        harness = _Harness(Path(tmp))
        node = harness.node("a", "1")
        for _step in range(2):
            harness.test.invoke({"candidate": node})
        # The ledger as an earlier version wrote it, read back as a resumed
        # attempt reads it (``tests_before``, ``SessionValidations.tests``).
        ledger = harness.backtest.ledger.path
        rows = [json.loads(line) for line in ledger.read_text(encoding="utf-8").splitlines()]
        for row in rows:
            row.pop("reproduction", None)
        ledger.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
        harness.backtest.tests = [dict(row) for row in harness.records()]
        resumed = harness.test.invoke({"candidate": node}).value
        assert [(row["step"], row["candidate"]) for row in resumed["record"]] == [
            (1, "valid_001"), (2, "valid_001"), (3, "valid_001"),
        ]
        assert resumed["reproduction"] == [
            {"handle": "valid_001", "reproduced": True, "days": _bdays("20250701", "20251231"), "differing_days": 0, "against_step": 2}
        ]
        assert validation_record.candidate_changes(harness.backtest.ledger.read()) == 0
        shutil.rmtree(Path(harness.records()[2]["replay"]["result_ref"]).parent)
        replays = len(harness.evaluator.requests)
        with pytest.raises(EnvironmentBlocked, match=r"test step 4: .*is recorded but not on disk"):
            harness.test.invoke({"candidate": node})
        assert len(harness.records()) == 3 and len(harness.evaluator.requests) == replays


def test_a_test_replays_its_legs_under_the_card_and_clock_rules_of_validate() -> None:
    """The candidate and its replicates replay as validate's candidates do, at
    batch_validate_max_concurrency at once: side by side, each leg on one of
    the experiment's cards under both strategy clocks widened to the width;
    a lone replay, of a test or of a validate, attaches every card under the
    base clocks. So a candidate's environment depends only on the width,
    never on which tool replays it."""

    with TemporaryDirectory() as tmp:
        harness = _Harness(Path(tmp), max_concurrency=2)
        nominee, second, third = (harness.seeded(name, seed) for name, seed in (("a", 1000), ("b", 2000), ("c", 3000)))
        cards = SandboxConfig(spec=SandboxSpec(gpu=(1, 4), gpu_count=2))
        base = (cards.timeout_seconds, cards.fit_timeout_seconds)
        widened = (2 * cards.timeout_seconds, 2 * cards.fit_timeout_seconds)
        harness.evaluator.sandbox = cards
        legs = harness.evaluator.legs
        legs.clear()
        harness.test.invoke({"candidate": nominee, "seed_replicates": [second, third]})
        assert sorted(source for source, _card, _clocks in legs) == sorted(_seeded(seed) for seed in (1000, 2000, 3000))
        assert {(card, clocks) for _source, card, clocks in legs} <= {((1,), widened), ((4,), widened)}
        assert harness.evaluator.sandbox is cards
        legs.clear()
        harness.test.invoke({"candidate": nominee})
        assert legs == [(_seeded(1000), None, base)]
        # validate, at the same widths, under the same rules.
        for name, marker in (("x", "21"), ("y", "22"), ("z", "23")):
            harness.session.candidate(name, _strategy(marker))
        legs.clear()
        assert harness.session.call("x", "y", span="Y2").ok
        assert {(card, clocks) for _source, card, clocks in legs} == {((1,), widened), ((4,), widened)}
        legs.clear()
        assert harness.session.call("z", span="Y2").ok
        assert [(card, clocks) for _source, card, clocks in legs] == [(None, base)]


def test_a_seed_that_lacks_the_prebuilt_asof_state_ends_the_attempt_by_name() -> None:
    with TemporaryDirectory() as tmp:
        harness = _Harness(Path(tmp))
        node = harness.node("a", "1")

        def missing(request):
            raise RuntimeError(f"the prebuilt view cache carries no prebuilt as-of state for replay slot {request.start}")

        harness.evaluator.require_prebuilt_asof_state = missing
        with pytest.raises(EnvironmentBlocked, match=r"test step 1: .*no prebuilt as-of state for replay slot 20250701"):
            harness.test.invoke({"candidate": node})
        assert harness.records() == [] and harness.evaluator.requests[-1][2] is None


def test_a_completed_record_equals_the_record_of_successive_tests() -> None:
    """With a deterministic replay, the entries one whole-period replay yields
    for the remaining steps are the entries successive tests would have
    recorded: what the host's completion of an early stop promises."""

    with TemporaryDirectory() as tmp:
        harness = _Harness(Path(tmp))
        node = harness.node("a", "1")
        steps = harness.steps()
        successive = []
        for _step in range(steps.count):
            successive.append(harness.test.invoke({"candidate": node}).value)
        entries = [dict(row["entry"]) for row in harness.records()]
        revision = harness.backtest.artifact_store.revision(harness.backtest.steps[0].revision_id)
        whole = harness.evaluator.evaluate(harness.backtest.validation_request(revision, harness.backtest.request.validation))
        replay, analysis = replay_and_analysis(whole.result_ref)
        for step, entry in enumerate(entries, start=1):
            first, last = steps.window(step)
            assert step_entry(replay, analysis, start=first, end=last) == entry, step


def test_unified_validate_queue_runs_fast_revealed_while_slow_research_is_still_running() -> None:
    """Flattened single-wave async queue in ``ValidateTool``: once a test step
    exists, a fast candidate whose ``research`` replay completes immediately
    schedules and completes its ``revealed`` replay on the freed worker slot
    WITHOUT waiting at a barrier for a slow sibling's ``research`` replay."""

    import threading

    with TemporaryDirectory() as tmp:
        harness = _Harness(Path(tmp), max_concurrency=2, validates_per_step=6)
        first_node = harness.node("seed_step", "1")
        harness.test.invoke({"candidate": first_node})

        slow_research_entered = threading.Event()
        fast_revealed_finished = threading.Event()
        base_evaluate = harness.evaluator.evaluate

        def overlapping_evaluate(request, max_days=None, start_day=None, end_day=None):
            source = (Path(request.revision.output_path) / "main.py").read_text(encoding="utf-8")
            if "_ = 202" in source and end_day is None:
                slow_research_entered.set()
                # Block slow sibling's research replay until fast sibling's revealed replay finishes!
                assert fast_revealed_finished.wait(timeout=5.0), (
                    "two-wave barrier blocked fast candidate's revealed replay!"
                )
            if "_ = 101" in source and end_day is not None:
                assert slow_research_entered.wait(timeout=5.0)
                result = base_evaluate(request, max_days=max_days, start_day=start_day, end_day=end_day)
                fast_revealed_finished.set()
                return result
            return base_evaluate(request, max_days=max_days, start_day=start_day, end_day=end_day)

        harness.evaluator.evaluate = overlapping_evaluate
        harness.session.candidate("fast", _strategy("101"))
        harness.session.candidate("slow", _strategy("202"))
        res = harness.session.call("fast", "slow")
        assert res.ok
        assert fast_revealed_finished.is_set()
        assert all("by_step" in row["revealed"] for row in res.value["candidates"])


def test_registration_rejects_nondeterministic_candidate_before_advancing_test_horizon() -> None:
    """``SessionValidations.registration`` and ``TestTool`` reject a candidate
    with ``registration_nondeterministic`` when repeat verification detects
    nondeterminism (via backend ``verify_determinism`` or prior divergence)."""

    with TemporaryDirectory() as tmp:
        harness = _Harness(Path(tmp))
        good = harness.node("good", "1")
        flaky = harness.node("flaky", "2")

        def verify_determinism(request, _recorded_ref):
            source = (Path(request.revision.output_path) / "main.py").read_text(encoding="utf-8")
            if "_ = 2" in source:
                return False, "repeat probe diverged on day 1 (20210901)"
            return True, ""

        harness.evaluator.verify_determinism = verify_determinism  # type: ignore[attr-defined]
        reg = harness.backtest.registration(flaky)
        assert reg["passed"] is False
        assert reg["reasons"] == ["registration_nondeterministic"]

        with pytest.raises(ToolError) as refused:
            harness.test.invoke({"candidate": flaky})
        assert refused.value.error_type == "test_registration_refused"
        assert "registration_nondeterministic" in str(refused.value)
        assert harness.records() == []

        assert harness.test.invoke({"candidate": good}).ok
