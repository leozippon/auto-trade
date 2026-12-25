"""The validation record: step geometry, entries, the significance test and the ledger."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest

from autotrade.pipelines import validation_record, verdict
from autotrade.pipelines.calendar import Slot, step_windows
from autotrade.pipelines.ledger import (
    LEDGER_RECORD_SCHEMA_VERSION,
    TEST_STEP_RECORD_TYPE,
    ExperimentLedger,
)
from autotrade.pipelines.validation_record import (
    SOURCE_HOST_COMPLETION,
    SOURCE_TEST,
    ValidationSteps,
    candidate_changes,
    horizon_after,
    record_significance,
    step_entry,
    step_table,
)

VALIDATION = (
    Slot("Y6", "20200801", "20210731", "20210731"),
    Slot("Y7", "20210801", "20220731", "20220731"),
)
HEAD = {
    "experiment_id": "experiment",
    "epoch_id": "research",
    "fold_id": "research",
    "run_id": "run_1",
    "session_key": "research",
}


def test_step_windows_tile_whole_months_and_refuse_a_ragged_period() -> None:
    quarters = step_windows("20200801", "20250731", 3)
    assert len(quarters) == 20
    assert quarters[0] == ("20200801", "20201031") and quarters[-1] == ("20250501", "20250731")
    assert len(step_windows("20200801", "20250731", 1)) == 60
    # Month ends and leap days need no special case.
    assert step_windows("20231201", "20240229", 1) == (("20231201", "20231231"), ("20240101", "20240131"), ("20240201", "20240229"))
    for start, end, months in (("20200801", "20250731", 7), ("20200802", "20250731", 3), ("20200801", "20250730", 3)):
        with pytest.raises(ValueError):
            step_windows(start, end, months)
    with pytest.raises(ValueError, match="positive number of months"):
        step_windows("20200801", "20250731", 0)


def test_the_validation_steps_know_their_test_horizon() -> None:
    steps = ValidationSteps.of(VALIDATION, 3)
    assert (steps.start, steps.end, steps.count) == ("20200801", "20220731", 8)
    # Before any test the test horizon is the day before the validation start.
    assert steps.horizon_after(0) == "20200731"
    assert steps.horizon_after(1) == "20201031" and steps.horizon_after(8) == "20220731"
    assert steps.window(1) == ("20200801", "20201031") and steps.window(8) == ("20220501", "20220731")
    # The test horizon never moves backwards: every step ends after the one before.
    horizons = [steps.horizon_after(k) for k in range(steps.count + 1)]
    assert horizons == sorted(horizons) and len(set(horizons)) == len(horizons)
    for wrong in (0, 9):
        with pytest.raises(ValueError):
            steps.window(wrong)
    with pytest.raises(ValueError):
        steps.horizon_after(9)


def _days(start: str, count: int) -> list[str]:
    import pandas as pd

    return [day.strftime("%Y%m%d") for day in pd.bdate_range(start, periods=count)]


def _replay(days: list[str], rng: np.random.Generator, *, edge: float = 0.002):
    """A replay record and its style sidecar over ``days``: a book with a
    daily edge over its random baseline, a benchmark and two factor legs."""

    market = rng.normal(0.0003, 0.008, len(days))
    size = rng.normal(0.0, 0.003, len(days))
    value = rng.normal(0.0, 0.003, len(days))
    turnover = np.random.default_rng(len(days)).normal(0.0005, 0.004, len(days))
    baselines = market + rng.normal(0.0, 0.002, len(days))
    strategy = baselines + edge + rng.normal(0.0, 0.004, len(days))
    equity = 100_000.0
    curve = []
    executions = []
    for index, (day, value_) in enumerate(zip(days, strategy, strict=True)):
        equity *= 1.0 + value_
        curve.append({"trade_date": day, "equity": equity, "cash": equity * 0.2, "initial_equity": 100_000.0})
        if index % 5 == 0:
            executions.append(
                {
                    "status": "filled",
                    "action": "buy",
                    "matched_at": f"{day[:4]}-{day[4:6]}-{day[6:]}T09:30:00+08:00",
                    "price": 10.0,
                    "quantity": 1000,
                    "commission": 5.0,
                    "stamp_duty": 0.0,
                }
            )
    replay = {"equity_curve": curve, "executions": executions}
    analysis = {
        "strategy_daily": [[day, float(v)] for day, v in zip(days, strategy, strict=True)],
        "baseline_daily": [[day, float(v)] for day, v in zip(days, baselines, strict=True)],
        "benchmark_daily": [[day, float(v)] for day, v in zip(days, market, strict=True)],
        "size_factor_daily": [[day, float(v)] for day, v in zip(days, size, strict=True)],
        "value_factor_daily": [[day, float(v)] for day, v in zip(days, value, strict=True)],
        "turnover_factor_daily": [[day, float(v)] for day, v in zip(days, turnover, strict=True)],
    }
    return replay, analysis


def test_an_entry_reads_one_window_of_a_replay_and_nothing_outside_it() -> None:
    days = _days("20200803", 70)
    replay, analysis = _replay(days, np.random.default_rng(1))
    entry = step_entry(replay, analysis, start="20200801", end="20201031")
    inside = [day for day in days if day <= "20201031"]
    assert entry["days"] == len(inside) and [row[0] for row in entry["daily"]] == inside
    assert entry["fees"] == pytest.approx(5.0 * math.ceil(len(inside) / 5))
    assert entry["active_return"] == pytest.approx(entry["return"] - entry["baseline_return"])
    assert entry["index_return"] is not None and entry["turnover"] > 0
    assert 0 <= entry["max_drawdown"] < 1
    with pytest.raises(ValueError, match="holds no day"):
        step_entry(replay, analysis, start="20210801", end="20211031")
    # A replay without a random baseline over the window is no entry.
    partial = {**analysis, "baseline_daily": analysis["baseline_daily"][1:]}
    with pytest.raises(ValueError, match="random baseline"):
        step_entry(replay, partial, start="20200801", end="20201031")
    # The table a test returns reads its replay step by step: one row per
    # step up to the one tested, each the step's entry without daily rows.
    monthly = ValidationSteps("20200801", "20201031", step_windows("20200801", "20201031", 1))
    rows = step_table(replay, analysis, monthly, through=3)
    assert [(row["step"], row["start"], row["end"]) for row in rows] == [
        (1, "20200801", "20200831"),
        (2, "20200901", "20200930"),
        (3, "20201001", "20201031"),
    ]
    assert all("daily" not in row for row in rows)
    assert sum(row["days"] for row in rows) == entry["days"]
    quarterly = ValidationSteps("20200801", "20210731", step_windows("20200801", "20210731", 3))
    [quarter] = step_table(replay, analysis, quarterly, through=1)
    assert {key: value for key, value in quarter.items() if key != "step"} == {
        key: value for key, value in entry.items() if key != "daily"
    }


def test_the_significance_test_reads_the_stitched_entries_with_the_threshold_for_their_length() -> None:
    days = _days("20200803", 250)
    replay, analysis = _replay(days, np.random.default_rng(2), edge=0.0005)
    steps = ValidationSteps("20200801", "20210731", step_windows("20200801", "20210731", 3))
    entries = [step_entry(replay, analysis, start=first, end=last) for first, last in steps.windows[:3]]
    stitched = record_significance(entries, alpha=0.05)
    assert stitched["steps"] == 3 and stitched["days"] == sum(entry["days"] for entry in entries)
    assert stitched["series"] == "active"
    assert stitched["years"] == pytest.approx(stitched["days"] / 244)
    assert stitched["threshold"] == pytest.approx(1.6449 / math.sqrt(stitched["years"]), abs=1e-3)
    assert 0 < stitched["p_value"] < 1 and stitched["unmeasured"] is None
    # The stitched reading equals the one whole-span reading over the same days.
    whole = step_entry(replay, analysis, start=steps.windows[0][0], end=steps.windows[2][1])
    alone = record_significance([whole], alpha=0.05)
    assert alone["residual_information_ratio"] == pytest.approx(stitched["residual_information_ratio"])
    assert alone["return"] == pytest.approx(stitched["return"])
    # Too few days to regress is said, not failed.
    short = record_significance([{**entries[0], "daily": entries[0]["daily"][:3]}], alpha=0.05)
    assert "unmeasured" in short and "residual_information_ratio" not in short
    assert "significant" not in short and "plain_excess" not in short
    assert record_significance([], alpha=0.05)["unmeasured"] == "the record has no entry yet"


def _rally_entries(loading: float) -> list[dict[str, object]]:
    """Two entries of a book through a rally of 0.15 % a day whose names earn
    12 % a year after the legs, with ``loading`` on the market against its
    random baseline. The market and the noise are demeaned, so the active
    series' annualised mean is exactly ``0.12 + loading × 0.0015 × 244``."""

    days = _days("20200803", 250)
    rng = np.random.default_rng(7)
    market = rng.normal(0.0, 0.01, len(days))
    market += 0.0015 - market.mean()
    legs = rng.normal(0.0, 0.003, (3, len(days)))
    baseline = 0.9 * market + rng.normal(0.0, 0.003, len(days))
    noise = rng.normal(0.0, 0.003, len(days))
    active = 0.12 / 244 + loading * market + noise - noise.mean()
    rows = [
        [day, float(baseline[i] + active[i]), float(baseline[i]), float(market[i]), *map(float, legs[:, i])]
        for i, day in enumerate(days)
    ]
    return [{"daily": rows[:125], "turnover": 0.5}, {"daily": rows[125:], "turnover": 0.5}]


def test_a_record_that_lost_to_its_random_baseline_does_not_meet_the_bar_on_its_betas() -> None:
    """The residual credits a long-only book for leg loadings it cannot collect:
    a book that held lower-beta names than its random copies through a rally
    reads a residual IR above its threshold while the active series it earned
    has a negative mean. The record states that plain excess and does not
    meet the bar; the same names without the loading do."""

    lagged = record_significance(_rally_entries(-0.5), alpha=0.05)
    assert lagged["residual_information_ratio"] >= lagged["threshold"]
    assert lagged["plain_excess"] == pytest.approx(0.12 - 0.5 * 0.0015 * 244)
    assert lagged["significant"] is False
    held = record_significance(_rally_entries(0.0), alpha=0.05)
    assert held["residual_information_ratio"] >= held["threshold"]
    assert held["plain_excess"] == pytest.approx(0.12) and held["significant"] is True


def test_a_record_stored_on_three_legs_reads_as_it_was_and_never_beside_four() -> None:
    """Entries recorded before the turnover leg joined carry three legs a day
    and the record reads on those, as it read when it was stored; entries
    taken since carry four. A record holding both is refused: a regression
    never reads two leg sets as one series."""

    days = _days("20200803", 250)
    replay, analysis = _replay(days, np.random.default_rng(4), edge=0.0005)
    stored = {key: value for key, value in analysis.items() if key != "turnover_factor_daily"}
    steps = ValidationSteps("20200801", "20210731", step_windows("20200801", "20210731", 3))
    old = [step_entry(replay, stored, start=first, end=last) for first, last in steps.windows[:3]]
    new = [step_entry(replay, analysis, start=first, end=last) for first, last in steps.windows[:3]]
    assert {len(row) for entry in old for row in entry["daily"]} == {6}
    assert {len(row) for entry in new for row in entry["daily"]} == {7}

    three = record_significance(old, alpha=0.05)
    window = (steps.windows[0][0], steps.windows[2][1])
    assert {key: three[key] for key in ("residual_information_ratio", "market_beta", "size_beta", "value_beta")} == pytest.approx(
        {
            key: verdict.residual_reading(stored, start=window[0], end=window[1], alpha=0.05)[key]
            for key in ("residual_information_ratio", "market_beta", "size_beta", "value_beta")
        }
    )
    assert "turnover_beta" not in three
    assert "turnover_beta" in record_significance(new, alpha=0.05)
    with pytest.raises(ValueError, match="different factor legs"):
        record_significance([*old[:2], new[2]], alpha=0.05)


def test_the_ledger_records_each_step_once_in_order(tmp_path: Path) -> None:
    days = _days("20200803", 200)
    replay, analysis = _replay(days, np.random.default_rng(3))
    steps = ValidationSteps.of(VALIDATION, 3)
    ledger = ExperimentLedger(tmp_path / "ledger.jsonl")
    assert validation_record.test_step_records([]) == [] and horizon_after([], steps) == "20200731"

    def record(step: int, fingerprint: str, source: str = SOURCE_TEST) -> dict[str, object]:
        window = steps.window(step)
        return validation_record.test_step_record(
            head=HEAD,
            steps=steps,
            step=step,
            candidate={"step_id": f"node_{fingerprint}", "revision_id": "rev", "fingerprint": fingerprint, "seed_replicates": []},
            replay={"start": steps.start, "end": steps.horizon_after(step), "result_ref": "result.json"},
            entry=step_entry(replay, analysis, start=window[0], end=window[1]),
            registration={"passed": True, "reasons": []},
            source=source,
        )

    first = record(1, "aaa")
    assert first["record_type"] == TEST_STEP_RECORD_TYPE and first["test_horizon"] == "20201031"
    assert (first["window"], first["steps"], first["source"]) == ({"start": "20200801", "end": "20201031"}, 8, SOURCE_TEST)
    ledger.append(first)
    with pytest.raises(ValueError, match="already recorded test step 1"):
        ledger.append(record(1, "bbb"))
    # An entry that is not the step's own window is refused.
    with pytest.raises(ValueError, match="not step 2"):
        validation_record.test_step_record(
            head=HEAD, steps=steps, step=2, candidate=first["candidate"], replay=first["replay"],
            entry=first["entry"], registration={}, source=SOURCE_TEST,
        )
    with pytest.raises(ValueError, match="unknown test_step source"):
        record(2, "aaa", source="agent")
    ledger.append(record(2, "aaa"))
    ledger.append(record(3, "ccc", source=SOURCE_HOST_COMPLETION))
    rows = validation_record.test_step_records(ledger.read())
    assert [row["step"] for row in rows] == [1, 2, 3]
    assert horizon_after(ledger.read(), steps) == "20210430"
    assert candidate_changes(ledger.read()) == 1
    # A ledger whose steps skip one is corrupt for every reader.
    with pytest.raises(ValueError, match="contiguous"):
        validation_record.test_step_records([first, record(3, "ccc")])


def test_the_ledger_refuses_a_line_of_the_old_record_shape(tmp_path: Path) -> None:
    """A ledger line stamped schema_version 1 was written under the old keys
    (``frozen``, ``freeze_gate``): the reader refuses it rather than reading
    such an experiment as one that never registered."""

    path = tmp_path / "ledger.jsonl"
    path.write_text(
        json.dumps({**HEAD, "record_type": "research_session", "schema_version": 1, "frozen": {"artifact_id": "a"}})
        + "\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match=rf"ledger record schema_version 1 != {LEDGER_RECORD_SCHEMA_VERSION}"):
        ExperimentLedger(path).read()


def test_a_step_keeps_the_entries_of_its_replicates_beside_the_candidates_and_only_when_named(
    tmp_path: Path,
) -> None:
    """A test's seed replicates are recorded beside its candidate -- an entry
    over the same window, or the error their own code raised -- under the
    ledger's schema version; a step without them has no key, and the
    significance test and the readout read the candidate alone either way."""

    days = _days("20200803", 70)
    replay, analysis = _replay(days, np.random.default_rng(4))
    other, other_analysis = _replay(days, np.random.default_rng(5), edge=-0.002)
    steps = ValidationSteps.of(VALIDATION, 3)
    first, last = steps.window(1)
    step = {
        "head": HEAD,
        "steps": steps,
        "step": 1,
        "candidate": {"step_id": "node_a", "revision_id": "rev_a", "fingerprint": "aaa", "seed_replicates": ["node_b", "node_c"]},
        "replay": {"start": steps.start, "end": last, "result_ref": "a.json"},
        "entry": step_entry(replay, analysis, start=first, end=last),
        "registration": {"passed": True, "reasons": []},
        "source": SOURCE_TEST,
    }
    replicates = [
        {"step_id": "node_b", "revision_id": "rev_b", "result_ref": "b.json", "entry": step_entry(other, other_analysis, start=first, end=last)},
        {"step_id": "node_c", "revision_id": "rev_c", "result_ref": None, "strategy_error": "KeyError: 'close'"},
    ]
    alone = validation_record.test_step_record(**step)
    assert "replicates" not in alone
    ledger = ExperimentLedger(tmp_path / "ledger.jsonl")
    ledger.append(validation_record.test_step_record(**step, replicates=replicates))
    [read] = validation_record.test_step_records(ledger.read())
    assert read["schema_version"] == LEDGER_RECORD_SCHEMA_VERSION and read["replicates"] == replicates
    unread = {"slice": "forward", "error": "KeyError"}
    assert validation_record.readout([read], alpha=0.05, strategy_error=unread)["record"] == (
        validation_record.readout([alone], alpha=0.05, strategy_error=unread)["record"]
    )
    # A replicate entry over another window than the step's is refused.
    with pytest.raises(ValueError, match="not step 1"):
        validation_record.test_step_record(
            **step, replicates=[{**replicates[0], "entry": step_entry(other, other_analysis, start=first, end="20200930")}]
        )


def test_a_leg_is_compared_exactly_with_the_latest_earlier_replay_of_its_bytes() -> None:
    """The latest earlier test of a leg's bytes is found by role -- the
    candidate by fingerprint, a replicate by step and revision with a
    completed replay -- and its book is compared exactly over the days that
    test covered: one ulp differs, a day only one replay holds differs, a day
    after that test's horizon is not read."""

    def record(step: int, fingerprint: str, replicates: list[dict[str, object]]) -> dict[str, object]:
        return {
            "step": step,
            "candidate": {"fingerprint": fingerprint},
            "replay": {"end": "20200805", "result_ref": f"{step}.json"},
            "replicates": replicates,
        }

    tests = [
        record(1, "aaa", [{"step_id": "b", "revision_id": "rb", "result_ref": "1b.json"}]),
        record(2, "aaa", [{"step_id": "b", "revision_id": "rb", "result_ref": None}]),
        record(3, "ccc", []),
    ]
    found = validation_record.earlier_replays(tests, "aaa", [("b", "rb"), ("b", "rother")])
    assert [None if row is None else (row[0]["step"], row[1]) for row in found] == [(2, "2.json"), (1, "1b.json"), None]
    assert validation_record.earlier_replays(tests, "bbb") == [None]

    series = [["20200803", 0.01], ["20200804", -0.002], ["20200805", 0.003]]
    earlier = {"strategy_daily": series}

    def compared(now: list[list[object]]) -> dict[str, object]:
        return validation_record.reproduction(tests[1], earlier, {"strategy_daily": now})

    assert compared([*series, ["20200806", 0.5]]) == {"reproduced": True, "days": 3, "differing_days": 0, "against_step": 2}
    assert compared([series[0], ["20200804", math.nextafter(-0.002, 0.0)], series[2]])["differing_days"] == 1
    assert compared([series[0], series[2]]) == {"reproduced": False, "days": 3, "differing_days": 1, "against_step": 2}


def test_outlier_robust_twelve_quarter_scoring_rejects_single_quarter_mirage_and_passes_consistent_skill() -> None:
    """A 12-quarter validation record where 11 quarters fail (or sit flat) and
    one extreme quarter (like 2024 Q1) spikes by +9 sigma clears the naive
    full-span OLS residual-IR threshold, but fails Huber-trimmed IR and
    ex-best-step excess, so ``significant`` is False; a strategy with moderate
    consistent skill across all 12 quarters clears both and stays significant."""

    rng = np.random.default_rng(2024)
    n_steps = 12
    days_per_step = 61
    total_days = n_steps * days_per_step
    all_days = _days("20220801", total_days)

    def build_entries(step_alphas_ann: list[float]) -> list[dict[str, object]]:
        entries = []
        for k, alpha_ann in enumerate(step_alphas_ann):
            chunk_days = all_days[k * days_per_step : (k + 1) * days_per_step]
            market = rng.normal(0.0, 0.01, days_per_step)
            legs = rng.normal(0.0, 0.004, (3, days_per_step))
            baseline = 0.9 * market
            noise = rng.normal(0.0, 0.06 / math.sqrt(244), days_per_step)
            noise -= noise.mean()
            active = alpha_ann / 244.0 + noise
            daily = [
                [
                    day,
                    float(baseline[i] + active[i]),
                    float(baseline[i]),
                    float(market[i]),
                    float(legs[0, i]),
                    float(legs[1, i]),
                    float(legs[2, i]),
                ]
                for i, day in enumerate(chunk_days)
            ]
            entries.append({"daily": daily, "turnover": 0.4})
        return entries

    # 1. Single-quarter lottery mirage: 11 losing quarters (-1.5%/yr) + Q7 spike (+110%/yr).
    mirage_alphas = [-0.015] * 6 + [1.10] + [-0.015] * 5
    mirage = record_significance(build_entries(mirage_alphas), alpha=0.05)
    assert mirage["steps"] == 12
    # Naive stitched OLS IR clears the 3-year threshold (~0.95) with positive plain_excess!
    assert mirage["residual_information_ratio"] > mirage["threshold"]
    assert mirage["plain_excess"] > 0
    # Outlier-robust metrics expose Q7 and reject significance!
    assert mirage["best_step"] == 7
    assert mirage["trimmed_information_ratio"] < mirage["threshold"]
    assert mirage["ex_best_step_excess"] < 0
    assert mirage["significant"] is False

    # 2. Consistent 12-quarter skill (+8.5%/yr across quarters with te ~ 6%/yr => IR ~ 1.4 > 0.95).
    consistent_alphas = [0.075, 0.09, 0.08, 0.095, 0.085, 0.07, 0.10, 0.085, 0.09, 0.08, 0.075, 0.095]
    consistent = record_significance(build_entries(consistent_alphas), alpha=0.05)
    assert consistent["residual_information_ratio"] > consistent["threshold"]
    assert consistent["trimmed_information_ratio"] > consistent["threshold"]
    assert consistent["trimmed_t_stat"] > 1.6449
    assert consistent["ex_best_step_excess"] > 0
    assert consistent["significant"] is True
