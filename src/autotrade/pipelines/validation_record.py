"""The validation record: the test horizon, its test steps and their significance test.

An experiment's validation years (the research geometry's years after the first
``research_years``) are tiled into steps of ``test_step_months`` (``ValidationSteps``).
Each ``test`` the session makes replays its candidate as one fresh book from
the validation start to the end of the next step, and the candidate's result
over that newest step is the step's entry in the experiment's validation record: one
``test_step`` ledger record per step (:func:`test_step_record`), appended as
the test completes and never rewritten, so a resumed attempt continues from
the test horizon the ledger states (:func:`horizon_after`). The seed
replicates a test names are replayed beside its candidate, and their entries
are recorded next to the candidate's. A step the host completes after the
session (budget out, or the agent never tested) is a record of the same shape
with ``source`` ``host_completion`` and no replicate entries.

The record's significance test (:func:`record_significance`) reads the entries' daily
rows stitched in step order with the residual statistic every other reading
uses (``pipelines/verdict.py``): the residual information ratio of the active
series on the factor legs (``style.FACTOR_SERIES``), its betas, the threshold for the record's
length, the one-sided null p-value, the series' plain excess and whether the
record meets the bar (``verdict.significance_flag``), beside the stitched
return, drawdown and turnover. A test reads its own replay step by step
(:func:`step_table`), the rows it returns as ``candidate_by_step``. A test of bytes an earlier test
replayed compares the two books over the days both cover (:func:`reproduction`),
which says whether the record's steps from those bytes are one account's path.
"""

from __future__ import annotations

import math
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from datetime import date, timedelta
from itertools import pairwise

import numpy as np

from autotrade.environment.replay.stats import (
    TRADING_DAYS_PER_YEAR,
    active_analysis,
    compounded_drawdown,
    compounded_return,
    series_pairs,
    window_activity,
    window_fees,
)
from autotrade.environment.replay.style import (
    FACTOR_SERIES,
    VERSION_3_FACTOR_SERIES,
    factor_ols,
    stored_factor_series,
)

from .calendar import Slot, step_windows
from .config import ReplaySpan
from .ledger import LINK_KEYS, TEST_STEP_RECORD_TYPE, VerdictStatus
from .verdict import (
    graded_statistics,
    null_p_value,
    residual_reading,
    significance_flag,
)

# The series an entry's daily row carries after its date, by the row's width:
# every factor leg, or the market, size and value legs of an entry recorded
# before the turnover leg joined, which reads as it was recorded
# (``style.stored_factor_series``).
_ROW_SERIES = {
    1 + len(names): names
    for names in (
        ("strategy_daily", "baseline_daily", *(series for _name, series in legs))
        for legs in (FACTOR_SERIES, VERSION_3_FACTOR_SERIES)
    )
}
# Where a test_step record came from: the session's own test, or the host
# filling the record after the session.
SOURCE_TEST = "test"
SOURCE_HOST_COMPLETION = "host_completion"


@dataclass(frozen=True)
class ValidationSteps:
    """The validation years as consecutive test steps.

    ``start``/``end`` are the validation years' calendar bounds and
    ``windows`` the steps' ``(first day, last day)`` in order. The test horizon is
    the last day a session may read: the day before ``start`` after no test,
    the end of step k after k tests.
    """

    start: str
    end: str
    windows: tuple[tuple[str, str], ...]

    @classmethod
    def of(cls, validation: Sequence[Slot] | Sequence[ReplaySpan], step_months: int) -> ValidationSteps:
        start, end = validation[0].start, validation[-1].end
        return cls(start, end, step_windows(start, end, step_months))

    @property
    def count(self) -> int:
        return len(self.windows)

    def window(self, step: int) -> tuple[str, str]:
        """The calendar bounds of the 1-based ``step``."""

        if not 1 <= step <= self.count:
            raise ValueError(f"step must be 1..{self.count}, got {step!r}")
        return self.windows[step - 1]

    def horizon_after(self, steps_tested: int) -> str:
        """The last readable day once ``steps_tested`` steps are revealed."""

        if not 0 <= steps_tested <= self.count:
            raise ValueError(f"steps_tested must be 0..{self.count}, got {steps_tested!r}")
        if steps_tested == 0:
            return (date.fromisoformat(self.start) - timedelta(days=1)).strftime("%Y%m%d")
        return self.windows[steps_tested - 1][1]


def _in_window(series: object, start: str, end: str) -> list[tuple[str, float]]:
    return [(day, value) for day, value in series_pairs(series) if start <= day <= end]


def step_entry(
    replay: Mapping[str, object], analysis: Mapping[str, object], *, start: str, end: str
) -> dict[str, object]:
    """What one window of a completed replay reads as a record entry.

    ``replay`` is the result record and ``analysis`` the style sidecar beside
    it. ``return`` and ``max_drawdown`` compound the book's daily returns over
    the window, ``baseline_return`` and ``index_return`` the random baseline's and the
    benchmark's, ``active_return`` is book minus random baseline, ``turnover`` and
    ``fees`` are the window's own fills (``stats.window_activity``,
    ``stats.window_fees``), and ``daily`` carries the window's rows (the date,
    the book's return, the random baseline's and the factor legs the sidecar
    carries, ``style.stored_factor_series``, in that order), which the
    significance test regresses on. A window the replay does not cover raises
    ``ValueError``: an entry is never read off nothing.
    """

    strategy = _in_window(analysis.get("strategy_daily"), start, end)
    if not strategy:
        raise ValueError(f"the replay holds no day in {start}..{end}")
    baseline = dict(_in_window(analysis.get("baseline_daily"), start, end))
    if set(baseline) != {day for day, _value in strategy}:
        raise ValueError(f"the replay carries no random baseline over every day of {start}..{end}")
    stored = stored_factor_series(analysis)
    legs = {series: dict(_in_window(analysis.get(series), start, end)) for _name, series in stored}
    benchmark = [legs["benchmark_daily"][day] for day, _value in strategy if day in legs["benchmark_daily"]]
    activity = window_activity(replay["equity_curve"], replay["executions"], start=start, end=end)  # type: ignore[arg-type]
    book = compounded_return(value for _day, value in strategy)
    baseline_return = compounded_return(baseline[day] for day, _value in strategy)
    dgtw_rows = _in_window(analysis.get("dgtw_benchmark_daily"), start, end) if "dgtw_benchmark_daily" in analysis else []
    board_rows = _in_window(analysis.get("board_benchmark_daily"), start, end) if "board_benchmark_daily" in analysis else []
    return {
        "start": start,
        "end": end,
        "days": len(strategy),
        "return": book,
        "max_drawdown": compounded_drawdown(value for _day, value in strategy),
        "turnover": activity["turnover"],
        "round_trips": activity["round_trips"],
        "fees": window_fees(replay["executions"], start=start, end=end),  # type: ignore[arg-type]
        "baseline_return": baseline_return,
        "active_return": book - baseline_return,
        "index_return": compounded_return(benchmark) if len(benchmark) == len(strategy) else None,
        **(
            {"board_benchmark_return": compounded_return(val for _d, val in board_rows)}
            if len(board_rows) == len(strategy)
            else {}
        ),
        **(
            {"dgtw_daily": [[day, val] for day, val in dgtw_rows]}
            if len(dgtw_rows) == len(strategy)
            else {}
        ),
        "daily": [
            [day, value, baseline[day], *(legs[series].get(day) for _name, series in stored)]
            for day, value in strategy
        ],
    }


def step_table(
    replay: Mapping[str, object], analysis: Mapping[str, object], steps: ValidationSteps, *, through: int
) -> list[dict[str, object]]:
    """One row per test step 1..``through`` of a replay from the validation
    start, each the step's :func:`step_entry` without its daily rows, so the
    rows follow the step length: quarterly for quarterly steps, monthly for
    monthly ones."""

    rows = []
    for step in range(1, through + 1):
        first, last = steps.window(step)
        entry = step_entry(replay, analysis, start=first, end=last)
        del entry["daily"]
        entry.pop("dgtw_daily", None)
        rows.append({"step": step, **entry})
    return rows


def earlier_replays(
    tests: Sequence[Mapping[str, object]],
    fingerprint: str,
    replicates: Sequence[tuple[str, str]] = (),
) -> list[tuple[Mapping[str, object], str] | None]:
    """For each leg of a test, the latest of ``tests`` (``test_step`` records
    in step order) that replayed the same bytes to completion, with that
    replay's ``result_ref``: the candidate's by ``fingerprint`` against each
    record's candidate, then each seed replicate's by its ``(step_id,
    revision_id)`` against each record's completed replicates. None where no
    earlier test did."""

    def completed(record: Mapping[str, object]) -> Iterator[tuple[tuple[str, ...], str]]:
        yield ("candidate", str(record["candidate"]["fingerprint"])), str(record["replay"]["result_ref"])  # type: ignore[index]
        for item in record.get("replicates") or ():  # type: ignore[attr-defined]
            if item.get("result_ref"):
                yield ("replicate", str(item["step_id"]), str(item["revision_id"])), str(item["result_ref"])

    def latest(key: tuple[str, ...]) -> tuple[Mapping[str, object], str] | None:
        return next(
            ((record, result_ref) for record in reversed(tests) for found, result_ref in completed(record) if found == key),
            None,
        )

    return [latest(("candidate", fingerprint)), *(latest(("replicate", *identity)) for identity in replicates)]


def reproduction(
    earlier: Mapping[str, object], earlier_analysis: Mapping[str, object], analysis: Mapping[str, object]
) -> dict[str, object]:
    """One leg's book in this replay (``analysis``, its style sidecar)
    compared with its replay in the earlier test ``earlier`` (a ``test_step``
    record, ``earlier_analysis`` that replay's sidecar) over the days that
    test covered: the validation start through its horizon.

    The series is the book's own daily return (``strategy_daily``), compared
    exactly as stored. Both replays open one fresh book at the validation
    start on the same views, and the host's replay is deterministic, so a
    deterministic strategy repeats every day bit for bit and any difference is
    the strategy's; the sidecar writes each return as a JSON float, which
    reads back as the float the replay computed, so no tolerance is owed. A
    day one replay holds and the other lacks differs.
    """

    through = str(earlier["replay"]["end"])  # type: ignore[index]
    before, now = (
        {day: value for day, value in series_pairs(sidecar.get("strategy_daily")) if day <= through}
        for sidecar in (earlier_analysis, analysis)
    )
    days = before.keys() | now.keys()
    differing = sum(1 for day in days if before.get(day) != now.get(day))
    return {
        "reproduced": differing == 0,
        "days": len(days),
        "differing_days": differing,
        "against_step": int(earlier["step"]),  # type: ignore[call-overload]
    }


_HUBER_TUNING = 1.345
_MIN_OUTLIER_STEPS = 3


def _robust_step_metrics(
    entries: Sequence[Mapping[str, object]],
    series: Mapping[str, list[list[object]]],
    reading: Mapping[str, object],
    *,
    alpha: float,
) -> dict[str, object]:
    """Huber M-estimator step-trimmed IR/t-stat and single-outlier-dropped
    (ex-best-step) metrics across multi-step validation records (``>= 3`` steps)."""

    if len(entries) < _MIN_OUTLIER_STEPS:
        return {}
    graded = active_analysis(series)
    if graded is None:
        return {}
    stored = stored_factor_series(graded)
    leg_maps = [dict(series_pairs(graded.get(name))) for _beta, name in stored]
    dated_rows: list[tuple[str, tuple[float, ...]]] = []
    for day, val in series_pairs(graded.get("strategy_daily")):
        if all(day in leg for leg in leg_maps):
            vec = (val, *(leg[day] for leg in leg_maps))
            if all(math.isfinite(x) for x in vec):
                dated_rows.append((day, vec))
    if len(dated_rows) < 8:
        return {}
    dates = [d for d, _v in dated_rows]
    mat = np.asarray([v for _d, v in dated_rows], dtype=float)
    coefficients, residual = factor_ols(mat[:, 0], mat[:, 1:])
    # Daily factor-adjusted active series: mean equals OLS intercept identically.
    adj_daily = float(coefficients[0]) + residual
    adj_by_day = dict(zip(dates, adj_daily.tolist(), strict=True))

    step_stats: list[tuple[int, int, float, set[str]]] = []
    for idx, entry in enumerate(entries, start=1):
        entry_days = {str(row[0]) for row in (entry.get("daily") or ())}
        vals = [adj_by_day[d] for d in entry_days if d in adj_by_day]
        if vals:
            step_stats.append(
                (idx, len(vals), float(np.mean(vals)) * TRADING_DAYS_PER_YEAR, entry_days)
            )
    if len(step_stats) < _MIN_OUTLIER_STEPS:
        return {}

    sigma_ann = float(reading["residual_tracking_error"])
    total_days = sum(n_k for _idx, n_k, _a_k, _days in step_stats)
    years = total_days / TRADING_DAYS_PER_YEAR

    # Day-weighted median initialization for IRLS Huber M-estimator of location.
    ordered = sorted(step_stats, key=lambda item: item[2])
    cum = 0
    mu_hat = ordered[0][2]
    for _idx, n_k, a_k, _days in ordered:
        cum += n_k
        if cum >= total_days / 2.0:
            mu_hat = a_k
            break
    for _ in range(25):
        num = 0.0
        den = 0.0
        for _idx, n_k, a_k, _days in step_stats:
            sigma_k = sigma_ann / math.sqrt(n_k / TRADING_DAYS_PER_YEAR)
            u_k = abs(a_k - mu_hat) / sigma_k if sigma_k > 0 else 0.0
            w_k = 1.0 if u_k <= _HUBER_TUNING else (_HUBER_TUNING / u_k)
            num += n_k * w_k * a_k
            den += n_k * w_k
        new_mu = num / den if den > 0 else mu_hat
        if abs(new_mu - mu_hat) <= 1e-12 * max(sigma_ann, 1e-12):
            mu_hat = new_mu
            break
        mu_hat = new_mu

    trimmed_ir = mu_hat / sigma_ann
    trimmed_t = trimmed_ir * math.sqrt(years)

    # Single-outlier-dropped reading: drop the step with largest total residual contribution.
    best_step, _best_n, _best_a, best_days = max(
        step_stats, key=lambda item: (item[1] * item[2], -item[0])
    )
    ex_series = {
        name: [pair for pair in pairs if str(pair[0]) not in best_days]
        for name, pairs in series.items()
    }
    try:
        ex_reading = residual_reading(ex_series, alpha=alpha)
        ex_plain = float(graded_statistics(ex_series)["plain_excess"])  # type: ignore[arg-type]
        ex_ir = float(ex_reading["residual_information_ratio"])  # type: ignore[arg-type]
        ex_excess = float(ex_reading["residual_excess"])  # type: ignore[arg-type]
        ex_ok = ex_excess > 0 and ex_plain > 0
    except ValueError:
        rem = [(n_k, a_k) for idx, n_k, a_k, _d in step_stats if idx != best_step]
        rem_days = sum(n_k for n_k, _a in rem)
        ex_excess = sum(n_k * a_k for n_k, a_k in rem) / rem_days if rem_days else 0.0
        ex_ir = ex_excess / sigma_ann
        ex_ok = ex_excess > 0

    return {
        "trimmed_information_ratio": trimmed_ir,
        "trimmed_t_stat": trimmed_t,
        "best_step": best_step,
        "ex_best_step_information_ratio": ex_ir,
        "ex_best_step_excess": ex_excess,
        "_robust_ok": trimmed_ir >= float(reading["threshold"]) and ex_ok,  # type: ignore[arg-type]
    }


def record_significance(entries: Sequence[Mapping[str, object]], *, alpha: float) -> dict[str, object]:
    """The validation record read as one series.

    The entries' daily rows, stitched in order, give the book's, the random baseline's
    and the legs' daily series; ``verdict.residual_reading`` grades the
    active series at ``alpha`` (residual IR, betas, days, years, threshold), and the
    one-sided null p-value (``verdict.null_p_value``), the active series'
    ``plain_excess`` (its annualised mean, ``verdict.graded_statistics``) and
    ``significant``, whether the record meets the bar
    (``verdict.significance_flag``), are stated beside it.
    ``return`` and ``max_drawdown`` compound the stitched book, ``turnover``
    sums the entries' own. A record the statistic cannot read yet (too few
    days, or legs that explain it exactly) says why under ``unmeasured`` and
    carries the compounded figures alone, no flag among them; one it read
    carries ``unmeasured`` as None, so every reader sees one shape. Entries
    recorded before the turnover leg joined are read on the three legs they
    carry; a record whose
    entries carry different legs raises ``ValueError``: one regression never
    reads two leg sets.
    """

    daily = [row for entry in entries for row in entry.get("daily") or ()]
    widths = {len(row) for row in daily}
    if len(widths) > 1 or not widths <= _ROW_SERIES.keys():
        raise ValueError(
            f"the record's daily rows carry {sorted(widths)} columns, not one of {sorted(_ROW_SERIES)}: "
            "entries recorded on different factor legs are never read as one series"
        )
    names = _ROW_SERIES[next(iter(widths))] if widths else ()
    series: dict[str, list[list[object]]] = {name: [] for name in names}
    for row in daily:
        day = str(row[0])
        for name, value in zip(names, row[1:], strict=True):
            if value is not None:
                series[name].append([day, value])
    if entries and all(isinstance(entry.get("dgtw_daily"), list) for entry in entries):
        series["dgtw_benchmark_daily"] = [
            [str(pair[0]), float(pair[1])]
            for entry in entries
            for pair in (entry.get("dgtw_daily") or ())  # type: ignore[union-attr]
        ]
    returns = [float(row[1]) for row in daily]
    figures: dict[str, object] = {
        "steps": len(entries),
        "days": len(daily),
        "return": compounded_return(returns),
        "max_drawdown": compounded_drawdown(returns),
        "turnover": sum(float(entry.get("turnover") or 0.0) for entry in entries),
    }
    if not daily:
        return {**figures, "unmeasured": "the record has no entry yet"}
    try:
        reading = residual_reading(series, alpha=alpha)
    except ValueError as exc:
        return {**figures, "unmeasured": str(exc)}
    plain_excess = graded_statistics(series)["plain_excess"]
    sig = significance_flag(reading, plain_excess)
    robust = _robust_step_metrics(entries, series, reading, alpha=alpha)
    robust_ok = robust.pop("_robust_ok", True)
    if "significant" in sig and not robust_ok:
        sig = {"significant": False}
    return {
        **figures,
        **reading,
        **robust,
        "p_value": null_p_value(float(reading["residual_information_ratio"]), float(reading["years"])),  # type: ignore[arg-type]
        "plain_excess": plain_excess,
        **sig,
        "unmeasured": None,
    }


def test_step_record(
    *,
    head: Mapping[str, object],
    steps: ValidationSteps,
    step: int,
    candidate: Mapping[str, object],
    replay: Mapping[str, object],
    entry: Mapping[str, object],
    registration: Mapping[str, object],
    source: str,
    replicates: Sequence[Mapping[str, object]] = (),
    reproduction: Sequence[Mapping[str, object]] = (),
) -> dict[str, object]:
    """One ``test_step`` ledger record.

    ``head`` carries the link keys and the session key; ``candidate`` names
    the Step tested (``step_id``, ``revision_id``, ``fingerprint``,
    ``seed_replicates``); ``replay`` the whole replay
    (``start``, ``end``, ``result_ref``) the entry was read from; ``entry`` is
    :func:`step_entry` over the step's window, daily rows included;
    ``registration`` what the registration read; ``source`` is
    :data:`SOURCE_TEST` or :data:`SOURCE_HOST_COMPLETION`. ``replicates``
    are the named seed replicates replayed beside the candidate, each
    ``step_id``, ``revision_id`` and ``result_ref`` with its own ``entry``
    over the same window, or ``result_ref`` None, ``strategy_error`` (the
    error text, for the host) and ``failure`` (its class, what the session
    reads) when its own code raised; the significance test and the
    readout read the candidate's entry alone. ``reproduction`` holds, for
    each leg (``step_id``) an earlier test replayed with the same bytes, its
    book compared with that replay (:func:`reproduction`); it gates nothing.
    """

    if source not in (SOURCE_TEST, SOURCE_HOST_COMPLETION):
        raise ValueError(f"unknown test_step source {source!r}")
    first, last = steps.window(step)
    for covered in (entry, *(item["entry"] for item in replicates if item.get("entry") is not None)):
        if (covered.get("start"), covered.get("end")) != (first, last):  # type: ignore[union-attr]
            raise ValueError(
                f"the entry covers {covered.get('start')}..{covered.get('end')}, not step {step} {first}..{last}"  # type: ignore[union-attr]
            )
    return {
        "record_type": TEST_STEP_RECORD_TYPE,
        **{key: head[key] for key in (*LINK_KEYS, "session_key")},
        "step": step,
        "steps": steps.count,
        "window": {"start": first, "end": last},
        "test_horizon": steps.horizon_after(step),
        "candidate": dict(candidate),
        "replay": dict(replay),
        "entry": dict(entry),
        "registration": dict(registration),
        "source": source,
        # Optional and additive, so the ledger's schema version stays: a
        # record without the key was written before replicates were replayed
        # in a test, or named none, or was completed by the host (which
        # replays the registered strategy alone), and in every case truly
        # holds no replicate entry.
        **({"replicates": [dict(item) for item in replicates]} if replicates else {}),
        # Optional and additive in the same way: a record without it was
        # written before tests compared replays, or its legs' bytes had no
        # earlier test, or the host completed it.
        **({"reproduction": [dict(item) for item in reproduction]} if reproduction else {}),
    }


def readout(
    records: Sequence[Mapping[str, object]],
    *,
    alpha: float,
    forward: Mapping[str, object] | None = None,
    strategy_error: Mapping[str, object] | None = None,
) -> dict[str, object]:
    """The experiment's readout, what its forward record states where a verdict once
    stood: nothing here passes or fails.

    ``record`` is the validation record read as one series
    (:func:`record_significance`: residual IR, one-sided p-value, threshold,
    years, plain excess and whether it meets the bar)
    with its span and how often the candidate changed
    (:func:`candidate_changes`). ``forward`` is the registered strategy's reading
    over the Forward year, the slice ``verdict.forward_slice`` read: its
    lower bound and residual reading with its flag; a book that raised in its
    own code during the replay has ``strategy_error`` there instead (the slice it
    raised in and the error), which is a reading too. The block has one shape
    either way, with None where a reading does not exist.
    """

    tests = test_step_records(records)
    block: dict[str, object] = {
        # A registered strategy with its validation record and its forward reading.
        "state": VerdictStatus.REGISTERED_WITH_RECORD,
        "record": {
            **record_significance([row["entry"] for row in tests], alpha=alpha),  # type: ignore[misc]
            "start": str(tests[0]["window"]["start"]) if tests else None,  # type: ignore[index]
            "end": str(tests[-1]["test_horizon"]) if tests else None,
            "candidate_changes": candidate_changes(records),
        },
    }
    if forward is not None:
        block["forward"] = {
            "lower_bound": forward.get("lower_bound"),
            "residual_reading": dict(forward["residual_reading"]),  # type: ignore[arg-type]
            "strategy_error": None,
        }
    else:
        if strategy_error is None:
            raise ValueError("a readout without a forward slice names the strategy error that left it unread")
        block["forward"] = {"lower_bound": None, "residual_reading": None, "strategy_error": dict(strategy_error)}
    return block


def test_step_records(records: Sequence[Mapping[str, object]]) -> list[dict[str, object]]:
    """The experiment's ``test_step`` records in step order; a ledger whose steps are
    not exactly 1..k raises, since every reader counts on a contiguous record."""

    rows = sorted(
        (dict(record) for record in records if record.get("record_type") == TEST_STEP_RECORD_TYPE),
        key=lambda record: int(record["step"]),
    )
    if [int(row["step"]) for row in rows] != list(range(1, len(rows) + 1)):
        raise ValueError(
            "the ledger's test steps are not the contiguous 1..k: "
            + ", ".join(str(row["step"]) for row in rows)
        )
    return rows


def horizon_after(records: Sequence[Mapping[str, object]], steps: ValidationSteps) -> str:
    """The last day the session may read, by the ledger's test steps."""

    return steps.horizon_after(len(test_step_records(records)))


def candidate_changes(records: Sequence[Mapping[str, object]]) -> int:
    """How many times the candidate changed between consecutive steps of the
    record, by the fingerprint of the bytes each step tested."""

    fingerprints = [str(row["candidate"]["fingerprint"]) for row in test_step_records(records)]
    return sum(1 for before, after in pairwise(fingerprints) if before != after)


__all__ = [
    "SOURCE_HOST_COMPLETION",
    "SOURCE_TEST",
    "ValidationSteps",
    "candidate_changes",
    "earlier_replays",
    "horizon_after",
    "readout",
    "record_significance",
    "reproduction",
    "step_entry",
    "step_table",
    "test_step_record",
    "test_step_records",
]
