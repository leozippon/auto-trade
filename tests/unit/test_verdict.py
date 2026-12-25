"""Verdict statistics: registration check, forward verdict, Held-out rule
(docs/PIPELINE_DESIGN.md)."""

from __future__ import annotations

import hashlib
import math
from statistics import NormalDist

import numpy as np
import pandas as pd
import pytest

from autotrade.environment.replay.null_control import BASELINE_DRAWS
from autotrade.environment.replay.stats import (
    TRADING_DAYS_PER_YEAR,
    window_plain_excess,
)
from autotrade.environment.replay.style import factor_ols
from autotrade.pipelines import verdict
from autotrade.pipelines.config import ACCEPTANCE_KEYS, AcceptanceRules
from autotrade.pipelines.session_tools import active_reading
from tests.unit.support.acceptance_fixture import REQUIRED_RULES

SCALE = math.sqrt(TRADING_DAYS_PER_YEAR)
FORWARD_START, FORWARD_END = "20250701", "20260630"
HELDOUT_START, HELDOUT_END = "20260701", "20260911"


def _weekdays(start: str, end: str) -> list[str]:
    return [day.strftime("%Y%m%d") for day in pd.bdate_range(start, end)]


FORWARD_DAYS = _weekdays(FORWARD_START, FORWARD_END)
HELDOUT_DAYS = _weekdays(HELDOUT_START, HELDOUT_END)


def _segment(days, alpha, rng, *, te=0.13, exact=False, beta=0.0, size_beta=0.0, value_beta=0.0):
    """A book whose daily series has annualised mean ``alpha`` and standard
    deviation about ``te`` beside its loadings: ``beta`` on CSI 300,
    ``size_beta`` on size and ``value_beta`` on value, which add their own
    variance.

    ``exact`` demeans the market and size legs and projects the noise off
    them, so the segment's own annualised mean is ``alpha`` to floating
    precision. The value leg comes from a generator of its own, so ``rng``
    draws what it drew before the leg existed.
    """

    n = len(days)
    benchmark = rng.normal(0.0, 0.20 / SCALE, n)
    size = rng.normal(0.0, 0.10 / SCALE, n)
    noise = rng.normal(0.0, te / SCALE, n)
    value = np.random.default_rng(n).normal(0.0, 0.08 / SCALE, n)
    if exact:
        benchmark -= benchmark.mean()
        size -= size.mean()
        design = np.column_stack([np.ones(n), benchmark, size])
        noise -= design @ np.linalg.lstsq(design, noise, rcond=None)[0]
    strategy = (
        alpha / TRADING_DAYS_PER_YEAR + beta * benchmark + size_beta * size + value_beta * value + noise
    )
    return list(days), strategy, benchmark, size, value


def _analysis(*segments):
    """A sidecar of ``segments``, each ``(days, strategy, benchmark, size)``
    with ``value`` as a fifth item where the test names one; a segment that
    names none gets a value leg of independent noise the book does not load
    on, and every segment a turnover leg of independent noise, so the factor
    fit is defined. Its random baseline is zero, so the active series is the
    strategy's own (``_with_baselines`` sets another), and holds today's
    ``BASELINE_DRAWS`` draws."""

    def legs(segment):
        days = segment[0]
        if len(segment) == 4:
            noise = np.random.default_rng(len(days) + 1).normal(0.0, 0.08 / SCALE, len(days))
            segment = (*segment, noise)
        return (*segment, np.random.default_rng(len(days) + 2).normal(0.0, 0.10 / SCALE, len(days)))

    rows = [
        row
        for days, strategy, benchmark, size, value, turnover in map(legs, segments)
        for row in zip(days, strategy, benchmark, size, value, turnover)
    ]
    return {
        "strategy_daily": [[row[0], float(row[1])] for row in rows],
        "benchmark_daily": [[row[0], float(row[2])] for row in rows],
        "size_factor_daily": [[row[0], float(row[3])] for row in rows],
        "value_factor_daily": [[row[0], float(row[4])] for row in rows],
        "turnover_factor_daily": [[row[0], float(row[5])] for row in rows],
        "baseline_daily": [[row[0], 0.0] for row in rows],
        "baseline": {"k": BASELINE_DRAWS},
    }


def _ruled(arguments):
    """``arguments`` with the acceptance rules among them gathered into the
    ``rules`` a stage function takes. Neither drawdown limits unless named,
    so each test judges the condition it is about."""

    named = {key: arguments.pop(key) for key in list(arguments) if key in ACCEPTANCE_KEYS}
    rules = AcceptanceRules(**REQUIRED_RULES, **{"max_drawdown": 1.0, "active_max_drawdown": 1.0, **named})
    return {**arguments, "rules": rules}


def _heldout(analysis, **overrides):
    arguments = {"start": HELDOUT_START, "end": HELDOUT_END, "mean_gross": 1.0, **overrides}
    return verdict.heldout_slice(analysis, **_ruled(arguments))


def _forward(analysis, **overrides):
    """The forward slice of ``analysis``. A forward replay always carries its
    random baseline: a sidecar built without one gets a random baseline of zeros, which
    leaves every graded figure the book's own
    (:func:`test_a_zero_random_baseline_reproduces_the_ungraded_figures_exactly`)."""

    if "baseline_daily" not in analysis:
        analysis = _with_baselines(analysis, np.zeros(len(analysis["strategy_daily"])))
    arguments = {
        "start": FORWARD_START,
        "end": FORWARD_END,
        "seed_key": "artifact-1",
        "slippage_bps": 10.0,
        "turnover": 0.0,
        "round_trips": 12,
        "mean_gross": 1.0,
    }
    arguments.update(overrides)
    return verdict.forward_slice(analysis, **_ruled(arguments))


def _split(days, boundary="20260101"):
    return [day for day in days if day < boundary], [
        day for day in days if day >= boundary
    ]


def test_statistics_are_the_series_as_it_is_and_its_loadings_beside_it():
    """The graded figures are the series' own mean and standard deviation,
    with no regression; the factor regression only reports its loadings, and
    the strategy's own residual tracking error and beta form the mandate."""

    rng = np.random.default_rng(11)
    analysis = _analysis(_segment(FORWARD_DAYS, 0.07, rng, beta=0.8, size_beta=0.3, value_beta=-0.2))
    stats = verdict.graded_statistics(analysis, start=FORWARD_START, end=FORWARD_END)

    strategy = np.array([value for _, value in analysis["strategy_daily"]])
    design = np.column_stack(
        [
            np.ones(len(strategy)),
            [value for _, value in analysis["benchmark_daily"]],
            [value for _, value in analysis["size_factor_daily"]],
            [value for _, value in analysis["value_factor_daily"]],
            [value for _, value in analysis["turnover_factor_daily"]],
        ]
    )
    coefficients, residual_ss, _, _ = np.linalg.lstsq(design, strategy, rcond=None)

    assert stats["series"] == "active" and stats["days"] == len(strategy)
    assert stats["plain_excess"] == pytest.approx(strategy.mean() * TRADING_DAYS_PER_YEAR, rel=1e-12)
    assert stats["plain_excess"] == window_plain_excess(analysis)
    assert stats["tracking_error"] == pytest.approx(strategy.std(ddof=1) * SCALE, rel=1e-12)
    assert stats["information_ratio"] == pytest.approx(stats["plain_excess"] / stats["tracking_error"])
    # The loadings ride as a diagnostic; their variance stays in the series.
    assert (stats["market_beta"], stats["size_beta"], stats["value_beta"], stats["turnover_beta"]) == pytest.approx(
        tuple(coefficients[1:]), rel=1e-9
    )
    assert stats["tracking_error"] > math.sqrt(residual_ss[0] / (len(strategy) - 5)) * SCALE * 1.5
    mandate = verdict._mandate(analysis, FORWARD_START, FORWARD_END)
    assert mandate == pytest.approx(
        {
            "tracking_error": math.sqrt(residual_ss[0] / (len(strategy) - 5)) * SCALE,
            "market_beta": coefficients[1],
        },
        rel=1e-9,
    )


def test_the_residual_statistic_recovers_a_known_alpha_and_betas():
    """The one statistic the validation record is read with: OLS of a daily series on the
    factor legs, its intercept annualised over its residual standard deviation
    annualised, with the threshold z(1 - alpha) / sqrt(years) beside it."""

    rng = np.random.default_rng(5)
    days = 5 * TRADING_DAYS_PER_YEAR
    market = rng.normal(0.0, 0.20 / SCALE, days)
    size = rng.normal(0.0, 0.10 / SCALE, days)
    value = rng.normal(0.0, 0.08 / SCALE, days)
    noise = rng.normal(0.0, 0.10 / SCALE, days)
    turnover = np.random.default_rng(6).normal(0.0, 0.10 / SCALE, days)
    design = np.column_stack([np.ones(days), market, size, value, turnover])
    # Noise orthogonal to the design: the fit returns the coefficients exactly.
    noise -= design @ np.linalg.lstsq(design, noise, rcond=None)[0]
    active = 0.06 / TRADING_DAYS_PER_YEAR + 0.3 * market - 0.4 * size + 0.25 * value + 0.5 * turnover + noise

    def legs(rows=slice(None)):
        return {
            "market_beta": market[rows], "size_beta": size[rows],
            "value_beta": value[rows], "turnover_beta": turnover[rows],
        }

    reading = verdict.residual_statistics(active, legs(), alpha=0.05)

    sigma = math.sqrt(float(noise @ noise) / (days - 5))
    assert reading["days"] == days and reading["years"] == pytest.approx(5.0)
    assert reading["market_beta"] == pytest.approx(0.3, abs=1e-12)
    assert reading["size_beta"] == pytest.approx(-0.4, abs=1e-12)
    assert reading["value_beta"] == pytest.approx(0.25, abs=1e-12)
    assert reading["turnover_beta"] == pytest.approx(0.5, abs=1e-12)
    assert reading["residual_excess"] == pytest.approx(0.06, abs=1e-12)
    assert reading["residual_tracking_error"] == pytest.approx(sigma * SCALE, rel=1e-12)
    assert reading["residual_information_ratio"] == pytest.approx(0.06 / (sigma * SCALE), rel=1e-9)
    assert reading["threshold"] == pytest.approx(NormalDist().inv_cdf(0.95) / math.sqrt(5.0))
    assert reading["threshold"] == pytest.approx(0.7356, abs=1e-4)

    # The threshold follows the pinned alpha and the span's length, and nothing else.
    assert verdict.residual_threshold(1.0, 0.05) == pytest.approx(1.6449, abs=1e-4)
    assert verdict.residual_threshold(5.0, 0.025) == pytest.approx(NormalDist().inv_cdf(0.975) / math.sqrt(5.0))
    one_year = verdict.residual_statistics(
        active[:TRADING_DAYS_PER_YEAR], legs(slice(TRADING_DAYS_PER_YEAR)), alpha=0.05
    )
    assert one_year["years"] == 1.0 and one_year["threshold"] == pytest.approx(1.6449, abs=1e-4)

    # A sidecar's graded series over a slice reads the same statistic.
    keys = list(pd.bdate_range("2015-01-05", periods=days).strftime("%Y%m%d"))
    analysis = {
        "strategy_daily": [[keys[index], float(item)] for index, item in enumerate(active)],
        "benchmark_daily": [[keys[index], float(item)] for index, item in enumerate(market)],
        "size_factor_daily": [[keys[index], float(item)] for index, item in enumerate(size)],
        "value_factor_daily": [[keys[index], float(item)] for index, item in enumerate(value)],
        "turnover_factor_daily": [[keys[index], float(item)] for index, item in enumerate(turnover)],
        "baseline_daily": [[keys[index], 0.0] for index in range(len(active))],
    }
    assert verdict.residual_reading(analysis, alpha=0.05) == {"series": "active", **reading, "dropped_days": 0}
    # A non-finite day is dropped and counted, never read as a figure: a NaN
    # does not pass for a series the legs explain exactly.
    holed = {**analysis, "strategy_daily": [[day, math.nan if index == 7 else value] for index, (day, value) in enumerate(analysis["strategy_daily"])]}
    patched = verdict.residual_reading(holed, alpha=0.05)
    assert (patched["days"], patched["dropped_days"]) == (days - 1, 1)
    assert math.isfinite(patched["residual_information_ratio"])

    with pytest.raises(ValueError, match="collinear"):
        verdict.residual_statistics(active, {**legs(), "size_beta": market * 2.0}, alpha=0.05)
    with pytest.raises(ValueError, match="fewer than"):
        verdict.residual_statistics(active[:5], legs(slice(5)), alpha=0.05)


def test_a_series_its_legs_explain_to_rounding_has_no_residual_to_read():
    """A fit that leaves only rounding noise is exact, and the intercept over
    that noise is not a statistic: a series that is its leg, a fixed share of
    it or the leg plus a constant reads as :class:`verdict.ExactFit`, as the
    all-cash series does. Noise a millionth of the series is still a residual."""

    rng = np.random.default_rng(3)
    leg = rng.normal(0.0004, 0.012, TRADING_DAYS_PER_YEAR)
    for series in (leg, 0.9 * leg, leg + 0.0002, np.zeros(len(leg))):
        with pytest.raises(verdict.ExactFit, match="no residual to read"):
            verdict.residual_statistics(series, {"beta": leg}, alpha=0.05)
    noise = rng.normal(0.0, 1e-8, len(leg))
    reading = verdict.residual_statistics(leg + noise, {"beta": leg}, alpha=0.05)
    assert reading["beta"] == pytest.approx(1.0, abs=1e-4)
    assert reading["residual_tracking_error"] == pytest.approx(1e-8 * SCALE, rel=0.2)


def test_versus_control_credits_what_trading_adds_and_not_a_cash_share():
    """A book read against a control leg that trades the same signal plainly
    (``verdict.versus_control``). A constant share of the control held in cash
    is beta: it leaves no residual and never meets the bar, whichever way its
    excess points. A fixed gain a day on a beta near one -- a saved cost, a
    better fill -- is all residual and meets it. A book that trades as its
    control does has no residual to read, a span too short for the regression
    or a control whose return never moves keeps its excess alone, and replays
    over different days read nothing."""

    def book(returns, days=FORWARD_DAYS):
        return {"strategy_daily": [[day, float(value)] for day, value in zip(days, returns)]}

    rng = np.random.default_rng(17)
    count = len(FORWARD_DAYS)
    # A control that earned 0.06 % a day over the span.
    control = rng.normal(0.0, 0.012, count)
    control += 0.0006 - control.mean()
    design = np.column_stack([np.ones(count), control])
    # Noise orthogonal to the design: the fit returns the coefficients exactly.
    noise = rng.normal(0.0, 0.001, count)
    noise -= design @ np.linalg.lstsq(design, noise, rcond=None)[0]
    sigma = math.sqrt(float(noise @ noise) / (count - 2))
    threshold = verdict.residual_threshold(count / TRADING_DAYS_PER_YEAR, 0.05)

    cash = verdict.versus_control(book(0.7 * control + noise), book(control), alpha=0.05)
    assert list(cash) == ["excess", "beta", "residual_excess", "residual_information_ratio", "threshold", "significant"]
    assert cash["beta"] == pytest.approx(0.7, abs=1e-9)
    assert abs(cash["residual_excess"]) < 1e-9 and abs(cash["residual_information_ratio"]) < 1e-6
    assert cash["excess"] == pytest.approx(-0.3 * 0.0006 * TRADING_DAYS_PER_YEAR)
    assert cash["significant"] is False
    # Against a control that lost money the cash share's excess is positive,
    # and its residual still nothing.
    falling = control - 0.002
    spared = verdict.versus_control(book(0.7 * falling + noise), book(falling), alpha=0.05)
    assert spared["excess"] > 0.1 and abs(spared["residual_information_ratio"]) < 1e-6
    assert spared["significant"] is False

    gain = verdict.versus_control(book(0.98 * control + 0.0004 + noise), book(control), alpha=0.05)
    assert gain["beta"] == pytest.approx(0.98, abs=1e-9)
    assert gain["residual_excess"] == pytest.approx(0.0004 * TRADING_DAYS_PER_YEAR, abs=1e-9)
    assert gain["residual_information_ratio"] == pytest.approx(0.0004 * SCALE / sigma, rel=1e-9)
    assert gain["threshold"] == pytest.approx(threshold) and gain["residual_information_ratio"] > threshold
    assert gain["excess"] == pytest.approx((0.0004 - 0.02 * 0.0006) * TRADING_DAYS_PER_YEAR)
    assert gain["significant"] is True

    assert verdict.versus_control(book(control), book(control), alpha=0.05) == {
        "excess": 0.0,
        "unmeasured": "the regression explains the series exactly: no residual to read",
    }
    short = verdict.versus_control(book(control[:5] + 0.0004), book(control[:5]), alpha=0.05)
    assert short == {
        "excess": pytest.approx(0.0004 * TRADING_DAYS_PER_YEAR),
        "unmeasured": "5 day(s) carry every leg of the regression, fewer than 8",
    }
    # A control that stayed in cash.
    assert verdict.versus_control(book(control), book(np.zeros(len(control))), alpha=0.05) == {
        "excess": pytest.approx(0.0006 * TRADING_DAYS_PER_YEAR),
        "unmeasured": "a leg of the regression is constant or collinear with the others over the span",
    }
    assert verdict.versus_control(book(control[1:], FORWARD_DAYS[1:]), book(control), alpha=0.05) == {
        "unmeasured": "the candidate and its control leg replayed different days"
    }


def test_a_pure_low_turnover_tilt_reads_no_residual_on_the_turnover_leg():
    """A book that only leans to low-turnover names earns the leg's premium
    times its loading: on the other three legs alone that premium is all
    intercept and reads as skill; with the turnover leg its loading is
    positive and nothing is left. A sidecar stored before the turnover leg
    carries no turnover series and is read on its three legs exactly as it
    was, with no turnover loading."""

    rng = np.random.default_rng(29)
    days = 3 * TRADING_DAYS_PER_YEAR
    keys = list(pd.bdate_range("2016-01-04", periods=days).strftime("%Y%m%d"))
    market = rng.normal(0.0, 0.20 / SCALE, days)
    size = rng.normal(0.0, 0.10 / SCALE, days)
    value = rng.normal(0.0, 0.08 / SCALE, days)
    # The leg earns 25 % a year at an IR of about 1.7, as the measured one did.
    turnover = rng.normal(0.25 / TRADING_DAYS_PER_YEAR, 0.15 / SCALE, days)
    noise = rng.normal(0.0, 0.04 / SCALE, days)
    design = np.column_stack([np.ones(days), market, size, value, turnover])
    noise -= design @ np.linalg.lstsq(design, noise, rcond=None)[0]
    active = 0.5 * turnover + noise

    def series(values):
        return [[day, float(item)] for day, item in zip(keys, values, strict=True)]

    stored = {
        "strategy_daily": series(active),
        "baseline_daily": series(np.zeros(days)),
        "benchmark_daily": series(market),
        "size_factor_daily": series(size),
        "value_factor_daily": series(value),
    }
    now = verdict.residual_reading({**stored, "turnover_factor_daily": series(turnover)}, alpha=0.05)
    before = verdict.residual_reading(stored, alpha=0.05)

    assert now["turnover_beta"] == pytest.approx(0.5, abs=1e-12)
    assert abs(now["residual_information_ratio"]) < 1e-9 and abs(now["residual_excess"]) < 1e-12
    assert "turnover_beta" not in before
    assert before["residual_information_ratio"] > before["threshold"]
    # The stored reading is the three-leg fit itself, not a refit on fewer days.
    coefficients, residual = factor_ols(active, np.column_stack([market, size, value]))
    sigma = math.sqrt(float(residual @ residual) / (days - 4))
    assert before["residual_information_ratio"] == pytest.approx(coefficients[0] * SCALE / sigma, rel=1e-12)
    assert (before["market_beta"], before["size_beta"], before["value_beta"]) == pytest.approx(
        tuple(coefficients[1:]), rel=1e-12
    )
    assert before["days"] == now["days"] == days
    # The graded figures carry the loadings the stored series has, and no more.
    assert "turnover_beta" not in verdict.graded_statistics(stored)
    assert verdict.graded_statistics({**stored, "turnover_factor_daily": series(turnover)})[
        "turnover_beta"
    ] == pytest.approx(0.5, abs=1e-12)
    # A sidecar written since carries the series even where the leg could not
    # be built, and is then unmeasured rather than read on three legs.
    with pytest.raises(ValueError, match="carry every leg of the regression"):
        verdict.residual_reading({**stored, "turnover_factor_daily": []}, alpha=0.05)
    with pytest.raises(ValueError, match="alpha"):
        verdict.residual_threshold(5.0, 0.0)


def test_bootstrap_bound_is_fixed_by_the_artifact_id(monkeypatch):
    rng = np.random.default_rng(12)
    analysis = _analysis(_segment(FORWARD_DAYS, 0.05, rng))

    first = _forward(analysis, seed_key="artifact-1")["lower_bound"]
    assert _forward(analysis, seed_key="artifact-1")["lower_bound"] == first
    assert _forward(analysis, seed_key="artifact-2")["lower_bound"] != first
    assert first < window_plain_excess(analysis)

    # The draws are batched only to bound the resample's footprint, and every
    # reduction stays inside one draw, so the batch size must not move a frozen
    # artifact's bound by even one ULP. One draw per batch is the extreme.
    monkeypatch.setattr(verdict, "_BOOTSTRAP_BATCH_BYTES", 1)
    assert _forward(analysis, seed_key="artifact-1")["lower_bound"] == first
def test_the_forward_slice_reports_its_readings_and_judges_none():
    """F2-F7 are read and recorded, never judged: the slice carries no
    reasons, and the figures each retired condition read are the slice's
    own, with what they were taken at."""

    rng = np.random.default_rng(41)
    analysis = _analysis(_segment(FORWARD_DAYS, 0.30, rng, te=0.05))
    base = _forward(analysis, round_trips=7, mean_gross=0.4)
    assert "reasons" not in base and "thresholds" not in base
    assert (base["round_trips"], base["mean_gross"]) == (7, 0.4)
    assert base["parameters"] == {
        "forward_confidence": 0.8,
        "bootstrap_block_days": verdict.BOOTSTRAP_BLOCK_DAYS,
        "bootstrap_draws": verdict.BOOTSTRAP_DRAWS,
        "baseline_draws": BASELINE_DRAWS,
        "cost_stress_multiplier": 2.0,
    }

    returns = np.array([value for _, value in analysis["strategy_daily"]])
    equity = np.cumprod(1.0 + returns)
    peaks = np.maximum.accumulate(np.concatenate([[1.0], equity]))[1:]
    assert base["max_drawdown"] == pytest.approx(float(np.max(1.0 - equity / peaks)))

    years = base["days"] / TRADING_DAYS_PER_YEAR
    breakeven = base["plain_excess"] * years / (10.0 * 1e-4)
    assert _forward(analysis, turnover=breakeven)["excess_at_cost_stress"] == pytest.approx(0.0, abs=1e-9)
    # No stress beyond the modelled slippage when the multiplier is one.
    assert _forward(analysis, turnover=breakeven * 2, cost_stress_multiplier=1.0)[
        "excess_at_cost_stress"
    ] == pytest.approx(base["plain_excess"])
    # The record's statistic over the forward months, for the pool, and
    # whether it meets the bar with the slice's own plain excess.
    assert base["residual_reading"] == {
        **verdict.residual_reading(
            _with_baselines(analysis, np.zeros(len(FORWARD_DAYS))), start=FORWARD_START, end=FORWARD_END, alpha=0.05
        ),
        "significant": True,
    }


def test_the_forward_slice_states_the_draws_its_replay_holds():
    """A replay whose random baseline drew 20 copies, as every replay did
    before ``BASELINE_DRAWS`` rose, is read today as 20 draws; a sidecar
    that does not say how many it holds is refused, never credited with
    today's count."""

    rng = np.random.default_rng(43)
    analysis = _analysis(_segment(FORWARD_DAYS, 0.10, rng))
    assert BASELINE_DRAWS != 20
    older = {**analysis, "baseline": {**analysis["baseline"], "k": 20}}
    assert _forward(older)["parameters"]["baseline_draws"] == 20
    unsaid = {key: value for key, value in analysis.items() if key != "baseline"}
    with pytest.raises(ValueError, match="how many draws"):
        _forward(unsaid)


def _with_baselines(analysis, baselines):
    """``analysis`` with the random baseline ``baselines``, and the draws
    block a sidecar carries beside it where it has none yet."""

    return {
        "baseline": {"k": BASELINE_DRAWS},
        **analysis,
        "baseline_daily": [
            [day, float(value)]
            for (day, _own), value in zip(analysis["strategy_daily"], baselines, strict=True)
        ],
    }


def test_every_reading_refuses_a_replay_without_a_random_baseline():
    """Every reading grades the active series, so a sidecar that carries no random
    baseline has nothing to read and is refused, never read as the strategy's own.
    Against a zero random baseline the holder's random baseline earns nothing and the
    plain selection is the account's own return."""
    rng = np.random.default_rng(101)
    forward = _analysis(
        _segment(FORWARD_DAYS, 0.10, rng), _segment(HELDOUT_DAYS, 0.02, rng, te=0.05)
    )
    bare = {key: value for key, value in forward.items() if key != "baseline_daily"}

    def heldout(sidecar):
        return _heldout(
            sidecar, max_drawdown=0.2, active_max_drawdown=0.2
        )

    def forward_slice(sidecar):
        arguments = {
            "start": FORWARD_START,
            "end": FORWARD_END,
            "seed_key": "artifact-1",
            "slippage_bps": 10.0,
            "turnover": 5.0,
            "round_trips": 12,
            "mean_gross": 1.0,
        }
        return verdict.forward_slice(sidecar, **_ruled(arguments))

    def residual(sidecar):
        return verdict.residual_reading(sidecar, alpha=0.05)

    for read in (heldout, forward_slice, verdict.graded_statistics, residual):
        with pytest.raises(ValueError, match="no random baseline"):
            read(bare)
        assert read(forward)["series"] == "active"
    for read in (heldout, forward_slice):
        raw = read(forward)["raw_readings"]
        assert raw["baseline_return"] == 0.0
        assert raw["plain_selection"] == raw["strategy_return"]


def test_the_graded_series_is_the_strategy_minus_its_random_baseline():
    """The return statistics are those of the active series, measured by the
    code that measures any series; the mandate's tracking error and beta stay
    the strategy's own, which the random baseline must not move."""
    rng = np.random.default_rng(102)
    research = _weekdays("20210701", "20250630")
    days, active, benchmark, size, _value = _segment(research, 0.06, rng, te=0.05, beta=0.05)
    _days, baselines, _b, _s, _v = _segment(
        research, 0.04, np.random.default_rng(103), beta=0.9, size_beta=0.3
    )
    # The random baseline rides the same factors as the book it was drawn from.
    baselines = baselines - _b * 0.9 - _s * 0.3 + benchmark * 0.9 + size * 0.3
    book = _with_baselines(_analysis((days, active + baselines, benchmark, size)), baselines)
    alone = _analysis((days, active, benchmark, size))

    graded = verdict.graded_statistics(book)
    assert graded["series"] == "active"
    assert graded["days"] == verdict.graded_statistics(alone)["days"]
    for key in ("plain_excess", "tracking_error", "market_beta"):
        assert graded[key] == pytest.approx(verdict.graded_statistics(alone)[key], rel=1e-9)

    registered = verdict.registered_mandate(book, rules=AcceptanceRules(**REQUIRED_RULES))
    own = verdict.graded_statistics(_analysis((days, active + baselines, benchmark, size)))
    assert registered["mandate"]["market_beta"] == pytest.approx(own["market_beta"], rel=1e-12)
    assert registered["mandate"]["market_beta"] == pytest.approx(0.95, abs=0.03)
    # The mandate's tracking error is the residual one, below the series' own.
    assert registered["mandate"]["tracking_error"] < own["tracking_error"]
    # No mandate set, none judged; one set and broken, refused.
    assert registered["reasons"] == []
    tight = AcceptanceRules(**REQUIRED_RULES, tracking_error_cap=0.01, beta_min=0.2, beta_max=0.5)
    assert verdict.registered_mandate(book, rules=tight)["reasons"] == [
        "registration_tracking_error_above_cap",
        "registration_beta_outside_band",
    ]

    # A day the random baseline does not cover would be graded against nothing.
    short = {**book, "baseline_daily": book["baseline_daily"][:-1]}
    with pytest.raises(ValueError, match="random baseline has no return"):
        verdict.graded_statistics(short)


def test_the_forward_mandate_and_active_drawdown_are_reported_whatever_the_rules():
    rng = np.random.default_rng(121)
    days, active, benchmark, size, _value = _segment(FORWARD_DAYS, 0.30, rng, te=0.05, beta=0.0)
    baselines = 1.0 * benchmark
    book = _with_baselines(_analysis((days, active + baselines, benchmark, size)), baselines)
    base = _forward(book)

    assert base["series"] == "active"
    assert base["max_drawdown"] != base["active_max_drawdown"]
    # A tight mandate and drawdown limit move no reading and judge nothing.
    tight = _forward(
        book,
        active_max_drawdown=base["active_max_drawdown"] / 2,
        tracking_error_cap=base["mandate"]["tracking_error"] / 2,
        beta_min=1.05,
        beta_max=1.15,
    )
    assert tight == base


def test_an_unmeasurable_slice_raises_instead_of_judging():
    rng = np.random.default_rng(91)
    analysis = _analysis(_segment(FORWARD_DAYS, 0.10, rng))

    with pytest.raises(ValueError, match="fewer than two days"):
        _forward(analysis, start="20250701", end="20250701")
    with pytest.raises(ValueError, match="bootstrap block"):
        _forward(analysis, start="20250701", end="20250718")
    with pytest.raises(ValueError, match="YYYYMMDD"):
        _forward(analysis, end="2026-06-30")
    # The factors are diagnostics: without them the slice is read all the
    # same, its loadings and its residual reading unmeasured.
    bare = _forward({**analysis, "size_factor_daily": []})
    assert bare["lower_bound"] == _forward(analysis)["lower_bound"]
    assert (bare["market_beta"], bare["size_beta"]) == (None, None)
    assert bare["mandate"] == {"tracking_error": None, "market_beta": None}
    assert "unmeasured" in bare["residual_reading"]


def _summary(*, slippage_bps=5.0, turnover=40.0):
    """The two summary fields the registration check's cost stress reads."""

    return {"turnover": turnover, "cost_sensitivity": {"slippage_bps": slippage_bps}}


def test_the_cost_stress_is_one_formula_for_a_row_and_a_forward_slice():
    """The forward slice's F5 reading, the registration check's and a research row's
    report are the same function of the graded series, the turnover and the
    slippage."""

    rng = np.random.default_rng(117)
    analysis = _analysis(_segment(FORWARD_DAYS, 0.10, rng, exact=True))
    block = _forward(analysis, turnover=30.0, slippage_bps=5.0, cost_stress_multiplier=2.0)
    statistics = verdict.graded_statistics(_with_baselines(analysis, np.zeros(len(FORWARD_DAYS))))
    assert block["excess_at_cost_stress"] == verdict.excess_at_cost_stress(
        statistics["plain_excess"],
        statistics["days"],
        cost_stress_multiplier=2.0,
        slippage_bps=5.0,
        turnover=30.0,
    )
    assert block["excess_at_cost_stress"] == verdict.summary_excess_at_cost_stress(
        statistics, _summary(turnover=30.0), cost_stress_multiplier=2.0
    )
    assert block["excess_at_cost_stress"] == pytest.approx(
        0.10 - 5.0 * 30.0 * 1e-4 / (statistics["days"] / TRADING_DAYS_PER_YEAR)
    )


def _rally_book(rng, *, alpha, active_beta, days=FORWARD_DAYS):
    """A book whose selection earns ``alpha`` a year after the regression but
    holds lower-beta names than its random copies (``active_beta`` < 0) while
    the benchmark rallies about 45 % a year: a regression intercept would
    credit the lag back, the holder does not get it, and neither does the
    series the gates grade."""

    n = len(days)
    benchmark = rng.normal(0.0015, 0.01, n)
    size = rng.normal(0.0, 0.004, n)
    baselines = 0.9 * benchmark + rng.normal(0.0, 0.003, n)
    active = alpha / TRADING_DAYS_PER_YEAR + active_beta * benchmark + rng.normal(0.0, 0.003, n)
    return _with_baselines(_analysis((list(days), baselines + active, benchmark, size)), baselines)


def _selection_book(rng, mean, *, days=FORWARD_DAYS):
    """A book whose daily return minus its random baseline's averages exactly ``mean`` a
    year over ``days``, around noise of about 4.8 % a year."""

    n = len(days)
    benchmark = rng.normal(0.0, 0.01, n)
    size = rng.normal(0.0, 0.004, n)
    baselines = 0.9 * benchmark + rng.normal(0.0, 0.003, n)
    noise = rng.normal(0.0, 0.003, n)
    active = noise - noise.mean() + mean / TRADING_DAYS_PER_YEAR
    return _with_baselines(_analysis((list(days), baselines + active, benchmark, size)), baselines)


def _intercept(analysis, start="", end=""):
    """The annualised intercept of the graded series on the factor legs:
    what a regressed grade would have read."""

    rows, _dropped, _names = verdict._regression_rows(verdict._graded(analysis), start, end)
    return float(factor_ols(rows[:, 0], rows[:, 1:])[0][0]) * TRADING_DAYS_PER_YEAR


def test_f2_grades_a_negative_market_loading_on_what_it_earned():
    """A book that lost to its own random baseline in a rally because it held
    lower-beta names: a regressed reading would pass it, F2 reads the series
    the holder earned and refuses it, and the holder's readings say why."""

    rng = np.random.default_rng(118)
    book = _rally_book(rng, alpha=0.12, active_beta=-0.5)
    judged = _forward(book)
    raw = judged["raw_readings"]
    assert _intercept(book, FORWARD_START, FORWARD_END) > 0
    assert judged["market_beta"] == pytest.approx(-0.5, abs=0.05)
    assert raw["plain_selection"] < 0
    assert judged["lower_bound"] < judged["plain_excess"] < 0
    # Its residual IR clears the threshold on the loading alone; the bar also
    # asks for the plain excess, so the slice does not meet it.
    reading = judged["residual_reading"]
    assert reading["residual_information_ratio"] >= reading["threshold"]
    assert reading["significant"] is False


def test_heldout_reads_a_negative_market_loading_on_what_it_earned():
    """Held-out reads the plain series too: a book that lagged its random baseline
    through a Held-out rally on its lower-beta names reads below zero where
    its regression intercept would not."""

    book = _rally_book(
        np.random.default_rng(123), alpha=0.0, active_beta=-0.5, days=FORWARD_DAYS + HELDOUT_DAYS
    )
    heldout = _heldout(book)
    assert heldout["plain_excess"] < 0 < _intercept(book, HELDOUT_START, HELDOUT_END)
    assert heldout["market_beta"] < 0


def test_f2_is_the_lower_bound_of_the_plain_mean():
    """F2 reports more than a positive mean: the one-sided bound of the
    graded series' mean. A book frozen with no replicate is read on its own
    series."""

    rng = np.random.default_rng(122)

    def judged(mean, **overrides):
        return _forward(_selection_book(rng, mean), **overrides)

    # A mean above zero inside its own noise reads a negative bound.
    thin = judged(0.01)
    assert thin["plain_excess"] == pytest.approx(0.01, rel=1e-9)
    assert thin["lower_bound"] < 0 < thin["plain_excess"]
    # One clear of its noise reads a positive one.
    clear = judged(0.15)
    assert 0 < clear["lower_bound"] < clear["plain_excess"]

    # The bound is the documented procedure on the plain series: blocks of
    # BOOTSTRAP_BLOCK_DAYS, BOOTSTRAP_DRAWS draws, the artifact seed.
    book = _selection_book(rng, 0.05)
    series = np.array(
        [
            own - drawn
            for (_day, own), (_same, drawn) in zip(book["strategy_daily"], book["baseline_daily"], strict=True)
        ]
    )
    bound = _forward(book, forward_confidence=0.9)
    seed = int.from_bytes(hashlib.sha256(b"artifact-1").digest()[:8], "big")
    blocks = -(-len(series) // verdict.BOOTSTRAP_BLOCK_DAYS)
    starts = np.random.default_rng(seed).integers(
        0, len(series) - verdict.BOOTSTRAP_BLOCK_DAYS + 1, size=(verdict.BOOTSTRAP_DRAWS, blocks)
    )
    index = (starts[:, :, None] + np.arange(verdict.BOOTSTRAP_BLOCK_DAYS)).reshape(len(starts), -1)
    means = series[index[:, : len(series)]].mean(axis=1)
    assert bound["lower_bound"] == pytest.approx(
        float(np.quantile(means, 0.1)) * TRADING_DAYS_PER_YEAR, rel=1e-12
    )
    assert _forward(book, seed_key="artifact-2")["lower_bound"] != pytest.approx(
        _forward(book)["lower_bound"]
    )


def test_the_holders_readings_are_the_stored_series_compounded():
    """Every reading is the stored daily series compounded over the slice's own
    days, the differences are cumulative, and the plain excess is the graded
    series' mean over the slice's days; the verdict states them in words for
    both slices."""

    rng = np.random.default_rng(119)
    book = _rally_book(rng, alpha=0.05, active_beta=-0.3, days=FORWARD_DAYS + HELDOUT_DAYS)

    def compound(key, start, end):
        values = [value for day, value in book[key] if start <= day <= end]
        return float(np.prod(1.0 + np.array(values)) - 1.0)

    forward = _forward(book)
    raw = forward["raw_readings"]
    strategy = compound("strategy_daily", FORWARD_START, FORWARD_END)
    benchmark = compound("benchmark_daily", FORWARD_START, FORWARD_END)
    baselines = compound("baseline_daily", FORWARD_START, FORWARD_END)
    assert raw == pytest.approx(
        {
            "strategy_return": strategy,
            "benchmark_return": benchmark,
            "baseline_return": baselines,
            "raw_excess": strategy - benchmark,
            "plain_selection": strategy - baselines,
        },
        rel=1e-12,
    )
    active = [
        own - drawn
        for (day, own), (_day, drawn) in zip(book["strategy_daily"], book["baseline_daily"], strict=True)
        if FORWARD_START <= day <= FORWARD_END
    ]
    assert forward["plain_excess"] == pytest.approx(np.mean(active) * TRADING_DAYS_PER_YEAR, rel=1e-12)
    # Empty bounds take the whole sidecar.
    assert verdict.holder_readings(book)["baseline_return"] == pytest.approx(
        compound("baseline_daily", "", "99999999"), rel=1e-12
    )
    # A span with no stored day reads nothing rather than zero.
    assert verdict.holder_readings(book, start="20300101", end="20301231") == dict.fromkeys(raw)

    heldout = _heldout(book)
    assert heldout["raw_readings"]["strategy_return"] == pytest.approx(
        compound("strategy_daily", HELDOUT_START, HELDOUT_END), rel=1e-12
    )


def test_f2_reads_the_book_and_its_seed_replicates_as_one_daily_series():
    """With seed replicates the forward slice carries each one's readings and
    their mean with the book, and F2 bounds the day-by-day mean of their
    active series, whatever the frozen seed read alone; a replicate that
    cannot be read alike is never dropped from the mean, the slice is not
    read. Held-out reports the replicates too."""

    rng = np.random.default_rng(121)
    book = _selection_book(rng, 0.12)

    def replicate(analysis, name="replicate"):
        return ({"artifact_id": name, "source_step_id": f"step_{name}"}, analysis)

    alone = _forward(book)
    assert "seed_replicates" not in alone and "seed_mean" not in alone
    assert alone["lower_bound"] > 0

    # The frozen seed clears the bound alone; with the other two seeds the
    # mean is still above zero, and no longer clear of its noise.
    others = [replicate(_selection_book(rng, -0.03), "b"), replicate(_selection_book(rng, -0.07), "c")]
    sunk = _forward(book, seed_replicates=others)
    mean = sunk["seed_mean"]
    assert mean["members"] == 3
    assert mean["plain_excess"] == pytest.approx((0.12 - 0.03 - 0.07) / 3, rel=1e-9)
    assert sunk["lower_bound"] < 0 < mean["plain_excess"]
    assert [block["artifact_id"] for block in sunk["seed_replicates"]] == ["b", "c"]
    assert sunk["seed_replicates"][0]["plain_excess"] == pytest.approx(-0.03, rel=1e-9)
    # The bound is drawn on the day-by-day mean of the three active series.
    members = [book, *(sidecar for _identity, sidecar in others)]
    daily = np.mean(
        [
            [own - drawn for (_day, own), (_same, drawn) in zip(m["strategy_daily"], m["baseline_daily"], strict=True)]
            for m in members
        ],
        axis=0,
    )
    assert sunk["lower_bound"] == verdict.bootstrap_lower_bound(daily, "artifact-1", confidence=0.8)
    # Every other reading stays the book's own.
    added = ("seed_replicates", "seed_mean", "lower_bound")
    assert {key: value for key, value in sunk.items() if key not in added} == {
        key: value for key, value in alone.items() if key not in added
    }

    # Seeds that agree pass together.
    agreed = _forward(
        book,
        seed_replicates=[replicate(_selection_book(rng, 0.10)), replicate(_selection_book(rng, 0.08))],
    )
    assert agreed["lower_bound"] > 0

    # A replicate without a random baseline, or one that measured other days.
    with pytest.raises(ValueError, match="no random baseline"):
        _forward(book, seed_replicates=[replicate({**others[0][1], "baseline_daily": []})])
    short = _selection_book(rng, 0.10, days=FORWARD_DAYS[:-1])
    with pytest.raises(ValueError, match="measured other days than the registered book"):
        _forward(book, seed_replicates=[replicate(short)])

    span = FORWARD_DAYS + HELDOUT_DAYS
    long_book, long_other = _selection_book(rng, 0.10, days=span), _selection_book(rng, -0.50, days=span)
    heldout = _heldout(long_book, seed_replicates=[replicate(long_other)])
    assert heldout["seed_mean"]["members"] == 2
    assert "lower_bound" not in heldout


def test_the_condition_table_is_the_one_list_of_what_a_record_can_carry():
    """Every condition has its own reason token, every condition is a
    registration's (nothing after the registration judges), and the only
    optional conditions are the tracking mandate's, which its cap turns on."""

    reasons = [condition.reason for condition in verdict.CONDITIONS]
    assert len(reasons) == len(set(reasons))
    stages: dict[str, list[verdict.Condition]] = {}
    for condition in verdict.CONDITIONS:
        stages.setdefault(condition.stage, []).append(condition)
    assert list(stages) == ["nomination", "registration", "mandate", "seeds"]
    assert {condition.requires for condition in verdict.CONDITIONS} == {"", "tracking_error_cap"}
    # Replicates are optional: the only seed condition is a named one's validity.
    assert {condition.reason for condition in stages["seeds"]} == {
        "registration_seed_replicate_invalid",
    }
    retired = {"sealed", "validity", "strategy_error", "graduat"}
    assert not any(word in reason for reason in reasons for word in retired)


def test_a_reading_meets_the_bar_only_at_its_threshold_with_a_positive_plain_excess():
    """The bar is the residual IR at or above its own threshold (the p <= alpha
    side) and the plain excess of the same series above zero, both measured.
    A reading the statistic could not read carries no flag, and neither does
    one with a number missing or not finite: no flag is derived from it."""

    flag = verdict.significance_flag
    threshold = verdict.residual_threshold(5.0, 0.05)
    above = {"residual_information_ratio": threshold + 0.4, "threshold": threshold}
    at = {"residual_information_ratio": threshold, "threshold": threshold}
    below = {"residual_information_ratio": threshold - 0.01, "threshold": threshold}
    assert flag(above, 0.04) == flag(at, 0.04) == {"significant": True}
    # A residual above its threshold beside a book that lost to its random baseline.
    assert flag(above, -0.10) == flag(above, 0.0) == flag(at, 0.0) == {"significant": False}
    assert flag(below, 0.04) == {"significant": False}
    unmeasured = {"unmeasured": "59 day(s) carry every leg of the regression, fewer than 60"}
    assert flag(unmeasured, 0.04) == flag(unmeasured, None) == {}
    for reading, excess in (
        (above, None),
        (above, math.nan),
        ({"residual_information_ratio": math.inf, "threshold": threshold}, 0.04),
        ({"residual_information_ratio": threshold + 0.4}, 0.04),
    ):
        assert flag(reading, excess) == {}


def test_a_replay_with_a_non_finite_day_renders_its_readings_without_a_flag():
    """A non-finite daily return leaves the plain excess not a number while the
    regression drops that day: the row and the slice render as before, the
    excess as it is, and carry no flag."""

    analysis = _analysis(_segment(FORWARD_DAYS, 0.30, np.random.default_rng(41), te=0.05))
    analysis["strategy_daily"][5][1] = math.nan
    row = active_reading(analysis, {}, rules=AcceptanceRules(**REQUIRED_RULES))
    assert math.isnan(row["excess"]) and math.isfinite(row["residual_information_ratio"])
    assert "significant" not in row
    reading = _forward(analysis)["residual_reading"]
    assert math.isfinite(reading["residual_information_ratio"]) and "significant" not in reading


def test_the_flag_follows_the_excess_its_block_reports_over_every_day_of_the_span():
    """The residual reads only the days that carry every leg; the excess beside
    it, and so the flag, reads every day of the span. Leading days without
    legs that earned enough turn a book that lost to its baseline over the
    regressed days into a positive excess over the span: the block reports
    that excess and the flag follows it, so it can be read off the block."""

    rally = _rally_book(np.random.default_rng(118), alpha=0.12, active_beta=-0.5)
    regressed = verdict.residual_reading(rally, alpha=0.05)
    assert regressed["residual_information_ratio"] >= regressed["threshold"]
    assert verdict.graded_statistics(rally)["plain_excess"] < 0
    leading = _weekdays("20250616", "20250630")
    book = {
        **rally,
        "strategy_daily": [[day, 0.03] for day in leading] + rally["strategy_daily"],
        "baseline_daily": [[day, 0.0] for day in leading] + rally["baseline_daily"],
    }
    row = active_reading(book, {}, rules=AcceptanceRules(**REQUIRED_RULES))
    assert row["residual_information_ratio"] == pytest.approx(regressed["residual_information_ratio"], abs=1e-6)
    assert row["excess"] > 0
    assert row["significant"] is True


def test_a_reading_is_weighed_by_its_null_p_value_and_readings_pool_by_their_years():
    """Under the null a residual IR over ``years`` is normal with standard
    deviation 1/sqrt(years): its one-sided p-value is 1 - Phi(IR sqrt(years)),
    at the threshold exactly alpha. Readings of independent strategies pool by
    their years; one that states no IR is counted, not pooled."""

    assert verdict.null_p_value(verdict.residual_threshold(5.0, 0.05), 5.0) == pytest.approx(0.05)
    assert verdict.null_p_value(0.0, 3.0) == pytest.approx(0.5)
    readings = [
        {"residual_information_ratio": 1.0, "years": 1.0},
        {"residual_information_ratio": -0.5, "years": 1.0},
        {"residual_information_ratio": 0.4, "years": 2.0},
        {"unmeasured": "fewer than 60 days"},
    ]
    pooled = verdict.pooled_reading(readings)
    assert (pooled["count"], pooled["unmeasured"], pooled["years"]) == (3, 1, 4.0)
    assert pooled["residual_information_ratio"] == pytest.approx((1.0 - 0.5 + 0.8) / 4.0)
    assert pooled["z"] == pytest.approx(pooled["residual_information_ratio"] * 2.0)
    assert pooled["p_value"] == pytest.approx(1.0 - NormalDist().cdf(pooled["z"]))
    assert verdict.pooled_reading([]) == {"count": 0, "unmeasured": 0}


def test_negative_beta_long_short_ols_inflation_and_dgtw_losers_are_never_significant():
    """A long-only book with negative loading on a high-return long-short style
    leg (e.g. turnover_beta = -0.7 against a +25%/yr low-minus-high turnover
    factor) gets +17.5%/yr phantom OLS intercept that cannot be collected
    long-only. ``significance_flag`` rejects both DGTW money-losers
    (``dgtw_excess_annualized <= 0``) and cliff-gamers whose tiny positive
    ``plain_excess`` / ``dgtw_excess_annualized`` sit below the threshold, while
    surfacing ``dgtw_ir``, ``dgtw_excess_annualized`` and
    ``board_benchmark_excess`` in verdict readings."""

    rng = np.random.default_rng(77)
    n = len(FORWARD_DAYS)
    market = rng.normal(0.0002, 0.01, n)
    size = rng.normal(0.0, 0.005, n)
    value = rng.normal(0.0, 0.004, n)
    # Long-short turnover leg earns +28%/yr.
    turnover = rng.normal(0.28 / TRADING_DAYS_PER_YEAR, 0.008, n)
    noise = rng.normal(0.0, 0.002, n)
    noise -= noise.mean()

    # Book has tiny +0.2%/yr plain active excess against baseline, negative
    # DGTW excess (-3%/yr vs same-characteristic peers), and turnover_beta = -0.6
    # so OLS residual_excess = 0.002 + 0.6 * 0.28 ≈ +17%/yr (IR >> threshold!).
    baseline = 0.9 * market
    active = 0.002 / TRADING_DAYS_PER_YEAR - 0.6 * (turnover - turnover.mean()) + noise
    strategy = baseline + active
    dgtw_bench = strategy + 0.03 / TRADING_DAYS_PER_YEAR  # strategy loses -3%/yr to DGTW peers
    board_bench = 0.8 * market

    sidecar = {
        "strategy_daily": [[d, float(v)] for d, v in zip(FORWARD_DAYS, strategy)],
        "baseline_daily": [[d, float(v)] for d, v in zip(FORWARD_DAYS, baseline)],
        "benchmark_daily": [[d, float(v)] for d, v in zip(FORWARD_DAYS, market)],
        "board_benchmark_daily": [[d, float(v)] for d, v in zip(FORWARD_DAYS, board_bench)],
        "dgtw_benchmark_daily": [[d, float(v)] for d, v in zip(FORWARD_DAYS, dgtw_bench)],
        "size_factor_daily": [[d, float(v)] for d, v in zip(FORWARD_DAYS, size)],
        "value_factor_daily": [[d, float(v)] for d, v in zip(FORWARD_DAYS, value)],
        "turnover_factor_daily": [[d, float(v)] for d, v in zip(FORWARD_DAYS, turnover)],
        "baseline": {"k": BASELINE_DRAWS},
    }
    # Give turnover a positive mean so OLS intercept is inflated while active mean stays +0.2%/yr.
    reading = verdict.residual_reading(sidecar, alpha=0.05)
    assert reading["turnover_beta"] < -0.5
    assert reading["residual_information_ratio"] > reading["threshold"] * 2
    assert reading["dgtw_excess_annualized"] < 0
    graded = verdict.graded_statistics(sidecar)
    assert graded["plain_excess"] > 0

    # 1. DGTW money-loser is rejected despite plain_excess > 0 and OLS IR >> threshold!
    assert verdict.significance_flag(reading, graded["plain_excess"]) == {"significant": False}
    fwd = _forward(sidecar)
    assert fwd["residual_reading"]["significant"] is False
    assert fwd["dgtw_excess_annualized"] < 0 and fwd["dgtw_ir"] < 0
    assert "board_benchmark_excess" in fwd
    assert "board_benchmark_return" in fwd["raw_readings"]

    # 2. Even if DGTW excess is nudged barely positive (+0.2%/yr cliff-gaming),
    # negative long-short style beta cannot inflate OLS residual IR above collectable active excess!
    cliff_sidecar = {
        **sidecar,
        "dgtw_benchmark_daily": [
            [d, float(v - 0.002 / TRADING_DAYS_PER_YEAR)] for d, v in zip(FORWARD_DAYS, strategy)
        ],
    }
    cliff_reading = verdict.residual_reading(cliff_sidecar, alpha=0.05)
    assert cliff_reading["dgtw_excess_annualized"] == pytest.approx(0.002, abs=1e-6)
    assert cliff_reading["residual_information_ratio"] > cliff_reading["threshold"] * 2
    assert verdict.significance_flag(cliff_reading, graded["plain_excess"]) == {"significant": False}

    # 3. Genuine cell-level selection (+12%/yr DGTW active excess) passes cleanly!
    skilled_active = 0.12 / TRADING_DAYS_PER_YEAR - 0.2 * (turnover - turnover.mean()) + noise
    skilled_strategy = baseline + skilled_active
    skilled_sidecar = {
        **sidecar,
        "strategy_daily": [[d, float(v)] for d, v in zip(FORWARD_DAYS, skilled_strategy)],
        "dgtw_benchmark_daily": [
            [d, float(v - 0.12 / TRADING_DAYS_PER_YEAR - rng.normal(0.0, 0.001))]
            for d, v in zip(FORWARD_DAYS, skilled_strategy)
        ],
    }
    skilled_fwd = _forward(skilled_sidecar)
    assert skilled_fwd["dgtw_excess_annualized"] > 0.10
    assert skilled_fwd["dgtw_ir"] > 1.5
    assert skilled_fwd["residual_reading"]["significant"] is True
