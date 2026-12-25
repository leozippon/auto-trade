"""Barra-lite style / benchmark attribution — single computation point.

All attribution math runs HOST-SIDE at replay completion, and every input is
frozen run data — never the mutable raw lake (whose history gets revised, see
the revision ledger; recomputing later from raw could disagree with what the
Agent actually saw):

- strategy daily returns: the window's own ``equity_curve``;
- holdings: the replay result's end-of-day position snapshots;
- cross-sectional style ranks: the replay slot's ``daily.parquet``;
- size, value and turnover legs: the same bars, of the names on the boards the
  account may buy on, sorted where the view cache holds them on the trading
  days just before the replay (:func:`_factor_legs`);
- benchmark: the experiment's ``benchmark_index`` rows of ``index_daily`` inside
  the replay slot's ``macro.parquet``;
- SW L1 industry: each replay slot's as-of ``universe.parquet``, the vintage
  the strategy's view publishes while that slot runs, so a span classifies each
  day's holdings under the membership in force on that day.

Every replay writes one ``style_analysis.json`` beside its result
(validation and forward replays alike; the forward replay runs after research
ends), which is what the console serves — the web layer performs no
attribution computation and touches no raw data.

A formal replay's sidecar also carries its random baseline
(``null_control.run_null_control``): the composite's daily return beside the
strategy's own, and the active series (strategy minus composite) read as it
is (``stats.plain_statistics``), which is what ``pipelines/verdict.py``
grades.

The blocks are of two kinds. ``style`` (tilts, industries, holdings) and the
sidecar's own ``factor_regression`` describe the book and degrade to None or
empty blocks when an input is missing. ``strategy_daily``, ``baseline_daily``
and the factor legs (:data:`FACTOR_SERIES`) are graded: ``pipelines/verdict.py``
fits them with :func:`factor_ols` for the verdict and the validation record
alike. So the analysis refuses what it cannot read truthfully: a Broker profile
that pins no boards (the random baseline refuses it too) and a warm-up that is
not wholly before the replay.
"""

from __future__ import annotations

import math
from bisect import bisect_left
from collections.abc import Callable, Collection, Mapping, Sequence
from datetime import datetime, time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from autotrade.common.records import write_json_atomic
from autotrade.common.time import CN_TZ, utc_now
from autotrade.environment.broker_core import BOARDS, board_of
from autotrade.environment.data.contracts import benchmark_index_label

from .market import date_text
from .stats import (
    TRADING_DAYS_PER_YEAR,
    ReplayResult,
    active_analysis,
    compounded_drawdown,
    compounded_return,
    daily_returns_from_curve,
    plain_statistics,
    series_pairs,
    total_return_from_curve,
)

# The fewest overlapping days the factor regression runs on: a span shorter
# than this has no loadings and no residual tracking error. The Held-out slot
# is refused below it (``pipelines.calendar.ResearchGeometry.heldout``), so a
# verdict never waits on a replay it cannot read.
MIN_REGRESSION_DAYS = 8
STYLE_ARTIFACT_NAME = "style_analysis.json"
# 4 (2026-11-15): the strategy, benchmark, size, value, turnover and random
# baseline series, and the factor regression over the market, size, value and
# turnover legs. Version 3 had no turnover series or loading and a
# single-factor benchmark regression beside the factor one; a version-3
# sidecar stays readable and is read on the three legs it stored
# (:func:`stored_factor_series`), never re-scored.
STYLE_SCHEMA_VERSION = 4
READABLE_STYLE_SCHEMA_VERSIONS = frozenset({3, STYLE_SCHEMA_VERSION})
_STYLE_COLUMNS = ("circ_mv", "pb", "turnover_rate")
# The size, value and turnover legs of the factor regression: daily spreads of
# the replay's own bars, over the names of the boards the account may buy on,
# equal-weighted inside each leg, the legs formed on the previous trading
# day's value -- small minus big float cap, high minus low book-to-price
# (1 / pb, names with pb <= 0 left out), and low minus high turnover: a name's
# mean daily turnover rate over the last ``_TURNOVER_DAYS`` trading days, read
# where at least ``_TURNOVER_MIN_DAYS`` of them carry one. The
# audited edge read as a small-cap / low-beta tilt rather than proven alpha,
# and a raw excess return cannot tell those apart; the measured rankers'
# residual then read mostly as low turnover, and the lowest-turnover decile
# with no model cleared the research-year threshold on the other three legs
# (2026-11-15). These are not Barra or Fama-French factors and the result
# says so in ``method``.
_FACTOR_QUANTILE = 0.3
_FACTOR_MIN_NAMES = 30
_TURNOVER_DAYS = 20
_TURNOVER_MIN_DAYS = 10
# The legs every factor regression reads, by the sidecar series that stores
# each, in the order of their betas. A positive size, value or turnover
# loading is a tilt toward small caps, cheap names or low-turnover names.
FACTOR_SERIES = (
    ("market_beta", "benchmark_daily"),
    ("size_beta", "size_factor_daily"),
    ("value_beta", "value_factor_daily"),
    ("turnover_beta", "turnover_factor_daily"),
)
# The legs a version-3 sidecar stored, before the turnover leg joined.
VERSION_3_FACTOR_SERIES = FACTOR_SERIES[:3]


def stored_factor_series(analysis: Mapping[str, object]) -> tuple[tuple[str, str], ...]:
    """The legs a stored series is read on: every leg of :data:`FACTOR_SERIES`,
    or the market, size and value legs of one written before the turnover leg
    joined -- a version-3 sidecar, or a validation record entry read off one,
    neither of which carries ``turnover_factor_daily`` -- so a stored reading
    reads as it was taken. A sidecar written since always carries the series,
    empty where the leg could not be built, and such a reading is unmeasured,
    never taken on fewer legs."""

    return FACTOR_SERIES if "turnover_factor_daily" in analysis else VERSION_3_FACTOR_SERIES


def regression_method(benchmark_index: str) -> str:
    """The caliber sentence every factor loading and residual tracking error
    is computed under.

    Names the experiment's own benchmark: the market leg is index-specific, the size,
    value and turnover legs are built from the names of the boards the account
    may buy on whatever the benchmark is.
    """

    return (
        f"日度收益对{benchmark_index_label(benchmark_index)}收益、规模因子、价值因子与换手因子"
        "（后三者取本实验可买板块（permitted_boards）的全部股票、不是本实验股票池，"
        f"按前一交易日分组的 {_FACTOR_QUANTILE:.0%} 等权两端之差："
        "规模为流通市值最小减最大，价值为账面市值比 1/pb 最高减最低，pb 不为正的股票不入组，"
        f"换手为近 {_TURNOVER_DAYS} 个交易日平均换手率最低减最高，不足 {_TURNOVER_MIN_DAYS} 日有值的股票不入组）"
        "的 OLS，给出各因子载荷与残差跟踪误差"
        f"（按 {TRADING_DAYS_PER_YEAR} 个交易日年化）"
    )


def slot_benchmark(
    replay_dir: Path | Sequence[Path] | None,
    *,
    benchmark_index: str,
) -> dict[str, float]:
    """Benchmark daily returns of one replay slot, or of every slot of a span.

    ``benchmark_index`` is the experiment's own benchmark. Consecutive slots partition
    their rows, so a span's series is the union.
    """
    if replay_dir is None:
        return {}
    if not isinstance(replay_dir, (str, Path)):
        return {
            day: value
            for slot in replay_dir
            for day, value in slot_benchmark(slot, benchmark_index=benchmark_index).items()
        }
    path = Path(replay_dir) / "macro.parquet"
    if not path.is_file():
        return {}
    required = {"dataset", "ts_code", "trade_date", "pct_chg"}
    # A macro file without these columns carries no index rows: no benchmark
    # for this slot. Any other read failure is a damaged file and surfaces.
    if not required.issubset(pq.read_schema(path).names):
        return {}
    frame = pd.read_parquet(
        path,
        columns=list(required),
        filters=[
            ("dataset", "==", "index_daily"),
            ("ts_code", "==", benchmark_index),
        ],
    )
    result: dict[str, float] = {}
    for date, raw in zip(frame["trade_date"], frame["pct_chg"]):
        try:
            value = float(raw)
        except (TypeError, ValueError):
            continue
        if math.isfinite(value):
            # macro.parquet's index_daily keeps pct_chg in percent (no snapshot
            # factor), unlike daily.parquet's already-decimal pct_chg.
            result[date_text(date)] = value / 100.0
    return result


def slot_membership(
    slots: Sequence[Path], *, benchmark_index: str
) -> dict[str, frozenset[str]] | None:
    """The benchmark's constituents by cross-section date, over the given slots.

    ``index_weight`` rides in ``macro.parquet``: a replay slot carries the
    month-end cross-sections dated inside it and the decision view the history
    before its anchor, so a span's table is the union over both. None when no
    slot mounts the dataset -- it is a per-experiment selection, and a mounted one
    writes its columns even where its window holds no row -- so an experiment that
    mounts it but whose release has no section of this index in the span gets
    an empty mapping, never the unmounted answer.
    """

    columns = ["dataset", "index_code", "trade_date", "con_code"]
    result: dict[str, frozenset[str]] | None = None
    for slot in slots:
        path = Path(slot) / "macro.parquet"
        if not path.is_file() or not set(columns).issubset(pq.read_schema(path).names):
            continue
        result = {} if result is None else result
        frame = pd.read_parquet(
            path,
            columns=columns,
            filters=[
                ("dataset", "==", "index_weight"),
                ("index_code", "==", benchmark_index),
            ],
        )
        for date, group in frame.groupby("trade_date"):
            result[date_text(date)] = frozenset(group["con_code"].astype(str))
    return result


def slot_constituent_weights(
    slots: Sequence[Path], *, benchmark_index: str
) -> dict[str, dict[str, float]] | None:
    """Benchmark constituent weights by cross-section date over ``slots``,
    falling back to equal weights (``1.0``) when ``index_weight`` carries no
    positive numeric ``weight`` column. Returns ``None`` when ``index_weight``
    is not mounted on any slot."""

    required = ["dataset", "index_code", "trade_date", "con_code"]
    result: dict[str, dict[str, float]] | None = None
    for slot in slots:
        path = Path(slot) / "macro.parquet"
        if not path.is_file():
            continue
        names = set(pq.read_schema(path).names)
        if not set(required).issubset(names):
            continue
        result = {} if result is None else result
        has_weight = "weight" in names
        columns = [*required, "weight"] if has_weight else list(required)
        frame = pd.read_parquet(
            path,
            columns=columns,
            filters=[
                ("dataset", "==", "index_weight"),
                ("index_code", "==", benchmark_index),
            ],
        )
        for date, group in frame.groupby("trade_date"):
            codes = group["con_code"].astype(str).tolist()
            if has_weight:
                raw_w = pd.to_numeric(group["weight"], errors="coerce").to_numpy(dtype=float)
                valid_w = np.isfinite(raw_w) & (raw_w > 0)
                weights = (
                    {code: float(w) for code, w, ok in zip(codes, raw_w, valid_w) if ok}
                    if valid_w.any()
                    else {code: 1.0 for code in codes}
                )
            else:
                weights = {code: 1.0 for code in codes}
            if weights:
                result[date_text(date)] = weights
    return result


def _daily_return_series(frame: pd.DataFrame) -> np.ndarray | None:
    """Decimal daily returns of ``frame`` rows: ``pct_chg`` when present,
    otherwise ``close / pre_close - 1``."""

    if "pct_chg" in frame.columns:
        return pd.to_numeric(frame["pct_chg"], errors="coerce").to_numpy(dtype=float)
    if {"close", "pre_close"}.issubset(frame.columns):
        close = pd.to_numeric(frame["close"], errors="coerce").to_numpy(dtype=float)
        pre_close = pd.to_numeric(frame["pre_close"], errors="coerce").to_numpy(dtype=float)
        valid = np.isfinite(close) & (close > 0) & np.isfinite(pre_close) & (pre_close > 0)
        out = np.full(len(frame), np.nan, dtype=float)
        out[valid] = close[valid] / pre_close[valid] - 1.0
        return out
    return None


def _board_benchmark_daily(
    replay_daily: pd.DataFrame,
    strategy_dates: Sequence[str],
    benchmark: Mapping[str, float],
    constituent_weights: Mapping[str, Mapping[str, float]] | None,
    permitted_boards: Collection[str] | None,
) -> dict[str, float]:
    """Board-eligible benchmark index daily returns when ``permitted_boards``
    excludes boards (e.g. ``star``/``bj``) and ``index_weight`` is mounted.

    Uses strictly prior-day PIT constituent cross-sections (``section_date < date``),
    renormalizing constituent weights across permitted-board members. On days
    where the PIT cross-section holds no excluded-board constituents, uses the
    official benchmark return directly."""

    if (
        permitted_boards is None
        or set(permitted_boards) >= set(BOARDS)
        or not constituent_weights
    ):
        return {}
    symbol_col = _symbol_column(replay_daily)
    returns_arr = _daily_return_series(replay_daily)
    if symbol_col not in replay_daily.columns or "trade_date" not in replay_daily.columns or returns_arr is None:
        return {}

    permitted = set(permitted_boards)
    section_dates = sorted(constituent_weights)
    raw_dates = replay_daily["trade_date"]
    d_map = {val: date_text(val) for val in raw_dates.unique()}
    norm_dates = raw_dates.map(d_map).to_numpy()
    norm_syms = replay_daily[symbol_col].astype(str).str.strip().to_numpy()
    by_day: dict[str, dict[str, float]] = {}
    wanted = set(strategy_dates)
    for day, sym, ret in zip(norm_dates, norm_syms, returns_arr):
        if day in wanted and math.isfinite(float(ret)):
            by_day.setdefault(str(day), {})[str(sym)] = float(ret)

    result: dict[str, float] = {}
    for day in strategy_dates:
        pos = bisect_left(section_dates, day)
        if pos == 0:
            if day in benchmark:
                result[day] = float(benchmark[day])
            continue
        weights = constituent_weights[section_dates[pos - 1]]
        has_excluded = any(board_of(code) not in permitted for code in weights)
        if not has_excluded:
            if day in benchmark:
                result[day] = float(benchmark[day])
            continue
        day_rets = by_day.get(day, {})
        w_sum = 0.0
        wr_sum = 0.0
        has_permitted_member = False
        for code, w in weights.items():
            if board_of(code) not in permitted:
                continue
            has_permitted_member = True
            r = day_rets.get(code)
            if r is not None:
                w_sum += w
                wr_sum += w * r
        if w_sum > 0:
            result[day] = wr_sum / w_sum
        elif not has_permitted_member:
            result[day] = 0.0
        elif day in benchmark:
            result[day] = float(benchmark[day])
    return result


def _monotone_book_to_price(pb: np.ndarray) -> np.ndarray:
    """Monotone book-to-price rank score: ``1 / pb`` where ``pb > 0``, and
    ``-1 + 1 / (1 - pb)`` in ``(-1, 0]`` where ``pb <= 0`` so negative-book
    stocks remain sortable in the lowest-value bucket."""

    out = np.full(pb.shape, np.nan, dtype=float)
    finite = np.isfinite(pb)
    pos = finite & (pb > 0)
    non_pos = finite & (pb <= 0)
    out[pos] = 1.0 / pb[pos]
    out[non_pos] = -1.0 + 1.0 / (1.0 - pb[non_pos])
    return out


def _dgtw_benchmark_daily(
    replay_daily: pd.DataFrame,
    warmup: pd.DataFrame | None,
    curve: Sequence[Mapping[str, object]],
    executions: Sequence[Mapping[str, object]],
    permitted_boards: Collection[str] | None,
) -> dict[str, float]:
    """Long-Only Characteristic-Matched Benchmark (DGTW) daily returns.

    Forms nested conditional equal-weight cells (``size x book-to-price x 20d turnover``)
    across ``permitted_boards`` using strictly prior-day PIT characteristics, and
    matches each day's effective long-only book holdings at pre-return reference
    weights over previous-close equity (cash earning ``0.0``)."""

    if permitted_boards is None or not curve:
        return {}
    if not any(isinstance(row.get("positions"), Mapping) for row in curve):
        return {}
    symbol_col = _symbol_column(replay_daily)
    required = {symbol_col, "trade_date", "circ_mv", "pb", "turnover_rate"}
    if not required.issubset(replay_daily.columns) or _daily_return_series(replay_daily) is None:
        return {}

    first = min(date_text(val) for val in replay_daily["trade_date"].unique())
    frame = replay_daily
    if warmup is not None and not warmup.empty:
        frame = pd.concat([warmup, replay_daily], ignore_index=True)
    codes = frame[symbol_col].astype(str).str.strip()
    boards = codes.map({code: board_of(code) for code in codes.unique()})
    frame = frame[boards.isin(set(permitted_boards)).to_numpy()].copy()
    if frame.empty:
        return {}

    returns_arr = _daily_return_series(frame)
    if returns_arr is None:
        return {}
    raw_dates = frame["trade_date"]
    d_map = {val: date_text(val) for val in raw_dates.unique()}
    norm_dates = raw_dates.map(d_map)
    norm_syms = frame[symbol_col].astype(str).str.strip()

    d_codes, d_uniques = pd.factorize(norm_dates, sort=True)
    s_codes, s_uniques = pd.factorize(norm_syms, sort=True)
    t_len, n_len = len(d_uniques), len(s_uniques)
    if t_len == 0 or n_len == 0:
        return {}

    dates_list = [str(d) for d in d_uniques.tolist()]
    date_to_t = {d: i for i, d in enumerate(dates_list)}
    sym_to_s = {str(s): i for i, s in enumerate(s_uniques.tolist())}

    ret_mat = np.full((t_len, n_len), np.nan, dtype=float)
    ret_mat[d_codes, s_codes] = returns_arr

    close_mat = np.full((t_len, n_len), np.nan, dtype=float)
    if "close" in frame.columns:
        c_raw = pd.to_numeric(frame["close"], errors="coerce").to_numpy(dtype=float)
        close_mat[d_codes, s_codes] = np.where(np.isfinite(c_raw) & (c_raw > 0), c_raw, np.nan)
    ffill_close = pd.DataFrame(close_mat).ffill().to_numpy(dtype=float)

    pre_mat = np.full((t_len, n_len), np.nan, dtype=float)
    if "pre_close" in frame.columns:
        p_raw = pd.to_numeric(frame["pre_close"], errors="coerce").to_numpy(dtype=float)
        pre_mat[d_codes, s_codes] = np.where(np.isfinite(p_raw) & (p_raw > 0), p_raw, np.nan)

    cap_raw = pd.to_numeric(frame["circ_mv"], errors="coerce").to_numpy(dtype=float)
    cap_mat = np.full((t_len, n_len), np.nan, dtype=float)
    cap_mat[d_codes, s_codes] = np.where(np.isfinite(cap_raw) & (cap_raw > 0), cap_raw, np.nan)

    pb_raw = pd.to_numeric(frame["pb"], errors="coerce").to_numpy(dtype=float)
    bm_mat = np.full((t_len, n_len), np.nan, dtype=float)
    bm_mat[d_codes, s_codes] = _monotone_book_to_price(pb_raw)

    turn_raw = pd.to_numeric(frame["turnover_rate"], errors="coerce").to_numpy(dtype=float)
    turn_mat = np.full((t_len, n_len), np.nan, dtype=float)
    turn_mat[d_codes, s_codes] = np.where(np.isfinite(turn_raw) & (turn_raw >= 0), turn_raw, np.nan)
    turn_mean = pd.DataFrame(turn_mat).rolling(_TURNOVER_DAYS, min_periods=1).mean().to_numpy(dtype=float)

    # Strictly prior-day PIT characteristics: forward-fill through trading day t-1, shift by 1.
    ff_cap = pd.DataFrame(cap_mat).ffill().to_numpy(dtype=float)
    ff_bm = pd.DataFrame(bm_mat).ffill().to_numpy(dtype=float)
    ff_turn = pd.DataFrame(turn_mean).ffill().to_numpy(dtype=float)

    prior_cap = np.full((t_len, n_len), np.nan, dtype=float)
    prior_bm = np.full((t_len, n_len), np.nan, dtype=float)
    prior_turn = np.full((t_len, n_len), np.nan, dtype=float)
    if t_len > 1:
        prior_cap[1:] = ff_cap[:-1]
        prior_bm[1:] = ff_bm[:-1]
        prior_turn[1:] = ff_turn[:-1]

    noon = time(12, 0)
    morning_fills: dict[str, list[tuple[str, str, float, float]]] = {}
    for rec in executions:
        if rec.get("status") != "filled":
            continue
        matched_raw = rec.get("matched_at")
        if not matched_raw:
            continue
        try:
            dt = datetime.fromisoformat(str(matched_raw)).astimezone(CN_TZ)
        except ValueError:
            continue
        if dt.timetz().replace(tzinfo=None) < noon:
            day_key = dt.strftime("%Y%m%d")
            morning_fills.setdefault(day_key, []).append(
                (
                    str(rec["symbol"]).strip(),
                    str(rec["action"]),
                    float(rec["quantity"]),
                    float(rec["price"]),
                )
            )

    def ref_price(t_idx: int, s_idx: int) -> float:
        px = pre_mat[t_idx, s_idx]
        if math.isfinite(px) and px > 0:
            return float(px)
        if t_idx > 0:
            prev_c = ffill_close[t_idx - 1, s_idx]
            if math.isfinite(prev_c) and prev_c > 0:
                return float(prev_c)
        cur_c = ffill_close[t_idx, s_idx]
        return float(cur_c) if math.isfinite(cur_c) and cur_c > 0 else 0.0

    result: dict[str, float] = {}
    for k, row in enumerate(curve):
        raw_day = row.get("trade_date")
        if raw_day is None:
            continue
        day = date_text(raw_day)
        if day < first:
            continue
        t = date_to_t.get(day)
        if t is None:
            continue
        valid_chars = (
            np.isfinite(prior_cap[t]) & np.isfinite(prior_bm[t]) & np.isfinite(prior_turn[t])
        )
        valid_ret = np.isfinite(ret_mat[t])
        valid = np.flatnonzero(valid_chars & valid_ret)
        if len(valid) == 0:
            continue

        prev_eq = (
            float(curve[0].get("initial_equity") or 0.0)
            if k == 0
            else float(curve[k - 1].get("equity") or 0.0)
        )
        if not math.isfinite(prev_eq) or prev_eq <= 0:
            continue

        # Partition all characteristic-valid stocks into nested g x g x g conditional cells;
        # compute each cell's equal-weight return over members with a finite return on day t.
        char_members = np.flatnonzero(valid_chars)
        g = 3 if len(valid) >= 27 else (2 if len(valid) >= 8 else 1)
        universe_mean = float(np.mean(ret_mat[t, valid]))
        sym_bench_ret = np.full(n_len, universe_mean, dtype=float)
        if g == 1:
            sym_bench_ret[char_members] = universe_mean
        else:
            by_cap = char_members[np.argsort(prior_cap[t, char_members], kind="stable")]
            for cap_slice in np.array_split(by_cap, g):
                if len(cap_slice) == 0:
                    continue
                by_bm = cap_slice[np.argsort(prior_bm[t, cap_slice], kind="stable")]
                for bm_slice in np.array_split(by_bm, g):
                    if len(bm_slice) == 0:
                        continue
                    by_turn = bm_slice[np.argsort(prior_turn[t, bm_slice], kind="stable")]
                    for cell in np.array_split(by_turn, g):
                        if len(cell) == 0:
                            continue
                        cell_rets = ret_mat[t, cell]
                        finite_cell = cell_rets[np.isfinite(cell_rets)]
                        c_mean = float(np.mean(finite_cell)) if len(finite_cell) else universe_mean
                        sym_bench_ret[cell] = c_mean

        pos_values: dict[int, float] = {}
        if not executions:
            raw_pos = row.get("positions")
            if isinstance(raw_pos, Mapping):
                for code, raw_q in raw_pos.items():
                    s_idx = sym_to_s.get(str(code).strip())
                    if s_idx is None:
                        continue
                    try:
                        qty = float(raw_q)
                    except (TypeError, ValueError):
                        continue
                    if math.isfinite(qty) and qty > 0:
                        px = ref_price(t, s_idx)
                        if px > 0:
                            pos_values[s_idx] = pos_values.get(s_idx, 0.0) + qty * px
        else:
            prev_pos = {} if k == 0 else (curve[k - 1].get("positions") or {})
            held_qty: dict[str, float] = {}
            if isinstance(prev_pos, Mapping):
                for code, raw_q in prev_pos.items():
                    try:
                        qty = float(raw_q)
                    except (TypeError, ValueError):
                        continue
                    if math.isfinite(qty) and qty > 0:
                        held_qty[str(code).strip()] = qty
            buy_notional: dict[str, float] = {}
            for code, action, qty, px in morning_fills.get(day, ()):
                if action == "sell":
                    held_qty[code] = max(0.0, held_qty.get(code, 0.0) - qty)
                elif action == "buy" and qty > 0 and px > 0:
                    buy_notional[code] = buy_notional.get(code, 0.0) + qty * px
            for code, qty in held_qty.items():
                if qty <= 0:
                    continue
                s_idx = sym_to_s.get(code)
                if s_idx is not None:
                    px = ref_price(t, s_idx)
                    if px > 0:
                        pos_values[s_idx] = pos_values.get(s_idx, 0.0) + qty * px
            for code, notional in buy_notional.items():
                s_idx = sym_to_s.get(code)
                if s_idx is not None and notional > 0:
                    pos_values[s_idx] = pos_values.get(s_idx, 0.0) + notional

        if not pos_values:
            result[day] = 0.0
            continue
        total_val = sum(pos_values.values())
        denom = max(prev_eq, total_val)
        result[day] = float(
            sum((val / denom) * sym_bench_ret[s_idx] for s_idx, val in pos_values.items())
        )
    return result


def _industry_vintages(
    universes: Sequence[tuple[str, Path]],
) -> list[tuple[str, dict[str, str]]]:
    """Each slot's first day with the SW L1 membership of its universe vintage, in day order."""

    vintages: list[tuple[str, dict[str, str]]] = []
    for day, path in universes:
        path = Path(path)
        industry: dict[str, str] = {}
        if path.is_file() and {"ts_code", "l1_name"}.issubset(pq.read_schema(path).names):
            frame = pd.read_parquet(path, columns=["ts_code", "l1_name"])
            industry = {
                str(code): str(name)
                for code, name in zip(frame["ts_code"], frame["l1_name"])
                if isinstance(name, str) and name
            }
        vintages.append((date_text(day), industry))
    return sorted(vintages, key=lambda item: item[0])


def _symbol_column(frame: pd.DataFrame) -> str:
    return "ts_code" if "ts_code" in frame.columns else "symbol"


def _prior_day_spread(
    replay_daily: pd.DataFrame,
    column: str,
    key: Callable[[pd.Series], pd.Series],
) -> dict[str, float]:
    """Daily high-minus-low spread of the names in ``replay_daily``, sorted
    on ``key`` of the PREVIOUS trading day's ``column``.

    Frozen replay data only, like every other input here: the cross-section is
    the replay's ``daily`` frame (:func:`_factor_legs`), so a leg cannot
    disagree with what the strategy actually traded against. ``daily``'s
    ``pct_chg`` is already a decimal fraction (the unit registry applies the
    percent->decimal factor at snapshot load), matching the strategy and
    benchmark return scale, so the spread is used as-is. The high and low
    legs are the top and bottom ``_FACTOR_QUANTILE`` of the day's sort,
    equal-weighted; a day with fewer than ``_FACTOR_MIN_NAMES`` sorted names
    has no reading.

    A name joins a leg by the value it had at the previous trading day's
    close. The same day's float cap is the end-of-day cap and already embeds
    the day's return, so sorting on it moves the day's winners into the big
    leg and its losers into the small leg and biases the spread negative
    whatever the true size premium (2022 replay: -17% sorted on the same day,
    +8% on the prior day); the same holds for a price-scaled ratio such as
    pb. A name's first row in the frame -- the frame's first day, or an IPO's
    listing day -- has no prior value and sits out that day, and so does one
    whose ``key`` is NaN.
    """

    symbol = _symbol_column(replay_daily)
    required = {symbol, "trade_date", column, "pct_chg"}
    if not required.issubset(replay_daily.columns):
        return {}
    frame = replay_daily[[symbol, "trade_date", column, "pct_chg"]].copy()
    frame[column] = pd.to_numeric(frame[column], errors="coerce")
    frame["pct_chg"] = pd.to_numeric(frame["pct_chg"], errors="coerce")
    frame = frame.sort_values([symbol, "trade_date"], kind="stable")
    frame["prior"] = key(frame.groupby(symbol, sort=False)[column].shift(1))
    frame = frame.dropna(subset=["prior", "pct_chg"])
    result: dict[str, float] = {}
    for date, group in frame.groupby("trade_date"):
        if len(group) < _FACTOR_MIN_NAMES:
            continue
        high = group.loc[
            group["prior"] >= group["prior"].quantile(1.0 - _FACTOR_QUANTILE), "pct_chg"
        ]
        low = group.loc[group["prior"] <= group["prior"].quantile(_FACTOR_QUANTILE), "pct_chg"]
        if high.empty or low.empty:
            continue
        value = float(high.mean() - low.mean())
        if math.isfinite(value):
            result[date_text(date)] = value
    return result


def _size_factor(replay_daily: pd.DataFrame) -> dict[str, float]:
    """Daily small-minus-big float-cap spread (:func:`_prior_day_spread`)."""

    return {
        date: -value
        for date, value in _prior_day_spread(replay_daily, "circ_mv", lambda cap: cap).items()
    }


def _value_factor(replay_daily: pd.DataFrame) -> dict[str, float]:
    """Daily high-minus-low book-to-price spread (:func:`_prior_day_spread`):
    book-to-price is 1 / pb, and a name whose previous pb is not positive has
    no book-to-price that day."""

    return _prior_day_spread(replay_daily, "pb", lambda pb: (1.0 / pb).where(pb > 0))


def _turnover_factor(replay_daily: pd.DataFrame) -> dict[str, float]:
    """Daily low-minus-high turnover spread (:func:`_prior_day_spread`) on
    each name's mean daily turnover rate over the frame's last
    ``_TURNOVER_DAYS`` trading days, a mean read only where at least
    ``_TURNOVER_MIN_DAYS`` of those days carry the name's rate.

    The window counts the frame's trading days, not the name's rows, so a
    name back from a long suspension waits for its rows like a new listing,
    whose first days' turnover says nothing about the name. A day's mean
    includes the day's own rate, so the spread sorts each name on its mean
    through the previous trading day, as the other legs sort on the previous
    day's value.
    """

    symbol = _symbol_column(replay_daily)
    if not {symbol, "trade_date", "turnover_rate", "pct_chg"}.issubset(replay_daily.columns):
        return {}
    day, days = pd.factorize(replay_daily["trade_date"], sort=True)
    name, names = pd.factorize(replay_daily[symbol])
    rates = np.full((len(days), len(names)), np.nan)
    rates[day, name] = pd.to_numeric(replay_daily["turnover_rate"], errors="coerce").to_numpy(dtype=float)
    means = pd.DataFrame(rates).rolling(_TURNOVER_DAYS, min_periods=_TURNOVER_MIN_DAYS).mean().to_numpy()
    frame = replay_daily.assign(turnover_mean=means[day, name])
    return {
        date: -value
        for date, value in _prior_day_spread(frame, "turnover_mean", lambda mean: mean).items()
    }


def warmup_bars(bars: pd.DataFrame) -> pd.DataFrame:
    """The rows of ``bars`` on its last ``_TURNOVER_DAYS`` trading days: all
    that the factor legs read of the days before a replay's first day, the
    longest window a leg sorts on (:func:`replay_style_analysis` ``warmup``)."""

    dates = bars["trade_date"].map({value: date_text(value) for value in bars["trade_date"].unique()})
    return bars[dates.isin(sorted(set(dates))[-_TURNOVER_DAYS:])]


def _factor_legs(
    replay_daily: pd.DataFrame,
    warmup: pd.DataFrame | None,
    permitted_boards: Collection[str] | None,
) -> dict[str, dict[str, float]]:
    """The size, value and turnover legs of the replay's days, by their
    :data:`FACTOR_SERIES` series name.

    Formed on the names of the boards the account may buy on
    (``BrokerProfile.permitted_boards``, a name's board told by
    ``broker_core.board_of``), the pool the random baseline draws from: a
    Beijing-exchange micro-cap the account cannot buy would otherwise sit in
    the small-cap and turnover tails. A profile that pins no boards is
    refused, as the random baseline refuses it, never read on every board.

    ``warmup`` is the bars of the trading days just before the replay's first
    day (:func:`warmup_bars`), or None where the source holds none -- a
    replay opening on the first slot the view cache holds, whose size and
    value legs then begin on its second day and turnover leg once
    ``_TURNOVER_MIN_DAYS`` of its own days stand behind the mean. It is read
    only to sort: every leg value is a day of ``replay_daily``.
    """

    if permitted_boards is None:
        raise ValueError(
            "the factor legs are formed on the boards the account may buy on, and its "
            "Broker profile pins none (BrokerProfile.permitted_boards)"
        )
    first = min(date_text(value) for value in replay_daily["trade_date"].unique())
    frame = replay_daily
    if warmup is not None and not warmup.empty:
        late = max(date_text(value) for value in warmup["trade_date"].unique())
        if late >= first:
            raise ValueError(f"the legs' warm-up holds {late}, not before the replay's first day {first}")
        frame = pd.concat([warmup, replay_daily], ignore_index=True)
    symbol = _symbol_column(frame)
    if symbol in frame.columns:
        codes = frame[symbol].astype(str)
        boards = codes.map({code: board_of(code) for code in codes.unique()})
        frame = frame[boards.isin(set(permitted_boards)).to_numpy()]
    return {
        series: {date: value for date, value in leg(frame).items() if date >= first}
        for series, leg in (
            ("size_factor_daily", _size_factor),
            ("value_factor_daily", _value_factor),
            ("turnover_factor_daily", _turnover_factor),
        )
    }


def factor_ols(y: np.ndarray, legs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """OLS of the daily series ``y`` on an intercept and the ``legs`` columns
    (:data:`FACTOR_SERIES`, or the legs a stored series carries): the
    coefficients ``[intercept, *betas]`` and the residuals. ``ValueError``
    when a leg is constant or collinear with the others over the days.

    The one fit every factor reading runs: the sidecar's own
    ``factor_regression`` block and every verdict statistic
    (``pipelines/verdict.py``).
    """

    design = np.column_stack([np.ones(len(y)), legs])
    coefficients, _residual, rank, _singular = np.linalg.lstsq(design, y, rcond=None)
    if rank < design.shape[1]:
        raise ValueError("a leg of the regression is constant or collinear with the others over the span")
    return coefficients, y - design @ coefficients


def _factor_regression(
    strategy: list[tuple[str, float]],
    legs: Mapping[str, Mapping[str, float]],
) -> dict[str, object]:
    """The strategy's loadings on the factor legs, ``legs`` holding each
    leg's daily values by its :data:`FACTOR_SERIES` series name.

    OLS (:func:`factor_ols`) over the days that carry every leg; a collinear
    set is reported as a reason instead of raising: attribution is advisory
    and must never fail a backtest. It reports one loading per leg, the
    residual standard deviation annualised (what a tracking mandate caps, on
    n minus the fitted coefficients degrees of freedom) and R².
    """

    series = [legs[name] for _beta, name in FACTOR_SERIES]
    rows = [
        (daily, *(leg[date] for leg in series))
        for date, daily in strategy
        if all(date in leg for leg in series)
    ]
    days = len(rows)
    result: dict[str, object] = {
        "available": False,
        "reason": "factors_unavailable" if not days else "insufficient_overlapping_days",
        "n_days": days,
        "tracking_error": None,
        **dict.fromkeys(name for name, _series in FACTOR_SERIES),
        "r2": None,
    }
    if days < MIN_REGRESSION_DAYS:
        return result
    table = np.asarray(rows, dtype=float)
    try:
        coefficients, residual = factor_ols(table[:, 0], table[:, 1:])
    except ValueError:
        result["reason"] = "factors_collinear"
        return result
    squares = float(residual @ residual)
    total = float(((table[:, 0] - table[:, 0].mean()) ** 2).sum())
    result.update(
        available=True,
        reason=None,
        tracking_error=round(
            math.sqrt(squares / (days - len(coefficients)) * TRADING_DAYS_PER_YEAR), 4
        ),
        **{
            name: round(float(beta), 3)
            for (name, _series), beta in zip(FACTOR_SERIES, coefficients[1:], strict=True)
        },
        r2=round(1.0 - squares / total, 3) if total > 0 else None,
    )
    return result


def _positions_from_curve(
    curve: Sequence[Mapping[str, object]],
) -> dict[str, list[tuple[str, float]]]:
    result: dict[str, list[tuple[str, float]]] = {}
    for row in curve:
        date = row.get("trade_date")
        positions = row.get("positions")
        if date is None or not isinstance(positions, Mapping):
            continue
        holdings: list[tuple[str, float]] = []
        for code, raw in positions.items():
            try:
                quantity = float(raw)
            except (TypeError, ValueError):
                continue
            if math.isfinite(quantity) and quantity > 0:
                holdings.append((str(code), quantity))
        result[date_text(date)] = holdings
    return result


def _rank_cross_section(frame: pd.DataFrame, symbol_column: str) -> dict[str, tuple[float, float, float, float]]:
    closes = pd.to_numeric(frame["close"], errors="coerce").to_numpy(dtype=float)
    codes = frame[symbol_column].astype(str).to_numpy()
    ranks = {
        column: pd.to_numeric(frame[column].rank(pct=True), errors="coerce")
        .fillna(0.5)
        .replace([np.inf, -np.inf], 0.5)
        .to_numpy(dtype=float)
        for column in _STYLE_COLUMNS
    }
    return {
        code: (float(close), float(size), float(pb), float(turnover))
        for code, close, size, pb, turnover in zip(
            codes,
            closes,
            ranks["circ_mv"],
            ranks["pb"],
            ranks["turnover_rate"],
        )
        if math.isfinite(float(close)) and float(close) > 0
    }


def _empty_style(reason: str) -> dict[str, object]:
    return {
        "available": False,
        "reason": reason,
        "days": 0,
        "tilts": None,
        "industries": [],
        "top_industry_weight": None,
        "avg_names": None,
        "avg_long_gross": None,
    }


def _style_exposures(
    replay_daily: pd.DataFrame,
    curve: Sequence[Mapping[str, object]],
    industry_vintages: Sequence[tuple[str, Mapping[str, str]]],
) -> dict[str, object]:
    symbol_column = _symbol_column(replay_daily)
    required = {symbol_column, "trade_date", "close", *_STYLE_COLUMNS}
    if not required.issubset(replay_daily.columns):
        return _empty_style("style_columns_unavailable")
    positions = _positions_from_curve(curve)
    if not any(positions.values()):
        return _empty_style("no_holdings")
    wanted = set(positions)
    basics = {
        date_text(date): _rank_cross_section(group, symbol_column)
        for date, group in replay_daily.groupby("trade_date")
        if date_text(date) in wanted
    }
    tilt_sums = {"size": 0.0, "pb": 0.0, "turnover": 0.0}
    industry_sums: dict[str, float] = {}
    days = 0
    names = 0.0
    long_gross = 0.0
    for date, holdings in sorted(positions.items()):
        # The vintage of the slot this day belongs to: the last one started by it.
        industry_by_code = next(
            (industry for day, industry in reversed(industry_vintages) if day <= date), {}
        )
        valued: list[tuple[str, float, float, float, float]] = []
        for code, quantity in holdings:
            item = basics.get(date, {}).get(code)
            if item is None:
                continue
            close, size_rank, pb_rank, turnover_rank = item
            valued.append((code, quantity * close, size_rank, pb_rank, turnover_rank))
        gross = sum(value for _, value, *_ in valued)
        if gross <= 0:
            continue
        days += 1
        names += len(valued)
        long_gross += gross
        for code, value, size_rank, pb_rank, turnover_rank in valued:
            weight = value / gross
            tilt_sums["size"] += weight * (size_rank - 0.5) * 2
            tilt_sums["pb"] += weight * (pb_rank - 0.5) * 2
            tilt_sums["turnover"] += weight * (turnover_rank - 0.5) * 2
            industry = industry_by_code.get(code) or "未分类"
            industry_sums[industry] = industry_sums.get(industry, 0.0) + weight
    if not days:
        return _empty_style("no_valued_holdings")
    return {
        "available": True,
        "reason": None,
        "days": days,
        "tilts": {key: round(total / days, 3) for key, total in tilt_sums.items()},
        # The largest single SW L1 industry's share of the book, averaged over
        # decision days. The random baseline draws its names without regard
        # to industry, so a single-sector book's sector move scores as
        # selection; the only registered artifact that cleared every gate was
        # 82.5 % banks. ``industries`` stays host-side, so this one scalar is
        # what the compact block carries to the Agent.
        "top_industry_weight": round(max(industry_sums.values()) / days, 3),
        "industries": sorted(
            (
                {"name": name, "weight": round(total / days, 3)}
                for name, total in industry_sums.items()
            ),
            key=lambda item: -abs(float(item["weight"])),
        )[:8],
        "avg_names": round(names / days, 1),
        "avg_long_gross": round(long_gross / days, 2),
    }


def replay_style_analysis(
    replay: ReplayResult,
    replay_daily: pd.DataFrame,
    *,
    replay_dir: Path | Sequence[Path] | None,
    universes: Sequence[tuple[str, Path]],
    mode: str,
    baselines: Mapping[str, object] | None = None,
    benchmark_index: str,
    permitted_boards: Collection[str] | None,
    warmup: pd.DataFrame | None = None,
    constituent_slots: Sequence[Path] | None = None,
) -> dict[str, object]:
    """Compute one result sidecar from the just-finished daily replay.

    ``replay_dir`` is the replay's slot, or the slots of a span in order.
    ``universes`` pairs each slot's first day with the as-of universe file the
    strategy's view published while that slot ran; a day's holdings are
    classified under the industry membership of the vintage in force that day.
    ``benchmark_index`` is the experiment's benchmark: the sidecar records it beside
    the series it was measured on, so a stored result can never be read without
    knowing what it was graded against.
    ``baselines`` is the replay's random-baseline block
    (``null_control.run_null_control(..., baselines=True)``): its two daily series
    are stored beside the strategy's, and the active series (strategy minus
    composite), the series the verdict grades, is read as it is. A truncated
    smoke replay passes none.
    ``permitted_boards`` is the boards the account may buy on and ``warmup``
    the bars before the replay's first day: the factor legs are formed on the
    one and sort on the other (:func:`_factor_legs`), and nothing else here
    reads ``warmup``.
    """

    label = benchmark_index_label(benchmark_index)
    # The caliber of the factor regression below.
    method = regression_method(benchmark_index)
    strategy = daily_returns_from_curve(replay.equity_curve)
    benchmark = slot_benchmark(replay_dir, benchmark_index=benchmark_index)
    legs = {"benchmark_daily": benchmark, **_factor_legs(replay_daily, warmup, permitted_boards)}
    factors = {"method": method, **_factor_regression(strategy, legs)}
    covered = [benchmark[date] for date, _value in strategy if date in benchmark]
    baseline_blocks: dict[str, object] = {}
    baseline_compact: dict[str, object] = {}
    if baselines is not None:
        graded = active_analysis(
            {"strategy_daily": strategy, "baseline_daily": baselines.get("baseline_daily")}
        )
        active = [value for _date, value in series_pairs(graded["strategy_daily"])] if graded else []
        plain = plain_statistics(active)

        def rounded(key: str) -> float | None:
            value = plain[key]
            return None if value is None else round(float(value), 4)

        baseline_blocks = {
            "baseline": {
                key: value
                for key, value in baselines.items()
                if key not in ("baseline_daily", "baseline_draw_sd")
            },
            "baseline_daily": baselines.get("baseline_daily"),
            "baseline_draw_sd": baselines.get("baseline_draw_sd"),
        }
        baseline_compact = {
            # The graded series: the strategy's daily return minus the
            # random-baseline composite of its own book, read as it is; the
            # validation record's significance test regresses it on the factor
            # legs. Its drawdown is reported beside it and judged by neither
            # the final registration
            # (which holds the equity drawdown to max_drawdown) nor the
            # verdict: the Agent reads the series it is graded on.
            "active_excess": rounded("plain_excess"),
            "active_tracking_error": rounded("tracking_error"),
            "active_information_ratio": rounded("information_ratio"),
            "active_max_drawdown": compounded_drawdown(active) if graded else None,
            "baseline_draws": baselines.get("k"),
        }
    style = _style_exposures(
        replay_daily, replay.equity_curve, _industry_vintages(universes)
    )
    total_return = total_return_from_curve(replay.equity_curve)
    benchmark_return = round(compounded_return(covered), 6) if covered else None
    excess_return = (
        round(total_return - benchmark_return, 6) if benchmark_return is not None else None
    )
    strategy_dates = [date for date, _value in strategy]
    if constituent_slots is not None:
        weight_slots: list[Path] = [Path(slot) for slot in constituent_slots]
    elif replay_dir is None:
        weight_slots = []
    elif isinstance(replay_dir, (str, Path)):
        weight_slots = [Path(replay_dir)]
    else:
        weight_slots = [Path(slot) for slot in replay_dir]
    constituent_weights = (
        slot_constituent_weights(weight_slots, benchmark_index=benchmark_index)
        if weight_slots
        else None
    )
    board_bench = _board_benchmark_daily(
        replay_daily, strategy_dates, benchmark, constituent_weights, permitted_boards
    )
    dgtw_bench = _dgtw_benchmark_daily(
        replay_daily, warmup, replay.equity_curve, replay.executions, permitted_boards
    )
    extra_series: dict[str, object] = {}
    extra_compact: dict[str, object] = {}
    if board_bench:
        board_pairs = [[date, board_bench[date]] for date in strategy_dates if date in board_bench]
        if board_pairs:
            board_ret = round(compounded_return(val for _d, val in board_pairs), 6)
            extra_series["board_benchmark_daily"] = board_pairs
            extra_compact["board_benchmark_return"] = board_ret
            extra_compact["board_benchmark_excess"] = round(total_return - board_ret, 6)
    if dgtw_bench:
        dgtw_pairs = [[date, dgtw_bench[date]] for date in strategy_dates if date in dgtw_bench]
        dgtw_diffs = [val - dgtw_bench[date] for date, val in strategy if date in dgtw_bench]
        if len(dgtw_diffs) >= 2:
            dgtw_stats = plain_statistics(dgtw_diffs)
            extra_series["dgtw_benchmark_daily"] = dgtw_pairs
            extra_compact["dgtw_excess_annualized"] = (
                None
                if dgtw_stats["plain_excess"] is None
                else round(float(dgtw_stats["plain_excess"]), 4)
            )
            extra_compact["dgtw_ir"] = (
                None
                if dgtw_stats["information_ratio"] is None
                else round(float(dgtw_stats["information_ratio"]), 4)
            )
    tilts = style.get("tilts")
    return {
        "schema_version": STYLE_SCHEMA_VERSION,
        "mode": mode,
        "benchmark": {"ts_code": benchmark_index, "label": label},
        "factor_regression": factors,
        "style": style,
        "strategy_daily": [[date, value] for date, value in strategy],
        **{
            series: [[date, legs[series][date]] for date, _value in strategy if date in legs[series]]
            for _name, series in FACTOR_SERIES
        },
        **extra_series,
        **baseline_blocks,
        "compact": {
            "benchmark_return": benchmark_return,
            "excess_return": excess_return,
            **extra_compact,
            # The two figures a tracking mandate limits, the residual standard
            # deviation of the strategy's own factor regression and its
            # loading on the benchmark, beside its other loadings.
            # ``size_tilt`` says which rung of the cap ladder the book stands
            # on; ``size_beta`` is the book's loading on the size factor.
            # Across measured books the two move in opposite
            # directions, so a budget written on the tilt cannot reach the
            # loading that produces a size-driven drawdown.
            "tracking_error": factors.get("tracking_error"),
            **{name: factors.get(name) for name, _series in FACTOR_SERIES},
            **baseline_compact,
            "size_tilt": tilts.get("size") if isinstance(tilts, Mapping) else None,
            "top_industry_weight": style.get("top_industry_weight"),
        },
        "created_at": utc_now("auto"),
    }


def benchmark_summary_block(analysis: Mapping[str, object]) -> dict[str, object] | None:
    """The compact benchmark projection an evaluation summary carries.

    The sidecar is the single computation point; this is the same numbers in the
    shape the ledger and the Agent-visible metric projection read
    (``label`` + ``benchmark_return`` at minimum), and the index is the one the
    sidecar itself recorded rather than a restated default. Returns None when
    the slot had no usable benchmark, so a missing block stays a truthful "not
    measured" instead of a fabricated zero — the sidecar beside the result still
    names the benchmark the replay ran against.
    """

    compact = analysis.get("compact")
    benchmark = analysis.get("benchmark")
    if not isinstance(compact, Mapping) or not isinstance(benchmark, Mapping):
        return None
    benchmark_return = compact.get("benchmark_return")
    if not isinstance(benchmark_return, (int, float)) or isinstance(benchmark_return, bool):
        return None
    return {
        "ts_code": benchmark.get("ts_code"),
        "label": benchmark.get("label"),
        **compact,
    }


def write_style_rollup(result_dir: Path, payload: Mapping[str, object]) -> Path:
    """Write the one canonical style sidecar for an evaluation result."""

    if payload.get("schema_version") != STYLE_SCHEMA_VERSION:
        raise ValueError("unsupported style analysis schema")
    target = Path(result_dir) / STYLE_ARTIFACT_NAME
    write_json_atomic(target, dict(payload))
    return target


__all__ = [
    "FACTOR_SERIES",
    "MIN_REGRESSION_DAYS",
    "READABLE_STYLE_SCHEMA_VERSIONS",
    "STYLE_ARTIFACT_NAME",
    "STYLE_SCHEMA_VERSION",
    "VERSION_3_FACTOR_SERIES",
    "benchmark_summary_block",
    "factor_ols",
    "regression_method",
    "replay_style_analysis",
    "slot_benchmark",
    "slot_constituent_weights",
    "slot_membership",
    "stored_factor_series",
    "warmup_bars",
    "write_style_rollup",
]
