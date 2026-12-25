"""Random-portfolio null control for one replay result, and its random baseline.

The question: is a window's excess return due to WHICH names the strategy
picked, or only to its timing, sizing and exposure? The null keeps the trade
skeleton — the same entry and exit instants, the same money per round trip —
and replaces every name with a random one the same money could have bought on
the same side of the benchmark's membership, then replays the script under
the same Broker rules. If the observed excess sits inside the null
distribution, the name selection carried no information the timing did not
already carry.

A draw is matched to the candidate's capital. It replays the candidate's
round trips in the candidate's own CNY, in an account that is never short of
cash (``UNCONSTRAINED_CASH``), and its daily return is its day's PnL over the
candidate's equity at the previous close (the opening capital on the first
day), the same quotient the candidate's own daily return is of its own PnL.
So however far the candidate's equity moves from where it opened, no draw
drops a round trip for want of cash, and each holds its trips at the
candidate's exposure and costs. Board permission and affordability stay the candidate's: a replacement comes
only from the boards the profile pins and only where one lot fits the trip's
own money, and a single-name cap stays the candidate's CNY cap
(``_draw_profile``). So do the delisting rules of a profile that has them: a
delisting settlement ends the candidate's round trip like a sale, a drawn name
is settled at its own delisting, and no name in its consolidation period on
the entry day is drawn. Every figure derived from the draws -- the composite,
its cross-draw spread, each draw's whole-window and step excess -- is read
off that one series (``_capital_returns``).

The draws' equal-weight mean daily return is the random-baseline composite:
what the account earns in the candidate's own shape — its review calendar, its
seats, its money per seat, its costs — with no skill in the names. The verdict
grades a strategy on its daily return minus that composite
(``pipelines/verdict.py``); the percentile beside it stays descriptive.

Everything here is host-side and pure: the caller supplies the result, the
replay slot's daily frame, the benchmark series, the benchmark membership, the
delisting table and the Broker profile; no sandbox, no I/O, no raw data lake. Every draw replays
through a Broker of its own after the graded replay has finished, so nothing
here can reach the result it measures.
"""

from __future__ import annotations

import hashlib
import math
from bisect import bisect_left
from collections.abc import Callable, Collection, Mapping, Sequence
from dataclasses import dataclass, replace
from datetime import datetime

import numpy as np
import pandas as pd

from autotrade.common.time import CN_TZ
from autotrade.environment.broker import (
    _PRICE_LIMIT_TOLERANCE,
    EX_DATE_PRICE_TOLERANCE,
    BrokerProfile,
    DailyBroker,
    ex_date_share_multiplier,
    ex_date_shares,
    session_price,
)
from autotrade.environment.broker_core import (
    ANY_SIZE_MINIMUM,
    LOT_SIZE,
    STAMP_DUTY_CUTOVER,
    board_of,
)
from autotrade.environment.delisting import DelistingTable
from autotrade.environment.strategy import (
    MARKET_CLOSE,
    MARKET_OPEN,
    StrategyContext,
    StrategyOrder,
    StrategySchedule,
)

from .engine import ExecutionPriceProvider, run_daily_replay
from .market import DailyMarketData, _distributions_by_ex_date, date_text
from .stats import ReplayResult, compounded_return

_ENGINE_RUN_DAILY_REPLAY = run_daily_replay

# Draws of one random baseline and of one null control. With twenty,
# re-drawing alone moved a one-year residual IR of a 20-name book by about
# 0.1 (eight seeds: SD 0.115; one reading went from 1.557 to 1.306 against a
# 1.341 threshold, 2026-11-15); a hundred divide that noise by about 2.2.
# The draws run one after another: over 1,701 days twenty took 46-64 s and a
# hundred 259 s, three to four minutes more on a replay that takes hours.
BASELINE_DRAWS = 100
# How a replacement name is drawn: uniformly among the entry day's names that
# one board lot of this round trip's own money can buy and that sit on the
# original's side of the benchmark's membership. Without a membership table the
# side is the original's circulating market-cap decile of that day instead.
# A profile that pins the boards its account may buy on
# (``BrokerProfile.permitted_boards``) keeps the names of every other board out.
# Which name of that pool a draw takes is a function of the seed, the draw's
# index and the round trip's own identity (``_trip_seed``), not of the other
# trips or their count: a book that differs in one round trip meets a random baseline
# that differs in that trip's replacements alone. The pool itself is strictly
# entry-date point-in-time (tradable on ``trip.entry_date`` within
# ``permitted_boards`` and not consolidating), never conditioned on
# ``trip.exit_date``, so walk-forward steps are prefix-invariant.
MATCHED_MEMBERSHIP = "index_membership+affordability"
MATCHED_DECILE = "circ_mv_decile+affordability"
# The cash a draw's account opens with. Orders of the candidate's own size
# never come near it, so no draw is refused for cash (one that is fails the
# whole call); the balance enters no figure, as a draw's return is read off
# its day's PnL. Small enough that the account's equity still resolves a
# tenth of a fen.
UNCONSTRAINED_CASH = 1.0e12
_DECILES = 10
_DIGITS = 6


class NullControlSetupError(RuntimeError):
    """The null control could not be set up, so it drew and measured nothing.

    Raised strictly before the first draw: the result's replay slots could not
    be resolved, the tables they hold could not be read, the benchmark
    membership they mount has no section before a round trip's entry, or the
    Broker profile pins no boards (``_draw_profile``). A caller that
    charges a budget for the host compute a null control spends gives that
    charge back on this error, because none of it was spent.
    """


class RandomBaselineError(RuntimeError):
    """Drawing the random baseline failed after the candidate's own replay finished.

    Always the host's failure, never a measurement of the candidate: the
    random baseline's draws replay host-scripted orders. It is raised without a cause or
    context, because the engine types any failure inside an in-process
    strategy call as the strategy's own (``StrategyRaised``), and a chain to
    that would classify the host's failure as the candidate's.
    """


@dataclass(frozen=True)
class RoundTrip:
    """One FIFO-paired entry and its exit; ``exit_at`` is None when still open.

    Each leg keeps the session and limit price its order named, so a
    replacement meets the market the way the original did.
    """

    symbol: str
    quantity: int
    price: float
    entry_at: datetime
    exit_at: datetime | None
    entry_session: str | None = None
    entry_limit: float | None = None
    exit_session: str | None = None
    exit_limit: float | None = None

    @property
    def notional(self) -> float:
        return self.quantity * self.price

    @property
    def entry_date(self) -> str:
        return self.entry_at.strftime("%Y%m%d")

    @property
    def exit_date(self) -> str | None:
        return None if self.exit_at is None else self.exit_at.strftime("%Y%m%d")


def trade_skeleton(
    executions: Sequence[Mapping[str, object]],
) -> tuple[list[RoundTrip], int]:
    """Filled buys and sells paired FIFO per symbol, splitting partial exits.

    Also returns the sold shares no filled buy accounts for: shares an ex-date
    settlement created (bonus or transfer issues) are not a round trip of their
    own — the null's replacement names receive their own settlements in the
    replay — so they are left unpaired and only counted, never raised on.
    """

    fills = [
        (
            _cn_datetime(record["matched_at"]),
            str(record["symbol"]),
            str(record["action"]),
            int(record["quantity"]),
            float(record["price"]),
            record.get("session"),
            record.get("limit_price"),
        )
        for record in executions
        if record.get("status") == "filled"
    ]
    # Stable: fills that share an instant keep the Broker's own execution order.
    fills.sort(key=lambda fill: fill[0])
    open_lots: dict[str, list[list[object]]] = {}
    trips: list[RoundTrip] = []
    unpaired_sell_shares = 0
    for matched_at, symbol, action, quantity, price, session, limit in fills:
        if action == "buy":
            open_lots.setdefault(symbol, []).append([quantity, price, matched_at, session, limit])
            continue
        lots = open_lots.get(symbol, [])
        remaining = quantity
        while remaining > 0:
            if not lots:
                unpaired_sell_shares += remaining
                break
            lot = lots[0]
            taken = min(remaining, int(lot[0]))
            trips.append(
                RoundTrip(
                    symbol=symbol,
                    quantity=taken,
                    price=float(lot[1]),
                    entry_at=lot[2],  # type: ignore[arg-type]
                    exit_at=matched_at,
                    entry_session=lot[3],  # type: ignore[arg-type]
                    entry_limit=lot[4],  # type: ignore[arg-type]
                    exit_session=session,
                    exit_limit=limit,
                )
            )
            lot[0] = int(lot[0]) - taken
            remaining -= taken
            if lot[0] == 0:
                lots.pop(0)
    for symbol, lots in open_lots.items():
        for quantity, price, entry_at, session, limit in lots:
            trips.append(
                RoundTrip(
                    symbol=symbol,
                    quantity=int(quantity),
                    price=float(price),
                    entry_at=entry_at,  # type: ignore[arg-type]
                    exit_at=None,
                    entry_session=session,  # type: ignore[arg-type]
                    entry_limit=limit,  # type: ignore[arg-type]
                )
            )
    trips.sort(key=lambda trip: (trip.entry_at, trip.symbol))
    return trips, unpaired_sell_shares


def run_null_control(
    result: ReplayResult,
    frame: pd.DataFrame,
    benchmark: Mapping[str, float],
    profile: BrokerProfile,
    schedule: StrategySchedule,
    *,
    k: int = BASELINE_DRAWS,
    seed: int,
    step: tuple[str, str] | None = None,
    corporate_actions: pd.DataFrame | None = None,
    membership: Mapping[str, Collection[str]] | None = None,
    baselines: bool = False,
    execution_price: ExecutionPriceProvider | None = None,
    delistings: DelistingTable | None = None,
) -> dict[str, object]:
    """Replay ``k`` random-name copies of ``result``'s skeleton and rank it.

    ``benchmark`` maps ``YYYYMMDD`` to the benchmark's daily return (see
    ``style.slot_benchmark``); the window's benchmark return is compounded over
    the trading days the replay actually covers, so it is the same constant for
    the observed run and every null run. ``schedule`` contributes the decision
    clock the replayed strategy used — the null's orders are drawn up front, so
    its cadence is not reused. ``step`` is an inclusive ``(start, end)``
    sub-window measured from the equity curves. ``corporate_actions`` is the
    slot's ex-date table, so a null holding is settled through the same
    ex-dates as the observed one; a formal slot always passes it, and None is
    only for synthetic frames in unit tests. ``delistings`` is the release's
    delisting table, which a profile with the delisting rules requires: the
    candidate's delisting settlement is a round trip's exit like any sale, a
    drawn name is settled at its own delisting by its draw's Broker, and a
    name in its consolidation period on a round trip's entry day is no
    candidate, since the account could not buy it.

    ``membership`` maps a cross-section date (``YYYYMMDD``) to the benchmark's
    constituents published on it; a round trip is matched on the latest one
    dated before its entry day, which is the one its decision could read. None
    means the table is not mounted, and the draw falls back to the float-cap
    decile; ``matched`` records which rule applied. A mounted table -- even an
    empty one -- is never replaced by the decile: a round trip with no section
    dated before its entry fails the whole call before the first draw
    (``NullControlSetupError``).

    ``baselines`` adds the draws' daily return series to the block: ``baseline_daily``
    is their equal-weight mean per trading day and ``baseline_draw_sd`` the
    cross-draw standard deviation, each draw's return its day's PnL over the
    result's equity at the previous close. A result that never filled a trade has an
    idle cash account as its zero-skill copy, so its random baseline is zero every day.

    ``execution_price`` is the price source the result's own replay met its
    orders at a minute other than 09:30 and 15:00 with
    (``engine.resolve_execution_price``); every draw meets them through it too.
    """

    if k < 1:
        raise ValueError("k must be a positive integer")
    dates = [str(row["trade_date"]) for row in result.equity_curve]
    use_legacy_replay = (
        run_daily_replay is not _ENGINE_RUN_DAILY_REPLAY
        or _scripted_strategy is not _DEFAULT_SCRIPTED_STRATEGY
        or _orders_from_pools is not _DEFAULT_ORDERS_FROM_POOLS
    )
    market_view: DailyMarketData | _NullMarketView = (
        DailyMarketData(frame, corporate_actions, delistings)
        if use_legacy_replay
        else _NullMarketView(frame, corporate_actions, delistings)
    )
    if tuple(dates) != market_view.trade_dates:
        raise ValueError("result equity curve and replay frame cover different trading days")
    members = None if membership is None else _Membership(membership)
    matched = MATCHED_DECILE if members is None else MATCHED_MEMBERSHIP
    skeleton, unpaired_sell_shares = trade_skeleton(result.executions)
    if not skeleton:
        # Nothing was ever filled: every random-name replay would be the same
        # idle cash account, and the right-inclusive percentile would read 1.0
        # for a result that picked no names at all.
        idle: dict[str, object] = {
            "status": "unavailable",
            "reason": "no_filled_trades",
            "k": 0,
            "seed": seed,
            "matched": matched,
            "excess_percentile": None,
        }
        if baselines:
            idle["baseline_daily"] = [[date, 0.0] for date in dates]
            idle["baseline_draw_sd"] = [[date, 0.0] for date in dates]
        return idle
    draw_profile = _draw_profile(profile, delistings)
    capital = _previous_closes(result.equity_curve)
    universe = _Universe(frame, preindexed=None if isinstance(market_view, DailyMarketData) else market_view)
    pools = [
        _candidate_pool(
            trip,
            universe,
            members,
            profile.permitted_boards,
            delistings.consolidating(trip.entry_date) if profile.delisting_rules else (),
        )
        for trip in skeleton
    ]

    window_benchmark = _benchmark_return(dates, benchmark)
    observed_returns = _capital_returns(result.equity_curve, capital)
    observed = compounded_return(observed_returns) - window_benchmark
    bounds = None if step is None else _step_bounds(step)
    if bounds is not None:
        start, end = bounds
        in_step = np.asarray([start <= date <= end for date in dates])
        if not in_step.any():
            raise ValueError(f"step window {start}..{end} contains no replayed trading day")
        step_benchmark = _benchmark_return(
            [date for date in dates if start <= date <= end], benchmark
        )
        observed_step = compounded_return(observed_returns[in_step]) - step_benchmark

    if use_legacy_replay:
        assert isinstance(market_view, DailyMarketData)
        # Preserve direct monkeypatch hooks used by unit-test spies on run_daily_replay.
        null_schedule = StrategySchedule("year", schedule.inference_time)
        excesses: list[float] = []
        step_excesses: list[float] = []
        rejects: list[int] = []
        dropped: list[int] = []
        series: list[np.ndarray] = []
        for draw in range(k):
            orders, dropped_trips = _orders_from_pools(
                skeleton,
                pools,
                seed,
                draw,
                lambda trip, symbol, quantity: universe.sellable_at_exit(
                    trip, symbol, quantity, market_view.cash_dividends_for_day
                ),
                universe.carried_limit,
            )
            dropped.append(dropped_trips)
            run = run_daily_replay(
                daily=market_view,
                strategy=_scripted_strategy(orders),
                schedule=null_schedule,
                profile=draw_profile,
                execution_price=execution_price,
            )
            refused = [record for record in run.executions if record["status"] != "filled"]
            if any(record["reason"] == "insufficient_cash" for record in refused):
                raise RuntimeError(
                    f"draw {draw} was refused an order for cash in an account opened with "
                    f"{UNCONSTRAINED_CASH:,.0f} CNY"
                )
            returns = _capital_returns(run.equity_curve, capital)
            series.append(returns)
            excesses.append(compounded_return(returns) - window_benchmark)
            rejects.append(len(refused))
            if bounds is not None:
                step_excesses.append(compounded_return(returns[in_step]) - step_benchmark)
        values = np.vstack(series)
    else:
        assert isinstance(market_view, _NullMarketView)
        values, rejects, dropped = _fast_null_draws(
            skeleton=skeleton,
            pools=pools,
            frame=frame,
            market=market_view,
            universe=universe,
            draw_profile=draw_profile,
            capital=capital,
            dates=dates,
            k=k,
            seed=seed,
            execution_price=execution_price,
        )
        excesses = [compounded_return(values[draw]) - window_benchmark for draw in range(k)]
        step_excesses = (
            [compounded_return(values[draw, in_step]) - step_benchmark for draw in range(k)]
            if bounds is not None
            else []
        )

    block: dict[str, object] = {
        "k": k,
        "seed": seed,
        "matched": matched,
        **_distribution(observed, excesses),
        # Orders a draw's Broker refused: a limit lock, a suspension, a name
        # without a bar, never cash.
        "rejects_mean": round(sum(rejects) / k, 3),
        "round_trips": len(skeleton),
        # Round trips no draw could deploy: not one matched name had a board
        # lot this trip's money could buy, so the null ran with less capital
        # than the result it is compared against.
        "dropped_trips_mean": round(sum(dropped) / k, 3),
        # Sold shares no filled buy accounts for: created by the observed
        # run's ex-date settlements, so the skeleton carries only the bought
        # shares and each null name earns its own settlements instead.
        "unpaired_sell_shares": unpaired_sell_shares,
    }
    if bounds is not None:
        block["step"] = {
            "start": start,
            "end": end,
            **_distribution(observed_step, step_excesses),
        }
    if baselines:
        spread = values.std(axis=0, ddof=1) if k > 1 else np.zeros(len(dates))
        block["baseline_daily"] = [
            [date, float(value)] for date, value in zip(dates, values.mean(axis=0), strict=True)
        ]
        block["baseline_draw_sd"] = [
            [date, float(value)] for date, value in zip(dates, spread, strict=True)
        ]
    return block


def _draw_profile(profile: BrokerProfile, delistings: DelistingTable | None = None) -> BrokerProfile:
    """The candidate's Broker profile for a draw: the opening balance alone
    changes, to one that is never short of cash.

    The boards are the ones the candidate's profile pins, so a profile that
    pins none is refused: a draw may buy only where the candidate's own
    account could, never where its balance would qualify. So is a profile
    with the delisting rules given no delisting table: its draws would hold
    what the candidate's account cannot. A single-name cap
    is a weight of the opening balance (``DailyBroker._single_name_cap_reject``),
    so it is rescaled to stay the candidate's CNY cap.
    """

    if profile.permitted_boards is None:
        raise NullControlSetupError(
            "the random baseline draws only on the boards the candidate's account may buy "
            "on, and its Broker profile pins none (BrokerProfile.permitted_boards)"
        )
    if profile.delisting_rules and delistings is None:
        raise NullControlSetupError(
            "the candidate's Broker profile has the delisting rules, and the random baseline "
            "was given no delisting table to draw under them (BrokerProfile.delisting_rules)"
        )
    weight = profile.max_single_name_weight
    return replace(
        profile,
        initial_cash=UNCONSTRAINED_CASH,
        max_single_name_weight=(
            None if weight is None else weight * profile.initial_cash / UNCONSTRAINED_CASH
        ),
    )


def _previous_closes(curve: Sequence[Mapping[str, object]]) -> np.ndarray:
    """The candidate's equity at each day's previous close, its opening
    capital on the first: the capital every draw's daily PnL is read on."""

    equity = [float(row["equity"]) for row in curve]
    capital = np.asarray([float(curve[0]["initial_equity"]), *equity[:-1]])
    if not (np.isfinite(capital).all() and (capital > 0).all()):
        raise ValueError("the result's equity curve is not positive and finite on every day")
    return capital


def _capital_returns(curve: Sequence[Mapping[str, object]], capital: np.ndarray) -> np.ndarray:
    """A replay's daily PnL over ``capital`` (``_previous_closes``): a draw's
    daily return, and the candidate's own when ``curve`` is the candidate's."""

    equity = np.asarray([float(row["equity"]) for row in curve])
    return np.diff(equity, prepend=float(curve[0]["initial_equity"])) / capital


class _Membership:
    """The benchmark's constituent cross-sections, read by entry day."""

    def __init__(self, membership: Mapping[str, Collection[str]]) -> None:
        self._dates = sorted(date_text(date) for date in membership)
        self._members = {
            date_text(date): frozenset(str(code) for code in codes)
            for date, codes in membership.items()
        }

    def before(self, date: str) -> frozenset[str]:
        """The latest cross-section dated before ``date``.

        A cross-section is published after its own close, so the one a
        decision could read is dated strictly before the day it trades on.
        """

        position = bisect_left(self._dates, date)
        if position == 0:
            # Drawing on the float-cap decile instead would grade this span
            # against another random baseline than the experiment's other spans, so nothing is
            # drawn: the pools are built before the first draw.
            raise NullControlSetupError(
                f"no benchmark membership is dated before {date}: the experiment mounts index_weight, "
                + (
                    f"but its first section of the benchmark is {self._dates[0]}"
                    if self._dates
                    else "but no section of the benchmark is in the replayed slots"
                )
                + "; the pinned release does not reach back far enough for this span"
            )
        return self._members[self._dates[position - 1]]


class _NullMarketView:
    """Fast columnar validation and ex-date distribution lookup for vectorized null draws,
    avoiding sorting/copying unused feature columns of ``frame``."""

    REQUIRED = ("trade_date", "open", "close", "pre_close")

    def __init__(
        self,
        daily: pd.DataFrame,
        corporate_actions: pd.DataFrame | None = None,
        delistings: DelistingTable | None = None,
    ) -> None:
        self._distributions = _distributions_by_ex_date(corporate_actions)
        self.delistings = delistings
        symbol_col = (
            "symbol"
            if "symbol" in daily.columns
            else ("ts_code" if "ts_code" in daily.columns else "")
        )
        missing = [column for column in self.REQUIRED if column not in daily.columns]
        if not symbol_col:
            missing.append("symbol")
        if missing:
            raise ValueError(f"daily market data missing columns: {missing}")
        self.symbol_column = symbol_col
        count = len(daily)
        d_codes, d_raw = pd.factorize(daily["trade_date"], use_na_sentinel=False)
        d_norm = np.array([date_text(value) for value in d_raw], dtype=object)
        s_codes, s_raw = pd.factorize(daily[symbol_col], use_na_sentinel=False)
        s_norm = np.array([str(value).strip() for value in s_raw], dtype=object)
        if "" in s_norm.tolist():
            raise ValueError("daily market data contains an empty symbol")
        if count:
            d_uniques, d_inv = np.unique(d_norm, return_inverse=True)
            s_uniques, s_inv = np.unique(s_norm, return_inverse=True)
            date_codes = d_inv[d_codes].astype(np.int32)
            symbol_codes = s_inv[s_codes].astype(np.int32)
            keys = date_codes.astype(np.int64) * max(len(s_uniques), 1) + symbol_codes
            if np.unique(keys).size != count:
                raise ValueError("daily market data has duplicate business keys")
            self.trade_dates: tuple[str, ...] = tuple(str(d) for d in d_uniques.tolist())
            self.symbols: list[str] = [str(s) for s in s_uniques.tolist()]
            self.date_codes = date_codes
            self.symbol_codes = symbol_codes
        else:
            self.trade_dates = ()
            self.symbols = []
            self.date_codes = np.empty(0, dtype=np.int32)
            self.symbol_codes = np.empty(0, dtype=np.int32)

    def cash_dividends_for_day(self, trade_date: str) -> Mapping[str, float]:
        return {
            symbol: event.cash_per_share
            for symbol, event in self.distributions_for_day(trade_date).items()
            if event.cash_per_share
        }

    def distributions_for_day(self, trade_date: str) -> Mapping[str, object]:
        return self._distributions.get(str(trade_date), {})


class _Universe:
    """The replay slot's daily cross-section, by trading day."""

    def __init__(self, frame: pd.DataFrame, *, preindexed: _NullMarketView | None = None) -> None:
        symbol_column = "symbol" if "symbol" in frame.columns else "ts_code"
        missing = [
            name
            for name in (symbol_column, "trade_date", "open", "close", "pre_close")
            if name not in frame.columns
        ]
        if missing:
            raise ValueError(f"replay frame missing columns: {missing}")
        opens = pd.to_numeric(frame["open"], errors="coerce").to_numpy(dtype=np.float64)
        pre_closes = pd.to_numeric(frame["pre_close"], errors="coerce").to_numpy(dtype=np.float64)
        circ_mvs = (
            pd.to_numeric(frame["circ_mv"], errors="coerce").to_numpy(dtype=np.float64)
            if "circ_mv" in frame.columns
            else np.full(len(frame), np.nan, dtype=np.float64)
        )
        self._raw_frame = frame
        self._symbol_column = symbol_column
        self._ref_by_symbol: dict[str, tuple[list[str], list[float]]] | None = None

        if preindexed is not None:
            d_codes = preindexed.date_codes
            d_list = list(preindexed.trade_dates)
            s_codes = preindexed.symbol_codes
            s_list = preindexed.symbols
        else:
            raw_dates = frame["trade_date"]
            d_raw_c, d_raw_u = pd.factorize(raw_dates, use_na_sentinel=False)
            d_norm = np.array([date_text(val) for val in d_raw_u], dtype=object)
            if len(d_norm):
                d_uniques, d_inv = np.unique(d_norm, return_inverse=True)
                d_codes = d_inv[d_raw_c].astype(np.int32)
                d_list = [str(d) for d in d_uniques.tolist()]
            else:
                d_codes = np.empty(0, dtype=np.int32)
                d_list = []
            s_raw_c, s_raw_u = pd.factorize(frame[symbol_column], use_na_sentinel=False)
            s_norm = np.array([str(val).strip() for val in s_raw_u], dtype=object)
            if len(s_norm):
                s_uniques, s_inv = np.unique(s_norm, return_inverse=True)
                s_codes = s_inv[s_raw_c].astype(np.int32)
                s_list = [str(s) for s in s_uniques.tolist()]
            else:
                s_codes = np.empty(0, dtype=np.int32)
                s_list = []

        self._d_codes = d_codes
        self._d_list = d_list
        self._s_codes = s_codes
        self._s_list = s_list
        self._opens = opens
        self._pre_closes = pre_closes
        self._circ_mvs = circ_mvs
        self._resets = _price_resets_coded(
            d_codes, d_list, s_codes, s_list, frame["close"], pre_closes
        )
        # Pre-compute per-symbol board and minimum declaration size once over unique symbols.
        self._sym_boards = np.array([board_of(s) for s in s_list], dtype=object)
        self._sym_any_size = np.array(
            [ANY_SIZE_MINIMUM.get(b, 0) for b in self._sym_boards], dtype=np.int64
        )
        # Group valid-open row positions by date code in O(N) without building DataFrames up front.
        valid_pos = np.flatnonzero(np.isfinite(opens) & (opens > 0))
        if len(valid_pos):
            valid_d = d_codes[valid_pos]
            order = np.argsort(valid_d, kind="stable")
            sorted_pos = valid_pos[order]
            counts = np.bincount(valid_d[order], minlength=len(d_list))
            bounds = np.cumsum(counts)[:-1]
            self._day_row_indices: dict[str, np.ndarray] = {
                d_list[idx]: chunk
                for idx, chunk in enumerate(np.split(sorted_pos, bounds))
                if len(chunk) > 0
            }
        else:
            self._day_row_indices = {}
        self._days: dict[str, pd.DataFrame] = {}
        self._deciles: dict[str, pd.Series] = {}

    def day(self, date: str) -> pd.DataFrame:
        cached = self._days.get(date)
        if cached is not None:
            return cached
        pos = self._day_row_indices.get(date)
        if pos is None:
            raise ValueError(f"replay frame has no tradable bar on {date}")
        sc = self._s_codes[pos]
        s_arr = np.asarray(self._s_list, dtype=object)[sc]
        day_df = pd.DataFrame(
            {
                "trade_date": date,
                "open": self._opens[pos],
                "pre_close": self._pre_closes[pos],
                "circ_mv": self._circ_mvs[pos],
                "listed_on": self._sym_boards[sc],
                "any_size": self._sym_any_size[sc],
            },
            index=pd.Index(s_arr, name="symbol"),
        )
        self._days[date] = day_df
        return day_df

    def deciles(self, date: str) -> pd.Series:
        """Circulating market-cap decile of that day's own cross-section.

        Ranked with ties shared, so equal ``circ_mv`` names always land in the
        same bucket and a degenerate cross-section stays one bucket instead of
        raising.
        """

        cached = self._deciles.get(date)
        if cached is None:
            values = self.day(date)["circ_mv"].dropna()
            ranks = values.rank(method="min", pct=True).to_numpy()
            codes = np.minimum((ranks * _DECILES).astype(int), _DECILES - 1)
            cached = pd.Series(codes, index=values.index, dtype=int)
            self._deciles[date] = cached
        return cached

    def _ensure_ref_by_symbol(self) -> dict[str, tuple[list[str], list[float]]]:
        if self._ref_by_symbol is None:
            frame = self._raw_frame
            closes = pd.to_numeric(frame["close"], errors="coerce").to_numpy(dtype=np.float64)
            opens = self._opens
            pre_closes = self._pre_closes
            s_arr = np.asarray(self._s_list, dtype=object)[self._s_codes]
            d_arr = np.asarray(self._d_list, dtype=object)[self._d_codes]
            ref_frame = pd.DataFrame(
                {
                    "symbol": s_arr,
                    "trade_date": d_arr,
                    "pre_close": pre_closes,
                    "close": np.where(np.isfinite(closes) & (closes > 0), closes, np.nan),
                    "open": np.where(np.isfinite(opens) & (opens > 0), opens, np.nan),
                }
            ).sort_values(["symbol", "trade_date"], kind="stable")
            ref_frame["fallback"] = (
                ref_frame["pre_close"]
                .where(np.isfinite(ref_frame["pre_close"]) & (ref_frame["pre_close"] > 0))
                .fillna(ref_frame.groupby("symbol", sort=False)["close"].ffill())
                .fillna(ref_frame.groupby("symbol", sort=False)["open"].ffill())
            )
            valid_ref = ref_frame.dropna(subset=["fallback"])
            self._ref_by_symbol = {
                str(sym): (grp["trade_date"].tolist(), grp["fallback"].tolist())
                for sym, grp in valid_ref.groupby("symbol", sort=False)
            }
        return self._ref_by_symbol

    def _reference_pre_close(self, symbol: str, date: str, day: pd.DataFrame) -> float:
        if symbol in day.index:
            val = float(day.loc[symbol, "pre_close"])
            if math.isfinite(val) and val > 0:
                return val
            raise ValueError(f"no usable pre_close of {symbol} on {date} to carry a limit price")
        series = self._ensure_ref_by_symbol().get(symbol)
        if series is not None:
            ref_dates, ref_vals = series
            pos = bisect_left(ref_dates, date)
            if pos < len(ref_dates) and ref_dates[pos] == date:
                return float(ref_vals[pos])
            if pos > 0:
                return float(ref_vals[pos - 1])
        raise ValueError(f"no usable pre_close of {symbol} on {date} to carry a limit price")

    def carried_limit(self, limit: float | None, original: str, replacement: str, date: str) -> float | None:
        """``original``'s limit price on ``date`` carried to ``replacement``:
        the same distance from its own previous close, on a whole tick.

        The previous close is what both orders were placed against, so a
        limit a few percent below the market stays a few percent below it.
        """

        if limit is None:
            return None
        day = self.day(date)
        base_orig = self._reference_pre_close(original, date, day)
        base_repl = self._reference_pre_close(replacement, date, day)
        return math.floor(limit / base_orig * base_repl * 100 + 0.5) / 100

    def sellable_at_exit(
        self,
        trip: RoundTrip,
        symbol: str,
        quantity: int,
        cash_dividends: Callable[[str], Mapping[str, float]],
    ) -> int:
        """What a lot of ``quantity`` of ``symbol``, bought at the trip's entry,
        can sell at its exit.

        The null holds a replacement name through that name's own ex-dates, and
        the Broker settles each one on the holding
        (``broker.ex_date_share_multiplier``): a bonus issue or split grows the
        lot, and selling only the bought quantity would strand the new shares
        to the end of the window. Shares an ex-date creates stay locked through
        that day, so an exit on the ex-date itself sells the lot as it was.
        ``cash_dividends`` is the replay's own per-day table.
        """

        exit_date = trip.exit_date
        held = quantity
        for date, last_close, pre_close in self._resets.get(symbol, ()):
            if exit_date is None or not trip.entry_date < date <= exit_date:
                continue
            ratio = ex_date_share_multiplier(
                last_close, pre_close, cash_dividends(date).get(symbol, 0.0)
            )
            if ratio is None:
                continue
            settled = ex_date_shares(held, ratio)
            held = min(held, settled) if date == exit_date else settled
        return held


def _price_resets_coded(
    d_codes: np.ndarray,
    d_list: list[str],
    s_codes: np.ndarray,
    s_list: list[str],
    close: pd.Series,
    pre_close_arr: np.ndarray,
) -> dict[str, list[tuple[str, float, float]]]:
    """Vectorized ex-date ``pre_close`` departure table from pre-factorized date/symbol codes."""

    t_len, n_len = len(d_list), len(s_list)
    if len(d_codes) == 0 or t_len <= 1 or n_len == 0:
        return {}
    c_raw = pd.to_numeric(close, errors="coerce").to_numpy(dtype=np.float64)
    c_vals = np.where(np.isfinite(c_raw) & (c_raw > 0), c_raw, np.nan)
    p_vals = np.where(np.isfinite(pre_close_arr) & (pre_close_arr > 0), pre_close_arr, np.nan)
    c_mat = np.full((t_len, n_len), np.nan, dtype=np.float64)
    p_mat = np.full((t_len, n_len), np.nan, dtype=np.float64)
    c_mat[d_codes, s_codes] = c_vals
    p_mat[d_codes, s_codes] = p_vals
    ff_c = pd.DataFrame(c_mat).ffill().to_numpy(dtype=np.float64)
    prev_c = ff_c[:-1]
    cur_p = p_mat[1:]
    mask = np.isfinite(cur_p) & np.isfinite(prev_c) & (cur_p != prev_c)
    t_idx, s_idx = np.nonzero(mask)
    if len(t_idx) == 0:
        return {}
    out: dict[str, list[tuple[str, float, float]]] = {}
    order = np.argsort(s_idx, kind="stable")
    for pos in order:
        ti = int(t_idx[pos])
        si = int(s_idx[pos])
        out.setdefault(s_list[si], []).append(
            (d_list[ti + 1], float(prev_c[ti, si]), float(cur_p[ti, si]))
        )
    return out


def _price_resets(
    symbols: pd.Series, dates: pd.Series, close: pd.Series, pre_close: pd.Series
) -> dict[str, list[tuple[str, float, float]]]:
    """Every name's days whose ``pre_close`` departs from the close a holding
    carries into them: ``(trade_date, last_close, pre_close)`` in date order."""

    if len(symbols) == 0:
        return {}
    d_codes, d_uniques = pd.factorize(dates, sort=True)
    s_codes, s_uniques = pd.factorize(symbols, sort=False)
    p_arr = pd.to_numeric(pre_close, errors="coerce").to_numpy(dtype=np.float64)
    return _price_resets_coded(
        d_codes.astype(np.int32),
        [str(d) for d in d_uniques.tolist()],
        s_codes.astype(np.int32),
        [str(s) for s in s_uniques.tolist()],
        close,
        p_arr,
    )


def _candidate_pool(
    trip: RoundTrip,
    universe: _Universe,
    members: _Membership | None = None,
    permitted_boards: Collection[str] | None = None,
    unbuyable: Collection[str] = (),
) -> tuple[tuple[str, int], ...]:
    """Replacement names for one round trip, with the shares its money buys.

    Affordability belongs to the pool, not to the draw: a name whose board lot
    this trip's money cannot buy was never a candidate, so drawing it and then
    dropping the trip would run the null with less capital than the result.
    Sized from the entry day's open only: the null learns nothing the original
    position did not already know when it was opened. A name on a board the
    account may not buy on is no candidate either, for the same reason;
    ``permitted_boards`` None restricts nothing. Nor is a name in
    ``unbuyable``, the names the account may not buy on the entry day (those
    in their delisting consolidation period).
    """

    entry = universe.day(trip.entry_date)
    if members is None:
        deciles = universe.deciles(trip.entry_date)
        code = deciles.get(trip.symbol)
        names = entry.index if code is None else deciles.index[deciles.to_numpy() == int(code)]
    else:
        constituents = members.before(trip.entry_date)
        inside = entry.index.isin(constituents)
        names = entry.index[inside == (trip.symbol in constituents)]
    # Strictly entry-date PIT: never intersect with universe.day(trip.exit_date),
    # which leaked future exit-date survivorship and broke walk-forward prefix invariance.
    if permitted_boards is not None:
        names = names[entry.loc[names, "listed_on"].isin(permitted_boards).to_numpy()]
    if unbuyable:
        names = names[~names.isin(list(unbuyable))]
    names = names.drop(trip.symbol, errors="ignore")
    bars = entry.loc[names]
    shares = np.floor_divide(trip.notional, bars["open"].to_numpy()).astype(int)
    quantities = _lot_quantities(shares, bars["any_size"].to_numpy())
    return tuple(
        (symbol, int(quantity))
        for symbol, quantity in zip(names.tolist(), quantities, strict=True)
        if quantity > 0
    )


def _orders_from_pools(
    skeleton: Sequence[RoundTrip],
    pools: Sequence[tuple[tuple[str, int], ...]],
    seed: int,
    draw: int,
    sellable: Callable[[RoundTrip, str, int], int],
    carried_limit: Callable[[float | None, str, str, str], float | None],
) -> tuple[dict[str, list[dict[str, object]]], int]:
    """Draw number ``draw``, and how many round trips it could not deploy.

    Each trip takes a name uniformly from its own pool with a generator of its
    own (``_trip_seed``). A trip with an empty pool is dropped; the count
    travels with the draw so an under-deployed null is reported instead of
    silently shrinking the null distribution. Each exit sells what its lot has
    become by then (``sellable``, the Broker's own ex-date settlement of the
    drawn name). Each leg keeps its session, and a limit price is carried to
    the drawn name (``carried_limit``, ``_Universe.carried_limit``).
    """

    orders: dict[str, list[dict[str, object]]] = {}
    dropped = 0
    drawn: list[tuple[RoundTrip, str, int]] = []
    holders: dict[str, list[RoundTrip]] = {}
    twins: dict[tuple[datetime, str, int], int] = {}
    for trip, pool in zip(skeleton, pools, strict=True):
        identity = (trip.entry_at, trip.symbol, trip.quantity)
        twin = twins.get(identity, 0)
        twins[identity] = twin + 1
        if not pool:
            dropped += 1
            continue
        rng = np.random.default_rng(_trip_seed(seed, draw, trip, twin))
        symbol, quantity = pool[int(rng.integers(len(pool)))]
        drawn.append((trip, symbol, quantity))
        holders.setdefault(symbol, []).append(trip)
    for trip, symbol, quantity in drawn:
        entry_limit = carried_limit(trip.entry_limit, trip.symbol, symbol, trip.entry_date)
        _queue(orders, symbol, "buy", quantity, trip.entry_at, trip.entry_session, entry_limit)
        if trip.exit_at is None:
            continue
        shares = sellable(trip, symbol, quantity)
        if (
            shares % LOT_SIZE
            and board_of(symbol) not in ANY_SIZE_MINIMUM
            and any(
                other is not trip
                and other.entry_at < trip.exit_at
                and (other.exit_at is None or other.exit_at > trip.entry_at)
                for other in holders[symbol]
            )
        ):
            # Another drawn lot of this name was held alongside this one, so
            # their odd tails merged into one, and a main-board sale may carry
            # an odd tail only as the whole of it: this exit sells whole lots
            # and leaves its tail in the merged holding.
            shares -= shares % LOT_SIZE
        if shares > 0:
            exit_limit = carried_limit(trip.exit_limit, trip.symbol, symbol, str(trip.exit_date))
            _queue(orders, symbol, "sell", shares, trip.exit_at, trip.exit_session, exit_limit)
    for day in orders.values():
        # Exits before entries at one instant, so an entry meets the holdings
        # that instant's sales leave: a holdings or single-name cap reads them.
        day.sort(key=lambda order: (str(order["execute_at"]), order["action"] == "buy"))
    return orders, dropped


def _trip_seed(seed: int, draw: int, trip: RoundTrip, twin: int) -> int:
    """The seed of one round trip's replacement in one draw.

    A blake2b digest of the random baseline seed, the draw's index and the trip's own
    identity -- its entry instant, symbol and shares -- so it is the same in
    every process (Python's ``hash`` is salted per process) and blind to every
    trip of another identity. ``twin`` numbers the trips of one identity in
    skeleton order: an entry sold off in equal parts is several trips, and
    each part still draws a name of its own.
    """

    key = f"{seed}|{draw}|{trip.entry_at.isoformat()}|{trip.symbol}|{trip.quantity}|{twin}"
    return int.from_bytes(hashlib.blake2b(key.encode(), digest_size=16).digest(), "big")


def _queue(
    orders: dict[str, list[dict[str, object]]],
    symbol: str,
    action: str,
    quantity: int,
    when: datetime,
    session: str | None = None,
    limit_price: float | None = None,
) -> None:
    order: dict[str, object] = {
        "symbol": symbol,
        "action": action,
        "quantity": quantity,
        "execute_at": when.isoformat(),
    }
    if session is not None:
        order["session"] = session
    if limit_price is not None:
        order["limit_price"] = limit_price
    orders.setdefault(when.strftime("%Y%m%d"), []).append(order)


def _lot_quantities(shares: np.ndarray, any_size: np.ndarray) -> np.ndarray:
    """``shares`` rounded down to what a buy of each name may declare
    (``broker_core.validate_buy_lot``): any size from ``any_size`` shares on
    where that is set, whole lots where it is 0. Zero where not one
    declaration fits.
    """

    whole = any_size == 0
    declared = np.where(whole, shares - shares % LOT_SIZE, shares)
    return np.where(shares >= np.where(whole, LOT_SIZE, any_size), declared, 0)


def _scripted_strategy(
    orders: Mapping[str, list[dict[str, object]]],
) -> Callable[[StrategyContext], list[dict[str, object]]]:
    """Hand the whole draw to the environment at the first decision.

    The engine's inbox releases each order at its own ``execute_at`` and the
    Broker applies every gate there, so submitting the script up front changes
    no fill — it only frees the null from the replayed strategy's inference
    cadence, which would otherwise silently drop orders on non-decision days.
    """

    queued = [order for date in sorted(orders) for order in orders[date]]
    sent = False

    def strategy(_context: StrategyContext) -> list[dict[str, object]]:
        nonlocal sent
        if sent:
            return []
        sent = True
        return queued

    return strategy


def _distribution(observed: float, values: Sequence[float]) -> dict[str, object]:
    array = np.asarray(values, dtype=float)
    return {
        "observed_excess": round(observed, _DIGITS),
        "null_excess_mean": round(float(array.mean()), _DIGITS),
        "null_excess_p05": round(float(np.percentile(array, 5)), _DIGITS),
        "null_excess_p95": round(float(np.percentile(array, 95)), _DIGITS),
        "excess_percentile": round(float((array <= observed).mean()), _DIGITS),
    }


def _benchmark_return(dates: Sequence[str], benchmark: Mapping[str, float]) -> float:
    """The benchmark compounded over the days of ``dates`` it has a return for."""

    return compounded_return(
        float(daily) for date in dates if (daily := benchmark.get(date)) is not None
    )


def _step_bounds(step: tuple[str, str]) -> tuple[str, str]:
    start, end = (date_text(value) for value in step)
    if start > end:
        raise ValueError(f"step window start {start} is after its end {end}")
    return start, end


def _cn_datetime(value: object) -> datetime:
    return datetime.fromisoformat(str(value)).astimezone(CN_TZ)


class _FastDayBars(Mapping[str, Mapping[str, object]]):
    """Lightweight O(1) day bar view backed directly by pre-indexed NumPy arrays."""

    __slots__ = ("_market", "_t")

    def __init__(self, market: _FastNullMarket, t: int) -> None:
        self._market = market
        self._t = t

    def get(self, key: str, default: object = None) -> Mapping[str, object] | None:  # type: ignore[override]
        s = self._market.sym_to_idx.get(key)
        if s is None or not self._market.has_bar[self._t, s]:
            return default  # type: ignore[return-value]
        return self._market.bar_dict(self._t, s)

    def __getitem__(self, key: str) -> Mapping[str, object]:
        bar = self.get(key)
        if bar is None:
            raise KeyError(key)
        return bar

    def __iter__(self):
        t = self._t
        present = np.flatnonzero(self._market.has_bar[t])
        syms = self._market.symbols
        for s in present:
            yield syms[int(s)]

    def __len__(self) -> int:
        return int(self._market.has_bar[self._t].sum())


class _FastNullMarket:
    """Columnar (T, N) float64/bool pre-index of ``frame`` for vectorized null draws."""

    def __init__(
        self,
        frame: pd.DataFrame,
        dates: Sequence[str],
        market: DailyMarketData | _NullMarketView,
        draw_profile: BrokerProfile,
    ) -> None:
        self.dates = list(dates)
        self.date_to_idx = {d: i for i, d in enumerate(self.dates)}
        t_len = len(self.dates)

        if isinstance(market, _NullMarketView):
            self.symbols = market.symbols
            self.sym_to_idx = {s: i for i, s in enumerate(self.symbols)}
            n_len = len(self.symbols)
            d_codes = market.date_codes
            s_codes = market.symbol_codes
        else:
            symbol_col = "symbol" if "symbol" in frame.columns else "ts_code"
            s_codes, s_uniques = pd.factorize(frame[symbol_col].astype(str).str.strip(), sort=True)
            self.symbols = [str(s) for s in s_uniques]
            self.sym_to_idx = {s: i for i, s in enumerate(self.symbols)}
            n_len = len(self.symbols)
            d_raw_codes, d_raw_uniques = pd.factorize(frame["trade_date"], sort=False)
            d_map = np.array([self.date_to_idx[date_text(v)] for v in d_raw_uniques], dtype=np.int32)
            d_codes = d_map[d_raw_codes] if len(frame) else np.empty(0, dtype=np.int32)

        self.has_bar = np.zeros((t_len, n_len), dtype=bool)
        if len(frame):
            self.has_bar[d_codes, s_codes] = True

        def col_matrix(name: str) -> np.ndarray:
            mat = np.full((t_len, n_len), np.nan, dtype=np.float64)
            if name in frame.columns and len(frame):
                mat[d_codes, s_codes] = pd.to_numeric(frame[name], errors="coerce").to_numpy(
                    dtype=np.float64
                )
            return mat

        self.open_px = col_matrix("open")
        self.close_px = col_matrix("close")
        self.pre_close_px = col_matrix("pre_close")
        self.high_px = col_matrix("high")
        self.low_px = col_matrix("low")
        self.up_limit_px = col_matrix("up_limit")
        self.down_limit_px = col_matrix("down_limit")
        self.amount_px = col_matrix("amount")
        self.vol_px = col_matrix("vol")

        self.suspended = np.zeros((t_len, n_len), dtype=bool)
        if "is_suspended" in frame.columns and len(frame):
            raw_susp = frame["is_suspended"]
            vals = (
                raw_susp.to_numpy(dtype=bool)
                if raw_susp.dtype == bool
                else raw_susp.fillna(False).astype(bool).to_numpy()
            )
            self.suspended[d_codes, s_codes] = vals

        usable_close = np.where(
            np.isfinite(self.close_px) & (self.close_px > 0), self.close_px, np.nan
        )
        self.ffill_close = (
            pd.DataFrame(usable_close).ffill().to_numpy(dtype=np.float64)
            if n_len and t_len
            else np.empty((t_len, n_len), dtype=np.float64)
        )

        has_event = np.zeros((t_len, n_len), dtype=bool)
        if t_len > 1 and n_len > 0:
            valid_reset = (
                self.has_bar[1:]
                & np.isfinite(self.pre_close_px[1:])
                & (self.pre_close_px[1:] > 0)
                & np.isfinite(self.ffill_close[:-1])
            )
            has_event[1:] |= valid_reset & (
                np.abs(self.pre_close_px[1:] - self.ffill_close[:-1])
                > (EX_DATE_PRICE_TOLERANCE - 1e-4)
            )
        for t, d in enumerate(self.dates):
            for sym in market.distributions_for_day(d):
                s = self.sym_to_idx.get(sym)
                if s is not None:
                    has_event[t, s] = True
        if draw_profile.delisting_rules and market.delistings is not None and t_len > 0:
            end_day = self.dates[-1]
            for s, sym in enumerate(self.symbols):
                delist = market.delistings.delisting(sym, end_day)
                if delist is not None:
                    pos = bisect_left(self.dates, delist.date)
                    if pos < t_len:
                        has_event[pos:, s] = True

        self.event_prefix = np.zeros((t_len + 1, n_len), dtype=np.int32)
        if t_len > 0 and n_len > 0:
            np.cumsum(has_event, axis=0, dtype=np.int32, out=self.event_prefix[1:])
        self._bar_cache: dict[tuple[int, int], dict[str, object]] = {}

    def day_bars(self, t: int) -> _FastDayBars:
        return _FastDayBars(self, t)

    def bar_dict(self, t: int, s: int) -> dict[str, object]:
        key = (t, s)
        cached = self._bar_cache.get(key)
        if cached is None:
            cached = {
                "open": float(self.open_px[t, s]),
                "close": float(self.close_px[t, s]),
                "pre_close": float(self.pre_close_px[t, s]),
                "high": float(self.high_px[t, s]),
                "low": float(self.low_px[t, s]),
                "up_limit": float(self.up_limit_px[t, s]),
                "down_limit": float(self.down_limit_px[t, s]),
                "amount": float(self.amount_px[t, s]),
                "vol": float(self.vol_px[t, s]),
                "is_suspended": bool(self.suspended[t, s]),
            }
            self._bar_cache[key] = cached
        return cached


def _resolve_fast_raw_price(
    fast: _FastNullMarket,
    t: int,
    order: StrategyOrder,
    execution_price: ExecutionPriceProvider | None,
) -> tuple[Mapping[str, object] | None, object | None]:
    s = fast.sym_to_idx.get(order.symbol)
    if s is None or not fast.has_bar[t, s]:
        return None, None
    bar = fast.bar_dict(t, s)
    if order.session is not None:
        return bar, session_price(order, bar)
    when = order.execute_at.astimezone(CN_TZ)
    local_time = when.timetz().replace(tzinfo=None)
    if local_time == MARKET_OPEN:
        return bar, bar["open"]
    if local_time == MARKET_CLOSE:
        return bar, bar["close"]
    if execution_price is None:
        return bar, None
    return bar, execution_price(order.symbol, when)


def _run_broker_orders(
    fast: _FastNullMarket,
    market: DailyMarketData | _NullMarketView,
    draw_profile: BrokerProfile,
    orders_by_t: Mapping[int, Sequence[StrategyOrder]],
    start_t: int,
    end_t: int,
    execution_price: ExecutionPriceProvider | None,
) -> tuple[np.ndarray, int, bool]:
    """Run exact ``DailyBroker`` over ``start_t..end_t`` and return ``(daily_pnl, rejects, cash_refused)``."""

    broker = DailyBroker(draw_profile)
    span_len = end_t - start_t + 1
    equities = np.empty(span_len, dtype=np.float64)
    prev_eq = draw_profile.initial_cash
    for offset, t in enumerate(range(start_t, end_t + 1)):
        day_orders = orders_by_t.get(t)
        if not broker.positions and not day_orders:
            equities[offset] = prev_eq
            continue
        day = fast.dates[t]
        bars = fast.day_bars(t)
        broker.open_day(
            day,
            bars,
            distributions=market.distributions_for_day(day),
            delistings=market.delistings,
        )
        if day_orders:
            for order in day_orders:
                bar, raw_price = _resolve_fast_raw_price(fast, t, order, execution_price)
                broker.execute(order, bar, matched_at=order.execute_at, raw_price=raw_price)
        broker.mark(bars)
        prev_eq = broker.equity()
        equities[offset] = prev_eq
    pnl = np.diff(equities, prepend=draw_profile.initial_cash)
    refused = [rec for rec in broker.executions if rec.status != "filled"]
    cash_refused = any(rec.reason == "insufficient_cash" for rec in refused)
    return pnl, len(refused), cash_refused


def _make_strategy_order(
    symbol: str,
    action: str,
    quantity: int,
    when: datetime,
    session: str | None,
    limit_price: float | None,
) -> StrategyOrder:
    return StrategyOrder(
        symbol=symbol,
        action=action,
        quantity=quantity,
        execute_at=when,
        session=session,
        limit_price=limit_price,
    )


def _fast_null_draws(
    *,
    skeleton: Sequence[RoundTrip],
    pools: Sequence[tuple[tuple[str, int], ...]],
    frame: pd.DataFrame,
    market: DailyMarketData | _NullMarketView,
    universe: _Universe,
    draw_profile: BrokerProfile,
    capital: np.ndarray,
    dates: Sequence[str],
    k: int,
    seed: int,
    execution_price: ExecutionPriceProvider | None,
) -> tuple[np.ndarray, list[int], list[int]]:
    """Vectorized multi-draw baseline engine with exact ``DailyBroker`` fallback for
    corporate actions, delistings, limit/intraday sessions, and overlapping lots."""

    fast = _FastNullMarket(frame, dates, market, draw_profile)
    t_len = len(dates)
    m_len = len(skeleton)

    # Precompute trip geometry once across all k draws.
    twins_map: dict[tuple[datetime, str, int], int] = {}
    trip_suffixes: list[bytes] = []
    entry_t = np.empty(m_len, dtype=np.int32)
    exit_t = np.empty(m_len, dtype=np.int32)
    has_exit = np.zeros(m_len, dtype=bool)
    entry_use_close = np.zeros(m_len, dtype=bool)
    exit_use_close = np.zeros(m_len, dtype=bool)
    trip_simple = np.zeros(m_len, dtype=bool)

    for m, trip in enumerate(skeleton):
        identity = (trip.entry_at, trip.symbol, trip.quantity)
        twin = twins_map.get(identity, 0)
        twins_map[identity] = twin + 1
        trip_suffixes.append(
            f"|{trip.entry_at.isoformat()}|{trip.symbol}|{trip.quantity}|{twin}".encode()
        )
        t_in = fast.date_to_idx[trip.entry_date]
        entry_t[m] = t_in
        in_time = trip.entry_at.astimezone(CN_TZ).timetz().replace(tzinfo=None)
        in_ok = trip.entry_limit is None and (
            trip.entry_session in ("open", "close")
            or (trip.entry_session is None and in_time in (MARKET_OPEN, MARKET_CLOSE))
        )
        entry_use_close[m] = trip.entry_session == "close" or (
            trip.entry_session is None and in_time == MARKET_CLOSE
        )
        if trip.exit_at is None:
            exit_t[m] = t_len - 1
            has_exit[m] = False
            trip_simple[m] = in_ok
        else:
            t_out = fast.date_to_idx[str(trip.exit_date)]
            exit_t[m] = t_out
            has_exit[m] = True
            out_time = trip.exit_at.astimezone(CN_TZ).timetz().replace(tzinfo=None)
            out_ok = (
                t_out > t_in
                and trip.exit_limit is None
                and (
                    trip.exit_session in ("open", "close")
                    or (trip.exit_session is None and out_time in (MARKET_OPEN, MARKET_CLOSE))
                )
            )
            exit_use_close[m] = trip.exit_session == "close" or (
                trip.exit_session is None and out_time == MARKET_CLOSE
            )
            trip_simple[m] = in_ok and out_ok

    # Pre-encode pools to integer symbol indices and share counts.
    encoded_pools: list[tuple[np.ndarray, np.ndarray]] = []
    empty_count = 0
    for pool in pools:
        if not pool:
            empty_count += 1
            encoded_pools.append((np.empty(0, dtype=np.int32), np.empty(0, dtype=np.int64)))
        else:
            p_syms = np.array([fast.sym_to_idx[sym] for sym, _q in pool], dtype=np.int32)
            p_qtys = np.array([q for _sym, q in pool], dtype=np.int64)
            encoded_pools.append((p_syms, p_qtys))

    drawn_s = np.full((k, m_len), -1, dtype=np.int32)
    drawn_q = np.zeros((k, m_len), dtype=np.int64)
    for draw in range(k):
        prefix = f"{seed}|{draw}".encode()
        for m in range(m_len):
            p_syms, p_qtys = encoded_pools[m]
            p_len = len(p_syms)
            if p_len == 0:
                continue
            digest = hashlib.blake2b(prefix + trip_suffixes[m], digest_size=16).digest()
            rng = np.random.default_rng(int.from_bytes(digest, "big"))
            pick = int(rng.integers(p_len))
            drawn_s[draw, m] = p_syms[pick]
            drawn_q[draw, m] = p_qtys[pick]

    dropped = [empty_count] * k
    sellable = lambda trip, symbol, quantity: universe.sellable_at_exit(  # noqa: E731
        trip, symbol, quantity, market.cash_dividends_for_day
    )

    # Full-draw exact DailyBroker mode when cross-symbol caps are configured.
    if (
        draw_profile.max_total_holdings is not None
        or draw_profile.max_single_name_weight is not None
    ):
        pnl_matrix = np.zeros((k, t_len), dtype=np.float64)
        rejects: list[int] = []
        for draw in range(k):
            orders_by_t: dict[int, list[StrategyOrder]] = {}
            holders_by_s: dict[int, list[RoundTrip]] = {}
            for m in range(m_len):
                s = int(drawn_s[draw, m])
                if s >= 0:
                    holders_by_s.setdefault(s, []).append(skeleton[m])
            for m in range(m_len):
                s = int(drawn_s[draw, m])
                if s < 0:
                    continue
                trip = skeleton[m]
                sym = fast.symbols[s]
                qty = int(drawn_q[draw, m])
                in_lim = universe.carried_limit(trip.entry_limit, trip.symbol, sym, trip.entry_date)
                orders_by_t.setdefault(int(entry_t[m]), []).append(
                    _make_strategy_order(sym, "buy", qty, trip.entry_at, trip.entry_session, in_lim)
                )
                if trip.exit_at is None:
                    continue
                shares = sellable(trip, sym, qty)
                if (
                    shares % LOT_SIZE
                    and board_of(sym) not in ANY_SIZE_MINIMUM
                    and any(
                        other is not trip
                        and other.entry_at < trip.exit_at
                        and (other.exit_at is None or other.exit_at > trip.entry_at)
                        for other in holders_by_s[s]
                    )
                ):
                    shares -= shares % LOT_SIZE
                if shares > 0:
                    out_lim = universe.carried_limit(
                        trip.exit_limit, trip.symbol, sym, str(trip.exit_date)
                    )
                    orders_by_t.setdefault(int(exit_t[m]), []).append(
                        _make_strategy_order(
                            sym, "sell", shares, trip.exit_at, trip.exit_session, out_lim
                        )
                    )
            for day_list in orders_by_t.values():
                day_list.sort(key=lambda o: (o.execute_at, o.action == "buy"))
            if orders_by_t:
                first_t = min(orders_by_t)
                pnl_span, rej, cash_err = _run_broker_orders(
                    fast, market, draw_profile, orders_by_t, first_t, t_len - 1, execution_price
                )
                if cash_err:
                    raise RuntimeError(
                        f"draw {draw} was refused an order for cash in an account opened with "
                        f"{UNCONSTRAINED_CASH:,.0f} CNY"
                    )
                pnl_matrix[draw, first_t:] = pnl_span
                rejects.append(rej)
            else:
                rejects.append(0)
        return pnl_matrix / capital[None, :], rejects, dropped

    # Unconstrained holdings mode: vectorize all clean non-overlapping trips and
    # run exact single-symbol DailyBroker on stateful/overlapping (draw, symbol) groups.
    buy_mult = 1.0 + draw_profile.slippage_bps / 10_000.0
    sell_mult = 1.0 - draw_profile.slippage_bps / 10_000.0
    comm_rate = draw_profile.commission_bps / 10_000.0
    min_comm = draw_profile.min_commission_cny
    xfer_rate = draw_profile.transfer_fee_bps / 10_000.0
    stamp_rates = np.array(
        [
            (
                draw_profile.stamp_duty_sell_bps_from_cutover
                if d >= STAMP_DUTY_CUTOVER
                else draw_profile.stamp_duty_sell_bps_before_cutover
            )
            / 10_000.0
            for d in dates
        ],
        dtype=np.float64,
    )

    # Vectorized entry/exit fill classification across all (k, m_len) pairs.
    valid_draw = drawn_s >= 0
    safe_s = np.where(valid_draw, drawn_s, 0)
    t_in_grid = np.broadcast_to(entry_t[None, :], (k, m_len))
    t_end_grid = np.broadcast_to(exit_t[None, :], (k, m_len))

    no_events = (
        fast.event_prefix[t_end_grid + 1, safe_s] == fast.event_prefix[t_in_grid + 1, safe_s]
    )

    in_raw = np.where(
        entry_use_close[None, :],
        fast.close_px[t_in_grid, safe_s],
        fast.open_px[t_in_grid, safe_s],
    )
    in_up = fast.up_limit_px[t_in_grid, safe_s]
    in_px = in_raw * buy_mult
    in_filled = (
        valid_draw
        & fast.has_bar[t_in_grid, safe_s]
        & (~fast.suspended[t_in_grid, safe_s])
        & np.isfinite(in_raw)
        & (in_raw > 0)
        & np.isfinite(in_up)
        & (in_up > 0)
        & (in_px < in_up - _PRICE_LIMIT_TOLERANCE)
    )
    in_close_ok = np.isfinite(fast.close_px[t_in_grid, safe_s]) & (
        fast.close_px[t_in_grid, safe_s] > 0
    )

    out_raw = np.where(
        exit_use_close[None, :],
        fast.close_px[t_end_grid, safe_s],
        fast.open_px[t_end_grid, safe_s],
    )
    out_down = fast.down_limit_px[t_end_grid, safe_s]
    out_px = out_raw * sell_mult
    out_filled = (
        (~has_exit[None, :])
        | (
            fast.has_bar[t_end_grid, safe_s]
            & (~fast.suspended[t_end_grid, safe_s])
            & np.isfinite(out_raw)
            & (out_raw > 0)
            & np.isfinite(out_down)
            & (out_down > 0)
            & (out_px > out_down + _PRICE_LIMIT_TOLERANCE)
        )
    )

    # A trip is clean before overlap checks if it uses standard open/close market
    # execution, has no corporate action/delisting in (t_in..t_end], and either:
    # - entry was rejected (0 shares ever acquired -> 0 PnL, 1 or 2 rejects), or
    # - entry filled with usable close on t_in AND exit (if any) filled cleanly.
    individually_clean = (
        valid_draw
        & trip_simple[None, :]
        & ((~in_filled) | (no_events & in_close_ok & out_filled))
    )

    needs_broker = valid_draw & (~individually_clean)
    # Detect same-symbol overlapping or boundary-touching trips within each draw.
    stateful_groups: list[tuple[int, int, list[int]]] = []
    for draw in range(k):
        by_sym: dict[int, list[int]] = {}
        row_s = drawn_s[draw]
        for m in range(m_len):
            s = int(row_s[m])
            if s >= 0:
                by_sym.setdefault(s, []).append(m)
        for s, idxs in by_sym.items():
            if len(idxs) == 1:
                m0 = idxs[0]
                if needs_broker[draw, m0]:
                    stateful_groups.append((draw, s, idxs))
                continue
            # Multiple trips in the same draw picked symbol s: check if any two
            # intervals overlap/touch or if any trip in the chain is stateful
            # (e.g. a rejected exit leaves shares open through t_len - 1).
            ordered = sorted(idxs, key=lambda idx: int(entry_t[idx]))
            conflict = any(bool(needs_broker[draw, idx]) for idx in ordered)
            if not conflict:
                prev_end = -1
                for idx in ordered:
                    if not in_filled[draw, idx]:
                        # Rejected buy holds 0 shares and cannot affect other trips,
                        # except on the exact same entry/exit day ordering; check day touch.
                        cur_start = int(entry_t[idx])
                        cur_end = int(exit_t[idx]) if has_exit[idx] else int(entry_t[idx])
                    else:
                        cur_start = int(entry_t[idx])
                        cur_end = int(exit_t[idx])
                    if prev_end >= cur_start:
                        conflict = True
                        break
                    prev_end = max(prev_end, cur_end)
            if conflict:
                for idx in ordered:
                    needs_broker[draw, idx] = True
                stateful_groups.append((draw, s, ordered))

    clean_mask = valid_draw & (~needs_broker)
    clean_rejected = clean_mask & (~in_filled)
    clean_active = clean_mask & in_filled

    # Count rejects on clean rejected entries (1 for buy, +1 if exit sell was also queued).
    reject_counts = (
        clean_rejected.sum(axis=1) + (clean_rejected & has_exit[None, :]).sum(axis=1)
    ).astype(int).tolist()

    pnl_matrix = np.zeros((k, t_len), dtype=np.float64)

    # Vectorized PnL accumulation across all k draws per trip m.
    for m in range(m_len):
        active_draws = np.flatnonzero(clean_active[:, m])
        if len(active_draws) == 0:
            continue
        t_in = int(entry_t[m])
        t_end = int(exit_t[m])
        s_vec = drawn_s[active_draws, m]
        q_vec = drawn_q[active_draws, m].astype(np.float64)
        px_in = in_px[active_draws, m]
        not_in = px_in * q_vec
        fee_in = np.maximum(not_in * comm_rate, min_comm) + not_in * xfer_rate

        if not has_exit[m]:
            # Open through end of replay window t_end = t_len - 1.
            c_slice = fast.ffill_close[t_in : t_end + 1, s_vec].T  # (n_act, L)
            pnl_matrix[active_draws, t_in] += q_vec * (c_slice[:, 0] - px_in) - fee_in
            if t_end > t_in:
                pnl_matrix[active_draws, t_in + 1 : t_end + 1] += q_vec[:, None] * np.diff(
                    c_slice, axis=1
                )
        else:
            # Closed on t_end > t_in: mark closes run t_in .. t_end - 1, then sold on t_end.
            c_slice = fast.ffill_close[t_in:t_end, s_vec].T  # (n_act, t_end - t_in)
            pnl_matrix[active_draws, t_in] += q_vec * (c_slice[:, 0] - px_in) - fee_in
            if t_end - t_in > 1:
                pnl_matrix[active_draws, t_in + 1 : t_end] += q_vec[:, None] * np.diff(
                    c_slice, axis=1
                )
            px_out = out_px[active_draws, m]
            not_out = px_out * q_vec
            fee_out = (
                np.maximum(not_out * comm_rate, min_comm)
                + not_out * xfer_rate
                + not_out * stamp_rates[t_end]
            )
            pnl_matrix[active_draws, t_end] += not_out - fee_out - q_vec * c_slice[:, -1]

    # Exact single-symbol DailyBroker simulation for all stateful/overlapping groups.
    for draw, s, idxs in stateful_groups:
        sym = fast.symbols[s]
        group_trips = [skeleton[idx] for idx in idxs]
        orders_by_t = {}
        first_t = min(int(entry_t[idx]) for idx in idxs)
        for idx in idxs:
            trip = skeleton[idx]
            qty = int(drawn_q[draw, idx])
            in_lim = universe.carried_limit(trip.entry_limit, trip.symbol, sym, trip.entry_date)
            orders_by_t.setdefault(int(entry_t[idx]), []).append(
                _make_strategy_order(sym, "buy", qty, trip.entry_at, trip.entry_session, in_lim)
            )
            if trip.exit_at is None:
                continue
            shares = sellable(trip, sym, qty)
            if (
                shares % LOT_SIZE
                and board_of(sym) not in ANY_SIZE_MINIMUM
                and any(
                    other is not trip
                    and other.entry_at < trip.exit_at
                    and (other.exit_at is None or other.exit_at > trip.entry_at)
                    for other in group_trips
                )
            ):
                shares -= shares % LOT_SIZE
            if shares > 0:
                out_lim = universe.carried_limit(
                    trip.exit_limit, trip.symbol, sym, str(trip.exit_date)
                )
                orders_by_t.setdefault(int(exit_t[idx]), []).append(
                    _make_strategy_order(
                        sym, "sell", shares, trip.exit_at, trip.exit_session, out_lim
                    )
                )
        for day_list in orders_by_t.values():
            day_list.sort(key=lambda o: (o.execute_at, o.action == "buy"))
        pnl_span, rej, cash_err = _run_broker_orders(
            fast, market, draw_profile, orders_by_t, first_t, t_len - 1, execution_price
        )
        if cash_err:
            raise RuntimeError(
                f"draw {draw} was refused an order for cash in an account opened with "
                f"{UNCONSTRAINED_CASH:,.0f} CNY"
            )
        pnl_matrix[draw, first_t:] += pnl_span
        reject_counts[draw] += rej

    if t_len > 0 and (UNCONSTRAINED_CASH + np.cumsum(pnl_matrix, axis=1) < -1e-6).any():
        bad_draw = int(np.flatnonzero((UNCONSTRAINED_CASH + np.cumsum(pnl_matrix, axis=1) < -1e-6).any(axis=1))[0])
        raise RuntimeError(
            f"draw {bad_draw} was refused an order for cash in an account opened with "
            f"{UNCONSTRAINED_CASH:,.0f} CNY"
        )

    return pnl_matrix / capital[None, :], reject_counts, dropped


__all__ = [
    "BASELINE_DRAWS",
    "MATCHED_DECILE",
    "MATCHED_MEMBERSHIP",
    "UNCONSTRAINED_CASH",
    "NullControlSetupError",
    "RandomBaselineError",
    "RoundTrip",
    "run_null_control",
    "trade_skeleton",
]

_DEFAULT_SCRIPTED_STRATEGY = _scripted_strategy
_DEFAULT_ORDERS_FROM_POOLS = _orders_from_pools
