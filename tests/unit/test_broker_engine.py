"""Daily Broker primitives: eligibility gates, lot rules and cost math.

``configs/agent_output_template/README.md`` promises the Agent that suspension,
``missing_execution_price``, missing or non-finite daily price limits, daily
price-limit touches, insufficient cash, insufficient
sellable quantity and invalid buy lots reject the whole order, and that
commission applies on both sides with a minimum fee while stamp duty applies on
sells. Those are the numbers every backtest is scored on, so each is pinned here
against the real Broker rather than a projection of it.
"""

from __future__ import annotations

import json
import math
import unittest
from dataclasses import fields

from autotrade.environment.broker import (
    EX_DATE_PRICE_TOLERANCE,
    BrokerProfile,
    DailyBroker,
    Position,
    default_permitted_boards,
    session_price,
    stamped_permitted_boards,
)
from autotrade.environment.broker_core import (
    LOT_SIZE,
    STAMP_DUTY_CUTOVER,
    STAR_MIN_LOT_SIZE,
    board_of,
    reduce_amount_reject,
    validate_buy_lot,
)
from autotrade.environment.distributions import Distribution
from autotrade.environment.replay.stats import ReplayResult, compute_return_stats
from autotrade.environment.strategy import StrategyOrder
from tests.unit.support.replay_fixture import MATCHED_AT, _bar, _order


def _broker(**profile_fields: object) -> DailyBroker:
    broker = DailyBroker(BrokerProfile(**profile_fields))
    broker.open_day("20260105", {})
    return broker


def _run_stats(broker: DailyBroker) -> dict[str, object]:
    """The run statistics a replay reports, recomputed from the Broker's
    execution records (one flat curve row stands in for the equity curve)."""

    curve = ({
        "trade_date": "20260105",
        "initial_equity": broker.initial_equity,
        "equity": broker.initial_equity,
        "cash": broker.cash,
        "positions": {},
    },)
    executions = tuple(execution.to_record() for execution in broker.executions)
    return compute_return_stats(ReplayResult(curve, executions, (), ()))


class BrokerEligibilityTest(unittest.TestCase):
    def test_long_buy_hold_and_close_follows_t_plus_one(self) -> None:
        broker = _broker(initial_cash=100_000, min_commission_cny=0, slippage_bps=0)
        filled = broker.execute(_order(), _bar(), matched_at=MATCHED_AT, raw_price=10.0)
        self.assertEqual(filled.status, "filled")
        self.assertEqual(broker.positions["000001.SZ"].quantity, 100)
        # Bought today, not sellable today.
        self.assertEqual(broker.positions["000001.SZ"].available_quantity, 0)
        same_day = broker.execute(_order("sell"), _bar(), matched_at=MATCHED_AT, raw_price=10.0)
        self.assertEqual(same_day.status, "rejected")
        self.assertEqual(same_day.reason, "insufficient_available_position")
        # The next trading day releases it.
        broker.open_day("20260106", {"000001.SZ": _bar()})
        self.assertEqual(broker.positions["000001.SZ"].available_quantity, 100)
        closed = broker.execute(_order("sell"), _bar(), matched_at=MATCHED_AT, raw_price=10.0)
        self.assertEqual(closed.status, "filled")
        self.assertNotIn("000001.SZ", broker.positions)

    def test_suspension_and_missing_price_reject_the_whole_order(self) -> None:
        broker = _broker()
        suspended = broker.execute(
            _order(), _bar(is_suspended=True), matched_at=MATCHED_AT, raw_price=10.0
        )
        self.assertEqual((suspended.status, suspended.reason), ("rejected", "suspended"))
        no_bar = broker.execute(_order(), None, matched_at=MATCHED_AT, raw_price=10.0)
        self.assertEqual((no_bar.status, no_bar.reason), ("rejected", "missing_execution_price"))
        no_price = broker.execute(_order(), _bar(), matched_at=MATCHED_AT, raw_price=None)
        self.assertEqual((no_price.status, no_price.reason), ("rejected", "missing_execution_price"))
        for bad in (float("nan"), float("inf"), 0.0, -1.0, True):
            with self.subTest(price=bad):
                rejected = broker.execute(_order(), _bar(), matched_at=MATCHED_AT, raw_price=bad)
                self.assertEqual(rejected.reason, "missing_execution_price")
        self.assertEqual(broker.cash, broker.profile.initial_cash)

    def test_a_buy_off_the_permitted_boards_is_rejected_and_a_sale_never_is(self) -> None:
        broker = _broker(initial_cash=100_000, permitted_boards=("main", "gem"))
        for symbol in ("688001.SH", "830001.BJ", "900901.SH"):
            with self.subTest(symbol=symbol):
                rejected = broker.execute(
                    _order(symbol=symbol, quantity=200), _bar(), matched_at=MATCHED_AT, raw_price=10.0
                )
                self.assertEqual((rejected.status, rejected.reason), ("rejected", "board_not_permitted"))
        for symbol in ("600001.SH", "300001.SZ"):
            with self.subTest(symbol=symbol):
                filled = broker.execute(_order(symbol=symbol), _bar(), matched_at=MATCHED_AT, raw_price=10.0)
                self.assertEqual(filled.status, "filled")
        broker.positions["688001.SH"] = Position("688001.SH", 200, 200, 10.0, 10.0)
        sold = broker.execute(
            _order("sell", symbol="688001.SH", quantity=200), _bar(), matched_at=MATCHED_AT, raw_price=10.0
        )
        self.assertEqual(sold.status, "filled")
        # A profile recorded without the field buys on every board.
        unrestricted = _broker(initial_cash=100_000)
        star = unrestricted.execute(
            _order(symbol="688001.SH", quantity=200), _bar(), matched_at=MATCHED_AT, raw_price=10.0
        )
        self.assertEqual(star.status, "filled")

    def test_the_default_boards_follow_the_exchanges_asset_thresholds(self) -> None:
        for cash, boards in (
            (99_999, ("main",)),
            (100_000, ("main", "gem")),
            (499_999, ("main", "gem")),
            (500_000, ("main", "gem", "star", "bj")),
        ):
            with self.subTest(cash=cash):
                self.assertEqual(default_permitted_boards(cash), boards)
        self.assertIsNone(stamped_permitted_boards({"initial_cash": 100_000}))
        self.assertEqual(stamped_permitted_boards({"permitted_boards": ["star", "main"]}), ("main", "star"))
        self.assertEqual(
            [board_of(code) for code in ("600000.SH", "000001.SZ", "300750.SZ", "688981.SH", "830799.BJ", "200002.SZ")],
            ["main", "main", "gem", "star", "bj", None],
        )

    def test_limit_up_blocks_buy_and_limit_down_blocks_sell(self) -> None:
        broker = _broker(initial_cash=1_000_000, slippage_bps=0)
        blocked = broker.execute(
            _order(), _bar(up_limit=10.0), matched_at=MATCHED_AT, raw_price=10.0
        )
        self.assertEqual((blocked.status, blocked.reason), ("rejected", "daily_price_limit"))
        broker.execute(_order(), _bar(), matched_at=MATCHED_AT, raw_price=10.0)
        broker.open_day("20260106", {"000001.SZ": _bar()})
        sell_blocked = broker.execute(
            _order("sell"), _bar(down_limit=10.0), matched_at=MATCHED_AT, raw_price=10.0
        )
        self.assertEqual((sell_blocked.status, sell_blocked.reason), ("rejected", "daily_price_limit"))
        self.assertEqual(broker.positions["000001.SZ"].quantity, 100)

    def test_slippage_onto_the_exact_price_limit_rejects_and_neighbours_keep_today(self) -> None:
        # The gate compares the slipped fill price, and binary arithmetic can
        # place an at-the-limit fill a few ulps inside it: 10 * (1 + 10 bps) is
        # 10.009999999999998 against a 10.01 cap, and 20 * (1 - 5 bps) is
        # 19.990000000000002 against a 19.99 floor. Both must reject, while a
        # fill genuinely inside the limit keeps its old economics.
        self.assertLess(BrokerProfile(slippage_bps=10.0).fill_price(10.0, action="buy"), 10.01)
        self.assertGreater(BrokerProfile(slippage_bps=5.0).fill_price(20.0, action="sell"), 19.99)

        buyer = _broker(initial_cash=1_000_000, slippage_bps=10)
        blocked = buyer.execute(_order(), _bar(up_limit=10.01), matched_at=MATCHED_AT, raw_price=10.0)
        self.assertEqual((blocked.status, blocked.reason), ("rejected", "daily_price_limit"))
        self.assertEqual(buyer.positions, {})

        # A slipped buy inside the cap still fills, and one above it rejects.
        allowed = _broker(initial_cash=1_000_000, slippage_bps=5)
        filled = allowed.execute(_order(), _bar(up_limit=10.01), matched_at=MATCHED_AT, raw_price=10.0)
        self.assertEqual(filled.status, "filled")
        self.assertAlmostEqual(filled.price, 10.005)
        breached = _broker(initial_cash=1_000_000, slippage_bps=20)
        above = breached.execute(_order(), _bar(up_limit=10.01), matched_at=MATCHED_AT, raw_price=10.0)
        self.assertEqual((above.status, above.reason), ("rejected", "daily_price_limit"))

        seller = _broker(initial_cash=1_000_000, slippage_bps=5)
        seller.positions["000001.SZ"] = Position("000001.SZ", 100, 100, 20.0, 20.0)
        at_floor = seller.execute(
            _order("sell"), _bar(down_limit=19.99), matched_at=MATCHED_AT, raw_price=20.0
        )
        self.assertEqual((at_floor.status, at_floor.reason), ("rejected", "daily_price_limit"))
        self.assertEqual(seller.positions["000001.SZ"].quantity, 100)
        # A slipped sale inside the floor still fills at the same price.
        inside = seller.execute(
            _order("sell"), _bar(down_limit=19.98), matched_at=MATCHED_AT, raw_price=20.0
        )
        self.assertEqual(inside.status, "filled")
        self.assertAlmostEqual(inside.price, 19.99)
        self.assertNotIn("000001.SZ", seller.positions)

    def test_missing_or_non_finite_daily_limit_rejects_the_whole_order(self) -> None:
        broker = _broker(initial_cash=1_000_000, slippage_bps=0)
        missing_key = _bar()
        del missing_key["up_limit"]
        for label, bar in (
            ("missing_key", missing_key),
            ("none", _bar(up_limit=None)),
            ("nan", _bar(up_limit=float("nan"))),
            ("inf", _bar(up_limit=float("inf"))),
        ):
            with self.subTest(side="buy", limit=label):
                rejected = broker.execute(_order(), bar, matched_at=MATCHED_AT, raw_price=10.0)
                self.assertEqual(
                    (rejected.status, rejected.reason),
                    ("rejected", "missing_daily_price_limit"),
                )
                self.assertEqual(broker.positions, {})
                self.assertEqual(broker.cash, broker.profile.initial_cash)
        # Only the buy-side cap is required; a missing down_limit does not block a buy.
        filled = broker.execute(
            _order(), _bar(down_limit=None), matched_at=MATCHED_AT, raw_price=10.0
        )
        self.assertEqual(filled.status, "filled")
        broker.open_day("20260106", {"000001.SZ": _bar()})
        for label, bar in (
            ("none", _bar(down_limit=None)),
            ("nan", _bar(down_limit=float("nan"))),
            ("inf", _bar(down_limit=float("inf"))),
        ):
            with self.subTest(side="sell", limit=label):
                rejected = broker.execute(
                    _order("sell"), bar, matched_at=MATCHED_AT, raw_price=10.0
                )
                self.assertEqual(
                    (rejected.status, rejected.reason),
                    ("rejected", "missing_daily_price_limit"),
                )
                self.assertEqual(broker.positions["000001.SZ"].quantity, 100)
        closed = broker.execute(
            _order("sell"), _bar(up_limit=None), matched_at=MATCHED_AT, raw_price=10.0
        )
        self.assertEqual(closed.status, "filled")
        self.assertNotIn("000001.SZ", broker.positions)

    def test_insufficient_cash_rejects_instead_of_partially_filling(self) -> None:
        # The cash buys one of the two lots ordered.
        broker = _broker(initial_cash=1_500.0, min_commission_cny=0, slippage_bps=0)
        rejected = broker.execute(
            _order(quantity=200), _bar(), matched_at=MATCHED_AT, raw_price=10.0
        )
        self.assertEqual((rejected.status, rejected.reason), ("rejected", "insufficient_cash"))
        self.assertEqual(broker.cash, 1_500.0)
        self.assertEqual(broker.positions, {})
        # A rejection moves no money and is counted apart from the fills.
        stats = _run_stats(broker)
        self.assertEqual(stats["turnover"], 0.0)
        self.assertEqual(stats["fees_paid"], 0.0)
        self.assertEqual(stats["reject_counts"], {"insufficient_cash": 1})

    def test_execute_before_open_day_fails_fast(self) -> None:
        broker = DailyBroker(BrokerProfile())
        with self.assertRaisesRegex(RuntimeError, "open_day"):
            broker.execute(_order(), _bar(), matched_at=MATCHED_AT, raw_price=10.0)


# Real bars of the research release (normalized: CNY/share, shares, CNY).
# 600000.SH on 2024-08-01 and 2024-08-02, two ordinary days.
ORDINARY = {
    "open": 8.40, "high": 8.61, "low": 8.34, "close": 8.57, "pre_close": 8.40, "vol": 54_560_150.0,
    "amount": 464_982_610.0, "up_limit": 9.24, "down_limit": 7.56, "is_suspended": False,
}
GAPPED = {
    "open": 8.56, "high": 8.60, "low": 8.40, "close": 8.47, "pre_close": 8.57, "vol": 31_361_531.0,
    "amount": 266_363_129.0, "up_limit": 9.43, "down_limit": 7.71, "is_suspended": False,
}
# 600192.SH on 2024-08-07: opened at the upper limit, traded a tick below it, closed on it.
OPENED_AT_LIMIT = {
    "open": 4.98, "high": 4.98, "low": 4.96, "close": 4.98, "pre_close": 4.53, "vol": 27_912_028.0,
    "amount": 139_001_094.0, "up_limit": 4.98, "down_limit": 4.08, "is_suspended": False,
}
# 600579.SH and 600711.SH on 2024-08-01: locked at the upper and the lower limit all day.
LOCKED_UP = {
    "open": 5.73, "high": 5.73, "low": 5.73, "close": 5.73, "pre_close": 5.21, "vol": 3_050_300.0,
    "amount": 17_478_219.0, "up_limit": 5.73, "down_limit": 4.69, "is_suspended": False,
}
LOCKED_DOWN = {
    "open": 4.52, "high": 4.52, "low": 4.52, "close": 4.52, "pre_close": 4.76, "vol": 5_236_000.0,
    "amount": 23_666_720.0, "up_limit": 5.00, "down_limit": 4.52, "is_suspended": False,
}
BUY_SLIP, SELL_SLIP = 1.0005, 0.9995


def _session_fill(
    bar: dict[str, object], action: str, session: str | None, limit_price: float | None = None
) -> tuple[str, str | None, float | None]:
    """One order of ``session`` against ``bar`` at the default 5 bp slippage,
    priced as the replay prices it; a sale sells a holding bought earlier."""

    at = MATCHED_AT.replace(hour=15, minute=0) if session == "close" else MATCHED_AT
    order = StrategyOrder("600000.SH", action, 100, at, session=session, limit_price=limit_price)
    broker = _broker(initial_cash=1_000_000)
    if action == "sell":
        broker.positions["600000.SH"] = Position("600000.SH", 100, 100, 5.0, 5.0)
    raw_price = session_price(order, bar) if session else bar["open"]
    execution = broker.execute(order, bar, matched_at=at, raw_price=raw_price)
    if execution.status == "filled":
        assert (execution.session, execution.limit_price) == (session, limit_price)
    return execution.status, execution.reason, execution.price


class ExecutionSessionTest(unittest.TestCase):
    """The README's execution sessions, on real bars and both sides."""

    def test_each_session_fills_at_its_own_price_plus_slippage(self) -> None:
        vwap = 464_982_610.0 / 54_560_150.0
        self.assertTrue(ORDINARY["low"] < vwap < ORDINARY["high"])
        for action, slip in (("buy", BUY_SLIP), ("sell", SELL_SLIP)):
            for session, base in (("open", 8.40), ("close", 8.57), ("intraday", vwap)):
                status, reason, price = _session_fill(ORDINARY, action, session)
                self.assertEqual((status, reason), ("filled", None), (action, session))
                self.assertAlmostEqual(price, base * slip, places=12)

    def test_the_adverse_limit_leaves_each_session_unfilled_by_its_own_rule(self) -> None:
        # An auction price on the limit does not fill a buy, and the reason
        # names the session's rule; an order without a session keeps its own.
        for session in ("open", "close"):
            self.assertEqual(_session_fill(OPENED_AT_LIMIT, "buy", session)[:2], ("rejected", "unfilled_price_limit"))
        self.assertEqual(_session_fill(OPENED_AT_LIMIT, "buy", None)[:2], ("rejected", "daily_price_limit"))
        # The day traded below the limit, so the average-price buy fills, its
        # slipped price (4.98 * 1.0005) held at the limit.
        self.assertEqual(_session_fill(OPENED_AT_LIMIT, "buy", "intraday"), ("filled", None, 4.98))
        # So is a limit buy above the band, which meets the open.
        self.assertEqual(_session_fill(OPENED_AT_LIMIT, "buy", "intraday", 5.10), ("filled", None, 4.98))
        # A day locked at the limit fills nothing on the side it locks out,
        # limit order or not, and fills the other side.
        self.assertEqual(_session_fill(LOCKED_UP, "buy", "intraday")[:2], ("rejected", "unfilled_locked"))
        self.assertEqual(_session_fill(LOCKED_UP, "buy", "intraday", 5.73)[:2], ("rejected", "unfilled_locked"))
        self.assertEqual(_session_fill(LOCKED_DOWN, "sell", "intraday")[:2], ("rejected", "unfilled_locked"))
        self.assertEqual(_session_fill(LOCKED_DOWN, "sell", "intraday", 4.52)[:2], ("rejected", "unfilled_locked"))
        status, _reason, price = _session_fill(LOCKED_UP, "sell", "intraday")
        self.assertEqual(status, "filled")
        self.assertAlmostEqual(price, 5.73 * SELL_SLIP, places=9)
        status, _reason, price = _session_fill(LOCKED_DOWN, "buy", "intraday")
        self.assertEqual(status, "filled")
        self.assertAlmostEqual(price, 4.52 * BUY_SLIP, places=9)

    def test_a_day_limit_order_pays_the_opens_slippage_up_to_its_limit(self) -> None:
        # GAPPED: open 8.56, high 8.60, low 8.40. A limit the open meets fills
        # at the open plus slippage, never beyond the limit; a passive limit not
        # met at the open requires strict trade-through beyond one full tick and
        # the slippage band (removing zero-slippage touch-of-low/high fills).
        cases = [
            ("buy", 8.60, 8.56 * BUY_SLIP),  # the open is below the limit
            ("buy", 8.56, 8.56),  # the open is on the limit
            ("buy", 8.45, 8.45),  # low 8.40 strictly trades through 8.45
            ("buy", 8.41, 8.41),  # low 8.40 strictly trades through 8.41 by 1 tick (> 5 bp)
            ("buy", 8.40, None),  # mere touch of low == 8.40 does NOT fill
            ("buy", 8.39, None),
            ("sell", 8.50, 8.56 * SELL_SLIP),  # the open is above the limit
            ("sell", 8.56, 8.56),
            ("sell", 8.58, 8.58),  # high 8.60 strictly trades through 8.58
            ("sell", 8.59, 8.59),  # high 8.60 strictly trades through 8.59 by 1 tick (> 5 bp)
            ("sell", 8.60, None),  # mere touch of high == 8.60 does NOT fill
            ("sell", 8.61, None),
        ]
        for action, limit, price in cases:
            status, reason, filled = _session_fill(GAPPED, action, "intraday", limit)
            if price is None:
                self.assertEqual((status, reason), ("rejected", "unfilled_limit"), (action, limit))
            else:
                self.assertEqual((status, reason), ("filled", None), (action, limit))
                self.assertAlmostEqual(filled, price, places=12, msg=(action, limit))
        # At 100 CNY the open's 5 bp slippage spans five ticks: a limit met at open caps open+slippage,
        # while a passive limit requires strict 5-tick adverse-selection trade-through.
        bar = {**GAPPED, "open": 100.0, "high": 101.0, "low": 99.0, "up_limit": 110.0, "down_limit": 90.0}
        self.assertEqual(_session_fill(bar, "buy", "intraday", 100.03), ("filled", None, 100.03))
        self.assertEqual(_session_fill(bar, "sell", "intraday", 99.97), ("filled", None, 99.97))
        shallow = {**bar, "low": 99.48, "high": 100.52}
        self.assertEqual(_session_fill(shallow, "buy", "intraday", 99.50)[:2], ("rejected", "unfilled_limit"))
        self.assertEqual(_session_fill(shallow, "sell", "intraday", 100.50)[:2], ("rejected", "unfilled_limit"))
        through = {**bar, "low": 99.45, "high": 100.55}
        self.assertEqual(_session_fill(through, "buy", "intraday", 99.50), ("filled", None, 99.50))
        self.assertEqual(_session_fill(through, "sell", "intraday", 100.50), ("filled", None, 100.50))

    def test_intraday_orders_enforce_ten_percent_bar_volume_participation_cap(self) -> None:
        thin_bar = {**GAPPED, "vol": 2_000.0, "amount": 17_120.0}
        # 200 shares == 10% of 2,000 shares -> fills; 300 shares == 15% -> rejected as unfilled_volume_cap.
        at = MATCHED_AT
        broker_ok = _broker(initial_cash=1_000_000)
        ok_order = StrategyOrder("600000.SH", "buy", 200, at, session="intraday", limit_price=8.45)
        ok_exec = broker_ok.execute(ok_order, thin_bar, matched_at=at, raw_price=session_price(ok_order, thin_bar))
        self.assertEqual((ok_exec.status, ok_exec.reason), ("filled", None))

        broker_cap = _broker(initial_cash=1_000_000)
        big_order = StrategyOrder("600000.SH", "buy", 300, at, session="intraday", limit_price=8.45)
        cap_exec = broker_cap.execute(big_order, thin_bar, matched_at=at, raw_price=session_price(big_order, thin_bar))
        self.assertEqual((cap_exec.status, cap_exec.reason), ("rejected", "unfilled_volume_cap"))

        vwap_big = StrategyOrder("600000.SH", "buy", 300, at, session="intraday")
        vwap_exec = broker_cap.execute(vwap_big, thin_bar, matched_at=at, raw_price=session_price(vwap_big, thin_bar))
        self.assertEqual((vwap_exec.status, vwap_exec.reason), ("rejected", "unfilled_volume_cap"))

    def test_a_session_order_without_its_bar_fields_misses_its_price(self) -> None:
        bar = {key: value for key, value in ORDINARY.items() if key not in ("amount", "high")}
        self.assertEqual(_session_fill(bar, "buy", "intraday")[:2], ("rejected", "missing_execution_price"))
        self.assertEqual(
            _session_fill(dict(bar, amount=1.0), "buy", "intraday")[:2], ("rejected", "missing_execution_price")
        )


class BuyLotLadderTest(unittest.TestCase):
    def test_main_board_requires_whole_lots(self) -> None:
        validate_buy_lot(200, "000001.SZ")
        with self.assertRaisesRegex(ValueError, f"multiple of {LOT_SIZE}"):
            validate_buy_lot(150, "000001.SZ")

    def test_star_market_minimum_then_one_share_increment(self) -> None:
        validate_buy_lot(STAR_MIN_LOT_SIZE, "688001.SH")
        validate_buy_lot(STAR_MIN_LOT_SIZE + 1, "688001.SH")
        with self.assertRaisesRegex(ValueError, "at least 200"):
            validate_buy_lot(199, "688001.SH")

    def test_bse_minimum_then_one_share_increment(self) -> None:
        validate_buy_lot(LOT_SIZE, "830000.BJ")
        validate_buy_lot(LOT_SIZE + 1, "830000.BJ")
        with self.assertRaisesRegex(ValueError, "at least 100"):
            validate_buy_lot(99, "830000.BJ")

    def test_invalid_buy_lot_rejects_at_the_broker(self) -> None:
        broker = _broker()
        rejected = broker.execute(
            _order(quantity=150), _bar(), matched_at=MATCHED_AT, raw_price=10.0
        )
        self.assertEqual((rejected.status, rejected.reason), ("rejected", "invalid_buy_lot"))

    def test_odd_lot_tail_must_exit_in_one_declaration(self) -> None:
        # 零股必须一次性申报卖出: corporate actions legitimately create odd
        # positions, so reduces cannot reuse the strict buy ladder.
        self.assertIsNone(reduce_amount_reject(100, 150, "000001.SZ"))
        self.assertIsNone(reduce_amount_reject(150, 150, "000001.SZ"))
        # The 50-share tail of a 150-share holding may be declared on its own.
        self.assertIsNone(reduce_amount_reject(50, 150, "000001.SZ"))
        # A sub-lot slice of a whole-lot holding has no odd tail to carry.
        self.assertEqual(reduce_amount_reject(50, 200, "000001.SZ"), "amount_below_lot_size")
        self.assertEqual(reduce_amount_reject(120, 150, "000001.SZ"), "amount_not_lot_aligned")
        # A whole odd position below the board minimum is exitable in full.
        self.assertIsNone(reduce_amount_reject(50, 50, "688001.SH"))
        self.assertEqual(reduce_amount_reject(50, 150, "688001.SH"), "amount_below_lot_size")
        self.assertIsNone(reduce_amount_reject(50, 50, "830000.BJ"))


class BrokerProfileCostTest(unittest.TestCase):
    def test_slippage_is_directional(self) -> None:
        profile = BrokerProfile(slippage_bps=10.0)
        self.assertAlmostEqual(profile.fill_price(100.0, action="buy"), 100.1)
        self.assertAlmostEqual(profile.fill_price(100.0, action="sell"), 99.9)
        for bad in (0.0, -1.0, float("nan"), float("inf")):
            with self.subTest(price=bad), self.assertRaises(ValueError):
                profile.fill_price(bad, action="buy")

    def test_commission_has_a_minimum_and_transfer_fee_applies_both_sides(self) -> None:
        profile = BrokerProfile(commission_bps=1.0, min_commission_cny=5.0, transfer_fee_bps=0.1)
        self.assertAlmostEqual(profile.commission(1_000.0), 5.0)  # minimum wins
        self.assertAlmostEqual(profile.commission(100_000.0), 10.0)
        self.assertAlmostEqual(profile.transfer_fee(100_000.0), 1.0)
        self.assertAlmostEqual(profile.trade_fee(100_000.0), 11.0)
        buy_fee, buy_duty = profile.fees(100_000.0, action="buy", trade_date="20260105")
        self.assertAlmostEqual(buy_fee, 11.0)
        self.assertEqual(buy_duty, 0.0)  # 印花税 sell-side only

    def test_broker_prices_the_duty_from_the_trading_day(self) -> None:
        for trade_date, expected in (("20230825", 100.0), ("20230828", 50.0)):
            with self.subTest(trade_date=trade_date):
                broker = DailyBroker(
                    BrokerProfile(initial_cash=1_000_000, slippage_bps=0, min_commission_cny=0)
                )
                broker.open_day(trade_date, {})
                broker.execute(
                    _order(quantity=10_000), _bar(up_limit=99.0), matched_at=MATCHED_AT, raw_price=10.0
                )
                broker.open_day(trade_date, {})
                broker.positions["000001.SZ"].available_quantity = 10_000
                sold = broker.execute(
                    _order("sell", quantity=10_000),
                    _bar(down_limit=1.0),
                    matched_at=MATCHED_AT,
                    raw_price=10.0,
                )
                self.assertEqual(sold.status, "filled")
                self.assertAlmostEqual(sold.stamp_duty, expected)

    def test_fees_reject_a_non_positive_or_non_finite_notional(self) -> None:
        profile = BrokerProfile()
        for bad in (0.0, -1.0, float("nan")):
            with self.subTest(notional=bad), self.assertRaises(ValueError):
                profile.fees(bad, action="buy", trade_date="20260105")


class BrokerProfileValidationTest(unittest.TestCase):
    def test_the_record_round_trips_and_refuses_another_key_set(self) -> None:
        for profile in (
            BrokerProfile(
                initial_cash=250_000.0,
                commission_bps=2.5,
                min_commission_cny=1.0,
                transfer_fee_bps=0.2,
                slippage_bps=3.0,
                max_total_holdings=5,
                max_single_name_weight=0.2,
                dividend_tax=True,
            ),
            BrokerProfile(permitted_boards=("gem", "main")),
        ):
            with self.subTest(profile=profile):
                record = json.loads(json.dumps(profile.to_record()))
                self.assertEqual(BrokerProfile.from_record(record), profile)
                self.assertEqual(set(record), {item.name for item in fields(BrokerProfile)})
                # The Agent is told which cost profile it is authored against.
                self.assertEqual(
                    (record["profile_id"], record["source"]),
                    ("gjzq_cash", "docs/ENVIRONMENT_DESIGN.md §3.4"),
                )
        record = BrokerProfile().to_record()
        with self.assertRaisesRegex(ValueError, "unknown keys \\['stamp_duty_cutover_date'\\]"):
            BrokerProfile.from_record({**record, "stamp_duty_cutover_date": STAMP_DUTY_CUTOVER})
        del record["dividend_tax"]
        with self.assertRaisesRegex(ValueError, "missing keys \\['dividend_tax'\\]"):
            BrokerProfile.from_record(record)

    def test_initial_cash_must_be_a_positive_finite_number(self) -> None:
        for value in (0, -1.0, float("nan"), float("inf"), True):
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, "initial_cash"):
                BrokerProfile(initial_cash=value)

    def test_cost_fields_reject_negatives_booleans_and_non_finite_values(self) -> None:
        for name in (
            "commission_bps", "min_commission_cny", "stamp_duty_sell_bps_before_cutover",
            "stamp_duty_sell_bps_from_cutover", "transfer_fee_bps", "slippage_bps",
        ):
            for value in (-1.0, float("nan"), float("inf"), True):
                with self.subTest(field=name, value=value), self.assertRaisesRegex(ValueError, name):
                    BrokerProfile(**{name: value})

    def test_default_profile_matches_the_documented_a_share_costs(self) -> None:
        profile = BrokerProfile()
        self.assertEqual(profile.commission_bps, 1.0)
        self.assertEqual(profile.min_commission_cny, 5.0)
        self.assertEqual(profile.slippage_bps, 5.0)
        self.assertEqual(profile.transfer_fee_bps, 0.1)
        self.assertEqual(profile.stamp_duty_sell_bps_before_cutover, 10.0)
        self.assertEqual(profile.stamp_duty_sell_bps_from_cutover, 5.0)


class BrokerAccountingTest(unittest.TestCase):
    def test_cash_position_and_cost_accounting_are_consistent_after_a_round_trip(self) -> None:
        broker = _broker(initial_cash=100_000, min_commission_cny=0, slippage_bps=0, transfer_fee_bps=0)
        bought = broker.execute(_order(), _bar(), matched_at=MATCHED_AT, raw_price=10.0)
        commission = 1_000.0 * 1.0 / 10_000.0
        self.assertAlmostEqual(bought.commission, commission)
        self.assertAlmostEqual(broker.cash, 100_000 - 1_000.0 - commission)
        broker.open_day("20260106", {"000001.SZ": _bar()})
        sold = broker.execute(_order("sell"), _bar(), matched_at=MATCHED_AT, raw_price=10.0)
        self.assertAlmostEqual(sold.stamp_duty, 1_000.0 * 5.0 / 10_000.0)
        self.assertAlmostEqual(
            broker.cash, 100_000 - 2 * commission - sold.stamp_duty, places=6
        )
        stats = _run_stats(broker)
        self.assertAlmostEqual(stats["turnover"], 2_000.0 / 100_000)
        self.assertAlmostEqual(stats["fees_paid"], 2 * commission)
        self.assertAlmostEqual(stats["stamp_duty_paid"], sold.stamp_duty)

    def test_equity_marks_to_the_latest_visible_close(self) -> None:
        broker = _broker(initial_cash=100_000, min_commission_cny=0, slippage_bps=0, transfer_fee_bps=0)
        broker.execute(_order(), _bar(), matched_at=MATCHED_AT, raw_price=10.0)
        broker.mark({"000001.SZ": _bar(close=12.0)})
        self.assertAlmostEqual(broker.positions["000001.SZ"].last_price, 12.0)
        self.assertAlmostEqual(broker.equity(), broker.cash + 100 * 12.0)
        self.assertTrue(math.isfinite(broker.equity()))

    def test_account_snapshot_exposes_cash_and_quantities_only(self) -> None:
        broker = _broker(initial_cash=100_000, min_commission_cny=0, slippage_bps=0)
        broker.execute(_order(), _bar(), matched_at=MATCHED_AT, raw_price=10.0)
        cash, positions = broker.account_snapshot()
        self.assertAlmostEqual(cash, broker.cash)
        self.assertEqual(positions, {"000001.SZ": 100})


class BrokerCorporateActionTest(unittest.TestCase):
    """Ex-dates are settled from the exchange's reference price (``pre_close``).

    A held name whose ``pre_close`` falls below its last close by more than the
    cash dividend is reset so the account is worth at ``pre_close`` exactly
    what it was worth at the last close: the cash dividend is credited, the
    share count follows the reset, fractional shares are paid in cash, and
    created shares stay locked until the next day. A cash dividend alone keeps
    every share and credits the declared cash. Without this, every bonus issue
    read as a loss and every cash dividend vanished.
    """

    def _holding(self, quantity: int = 1000) -> DailyBroker:
        broker = _broker(initial_cash=100_000, min_commission_cny=0, slippage_bps=0, transfer_fee_bps=0)
        filled = broker.execute(_order(quantity=quantity), _bar(), matched_at=MATCHED_AT, raw_price=10.0)
        self.assertEqual(filled.status, "filled")
        broker.mark({"000001.SZ": _bar(close=10.0)})
        return broker

    def test_bonus_issue_with_a_cash_dividend_preserves_equity_at_pre_close(self) -> None:
        # 10 送 10 plus 0.5 CNY cash: pre_close = (10 - 0.5) / 2 = 4.75.
        broker = self._holding(1000)
        cash_before, equity_before = broker.cash, broker.equity()
        broker.open_day("20260106", {"000001.SZ": _bar(pre_close=4.75)}, distributions={"000001.SZ": Distribution(cash_per_share=0.5)})
        position = broker.positions["000001.SZ"]
        self.assertEqual(position.quantity, 2000)
        self.assertAlmostEqual(broker.cash, cash_before + 0.5 * 1000)
        self.assertAlmostEqual(position.last_price, 4.75)
        self.assertAlmostEqual(broker.equity(), equity_before, places=6)
        self.assertAlmostEqual(broker.cash + 2000 * 4.75, equity_before, places=6)
        [action] = broker.corporate_actions
        self.assertEqual(
            (action.trade_date, action.symbol, action.quantity_before, action.quantity_after),
            ("20260106", "000001.SZ", 1000, 2000),
        )
        self.assertAlmostEqual(action.cash_credit, 500.0)
        self.assertEqual(action.cash_per_share, 0.5)

    def test_created_shares_are_locked_until_the_next_day(self) -> None:
        broker = self._holding(1000)
        broker.open_day("20260106", {"000001.SZ": _bar(pre_close=4.75)}, distributions={"000001.SZ": Distribution(cash_per_share=0.5)})
        self.assertEqual(broker.positions["000001.SZ"].available_quantity, 1000)
        ex_day = _bar(pre_close=4.75, up_limit=5.2, down_limit=4.3)
        blocked = broker.execute(_order("sell", quantity=2000), ex_day, matched_at=MATCHED_AT, raw_price=4.8)
        self.assertEqual((blocked.status, blocked.reason), ("rejected", "insufficient_available_position"))
        allowed = broker.execute(_order("sell", quantity=1000), ex_day, matched_at=MATCHED_AT, raw_price=4.8)
        self.assertEqual(allowed.status, "filled")
        self.assertEqual(broker.positions["000001.SZ"].quantity, 1000)
        broker.open_day("20260107", {"000001.SZ": _bar(pre_close=4.8)})
        self.assertEqual(broker.positions["000001.SZ"].available_quantity, 1000)

    def test_realized_pnl_after_an_ex_date_closes_the_cash_loop(self) -> None:
        # The basis carries into the new share count and the payout reduces
        # it, so selling everything realizes exactly the account's cash change.
        broker = _broker(initial_cash=100_000, slippage_bps=0)
        broker.execute(_order(quantity=1000), _bar(), matched_at=MATCHED_AT, raw_price=10.0)
        broker.mark({"000001.SZ": _bar(close=10.0)})
        broker.open_day("20260106", {"000001.SZ": _bar(pre_close=4.75)}, distributions={"000001.SZ": Distribution(cash_per_share=0.5)})
        broker.open_day("20260107", {"000001.SZ": _bar(pre_close=4.75)})
        sold = broker.execute(
            _order("sell", quantity=2000),
            _bar(pre_close=4.75, up_limit=5.2, down_limit=4.3),
            matched_at=MATCHED_AT,
            raw_price=5.0,
        )
        self.assertEqual(sold.status, "filled")
        self.assertNotIn("000001.SZ", broker.positions)
        self.assertAlmostEqual(sold.realized_pnl, broker.cash - 100_000, places=6)

    def test_a_rounded_pure_cash_dividend_keeps_every_share(self) -> None:
        # Quoted references: 12.34 - 0.25 = 12.09 exactly, and 12.34 - 0.123 =
        # 12.217 quoted as 12.22. Flooring a price-derived multiplier would
        # read the second as 0.99975 and pay one share out as cash.
        for cash, pre_close in ((0.25, 12.09), (0.123, 12.22)):
            with self.subTest(cash=cash):
                broker = self._holding(1000)
                broker.mark({"000001.SZ": _bar(close=12.34)})
                cash_before = broker.cash
                broker.open_day("20260106", {"000001.SZ": _bar(pre_close=pre_close)}, distributions={"000001.SZ": Distribution(cash_per_share=cash)})
                position = broker.positions["000001.SZ"]
                self.assertEqual(position.quantity, 1000)
                self.assertAlmostEqual(broker.cash, cash_before + 1000 * cash)
                self.assertAlmostEqual(position.last_price, pre_close)
                [action] = broker.corporate_actions
                self.assertEqual((action.quantity_before, action.quantity_after), (1000, 1000))

    def test_a_cash_adjusted_reference_that_still_implies_a_bonus_floors(self) -> None:
        # 10 送 3 with 0.25 cash: (12.35 - 0.25) / 1.3 = 9.3077 quoted as 9.31,
        # so the exchange's own reset implies 1299.68 shares: 1299 whole ones
        # and the rest, with the dividend, paid in cash.
        broker = self._holding(1000)
        broker.mark({"000001.SZ": _bar(close=12.35)})
        cash_before = broker.cash
        broker.open_day("20260106", {"000001.SZ": _bar(pre_close=9.31)}, distributions={"000001.SZ": Distribution(cash_per_share=0.25)})
        position = broker.positions["000001.SZ"]
        self.assertEqual(position.quantity, 1299)
        self.assertAlmostEqual(broker.cash, cash_before + 1000 * 12.35 - 1299 * 9.31, places=6)
        self.assertAlmostEqual(broker.cash + 1299 * 9.31, cash_before + 1000 * 12.35, places=6)

    def test_a_reset_smaller_than_the_cash_dividend_keeps_every_share(self) -> None:
        # 000538.SZ on 20210607: the table's gross cash is 3.90 but the
        # exchange reset 127.27 to 123.42, a 3.85 gap quoted on a virtual
        # per-share amount. The price-derived multiplier 0.99959 once floored
        # 100 shares to 99 and raised on a one-share holding; both now keep
        # their shares and are paid the declared cash.
        for quantity in (1, 100):
            with self.subTest(quantity=quantity):
                broker = _broker(initial_cash=100_000)
                broker.positions["000538.SZ"] = Position("000538.SZ", quantity, quantity, 127.27, 127.27)
                cash_before = broker.cash
                broker.open_day("20210607", {"000538.SZ": _bar(pre_close=123.42)}, distributions={"000538.SZ": Distribution(cash_per_share=3.9)})
                position = broker.positions["000538.SZ"]
                self.assertEqual((position.quantity, position.available_quantity), (quantity, quantity))
                self.assertAlmostEqual(broker.cash, cash_before + quantity * 3.9, places=6)
                self.assertAlmostEqual(position.last_price, 123.42)
                self.assertAlmostEqual(position.average_cost, 127.27 - 3.9, places=6)
                [action] = broker.corporate_actions
                self.assertEqual((action.quantity_before, action.quantity_after), (quantity, quantity))
                self.assertAlmostEqual(action.cash_credit, quantity * 3.9, places=6)
        # A bonus issue on the same name still moves the share count: 10 送 3
        # with the same 3.90 cash resets 127.27 to (127.27 - 3.9) / 1.3 = 94.90.
        broker = _broker(initial_cash=100_000)
        broker.positions["000538.SZ"] = Position("000538.SZ", 100, 100, 127.27, 127.27)
        cash_before = broker.cash
        broker.open_day("20210607", {"000538.SZ": _bar(pre_close=94.9)}, distributions={"000538.SZ": Distribution(cash_per_share=3.9)})
        position = broker.positions["000538.SZ"]
        self.assertEqual((position.quantity, position.available_quantity), (130, 100))
        self.assertAlmostEqual(broker.cash, cash_before + 390.0, places=6)
        self.assertAlmostEqual(broker.cash + 130 * 94.9, cash_before + 100 * 127.27, places=6)

    def test_a_day_without_a_reset_changes_nothing(self) -> None:
        broker = self._holding(1000)
        cash_before = broker.cash
        for day, pre_close in (
            ("20260106", 10.0),
            ("20260107", 10.0 + EX_DATE_PRICE_TOLERANCE),
            ("20260108", 10.0 - EX_DATE_PRICE_TOLERANCE),
        ):
            with self.subTest(pre_close=pre_close):
                broker.open_day(day, {"000001.SZ": _bar(pre_close=pre_close)})
                self.assertEqual(broker.positions["000001.SZ"].quantity, 1000)
                self.assertEqual(broker.cash, cash_before)
        self.assertEqual(broker.corporate_actions, [])

    def test_a_recorded_dividend_without_a_reset_credits_only_the_cash(self) -> None:
        broker = self._holding(1000)
        cash_before = broker.cash
        broker.open_day("20260106", {"000001.SZ": _bar(pre_close=10.0)}, distributions={"000001.SZ": Distribution(cash_per_share=0.2)})
        self.assertEqual(broker.positions["000001.SZ"].quantity, 1000)
        self.assertAlmostEqual(broker.cash, cash_before + 200.0)
        self.assertEqual(broker.corporate_actions[0].quantity_after, 1000)

    def test_fractional_shares_are_paid_out_in_cash(self) -> None:
        # 10 转 5 on 100 shares: the exchange rounds 10 / 1.5 to 6.67, so the
        # implied 149.925 shares become 149 whole shares plus their cash value.
        broker = self._holding(100)
        equity_before = broker.equity()
        broker.open_day("20260106", {"000001.SZ": _bar(pre_close=6.67)})
        position = broker.positions["000001.SZ"]
        self.assertEqual(position.quantity, 149)
        [action] = broker.corporate_actions
        self.assertAlmostEqual(action.cash_credit, 100 * 10.0 - 149 * 6.67, places=6)
        self.assertGreater(action.cash_credit, 0.0)
        self.assertAlmostEqual(broker.cash + 149 * 6.67, equity_before, places=6)

    def test_a_held_name_without_pre_close_fails_fast(self) -> None:
        for label, bar in (
            ("missing_key", {key: value for key, value in _bar().items() if key != "pre_close"}),
            ("none", _bar(pre_close=None)),
            ("nan", _bar(pre_close=float("nan"))),
            ("zero", _bar(pre_close=0.0)),
        ):
            with self.subTest(pre_close=label):
                broker = self._holding(1000)
                with self.assertRaisesRegex(ValueError, "pre_close"):
                    broker.open_day("20260106", {"000001.SZ": bar})
        # A name with no bar at all today (suspended) is simply carried.
        broker = self._holding(1000)
        broker.open_day("20260106", {})
        self.assertEqual(broker.positions["000001.SZ"].quantity, 1000)

    def test_an_impossible_reset_fails_fast(self) -> None:
        broker = self._holding(1000)
        with self.assertRaisesRegex(ValueError, "share multiplier"):
            broker.open_day("20260106", {"000001.SZ": _bar(pre_close=4.75)}, distributions={"000001.SZ": Distribution(cash_per_share=12.0)})
        broker = self._holding(1000)
        with self.assertRaisesRegex(ValueError, "cash dividend"):
            broker.open_day("20260106", {"000001.SZ": _bar(pre_close=4.75)}, distributions={"000001.SZ": Distribution(cash_per_share=float("nan"))})


class PositionCapTest(unittest.TestCase):
    """``max_total_holdings`` and ``max_single_name_weight`` are risk limits,
    not advisory settings: an order that breaches one is rejected outright."""

    def test_total_holdings_cap_blocks_a_new_name_but_not_a_top_up(self) -> None:
        broker = _broker(initial_cash=1_000_000, min_commission_cny=0, slippage_bps=0,
                         max_total_holdings=1)
        first = broker.execute(_order(), _bar(), matched_at=MATCHED_AT, raw_price=10.0)
        self.assertEqual(first.status, "filled")
        second = broker.execute(
            _order(symbol="600000.SH"), _bar(), matched_at=MATCHED_AT, raw_price=10.0
        )
        self.assertEqual((second.status, second.reason), ("rejected", "max_holdings_reached"))
        # Adding to an existing holding does not open a new name.
        top_up = broker.execute(_order(), _bar(), matched_at=MATCHED_AT, raw_price=10.0)
        self.assertEqual(top_up.status, "filled")
        self.assertEqual(_run_stats(broker)["reject_counts"], {"max_holdings_reached": 1})

    def test_single_name_weight_cap_measures_against_initial_equity(self) -> None:
        # 200 shares at 10.0 = 2 000 notional; the cap is 0.001 * 1e6 = 1 000.
        broker = _broker(initial_cash=1_000_000, min_commission_cny=0, slippage_bps=0,
                         max_single_name_weight=0.001)
        rejected = broker.execute(
            _order(quantity=200), _bar(), matched_at=MATCHED_AT, raw_price=10.0
        )
        self.assertEqual((rejected.status, rejected.reason), ("rejected", "single_name_weight_cap"))
        # 100 shares = 1 000 notional sits exactly on the cap and fills.
        allowed = broker.execute(_order(), _bar(), matched_at=MATCHED_AT, raw_price=10.0)
        self.assertEqual(allowed.status, "filled")
        # A further lot would breach it, counting what is already held.
        breach = broker.execute(_order(), _bar(), matched_at=MATCHED_AT, raw_price=10.0)
        self.assertEqual(breach.reason, "single_name_weight_cap")

    def test_the_caps_are_off_by_default(self) -> None:
        profile = BrokerProfile()
        self.assertIsNone(profile.max_total_holdings)
        self.assertIsNone(profile.max_single_name_weight)
        broker = _broker(initial_cash=1_000_000, min_commission_cny=0, slippage_bps=0)
        for symbol in ("000001.SZ", "600000.SH", "000002.SZ"):
            filled = broker.execute(
                _order(symbol=symbol), _bar(), matched_at=MATCHED_AT, raw_price=10.0
            )
            self.assertEqual(filled.status, "filled", symbol)

    def test_cap_values_are_validated_at_construction(self) -> None:
        for value in (0, -1, 1.5, True):
            with self.subTest(max_total_holdings=value):
                with self.assertRaisesRegex(ValueError, "max_total_holdings"):
                    BrokerProfile(max_total_holdings=value)
        for value in (0.0, -0.1, float("nan"), float("inf"), True):
            with self.subTest(max_single_name_weight=value):
                with self.assertRaisesRegex(ValueError, "max_single_name_weight"):
                    BrokerProfile(max_single_name_weight=value)
