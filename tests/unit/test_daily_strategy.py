from __future__ import annotations

from collections.abc import Mapping
from datetime import datetime
from pathlib import Path

import pandas as pd
import pytest

from autotrade.environment.broker import BrokerProfile
from autotrade.environment.replay import run_daily_replay
from autotrade.environment.replay.engine import BacktestError, StrategyDataView
from autotrade.environment.replay.market import DailyMarketData
from autotrade.environment.strategy import (
    CN_TZ,
    AccountSnapshot,
    StrategyContext,
    StrategyContractError,
    StrategySchedule,
    validate_order_payload,
)
from autotrade.environment.strategy_loader import (
    StrategyLoadError,
    load_strategy,
    validate_strategy_source,
)
from autotrade.pipelines import DailyStrategyPipeline, StrategyExperimentConfig

# The optional fit(context) half of the strategy ABI: it may only write under
# context.state_dir and read the frozen models tree. The replay gives it a
# state directory of its own; a backend mounts the models tree through its
# executor factory.
FIT_STRATEGY = """import numpy as np

REFIT_PERIOD = "day"


def fit(context):
    np.save(
        context.state_dir + "/fitted_on.npy",
        np.array([int(context.inference_at.strftime("%Y%m%d"))]),
    )


def generate_orders(context):
    fitted_on = int(np.load(context.state_dir + "/fitted_on.npy")[0])
    lot = int(np.load(context.models_dir + "/lot.npy")[0])
    return [{
        "symbol": "000001.SZ",
        "action": "buy",
        "quantity": lot,
        "execute_at": context.inference_at.strftime("%Y-%m-%dT09:30:00+08:00"),
        "fitted_on": fitted_on,
    }]
"""


def _daily() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "trade_date": "20260102",
                "symbol": "000001.SZ",
                "open": 10.0,
                "close": 11.0,
                "pre_close": 9.5,
                "up_limit": 12.0,
                "down_limit": 8.0,
            },
            {
                "trade_date": "20260105",
                "symbol": "000001.SZ",
                "open": 12.0,
                "close": 13.0,
                "pre_close": 11.0,
                "up_limit": 14.4,
                "down_limit": 9.6,
            },
        ]
    )


@pytest.mark.parametrize(
    ("period", "current", "previous", "expected"),
    [
        ("day", "20260202", "20260130", True),
        ("month", "20260202", "20260130", True),
        ("month", "20260203", "20260202", False),
        ("quarter", "20260401", "20260331", True),
        ("quarter", "20260402", "20260401", False),
        ("year", "20260102", "20251231", True),
        ("year", "20260105", "20260102", False),
    ],
)
def test_schedule_runs_on_first_trading_day_of_period(period, current, previous, expected):
    schedule = StrategySchedule(period, "23:59")
    assert schedule.inference_time == "23:59"
    assert schedule.is_due(current, previous) is expected


def test_schedule_rejects_invalid_values():
    with pytest.raises(StrategyContractError, match="period"):
        StrategySchedule("week", "08:30")  # type: ignore[arg-type]
    with pytest.raises(StrategyContractError, match="HH:MM"):
        StrategySchedule("day", "24:00")


def test_order_json_contract_rejects_invalid_and_pre_inference_orders():
    inference = datetime(2026, 1, 2, 8, 30, tzinfo=CN_TZ)
    valid = {
        "symbol": "000001.SZ",
        "action": "buy",
        "quantity": 100,
        "execute_at": "2026-01-02T09:30:00+08:00",
    }
    assert validate_order_payload([valid], inference_at=inference)[0].symbol == "000001.SZ"
    for update, message in (
        ({"action": "hold"}, "action"),
        ({"quantity": 0}, "positive integer"),
        ({"quantity": True}, "positive integer"),
        ({"execute_at": "2026-01-02T08:29:00+08:00"}, "earlier"),
    ):
        with pytest.raises(StrategyContractError, match=message):
            validate_order_payload([{**valid, **update}], inference_at=inference)
    order = validate_order_payload([{**valid, "reason": "rebalance"}], inference_at=inference)[0]
    assert order.to_record()["reason"] == "rebalance"
    with pytest.raises(StrategyContractError, match="JSON array"):
        validate_order_payload({"orders": [valid]}, inference_at=inference)


def test_an_order_names_a_session_at_its_minute_and_a_limit_only_intraday():
    inference = datetime(2026, 1, 2, 8, 0, tzinfo=CN_TZ)
    at_open = {"symbol": "000001.SZ", "action": "buy", "quantity": 100, "execute_at": "2026-01-02T09:30:00+08:00"}
    at_close = {**at_open, "execute_at": "2026-01-02T15:00:00+08:00"}
    limited = {**at_open, "session": "intraday", "limit_price": 10.52, "reason": "dip"}
    for record in (
        {**at_open, "session": "open"}, {**at_close, "session": "close"}, {**at_open, "session": "intraday"}, limited
    ):
        [order] = validate_order_payload([record], inference_at=inference)
        assert order.to_record() == record
        assert "session" not in order.metadata and "limit_price" not in order.metadata
    # An order without them records exactly as before.
    assert validate_order_payload([at_open], inference_at=inference)[0].to_record() == at_open
    for record, message in (
        ({**at_open, "session": "auction"}, "open, close or intraday"),
        ({**at_open, "session": "close"}, "must be 15:00"),
        ({**at_close, "session": "intraday"}, "must be 09:30"),
        ({**at_open, "session": "open", "limit_price": 10.5}, "requires session intraday"),
        ({**at_open, "limit_price": 10.5}, "requires session intraday"),
        ({**limited, "limit_price": 10.525}, "whole 0.01 CNY ticks"),
        ({**limited, "limit_price": 0}, "positive"),
        ({**limited, "limit_price": True}, "positive"),
    ):
        with pytest.raises(StrategyContractError, match=message):
            validate_order_payload([record], inference_at=inference)


def test_session_orders_fill_from_their_own_bar_and_expire_with_their_day():
    """600000.SH on its real 2024-08-01 and 2024-08-02 bars: the day's
    average price, a limit the day never reached (gone the next day), a limit
    the open met (the open plus slippage), and a limit sale the high reached;
    each execution records its session."""

    daily = pd.DataFrame(
        [
            {"trade_date": "20240801", "symbol": "600000.SH", "open": 8.40, "high": 8.61, "low": 8.34,
             "close": 8.57, "pre_close": 8.40, "vol": 54_560_150.0, "amount": 464_982_610.0,
             "up_limit": 9.24, "down_limit": 7.56},
            {"trade_date": "20240802", "symbol": "600000.SH", "open": 8.56, "high": 8.60, "low": 8.40,
             "close": 8.47, "pre_close": 8.57, "vol": 31_361_531.0, "amount": 266_363_129.0,
             "up_limit": 9.43, "down_limit": 7.71},
        ]
    )

    def generate_orders(context):
        day = context.inference_at.strftime("%Y-%m-%dT09:30:00+08:00")
        if context.inference_at.day == 1:
            return [
                {"symbol": "600000.SH", "action": "buy", "quantity": 200, "execute_at": day, "session": "intraday"},
                {"symbol": "600000.SH", "action": "buy", "quantity": 100, "execute_at": day,
                 "session": "intraday", "limit_price": 8.30},
                {"symbol": "600000.SH", "action": "buy", "quantity": 100, "execute_at": day,
                 "session": "intraday", "limit_price": 8.45},
            ]
        return [{"symbol": "600000.SH", "action": "sell", "quantity": 300, "execute_at": day,
                 "session": "intraday", "limit_price": 8.58}]

    result = run_daily_replay(
        daily=daily,
        strategy=generate_orders,
        schedule=StrategySchedule("day", "08:00"),
        profile=BrokerProfile(initial_cash=100_000, slippage_bps=5),
    )
    assert [
        (row["matched_at"][:10], row["action"], row["session"], row.get("limit_price"), row["status"], row["reason"])
        for row in result.executions
    ] == [
        ("2024-08-01", "buy", "intraday", None, "filled", None),
        ("2024-08-01", "buy", "intraday", 8.30, "rejected", "unfilled_limit"),
        ("2024-08-01", "buy", "intraday", 8.45, "filled", None),
        ("2024-08-02", "sell", "intraday", 8.58, "filled", None),
    ]
    assert result.executions[0]["price"] == pytest.approx(464_982_610.0 / 54_560_150.0 * 1.0005, rel=1e-12)
    assert result.executions[2]["price"] == pytest.approx(8.40 * 1.0005, rel=1e-12)
    assert result.executions[3]["price"] == 8.58
    assert result.pending_orders == ()
    assert result.equity_curve[-1]["positions"] == {}


def test_daily_market_hides_rows_until_available_at():
    market = DailyMarketData(_daily())
    morning = datetime(2026, 1, 2, 8, 30, tzinfo=CN_TZ)
    evening = datetime(2026, 1, 2, 17, 30, tzinfo=CN_TZ)
    assert market.visible_at(morning) == ()
    first = market.visible_at(evening)
    complete = market.visible_at(datetime(2026, 1, 5, 17, 30, tzinfo=CN_TZ))
    assert [row["trade_date"] for row in first] == ["20260102"]
    assert [row["trade_date"] for row in complete] == ["20260102", "20260105"]
    assert first[0] is complete[0]  # visibility slices reuse the once-normalized record
    assert not hasattr(first[0], "available_at")
    assert not hasattr(complete, "max_available_at")
    agent_context = StrategyContext(
        inference_at=datetime(2026, 1, 5, 17, 30, tzinfo=CN_TZ),
        bars=complete,
        account=AccountSnapshot(cash=1000, positions={}),
    )
    assert type(agent_context.bars) is tuple
    assert isinstance(agent_context.bars[0], Mapping) and not isinstance(agent_context.bars[0], dict)
    with pytest.raises(TypeError):
        agent_context.bars[0]["close"] = 0.0  # type: ignore[index]
    assert not hasattr(agent_context.bars, "_table")
    for bars in (complete, complete[::-1]):
        with pytest.raises(StrategyContractError, match="not visible"):
            StrategyContext(
                inference_at=evening,
                bars=bars,
                account=AccountSnapshot(cash=1000, positions={}),
            )


def test_daily_market_normalizes_missing_scalars_to_strict_json_null():
    daily = _daily().iloc[:1].assign(up_limit=float("nan"))
    market = DailyMarketData(daily)
    evening = datetime(2026, 1, 2, 17, 30, tzinfo=CN_TZ)
    assert market.visible_at(evening)[0]["up_limit"] is None


def test_context_rejects_future_data_and_exposes_no_environment_handles():
    with pytest.raises(StrategyContractError, match="not visible"):
        StrategyContext(
            inference_at=datetime(2026, 1, 2, 8, 30, tzinfo=CN_TZ),
            bars=(
                {
                    "symbol": "000001.SZ",
                    "available_at": "2026-01-02T17:30:00+08:00",
                },
            ),
            account=AccountSnapshot(cash=1000, positions={}),
        )
    context = StrategyContext(
        inference_at=datetime(2026, 1, 2, 8, 30, tzinfo=CN_TZ),
        bars=(),
        account=AccountSnapshot(cash=1000, positions={}),
    )
    assert not hasattr(context, "broker")
    assert not hasattr(context, "shell")
    assert not hasattr(context, "web")
    # No strategy can reach a model.
    assert not hasattr(context, "nl")


def test_context_record_round_trip():
    inference_at = datetime(2026, 1, 2, 18, 0, tzinfo=CN_TZ)
    context = StrategyContext(
        inference_at=inference_at,
        bars=(
            {
                "symbol": "000001.SZ",
                "available_at": "2026-01-02T17:30:00+08:00",
                "close": 11.0,
            },
        ),
        account=AccountSnapshot(cash=1000, positions={"000001.SZ": 100}),
        snapshot_dir="/strategy-data/snapshot",
        asof_dir="/strategy-data/asof",
        asof_version="3",
    )
    record = context.to_record()
    restored = StrategyContext.from_record(record)
    assert restored.to_record() == record
    assert restored.snapshot_dir == "/strategy-data/snapshot"
    assert restored.asof_dir == "/strategy-data/asof"
    assert restored.asof_version == "3"
    with pytest.raises(StrategyContractError, match="unsupported fields"):
        StrategyContext.from_record({**record, "broker": {}})


def test_scheduled_replay_executes_orders_at_their_exact_requested_times_with_pit():
    observed: list[tuple[str, int]] = []

    def generate_orders(context):
        observed.append((context.inference_at.date().isoformat(), len(context.bars)))
        position = context.account.positions.get("000001.SZ", 0)
        action = "sell" if position else "buy"
        return [
            {
                "symbol": "000001.SZ",
                "action": action,
                "quantity": 100,
                "execute_at": context.inference_at.replace(
                    hour=10 if position else 9,
                    minute=0 if position else 30,
                ).isoformat(),
            }
        ]

    result = run_daily_replay(
        daily=_daily(),
        strategy=generate_orders,
        schedule=StrategySchedule("day", "08:30"),
        profile=BrokerProfile(initial_cash=10_000, min_commission_cny=0, slippage_bps=0),
        execution_price=lambda symbol, when: (
            12.5
            if symbol == "000001.SZ" and when.isoformat() == "2026-01-05T10:00:00+08:00"
            else None
        ),
    )
    assert observed == [("2026-01-02", 0), ("2026-01-05", 1)]
    assert [(row["action"], row["matched_at"][11:16], row["status"]) for row in result.executions] == [
        ("buy", "09:30", "filled"),
        ("sell", "10:00", "filled"),
    ]
    assert result.pending_orders == ()


def test_daily_replay_injects_read_only_pit_directory_references():
    observed = []

    def generate_orders(context):
        observed.append((context.snapshot_dir, context.asof_dir, context.asof_version))
        return []

    run_daily_replay(
        daily=_daily().iloc[:1],
        strategy=generate_orders,
        schedule=StrategySchedule("day", "08:30"),
        context_data=lambda _when: StrategyDataView("/snapshot", "/asof", "7"),
    )
    assert observed == [("/snapshot", "/asof", "7")]


def test_daily_replay_enforces_t_plus_one_and_buy_lots():
    def generate_orders(context):
        return [
            {
                "symbol": "000001.SZ",
                "action": "buy",
                "quantity": 50,
                "execute_at": "2026-01-02T09:30:00+08:00",
            },
            {
                "symbol": "000001.SZ",
                "action": "sell",
                "quantity": 50,
                "execute_at": "2026-01-02T15:00:00+08:00",
            },
        ]

    result = run_daily_replay(
        daily=_daily().iloc[:1],
        strategy=generate_orders,
        schedule=StrategySchedule("month", "08:30"),
    )
    assert [row["reason"] for row in result.executions] == [
        "invalid_buy_lot",
        "insufficient_available_position",
    ]


def test_order_without_an_exact_price_is_rejected_instead_of_shifted_to_an_event():
    calls = 0

    def generate_orders(context):
        nonlocal calls
        calls += 1
        if calls > 1:
            return []
        return [
            {
                "symbol": "000001.SZ",
                "action": "buy",
                "quantity": 100,
                "execute_at": context.inference_at.isoformat(),
            }
        ]

    result = run_daily_replay(
        daily=_daily(),
        strategy=generate_orders,
        schedule=StrategySchedule("day", "20:00"),
    )
    assert result.executions[0]["matched_at"].startswith("2026-01-02T20:00")
    assert result.executions[0]["status"] == "rejected"
    assert result.executions[0]["reason"] == "missing_execution_price"


def test_order_without_a_daily_bar_uses_the_missing_price_contract():
    def generate_orders(context):
        return [{
            "symbol": "000002.SZ",
            "action": "buy",
            "quantity": 100,
            "execute_at": context.inference_at.replace(hour=9, minute=30).isoformat(),
        }]

    result = run_daily_replay(
        daily=_daily().iloc[:1],
        strategy=generate_orders,
        schedule=StrategySchedule("day", "08:30"),
    )
    assert result.executions[0]["status"] == "rejected"
    assert result.executions[0]["reason"] == "missing_execution_price"


def test_strategy_loader_blocks_environment_and_network_modules(tmp_path: Path):
    with pytest.raises(StrategyLoadError, match="unsupported module"):
        validate_strategy_source("import requests\ndef generate_orders(context): return []")
    with pytest.raises(StrategyLoadError, match="forbidden builtin"):
        validate_strategy_source("def generate_orders(context):\n    open('x')\n    return []")
    with pytest.raises(StrategyLoadError, match="external I/O"):
        validate_strategy_source("import pandas as pd\ndef generate_orders(context): return pd.read_json('x')")
    validate_strategy_source(
        "import pandas as pd\ndef generate_orders(context):\n"
        "    pd.read_parquet(context.asof_dir + '/daily.parquet')\n    return []"
    )
    with pytest.raises(StrategyLoadError, match="absolute path literal to read_parquet"):
        validate_strategy_source(
            "import pandas as pd\ndef generate_orders(context):\n"
            "    pd.read_parquet('/etc/passwd')\n    return []"
        )
    path = tmp_path / "main.py"
    path.write_text("def generate_orders(context):\n    return []\n", encoding="utf-8")
    assert load_strategy(path)(object()) == []


@pytest.mark.parametrize(
    "source",
    [
        "import numpy as np\ndef generate_orders(context): return np.genfromtxt('x.csv')",
        "import numpy as np\ndef generate_orders(context): np.savetxt('x.csv', [])\n",
        "import pandas as pd\ndef generate_orders(context): return pd.read_fwf('x.txt')",
    ],
)
def test_strategy_loader_blocks_known_numpy_and_pandas_file_io(source: str):
    with pytest.raises(StrategyLoadError, match="external I/O"):
        validate_strategy_source(source)


def test_pipeline_loads_strategy_and_returns_in_memory_result(tmp_path: Path):
    path = tmp_path / "main.py"
    path.write_text("def generate_orders(context):\n    return []\n", encoding="utf-8")
    config = StrategyExperimentConfig(
        strategy_path=path,
        schedule=StrategySchedule("quarter", "12:00"),
        execution_mode="trusted",
    )
    result = DailyStrategyPipeline(config).run(_daily())
    assert len(result.inference_dates) == 1
    assert result.executions == ()


def test_pipeline_runs_a_fit_strategy_in_a_state_directory_of_its_own(tmp_path: Path):
    """The replay owns the per-run state directory, so a fit strategy runs here
    too."""

    path = tmp_path / "main.py"
    path.write_text(
        FIT_STRATEGY.replace('int(np.load(context.models_dir + "/lot.npy")[0])', "100"),
        encoding="utf-8",
    )
    config = StrategyExperimentConfig(strategy_path=path, execution_mode="trusted")
    result = DailyStrategyPipeline(config).run(_daily())
    assert len(result.inference_dates) == 2
    # Both days decided, so both read a fitted state.
    assert [row["quantity"] for row in result.executions] == [100, 100]
    assert [row["status"] for row in result.executions] == ["filled", "filled"]


def test_a_fit_strategy_without_its_models_fails_explicitly(tmp_path: Path):
    path = tmp_path / "main.py"
    path.write_text(FIT_STRATEGY, encoding="utf-8")
    config = StrategyExperimentConfig(strategy_path=path, execution_mode="trusted")
    with pytest.raises(BacktestError, match="generate_orders failed"):
        DailyStrategyPipeline(config).run(_daily())


def test_the_pipeline_carries_container_telemetry_off_both_paths(tmp_path: Path):
    """The executor's usage is read after its container is closed, either way.

    A replay that completes puts it in the result's stats; a replay that dies
    puts it on the exception, because a failed candidate has no result and is
    the row whose peak and ceiling the session most needs. Both readings have
    to happen after ``close()``, which is where the cgroup peak is taken and
    the last moment the container still exists.
    """

    from autotrade.environment.executor import strategy_resources_of
    from autotrade.environment.replay.stats import compute_return_stats

    usage = {"peak_memory_bytes": 7883149312, "memory_limit_bytes": 34359738368}

    class _MeasuredExecutor:
        def __init__(self, *, fail: bool) -> None:
            self.fail = fail
            self.closed = False
            self.read_after_close = False

        def execute(self, _context):
            if self.fail:
                raise RuntimeError("strategy fit exceeded 3600s")
            return []

        def close(self) -> None:
            self.closed = True

        def resource_usage(self) -> dict[str, object]:
            self.read_after_close = self.closed
            return dict(usage)

    path = tmp_path / "main.py"
    path.write_text("def generate_orders(context):\n    return []\n", encoding="utf-8")
    config = StrategyExperimentConfig(strategy_path=path, execution_mode="trusted")

    completed = _MeasuredExecutor(fail=False)
    result = DailyStrategyPipeline(
        config, executor_factory=lambda _cfg: completed
    ).run(_daily())
    assert completed.read_after_close
    assert compute_return_stats(result)["resources"] == usage

    failed = _MeasuredExecutor(fail=True)
    with pytest.raises(BacktestError) as caught:
        DailyStrategyPipeline(config, executor_factory=lambda _cfg: failed).run(_daily())
    assert failed.read_after_close
    assert strategy_resources_of(caught.value) == usage

    # A replay with no container to measure reports no block at all.
    plain = DailyStrategyPipeline(config).run(_daily())
    assert "resources" not in compute_return_stats(plain)


def test_strategy_failure_is_explicit():
    def generate_orders(_context):
        return [{"symbol": "x"}]

    with pytest.raises(BacktestError, match="generate_orders failed"):
        run_daily_replay(
            daily=_daily().iloc[:1],
            strategy=generate_orders,
            schedule=StrategySchedule(),
        )
