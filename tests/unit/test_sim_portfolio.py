"""Unit tests for the fast (<10s) cost-aware vectorized portfolio simulator (/mnt/tools/sim_portfolio.py)."""

from __future__ import annotations

import json
import re
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from autotrade.environment.executor import TrustedStrategyExecutor, research_tool_paths
from autotrade.environment.sandbox import (
    PORTFOLIO_SIM_TOOL_MOUNT,
    PORTFOLIO_SIM_TOOL_SOURCE,
    DockerSandbox,
    LocalSandbox,
    SandboxSpec,
)
from autotrade.environment.screening import sim_portfolio

from .support.fixtures_sandbox import finalize_snapshot_dir

REAL_7Y_VIEW = Path(
    "/Data2/lzp/auto-trade/data/pit_views_seed_research_10y_fundanns_20261110/decision/20220731T235959+0800"
)


def _write_decision_view(
    out_dir: Path,
    daily: pd.DataFrame,
    *,
    kind: str = "decision_input",
    universe_history: pd.DataFrame | None = None,
    macro: pd.DataFrame | None = None,
    **fields: object,
) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    daily.to_parquet(out_dir / "daily.parquet", index=False)
    if universe_history is not None:
        universe_history.to_parquet(out_dir / "universe_history.parquet", index=False)
    if macro is not None:
        macro.to_parquet(out_dir / "macro.parquet", index=False)
    if kind == "decision_input":
        max_day = str(daily["trade_date"].max())
        fields.setdefault(
            "decision_time",
            f"{max_day[:4]}-{max_day[4:6]}-{max_day[6:8]}T23:59:59+08:00",
        )
    finalize_snapshot_dir(out_dir, kind=kind, **fields)
    return out_dir


def _build_synthetic_ashare_market(
    *,
    start_date: str = "2021-01-04",
    days: int = 260,
    n_main: int = 40,
    n_gem: int = 20,
    n_star: int = 10,
    seed: int = 42,
    market_vol: float = 0.012,
    alpha_strength: float = 0.008,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Synthetic board-mixed A-share daily panel + predictive (trade_date, ts_code, score) signal."""
    rng = np.random.default_rng(seed)
    dates = list(pd.bdate_range(start_date, periods=days).strftime("%Y%m%d"))
    codes = (
        [f"{i:06d}.SZ" for i in range(1, n_main + 1)]
        + [f"{300000 + i:06d}.SZ" for i in range(1, n_gem + 1)]
        + [f"{688000 + i:06d}.SH" for i in range(1, n_star + 1)]
    )
    n_names = len(codes)
    signal = rng.standard_normal((days, n_names))
    mkt = rng.normal(0.0002, market_vol, size=(days, 1))
    idio = rng.normal(0.0, 0.015, size=(days, n_names))
    # Score at t-1 predicts return across t..t+9 (10-day alpha).
    smooth_sig = pd.DataFrame(signal).rolling(5, min_periods=1).mean().to_numpy()
    rets = mkt + idio
    rets[1:] += alpha_strength * smooth_sig[:-1]

    closes = 15.0 * np.cumprod(1.0 + rets, axis=0)
    pre_closes = np.vstack([closes[0:1], closes[:-1]])
    opens = pre_closes * (1.0 + rng.normal(0.0, 0.002, size=(days, n_names)))
    opens = np.clip(opens, pre_closes * 0.92, pre_closes * 1.08)

    is_20pct = np.array([c.startswith(("300", "688")) for c in codes])[None, :]
    band = np.where(is_20pct, 0.20, 0.10)
    up_limits = np.round(pre_closes * (1.0 + band), 2)
    down_limits = np.round(pre_closes * (1.0 - band), 2)

    circ_mv = np.tile(np.exp(rng.normal(22.0, 0.8, size=n_names)), (days, 1))
    pb = np.tile(np.exp(rng.normal(0.7, 0.5, size=n_names)), (days, 1))
    turnover = np.abs(rng.normal(2.5, 1.0, size=(days, n_names))) + 0.2

    daily = pd.DataFrame(
        {
            "trade_date": np.repeat(dates, n_names),
            "ts_code": np.tile(codes, days),
            "open": np.round(opens, 2).ravel(),
            "close": np.round(closes, 2).ravel(),
            "pre_close": np.round(pre_closes, 2).ravel(),
            "up_limit": up_limits.ravel(),
            "down_limit": down_limits.ravel(),
            "adj_factor": np.ones(days * n_names, dtype=np.float64),
            "is_suspended": np.zeros(days * n_names, dtype=bool),
            "circ_mv": circ_mv.ravel(),
            "pb": pb.ravel(),
            "turnover_rate": turnover.ravel(),
        }
    )
    scores = pd.DataFrame(
        {
            "trade_date": np.repeat(dates, n_names),
            "ts_code": np.tile(codes, days),
            "score": smooth_sig.ravel(),
        }
    )
    return daily, scores


def test_tool_is_self_contained_and_mounted_in_docker_and_local_modes(tmp_path: Path) -> None:
    assert PORTFOLIO_SIM_TOOL_SOURCE.is_file()
    source = PORTFOLIO_SIM_TOOL_SOURCE.read_text(encoding="utf-8")
    imported = set(re.findall(r"^(?:from|import)\s+([A-Za-z_]+)", source, re.MULTILINE))
    assert imported <= {
        "__future__",
        "argparse",
        "importlib",
        "json",
        "math",
        "os",
        "re",
        "sys",
        "time",
        "pathlib",
        "numpy",
        "pandas",
        "pyarrow",
    }

    local = LocalSandbox(tmp_path / "session")
    paths = local.prepare_layout()
    assert (local.tools_dir / "sim_portfolio.py").is_file()
    assert (local.tools_dir / "screen.py").is_file()
    runtime_env = json.loads(paths.runtime_env.read_text(encoding="utf-8"))
    assert runtime_env["tools"] == {
        "screen": str(local.tools_dir / "screen.py"),
        "sim_portfolio": str(local.tools_dir / "sim_portfolio.py"),
    }

    docker = DockerSandbox(local, SandboxSpec(gpu=None))
    cmd = docker.docker_command()
    assert f"type=bind,src={PORTFOLIO_SIM_TOOL_SOURCE},dst={PORTFOLIO_SIM_TOOL_MOUNT},readonly" in cmd
    assert PORTFOLIO_SIM_TOOL_MOUNT == "/mnt/tools/sim_portfolio.py"

    trusted = TrustedStrategyExecutor(lambda _ctx: [])
    assert Path(trusted.tool_paths["sim_portfolio"]).is_file()
    assert research_tool_paths(docker=True)["sim_portfolio"] == "/mnt/tools/sim_portfolio.py"


def test_concentrated_12_seat_hysteresis_defeats_5_cny_commission_floor_vs_50_seat_churn(tmp_path: Path) -> None:
    daily, scores = _build_synthetic_ashare_market(days=260, n_main=50, n_gem=20, n_star=10)
    view = _write_decision_view(tmp_path / "view", daily)
    frames = sim_portfolio.Frames(view)
    manifest = sim_portfolio.open_view(view)
    wide_sig = sim_portfolio.normalise_signal(scores)

    # 200k account defaults to main,gem (excluding 688*.SH STAR stocks).
    rep_12 = sim_portfolio.simulate_portfolio(
        frames,
        manifest,
        wide_sig,
        capital=200_000,
        top_k=12,
        buffer_k=20,
        rebalance_days=10,
    )
    rep_12_no_buf = sim_portfolio.simulate_portfolio(
        frames,
        manifest,
        wide_sig,
        capital=200_000,
        top_k=12,
        buffer_k=12,
        rebalance_days=10,
    )
    rep_50_daily = sim_portfolio.simulate_portfolio(
        frames,
        manifest,
        wide_sig,
        capital=200_000,
        top_k=50,
        buffer_k=50,
        rebalance_days=1,
    )

    assert rep_12["config"]["permitted_boards"] == ["main", "gem"]
    # 50-seat daily churn on 200k (~4k CNY/seat) hits the 5 CNY commission floor hard.
    cost_50 = rep_50_daily["costs_and_turnover"]
    cost_12 = rep_12["costs_and_turnover"]
    assert cost_50["min_commission_floor_excess_bps_yr"] > 150.0
    assert cost_50["min_commission_floor_excess_bps_yr"] > 10.0 * cost_12["min_commission_floor_excess_bps_yr"]
    assert cost_50["total_cost_drag_bps_yr"] > 2.5 * cost_12["total_cost_drag_bps_yr"]

    # Hysteresis buffer (buffer_k=20 vs 12) lowers turnover.
    assert cost_12["annual_two_sided_turnover"] < rep_12_no_buf["costs_and_turnover"]["annual_two_sided_turnover"]

    # Planted within-cell signal produces strong positive DGTW IR and net excess IR.
    assert rep_12["dgtw_stock_picking"]["dgtw_ir"] > 1.0
    assert rep_12["benchmark_excess"]["net_excess_ir"] > 1.0


def test_stamp_duty_cutover_20230828_and_exact_fee_slippage_mechanics(tmp_path: Path) -> None:
    """Identical 1-lot round trip pays 10 bp sell stamp duty pre-20230828 and 5 bp from 20230828."""
    def run_window(dates: list[str], tag: str) -> dict[str, object]:
        codes = ["000001.SZ", "000002.SZ"]
        rows = []
        sig_rows = []
        for idx, d in enumerate(dates):
            for code in codes:
                rows.append(
                    {
                        "trade_date": d,
                        "ts_code": code,
                        "open": 100.0,
                        "close": 100.0,
                        "pre_close": 100.0,
                        "up_limit": 110.0,
                        "down_limit": 90.0,
                        "adj_factor": 1.0,
                        "is_suspended": False,
                        "circ_mv": 1e10,
                        "pb": 2.0,
                        "turnover_rate": 1.5,
                    }
                )
            # Flip leader on day 1 so day 2 sells 000001.SZ and buys 000002.SZ.
            leader = "000001.SZ" if idx == 0 else "000002.SZ"
            other = "000002.SZ" if idx == 0 else "000001.SZ"
            sig_rows.append({"trade_date": d, "ts_code": leader, "score": 1.0})
            sig_rows.append({"trade_date": d, "ts_code": other, "score": -1.0})
        view = _write_decision_view(tmp_path / tag, pd.DataFrame(rows))
        fr = sim_portfolio.Frames(view)
        return sim_portfolio.simulate_portfolio(
            fr,
            sim_portfolio.open_view(view),
            sim_portfolio.normalise_signal(pd.DataFrame(sig_rows)),
            capital=200_000,
            top_k=1,
            buffer_k=1,
            rebalance_days=1,
        )

    pre = run_window(["20230821", "20230822", "20230823"], "pre")
    post = run_window(["20230828", "20230829", "20230830"], "post")
    assert pre["costs_and_turnover"]["sell_fills"] == 1
    assert post["costs_and_turnover"]["sell_fills"] == 1
    assert pre["costs_and_turnover"]["stamp_duty_bps_yr"] == pytest.approx(
        2.0 * post["costs_and_turnover"]["stamp_duty_bps_yr"], rel=1e-3
    )


def test_limit_up_limit_down_suspension_and_dynamic_pit_st_filtering(tmp_path: Path) -> None:
    dates = ["20210802", "20210803", "20210804", "20210805", "20210901", "20210902"]
    codes = ["000001.SZ", "000002.SZ", "000003.SZ"]
    rows = []
    for d in dates:
        for c in codes:
            rows.append(
                {
                    "trade_date": d,
                    "ts_code": c,
                    "open": 10.0,
                    "close": 10.0,
                    "pre_close": 10.0,
                    "up_limit": 11.0,
                    "down_limit": 9.0,
                    "adj_factor": 1.0,
                    "is_suspended": False,
                    "circ_mv": 5e9,
                    "pb": 1.5,
                    "turnover_rate": 2.0,
                }
            )
    daily = pd.DataFrame(rows)
    # Day 2 (20210803): 000001.SZ opens locked at up_limit -> cannot be bought; simulator falls back to 000002.SZ.
    daily.loc[(daily["trade_date"] == "20210803") & (daily["ts_code"] == "000001.SZ"), ["open", "close"]] = 11.0
    # Day 3 (20210804): 000002.SZ opens locked at down_limit -> exit is blocked!
    daily.loc[(daily["trade_date"] == "20210804") & (daily["ts_code"] == "000002.SZ"), ["open", "close"]] = 9.0

    # Dynamic PIT universe_history: 000003.SZ is normal in August 2021, becomes *ST at 20210831!
    uh = pd.DataFrame(
        [
            {"asof_date": "20210731", "ts_code": "000001.SZ", "name": "平安银行"},
            {"asof_date": "20210731", "ts_code": "000002.SZ", "name": "万科A"},
            {"asof_date": "20210731", "ts_code": "000003.SZ", "name": "正常股份"},
            {"asof_date": "20210831", "ts_code": "000001.SZ", "name": "平安银行"},
            {"asof_date": "20210831", "ts_code": "000002.SZ", "name": "万科A"},
            {"asof_date": "20210831", "ts_code": "000003.SZ", "name": "*ST样本"},
        ]
    )

    sig = pd.DataFrame(
        [
            # 20210802 -> trades 20210803 open: 000001.SZ ranked #1 (limit-up!), 000002.SZ ranked #2 (fills!)
            {"trade_date": "20210802", "ts_code": "000001.SZ", "score": 3.0},
            {"trade_date": "20210802", "ts_code": "000002.SZ", "score": 2.0},
            {"trade_date": "20210802", "ts_code": "000003.SZ", "score": 1.0},
            # 20210803 -> trades 20210804 open: want 000003.SZ (not ST yet!), exit 000002.SZ (limit-down blocked!)
            {"trade_date": "20210803", "ts_code": "000003.SZ", "score": 3.0},
            {"trade_date": "20210803", "ts_code": "000001.SZ", "score": 2.0},
            {"trade_date": "20210803", "ts_code": "000002.SZ", "score": -1.0},
            # 20210804 -> trades 20210805 open: 000002.SZ unlocks & sells, 000003.SZ (normal in Aug!) buys!
            {"trade_date": "20210804", "ts_code": "000003.SZ", "score": 3.0},
            {"trade_date": "20210804", "ts_code": "000001.SZ", "score": 1.0},
            {"trade_date": "20210804", "ts_code": "000002.SZ", "score": -1.0},
            # 20210805 -> trades 20210901 open: switch to 000001.SZ
            {"trade_date": "20210805", "ts_code": "000001.SZ", "score": 3.0},
            {"trade_date": "20210805", "ts_code": "000003.SZ", "score": -1.0},
            {"trade_date": "20210805", "ts_code": "000002.SZ", "score": -2.0},
            # 20210901 -> trades 20210902 open: 000003.SZ is now *ST as of 20210831, so it is dynamically excluded!
            {"trade_date": "20210901", "ts_code": "000003.SZ", "score": 10.0},
            {"trade_date": "20210901", "ts_code": "000001.SZ", "score": -1.0},
            {"trade_date": "20210901", "ts_code": "000002.SZ", "score": -2.0},
            {"trade_date": "20210902", "ts_code": "000001.SZ", "score": 1.0},
        ]
    )

    view = _write_decision_view(tmp_path / "pit_view", daily, universe_history=uh)
    fr = sim_portfolio.Frames(view)
    report = sim_portfolio.simulate_portfolio(
        fr,
        sim_portfolio.open_view(view),
        sim_portfolio.normalise_signal(sig),
        capital=200_000,
        top_k=1,
        buffer_k=1,
        rebalance_days=1,
    )
    assert report["snapshot"]["pit_st_source"] == "universe_history_pit"
    assert report["costs_and_turnover"]["limit_up_buy_blocks"] == 1
    assert report["costs_and_turnover"]["limit_down_sell_blocks"] == 1
    # 000003.SZ was bought in Aug (before ST) and sold on Sep 1, then blocked on Sep 2 after becoming *ST -> 3 buys total, not 4.
    assert report["costs_and_turnover"]["buy_fills"] == 3


def test_vol_target_and_outlier_trimmed_quarterly_ir_expose_single_quarter_spike(tmp_path: Path) -> None:
    # 8 quarters (~480 trading days) with high market vol (35% ann) and alpha ONLY in Q3.
    daily, scores = _build_synthetic_ashare_market(
        start_date="2020-01-02",
        days=490,
        n_main=30,
        n_gem=15,
        n_star=0,
        market_vol=0.025,
        alpha_strength=0.0,
        seed=7,
    )
    # Inject a massive single-quarter spike only inside 2020Q3 (20200701..20200930).
    is_q3 = (daily["trade_date"] >= "20200701") & (daily["trade_date"] <= "20200930")
    winners = daily["ts_code"].isin([f"{i:06d}.SZ" for i in range(1, 13)])
    daily.loc[is_q3 & winners, "close"] *= 1.015
    # Rebuild cumulative path cleanly for those codes in Q3.
    scores.loc[is_q3 & scores["ts_code"].isin([f"{i:06d}.SZ" for i in range(1, 13)]), "score"] = 10.0

    view = _write_decision_view(tmp_path / "qtr_view", daily)
    fr = sim_portfolio.Frames(view)
    manifest = sim_portfolio.open_view(view)
    sig = sim_portfolio.normalise_signal(scores)

    full_exp = sim_portfolio.simulate_portfolio(fr, manifest, sig, max_exposure=1.0, vol_target=None)
    vol_scaled = sim_portfolio.simulate_portfolio(fr, manifest, sig, max_exposure=1.0, vol_target=0.12)
    assert vol_scaled["performance"]["avg_exposure"] < 0.70 * full_exp["performance"]["avg_exposure"]
    assert full_exp["quarterly_stability"]["n_quarters"] >= 7
    assert full_exp["quarterly_stability"]["trimmed_quarters"] < full_exp["quarterly_stability"]["n_quarters"]


def test_cli_parquet_csv_py_and_contract_errors(tmp_path: Path) -> None:
    daily, scores = _build_synthetic_ashare_market(days=70, n_main=25, n_gem=10, n_star=5)
    view = _write_decision_view(tmp_path / "cli_view", daily)
    pq_path = tmp_path / "scores.parquet"
    csv_path = tmp_path / "scores.csv"
    py_path = tmp_path / "scores.py"
    scores.to_parquet(pq_path, index=False)
    scores.to_csv(csv_path, index=False)
    py_path.write_text(
        f"import pandas as pd\ndef compute_signal(frames):\n    return pd.read_parquet({str(pq_path)!r})\n",
        encoding="utf-8",
    )

    out_pq = subprocess.run(
        [
            sys.executable,
            str(PORTFOLIO_SIM_TOOL_SOURCE),
            "--snapshot",
            str(view),
            "--signal",
            str(pq_path),
            "--capital",
            "200000",
            "--top-k",
            "10",
            "--buffer-k",
            "16",
            "--rebalance-days",
            "5",
            "--boards",
            "main,gem",
            "--json",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    rep_pq = json.loads(out_pq.stdout)
    assert rep_pq["config"]["top_k"] == 10
    assert rep_pq["config"]["buffer_k"] == 16

    out_csv = subprocess.run(
        [sys.executable, str(PORTFOLIO_SIM_TOOL_SOURCE), "--snapshot", str(view), "--signal", str(csv_path), "--json"],
        capture_output=True,
        text=True,
        check=True,
    )
    out_py = subprocess.run(
        [sys.executable, str(PORTFOLIO_SIM_TOOL_SOURCE), "--snapshot", str(view), "--signal", str(py_path)],
        capture_output=True,
        text=True,
        check=True,
    )
    assert json.loads(out_csv.stdout)["performance"]["final_equity"] > 0
    assert "dgtw_3x3x3" in out_py.stdout and "board_bench" in out_py.stdout

    # Reject replay_slot views and invalid --buffer-k < --top-k.
    replay_view = _write_decision_view(tmp_path / "replay", daily, kind="replay_slot", label="valid")
    bad_view = subprocess.run(
        [sys.executable, str(PORTFOLIO_SIM_TOOL_SOURCE), "--snapshot", str(replay_view), "--signal", str(pq_path)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert bad_view.returncode == 2 and "not 'decision_input'" in bad_view.stderr

    bad_buf = subprocess.run(
        [
            sys.executable,
            str(PORTFOLIO_SIM_TOOL_SOURCE),
            "--snapshot",
            str(view),
            "--signal",
            str(pq_path),
            "--top-k",
            "15",
            "--buffer-k",
            "10",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert bad_buf.returncode == 2 and "--buffer-k" in bad_buf.stderr


def test_seven_year_simulation_finishes_under_10_seconds(tmp_path: Path) -> None:
    """7 research years must finish in <10s (tested on real 7y PIT view when present, plus synthetic 7y)."""
    if REAL_7Y_VIEW.is_dir() and (REAL_7Y_VIEW / "manifest.json").is_file():
        fr = sim_portfolio.Frames(REAL_7Y_VIEW)
        adj_c = fr.wide("daily", "close", start="20150601") * fr.wide("daily", "adj_factor", start="20150601")
        sig = (-adj_c.pct_change(20, fill_method=None)).loc["20150803":"20220729"]
        sig_pq = tmp_path / "real_7y_sig.parquet"
        sig.stack().rename("score").reset_index().to_parquet(sig_pq, index=False)

        t0 = time.perf_counter()
        completed = subprocess.run(
            [
                sys.executable,
                str(PORTFOLIO_SIM_TOOL_SOURCE),
                "--snapshot",
                str(REAL_7Y_VIEW),
                "--signal",
                str(sig_pq),
                "--capital",
                "200000",
                "--top-k",
                "12",
                "--buffer-k",
                "20",
                "--rebalance-days",
                "10",
                "--boards",
                "main,gem",
                "--start",
                "20150803",
                "--end",
                "20220729",
                "--json",
            ],
            capture_output=True,
            text=True,
            check=True,
        )
        elapsed = time.perf_counter() - t0
        payload = json.loads(completed.stdout)
        assert payload["config"]["trade_days"] >= 1690
        assert payload["wall_seconds"] < 10.0, f"7-year sim took {payload['wall_seconds']}s (subprocess {elapsed:.2f}s)"
        assert elapsed < 10.0
    else:
        daily, scores = _build_synthetic_ashare_market(
            start_date="2015-08-03", days=1710, n_main=300, n_gem=150, n_star=50
        )
        view = _write_decision_view(tmp_path / "syn_7y", daily)
        t0 = time.perf_counter()
        fr = sim_portfolio.Frames(view)
        rep = sim_portfolio.simulate_portfolio(
            fr,
            sim_portfolio.open_view(view),
            sim_portfolio.normalise_signal(scores),
            capital=200_000,
            top_k=12,
            buffer_k=20,
            rebalance_days=10,
        )
        elapsed = time.perf_counter() - t0
        assert rep["config"]["trade_days"] >= 1700
        assert elapsed < 10.0
