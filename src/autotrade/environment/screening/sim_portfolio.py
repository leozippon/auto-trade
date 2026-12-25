"""Fast (<10s) cost-aware vectorized A-share portfolio simulator over a decision view.

Self-contained on purpose: stdlib + numpy, pandas and pyarrow only, all baked in
the sandbox image, so the file is bind-mounted read-only at
``/mnt/tools/sim_portfolio.py`` (and staged under ``<session_root>/tools/`` in
local/trusted mode) without an image rebuild. ``--help`` documents all mechanics.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import os
import re
import sys
import time
from pathlib import Path

os.environ.setdefault("NUMPY_MADVISE_HUGEPAGE", "0")

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

DEFAULT_SNAPSHOT = "/mnt/snapshot"
DEFAULT_CAPITAL = 200_000.0
DEFAULT_TOP_K = 12
DEFAULT_BUFFER_K = 20
DEFAULT_REBALANCE_DAYS = 10
DEFAULT_MAX_EXPOSURE = 1.0
DEFAULT_BENCHMARK = "000852.SH"
TRADING_DAYS_PER_YEAR = 244
STAMP_DUTY_CUTOVER = "20230828"

COMMISSION_BPS = 1.0
MIN_COMMISSION_CNY = 5.0
TRANSFER_FEE_BPS = 0.1
SLIPPAGE_BPS = 5.0
STAMP_DUTY_BEFORE_BPS = 10.0
STAMP_DUTY_FROM_BPS = 5.0

LOT_SIZE = 100
STAR_MIN_LOT_SIZE = 200
BOARDS = ("main", "gem", "star", "bj")
BOARD_MIN_ASSETS_CNY = {"main": 0.0, "gem": 100_000.0, "star": 500_000.0, "bj": 500_000.0}
SIGNAL_COLUMNS = ("trade_date", "ts_code", "score")

_YYYYMMDD = re.compile(r"^\d{8}$")
_ASHARE_RE = re.compile(r"^\d{6}\.(?:SH|SZ|BJ)$")
_ST_NAME_RE = re.compile(r"(?:^|[^A-Z])S?\*?ST(?![A-Z])")
_ST_ON_RE = re.compile(r"(?:实施|被实施).{0,8}(?:其他风险警示|退市风险警示)")
_ST_OFF_RE = re.compile(r"撤销.{0,8}(?:其他风险警示|退市风险警示)")

HELP = """\
Simulate a cross-sectional long-only signal under realistic 200k CNY A-share
portfolio mechanics on the visible decision view (/mnt/snapshot) in <10 seconds,
before spending scarce formal validate replays.

A-SHARE 200K MECHANICS MODELLED
  - Capital & lots: default 200,000 CNY; 100-share lots on main/ChiNext,
    200-share minimum + 1-share steps on STAR, 100-share minimum + 1-share steps
    on BSE; odd-lot full exits permitted after bonus issues.
  - Exact transaction costs: 5.0 bps directional slippage per side, 1.0 bp
    commission with the 5.0 CNY minimum commission floor per fill (which
    heavily penalises 40-50 seat micro-orders on 200k books), 0.1 bp transfer
    fee per side, and sell-only stamp duty (10.0 bps before 20230828, 5.0 bps
    from 20230828).
  - Execution & friction gates: score dated t trades at t+1 open (no look-ahead);
    T+1 lock on same-day buys; suspended bars, limit-up buys and limit-down
    sells are blocked (locked positions stay held until tradable); ex-date stock
    splits/bonus shares and cash dividends are settled on pre_close resets.
  - Dynamic per-trade-date PIT universe: permitted boards (--boards main,gem by
    default on <500k accounts) and dynamic per-date PIT non-ST filtering
    (from universe_history.parquet, or daily 5% limit bands + GEM risk-warning
    announcements on legacy seeds — never static end-of-window universe tags).
  - Rank-buffer hysteresis & exposure control: keep held names ranked <=
    --buffer-k, replace exits from top-ranked tradable names up to --top-k every
    --rebalance-days trading days, cap gross exposure at --max-exposure, and
    optionally scale exposure to --vol-target annualized trailing volatility.

YARDSTICKS REPORTED
  - Annualized net return, total net return, annualized volatility, Sharpe,
    max drawdown.
  - Board-eligible benchmark net excess & IR (benchmark constituents restricted
    to permitted boards via prior month-end PIT index_weight when available).
  - Long-Only DGTW characteristic-cell (3x3x3 prior-day size x value x 20d
    turnover over permitted non-ST stocks) active excess & IR.
  - Outlier-trimmed quarterly IR (trimming top & bottom tail quarters so a
    single-quarter lottery spike cannot masquerade as persistent alpha).
  - Annual two-sided turnover and total fee + slippage drag (bps/yr), including
    the extra drag caused specifically by the 5 CNY commission floor.
"""


class SimError(Exception):
    """A contract, parameter or view-scope violation."""


def _fast_factorize(values: object) -> tuple[np.ndarray, np.ndarray]:
    if isinstance(values, (pa.Array, pa.ChunkedArray)):
        arr = values.combine_chunks() if isinstance(values, pa.ChunkedArray) else values
        if arr.null_count > 0:
            raise SimError("trade_date and ts_code keys must not be null")
        enc = pc.dictionary_encode(arr)
        dict_vals = np.asarray(enc.dictionary.to_pylist(), dtype=str)
        order = np.argsort(dict_vals, kind="stable")
        inv = np.empty(len(order), dtype=np.int32)
        inv[order] = np.arange(len(order), dtype=np.int32)
        codes = inv[enc.indices.to_numpy(zero_copy_only=False)]
        return codes, dict_vals[order]
    codes, uniques = pd.factorize(values, sort=True)
    if (codes < 0).any():
        raise SimError("trade_date and ts_code keys must not be null")
    return codes, np.asarray(uniques, dtype=str)


class Grid:
    """Fast (trade_date x ts_code) dense matrix builder via Arrow/pandas factorize."""

    def __init__(self, trade_dates: object, ts_codes: object, *, check_duplicates: bool = True) -> None:
        self.rows, self.dates = _fast_factorize(trade_dates)
        self.cols, self.codes = _fast_factorize(ts_codes)
        if check_duplicates:
            seen = np.zeros((len(self.dates), len(self.codes)), dtype=bool)
            seen[self.rows, self.cols] = True
            self.has_duplicates = bool(int(seen.sum()) != len(self.rows))
        else:
            self.has_duplicates = False

    def matrix(self, values: object, *, default: float | bool = np.nan, dtype: object = np.float64) -> np.ndarray:
        arr = np.asarray(values)
        shape = (len(self.dates), len(self.codes))
        if dtype is bool or arr.dtype == bool:
            out = np.full(shape, bool(default), dtype=bool)
            out[self.rows, self.cols] = arr.astype(bool, copy=False)
            return out
        out = np.full(shape, float(default), dtype=np.float64)
        out[self.rows, self.cols] = arr.astype(np.float64, copy=False)
        return out

    def fill(self, values: object) -> pd.DataFrame:
        is_bool = np.asarray(values).dtype == bool
        mat = self.matrix(values, default=False if is_bool else np.nan, dtype=bool if is_bool else np.float64)
        return pd.DataFrame(
            mat,
            index=pd.Index(self.dates, name="trade_date"),
            columns=pd.Index(self.codes, name="ts_code"),
        )


class Frames:
    """Lazy, column-pruned access to snapshot parquet tables (compatible with screen.py)."""

    def __init__(self, snapshot_dir: Path) -> None:
        self.snapshot_dir = Path(snapshot_dir)
        self.names = tuple(sorted(path.stem for path in self.snapshot_dir.glob("*.parquet")))
        self._grids: dict[tuple[str, str | None, str | None], Grid] = {}

    def columns(self, name: str) -> list[str]:
        return list(pq.ParquetFile(self._path(name)).schema_arrow.names)

    def read_arrow(
        self,
        name: str,
        columns: list[str] | tuple[str, ...] | None = None,
        start: str | None = None,
        end: str | None = None,
        filters: list[tuple[str, str, object]] | None = None,
    ) -> pa.Table:
        path = self._path(name)
        available = self.columns(name)
        if columns is not None:
            missing = [col for col in columns if col not in available]
            if missing:
                raise SimError(f"{name}.parquet lacks column(s) {missing}; available: {available}")
        predicates = list(filters or ())
        if start or end:
            if "trade_date" not in available:
                raise SimError(f"{name}.parquet has no trade_date column")
            if start:
                predicates.append(("trade_date", ">=", str(start)))
            if end:
                predicates.append(("trade_date", "<=", str(end)))
        return pq.read_table(
            path,
            columns=list(columns) if columns is not None else None,
            filters=predicates or None,
        )

    def load(
        self,
        name: str,
        columns: list[str] | tuple[str, ...] | None = None,
        start: str | None = None,
        end: str | None = None,
        filters: list[tuple[str, str, object]] | None = None,
    ) -> pd.DataFrame:
        return self.read_arrow(name, columns=columns, start=start, end=end, filters=filters).to_pandas()

    def grid(self, name: str, start: str | None = None, end: str | None = None) -> Grid:
        key = (name, start, end)
        if key not in self._grids:
            keys = self.load(name, columns=["trade_date", "ts_code"], start=start, end=end)
            self._grids[key] = Grid(keys["trade_date"], keys["ts_code"])
        return self._grids[key]

    def wide(self, name: str, column: str, start: str | None = None, end: str | None = None) -> pd.DataFrame:
        if column in ("trade_date", "ts_code"):
            raise SimError(f"{column} is a key of the wide matrix, not a value column")
        grid = self.grid(name, start, end)
        if grid.has_duplicates:
            raise SimError(f"{name}.parquet is not unique per (trade_date, ts_code)")
        values = self.load(name, columns=[column], start=start, end=end)[column]
        return grid.fill(values)

    def __getattr__(self, name: str) -> pd.DataFrame:
        if name.startswith("_") or name == "names" or name not in self.names:
            raise AttributeError(name)
        return self.load(name)

    def _path(self, name: str) -> Path:
        if name not in self.names:
            raise SimError(f"no table {name!r} in {self.snapshot_dir}; available: {list(self.names)}")
        return self.snapshot_dir / f"{name}.parquet"


def open_view(snapshot_dir: Path) -> dict[str, object]:
    manifest_path = Path(snapshot_dir) / "manifest.json"
    if not manifest_path.is_file():
        raise SimError(
            f"{snapshot_dir} has no manifest.json, so it is not a snapshot view; "
            f"use the decision view at {DEFAULT_SNAPSHOT}"
        )
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    kind = manifest.get("kind")
    if kind != "decision_input":
        raise SimError(
            f"refusing to simulate on {snapshot_dir}: manifest kind is {kind!r}, not 'decision_input'. "
            "sim_portfolio.py runs only on the decision view (visible research history)."
        )
    return manifest


def decision_date(manifest: dict[str, object]) -> str | None:
    value = manifest.get("decision_time")
    if not isinstance(value, str) or len(value) < 10:
        return None
    return value[:10].replace("-", "")


def board_of(symbol: str) -> str:
    code, dot, suffix = str(symbol).strip().upper().partition(".")
    if not dot:
        return "other"
    if suffix == "BJ" or code.startswith(("43", "83", "87", "920")):
        return "bj"
    if suffix == "SH" and code.startswith(("688", "689")):
        return "star"
    if suffix == "SZ" and code.startswith(("300", "301", "302")):
        return "gem"
    if (suffix == "SH" and code.startswith(("600", "601", "603", "605"))) or (
        suffix == "SZ" and code.startswith(("000", "001", "002", "003"))
    ):
        return "main"
    return "other"


def resolve_permitted_boards(spec: str | None, capital: float, codes: np.ndarray) -> tuple[str, ...]:
    has_ashare = any(_ASHARE_RE.match(str(code)) for code in codes[: min(len(codes), 32)])
    if spec is None or spec.strip().lower() == "auto":
        if not has_ashare:
            return (*BOARDS, "other")
        return tuple(board for board in BOARDS if capital >= BOARD_MIN_ASSETS_CNY[board])
    cleaned = spec.strip().lower()
    if cleaned == "all":
        return (*BOARDS, "other") if not has_ashare else BOARDS
    chosen = [part.strip() for part in cleaned.split(",") if part.strip()]
    unknown = sorted(set(chosen) - set(BOARDS))
    if unknown or not chosen:
        raise SimError(f"--boards must be comma-separated from {list(BOARDS)} (or 'auto'/'all'), got {spec!r}")
    return tuple(board for board in BOARDS if board in chosen)


def _yyyymmdd(values: object, what: str) -> np.ndarray:
    index = pd.Index(values)
    if pd.api.types.is_datetime64_any_dtype(index):
        index = index.strftime("%Y%m%d")
    text = index.astype(str).str.strip()
    uniques = pd.unique(text)
    bad = [item for item in uniques if not _YYYYMMDD.match(str(item))]
    if bad:
        raise SimError(f"signal {what} must be YYYYMMDD, e.g. {bad[0]!r}")
    return np.asarray(text, dtype=str)


def normalise_signal(result: object) -> pd.DataFrame:
    if isinstance(result, pd.Series):
        if not isinstance(result.index, pd.MultiIndex) or result.index.nlevels != 2:
            raise SimError("a Series signal needs a two-level (trade_date, ts_code) index")
        result = result.rename("score").rename_axis(["trade_date", "ts_code"]).reset_index()
    if not isinstance(result, pd.DataFrame):
        raise SimError(f"signal must be a DataFrame or Series, got {type(result).__name__}")
    cols_map = {str(c).strip(): c for c in result.columns}
    if all(col in cols_map for col in SIGNAL_COLUMNS):
        raw_dates = result[cols_map["trade_date"]]
        if pd.api.types.is_datetime64_any_dtype(raw_dates):
            raw_dates = raw_dates.dt.strftime("%Y%m%d")
        grid = Grid(raw_dates, result[cols_map["ts_code"]])
        _yyyymmdd(grid.dates, "trade_date")
        if grid.has_duplicates:
            raise SimError("signal has duplicate (trade_date, ts_code) keys")
        try:
            scores = pd.to_numeric(result[cols_map["score"]], errors="raise").to_numpy(dtype=np.float64)
        except (TypeError, ValueError) as exc:
            raise SimError(f"signal score must be numeric: {exc}") from exc
        wide = grid.fill(scores)
    else:
        if "trade_date" in cols_map and result.index.name != "trade_date":
            result = result.set_index(cols_map["trade_date"])
        if result.index.nlevels != 1 or result.columns.nlevels != 1:
            raise SimError(
                f"signal needs columns {list(SIGNAL_COLUMNS)} or a wide trade_date x ts_code matrix"
            )
        idx = pd.Index(_yyyymmdd(result.index, "index (trade_date)"), name="trade_date")
        cols = pd.Index(result.columns.astype(str).str.strip(), name="ts_code")
        if idx.has_duplicates or cols.has_duplicates:
            raise SimError("wide signal must have unique trade_date index and unique ts_code columns")
        try:
            vals = result.to_numpy(dtype=np.float64)
        except (TypeError, ValueError) as exc:
            raise SimError(f"signal score must be numeric: {exc}") from exc
        wide = pd.DataFrame(vals, index=idx, columns=cols).sort_index()
    wide = wide.where(np.isfinite(wide))
    if not wide.notna().any().any():
        raise SimError("signal has no finite score")
    return wide


def load_signal(path: Path, frames: Frames, *, start: str | None = None, end: str | None = None) -> pd.DataFrame:
    if not path.is_file():
        raise SimError(f"signal file not found: {path}")
    suffix = path.suffix.lower()
    if suffix == ".parquet":
        schema_names = set(pq.ParquetFile(path).schema_arrow.names)
        cols_strip = {str(c).strip(): str(c) for c in schema_names}
        if all(col in cols_strip for col in SIGNAL_COLUMNS):
            predicates: list[tuple[str, str, str]] = []
            td_col = cols_strip["trade_date"]
            if start:
                warmup_ts = pd.Timestamp(f"{start[:4]}-{start[4:6]}-{start[6:8]}") - pd.Timedelta(days=60)
                predicates.append((td_col, ">=", warmup_ts.strftime("%Y%m%d")))
            if end:
                predicates.append((td_col, "<=", str(end)))
            tbl = pq.read_table(
                path,
                columns=[cols_strip["trade_date"], cols_strip["ts_code"], cols_strip["score"]],
                filters=predicates or None,
            )
            if tbl.num_rows == 0:
                raise SimError("signal has no finite score")
            td_arr = tbl[cols_strip["trade_date"]]
            if pa.types.is_timestamp(td_arr.type) or pa.types.is_date(td_arr.type):
                return normalise_signal(tbl.to_pandas())
            grid = Grid(td_arr, tbl[cols_strip["ts_code"]])
            _yyyymmdd(grid.dates, "trade_date")
            if grid.has_duplicates:
                raise SimError("signal has duplicate (trade_date, ts_code) keys")
            try:
                scores = tbl[cols_strip["score"]].to_numpy(zero_copy_only=False).astype(np.float64, copy=False)
            except (TypeError, ValueError) as exc:
                raise SimError(f"signal score must be numeric: {exc}") from exc
            wide = grid.fill(scores).where(lambda df: np.isfinite(df))
            if not wide.notna().any().any():
                raise SimError("signal has no finite score")
            return wide
        return normalise_signal(pd.read_parquet(path))
    if suffix in {".csv", ".tsv"}:
        sep = "\t" if suffix == ".tsv" else ","
        raw = pd.read_csv(path, sep=sep, dtype={"trade_date": str, "ts_code": str})
        return normalise_signal(raw)
    if suffix == ".py":
        spec = importlib.util.spec_from_file_location("agent_sim_signal", path)
        if spec is None or spec.loader is None:
            raise SimError(f"cannot import signal file: {path}")
        module = importlib.util.module_from_spec(spec)
        sys.path.insert(0, str(path.parent))
        spec.loader.exec_module(module)
        compute = getattr(module, "compute_signal", None)
        if not callable(compute):
            raise SimError(f"{path} must define compute_signal(frames)")
        return normalise_signal(compute(frames))
    raise SimError(f"unsupported signal file format {suffix!r}; use .parquet, .csv or .py")


def row_ranks(values: np.ndarray) -> np.ndarray:
    """1-based average ranks along axis 1 with NaN kept as NaN."""
    n_rows, n_cols = values.shape
    if n_rows == 0 or n_cols == 0:
        return np.empty_like(values, dtype=np.float64)
    order = np.argsort(values, axis=1, kind="stable")
    sorted_values = np.take_along_axis(values, order, axis=1)
    new_group = np.ones((n_rows, n_cols), dtype=bool)
    new_group[:, 1:] = sorted_values[:, 1:] != sorted_values[:, :-1]
    starts = np.flatnonzero(new_group.ravel())
    ends = np.append(starts[1:], n_rows * n_cols) - 1
    group_rank = (starts + ends) / 2.0
    sorted_ranks = group_rank[np.cumsum(new_group.ravel()) - 1].reshape(n_rows, n_cols)
    sorted_ranks -= (np.arange(n_rows) * n_cols)[:, None] - 1.0
    ranks = np.empty_like(sorted_ranks)
    np.put_along_axis(ranks, order, sorted_ranks, axis=1)
    ranks[np.isnan(values)] = np.nan
    return ranks


def _ffill_2d_bool_on_missing(flag: np.ndarray, has_obs: np.ndarray) -> np.ndarray:
    """Forward-fill boolean flags across rows where ``has_obs`` is False (suspended/no-bar)."""
    out = flag.copy()
    for t in range(1, out.shape[0]):
        carry = ~has_obs[t]
        if carry.any():
            out[t, carry] = out[t - 1, carry]
    return out


def build_dynamic_pit_st_mask(
    frames: Frames,
    dates: np.ndarray,
    codes: np.ndarray,
    *,
    pre_close: np.ndarray | None,
    up_limit: np.ndarray,
    down_limit: np.ndarray | None,
    has_bar: np.ndarray,
) -> tuple[np.ndarray, str]:
    """Dynamic per-(trade_date, ts_code) PIT ST mask without retroactive leakage."""
    n_days, n_codes = len(dates), len(codes)
    st_mask = np.zeros((n_days, n_codes), dtype=bool)
    code_index = pd.Index(codes)

    # Fallback layer: daily 5% limit band (covers all main-board ST and pre-20200824 ChiNext ST).
    if pre_close is not None:
        valid_pre = np.isfinite(pre_close) & (pre_close >= 1.0)
        with np.errstate(divide="ignore", invalid="ignore"):
            up_pct = np.where(valid_pre & np.isfinite(up_limit), up_limit / pre_close - 1.0, np.nan)
            band_5 = (up_pct >= 0.035) & (up_pct <= 0.065)
            if down_limit is not None:
                dn_pct = np.where(valid_pre & np.isfinite(down_limit), 1.0 - down_limit / pre_close, np.nan)
                band_5 |= (dn_pct >= 0.035) & (dn_pct <= 0.065)
        st_mask |= _ffill_2d_bool_on_missing(band_5, has_bar & valid_pre)

    # Post-20200824 ChiNext (300/301/302) kept 20% bands even under ST: recover intervals from anns_d in C++ Arrow.
    if "text_index" in frames.names and dates[-1] >= "20200824":
        has_gem = any(c.startswith(("300", "301", "302")) and c.endswith(".SZ") for c in codes)
        if has_gem:
            try:
                ti_tbl = frames.read_arrow(
                    "text_index",
                    columns=["dataset", "ts_codes", "title", "available_at"],
                    filters=[("dataset", "==", "anns_d"), ("available_at", ">=", "2020-08-20")],
                )
            except SimError:
                ti_tbl = None
            if ti_tbl is not None and ti_tbl.num_rows > 0:
                mask_gem = pc.starts_with(ti_tbl["ts_codes"], "30")
                mask_warn = pc.match_substring(ti_tbl["title"], "风险警示")
                filtered = ti_tbl.filter(pc.and_(mask_gem, mask_warn))
                if filtered.num_rows > 0:
                    sub = filtered.select(["ts_codes", "title", "available_at"]).to_pandas()
                    sub["avail_day"] = sub["available_at"].astype(str).str.slice(0, 10).str.replace("-", "", regex=False)
                    sub = sub.sort_values("available_at", kind="stable")
                    for ts_code, title, avail_day in zip(sub["ts_codes"], sub["title"], sub["avail_day"]):
                        col = code_index.get_loc(ts_code) if ts_code in code_index else -1
                        if not isinstance(col, int) or col < 0:
                            continue
                        start_t = int(np.searchsorted(dates, str(avail_day), side="right"))
                        if start_t >= n_days:
                            continue
                        if _ST_ON_RE.search(title):
                            st_mask[start_t:, col] = True
                        elif _ST_OFF_RE.search(title):
                            st_mask[start_t:, col] = False

    source = "daily_limit_band_and_anns_pit"
    if "universe_history" in frames.names:
        uh_cols = [c for c in ("asof_date", "ts_code", "name") if c in frames.columns("universe_history")]
        if {"asof_date", "ts_code", "name"} <= set(uh_cols):
            uh = frames.load("universe_history", columns=["asof_date", "ts_code", "name"])
            if not uh.empty:
                col_idx = code_index.get_indexer(uh["ts_code"].astype(str))
                keep = col_idx >= 0
                if keep.any():
                    uh = uh.loc[keep].reset_index(drop=True)
                    col_idx = col_idx[keep]
                    v_rows, v_dates = pd.factorize(uh["asof_date"].astype(str), sort=True)
                    v_dates_arr = np.asarray(v_dates, dtype=str)
                    names_str = uh["name"].fillna("").astype(str).str.upper()
                    has_name_v = np.zeros((len(v_dates_arr), n_codes), dtype=bool)
                    is_st_v = np.zeros((len(v_dates_arr), n_codes), dtype=bool)
                    valid_name = (names_str != "").to_numpy()
                    has_name_v[v_rows, col_idx] = valid_name
                    is_st_v[v_rows, col_idx] = names_str.str.contains(_ST_NAME_RE, regex=True).to_numpy()
                    for v in range(1, len(v_dates_arr)):
                        missing = ~has_name_v[v] & has_name_v[v - 1]
                        if missing.any():
                            has_name_v[v, missing] = True
                            is_st_v[v, missing] = is_st_v[v - 1, missing]
                    # Vintage asof_date governs days strictly after asof_date (plus asof_date if exact anchor).
                    v_idx = np.searchsorted(v_dates_arr, dates, side="right") - 1
                    covered = v_idx >= 0
                    if covered.any():
                        mapped_has = has_name_v[v_idx[covered]]
                        mapped_st = is_st_v[v_idx[covered]]
                        base_slice = st_mask[covered]
                        st_mask[covered] = np.where(mapped_has, mapped_st, base_slice)
                        source = "universe_history_pit"
    return st_mask, source


def build_board_benchmark_returns(
    frames: Frames,
    dates: np.ndarray,
    codes: np.ndarray,
    stock_ret: np.ndarray,
    eligible_pool: np.ndarray,
    *,
    benchmark: str,
    permitted_boards: tuple[str, ...],
) -> tuple[np.ndarray, str]:
    """Daily return of the board-eligible benchmark (constituents filtered to permitted_boards)."""
    n_days = len(dates)
    code_index = pd.Index(codes)
    permitted_set = set(permitted_boards)

    if "macro" in frames.names:
        macro_cols = set(frames.columns("macro"))
        if {"dataset", "index_code", "con_code", "trade_date", "weight"}.issubset(macro_cols):
            try:
                weights = frames.load(
                    "macro",
                    columns=["dataset", "index_code", "con_code", "trade_date", "weight"],
                    filters=[("dataset", "==", "index_weight"), ("index_code", "==", benchmark)],
                )
            except SimError:
                weights = pd.DataFrame()
            if not weights.empty:
                weights = weights.copy()
                weights["con_code"] = weights["con_code"].astype(str)
                weights = weights[weights["con_code"].map(board_of).isin(permitted_set)]
                col_idx = code_index.get_indexer(weights["con_code"])
                weights = weights.loc[col_idx >= 0].copy()
                weights["col"] = col_idx[col_idx >= 0]
                weights["w"] = pd.to_numeric(weights["weight"], errors="coerce").fillna(0.0)
                weights = weights[weights["w"] > 0.0]
                if not weights.empty:
                    w_rows, w_dates = pd.factorize(weights["trade_date"].astype(str), sort=True)
                    w_dates_arr = np.asarray(w_dates, dtype=str)
                    w_mat = np.zeros((len(w_dates_arr), len(codes)), dtype=np.float64)
                    # Sum duplicate rows if any, then normalize per cross-section.
                    np.add.at(w_mat, (w_rows, weights["col"].to_numpy()), weights["w"].to_numpy())
                    # Cross-section dated T_m is published at T_m close and governs days strictly > T_m.
                    sec_idx = np.searchsorted(w_dates_arr, dates, side="left") - 1
                    bench_ret = np.full(n_days, np.nan, dtype=np.float64)
                    valid_ret = np.isfinite(stock_ret)
                    for t in range(n_days):
                        s = int(sec_idx[t])
                        if s < 0:
                            continue
                        w_row = w_mat[s]
                        active = (w_row > 0.0) & valid_ret[t]
                        w_sum = float(w_row[active].sum())
                        if w_sum > 0.0:
                            bench_ret[t] = float((w_row[active] * stock_ret[t, active]).sum() / w_sum)
                    if np.isfinite(bench_ret).sum() >= max(1, n_days // 2):
                        # Fill any leading days before first index_weight section from index_daily or pool EW.
                        missing = ~np.isfinite(bench_ret)
                        if missing.any():
                            fallback, _ = _fallback_benchmark(frames, dates, stock_ret, eligible_pool, benchmark)
                            bench_ret[missing] = fallback[missing]
                        return np.nan_to_num(bench_ret, nan=0.0), f"index_weight_board_filtered:{benchmark}"

    return _fallback_benchmark(frames, dates, stock_ret, eligible_pool, benchmark)


def _fallback_benchmark(
    frames: Frames,
    dates: np.ndarray,
    stock_ret: np.ndarray,
    eligible_pool: np.ndarray,
    benchmark: str,
) -> tuple[np.ndarray, str]:
    if "macro" in frames.names:
        macro_cols = set(frames.columns("macro"))
        if {"dataset", "ts_code", "trade_date", "pct_chg"}.issubset(macro_cols):
            try:
                idx_df = frames.load(
                    "macro",
                    columns=["dataset", "ts_code", "trade_date", "pct_chg"],
                    filters=[("dataset", "==", "index_daily"), ("ts_code", "==", benchmark)],
                )
            except SimError:
                idx_df = pd.DataFrame()
            if not idx_df.empty:
                idx_df = idx_df.drop_duplicates("trade_date", keep="last")
                series = pd.Series(
                    pd.to_numeric(idx_df["pct_chg"], errors="coerce").to_numpy(dtype=np.float64) / 100.0,
                    index=idx_df["trade_date"].astype(str),
                )
                aligned = series.reindex(dates).to_numpy(dtype=np.float64)
                if np.isfinite(aligned).any():
                    return np.nan_to_num(aligned, nan=0.0), f"index_daily:{benchmark}"

    with np.errstate(divide="ignore", invalid="ignore"):
        valid = eligible_pool & np.isfinite(stock_ret)
        ew = np.where(valid, stock_ret, 0.0).sum(axis=1) / np.maximum(valid.sum(axis=1), 1)
        ew = np.where(valid.sum(axis=1) > 0, ew, 0.0)
    return ew, "permitted_pool_equal_weight"


def build_dgtw_cells_and_returns(
    *,
    stock_ret: np.ndarray,
    circ_mv: np.ndarray,
    pb: np.ndarray | None,
    turnover_rate: np.ndarray | None,
    eligible_pool: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Sequential 3x3x3 prior-day (size x value x 20d-turnover) long-only DGTW cells.

    Returns ``(cell_id, cell_ret)`` where ``cell_id[t, i] in -1..26`` uses only
    information through ``t - 1`` and ``cell_ret[t, c]`` is the equal-weight
    day-``t`` return of all eligible stocks in cell ``c``.
    """
    n_days, n_codes = stock_ret.shape
    cell_id = np.full((n_days, n_codes), -1, dtype=np.int8)
    cell_ret = np.zeros((n_days, 27), dtype=np.float64)
    if n_days <= 1 or n_codes == 0:
        return cell_id, cell_ret

    # Shift characteristics to t-1 so cell assignment for day t uses strictly prior-day data.
    # Reform 3x3x3 characteristic cells on a 20-trading-day (monthly) PIT schedule (and on day 1)
    # matching DGTW periodic characteristic formation while computing daily cell returns on every day t.
    m = n_days - 1
    reform_step = 20
    reform_idx = np.arange(0, m, reform_step, dtype=np.int64)
    k_ref = len(reform_idx)
    elig_ref = (
        eligible_pool[:-1][reform_idx]
        & np.isfinite(circ_mv[:-1][reform_idx])
        & (circ_mv[:-1][reform_idx] > 0.0)
    )
    mv_ref = np.where(elig_ref, circ_mv[:-1][reform_idx], np.nan)

    if pb is not None:
        pb_sub = pb[:-1][reform_idx]
        with np.errstate(divide="ignore", invalid="ignore"):
            bm_raw = np.where(
                elig_ref,
                np.where(np.isfinite(pb_sub) & (pb_sub > 0.0), 1.0 / pb_sub, np.where(np.isfinite(pb_sub), -1.0 / (1.0 + np.abs(pb_sub)), np.nan)),
                np.nan,
            )
    else:
        bm_raw = np.where(elig_ref, 1.0, np.nan)

    if turnover_rate is not None:
        tr_raw = np.full((k_ref, n_codes), np.nan, dtype=np.float64)
        for r_i, t_prev in enumerate(reform_idx):
            tp = int(t_prev)
            win_tr = turnover_rate[max(0, tp - 19) : tp + 1]
            v_tr = np.isfinite(win_tr) & (win_tr >= 0.0)
            c_tr = v_tr.sum(axis=0)
            with np.errstate(divide="ignore", invalid="ignore"):
                mean_tr = np.where(c_tr > 0, np.where(v_tr, win_tr, 0.0).sum(axis=0) / np.maximum(c_tr, 1), np.nan)
            tr_raw[r_i] = np.where(elig_ref[r_i], mean_tr, np.nan)
    else:
        tr_raw = np.where(elig_ref, 1.0, np.nan)

    bm_u = row_ranks(bm_raw)
    tr_u = row_ranks(tr_raw)
    bm_u = np.where(elig_ref & np.isnan(bm_u), 0.5, bm_u / (n_codes + 2.0))
    tr_u = np.where(elig_ref & np.isnan(tr_u), 0.5, tr_u / (n_codes + 2.0))

    # 1) Size tercile (0, 1, 2) on reform dates
    r_size = row_ranks(mv_ref)
    cnt_all = np.maximum(elig_ref.sum(axis=1, keepdims=True), 1)
    size_bin = np.clip(np.floor(3.0 * (r_size - 1.0) / cnt_all), 0.0, 2.0)

    e_rows, e_cols = np.nonzero(elig_ref)
    if len(e_rows) == 0:
        return cell_id, cell_ret

    # 2) Conditional Value tercile (0, 1, 2) within each size tercile via 1D bincount.
    s_1d = size_bin[e_rows, e_cols].astype(np.int64)
    cnt_s = np.bincount(e_rows * 3 + s_1d, minlength=k_ref * 3).reshape(k_ref, 3)
    off_s = np.hstack([np.zeros((k_ref, 1), dtype=np.int64), np.cumsum(cnt_s[:, :-1], axis=1)])
    comp_val = np.where(elig_ref, size_bin + bm_u, np.nan)
    r_val_1d = row_ranks(comp_val)[e_rows, e_cols]
    v_1d = np.clip(
        np.floor(3.0 * (r_val_1d - off_s[e_rows, s_1d] - 1.0) / np.maximum(cnt_s[e_rows, s_1d], 1)),
        0.0,
        2.0,
    ).astype(np.int64)

    # 3) Conditional Turnover tercile (0, 1, 2) within each (size, value) group via 1D bincount.
    sv_1d = s_1d * 3 + v_1d
    cnt_g = np.bincount(e_rows * 9 + sv_1d, minlength=k_ref * 9).reshape(k_ref, 9)
    off_g = np.hstack([np.zeros((k_ref, 1), dtype=np.int64), np.cumsum(cnt_g[:, :-1], axis=1)])
    comp_tr = np.full((k_ref, n_codes), np.nan, dtype=np.float64)
    comp_tr[e_rows, e_cols] = sv_1d.astype(np.float64) + tr_u[e_rows, e_cols]
    r_tr_1d = row_ranks(comp_tr)[e_rows, e_cols]
    t_1d = np.clip(
        np.floor(3.0 * (r_tr_1d - off_g[e_rows, sv_1d] - 1.0) / np.maximum(cnt_g[e_rows, sv_1d], 1)),
        0.0,
        2.0,
    ).astype(np.int64)

    c_ref_1d = (sv_1d * 3 + t_1d).astype(np.int8)
    cells_ref = np.full((k_ref, n_codes), -1, dtype=np.int8)
    cells_ref[e_rows, e_cols] = c_ref_1d
    # Broadcast monthly reform cells forward across their 20-day intervals, masked by t-1 eligibility.
    period_map = np.minimum(np.arange(m, dtype=np.int64) // reform_step, k_ref - 1)
    elig_all_prev = eligible_pool[:-1] & np.isfinite(circ_mv[:-1]) & (circ_mv[:-1] > 0.0)
    cells_prev = np.where(elig_all_prev, cells_ref[period_map], np.int8(-1))
    cell_id[1:] = cells_prev

    # Single 1D bincount for day-t equal-weight cell returns across all 27 cells.
    valid_mask = (cells_prev >= 0) & np.isfinite(stock_ret[1:])
    vr, vc_col = np.nonzero(valid_mask)
    if len(vr) == 0:
        return cell_id, cell_ret
    vc = cells_prev[vr, vc_col].astype(np.int64)
    vret = stock_ret[1:][vr, vc_col]
    flat_key = vr * 27 + vc
    cnt_27 = np.bincount(flat_key, minlength=m * 27).reshape(m, 27)
    sum_27 = np.bincount(flat_key, weights=vret, minlength=m * 27).reshape(m, 27)
    day_cnt = np.maximum(cnt_27.sum(axis=1, keepdims=True), 1)
    day_mean = sum_27.sum(axis=1, keepdims=True) / day_cnt
    with np.errstate(divide="ignore", invalid="ignore"):
        cell_ret[1:] = np.where(cnt_27 > 0, sum_27 / np.maximum(cnt_27, 1), day_mean)
    return cell_id, cell_ret


def _round_buy_shares(raw_shares: float, board: str) -> int:
    if raw_shares <= 0 or not math.isfinite(raw_shares):
        return 0
    whole = math.floor(raw_shares + 1e-9)
    if board == "star":
        return whole if whole >= STAR_MIN_LOT_SIZE else 0
    if board == "bj":
        return whole if whole >= LOT_SIZE else 0
    lots = (whole // LOT_SIZE) * LOT_SIZE
    return lots if lots >= LOT_SIZE else 0


def _round_partial_sell_shares(raw_shares: float, available_qty: int, board: str) -> int:
    if raw_shares <= 0 or available_qty <= 0:
        return 0
    wanted = math.floor(raw_shares + 1e-9)
    if wanted >= available_qty:
        return available_qty
    min_lot = STAR_MIN_LOT_SIZE if board == "star" else LOT_SIZE
    qty = wanted if board in ("star", "bj") else (wanted // LOT_SIZE) * LOT_SIZE
    if qty < min_lot:
        return 0
    # Never leave a sub-lot orphan stub unless clearing the full available position.
    if 0 < available_qty - qty < min_lot:
        return available_qty
    return qty


def _buy_fees(notional: float) -> tuple[float, float, float]:
    """Return (commission, extra_min_floor_commission, transfer_fee)."""
    prop_comm = notional * (COMMISSION_BPS / 10_000.0)
    comm = max(prop_comm, MIN_COMMISSION_CNY)
    floor_extra = max(0.0, MIN_COMMISSION_CNY - prop_comm)
    xfer = notional * (TRANSFER_FEE_BPS / 10_000.0)
    return comm, floor_extra, xfer


def _sell_fees(notional: float, trade_date: str) -> tuple[float, float, float, float]:
    """Return (commission, extra_min_floor_commission, stamp_duty, transfer_fee)."""
    prop_comm = notional * (COMMISSION_BPS / 10_000.0)
    comm = max(prop_comm, MIN_COMMISSION_CNY)
    floor_extra = max(0.0, MIN_COMMISSION_CNY - prop_comm)
    stamp_bps = STAMP_DUTY_BEFORE_BPS if trade_date < STAMP_DUTY_CUTOVER else STAMP_DUTY_FROM_BPS
    stamp = notional * (stamp_bps / 10_000.0)
    xfer = notional * (TRANSFER_FEE_BPS / 10_000.0)
    return comm, floor_extra, stamp, xfer


def _max_drawdown(equity: np.ndarray) -> float:
    if len(equity) == 0:
        return 0.0
    peaks = np.maximum.accumulate(equity)
    dd = np.where(peaks > 0.0, 1.0 - equity / peaks, 0.0)
    return float(np.max(dd))


def _series_ir(daily_excess: np.ndarray) -> tuple[float, float, float, float]:
    """Return (ann_excess_mean, ann_tracking_error, ir, t_stat)."""
    valid = daily_excess[np.isfinite(daily_excess)]
    n = len(valid)
    if n < 2:
        return (float(valid.mean()) * TRADING_DAYS_PER_YEAR if n == 1 else 0.0), 0.0, 0.0, 0.0
    mean = float(valid.mean())
    std = float(valid.std(ddof=1))
    ann_mean = mean * TRADING_DAYS_PER_YEAR
    ann_te = std * math.sqrt(TRADING_DAYS_PER_YEAR)
    if std <= 1e-15:
        return ann_mean, 0.0, 0.0, 0.0
    ir = (mean / std) * math.sqrt(TRADING_DAYS_PER_YEAR)
    t_stat = (mean / std) * math.sqrt(n)
    return ann_mean, ann_te, ir, t_stat


def _trimmed_quarterly_metrics(
    dates: np.ndarray,
    daily_net_ret: np.ndarray,
    bench_ret: np.ndarray,
    dgtw_excess: np.ndarray,
) -> dict[str, object]:
    """Outlier-trimmed quarterly active excess & DGTW IR across simulation quarters."""
    if len(dates) == 0:
        return {
            "n_quarters": 0,
            "trimmed_quarters": 0,
            "trimmed_net_excess_ir": None,
            "trimmed_dgtw_ir": None,
            "positive_quarter_share": None,
            "best_quarter_excess_share": None,
        }
    years = np.array([d[:4] for d in dates])
    months = np.array([int(d[4:6]) for d in dates])
    q_labels = np.array([f"{y}Q{(m - 1) // 3 + 1}" for y, m in zip(years, months)])
    _, q_idx = np.unique(q_labels, return_inverse=True)
    q_names = np.unique(q_labels)

    q_net_ex: list[float] = []
    q_dgtw_ex: list[float] = []
    kept_labels: list[str] = []
    min_days = 10 if len(dates) >= 60 else 1
    for idx, label in enumerate(q_names):
        mask = q_idx == idx
        if int(mask.sum()) < min_days:
            continue
        comp_port = float(np.prod(1.0 + daily_net_ret[mask]) - 1.0)
        comp_bench = float(np.prod(1.0 + bench_ret[mask]) - 1.0)
        comp_dgtw = float(np.prod(1.0 + dgtw_excess[mask]) - 1.0)
        q_net_ex.append(comp_port - comp_bench)
        q_dgtw_ex.append(comp_dgtw)
        kept_labels.append(str(label))

    n_q = len(q_net_ex)
    if n_q == 0:
        return {
            "n_quarters": 0,
            "trimmed_quarters": 0,
            "trimmed_net_excess_ir": None,
            "trimmed_dgtw_ir": None,
            "positive_quarter_share": None,
            "best_quarter_excess_share": None,
        }

    arr_net = np.asarray(q_net_ex, dtype=np.float64)
    arr_dgtw = np.asarray(q_dgtw_ex, dtype=np.float64)
    pos_share = float((arr_net > 0.0).mean())
    total_pos = float(arr_net.sum())
    best_share = float(arr_net.max() / total_pos) if total_pos > 1e-9 else None

    def _trim_ir(values: np.ndarray) -> tuple[float | None, int]:
        m = len(values)
        if m < 3:
            if m == 2:
                sd = float(values.std(ddof=1))
                return (float(values.mean() / sd * 2.0) if sd > 1e-12 else 0.0), m
            return None, m
        # Symmetric 10% tail trim (minimum 1 best and 1 worst quarter dropped when >= 4 quarters;
        # for 3 quarters, drop the single largest positive outlier so 1 spike cannot pass).
        sorted_v = np.sort(values)
        if m == 3:
            trimmed = sorted_v[:-1]
        else:
            k = max(1, round(0.10 * m))
            if 2 * k >= m - 1:
                k = 1
            trimmed = sorted_v[k : m - k]
        if len(trimmed) < 2:
            return None, len(trimmed)
        sd = float(trimmed.std(ddof=1))
        if sd <= 1e-15:
            return 0.0, len(trimmed)
        return float((trimmed.mean() / sd) * 2.0), len(trimmed)  # sqrt(4 quarters/yr) = 2.0

    trim_net_ir, n_trim = _trim_ir(arr_net)
    trim_dgtw_ir, _ = _trim_ir(arr_dgtw)
    best_idx = int(np.argmax(arr_net))
    worst_idx = int(np.argmin(arr_net))
    return {
        "n_quarters": n_q,
        "trimmed_quarters": n_trim,
        "trimmed_net_excess_ir": trim_net_ir,
        "trimmed_dgtw_ir": trim_dgtw_ir,
        "positive_quarter_share": pos_share,
        "best_quarter": {"quarter": kept_labels[best_idx], "net_excess": float(arr_net[best_idx])},
        "worst_quarter": {"quarter": kept_labels[worst_idx], "net_excess": float(arr_net[worst_idx])},
        "best_quarter_excess_share": best_share,
    }


def simulate_portfolio(
    frames: Frames,
    manifest: dict[str, object],
    signal: pd.DataFrame,
    *,
    capital: float = DEFAULT_CAPITAL,
    top_k: int = DEFAULT_TOP_K,
    buffer_k: int | None = None,
    rebalance_days: int = DEFAULT_REBALANCE_DAYS,
    max_exposure: float = DEFAULT_MAX_EXPOSURE,
    vol_target: float | None = None,
    boards_spec: str | None = "auto",
    include_st: bool = False,
    benchmark: str = DEFAULT_BENCHMARK,
    start: str | None = None,
    end: str | None = None,
) -> dict[str, object]:
    if capital <= 0 or not math.isfinite(capital):
        raise SimError(f"--capital must be positive, got {capital}")
    if top_k < 1:
        raise SimError(f"--top-k must be >= 1, got {top_k}")
    resolved_buffer_k = max(DEFAULT_BUFFER_K, top_k) if buffer_k is None else buffer_k
    if resolved_buffer_k < top_k:
        raise SimError(f"--buffer-k ({resolved_buffer_k}) must be >= --top-k ({top_k})")
    if rebalance_days < 1:
        raise SimError(f"--rebalance-days must be >= 1, got {rebalance_days}")
    if not (0.0 < max_exposure <= 1.0) or not math.isfinite(max_exposure):
        raise SimError(f"--max-exposure must be in (0, 1], got {max_exposure}")
    if vol_target is not None and (vol_target <= 0.0 or not math.isfinite(vol_target)):
        raise SimError(f"--vol-target must be positive when set, got {vol_target}")

    avail_daily = set(frames.columns("daily"))
    required = {"trade_date", "ts_code", "open", "close", "up_limit", "down_limit", "adj_factor", "is_suspended", "circ_mv"}
    missing = sorted(required - avail_daily)
    if missing:
        raise SimError(f"daily.parquet lacks required column(s) {missing}")
    optional = [c for c in ("pre_close", "pb", "turnover_rate") if c in avail_daily]
    load_cols = ["trade_date", "ts_code", "open", "close", "up_limit", "down_limit", "adj_factor", "is_suspended", "circ_mv", *optional]

    # When --start is given, only load daily bars from ~45 calendar days before --start
    # (enough for 20-trading-day trailing turnover & volatility warmup), cutting 11y -> 7y IO.
    daily_load_start: str | None = None
    if start is not None:
        warmup_ts = pd.Timestamp(f"{start[:4]}-{start[4:6]}-{start[6:8]}") - pd.Timedelta(days=60)
        daily_load_start = warmup_ts.strftime("%Y%m%d")
    daily_tbl = frames.read_arrow("daily", columns=load_cols, start=daily_load_start)
    if daily_tbl.num_rows == 0:
        raise SimError(f"no daily rows found from {daily_load_start or 'start'}")
    grid = Grid(daily_tbl["trade_date"], daily_tbl["ts_code"])
    if grid.has_duplicates:
        raise SimError("daily.parquet is not unique per (trade_date, ts_code)")
    dates = grid.dates
    codes = grid.codes
    dec_date = decision_date(manifest)
    if dec_date is not None and len(dates) and dates[-1] > dec_date:
        raise SimError(f"daily history ends {dates[-1]}, after decision date {dec_date}")

    sig_check = signal if daily_load_start is None else signal.loc[signal.index >= dates[0]]
    if dec_date is not None and (signal.index > dec_date).any():
        bad_future = sorted(signal.index[signal.index > dec_date])[:3]
        raise SimError(f"signal has trade_date(s) after decision date {dec_date}: {bad_future}")
    unknown_dates = sorted(set(sig_check.index) - set(dates))
    if unknown_dates:
        raise SimError(
            f"signal has {len(unknown_dates)} trade_date(s) outside visible daily history "
            f"(e.g. {unknown_dates[:3]})"
        )
    unknown_codes = int((~signal.columns.isin(codes)).sum())
    score_mat = sig_check.reindex(index=dates, columns=codes).to_numpy(dtype=np.float64)

    def _col_np(col_name: str, *, as_bool: bool = False) -> np.ndarray:
        arr = daily_tbl[col_name].to_numpy(zero_copy_only=False)
        return arr.astype(bool, copy=False) if as_bool else arr.astype(np.float64, copy=False)

    open_mat = grid.matrix(_col_np("open"))
    open_mat = np.where(open_mat > 0.0, open_mat, np.nan)
    close_mat = grid.matrix(_col_np("close"))
    close_mat = np.where(close_mat > 0.0, close_mat, np.nan)
    up_mat = grid.matrix(_col_np("up_limit"))
    dn_mat = grid.matrix(_col_np("down_limit"))
    adj_mat = grid.matrix(_col_np("adj_factor"))
    susp_mat = grid.matrix(_col_np("is_suspended", as_bool=True), default=False, dtype=bool)
    mv_mat = grid.matrix(_col_np("circ_mv"))
    pre_mat = grid.matrix(_col_np("pre_close")) if "pre_close" in avail_daily else None
    pb_mat = grid.matrix(_col_np("pb")) if "pb" in avail_daily else None
    tr_mat = grid.matrix(_col_np("turnover_rate")) if "turnover_rate" in avail_daily else None

    has_bar = np.isfinite(open_mat) & np.isfinite(close_mat) & ~susp_mat
    adj_close = close_mat * np.where(np.isfinite(adj_mat) & (adj_mat > 0.0), adj_mat, 1.0)
    # Forward-fill adjusted close across suspended days so daily returns are 0 while suspended and jump on resume.
    adj_close_ffill = adj_close.copy()
    for t in range(1, len(dates)):
        miss = ~np.isfinite(adj_close_ffill[t])
        if miss.any():
            adj_close_ffill[t, miss] = adj_close_ffill[t - 1, miss]
    stock_ret = np.full_like(adj_close, np.nan)
    with np.errstate(divide="ignore", invalid="ignore"):
        stock_ret[1:] = adj_close_ffill[1:] / adj_close_ffill[:-1] - 1.0

    permitted_boards = resolve_permitted_boards(boards_spec, capital, codes)
    code_boards = np.array([board_of(c) for c in codes], dtype=object)
    board_ok = np.isin(code_boards, permitted_boards)

    st_mask, st_source = build_dynamic_pit_st_mask(
        frames,
        dates,
        codes,
        pre_close=pre_mat,
        up_limit=up_mat,
        down_limit=dn_mat,
        has_bar=has_bar,
    )
    non_st = np.ones_like(st_mask) if include_st else ~st_mask
    eligible_pool = has_bar & board_ok[None, :] & non_st

    bench_ret_all, bench_source = build_board_benchmark_returns(
        frames,
        dates,
        codes,
        stock_ret,
        eligible_pool,
        benchmark=benchmark,
        permitted_boards=permitted_boards,
    )
    cell_id_all, cell_ret_all = build_dgtw_cells_and_returns(
        stock_ret=stock_ret,
        circ_mv=mv_mat,
        pb=pb_mat,
        turnover_rate=tr_mat,
        eligible_pool=eligible_pool,
    )

    # Determine simulation window [sim_start_t .. sim_end_t].
    scored_any = np.isfinite(score_mat).any(axis=1)
    if not scored_any.any():
        raise SimError("signal has no finite scores on visible daily dates")
    default_first_score_t = int(np.flatnonzero(scored_any)[0])
    default_start_date = dates[min(default_first_score_t + 1, len(dates) - 1)]
    first_date = start or default_start_date
    last_date = end or dates[-1]
    if first_date > last_date or first_date > dates[-1] or last_date < dates[0]:
        raise SimError(f"window {first_date}..{last_date} is outside visible history {dates[0]}..{dates[-1]}")

    t_start = max(1, int(np.searchsorted(dates, first_date, side="left")))
    t_end = int(np.searchsorted(dates, last_date, side="right"))  # exclusive
    if t_end - t_start < 2:
        raise SimError(f"simulation window {first_date}..{last_date} needs at least 2 trading days after the first signal day")

    buy_slip = 1.0 + SLIPPAGE_BPS / 10_000.0
    sell_slip = 1.0 - SLIPPAGE_BPS / 10_000.0
    can_buy_open = has_bar & np.isfinite(up_mat) & ((open_mat * buy_slip) < (up_mat - 1e-9))
    can_sell_open = has_bar & np.isfinite(dn_mat) & ((open_mat * sell_slip) > (dn_mat + 1e-9))

    # Account state: holdings maps col_idx -> [total_qty, avail_qty, last_close].
    cash = float(capital)
    holdings: dict[int, list[float]] = {}

    n_sim = t_end - t_start
    sim_dates = dates[t_start:t_end]
    equity_eod = np.empty(n_sim, dtype=np.float64)
    daily_net_ret = np.empty(n_sim, dtype=np.float64)
    dgtw_bench_ret = np.zeros(n_sim, dtype=np.float64)
    invested_exposure = np.zeros(n_sim, dtype=np.float64)
    seat_counts = np.zeros(n_sim, dtype=np.int32)

    total_buy_notional = 0.0
    total_sell_notional = 0.0
    total_commission = 0.0
    total_floor_extra_comm = 0.0
    total_stamp_duty = 0.0
    total_transfer_fee = 0.0
    total_slippage_cny = 0.0
    buy_fills = 0
    sell_fills = 0
    limit_up_blocks = 0
    limit_down_blocks = 0
    suspended_blocks = 0
    rebalance_events = 0

    first_reb_t: int | None = None
    prev_equity = float(capital)

    for step, t in enumerate(range(t_start, t_end)):
        day_str = str(dates[t])

        # 1) Morning open: unlock T+1 shares from prior sessions and settle ex-date pre_close resets
        # directly from exchange reference prices (last_close vs pre_close conserves split + cash wealth).
        for col, pos in list(holdings.items()):
            qty = int(pos[0])
            pos[1] = float(qty)  # T+1 unlock
            last_c = pos[2]
            pre_c = float(pre_mat[t, col]) if (pre_mat is not None and np.isfinite(pre_mat[t, col])) else np.nan
            if np.isfinite(pre_c) and pre_c > 0.0 and last_c > 0.0 and round(abs(pre_c - last_c), 6) > 0.005:
                ratio = last_c / pre_c
                if ratio >= 1.09 or ratio <= 0.91:
                    # Stock split / bonus issue (possibly paired with cash dividend):
                    # A-share bonus steps are multiples of 0.05 shares (e.g. 10-for-1 = 1.10, 10-for-5 = 1.50).
                    step_ratio = round(ratio * 20.0) / 20.0
                    mult = step_ratio if (step_ratio > 0.0 and step_ratio * pre_c <= last_c + 0.02) else ratio
                    new_qty = math.floor(round(qty * mult, 6))
                    if new_qty <= 0:
                        del holdings[col]
                        continue
                    residual_cash = max(0.0, qty * last_c - new_qty * pre_c)
                    cash += residual_cash
                    pos[0] = float(new_qty)
                    pos[1] = float(new_qty)
                    pos[2] = pre_c
                elif last_c > pre_c:
                    # Pure cash dividend reset: credit declared reference drop to cash.
                    cash += qty * (last_c - pre_c)
                    pos[2] = pre_c

        # 2) Check rebalance trigger (scores from t - 1 trade at t open).
        elig_scores_prev: np.ndarray | None = None
        if first_reb_t is None or ((t - first_reb_t) % rebalance_days == 0):
            elig_scores_prev = np.where(board_ok & non_st[t - 1] & has_bar[t - 1], score_mat[t - 1], np.nan)
            has_signal = bool(np.isfinite(elig_scores_prev).any())
            if first_reb_t is None and has_signal:
                first_reb_t = t
            is_rebalance = first_reb_t is not None and ((t - first_reb_t) % rebalance_days == 0) and has_signal
        else:
            is_rebalance = False

        if is_rebalance and elig_scores_prev is not None:
            rebalance_events += 1
            finite_cols = np.flatnonzero(np.isfinite(elig_scores_prev))
            # Stable descending rank by score (ties broken by ascending ts_code order).
            order = finite_cols[np.argsort(-elig_scores_prev[finite_cols], kind="stable")]
            rank_of: dict[int, int] = {int(col): idx + 1 for idx, col in enumerate(order)}

            # Hysteresis: retain held positions whose t-1 rank <= buffer_k (up to top_k best-ranked).
            kept_candidates = sorted(
                (col for col in holdings if rank_of.get(col, resolved_buffer_k + 1) <= resolved_buffer_k),
                key=lambda c: rank_of[c],
            )
            kept_set = set(kept_candidates[:top_k])

            # Exit positions outside kept_set first to release cash.
            for col in list(holdings.keys()):
                if col in kept_set:
                    continue
                pos = holdings[col]
                avail_qty = int(pos[1])
                if avail_qty <= 0:
                    continue
                if not has_bar[t, col]:
                    suspended_blocks += 1
                    continue
                if not can_sell_open[t, col]:
                    limit_down_blocks += 1
                    continue
                raw_open = float(open_mat[t, col])
                fill_px = raw_open * sell_slip
                notional = avail_qty * fill_px
                comm, floor_ex, stamp, xfer = _sell_fees(notional, day_str)
                cash += notional - comm - stamp - xfer
                total_sell_notional += notional
                total_commission += comm
                total_floor_extra_comm += floor_ex
                total_stamp_duty += stamp
                total_transfer_fee += xfer
                total_slippage_cny += avail_qty * (raw_open - fill_px)
                sell_fills += 1
                rem = int(pos[0]) - avail_qty
                if rem <= 0:
                    del holdings[col]
                else:
                    pos[0] = float(rem)
                    pos[1] = 0.0

            # Compute open equity and effective target exposure (with optional vol-targeting).
            held_open_val = 0.0
            locked_exit_val = 0.0
            for col, pos in holdings.items():
                px = float(open_mat[t, col]) if has_bar[t, col] else pos[2]
                val = pos[0] * px
                held_open_val += val
                if col not in kept_set:
                    locked_exit_val += val
            equity_open = cash + held_open_val

            eff_exposure = max_exposure
            if vol_target is not None and t >= 6:
                trail = bench_ret_all[max(1, t - 20) : t]
                trail = trail[np.isfinite(trail)]
                if len(trail) >= 5:
                    trail_vol = float(trail.std(ddof=1)) * math.sqrt(TRADING_DAYS_PER_YEAR)
                    if trail_vol > 1e-6:
                        eff_exposure = min(max_exposure, vol_target / trail_vol)

            # Fill open seats up to top_k from top-ranked tradable candidates (bounded scan).
            slots_open = max(0, top_k - len(holdings))
            new_targets: list[int] = []
            scan_cap = max(resolved_buffer_k, top_k * 2)
            for col_np in order[:scan_cap]:
                if len(new_targets) >= slots_open:
                    break
                col = int(col_np)
                if col in holdings:
                    continue
                if not has_bar[t, col]:
                    suspended_blocks += 1
                    continue
                if not can_buy_open[t, col]:
                    limit_up_blocks += 1
                    continue
                new_targets.append(col)

            active_targets = [*sorted(kept_set, key=lambda c: rank_of[c]), *new_targets]
            n_targets = len(active_targets)
            if n_targets > 0 and equity_open > 0.0:
                allocatable = max(0.0, equity_open * eff_exposure - locked_exit_val)
                seat_target = allocatable / n_targets
                drift_band = max(0.25 * seat_target, 5_000.0)

                # Trim overweight kept positions first (e.g. when vol-target scales exposure down).
                for col in kept_set:
                    if col not in holdings or not can_sell_open[t, col]:
                        continue
                    pos = holdings[col]
                    raw_open = float(open_mat[t, col])
                    cur_val = pos[0] * raw_open
                    if cur_val - seat_target > drift_band and int(pos[1]) > 0:
                        fill_px = raw_open * sell_slip
                        trim_qty = _round_partial_sell_shares(
                            (cur_val - seat_target) / fill_px, int(pos[1]), str(code_boards[col])
                        )
                        if trim_qty > 0:
                            notional = trim_qty * fill_px
                            comm, floor_ex, stamp, xfer = _sell_fees(notional, day_str)
                            cash += notional - comm - stamp - xfer
                            total_sell_notional += notional
                            total_commission += comm
                            total_floor_extra_comm += floor_ex
                            total_stamp_duty += stamp
                            total_transfer_fee += xfer
                            total_slippage_cny += trim_qty * (raw_open - fill_px)
                            sell_fills += 1
                            rem = int(pos[0]) - trim_qty
                            if rem <= 0:
                                del holdings[col]
                            else:
                                pos[0] = float(rem)
                                pos[1] = float(max(0, int(pos[1]) - trim_qty))

                # Buy new entries and meaningfully underweight kept positions.
                for col in active_targets:
                    if not can_buy_open[t, col]:
                        continue
                    raw_open = float(open_mat[t, col])
                    fill_px = raw_open * buy_slip
                    cur_qty = int(holdings[col][0]) if col in holdings else 0
                    cur_val = cur_qty * raw_open
                    need_val = seat_target - cur_val
                    if cur_qty > 0 and need_val <= drift_band:
                        continue
                    if need_val <= 0.0:
                        continue
                    # Reserve fee headroom so buy notional + fees stays <= cash.
                    max_spend = max(0.0, (cash - MIN_COMMISSION_CNY - 1.0) / (1.0 + (COMMISSION_BPS + TRANSFER_FEE_BPS) / 10_000.0))
                    budget = min(need_val, max_spend)
                    buy_qty = _round_buy_shares(budget / fill_px, str(code_boards[col]))
                    if buy_qty <= 0:
                        continue
                    notional = buy_qty * fill_px
                    comm, floor_ex, xfer = _buy_fees(notional)
                    if notional + comm + xfer > cash + 1e-9:
                        buy_qty = _round_buy_shares((cash - comm - xfer) / fill_px, str(code_boards[col]))
                        if buy_qty <= 0:
                            continue
                        notional = buy_qty * fill_px
                        comm, floor_ex, xfer = _buy_fees(notional)
                        if notional + comm + xfer > cash + 1e-9:
                            continue
                    cash -= notional + comm + xfer
                    total_buy_notional += notional
                    total_commission += comm
                    total_floor_extra_comm += floor_ex
                    total_transfer_fee += xfer
                    total_slippage_cny += buy_qty * (fill_px - raw_open)
                    buy_fills += 1
                    if col in holdings:
                        holdings[col][0] += float(buy_qty)
                    else:
                        holdings[col] = [float(buy_qty), 0.0, raw_open]

        # 3) Post-open portfolio DGTW cell benchmark weight & EOD mark-to-market.
        dgtw_day = 0.0
        pos_eod_val = 0.0
        for col, pos in holdings.items():
            qty = pos[0]
            open_ref = float(open_mat[t, col]) if has_bar[t, col] else pos[2]
            if prev_equity > 0.0:
                cid = int(cell_id_all[t, col])
                if cid >= 0:
                    dgtw_day += (qty * open_ref / prev_equity) * float(cell_ret_all[t, cid])
            c_px = float(close_mat[t, col]) if (np.isfinite(close_mat[t, col]) and close_mat[t, col] > 0.0) else pos[2]
            pos[2] = c_px
            pos_eod_val += qty * c_px

        eq = cash + pos_eod_val
        equity_eod[step] = eq
        daily_net_ret[step] = eq / prev_equity - 1.0 if prev_equity > 0.0 else 0.0
        dgtw_bench_ret[step] = dgtw_day
        invested_exposure[step] = pos_eod_val / eq if eq > 0.0 else 0.0
        seat_counts[step] = len(holdings)
        prev_equity = eq

    # Aggregate yardsticks.
    years = n_sim / TRADING_DAYS_PER_YEAR
    total_net_ret = float(equity_eod[-1] / capital - 1.0)
    ann_net_ret = float((equity_eod[-1] / capital) ** (1.0 / years) - 1.0) if (years > 0 and equity_eod[-1] > 0) else -1.0
    ann_vol = float(daily_net_ret.std(ddof=1) * math.sqrt(TRADING_DAYS_PER_YEAR)) if n_sim > 1 else 0.0
    sharpe = float((daily_net_ret.mean() / daily_net_ret.std(ddof=1)) * math.sqrt(TRADING_DAYS_PER_YEAR)) if (n_sim > 1 and daily_net_ret.std(ddof=1) > 1e-15) else 0.0
    max_dd = _max_drawdown(np.concatenate([[capital], equity_eod]))

    bench_sim = bench_ret_all[t_start:t_end]
    bench_comp = float(np.prod(1.0 + bench_sim))
    bench_ann_ret = float(bench_comp ** (1.0 / years) - 1.0) if (years > 0 and bench_comp > 0) else -1.0
    net_active_daily = daily_net_ret - bench_sim
    ann_net_excess_mean, ann_te, net_excess_ir, net_excess_t = _series_ir(net_active_daily)
    comp_net_excess = ann_net_ret - bench_ann_ret
    active_curve = np.cumprod(1.0 + net_active_daily)
    active_max_dd = _max_drawdown(np.concatenate([[1.0], active_curve]))

    dgtw_excess_daily = daily_net_ret - dgtw_bench_ret
    dgtw_ann_excess, dgtw_te, dgtw_ir, dgtw_t = _series_ir(dgtw_excess_daily)

    quarterly = _trimmed_quarterly_metrics(sim_dates, daily_net_ret, bench_sim, dgtw_excess_daily)

    mean_equity = float(np.mean(equity_eod)) if len(equity_eod) else capital
    denom = max(mean_equity * years, 1e-9)
    two_sided_turnover = float((total_buy_notional + total_sell_notional) / denom)
    two_sided_turnover_init = float((total_buy_notional + total_sell_notional) / max(capital * years, 1e-9))

    comm_bps_yr = float((total_commission / denom) * 10_000.0)
    floor_extra_bps_yr = float((total_floor_extra_comm / denom) * 10_000.0)
    stamp_bps_yr = float((total_stamp_duty / denom) * 10_000.0)
    xfer_bps_yr = float((total_transfer_fee / denom) * 10_000.0)
    slip_bps_yr = float((total_slippage_cny / denom) * 10_000.0)
    total_drag_bps_yr = comm_bps_yr + stamp_bps_yr + xfer_bps_yr + slip_bps_yr

    return {
        "snapshot": {
            "path": str(frames.snapshot_dir),
            "snapshot_id": manifest.get("snapshot_id"),
            "decision_time": manifest.get("decision_time"),
            "pit_st_source": st_source,
            "benchmark_source": bench_source,
        },
        "config": {
            "capital": capital,
            "top_k": top_k,
            "buffer_k": resolved_buffer_k,
            "rebalance_days": rebalance_days,
            "max_exposure": max_exposure,
            "vol_target": vol_target,
            "permitted_boards": list(permitted_boards),
            "exclude_st": not include_st,
            "benchmark": benchmark,
            "start": str(sim_dates[0]),
            "end": str(sim_dates[-1]),
            "trade_days": n_sim,
            "years": round(years, 4),
            "codes_not_in_daily": unknown_codes,
        },
        "performance": {
            "final_equity": float(equity_eod[-1]),
            "total_net_return": total_net_ret,
            "annualized_net_return": ann_net_ret,
            "annualized_volatility": ann_vol,
            "sharpe_ratio": sharpe,
            "max_drawdown": max_dd,
            "active_max_drawdown": active_max_dd,
            "avg_exposure": float(invested_exposure.mean()),
            "avg_holdings": float(seat_counts.mean()),
        },
        "benchmark_excess": {
            "benchmark_annualized_return": bench_ann_ret,
            "annualized_net_excess": comp_net_excess,
            "annualized_net_excess_arithmetic": ann_net_excess_mean,
            "tracking_error": ann_te,
            "net_excess_ir": net_excess_ir,
            "net_excess_t_stat": net_excess_t,
        },
        "dgtw_stock_picking": {
            "dgtw_active_excess": dgtw_ann_excess,
            "dgtw_tracking_error": dgtw_te,
            "dgtw_ir": dgtw_ir,
            "dgtw_t_stat": dgtw_t,
        },
        "quarterly_stability": quarterly,
        "costs_and_turnover": {
            "annual_two_sided_turnover": two_sided_turnover,
            "annual_two_sided_turnover_vs_initial": two_sided_turnover_init,
            "total_cost_drag_bps_yr": total_drag_bps_yr,
            "commission_bps_yr": comm_bps_yr,
            "min_commission_floor_excess_bps_yr": floor_extra_bps_yr,
            "stamp_duty_bps_yr": stamp_bps_yr,
            "transfer_fee_bps_yr": xfer_bps_yr,
            "slippage_bps_yr": slip_bps_yr,
            "total_fees_cny": float(total_commission + total_stamp_duty + total_transfer_fee),
            "total_slippage_cny": float(total_slippage_cny),
            "rebalance_events": rebalance_events,
            "buy_fills": buy_fills,
            "sell_fills": sell_fills,
            "avg_fill_notional_cny": float(
                (total_buy_notional + total_sell_notional) / max(buy_fills + sell_fills, 1)
            ),
            "limit_up_buy_blocks": limit_up_blocks,
            "limit_down_sell_blocks": limit_down_blocks,
            "suspended_blocks": suspended_blocks,
        },
    }


def _pct(val: object) -> str:
    if val is None or (isinstance(val, float) and math.isnan(val)):
        return "-"
    return f"{float(val) * 100.0:+.2f}%"


def _num(val: object, digits: int = 2) -> str:
    if val is None or (isinstance(val, float) and math.isnan(val)):
        return "-"
    return f"{float(val):.{digits}f}"


def render_summary(report: dict[str, object]) -> str:
    cfg = report["config"]
    perf = report["performance"]
    bmk = report["benchmark_excess"]
    dgtw = report["dgtw_stock_picking"]
    qtr = report["quarterly_stability"]
    cost = report["costs_and_turnover"]
    snap = report["snapshot"]
    return "\n".join(
        [
            (
                f"sim_portfolio {cfg['start']}..{cfg['end']} ({cfg['trade_days']} days, {cfg['years']:.2f} yrs) "
                f"capital={cfg['capital']:,.0f} CNY boards={','.join(cfg['permitted_boards'])} "
                f"top_k={cfg['top_k']} buffer_k={cfg['buffer_k']} reb={cfg['rebalance_days']}d "
                f"max_exp={cfg['max_exposure']:.2f} vol_target={cfg['vol_target']}"
            ),
            (
                f"sources pit_st={snap['pit_st_source']} benchmark={snap['benchmark_source']}"
            ),
            (
                f"net_return ann={_pct(perf['annualized_net_return'])} total={_pct(perf['total_net_return'])} "
                f"vol={_pct(perf['annualized_volatility'])} sharpe={_num(perf['sharpe_ratio'])} "
                f"max_dd={float(perf['max_drawdown']) * 100:.2f}% avg_seats={perf['avg_holdings']:.1f} "
                f"avg_exp={float(perf['avg_exposure']) * 100:.1f}%"
            ),
            (
                f"board_bench ann={_pct(bmk['benchmark_annualized_return'])} "
                f"net_excess={_pct(bmk['annualized_net_excess'])} (arith {_pct(bmk['annualized_net_excess_arithmetic'])}) "
                f"TE={float(bmk['tracking_error']) * 100:.2f}% IR={_num(bmk['net_excess_ir'])} "
                f"t={_num(bmk['net_excess_t_stat'])}"
            ),
            (
                f"dgtw_3x3x3 active_excess={_pct(dgtw['dgtw_active_excess'])} "
                f"TE={float(dgtw['dgtw_tracking_error']) * 100:.2f}% "
                f"IR={_num(dgtw['dgtw_ir'])} t={_num(dgtw['dgtw_t_stat'])}"
            ),
            (
                f"quarterly  quarters={qtr['n_quarters']} trimmed={qtr['trimmed_quarters']} "
                f"trimmed_net_IR={_num(qtr['trimmed_net_excess_ir'])} "
                f"trimmed_dgtw_IR={_num(qtr['trimmed_dgtw_ir'])} "
                f"pos_qtrs={_num((qtr['positive_quarter_share'] or 0.0) * 100, 1)}% "
                f"best_qtr_share={_num((qtr['best_quarter_excess_share'] or 0.0) * 100, 1) if qtr['best_quarter_excess_share'] is not None else '-'}%"
            ),
            (
                f"turnover   two_sided={_num(cost['annual_two_sided_turnover'])}x/yr "
                f"drag={_num(cost['total_cost_drag_bps_yr'], 1)} bps/yr "
                f"(comm={_num(cost['commission_bps_yr'], 1)} [5CNY_floor_extra={_num(cost['min_commission_floor_excess_bps_yr'], 1)}] "
                f"stamp={_num(cost['stamp_duty_bps_yr'], 1)} xfer={_num(cost['transfer_fee_bps_yr'], 1)} "
                f"slip={_num(cost['slippage_bps_yr'], 1)}) "
                f"fills={cost['buy_fills']}B/{cost['sell_fills']}S avg_fill={cost['avg_fill_notional_cny']:,.0f} CNY"
            ),
        ]
    )


def _json_ready(value: object) -> object:
    if isinstance(value, dict):
        return {key: _json_ready(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_json_ready(item) for item in value]
    if isinstance(value, float):
        return None if (math.isnan(value) or math.isinf(value)) else round(value, 6)
    if isinstance(value, np.generic):
        return _json_ready(value.item())
    return value


def _date_arg(value: str | None, flag: str) -> str | None:
    if value is None:
        return None
    if not _YYYYMMDD.match(value):
        raise SimError(f"{flag} must be YYYYMMDD, got {value!r}")
    return value


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="sim_portfolio.py",
        description=HELP,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--signal", required=True, help="Parquet/CSV (trade_date, ts_code, score) or .py defining compute_signal(frames)")
    parser.add_argument("--snapshot", default=DEFAULT_SNAPSHOT, help=f"decision view directory (default {DEFAULT_SNAPSHOT})")
    parser.add_argument("--capital", type=float, default=DEFAULT_CAPITAL, help=f"initial cash in CNY (default {DEFAULT_CAPITAL:g})")
    parser.add_argument("--top-k", type=int, default=DEFAULT_TOP_K, help=f"target number of portfolio holdings (default {DEFAULT_TOP_K})")
    parser.add_argument("--buffer-k", type=int, default=None, help=f"rank hysteresis buffer >= top-k (default max({DEFAULT_BUFFER_K}, top-k))")
    parser.add_argument("--rebalance-days", type=int, default=DEFAULT_REBALANCE_DAYS, help=f"rebalance cadence in trading days (default {DEFAULT_REBALANCE_DAYS})")
    parser.add_argument("--max-exposure", type=float, default=DEFAULT_MAX_EXPOSURE, help=f"maximum gross equity exposure in (0, 1] (default {DEFAULT_MAX_EXPOSURE})")
    parser.add_argument("--vol-target", type=float, default=None, help="optional annualized volatility target (e.g. 0.20) for trailing-20d exposure scaling")
    parser.add_argument("--boards", default="auto", help="comma-separated permitted boards from main,gem,star,bj or 'auto' (default: main,gem for <500k CNY)")
    parser.add_argument("--include-st", action="store_true", help="allow buying ST/*ST stocks (default: dynamically excluded per trade date)")
    parser.add_argument("--benchmark", default=DEFAULT_BENCHMARK, help=f"benchmark index code (default {DEFAULT_BENCHMARK})")
    parser.add_argument("--start", help="first simulation trade_date, YYYYMMDD")
    parser.add_argument("--end", help="last simulation trade_date, YYYYMMDD")
    parser.add_argument("--json", action="store_true", help="print JSON document only")
    return parser


def main(argv: list[str] | None = None) -> int:
    started = time.perf_counter()
    args = build_parser().parse_args(argv)
    try:
        start_arg = _date_arg(args.start, "--start")
        end_arg = _date_arg(args.end, "--end")
        snapshot_dir = Path(args.snapshot)
        manifest = open_view(snapshot_dir)
        frames = Frames(snapshot_dir)
        signal = load_signal(Path(args.signal), frames, start=start_arg, end=end_arg)
        report = simulate_portfolio(
            frames,
            manifest,
            signal,
            capital=args.capital,
            top_k=args.top_k,
            buffer_k=args.buffer_k,
            rebalance_days=args.rebalance_days,
            max_exposure=args.max_exposure,
            vol_target=args.vol_target,
            boards_spec=args.boards,
            include_st=args.include_st,
            benchmark=args.benchmark,
            start=start_arg,
            end=end_arg,
        )
    except SimError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    report["signal_path"] = str(args.signal)
    report["wall_seconds"] = round(time.perf_counter() - started, 3)
    document = json.dumps(_json_ready(report), ensure_ascii=False, indent=None if args.json else 1)
    if args.json:
        print(document)
    else:
        print(render_summary(report))
        print(document)
        print(f"wall time: {report['wall_seconds']:.2f} s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
