"""The stock universe of a PIT view: the stocks listed on a day with the name
and the Shenwan industry in force on it, and the research screen a
configuration applies to every per-stock domain.
"""

from __future__ import annotations

from datetime import datetime, timedelta
from pathlib import Path

import pandas as pd

from autotrade.environment.broker_core import board_of
from autotrade.environment.data.contracts import default_tushare_contracts
from autotrade.environment.data.pit import PITDataStore, concat_rows
from autotrade.environment.data.snapshot_config import SnapshotConfig

SW2021_EFFECTIVE_DAY = "20211213"  # Shenwan indices switched to the 2021 classification on this day


class IndustryMembershipError(ValueError):
    """The stored Shenwan membership classifies no stock on the decision day.

    Served empty, every holding would read as unclassified and a book's top
    industry weight as 1.0."""


def screened_codes(store: PITDataStore, decision_time: datetime, config: SnapshotConfig) -> frozenset[str] | None:
    """Research-universe screen, evaluated with decision-time knowledge only.

    Returns None when screening is off. ST status comes from the as-of name
    (namechange), listing age from stock_basic list_date, cap/price bands
    from the latest daily_basic row at or before the anchor day. Codes with
    a missing attribute fail closed for that filter (an unnamed or unpriced
    code cannot prove eligibility)."""
    if not config.screening_active():
        return None
    universe = build_universe(store.raw_dir, decision_time, industry=False)
    day = decision_time.strftime("%Y%m%d")
    keep = universe[["ts_code"]].copy()
    keep["name"] = universe.get("name")
    keep["list_date"] = universe.get("list_date")
    if config.screen_exclude_st:
        names = keep["name"].fillna("").astype(str).str.upper()
        keep = keep[(names != "") & ~names.str.contains("ST")]
    if config.screen_exclude_new_listed_days > 0:
        cutoff = (decision_time - timedelta(days=config.screen_exclude_new_listed_days)).strftime("%Y%m%d")
        listed = keep["list_date"].fillna("").astype(str)
        keep = keep[(listed != "") & (listed <= cutoff)]
    if config.screen_boards:
        keep = keep[keep["ts_code"].astype(str).map(board_of).isin(config.screen_boards)]
    needs_basic = any(
        value is not None
        for value in (config.screen_min_circ_mv_yi, config.screen_max_circ_mv_yi,
                      config.screen_min_price, config.screen_max_price)
    )
    if needs_basic:
        contract = default_tushare_contracts()["daily_basic"]
        basic_dates = [
            d
            for d in store.trade_dates("daily_basic")
            if d <= day and contract.available_at(datetime.strptime(d, "%Y%m%d").date()) <= decision_time  # noqa: DTZ007 - calendar date, no time of day
        ]
        if not basic_dates:
            raise FileNotFoundError(f"universe screening needs a daily_basic partition at or before {day}")
        basic = store.read_trade_date("daily_basic", basic_dates[-1], columns=["ts_code", "close", "circ_mv"])
        keep = keep.merge(basic, on="ts_code", how="left")
        circ_mv_yi = pd.to_numeric(keep["circ_mv"], errors="coerce") / 1e4  # 万元 -> 亿元
        close = pd.to_numeric(keep["close"], errors="coerce")
        if config.screen_min_circ_mv_yi is not None:
            keep = keep[circ_mv_yi.reindex(keep.index) >= config.screen_min_circ_mv_yi]
        if config.screen_max_circ_mv_yi is not None:
            keep = keep[circ_mv_yi.reindex(keep.index) <= config.screen_max_circ_mv_yi]
        if config.screen_min_price is not None:
            keep = keep[close.reindex(keep.index) >= config.screen_min_price]
        if config.screen_max_price is not None:
            keep = keep[close.reindex(keep.index) <= config.screen_max_price]
    screened = frozenset(keep["ts_code"].astype(str))
    if not screened:
        raise ValueError(
            "universe screening left ZERO eligible codes at the decision anchor - "
            "loosen the screen_* configuration (this would otherwise surface later "
            "as an empty replay region)"
        )
    return screened


def apply_screen(frame: pd.DataFrame, allowed: frozenset[str] | None) -> pd.DataFrame:
    """Restrict per-stock rows to the screened set.

    Only A-share-coded rows (``\\d{6}.SH/.SZ/.BJ``) are subject to the screen:
    concept/industry/index rows (``881xxx.TI``, ``BKxxxx.DC``, ``000242.KP``,
    null ts_code, ...) are market-level context that no stock screen can
    legitimately empty — screening them against a stock universe silently
    deleted whole sentiment datasets."""
    if allowed is None or frame.empty or "ts_code" not in frame.columns:
        return frame
    codes = frame["ts_code"].astype(str)
    is_stock = codes.str.match(r"\d{6}\.(?:SH|SZ|BJ)$")
    return frame[~is_stock | codes.isin(allowed)].reset_index(drop=True)


def build_universe(raw_dir: Path, decision_time: datetime, *, industry: bool) -> pd.DataFrame:
    """Stocks listed as of the decision day (delistings after it included),
    with their Shenwan level-1 industry when ``industry`` (the decision
    view's universe; the screen reads names and listing dates only).

    Building from the current L partition alone would drop names delisted
    later than the decision day and inject survivorship bias. Point-in-time
    columns: ``name`` is the name in force at the decision day
    (``names_as_of``), and ``delist_date`` is dropped after filtering --
    every survivor's delisting is after the decision day, i.e. future
    information.
    """
    day = decision_time.strftime("%Y%m%d")
    frames = []
    for status in ("L", "D", "P"):
        path = raw_dir / "stock_basic" / f"list_status={status}.parquet"
        if path.exists():
            frames.append(pd.read_parquet(path))
    if not frames:
        raise FileNotFoundError(f"missing stock_basic partitions under {raw_dir / 'stock_basic'}")
    basic = pd.concat(frames, ignore_index=True)
    keep = [col for col in ("ts_code", "exchange", "list_date", "delist_date", "market") if col in basic.columns]
    universe = basic[keep].copy()
    universe["ts_code"] = universe["ts_code"].astype(str)
    universe = universe.drop_duplicates("ts_code", keep="first")
    if "list_date" in universe.columns:
        universe = universe[universe["list_date"].fillna("").astype(str) <= day]
    if "delist_date" in universe.columns:
        delist = universe["delist_date"].fillna("").astype(str)
        universe = universe[(delist == "") | (delist == "None") | (delist > day)]
        universe = universe.drop(columns=["delist_date"])
    names = names_as_of(pd.read_parquet(raw_dir / "namechange" / "namechange.parquet"), day)
    universe = universe.merge(names[["ts_code", "name"]], on="ts_code", how="left")
    if industry:
        universe = universe.merge(industry_membership(raw_dir, day), on="ts_code", how="left")
    return universe.reset_index(drop=True)


def industry_membership(raw_dir: Path, decision_day: str) -> pd.DataFrame:
    """As-of SW level-1 membership: in_date <= decision day < out_date.

    Decision days before the SW2021 index switch use the frozen SW2014
    membership (legacy index_member partitions) so each day is classified
    by the scheme the market actually used then; later days use the
    SW2021 scheme (index_member_all partitions). A day the stored
    membership does not classify is refused (``IndustryMembershipError``)
    rather than served empty."""
    if decision_day < SW2021_EFFECTIVE_DAY:
        membership = _sw2014_membership(raw_dir, decision_day)
        source = "index_member with index_classify/src=SW2014"
    else:
        membership = _sw2021_membership(raw_dir, decision_day)
        source = "index_member_all"
    if membership.empty:
        raise IndustryMembershipError(
            f"the Shenwan membership ({source} under {raw_dir}) "
            f"classifies no stock on {decision_day}: every "
            "holding would read as unclassified. Download the membership."
        )
    return membership


def _sw2021_membership(raw_dir: Path, decision_day: str) -> pd.DataFrame:
    dataset_dir = raw_dir / "index_member_all"
    if not dataset_dir.exists():
        return pd.DataFrame()
    frames = []
    for path in sorted(dataset_dir.glob("l1_code=*.parquet")):
        frame = pd.read_parquet(path)
        cols = [col for col in ("ts_code", "l1_code", "l1_name", "in_date", "out_date") if col in frame.columns]
        if "ts_code" in cols:
            frames.append(frame[cols])
    if not frames:
        return pd.DataFrame()
    merged = _membership_as_of(concat_rows(frames), decision_day)
    return merged.drop_duplicates("ts_code", keep="last")[
        [col for col in ("ts_code", "l1_code", "l1_name") if col in merged.columns]
    ]


def _sw2014_membership(raw_dir: Path, decision_day: str) -> pd.DataFrame:
    dataset_dir = raw_dir / "index_member"
    classify_path = raw_dir / "index_classify" / "src=SW2014.parquet"
    if not dataset_dir.exists() or not classify_path.exists():
        return pd.DataFrame()
    frames = [
        pd.read_parquet(path, columns=["index_code", "con_code", "in_date", "out_date"])
        for path in sorted(dataset_dir.glob("l1_code=*.parquet"))
    ]
    if not frames:
        return pd.DataFrame()
    merged = _membership_as_of(concat_rows(frames), decision_day)
    classify = pd.read_parquet(classify_path, columns=["index_code", "industry_name", "level"])
    names = classify.loc[classify["level"].astype(str) == "L1", ["index_code", "industry_name"]]
    merged = merged.merge(names, on="index_code", how="left")
    merged = merged.rename(columns={"con_code": "ts_code", "index_code": "l1_code", "industry_name": "l1_name"})
    return merged.drop_duplicates("ts_code", keep="last")[["ts_code", "l1_code", "l1_name"]]


def names_as_of(namechange: pd.DataFrame, day: str | pd.Series) -> pd.DataFrame:
    """The ``namechange`` row of each code in force on ``day`` (``YYYYMMDD``,
    or a Series giving each row its own day): of its rows announced and
    started by that day, the one that started last. A row without an
    announcement date counts from its start.

    namechange carries every code's listing name, so a code without a row is
    a data gap; the current stock_basic name is never a fallback, as it may be
    a rename the market had not seen on the day."""
    announced = namechange["ann_date"].isna() | namechange["ann_date"].astype(str).str.strip().le(day)
    rows = namechange[announced & namechange["start_date"].astype(str).le(day)]
    return rows.sort_values("start_date", kind="stable").drop_duplicates("ts_code", keep="last")


def _membership_as_of(merged: pd.DataFrame, decision_day: str) -> pd.DataFrame:
    """The as-of membership rule shared by both SW vintages:
    in_date <= decision day < out_date; the latest in_date wins on dedup."""
    if "in_date" in merged.columns:
        merged = merged[merged["in_date"].fillna("").astype(str) <= decision_day]
    if "out_date" in merged.columns:
        out_date = merged["out_date"].fillna("").astype(str)
        merged = merged[(out_date == "") | (out_date == "None") | (out_date > decision_day)]
    return merged.sort_values("in_date" if "in_date" in merged.columns else "ts_code")
