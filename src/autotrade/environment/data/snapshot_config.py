"""What a PIT view is built from: the dataset scope, the columns that never
enter a view, and ``SnapshotConfig``, the configuration a view cache is bound
to (docs/ENVIRONMENT_DESIGN.md §1). ``autotrade.environment.data.snapshot``
builds the views.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from datetime import datetime

import pandas as pd

from autotrade.common.time import CN_TZ
from autotrade.environment.broker_core import BOARDS
from autotrade.environment.data.contracts import (
    FUNDAMENTAL_EVENT_DATASETS,
    SELECTABLE_DATASETS,
)

# Columns that must never enter frozen research inputs. The raw lake keeps
# them and the unit registry still classifies them for the data audit; they
# are dropped per dataset before the domain union, so a same-named column of
# another dataset (limit_list_ths.limit_amount, daily_info.total_share) is
# unaffected. Four removal reasons, all permanent:
#
# leakage — the column would carry post-decision state into history.
# same-source — an unverified column of a dataset whose sibling column is a
#   proven leak: forbidden with it, without claiming a confirmed leak.
# unusable — the column is dead, dead for the recent years, mostly zero with
#   undocumented semantics, inconsistent with its declared unit, or carries
#   irreconcilable regimes inside one series. Evidence below comes from a
#   per-year raw-lake scan (2026-08-29) recorded in data docs §4. Columns that
#   are merely sparse by nature (block_trade.amount) or populated per vendor
#   category (kpl_list bid_*, the limit_list_ths pool fields) are NOT removed:
#   they are complete within the rows they describe.
# projected — a dataset read by two domains keeps each column in one of them
#   (report_rc: the title is the text domain's, the numbers the events slice's).
SNAPSHOT_EXCLUDED_COLUMNS: dict[str, tuple[str, ...]] = {
    # avg_turnover: always present but 95.9% zeros, max 0.04, semantics
    # undocumented. interval_3/interval_6: last populated 2018-09, all-NA in
    # every later partition (8.0% of scanned rows overall).
    "bak_daily": ("avg_turnover", "interval_3", "interval_6"),
    # his_high is back-filled from the vendor's price history at capture time,
    # so a row carries highs that only appeared after its own day (152,486-row
    # audit in data docs §4: 7-12% of rows per research year above that day's
    # true running high, up to ~10x). Reading it imports future prices.
    # his_low is the same-source vendor field, never verified and never to be
    # used (data docs §4 records it untested); it leaves the snapshot with
    # his_high rather than remain as an untested sibling. The cost percentiles
    # and weight_avg passed the same audit and stay; winner_rate is retained but
    # cannot be validated by the running-high test (it is a proportion).
    "cyq_perf": ("his_high", "his_low"),
    # 板上成交金额: the source rewrites history to null and early-2020
    # magnitudes are anomalous — audit-only by contract (data docs §3.2).
    "limit_list_d": ("limit_amount",),
    # All-NA in every limit_type pool and every year; the pool-conditional
    # siblings (limit_order/limit_amount/turnover/rise_rate/sum_float) stay.
    "limit_list_ths": ("lu_limit_order",),
    # Populated 2020-2022 only, all-NA 2023+, and the count basis (笔 vs 万笔)
    # was never confirmed.
    "daily_info": ("trans_count",),
    # All-NA 2023+ (populated 78-100% 2020-2021, 27-34% in 2022); the
    # exchange-level amount/market-value columns of this dataset are complete.
    "sz_daily_info": ("vol", "total_share", "float_share"),
    # All-NA locally across 2020-2026 (0 of 1652 scanned rows).
    "us_tltr": ("e_factor",),
    # nt_accu alternates between a cumulative index level (~100.x) and a
    # cumulative percent change (0.2 in 202411-202412, -0.1 in 202502) with no
    # regime marker; town_accu/cnt_accu hold index levels throughout and stay.
    "cn_cpi": ("nt_accu",),
    # Free-text vendor fields pooled over 3136 distinct events: 71.5%/91.5%/
    # 36.5% non-empty but only 18.4%/21.9%/8.9% parse as numbers, and the scale
    # is per event (rig counts, PMI, indices, percentages). The calendar's
    # date/event/country columns stay.
    "eco_cal": ("value", "pre_value", "fore_value"),
    # All-NA except two Hong Kong indexes (300 of 16341 scanned rows); the
    # per-market vol column stays.
    "index_global": ("amount",),
    # Nightly CURRENT-STATE registry refresh ingested by list_date: these
    # mutable fields would leak post-decision state into history (data docs
    # §3.3). The static issuance terms stay.
    "cb_basic": ("conv_price", "remain_size", "newest_rating", "delist_date"),
    # Declared a CNY impairment amount, but 96.4% of values are |x| < 10 with
    # a median of 0.0005 — the unit contradicts the declared meaning.
    "fina_indicator_vip": ("impai_ttm",),
    # Events slice of the sell-side forecast table: the title is projected by
    # the text domain (same rows, same text_id), the stock name by universe,
    # and imp_dg (institutional attention) is null-typed and all-NA in every
    # sampled partition 2022-2026.
    "report_rc": ("report_title", "name", "imp_dg"),
    # The day's name and ST status come from namechange through the universe;
    # the vendor restates this column to later names on historical rows.
    "top_list": ("name",),
}

# ---- Agent-visible dataset scope -------------------------------------------
# Two levels over one source. ``SELECTABLE_DATASETS`` (contracts) is every
# dataset a domain can load. ``DEFAULT_DATASETS`` is the narrower scope built
# when an experiment selects nothing — the A-share daily/weekly stock material,
# one series per concept. Selectable-but-not-default datasets stay
# downloadable, auditable and opt-in per experiment; the scope and the evidence
# behind it are in docs/DATA_DOCUMENTATION.md.

# What a snapshot carries when the experiment selects nothing. Excluded by
# default and why (measured on the 2025-12-31 decision snapshot; the share is
# of that domain's rows at the time, when the events domain still held the
# concept-board tables retired on 2026-11-05, about 62% of its rows):
# - events: ths_hot/dc_hot (5.6%) are hot-list rankings, moneyflow_dc
#   /moneyflow_ths (7.4%) duplicate moneyflow per stock and the moneyflow_ind_*
#   /moneyflow_cnt_ths series aggregate it by industry, margin_secs (3.0%) is
#   the eligibility roster behind margin_detail, top10_holders /
#   top10_floatholders / stk_surv are quarterly holder and survey tables, and
#   limit_step / limit_cpt_list / limit_list_ths / hm_detail extend the board
#   cluster past the official limit_list_d. Together about 19% of the
#   domain's rows.
# - macro: opt_*/fut_*/cb_* derivatives and convertible bonds (54.9%),
#   ths_daily and ci_daily duplicate sw_daily's industry-index role (32.7%),
#   and repo_daily, fx_daily, us_* curves, index_global, shibor_quote,
#   daily_info, sz_daily_info, moneyflow_mkt_dc, broker_recommend and eco_cal
#   are cross-asset or aggregate series a stock strategy can rebuild from the
#   daily domain. Together 93% of the domain's rows.
# - text: the four market-wide newswire feeds carry no ts_code on any row and
#   hold 83% of the text library's bytes.
DEFAULT_DATASETS: dict[str, tuple[str, ...]] = {
    "events": (
        "margin",
        "margin_detail",
        "moneyflow",
        "cyq_perf",
        "bak_daily",
        "block_trade",
        "stk_holdernumber",
        "stk_holdertrade",
        "new_share",
        "share_float_complete",
        "top_list",
        "top_inst",
        "limit_list_d",
        "kpl_list",
    ),
    "macro": (
        "cn_gdp",
        "cn_cpi",
        "cn_ppi",
        "cn_pmi",
        "cn_m",
        "sf_month",
        "shibor",
        "shibor_lpr",
        "index_daily",
        "index_dailybasic",
        "sw_daily",
    ),
    "text": (
        "anns_d",
        "research_report",
        "report_rc",
        "irm_qa_sh",
        "irm_qa_sz",
    ),
    "fundamentals": FUNDAMENTAL_EVENT_DATASETS,
}


@dataclass(frozen=True)
class SnapshotConfig:
    # The snapshot's own default history window; the research calendar (ExperimentConfig) uses 132 months and sets it explicitly.
    window_months: int = 24
    daily_window_months: int | None = None
    fundamentals_window_months: int | None = None
    events_window_months: int | None = None
    macro_window_months: int | None = None
    text_window_months: int | None = None
    # One trading month of decision-input minute bars; replay minute windows
    # are sized by their replay slots, not this field.
    intraday_trade_days: int = 21
    events_datasets: tuple[str, ...] = DEFAULT_DATASETS["events"]
    macro_datasets: tuple[str, ...] = DEFAULT_DATASETS["macro"]
    text_datasets: tuple[str, ...] = DEFAULT_DATASETS["text"]
    fundamental_datasets: tuple[str, ...] = DEFAULT_DATASETS["fundamentals"]
    # Minute bars are opt-in: they are the single largest domain to build and
    # carry, and a daily/weekly stock strategy reads them only to price an
    # order at an exact historical minute. With them off, execution resolves at
    # the open and the close and any other execute_at is rejected as
    # ``missing_execution_price``.
    include_intraday: bool = False
    # ---- universe screening (experiment-level research universe) ----
    # Applied to every per-stock domain (universe/daily/minutes/auction/events/
    # fundamentals) at snapshot AND replay-slot build, using only decision-time
    # knowledge (as-of names, list_date, latest daily_basic <= anchor). The set
    # is frozen at the decision anchor: codes turning ST / delisting inside the
    # replay period keep their data (they were eligible when chosen). Empty /
    # default values disable screening entirely (zero overhead).
    screen_exclude_st: bool = False
    screen_exclude_new_listed_days: int = 0
    screen_min_circ_mv_yi: float | None = None  # 流通市值下限（亿元）
    screen_max_circ_mv_yi: float | None = None  # 流通市值上限（亿元）
    screen_min_price: float | None = None
    screen_max_price: float | None = None
    screen_boards: tuple[str, ...] = ()  # subset of main/gem/star/bj; empty = all

    def screening_active(self) -> bool:
        return bool(
            self.screen_exclude_st
            or self.screen_exclude_new_listed_days > 0
            or self.screen_min_circ_mv_yi is not None
            or self.screen_max_circ_mv_yi is not None
            or self.screen_min_price is not None
            or self.screen_max_price is not None
            or self.screen_boards
        )

    def __post_init__(self) -> None:
        for domain, selected in (
            ("events", self.events_datasets),
            ("macro", self.macro_datasets),
            ("text", self.text_datasets),
            ("fundamentals", self.fundamental_datasets),
        ):
            unknown = sorted(set(selected) - set(SELECTABLE_DATASETS[domain]))
            if unknown:
                raise ValueError(f"unsupported {domain} datasets: {unknown}")
        for domain in ("daily", "fundamentals", "events", "macro", "text"):
            if self.months_for(domain) <= 0:
                raise ValueError(f"{domain}_months must be positive")
        if self.intraday_trade_days <= 0:
            raise ValueError("intraday_trade_days must be positive")
        if self.screen_exclude_new_listed_days < 0:
            raise ValueError("screen_exclude_new_listed_days must be >= 0")
        unknown_boards = set(self.screen_boards) - set(BOARDS)
        if unknown_boards:
            raise ValueError(f"unknown screen_boards: {sorted(unknown_boards)}")
        for low, high, label in (
            (self.screen_min_circ_mv_yi, self.screen_max_circ_mv_yi, "screen_circ_mv_yi"),
            (self.screen_min_price, self.screen_max_price, "screen_price"),
        ):
            if low is not None and high is not None and low > high:
                raise ValueError(f"{label}: min must be <= max")

    def months_for(self, domain: str) -> int:
        overrides = {
            "daily": self.daily_window_months,
            "fundamentals": self.fundamentals_window_months,
            "events": self.events_window_months,
            "macro": self.macro_window_months,
            "text": self.text_window_months,
        }
        if domain not in overrides:
            raise ValueError(f"unknown snapshot window domain: {domain}")
        return int(overrides[domain] if overrides[domain] is not None else self.window_months)

    def window_start_for(self, decision_time: datetime, domain: str) -> pd.Timestamp:
        return _window_start(decision_time, self.months_for(domain))

    def to_record(self) -> dict[str, object]:
        """The configuration's one record: what a PIT view cache binds, what
        a run manifest and the Agent's facts show, and what a Paper account
        stores. It names each domain's resolved window rather than the shared
        base, so ``from_record`` rebuilds a configuration that builds the same
        snapshots and has this same record."""

        return {
            "decision_windows": {
                "daily_months": self.months_for("daily"),
                "fundamentals_months": self.months_for("fundamentals"),
                "events_months": self.months_for("events"),
                "macro_months": self.months_for("macro"),
                "text_months": self.months_for("text"),
                "intraday_trade_days": self.intraday_trade_days,
            },
            "datasets": {
                "events": list(self.events_datasets),
                "macro": list(self.macro_datasets),
                "text": list(self.text_datasets),
                "fundamentals": list(self.fundamental_datasets),
            },
            "include_intraday": self.include_intraday,
            "universe_screen": {
                "exclude_st": self.screen_exclude_st,
                "exclude_new_listed_days": self.screen_exclude_new_listed_days,
                "min_circ_mv_yi": self.screen_min_circ_mv_yi,
                "max_circ_mv_yi": self.screen_max_circ_mv_yi,
                "min_price": self.screen_min_price,
                "max_price": self.screen_max_price,
                "boards": list(self.screen_boards),
            },
        }

    @classmethod
    def from_record(cls, record: object) -> SnapshotConfig:
        """The configuration ``record`` names; a missing or unknown key at any
        level fails. The daily window becomes the base and every other
        domain's window is explicit."""

        top = _record_section(record, "SnapshotConfig", _SNAPSHOT_RECORD_KEYS)
        windows = _record_section(top["decision_windows"], "decision_windows", _WINDOW_RECORD_KEYS)
        datasets = _record_section(top["datasets"], "datasets", ("events", "macro", "text", "fundamentals"))
        screen = _record_section(top["universe_screen"], "universe_screen", _SCREEN_RECORD_KEYS)
        return cls(
            window_months=windows["daily_months"],
            fundamentals_window_months=windows["fundamentals_months"],
            events_window_months=windows["events_months"],
            macro_window_months=windows["macro_months"],
            text_window_months=windows["text_months"],
            intraday_trade_days=windows["intraday_trade_days"],
            events_datasets=tuple(datasets["events"]),
            macro_datasets=tuple(datasets["macro"]),
            text_datasets=tuple(datasets["text"]),
            fundamental_datasets=tuple(datasets["fundamentals"]),
            include_intraday=top["include_intraday"],
            screen_exclude_st=screen["exclude_st"],
            screen_exclude_new_listed_days=screen["exclude_new_listed_days"],
            screen_min_circ_mv_yi=screen["min_circ_mv_yi"],
            screen_max_circ_mv_yi=screen["max_circ_mv_yi"],
            screen_min_price=screen["min_price"],
            screen_max_price=screen["max_price"],
            screen_boards=tuple(screen["boards"]),
        )


_SNAPSHOT_RECORD_KEYS = ("decision_windows", "datasets", "include_intraday", "universe_screen")
_WINDOW_RECORD_KEYS = (
    "daily_months",
    "fundamentals_months",
    "events_months",
    "macro_months",
    "text_months",
    "intraday_trade_days",
)
_SCREEN_RECORD_KEYS = (
    "exclude_st",
    "exclude_new_listed_days",
    "min_circ_mv_yi",
    "max_circ_mv_yi",
    "min_price",
    "max_price",
    "boards",
)


def _record_section(value: object, name: str, keys: tuple[str, ...]) -> Mapping[str, object]:
    if not isinstance(value, Mapping):
        raise TypeError(f"{name} record must be a JSON object")
    missing = sorted(set(keys) - set(value))
    unknown = sorted(set(value) - set(keys))
    if missing or unknown:
        raise ValueError(f"{name} record has missing keys {missing} and unknown keys {unknown}")
    return value


def _window_start(decision_time: datetime, months: int) -> pd.Timestamp:
    window_start = (pd.Timestamp(decision_time) - pd.DateOffset(months=months)).tz_localize(None)
    return window_start.tz_localize(CN_TZ)
