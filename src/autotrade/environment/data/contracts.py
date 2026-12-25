from __future__ import annotations

from dataclasses import dataclass, replace
from datetime import date, datetime, time, timedelta
from pathlib import Path

import pandas as pd

from autotrade.common.records import read_json_object
from autotrade.common.time import CN_TZ

# ---------------------------------------------------------------------------
# Raw-lake research contract. The environment owns these values (they define
# how PIT consumers interpret the lake); the ingest adapter under
# ``autotrade.data_sources`` imports them so both sides cannot drift.
# ---------------------------------------------------------------------------

# Raw-lake generation stamp published by the cron updater when a mutating job
# ends. One schema, one committed-acceptance rule: the updater writes it, and
# every PIT consumer (snapshot builds, research-release pinning) must apply the
# same strictness when reading it back. ``updating`` marks a job in progress
# (or a runner that died mid-job): the lake may differ from ``generation_id``
# until the next job commits. Schema 3 adds the per-dataset refresh times and
# vintage ids and the open issues; releases published under schema 2 stay
# readable.
RAW_GENERATION_FILENAME = ".raw_generation.json"
GENERATION_SCHEMA_VERSION = 3
READABLE_GENERATION_SCHEMAS = frozenset({2, GENERATION_SCHEMA_VERSION})
GENERATION_COMMITTED = "committed"
GENERATION_UPDATING = "updating"


def updater_lock_path(repo_root: Path) -> Path:
    """The one updater lock file: the cron runner holds it exclusively for
    every job, and readers of the live lake take it shared."""
    return repo_root / ".runtime" / "tushare" / "locks" / "tushare_update.lock"


def require_committed_generation(payload: dict[str, object]) -> None:
    """Fail unless ``payload`` is an explicit committed record.

    The updater always writes ``schema_version`` and ``state``; a stamp
    missing either is malformed, not implicitly committed.
    """
    if payload.get("schema_version") not in READABLE_GENERATION_SCHEMAS or "state" not in payload:
        raise RuntimeError("raw generation is not an explicit committed record of a known schema")
    state = str(payload.get("state"))
    if state != GENERATION_COMMITTED:
        transaction = payload.get("transaction") or {}
        job = transaction.get("job", "unknown") if isinstance(transaction, dict) else "unknown"
        raise RuntimeError(f"raw lake generation is not committed: state={state} job={job}")


def read_committed_raw_generation(raw_dir: str | Path | None) -> dict[str, object] | None:
    """Read the raw-lake generation stamp; ``None`` for unstamped lakes
    (manual/test raw dirs). A stamp that exists must pass
    :func:`require_committed_generation`."""
    if raw_dir is None:
        return None
    path = Path(raw_dir) / RAW_GENERATION_FILENAME
    if not path.exists():
        return None
    try:
        payload = read_json_object(path)
    except (OSError, ValueError) as exc:
        raise RuntimeError(f"invalid raw generation record: {path}: {exc}") from exc
    try:
        require_committed_generation(payload)
    except RuntimeError as exc:
        raise RuntimeError(f"{exc} path={path}") from None
    return payload


def dataset_vintages(generation: dict[str, object] | None, datasets: object = None) -> dict[str, str]:
    """The vintage id of each dataset a generation record carries (schema 3),
    restricted to ``datasets`` when given; empty for older records."""
    entries = (generation or {}).get("datasets") or {}
    if not isinstance(entries, dict):
        return {}
    wanted = None if datasets is None else set(datasets)
    return {
        str(name): str(entry.get("vintage") or "")
        for name, entry in sorted(entries.items())
        if isinstance(entry, dict) and (wanted is None or name in wanted)
    }


# TuShare amount/vol can differ from the quoted cent price through rounding.
# Half one stock tick accepts the full local history while rejecting grossly
# inconsistent clearing truth.
STK_AUCTION_PRICE_ABS_TOLERANCE = 0.005

# Formal data-quality status reports, one per snapshot consumption domain
# ("independent consumption, independent failure isolation"): audit producers
# write them, snapshot gates read them per enabled domain, research releases
# pin them. Owned here so producer and consumers cannot drift.
DOMAIN_STATUS_FILES: dict[str, str] = {
    "daily": "core_market_status.json",
    "intraday_1min": "intraday_minutes_status.json",
    "fundamentals_raw": "fundamental_raw_status.json",
    "events": "event_flow_status.json",
    "board_trading": "board_trading_status.json",
    "macro": "macro_context_status.json",
    "text": "text_evidence_status.json",
    "fundamentals": "fundamental_events_status.json",
}
DOMAIN_REPORT_TYPES: dict[str, str] = {
    "daily": "core_market",
    "intraday_1min": "intraday_minutes",
    "fundamentals_raw": "fundamental_raw",
    "events": "event_flow",
    "board_trading": "board_trading",
    "macro": "macro_context",
    "text": "text_evidence",
    "fundamentals": "fundamental_events",
}
# The A-share benchmark indexes the lake carries, code to display label. The
# ingest adapter downloads exactly these for `index_daily` (partitioned by
# `ts_code`) and `index_weight` (by `index_code`), and an experiment's
# `benchmark_index` picks one of them: it decides the benchmark series the
# style attribution and the factor loadings regress on, and the
# membership the random baseline draws replacements from. One table, so the
# download scope and the choices a create request may name cannot drift.
BENCHMARK_INDEXES: dict[str, str] = {
    "000001.SH": "上证指数",
    "000016.SH": "上证50",
    "000300.SH": "沪深300",
    "000905.SH": "中证500",
    "000852.SH": "中证1000",
    "399006.SZ": "创业板指",
    "000688.SH": "科创50",
}
DEFAULT_BENCHMARK_INDEX = "000300.SH"


def benchmark_index_label(ts_code: str) -> str:
    """Display label of one benchmark index; an unknown code is refused.

    Every layer that is handed a benchmark index resolves its label through
    here, so a code the lake does not carry fails where it is named instead of
    silently producing an empty benchmark series at replay end.
    """

    label = BENCHMARK_INDEXES.get(ts_code)
    if label is None:
        raise ValueError(
            f"unknown benchmark_index {ts_code!r}; the lake carries "
            + ", ".join(BENCHMARK_INDEXES)
        )
    return label


# Datasets forming the board-trading (打板) research domain in the raw lake.
# This is the DOWNLOAD and AUDIT scope, not a selectability list: `hm_list` is
# still fetched and audited even though it can never enter a snapshot (it has no
# historical PIT stamp), so the snapshot's board gate simply never matches it.
BOARD_TRADING_DATASETS = [
    "kpl_list",
    "limit_step",
    "limit_cpt_list",
    "limit_list_d",
    "limit_list_ths",
    "top_list",
    "top_inst",
    "hm_list",
    "hm_detail",
    "ths_hot",
    "dc_hot",
]

FUNDAMENTAL_EVENT_DATASETS = (
    "income_vip",
    "balancesheet_vip",
    "cashflow_vip",
    "fina_indicator_vip",
    "forecast_vip",
    "express_vip",
    "dividend",
    "fina_audit",
    "fina_mainbz_vip",
    "disclosure_date",
)

# Locally derived intraday bars: the one-minute bars of a trade date aggregated
# on a fixed grid, one events dataset per bar length in minutes
# (``intraday_bars.py``; a bar length divides the 120-minute half session).
INTRADAY_BARS_DATASETS: dict[str, int] = {"intraday_bars_5min": 5, "intraday_bars_30min": 30}

# ---- Agent-visible dataset scope -------------------------------------------
# Every dataset a domain can load: the raw lake downloads and audits all of
# them and the fail-closed unit registry classifies every one of their columns,
# so an experiment may select any subset. The snapshot's ``DEFAULT_DATASETS``
# is the narrower scope built when an experiment selects nothing.
#
# Never selectable (raw keeps downloading; re-enable once the stated condition
# is met):
# - pledge_detail: 24% of in-window business keys carry contradictory versions
#   (is_release/is_buyback/amount conflicts) with no version column — excluded
#   until source identity rules exist (data docs §4).
# - repurchase: same defect class at ~3% (conflicting amounts/price caps for
#   one announcement) — excluded with the same re-inclusion condition.
# - hm_list: daily-refreshed reference without PIT timestamps; contributed 0
#   rows to every snapshot ever built and injected two all-null columns.
# - slb_len_mm / slb_len: 转融通 feeds dead at source (last rows 2025-07-25,
#   zero-row ever since); datasets decommissioned.
# - cn_schedule: the source keeps only the current months, so it contributes
#   nothing to a historical replay.
SELECTABLE_DATASETS: dict[str, tuple[str, ...]] = {
    "events": (
        # 两融
        "margin",
        "margin_detail",
        "margin_secs",
        # per-stock money flow (one official series plus two vendor variants)
        # and the industry/concept aggregates derived from them
        "moneyflow",
        "moneyflow_dc",
        "moneyflow_ths",
        "moneyflow_ind_dc",
        "moneyflow_ind_ths",
        "moneyflow_cnt_ths",
        # per-stock trading structure
        "cyq_perf",
        "bak_daily",
        "block_trade",
        # locally derived daily order flow: one tick-rule signed-imbalance row
        # per stock-day, reduced from that day's own minute bars so a strategy
        # can use signed flow without mounting the minute domain. Opt-in, never
        # default: it duplicates no vendor series but only pays for itself in a
        # strategy that actually models order flow.
        "intraday_flow",
        # its sibling from the same minute bars and build: realized variance,
        # skewness, kurtosis and signed jumps plus the open/mid/close return
        # and volume profile of one stock-day. Opt-in likewise: it pays for
        # itself only in a strategy that models intraday dynamics.
        "intraday_stats",
        # the same minute bars aggregated to coarser bars, for a strategy that
        # feeds intraday bars to a model without mounting the minute domain.
        # Opt-in likewise: many rows per stock-day, where the two above hold one.
        *INTRADAY_BARS_DATASETS,
        # shareholder structure and share supply
        "stk_holdernumber",
        "stk_holdertrade",
        "top10_holders",
        "top10_floatholders",
        "stk_surv",
        "new_share",
        "share_float_complete",
        # 龙虎榜 and the official full-market 涨跌停/炸板 list (history since
        # 2020-01; row-level available_at at trade-date 16:00)
        "top_list",
        "top_inst",
        "limit_list_d",
        # board-trading / sentiment cluster (row-level available_at; day-end or
        # next-morning labels — descriptive sentiment signals, never a truth
        # source for fills, tradability or risk)
        "kpl_list",
        "limit_step",
        "limit_cpt_list",
        "limit_list_ths",
        "ths_hot",
        "dc_hot",
        "hm_detail",
        # sell-side earnings forecasts: the numeric/rating/coverage slice of
        # the text dataset of the same name (raw available_at from
        # create_time; the title stays in the text domain). ``quarter`` is the
        # fiscal YEAR the forecast targets (2024Q4 = FY2024).
        "report_rc",
    ),
    "macro": (
        # CN macro releases
        "cn_gdp",
        "cn_cpi",
        "cn_ppi",
        "cn_pmi",
        "cn_m",
        "sf_month",
        "eco_cal",
        # money market and policy rates
        "shibor",
        "shibor_quote",
        "shibor_lpr",
        "repo_daily",
        # A-share index and industry context
        "index_daily",
        "index_dailybasic",
        "sw_daily",
        # Month-end constituents and weights of the seven core indices. The
        # only face in this domain that is per-stock rather than per-series:
        # one row per (index, constituent, month-end trade date), keyed on
        # ``con_code``, so a strategy can build and measure a book inside a
        # benchmark instead of against it. Opt-in and never default — it is
        # useless to a book built off the whole pool, and the SSE-composite
        # cross-section alone is ~2,250 rows a month.
        "index_weight",
        "ci_daily",
        "ths_daily",
        # exchange aggregates and market-level money flow
        "daily_info",
        "sz_daily_info",
        "moneyflow_mkt_dc",
        "broker_recommend",
        # offshore equity, FX and US yield curves
        "index_global",
        "fx_daily",
        "us_tycr",
        "us_trycr",
        "us_tbr",
        "us_tltr",
        # derivatives and convertible bonds (non-tradable context; the Agent
        # computes basis, PCR and conversion premium itself)
        "fut_basic",
        "fut_mapping",
        "fut_daily",
        "opt_basic",
        "opt_daily",
        "cb_basic",
        "cb_daily",
        "cb_call",
    ),
    "text": (
        # per-stock text (every row carries ts_code)
        "anns_d",
        "research_report",
        "report_rc",
        "irm_qa_sh",
        "irm_qa_sz",
        # market-wide newswire (no ts_code on any row)
        "major_news",
        "news",
        "cctv_news",
        "npr",
    ),
    "fundamentals": FUNDAMENTAL_EVENT_DATASETS,
}


# Close-published daily tables: the row is public on its data date, after the
# close at the latest, so the daily core and the same-day macro tables below
# share one stamp (docs/data-reference.md §3.3).
CLOSE_PUBLISHED_TIME = time(17, 30)

# Post-auction call-auction publication clock: the SSE/SZSE/BSE 09:15-09:25
# opening call auction clears at 09:25 and its clearing price/volume are public
# immediately after 09:25, so a 09:26 pre-open decision clock sees same-day
# stk_auction alongside 08:55 kpl_list and 09:07 prior-day margin/margin_detail.
STK_AUCTION_AVAILABLE_TIME = time(9, 26)
STK_AUCTION_PUBLISH_CLOCK = "09:26:00"

# Normalized overnight announcement publication clock: historical anns_d rows
# carried date-only 00:00:00 / conservative 23:59:59 stamps while modern rows
# carry live rec_time (often D-1 evening or D+1 relay lag). Stamping ann_date at
# the 23:15 cn_nightly_anns_full cutoff gives one consistent D+1 pre-open PIT
# channel across 2015-present without a 1-2 day OOS timing jump, while
# first_seen_at still holds back genuinely late vendor backfills.
ANNS_OVERNIGHT_PUBLISHED_TIME = time(23, 15)


@dataclass(frozen=True)
class DatasetContract:
    dataset: str
    partition_key: str
    available_time: time

    def available_at(self, partition_date: date) -> datetime:
        return datetime.combine(partition_date, self.available_time, tzinfo=CN_TZ)

    @property
    def rule(self) -> str:
        """``available_at_rule`` label for rows stamped by this contract."""
        return f"contract_{self.available_time:%H%M}_from:{self.partition_key}"

    def stamp(self, frame: pd.DataFrame) -> pd.DataFrame:
        """``frame`` with ``available_at``/``available_at_rule`` from this
        contract: the row's partition date at the contract clock, in the raw
        lake's ``YYYY-MM-DD HH:MM:SS+08:00`` form. An unparseable partition date
        leaves ``available_at`` empty, which the PIT wall drops (and counts) in
        the conservative direction like an unparseable raw stamp."""
        dates = pd.to_datetime(frame[self.partition_key].astype(str).str.strip(), format="%Y%m%d", errors="coerce")
        clock = self.available_time
        stamped = dates + pd.Timedelta(hours=clock.hour, minutes=clock.minute, seconds=clock.second)
        out = frame.copy()
        out["available_at"] = stamped.dt.strftime("%Y-%m-%d %H:%M:%S+08:00").fillna("")
        out["available_at_rule"] = self.rule
        return out


# Locally derived events dataset: one order-flow row per stock-day, reduced
# from that trade date's own 1-minute bars (``intraday_flow.py``). Its content
# is fully determined by the session it summarises, so it is public on its data
# date exactly like the daily core and carries the same close stamp. The
# builder writes ``available_at``/``available_at_rule`` into every partition
# from this contract, so the events reader keeps its one raw-stamp path and
# this table stays the single source of the rule.
INTRADAY_FLOW_CONTRACT = DatasetContract(
    dataset="intraday_flow",
    partition_key="trade_date",
    available_time=CLOSE_PUBLISHED_TIME,
)

# The second minute-derived dataset (``intraday_stats.py``: realized moments and
# the intraday return/volume profile) is reduced from the same session by the
# same build, so it takes the flow contract rather than restating it.
INTRADAY_STATS_CONTRACT = replace(INTRADAY_FLOW_CONTRACT, dataset="intraday_stats")

# The coarse intraday bars (``intraday_bars.py``) are that session's minute
# bars aggregated by the same build: every bar of a trade date takes the same
# close stamp, whatever minute it ends on, because the minutes only land at night.
INTRADAY_BARS_CONTRACTS = {
    dataset: replace(INTRADAY_FLOW_CONTRACT, dataset=dataset) for dataset in INTRADAY_BARS_DATASETS
}

# Every dataset the minute-derived build writes, by its contract.
MINUTE_DERIVED_CONTRACTS = (INTRADAY_FLOW_CONTRACT, INTRADAY_STATS_CONTRACT, *INTRADAY_BARS_CONTRACTS.values())

# Raw datasets written outside the updater (scripts/data/build_minute_derived.py,
# launched from cron without the updater lock): no run records their refresh,
# and a staged file in their directories may belong to a build still running.
LOCALLY_DERIVED_DATASETS = frozenset(contract.dataset for contract in MINUTE_DERIVED_CONTRACTS)


def default_tushare_contracts() -> dict[str, DatasetContract]:
    return {
        "daily": DatasetContract(
            dataset="daily",
            partition_key="trade_date",
            available_time=CLOSE_PUBLISHED_TIME,
        ),
        "daily_basic": DatasetContract(
            dataset="daily_basic",
            partition_key="trade_date",
            available_time=time(18, 0),
        ),
        "adj_factor": DatasetContract(
            dataset="adj_factor",
            partition_key="trade_date",
            available_time=time(9, 30),
        ),
        "stk_limit": DatasetContract(
            dataset="stk_limit",
            partition_key="trade_date",
            available_time=time(8, 45),
        ),
        "suspend_d": DatasetContract(
            dataset="suspend_d",
            partition_key="trade_date",
            available_time=time(8, 45),
        ),
    }


# Same-day published macro tables. The ingest adapter stamps every macro row
# on the conservative date-EOD placeholder (23:59:59), which the 23:35 evening
# node can only release a day late (T rows first visible at T+2). These tables
# are public on their data date -- exchange index/industry bars, exchange
# statistics and market money flow, repo and derivative settlements after the
# close, SHIBOR/LPR fixings before noon -- and the same night's evening job
# (cn_evening_full, macro tier) lands them, so the snapshot re-stamps their rows
# on the daily core's close contract: T rows roll in at T+1, exactly as Paper
# sees them once that job has landed. Registries stamp on the listing day; the
# listing notice precedes it, so its close is still conservative. Delayed
# releases (monthly/quarterly statistics, broker_recommend), announcement
# tables keyed by ann_date (cb_call) and the global tier (its data date closes
# after the evening launch and lands a night later) keep the adapter's stamp.
#
# index_weight is the one month-end table in the family: one cross-section per
# index per month, stamped on the last trading day of that month and carrying
# no available_at of its own. It takes the same close stamp for the same
# reason -- the file describes that day's close and is a function of it, index
# reviews are announced ahead of their effective date, and the reference sweep
# inside the same evening job lands it -- so a cross-section dated T is first
# readable at T+1 pre-open like every other row here. A decision day between
# two cross-sections therefore reads the latest one dated at or before it; what
# that implies for membership is a documented risk (data docs §4).
MACRO_DATASET_CONTRACTS: dict[str, DatasetContract] = {
    dataset: DatasetContract(
        dataset=dataset,
        partition_key=partition_key,
        available_time=CLOSE_PUBLISHED_TIME,
    )
    for dataset, partition_key in (
        ("shibor", "date"),
        ("shibor_quote", "date"),
        ("shibor_lpr", "date"),
        ("repo_daily", "trade_date"),
        ("index_daily", "trade_date"),
        ("index_dailybasic", "trade_date"),
        ("sw_daily", "trade_date"),
        ("ci_daily", "trade_date"),
        ("ths_daily", "trade_date"),
        ("daily_info", "trade_date"),
        ("sz_daily_info", "trade_date"),
        ("moneyflow_mkt_dc", "trade_date"),
        ("fut_basic", "list_date"),
        ("fut_mapping", "trade_date"),
        ("fut_daily", "trade_date"),
        ("opt_basic", "list_date"),
        ("opt_daily", "trade_date"),
        ("cb_basic", "list_date"),
        ("cb_daily", "trade_date"),
        ("index_weight", "trade_date"),
    )
}


# ---- Timeview refresh nodes (docs/ENVIRONMENT_DESIGN.md) ----
#
# The Timeview replays the real local-DB refresh cadence: a dataset row
# is visible only once the cron job that lands it has finished writing. Each node
# below mirrors one data-landing job in configs/tushare_update_schedule.json:
# ``start`` is the installed crontab launch time (Asia/Shanghai), and
# ``duration_minutes`` is the measured refresh cost, so the view does not see the
# data until ``ready_at = start + duration_minutes``. Audit-only jobs (the nightly
# full audit, the daily text audit, the revision sentinel, the 09:20 event-flow
# audit) land no new data
# and are deliberately NOT nodes. ``test_*`` drift guards assert every node name is
# a real cron job and that the audit jobs stay excluded.


@dataclass(frozen=True)
class RefreshNode:
    """One data-landing refresh job: launches at ``start`` and is queryable from
    ``ready_at = start + duration_minutes`` (possibly the next calendar day)."""

    name: str
    start: time
    duration_minutes: int

    def start_at(self, day: date) -> datetime:
        return datetime.combine(day, self.start, tzinfo=CN_TZ)

    def ready_at(self, day: date) -> datetime:
        return self.start_at(day) + timedelta(minutes=self.duration_minutes)


REFRESH_NODES: dict[str, RefreshNode] = {
    # Evening rolling-window update: A-share daily core, money flow, block trade,
    # holders/repurchase/float/top-list and macro. Minute history lands through
    # cn_nightly_intraday_minutes (01:30), inside this node's window, and is
    # gated on this node.
    # Real dispatches have exceeded the former 150-minute estimate (one reached
    # 169 minutes). Historical replays have no per-run completion ledger, so use
    # a conservative 210-minute fallback (03:05) rather than knowingly exposing
    # rows before the observed job completed.
    "cn_evening_full": RefreshNode("cn_evening_full", time(23, 35), 210),
    # Bulk text-evidence landing, every calendar evening (see TEXT_NODE below).
    # The tier step measured 177s inside the evening update; 15 min keeps the
    # boundary conservative and still clears the 23:35 evening launch.
    "cn_nightly_text_full": RefreshNode("cn_nightly_text_full", time(23, 15), 15),
    # Announcement titles from the official service, every calendar evening.
    # Same launch as the text job (the updater lock serialises them), so anns_d
    # keeps the 23:15 cutoff it had when the text job landed it; a run that
    # waits for the lock fetches later than the cutoff, never earlier.
    "cn_nightly_anns_full": RefreshNode("cn_nightly_anns_full", time(23, 15), 15),
    # Ann-date disclosure tables (holder counts/trades, top-10 holders,
    # repurchases), every calendar day (~one row in ten announces on a
    # weekend). The job runs at the end of the chain, after the morning's last
    # Paper run: rows announced on day D become visible at D+1 09:55 (an 08:00
    # decision sees stk_holdertrade, stamped 19:00, from D+2 instead of D+1;
    # the other tables are stamped 23:59:59 and stay at D+2).
    "cn_nightly_disclosure_full": RefreshNode("cn_nightly_disclosure_full", time(9, 45), 10),
    # Global tier (overseas indices, FX, US rates, economic calendar), every
    # calendar evening: these sources publish through A-share holidays, and
    # the trading-day evening job alone left the first post-holiday open up to
    # seven overseas sessions stale (measured National Day 2025).
    "cn_nightly_global_full": RefreshNode("cn_nightly_global_full", time(23, 25), 15),
    # Fundamental PIT event index build (financial filings become queryable).
    # Full-window rebuild+audit measured 18m13s on first run (2026-08-08 run,
    # 20200101..20260807); 30 min keeps the boundary conservative.
    "cn_nightly_pit_event_build": RefreshNode("cn_nightly_pit_event_build", time(3, 35), 30),
    # Pre-open board-trading backfill (kpl_list etc.).
    "cn_preopen_board_backfill_0850": RefreshNode("cn_preopen_board_backfill_0850", time(8, 50), 5),
    # Same-day margin_secs (shortable universe) first attempt + retry.
    "cn_preopen_margin_secs_backfill_0903": RefreshNode("cn_preopen_margin_secs_backfill_0903", time(9, 3), 2),
    "cn_preopen_margin_secs_retry_0913": RefreshNode("cn_preopen_margin_secs_retry_0913", time(9, 13), 2),
    # Previous-day margin / margin_detail first attempt + retry.
    "cn_preopen_margin_backfill_0905": RefreshNode("cn_preopen_margin_backfill_0905", time(9, 5), 2),
    "cn_preopen_margin_retry_0915": RefreshNode("cn_preopen_margin_retry_0915", time(9, 15), 2),
    # Same-day exact opening-auction capture. Agent visibility uses each
    # partition's observed row-level available_at; the node remains the cron
    # drift/lifecycle record and covers the 09:27 polling window.
    "cn_open_auction_capture_0927": RefreshNode("cn_open_auction_capture_0927", time(9, 27), 4),
}

EVENING_NODE = "cn_evening_full"
PIT_EVENT_NODE = "cn_nightly_pit_event_build"
# Text publishes on weekends and holidays, so its landing job uses a natural-day
# window and runs every calendar evening: no NODE_ACTIVE_WEEKDAYS entry, and the
# boundary it defines is a genuine daily one.
TEXT_NODE = "cn_nightly_text_full"
# The evening job resolves its end date to the latest SSE open day and skips an
# already-successful identical range. Weekend launches therefore do not create
# visibility boundaries. Weekday exchange holidays still need a future trading-
# calendar/observed-completion ledger for exact modelling.
NODE_ACTIVE_WEEKDAYS: dict[str, frozenset[int]] = {
    EVENING_NODE: frozenset(range(5)),
    # The job builds through the session on or before its launch date, so a
    # launch on session D publishes every filing stamped through D 03:35,
    # holiday filings included on the first session after a holiday. Monday
    # through Friday produce a new range; weekend launches resolve to Friday
    # and are skipped (the Saturday deep-update chain rebuilds through
    # Friday). The node keeps the Tuesday-Saturday cutoffs of the earlier
    # previous-session end: identical on Tuesday-Friday, while a Monday
    # decision still sees only filings stamped through Saturday 03:35 and the
    # weekend's wait for Tuesday -- later than the Monday build holds them,
    # never earlier.
    PIT_EVENT_NODE: frozenset(range(1, 6)),
}

# Whole-domain node assignment (a domain file's rows all roll on the same node).
DOMAIN_REFRESH_NODES: dict[str, tuple[str, ...]] = {
    "daily": (EVENING_NODE,),
    "intraday_1min": (EVENING_NODE,),
    # The macro file mixes A-share series with the global tier, whose landing
    # jobs run on different calendars; the replay view therefore gates macro
    # rows PER DATASET (MACRO_DATASET_REFRESH_NODES below). A domain-level
    # node union is a proven early-visibility bias: domestic macro rows carry
    # weekend available_at stamps (month-end EODs, weekend repo/shibor dates)
    # that the weekend global runs never ingest, yet a union cutoff would
    # expose them a day and a half before the Monday evening landing. This
    # whole-domain entry stays the conservative evening node for any
    # domain-level consumer.
    "macro": (EVENING_NODE,),
    # Auction is deliberately not node-gated: each row carries the uniform
    # 09:26 post-auction publish stamp and Timeview advances on that timestamp.
    "auction": (),
    "fundamentals": (PIT_EVENT_NODE,),
}

# Per-dataset overrides inside the events domain (default = cn_evening_full).
EVENT_DATASET_REFRESH_NODES: dict[str, tuple[str, ...]] = {
    "margin_secs": ("cn_preopen_margin_secs_backfill_0903", "cn_preopen_margin_secs_retry_0913"),
    "margin": ("cn_preopen_margin_backfill_0905", "cn_preopen_margin_retry_0915"),
    "margin_detail": ("cn_preopen_margin_backfill_0905", "cn_preopen_margin_retry_0915"),
    # Board-trading sources publishing next-day ~08:30: the 08:50 pre-open
    # backfill is their real landing job (the evening node refines backfills).
    "kpl_list": (EVENING_NODE, "cn_preopen_board_backfill_0850"),
    "limit_step": (EVENING_NODE, "cn_preopen_board_backfill_0850"),
    "limit_cpt_list": (EVENING_NODE, "cn_preopen_board_backfill_0850"),
    # limit_list_ths / ths_hot / dc_hot / hm_detail / hm_list land in the
    # evening window only — the default node is already correct for them.
    # The minute-derived datasets (intraday_flow, intraday_stats and the
    # intraday bars) keep the default node too: they are
    # derived from the minute partitions cn_nightly_intraday_minutes lands
    # inside the evening node's window, and their build runs inside that window
    # as well (ops/cron/tushare_update.cron), so their rows become queryable on
    # the same boundary as the minutes they summarise.
    # Ann-date disclosure tables land via their own natural-day job at 09:45
    # (an announcement of day D, weekends included, becomes visible at D+1
    # 09:55, matching live).
    "top10_holders": ("cn_nightly_disclosure_full",),
    "top10_floatholders": ("cn_nightly_disclosure_full",),
    "stk_holdernumber": ("cn_nightly_disclosure_full",),
    "stk_holdertrade": ("cn_nightly_disclosure_full",),
    # The sell-side forecast slice is the text dataset of the same name read
    # by the events domain: its rows land with the natural-day text job, so
    # the numbers and the title of one report become visible together.
    "report_rc": (TEXT_NODE,),
}

# Per-dataset overrides inside the text domain (default = TEXT_NODE). No text
# job runs before the open, so no text table gains rows between the evening
# text jobs and the open, and cctv_news and news follow the evening node for
# their whole history. anns_d is landed by its own job and stamped uniformly on
# ann_date at 23:15 so historical date-only rows and modern rec_time rows share
# the same D+1 overnight visibility channel.
TEXT_DATASET_REFRESH_NODES: dict[str, tuple[str, ...]] = {"anns_d": ("cn_nightly_anns_full",)}
TEXT_DATASET_CONTRACTS: dict[str, DatasetContract] = {
    "anns_d": DatasetContract(
        dataset="anns_d",
        partition_key="ann_date",
        available_time=ANNS_OVERNIGHT_PUBLISHED_TIME,
    ),
}

# Per-dataset overrides inside the macro domain (default = cn_evening_full).
# The global tier lands via its own natural-day job; every other macro dataset
# stays on the trading-evening node so its weekend-stamped rows (month-end
# EODs and the like) wait for the run that actually ingests them.
MACRO_DATASET_REFRESH_NODES: dict[str, tuple[str, ...]] = {
    "index_global": ("cn_nightly_global_full",),
    "fx_daily": ("cn_nightly_global_full",),
    "us_tycr": ("cn_nightly_global_full",),
    "us_trycr": ("cn_nightly_global_full",),
    "us_tbr": ("cn_nightly_global_full",),
    "us_tltr": ("cn_nightly_global_full",),
    "eco_cal": ("cn_nightly_global_full",),
}


def node_visible_cutoff(node: RefreshNode, when: datetime) -> datetime | None:
    """Latest daily instance of ``node`` already finished by ``when``; returns its
    ``start`` instant (the availability cutoff) or None if none has completed yet.

    A row is visible under this node when its ``available_at`` is at or before the
    returned cutoff. Searching back ten days crosses weekends and ordinary
    holiday gaps.
    """
    if when.tzinfo is None:
        when = when.replace(tzinfo=CN_TZ)
    base_day = when.astimezone(CN_TZ).date()
    active_weekdays = NODE_ACTIVE_WEEKDAYS.get(node.name)
    for delta in range(10):
        day = base_day - timedelta(days=delta)
        if active_weekdays is not None and day.weekday() not in active_weekdays:
            continue
        if node.ready_at(day) <= when:
            return node.start_at(day)
    return None


def visible_cutoff(node_names: tuple[str, ...], when: datetime) -> datetime | None:
    """Availability cutoff under any of ``node_names`` at ``when``: the most recent
    completed node's start instant (later node refines an earlier one)."""
    cutoffs = [
        cutoff
        for name in node_names
        if (cutoff := node_visible_cutoff(REFRESH_NODES[name], when)) is not None
    ]
    return max(cutoffs) if cutoffs else None


def next_visible_boundary(node_names: tuple[str, ...], when: datetime) -> datetime | None:
    """Earliest future ``ready_at`` among ``node_names``.

    Timeview uses this as a fast gate between refreshes. Boundaries are strict:
    a node ready exactly at ``when`` has already been processed and the next
    scheduled instance is returned.
    """
    if not node_names:
        return None
    if when.tzinfo is None:
        when = when.replace(tzinfo=CN_TZ)
    local_when = when.astimezone(CN_TZ)
    base_day = local_when.date()
    candidates = [
        ready_at
        for name in node_names
        for delta in range(-1, 11)
        if (
            (active_weekdays := NODE_ACTIVE_WEEKDAYS.get(name)) is None
            or (base_day + timedelta(days=delta)).weekday() in active_weekdays
        )
        if (ready_at := REFRESH_NODES[name].ready_at(base_day + timedelta(days=delta))) > local_when
    ]
    return min(candidates) if candidates else None


def domain_visible_cutoff(domain: str, when: datetime) -> datetime | None:
    """Timeview availability cutoff for a whole-domain file at ``when``."""
    return visible_cutoff(DOMAIN_REFRESH_NODES.get(domain, (EVENING_NODE,)), when)


def domain_next_visible_boundary(domain: str, when: datetime) -> datetime | None:
    """Next Timeview refresh boundary for a whole-domain file."""
    return next_visible_boundary(DOMAIN_REFRESH_NODES.get(domain, (EVENING_NODE,)), when)


def event_dataset_visible_cutoff(dataset: str, when: datetime) -> datetime | None:
    """Timeview availability cutoff for one events-domain dataset at ``when``."""
    return visible_cutoff(EVENT_DATASET_REFRESH_NODES.get(dataset, (EVENING_NODE,)), when)


def event_dataset_next_visible_boundary(dataset: str, when: datetime) -> datetime | None:
    """Next Timeview refresh boundary for one events-domain dataset."""
    return next_visible_boundary(EVENT_DATASET_REFRESH_NODES.get(dataset, (EVENING_NODE,)), when)


def macro_dataset_visible_cutoff(dataset: str, when: datetime) -> datetime | None:
    """Timeview availability cutoff for one macro-domain dataset at ``when``."""
    return visible_cutoff(MACRO_DATASET_REFRESH_NODES.get(dataset, (EVENING_NODE,)), when)


def macro_dataset_next_visible_boundary(dataset: str, when: datetime) -> datetime | None:
    """Next Timeview refresh boundary for one macro-domain dataset."""
    return next_visible_boundary(MACRO_DATASET_REFRESH_NODES.get(dataset, (EVENING_NODE,)), when)


def text_dataset_visible_cutoff(dataset: str, when: datetime) -> datetime | None:
    """Timeview availability cutoff for one text-domain dataset at ``when``."""
    return visible_cutoff(TEXT_DATASET_REFRESH_NODES.get(dataset, (TEXT_NODE,)), when)


def text_dataset_next_visible_boundary(dataset: str, when: datetime) -> datetime | None:
    """Next Timeview refresh boundary for one text-domain dataset."""
    return next_visible_boundary(TEXT_DATASET_REFRESH_NODES.get(dataset, (TEXT_NODE,)), when)
