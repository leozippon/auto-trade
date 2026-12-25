"""What the rounds send alike, stated once.

A round file is its experiments and their directives. The values several rounds share
-- the geometry and dataset selection a seed was prebuilt for, the acceptance
rules and the round-level parameters -- live here, and a round imports them from
here and from `_round`, never from another round file, so a round can close
without its values moving.

Experiments have been created under every value below. A round that needs another
value adds a new name rather than editing one in place. The one exception is a
key the console retires: it leaves every profile, so that a round built from
one is accepted (the deflated-Sharpe bars and the replay-year budget left on
2026-11-06; git history keeps what the closed rounds sent). No profile states
`research_years`: how many of a geometry's years a session researches on is
each experiment's choice, which every round states for its experiments.
"""

from __future__ import annotations

from autotrade.pipelines.experiment_params import (
    POST_AUCTION_INFERENCE_TIME,
    STANDARD_TEN_YEAR_EVENTS_DATASETS,
    STANDARD_TEN_YEAR_TEXT_DATASETS,
)

CSI1000 = "000852.SH"

# The console's default selection is the ten-year one every current round runs:
# ten August-July research years from 2015-08 (``config.DEFAULT_RESEARCH_GEOMETRY``),
# decision views reaching 132 months back, the ten default fundamentals, the
# index and Shenwan macro datasets and the announcement titles, with events off
# (``experiment_params.DataParams``), prebuilt as the console's default seed
# (``config.DEFAULT_PIT_VIEWS_SEED``). A round relies on it through
# ``_round.BASE_EXPECTED_DEFAULTS``, which stops the launcher if the console's
# defaults move.
#
# That selection graded against CSI 1000, which drew down 48 % over the
# eight years from 2017-07, hence the 0.55 equity drawdown limit round 20261005
# set for the index. New rounds on the modern 10-year profile decide at 09:26
# post-auction (seeing same-day 09:26 stk_auction, 08:55 kpl_list, and 09:07
# prior-day margin/margin_detail before the 09:30 continuous open), while stored
# historical experiments retain their stamped 08:00 params.json unchanged.
FUND_TITLE_TEN_YEAR_CSI1000: dict[str, object] = {
    "benchmark_index": CSI1000,
    "inference_time": POST_AUCTION_INFERENCE_TIME,
    "max_drawdown": 0.55,
    "active_max_drawdown": 0.30,
}

# Standard modern 10-year high-signal PIT selection: post-auction 09:26 decision
# clock plus moneyflow, margin_detail, report_rc, stk_holdertrade, cyq_perf,
# intraday_stats, and intraday_flow alongside anns_d, news, and research_report.
STANDARD_TEN_YEAR_PIT_VIEWS_SEED = "data/pit_views_seed_research_10y_post_auction_20261225"
STANDARD_TEN_YEAR_SELECTION: dict[str, object] = {
    "include_events": True,
    "events_datasets": list(STANDARD_TEN_YEAR_EVENTS_DATASETS),
    "text_datasets": list(STANDARD_TEN_YEAR_TEXT_DATASETS),
    "include_intraday": False,
}
POST_AUCTION_TEN_YEAR_CSI1000: dict[str, object] = {
    **FUND_TITLE_TEN_YEAR_CSI1000,
    **STANDARD_TEN_YEAR_SELECTION,
}

# The default ten-year selection plus the thirty-minute intraday bars, its one
# events dataset, and the broker research reports and news beside the
# announcement titles: what fits the ZGCA instance's personal-storage quota,
# where five-minute bars do not. Its seed is prebuilt by
# scripts/data/prebuild_pit_views_seed.py with exactly these fields as its
# snapshot overrides.
BARS30_TEXT_TEN_YEAR_PIT_VIEWS_SEED = "data/pit_views_seed_research_10y_bars30text_20261202"
BARS30_TEXT_TEN_YEAR_SELECTION: dict[str, object] = {
    "include_events": True,
    "events_datasets": ["intraday_bars_30min"],
    "text_datasets": ["anns_d", "news", "research_report"],
    "include_intraday": False,
}
