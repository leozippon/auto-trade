#!/usr/bin/env python
"""The 2026-12-07 round: two full strategy-research arms on kimi-k3.1-pro, one after another on the ZGCA A100.

The round follows the owner's request of 2026-12-06 (how a strategy trades
as a first-class research focus) as the owner's decision of 2026-12-08 reads
it: trading is explored inside each experiment, together with its signal and
model, never in a separate experiment on a fixed reference signal. The e2e
Pack's references/proposal.md quotes both verbatim. In both arms a trading
choice is read against the candidate's own scores traded plainly: the same
breadth and calendar cadence, equal money per name, entrants and leavers at
the 09:30 open, nothing else; the session builds that control leg from its
own candidate, so neither arm ships a starter.

`open_200k_10y_kimi_zgca_20261207` mounts no Pack: its directive leaves
data, method and model free and makes how the strategy trades (session and
limit orders, cadence, sizing, cash and exposure, exits) part of the same
research. It also shows whether the current harness drives deep research and
budget use on its own.
`e2e_200k_10y_kimi_zgca_20261207` mounts pack `e2e_200k_20261207`:
end-to-end, cost-aware portfolio learning, a model that outputs holdings or
trades and is trained on return after this account's costs, its
turnover-aware construction learned or designed with the signal; read
against the same model's scores traded plainly, against that plain form at a
matched turnover and against the same network trained on a prediction loss
with the construction fitted after it. Its payload carries Lim, Zohren and
Roberts (Sharpe-loss networks), the No-Transaction Band network,
Garleanu-Pedersen, Boyd et al.'s Markowitz reference code and Qlib's
strategy code; the pre-flight holds it to the Pack's PAYLOAD.sha256.

Both arms run their main conversation on the relay's kimi-k3.1-pro and their
sub-agents and compaction on DeepSeek-V4.1-Flash, the console's defaults for
those roles: the owner's instruction of 2026-12-09 keeps Flash off the main
conversation. A relay probe that day chose Kimi over gemini-4-neon and
gemini-4-carbon: all three called tools reliably, gemini-4-carbon served
nothing from cache, and of the two that did, Kimi costs about two thirds of
gemini-4-neon per token and thought several times shorter at the same effort.

The two share the seed of round 20261127, whose selection adds the
thirty-minute bars, the research reports and the news to the default one
(`_profiles.py`). The instance's fill loop holds both until that seed's
prebuild has finished, then creates the first once the card is free and the
second once the first has ended:

    ~/miniconda3/envs/quant/bin/python ops/zgca/zgca.py run scripts/experiments/create_round_20261207.py --fill

`--dry-run` with the port contacts no console and creates nothing: it runs the
console's create-time pre-flight, the Pack's payload check included, prints
what each experiment sends, and, unless a smoke record already covers the
contract template on this seed, replays the template from every research-year
start and over the full span.
"""

from __future__ import annotations

import sys
from pathlib import Path

# Appended, not prepended: the repository root carries directories named `data`,
# `logs` and `results`, which must never shadow an installed package. The
# launcher pins this repo's `src/` itself.
_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.append(str(_REPO_ROOT))

from scripts.experiments._profiles import (
    BARS30_TEXT_TEN_YEAR_PIT_VIEWS_SEED,
    BARS30_TEXT_TEN_YEAR_SELECTION,
    FUND_TITLE_TEN_YEAR_CSI1000,
)
from scripts.experiments._round import PACKS_DIR, Round

# The main conversation on Kimi, a model other than the console default and so
# the experiment's own declaration; the sub-agents and compaction keep the
# console's DeepSeek-V4.1-Flash, which `_round` pins.
KIMI_MAIN = {"model": "kimi-k3.1-pro"}

# The arm without a Pack: its direction is this directive alone. The plain form
# is worded as the e2e Pack's README defines it.
OPEN_DIRECTIVE = (
    "方向不限：用哪些数据、什么方法与模型，都由会话自主决定。怎样交易与选股同样是研究的一部分："
    "在哪个时段下单、用不用限价，多久调一次仓，每只股票给多少钱，留多少现金、暴露随什么变，何时退出，"
    "都与数据、方法和模型一起研究。每个这样的选择，都相对同一信号的朴素形式来读：候选自己的分数，"
    "同样的持仓只数与日历调仓节奏；每只等额；新进的在 09:30 开盘买入、掉出的在 09:30 开盘卖出；"
    "此外什么都不做。"
)
# The Pack states the direction, the owner's words and the controls; the
# directive only sends the session there.
PACK_DIRECTIVE = "研究方向与所有者的要求在 `refs/README.md`；在它之内，方法与资源使用由会话自主决定。"

# File order is the fill order: the instance has one card, so they run one
# after another in this order.
EXPERIMENTS: dict[str, dict[str, str]] = {
    "open_200k_10y_kimi_zgca_20261207": {**KIMI_MAIN, "research_directive": OPEN_DIRECTIVE},
    "e2e_200k_10y_kimi_zgca_20261207": {
        **KIMI_MAIN,
        "workspace_reference": f"{PACKS_DIR}/e2e_200k_20261207",
        "research_directive": PACK_DIRECTIVE,
    },
}

ROUND = Round(
    experiments=EXPERIMENTS,
    pit_views_seed=BARS30_TEXT_TEN_YEAR_PIT_VIEWS_SEED,
    overrides={
        **FUND_TITLE_TEN_YEAR_CSI1000,
        **BARS30_TEXT_TEN_YEAR_SELECTION,
        "research_years": 7,
        "permitted_boards": ["main", "gem"],
        # The instance's one A100, claimed by the console when it starts the
        # worker; six concurrent replays in `validate`, so a full batch of six
        # candidates replays at once.
        "gpu_count": 1,
        "batch_validate_max_concurrency": 6,
        # With the console's week of research time, 19,200 model calls, 36
        # null controls and USD 150. At the threshold below, a Kimi call with
        # its prompt ~95% cached and a 4k-token reply costs about USD 0.10 at
        # most, so the spend covers 1,500 or more main calls, twice the 740
        # calls of the busiest past session.
        "max_api_spend_usd": 150.0,
        "max_llm_calls": 19_200,
        "max_null_controls": 36,
        # The threshold round 20261113b's Flash arm ran with; it also bounds
        # what each Kimi call re-reads.
        "compact_token_threshold": 221_184,
        # The strategy limits the prompt states as the compute budget; the
        # session container takes the same memory.
        "strategy_inference_timeout_seconds": 3_600,
        "strategy_fit_timeout_seconds": 7_200,
        "strategy_memory": "64g",
    },
)


if __name__ == "__main__":
    raise SystemExit(ROUND.main(sys.argv, __doc__))
