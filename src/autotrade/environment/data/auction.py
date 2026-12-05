from __future__ import annotations

from collections.abc import Mapping

import numpy as np
import pandas as pd

# The factor that scales a market bucket's 09:30 minute-bar volume and amount
# to the live ``stk_auction`` source; every other bucket keeps 1.0.
AUCTION_CORRECTION_FACTORS: Mapping[str, float] = {"sz_main_00": 0.76, "sz_gem_30": 0.58}
AUCTION_CORRECTION_RULE_ID = "minute_0930_to_live_stk_auction_by_market_bucket"


def market_bucket(ts_code: object) -> str:
    text = str(ts_code or "").strip().upper()
    if text.endswith(".SZ") and text.startswith("00"):
        return "sz_main_00"
    if text.endswith(".SZ") and text.startswith("30"):
        return "sz_gem_30"
    if text.endswith(".SH") and text.startswith("60"):
        return "sh_main_60"
    if text.endswith(".SH") and text.startswith("68"):
        return "sh_star_68"
    if text.endswith(".BJ"):
        return "bj"
    return "other"


def is_open_auction_time(value: object) -> bool:
    text = str(value or "").strip()
    return "09:30" in text[:19]


def apply_open_auction_correction(frame: pd.DataFrame) -> pd.DataFrame:
    """Return a copy with corrected PIT volume/amount columns.

    Raw ``stk_mins`` files are immutable, so the correction is written to
    ``vol_pit``/``amount_pit`` beside ``vol``/``amount``. It is limited to
    09:30 minute bars: closing auction bars and non-Shenzhen buckets keep
    factor 1.0.
    """

    missing = [column for column in ("ts_code", "trade_time", "vol", "amount") if column not in frame.columns]
    if missing:
        raise ValueError(f"auction correction missing required columns: {missing}")

    out = frame.copy()

    # Replay slots contain tens of millions of rows but only a few thousand
    # distinct codes and a few hundred distinct minute stamps per partition.
    # Factorize first, evaluate the scalar contract once per distinct value,
    # then expand through integer indexing.  This avoids both per-row Python
    # calls and full-column string normalization/allocation.
    code_ids, unique_codes = pd.factorize(out["ts_code"], sort=False)
    unique_buckets = np.asarray([market_bucket(value) for value in unique_codes], dtype=object)
    bucket_values = np.full(len(out), "other", dtype=object)
    valid_codes = code_ids >= 0
    bucket_values[valid_codes] = unique_buckets[code_ids[valid_codes]]
    buckets = pd.Series(bucket_values, index=out.index, dtype="object")

    time_ids, unique_times = pd.factorize(out["trade_time"], sort=False)
    unique_open = np.asarray([is_open_auction_time(value) for value in unique_times], dtype=bool)
    open_values = np.zeros(len(out), dtype=bool)
    valid_times = time_ids >= 0
    open_values[valid_times] = unique_open[time_ids[valid_times]]

    unique_factors = np.asarray([AUCTION_CORRECTION_FACTORS.get(bucket, 1.0) for bucket in unique_buckets], dtype=float)
    factors = np.ones(len(out), dtype=float)
    factors[valid_codes] = unique_factors[code_ids[valid_codes]]
    factors[~open_values] = 1.0

    out["auction_market_bucket"] = buckets
    out["auction_open_bar"] = open_values
    out["vol_pit"] = pd.to_numeric(out["vol"], errors="coerce") * factors
    out["amount_pit"] = pd.to_numeric(out["amount"], errors="coerce") * factors
    out["auction_vol_correction_factor"] = factors
    out["auction_amount_correction_factor"] = factors
    corrected = open_values & (factors != 1.0)
    rules = np.full(len(out), "none", dtype=object)
    rules[corrected] = AUCTION_CORRECTION_RULE_ID
    out["auction_correction_rule"] = rules
    return out
