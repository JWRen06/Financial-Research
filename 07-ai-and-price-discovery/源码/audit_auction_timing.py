"""Locate excess index-rebalance volume on the public NYSE closing-auction clock."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from audit_index_review import (
    AUCTION_MINUTES,
    EVENT,
    SHORT_SESSION,
    START,
    auction_panels,
    exposures,
    historical_panels,
    match_sample,
    pair_metric,
)


def standardized_excess(panel, mean_daily):
    return (panel - panel.iloc[:-1].mean()) / mean_daily * 100


def summarize_clock(group, paired_by_minute, final, daily):
    mean_daily = daily.iloc[:-1].mean()
    close_gap = pair_metric(standardized_excess(final, mean_daily), group)
    close_event = close_gap.loc[EVENT]
    print(f"Matched sample: {len(group)} pairs; {len(daily)} dates.")
    print(f"Final auction volume difference: {close_event.mean():.5f} percentage points.")
    rows = []
    for minute, snapshot in paired_by_minute.items():
        early = pair_metric(standardized_excess(snapshot, mean_daily), group)
        later = pair_metric(standardized_excess(final - snapshot, mean_daily), group)
        np.testing.assert_allclose(early + later, close_gap, atol=1e-12)
        event = early.loc[EVENT]
        all_dates = early.mean(axis=1)
        ratio = (snapshot / final).loc[EVENT]
        prior = (snapshot / final).iloc[:-1].median()
        share = event.sum() / close_event.sum()
        leave_one = (event.sum() - event) / (close_event.sum() - close_event).replace(0, np.nan)
        rows.append({
            "minute": minute,
            "paired_pp": event.mean(),
            "after_snapshot_pp": later.loc[EVENT].mean(),
            "share_excess_pct": 100 * share,
            "event_rank": 1 + int(all_dates.iloc[:-1].gt(event.mean()).sum()),
            "positive_pairs": int(event.gt(0).sum()),
            "loo_min_pct": 100 * leave_one.min(),
            "loo_max_pct": 100 * leave_one.max(),
            "target_paired_final_pct": 100 * ratio[group["target"]].mean(),
            "control_paired_final_pct": 100 * ratio[group["control"]].mean(),
            "target_prior_paired_final_pct": 100 * prior[group["target"]].mean(),
            "control_prior_paired_final_pct": 100 * prior[group["control"]].mean(),
            "prior_month_end_pp": all_dates.loc[pd.Timestamp(START)],
        })
    print(pd.DataFrame(rows).round(4).to_string(index=False))
    first_gap = pair_metric(standardized_excess(next(iter(paired_by_minute.values())), mean_daily), group)
    print(group.set_index("target")[["control", "direction", "size_ratio"]].assign(
        first_snapshot_pp=first_gap.loc[EVENT], final_auction_pp=close_event).round(5).to_string())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("holdings", type=Path, help="Frozen ETF holdings archive")
    parser.add_argument("daily", type=Path, help="Frozen Nasdaq daily price and volume archive")
    parser.add_argument("closing", type=Path, help="Frozen NYSE closing auction charts")
    args = parser.parse_args()
    pairs = match_sample(exposures(args.holdings))
    pairs = pairs.loc[pairs["exchange"] == "NYSE"].copy()
    symbols = sorted(set(pairs["target"]) | set(pairs["control"]))
    histories = historical_panels(args.daily, symbols, freeze=None)
    calendar = histories[symbols[0]].index
    dates = calendar[calendar < SHORT_SESSION][-20:].append(pd.DatetimeIndex([EVENT]))
    closing = auction_panels(args.closing, symbols, dates, freeze=None)
    daily = pd.DataFrame({symbol: histories[symbol].loc[dates, "volume"] for symbol in symbols})
    final = pd.DataFrame({symbol: closing[symbol]["auction_volume"] for symbol in symbols})
    if not ((daily - final) > 0).all().all():
        raise ValueError("NYSE auction volume should be a subset of consolidated volume")
    paired_by_minute = {}
    for stamp in AUCTION_MINUTES[:5]:
        minute = stamp[:5]
        paired_by_minute[minute] = pd.DataFrame({symbol: closing[symbol][f"paired_{minute}"] for symbol in symbols})
    exceeds_final = sum((panel > final).to_numpy().sum() for panel in paired_by_minute.values())
    print(f"Pre-close paired averages above eventual auction size: "
          f"{exceeds_final}/{len(paired_by_minute) * final.size}.")
    summarize_clock(pairs, paired_by_minute, final, daily)
    summarize_clock(pairs.loc[pairs["size_ratio"] <= 3], paired_by_minute, final, daily)


if __name__ == "__main__":
    main()
