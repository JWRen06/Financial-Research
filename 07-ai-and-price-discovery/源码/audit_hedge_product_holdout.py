"""Transfer an unchanged ETF hedge rule to an index-based managed-futures ETF."""

import argparse
import hashlib
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np

from audit_etf_hedge_replay import (
    ARCHIVE, CLOSE_ARCHIVE, END, TEST_START_TRADE, follow_inside_band,
    market_returns, nasdaq_closes, rolling_schedule,
)
from audit_hedge_stress import (
    FIXED_BAND, VOL_ARCHIVE, VAR_LOOKBACK, conditional_variance_intervals,
    replay_paths, strict_vix_episode_sensitivity, summarize, varying_band, volatility_closes,
)


HOLDOUT = ARCHIVE.with_name("KMLM收盘价与分配归档_2026-12-05.zip")
CLOSES = "nasdaq-KMLM-close.json"
PAYOUTS = "issuer-distributions.json"
PRICE_URL = f"https://api.nasdaq.com/api/quote/KMLM/historical?assetclass=etf&fromdate=2022-03-07&todate={END}&limit=2000"
FUND_URL = "https://kraneshares.com/etf/kmlm/"


def archive_holdout(directory, output):
    publication = {
        "source": FUND_URL, "ex_dates_and_cash_per_share_usd": {
            "2022-12-28": 4.037692, "2024-12-17": 0.230111, "2025-12-22": 1.303457,
        },
        "market_return_crosschecks_as_of_2026_09_30": {"quarter": 0.1297, "ytd": 0.1981, "year": 0.2124},
    }
    files = {CLOSES: (directory / CLOSES).read_bytes(), PAYOUTS: json.dumps(publication, indent=2).encode()}
    manifest = {
        "retrieved": "2026-12-05", "sources": {CLOSES: PRICE_URL, PAYOUTS: FUND_URL},
        "sha256": {name: hashlib.sha256(data).hexdigest() for name, data in files.items()},
    }
    with ZipFile(output, "w", ZIP_DEFLATED) as out:
        for name, data in files.items():
            out.writestr(name, data)
        out.writestr("manifest.json", json.dumps(manifest, indent=2))


def holdout_returns(archive, dates):
    with ZipFile(archive) as snapshot:
        meta = json.loads(snapshot.read("manifest.json"))
        for name, check in meta["sha256"].items():
            assert check == hashlib.sha256(snapshot.read(name)).hexdigest()
        close = nasdaq_closes(snapshot.read(CLOSES), "KMLM")
        issuer = json.loads(snapshot.read(PAYOUTS))
    cash = issuer["ex_dates_and_cash_per_share_usd"]
    assert set(dates) <= close.keys()
    prices = np.array([close[d] for d in dates])
    dists = np.array([sum(a for d, a in cash.items() if left < d <= right)
                      for left, right in zip(dates[:-1], dates[1:])])
    assert np.count_nonzero(dists) == len(cash)
    raw = prices[1:] / prices[:-1] - 1
    gross = (prices[1:] + dists) / prices[:-1] - 1
    checks = {}
    for label, start in (("quarter", "2026-06-30"), ("ytd", "2025-12-31"), ("year", "2025-09-30")):
        keep = (dates[1:] > start) & (dates[1:] <= "2026-09-30")
        implied = (1 + gross[keep]).prod() - 1
        expected = issuer["market_return_crosschecks_as_of_2026_09_30"][label]
        checks[label] = {"reconstructed": implied, "reported": expected, "error_bps": 10_000 * (implied - expected)}
        assert abs(checks[label]["error_bps"]) < 0.5
    return raw, gross, checks


def pair_result(raw, gross, factor, dates, first, states, calendar_days, multiday):
    daily = rolling_schedule(gross, factor, first, 63, 1, 1)[0][:, 0]
    every_21 = rolling_schedule(gross, factor, first, 63, 21, 1)[0][:, 0]
    earlier = np.flatnonzero((dates[:-1] >= "2023-01-03") & (dates[:-1] < "2023-12-29"))
    trades = np.arange(first, len(factor))
    v = np.array([gross[i - 1 - VAR_LOOKBACK:i - 1, 1].var(ddof=1) for i in range(earlier[0], len(factor))])
    v_test = v[trades - earlier[0]]
    median_variance = np.median(v[earlier - earlier[0]])
    adaptive = np.clip(FIXED_BAND * median_variance / v_test, 0.05, 0.4)
    hedges = {
        "unhedged": np.zeros(len(trades)), "daily": daily, "every_21": every_21,
        "fixed_band": follow_inside_band(daily, FIXED_BAND), "adaptive_band": varying_band(daily, adaptive),
    }
    paths = replay_paths(raw[first:], gross[first:], hedges, calendar_days, states["vix_at_least_20"])
    outcomes = summarize(paths, states, calendar_days)
    for values in outcomes.values():
        daily_volume = values["policies"]["daily"]["short_trade_dollars_per_100_long_dollar_intervals"]
        band_volume = values["policies"]["fixed_band"]["short_trade_dollars_per_100_long_dollar_intervals"]
        values["fixed_band_turnover_reduction_vs_daily"] = 1 - band_volume / daily_volume
        values["fixed_band_tail_loss_difference_bps"] = (
            values["policies"]["fixed_band"]["gross_expected_shortfall_10_pct_in_bps"]
            - values["policies"]["unhedged"]["gross_expected_shortfall_10_pct_in_bps"]
        )
    bands = conditional_variance_intervals(paths, {k: states[k] for k in ("all", "ovx_high", "vix_at_least_20")}, 20)
    test_corr = np.corrcoef(gross[first:].T)[0, 1]
    return {
        "unhedged_product_return_correlation": test_corr,
        "unconstrained_hindsight_constant_hedge_variance_reduction": test_corr**2,
        "average_short_target": {k: v.mean() for k, v in hedges.items()},
        "state_outcomes": outcomes, "block_20": bands,
        "vix_25_sensitivity": strict_vix_episode_sensitivity(paths, states["vix_at_least_25"], multiday),
        "annual_short_turnover_vs_long_dollar": {
            name: path["short_turnover"].sum() * 365.25 / calendar_days.sum() for name, path in paths.items()
        },
    }, paths


def report(holdout, price_archive, nav_archive, vol_archive):
    dates, raw, gross, f, market_checks = market_returns(nav_archive, price_archive)
    new_raw, new_gross, checks = holdout_returns(holdout, dates)
    raw = np.column_stack([raw, new_raw])
    gross = np.column_stack([gross, new_gross])
    vix, ovx = volatility_closes(vol_archive)
    start = int(np.searchsorted(dates, TEST_START_TRADE))
    lagged_dates = dates[start - 1:-2]
    lagged_vix = np.array([vix[d] for d in lagged_dates])
    lagged_ovx = np.array([ovx[d] for d in lagged_dates])
    calibrate = np.flatnonzero((dates[:-1] >= "2023-01-03") & (dates[:-1] < "2023-12-29"))
    threshold = np.quantile([ovx[dates[i - 1]] for i in calibrate], 0.80)
    states = {
        "all": np.ones(len(lagged_dates), dtype=bool), "vix_at_least_20": lagged_vix >= 20,
        "vix_at_least_25": lagged_vix >= 25, "ovx_high": lagged_ovx >= threshold,
    }
    assert len(lagged_dates) == 723
    elapsed = np.diff(dates[start:].astype("datetime64[D]")).astype(int)
    multiday = np.isin(dates[start + 1:], dates[np.searchsorted(dates, market_checks["unavailable_factor_dates_with_both_closes"])])
    outcomes = {}
    ledgers = {}
    for name, cols in (("CTA_long_DBMF_short", [0, 1]), ("KMLM_long_DBMF_short", [2, 1]),
                       ("CTA_long_KMLM_short", [0, 2])):
        outcomes[name], ledgers[name] = pair_result(raw[:, cols], gross[:, cols], f, dates, start, states, elapsed, multiday)
    original, new = (ledgers[name] for name in ("CTA_long_DBMF_short", "CTA_long_KMLM_short"))
    assert np.array_equal(original["unhedged"]["gross"], new["unhedged"]["gross"])
    same_target = {"unhedged": original["unhedged"], "DBMF_fixed_band": original["fixed_band"],
                   "KMLM_fixed_band": new["fixed_band"]}
    return {
        "sources": {"KMLM_issuer": FUND_URL, "KMLM_raw_closing_prices": PRICE_URL},
        "issuer_market_return_crosschecks": checks, "fixed_band_dollars": FIXED_BAND,
        "n": len(elapsed), "first_return_ends": str(dates[start + 1]), "last": str(dates[-1]),
        "results": outcomes,
        "same_target_replacing_short_dbmf_with_kmlm_block_20": conditional_variance_intervals(
            same_target, {k: states[k] for k in ("all", "ovx_high", "vix_at_least_20")}, 20,
            comparisons=(("KMLM_fixed_band", "DBMF_fixed_band"),),
        ),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--holdout", type=Path, default=HOLDOUT)
    parser.add_argument("--market", type=Path, default=CLOSE_ARCHIVE)
    parser.add_argument("--nav", type=Path, default=ARCHIVE)
    parser.add_argument("--volatility", type=Path, default=VOL_ARCHIVE)
    parser.add_argument("--stage-downloads", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.stage_downloads:
        archive_holdout(args.stage_downloads, args.holdout)
    result = json.dumps(report(args.holdout, args.market, args.nav, args.volatility), indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    if args.output:
        args.output.write_text(result, encoding="utf-8")
    else:
        print(result)
