"""Check ETF hedge turnover and losses in lagged volatility states."""

import argparse
import csv
import hashlib
import json
from datetime import datetime
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np

from audit_etf_hedge_replay import (
    ARCHIVE, CLOSE_ARCHIVE, TEST_START_TRADE, follow_inside_band,
    market_returns, pnl_with_turnover, rolling_schedule,
)


VOL_ARCHIVE = ARCHIVE.with_name("Cboe股票与原油波动率归档_2026-12-05.zip")
VOLS = {
    "Cboe_VIX_History.csv": "https://cdn.cboe.com/api/global/us_indices/daily_prices/VIX_History.csv",
    "Cboe_OVX_History.csv": "https://cdn-api.cboe.com/api/global/us_indices/daily_prices/OVX_History.csv",
}
FIXED_BAND = 0.20
VAR_LOOKBACK = 21
VOLATILITY_THRESHOLDS = (20.0, 25.0)
REFERENCE_TAIL = 0.80


def archive_indices(staging, output):
    files = {name: (staging / name).read_bytes() for name in VOLS}
    manifest = {
        "retrieved": "2026-12-05", "sources": VOLS,
        "sha256": {name: hashlib.sha256(data).hexdigest() for name, data in files.items()},
    }
    with ZipFile(output, "w", ZIP_DEFLATED) as archive:
        for name, data in files.items():
            archive.writestr(name, data)
        archive.writestr("manifest.json", json.dumps(manifest, indent=2))


def volatility_closes(archive):
    indices = {}
    with ZipFile(archive) as source:
        checksums = json.loads(source.read("manifest.json"))["sha256"]
        for filename, field in (("Cboe_VIX_History.csv", "CLOSE"), ("Cboe_OVX_History.csv", "OVX")):
            blob = source.read(filename)
            assert hashlib.sha256(blob).hexdigest() == checksums[filename]
            daily = {}
            for row in csv.DictReader(blob.decode("utf-8-sig").splitlines()):
                d = datetime.strptime(row["DATE"], "%m/%d/%Y").date().isoformat()
                assert d not in daily
                if row[field] not in ("", "NA", "N/A"):
                    daily[d] = float(row[field])
            indices[field] = daily
    return indices["CLOSE"], indices["OVX"]


def varying_band(target, widths):
    position = np.empty_like(target)
    position[0] = target[0]
    for i in range(1, len(position)):
        position[i] = np.clip(position[i - 1], max(0, target[i] - widths[i]), min(2, target[i] + widths[i]))
    return position


def replay_paths(raw, gross, schedules, elapsed, vix_high):
    paths = {}
    for name, positions in schedules.items():
        pnl, long_turn, short_turn = pnl_with_turnover(raw, gross, positions)
        flat = (5 * (long_turn + short_turn) + 100 * positions * elapsed / 365.25) / 10_000
        surcharge = vix_high * (10 * (long_turn + short_turn) + 200 * positions * elapsed / 365.25) / 10_000
        paths[name] = {"gross": pnl, "short_turnover": short_turn, "net_flat": pnl - flat, "net_stress": pnl - flat - surcharge}
    return paths


def summarize(paths, states, elapsed):
    outputs = {}
    for group, mask in states.items():
        n = int(mask.sum())
        group_start = mask & ~np.r_[False, mask[:-1]]
        pretax_baseline = paths["unhedged"]["gross"][mask]
        result = {}
        for name, measures in paths.items():
            gross = measures["gross"][mask]
            k = max(1, int(np.ceil(0.10 * n)))
            downside = -np.partition(gross, k - 1)[:k].mean()
            result[name] = {
                "gross_variance_reduction": 1 - gross.var(ddof=1) / pretax_baseline.var(ddof=1),
                "gross_annualized_volatility": gross.std(ddof=1) * np.sqrt(252),
                "gross_expected_shortfall_10_pct_in_bps": downside * 10_000,
                "short_trade_dollars_per_100_long_dollar_intervals": measures["short_turnover"][mask].mean() * 100,
                "net_flat_cost_bps_per_interval": measures["net_flat"][mask].mean() * 10_000,
                "net_stress_surcharge_bps_per_interval": measures["net_stress"][mask].mean() * 10_000,
            }
        outputs[group] = {
            "n": n, "episodes": int(group_start.sum()), "calendar_days": int(elapsed[mask].sum()),
            "left_tail_observations": int(np.ceil(0.10 * n)), "policies": result,
        }
    return outputs


def conditional_variance_intervals(paths, masks, block, comparisons=(
    ("fixed_band", "daily"), ("adaptive_band", "fixed_band"), ("adaptive_band", "unhedged"),
)):
    n = len(paths["unhedged"]["gross"])
    rng = np.random.default_rng(20261205)
    starts = rng.integers(n, size=(2500, (n + block - 1) // block))
    indices = ((starts[:, :, None] + np.arange(block)) % n).reshape(len(starts), -1)[:, :n]
    sampled = {name: policies["gross"][indices] for name, policies in paths.items()}
    results = {}
    for group, mask in masks.items():
        chosen = mask[indices]
        counts = chosen.sum(axis=1)
        valid = counts >= 10
        weights = chosen[valid]
        nums = counts[valid]
        variances = {}
        for name, x in sampled.items():
            x = x[valid]
            means = (x * weights).sum(axis=1) / nums
            variances[name] = (((x - means[:, None]) ** 2) * weights).sum(axis=1) / (nums - 1)
        results[group] = {
            "bootstrap_draws_with_at_least_10_state_intervals": int(valid.sum()),
            "variance_reduction_diff_95_intervals_vs_unhedged_variance": {
                f"{a}_vs_{b}": np.quantile((variances[b] - variances[a]) / variances["unhedged"], [0.025, 0.975]).tolist()
                for a, b in comparisons
            },
        }
    return results


def downside_check(paths, states, ending_dates):
    n = len(ending_dates)
    rng = np.random.default_rng(20261205)
    block = 20
    starts = rng.integers(n, size=(2500, (n + block - 1) // block))
    indices = ((starts[:, :, None] + np.arange(block)) % n).reshape(len(starts), -1)[:, :n]
    response = {}
    for state in ("vix_at_least_20", "vix_at_least_25", "ovx_high"):
        mask = states[state]
        draws = mask[indices]
        trial_counts = draws.sum(axis=1)
        include = trial_counts >= 20
        draws = draws[include]
        idx = indices[include]
        stats = {}
        for frac in (0.1, 0.2):
            boot_k = np.ceil(frac * trial_counts[include]).astype(int)
            tail = np.arange(n)[None, :] < boot_k[:, None]
            n_tail = int(np.ceil(frac * mask.sum()))
            bps = {}
            observed = {}
            worst_dates = {}
            for name in ("unhedged", "daily", "fixed_band", "adaptive_band"):
                pnl = paths[name]["gross"]
                losses = np.sort(np.where(draws, pnl[idx], np.inf), axis=1)
                bps[name] = -np.where(tail, losses, 0.0).sum(axis=1) * 10_000 / boot_k
                ids = np.flatnonzero(mask)
                worst = ids[np.argsort(pnl[ids])[:n_tail]]
                observed[name] = float(-pnl[worst].mean() * 10_000)
                if state == "vix_at_least_25" and frac == 0.1:
                    worst_dates[name] = ending_dates[worst].tolist()
            stats[str(frac)] = {
                "expected_shortfall_bps": observed,
                "fixed_minus_unhedged_95_interval_bps": np.quantile(bps["fixed_band"] - bps["unhedged"], [0.025, 0.975]).tolist(),
                "worst_endpoint_dates": worst_dates,
            }
        response[state] = {"bootstrap_draws_with_at_least_20_state_intervals": int(include.sum()), "left_tail_fractions": stats}
    return response


def strict_vix_episode_sensitivity(paths, mask, multiday):
    def shortfall_gap(mask):
        n = int(mask.sum())
        k = int(np.ceil(0.1 * n))
        tails = [np.sort(paths[name]["gross"][mask])[:k].mean()
                 for name in ("unhedged", "fixed_band")]
        return {"n": n, "fixed_minus_unhedged_bps": (tails[0] - tails[1]) * 10_000}

    episodes = np.cumsum(mask & ~np.r_[False, mask[:-1]])
    gaps = [shortfall_gap(mask & (episodes != episode))["fixed_minus_unhedged_bps"]
            for episode in np.unique(episodes[mask])]
    return {
        "drop_each_contiguous_vix_episode_bps_range": [min(gaps), max(gaps)],
        "drop_multiday_intervals": shortfall_gap(mask & ~multiday),
    }


def report(vol_archive, nav_archive, close_archive):
    dates, raw, gross, factor, market_checks = market_returns(nav_archive, close_archive)
    vix, ovx = volatility_closes(vol_archive)
    first = int(np.searchsorted(dates, TEST_START_TRADE))
    calibration = np.flatnonzero((dates[:-1] >= "2023-01-03") & (dates[:-1] < "2023-12-29"))
    trades = np.arange(first, len(factor))
    assert len(calibration) == 249 and len(trades) == 723
    assert dates[calibration[-1] + 1] == "2023-12-29"

    def prior_variance(positions):
        return np.array([gross[i - 1 - VAR_LOOKBACK:i - 1, 1].var(ddof=1) for i in positions])

    def prior_close(series, positions):
        return np.array([series[dates[i - 1]] for i in positions])

    calibration_var = prior_variance(calibration)
    lagged_var = prior_variance(trades)
    reference_var = np.median(calibration_var)
    assert np.all(lagged_var > 0)
    hedge_var_threshold = np.quantile(calibration_var, REFERENCE_TAIL)
    ovx_threshold = np.quantile(prior_close(ovx, calibration), REFERENCE_TAIL)
    lagged_vix, lagged_ovx = prior_close(vix, trades), prior_close(ovx, trades)
    vix_high = lagged_vix >= VOLATILITY_THRESHOLDS[0]
    states = {
        "all": np.ones(len(trades), dtype=bool),
        "vix_at_least_20": vix_high, "vix_below_20": ~vix_high,
        "vix_at_least_25": lagged_vix >= VOLATILITY_THRESHOLDS[1],
        "ovx_high": lagged_ovx >= ovx_threshold, "ovx_below": lagged_ovx < ovx_threshold,
        "dbmf_variance_high": lagged_var >= hedge_var_threshold, "dbmf_variance_below": lagged_var < hedge_var_threshold,
    }
    assert all(mask.sum() >= 20 for mask in states.values())
    daily = rolling_schedule(gross, factor, first, 63, 1, 1)[0][:, 0]
    monthly = rolling_schedule(gross, factor, first, 63, 21, 1)[0][:, 0]
    widths = np.clip(FIXED_BAND * reference_var / lagged_var, 0.05, 0.4)
    assert np.array_equal(varying_band(daily, np.full(len(daily), FIXED_BAND)), follow_inside_band(daily, FIXED_BAND))
    elapsed = np.diff(dates[first:].astype("datetime64[D]")).astype(int)
    schedules = {
        "unhedged": np.zeros(len(daily)), "daily": daily, "every_21": monthly,
        "fixed_band": follow_inside_band(daily, FIXED_BAND), "adaptive_band": varying_band(daily, widths),
    }
    paths = replay_paths(raw[first:], gross[first:], schedules, elapsed, vix_high)
    outputs = summarize(paths, states, elapsed)
    interval_states = {k: v for k, v in states.items() if k != "vix_at_least_25"}
    joined_multiday = dates[np.searchsorted(dates, market_checks["unavailable_factor_dates_with_both_closes"])]
    return {
        "sources": VOLS, "reference_intervals": len(calibration), "first_trade": str(dates[first]), "last": str(dates[-1]),
        "vix_thresholds": VOLATILITY_THRESHOLDS, "ovx_2023_q80": ovx_threshold,
        "dbmf_daily_vol_21_2023_q80_annualized": np.sqrt(252 * hedge_var_threshold),
        "reference_dbmf_daily_vol_21_median_2023_annualized": np.sqrt(252 * reference_var),
        "adaptive_width_quantiles": np.quantile(widths, [0, 0.1, 0.5, 0.9, 1]).tolist(),
        "state_overlap_counts": {f"{a}_and_{b}": int((states[a] & states[b]).sum())
                                 for a, b in (("vix_at_least_20", "dbmf_variance_high"), ("vix_at_least_20", "ovx_high"), ("ovx_high", "dbmf_variance_high"))},
        "state_outcomes": outputs,
        "bootstrap": {size: conditional_variance_intervals(paths, interval_states, size) for size in (5, 20)},
        "exploratory_downside_check": downside_check(paths, states, dates[trades + 1]),
        "vix_25_episode_sensitivity": strict_vix_episode_sensitivity(paths, states["vix_at_least_25"],
                                                                  np.isin(dates[trades + 1], joined_multiday)),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--vol-archive", type=Path, default=VOL_ARCHIVE)
    parser.add_argument("--nav-archive", type=Path, default=ARCHIVE)
    parser.add_argument("--close-archive", type=Path, default=CLOSE_ARCHIVE)
    parser.add_argument("--stage-downloads", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.stage_downloads:
        archive_indices(args.stage_downloads, args.vol_archive)
    result = json.dumps(report(args.vol_archive, args.nav_archive, args.close_archive), indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    if args.output:
        args.output.write_text(result, encoding="utf-8")
    else:
        print(result)
