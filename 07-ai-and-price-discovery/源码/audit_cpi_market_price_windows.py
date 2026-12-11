"""Compare CPI announcement windows on a target shared by two forecast sources."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta
import json
from statistics import NormalDist
from pathlib import Path
from urllib.parse import urlencode
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np

from audit_cpi_announcement_windows import COINBASE, fetch_bytes, return_at, sha256
from audit_cpi_forecast_benchmarks import MINUTES, covariance_of_means, covariance_products, summarize
import audit_cpi_prediction_market as market


PRE_MARKS = (-120, -60, -30, -10, 0)


def pre_close_url(event):
    anchor = datetime.fromisoformat(event["announcement"]["anchor_utc"])
    query = urlencode({"granularity": 60, "start": (anchor + timedelta(minutes=PRE_MARKS[0] - 1)).isoformat(),
                       "end": anchor.isoformat()})
    return f"{COINBASE}?{query}"


def capture_pre_close(events, destination):
    urls = [pre_close_url(event) for event in events]
    with ThreadPoolExecutor(max_workers=4) as pool:
        payloads = list(pool.map(fetch_bytes, urls))
    temporary = destination.with_suffix(".tmp")
    with ZipFile(temporary, "w", ZIP_DEFLATED) as archive:
        manifest = []
        for event, url, raw in zip(events, urls, payloads, strict=True):
            name = event["release_date"] + ".json"
            archive.writestr(name, raw)
            manifest.append({"date": event["release_date"], "url": url, "sha256": sha256(raw)})
        archive.writestr("manifest.json", json.dumps(manifest, indent=2))
    read_pre_close(events, temporary)
    temporary.replace(destination)


def read_pre_close(events, source):
    windows = {}
    with ZipFile(source) as archive:
        manifest = json.loads(archive.read("manifest.json"))
        for event, recorded in zip(events, manifest, strict=True):
            date = event["release_date"]
            if recorded["date"] != date or recorded["url"] != pre_close_url(event):
                raise ValueError("Different CPI release clocks between the two archives")
            raw = archive.read(date + ".json")
            if sha256(raw) != recorded["sha256"]:
                raise ValueError(f"Changed Coinbase response for {date}")
            by_start = {row[0]: row[4] for row in json.loads(raw)}
            anchor = datetime.fromisoformat(event["announcement"]["anchor_utc"])
            close = np.array([by_start[int((anchor + timedelta(minutes=m - 1)).timestamp())] for m in PRE_MARKS])
            if not np.all(np.isfinite(close) & (close > 0)):
                raise ValueError(f"Invalid Coinbase price on {date}")
            original = event["announcement"]["close_usd_by_end_minute"]
            np.testing.assert_allclose(close[-2:], [original["-10"], original["0"]], rtol=0, atol=1e-10)
            windows[date] = np.diff(np.log(close)) * 1e4
    return windows


def matched_events(snapshot, quotes):
    dates = [event["release_date"] for event in snapshot["events"]]
    if dates != sorted(set(dates)):
        raise ValueError("Public forecast errors must be consumed in release order")
    errors = []
    rows = []
    for event in snapshot["events"]:
        vintage = event["forecast"]["1"]
        if vintage["date"] >= event["release_date"]:
            raise ValueError("A public prediction is not observable before the release")
        actual, base = event["actual_percent"][0], vintage["percent"][0]
        history = np.asarray(errors)
        errors.append(actual - base)
        rungs = quotes.get(event["period"], ())
        if len(history) < market.MIN_HISTORY or len(rungs) < 2:
            continue
        bracket = market.clipped_mean_interval(rungs)
        if bracket is None:
            continue
        low, high = bracket["support_used_for_clipping"]
        tick_indices = np.arange(round(low * 10), round(high * 10))
        normal_cpi = base + history.mean()
        normal_scale = history.std(ddof=1)
        gaussian_mean = low + sum(market.normal_tail_probability(k / 10 + .05, normal_cpi, normal_scale)
                                  for k in tick_indices) / 10
        empirical = np.array([market.rounded_cpi(base + value) for value in history])
        probabilities = [(np.count_nonzero(empirical > k / 10) + .5) / (len(empirical) + 1) for k in tick_indices]
        empirical_mean = low + sum(probabilities) / 10
        rounded = market.rounded_cpi(actual)
        rows.append({"period": event["period"], "release_date": event["release_date"], "low": low, "high": high,
                     "actual_clipped": float(np.clip(rounded, low, high)), "actual_rounded": rounded,
                     "raw_headline_surprise": actual - base,
                     "market_bounds": bracket["clipped_mean_percentage_points"],
                     "public_normal": float(gaussian_mean), "public_empirical": float(empirical_mean),
                     "btc_windows": [return_at(event["announcement"], end) for end in MINUTES],
                     "btc_week_earlier": [return_at(event["one_week_earlier"], end) for end in MINUTES]})
    return rows


def spread_due_to_market_bounds(returns, low, high, comparator):
    centered = returns - returns.mean(axis=0)
    when_low = centered * (comparator - low)[:, None]
    when_high = centered * (comparator - high)[:, None]
    return dict(zip(MINUTES, np.column_stack((np.minimum(when_low, when_high).mean(axis=0),
                                            np.maximum(when_low, when_high).mean(axis=0))).tolist(), strict=True))


def pre_release_diagnostic(rows, surprises, returns):
    pre = MINUTES.index(-10)
    controls = np.array([e["btc_week_earlier"] for e in rows])
    report = {}
    for name in ("market_midpoint", "public_normal", "public_empirical"):
        x = surprises[name][:, None]
        omitted = {}
        for i, event in enumerate(rows):
            keep = np.arange(len(rows)) != i
            left = covariance_products(x[keep], returns[keep])[:, 0, :]
            omitted[event["release_date"]] = float(left[:, pre].mean())
        comparison = {
            label: summarize(covariance_products(x, values)[:, 0, :], 3, False)
            for label, values in (("one_week_earlier", controls), ("announcement_minus_one_week_earlier", returns - controls))
        }
        report[name] = {"leave_one_release_out_pre_window": omitted, **comparison}
    return report


def stepped_pre_release_windows(rows, pre_returns):
    returns = np.stack([pre_returns[row["release_date"]] for row in rows])
    reference = np.array([row["btc_windows"][MINUTES.index(-10)] for row in rows])
    np.testing.assert_allclose(returns[:, -1], reference, rtol=0, atol=1e-9)
    outcomes = np.array([row["actual_clipped"] for row in rows])
    market_means = np.mean([row["market_bounds"] for row in rows], axis=1)
    public_means = np.array([row["public_normal"] for row in rows])
    labels = [f"{a} to {b}" for a, b in zip(PRE_MARKS[:-1], PRE_MARKS[1:], strict=True)]
    critical = NormalDist().inv_cdf(1 - .05 / (2 * len(labels)))
    contrasts = {"market": outcomes - market_means, "public": outcomes - public_means,
                 "market_minus_public": public_means - market_means}
    report = {}
    for name, predictor in contrasts.items():
        prods = covariance_products(predictor[:, None], returns)[:, 0, :]
        points = prods.mean(axis=0)
        widths = critical * np.sqrt(np.diag(covariance_of_means(prods, 3)))
        report[name] = {label: {"covariance": float(value), "four_window_bonferroni_95": [value - w, value + w]}
                        for label, value, w in zip(labels, points.tolist(), widths.tolist(), strict=True)}
    return report


def report(rows):
    actual = np.array([e["actual_clipped"] for e in rows])
    bounds = np.array([e["market_bounds"] for e in rows])
    low, high = bounds.T
    primary = bounds.mean(axis=1)
    normal = np.array([e["public_normal"] for e in rows])
    empirical = np.array([e["public_empirical"] for e in rows])
    returns = np.array([e["btc_windows"] for e in rows])
    forecasts = {"market_midpoint": primary, "public_normal": normal, "public_empirical": empirical}
    surprises = {name: actual - value for name, value in forecasts.items()}
    surprises["actual_clipped_without_forecast"] = actual
    surprises["raw_public_headline_surprise"] = np.array([e["raw_headline_surprise"] for e in rows])
    by_benchmark = {name: covariance_products(x[:, None], returns)[:, 0, :] for name, x in surprises.items()}
    mse = {name: float(np.mean((actual - f)**2)) for name, f in forecasts.items()}
    market_loss = (actual - primary)**2
    compare = {}
    for name in ("public_normal", "public_empirical"):
        threshold_loss = (actual - forecasts[name])**2 - market_loss
        differences = by_benchmark["market_midpoint"] - by_benchmark[name]
        update = forecasts[name] - primary
        np.testing.assert_allclose(differences, covariance_products(update[:, None], returns)[:, 0, :], atol=1e-11)
        compare[name] = {"market_minus_public_MSE": float(-threshold_loss.mean()),
                         "market_mse_gain_three_event_95": market.paired_interval(threshold_loss, 3),
                         "market_minus_public_covariance": {str(lags): summarize(differences, lags, False)
                                                            for lags in (0, 3)},
                         "covariance_delta_range_from_market_quotes": spread_due_to_market_bounds(
                             returns, low, high, forecasts[name])}
    return {"event_count": len(rows), "first": rows[0]["release_date"], "last": rows[-1]["release_date"],
            "actual_outside_clip": int(sum(e["actual_rounded"] != e["actual_clipped"] for e in rows)),
            "median_clip_span": float(np.median([e["high"] - e["low"] for e in rows])),
            "forecast_rmse": {name: float(np.sqrt(value)) for name, value in mse.items()},
            "market_feasible_rmse_range": [float(np.sqrt(np.mean((actual - np.clip(actual, low, high))**2))),
                                           float(np.sqrt(np.mean(np.maximum((actual - low)**2, (actual - high)**2))))],
            "price_moments": {name: {str(lags): summarize(influence, lags, True) for lags in (0, 3)}
                              for name, influence in by_benchmark.items()},
            "paired": compare, "pre_release_diagnostic": pre_release_diagnostic(rows, surprises, returns),
            "per_event": rows}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("snapshot", type=Path)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--coinbase-pre-release", type=Path)
    parser.add_argument("--capture-pre-release", action="store_true")
    args = parser.parse_args()
    if args.capture_pre_release and args.coinbase_pre_release is None:
        parser.error("--capture-pre-release requires --coinbase-pre-release")
    snapshot = json.loads(args.snapshot.read_text(encoding="utf-8"))
    output = {}
    for age in (24, 6):
        quotes, _ = market.read_quotes(snapshot, args.archive, max_age_hours=age)
        rows = matched_events(snapshot, quotes)
        if len(rows) <= 3:
            raise ValueError("Insufficient common events for the price-moment comparison")
        output[str(age)] = report(rows)
    short_window_dates = {row["release_date"] for row in output["6"]["per_event"]}
    for label, keep in (("also_has_six_hour_ladder", True), ("only_has_24_hour_ladder", False)):
        subgroup = [row for row in output["24"]["per_event"] if (row["release_date"] in short_window_dates) == keep]
        if len(subgroup) > 3:
            side = report(subgroup)
            output["24"].setdefault("quote_coverage_composition", {})[label] = {
                "event_count": len(subgroup),
                "market_midpoint": side["price_moments"]["market_midpoint"]["3"],
            }
    if args.coinbase_pre_release is not None:
        dates = {row["release_date"] for row in output["24"]["per_event"]}
        events = [event for event in snapshot["events"] if event["release_date"] in dates]
        if args.capture_pre_release:
            capture_pre_close(events, args.coinbase_pre_release)
        pre_returns = read_pre_close(events, args.coinbase_pre_release)
        for summary in output.values():
            summary["stepped_pre_release_windows"] = stepped_pre_release_windows(summary["per_event"], pre_returns)
    print(json.dumps(output, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
