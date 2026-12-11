"""Check whether additional crypto prices corroborate or diversify the CPI response."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta
from http.client import HTTPException
import json
import math
from pathlib import Path
from time import sleep
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np

import audit_cpi_2026_holdout as holdout
import audit_cpi_announcement_windows as cpi
from audit_cpi_forecast_benchmarks import MINUTES, covariance_of_means, covariance_products, summarize
import audit_cpi_market_price_windows as windows
import audit_cpi_prediction_market as market


ASSETS = ("BTC", "ETH", "LTC")
SLOTS = ("announcement", "one_week_earlier")
MARKS = cpi.END_MINUTES
DATA = Path(__file__).resolve().parents[1] / "数据"
NEW_ARCHIVE = "CPI公告ETH与LTC分钟线_2021-2026.zip"


def load_events(data):
    old = json.loads((data / "CPI公告BTC分钟窗口_2021-2025.json").read_text(encoding="utf-8"))
    new, _ = holdout.read_holdout(data / "CPI市场预期与分钟价_2026留出.zip")
    events = old["events"] + new
    dates = [e["release_date"] for e in events]
    if len(old["events"]) != 58 or len(new) != 11 or dates != sorted(set(dates)):
        raise ValueError("Unexpected CPI calendar in reference inputs")
    return events


def price_plan(events):
    for event in events:
        for slot in SLOTS:
            anchor = datetime.fromisoformat(event[slot]["anchor_utc"])
            query = urlencode({
                "granularity": 60,
                "start": (anchor + timedelta(minutes=MARKS[0] - 1)).isoformat(),
                "end": (anchor + timedelta(minutes=MARKS[-1])).isoformat(),
            })
            for asset in ASSETS[1:]:
                date = event["release_date"]
                yield {"date": date, "slot": slot, "asset": asset, "anchor": anchor.isoformat(),
                       "name": f"{date}/{slot}_{asset}.json",
                       "url": f"https://api.exchange.coinbase.com/products/{asset}-USD/candles?{query}"}


def retrieve(row):
    for attempt in range(5):
        try:
            raw = cpi.fetch_bytes(row["url"])
            return {**row, "sha256": cpi.sha256(raw)}, raw
        except HTTPError as exc:
            if exc.code not in (429, 500, 502, 503, 504) or attempt == 4:
                raise
            retry_after = exc.headers.get("Retry-After", "")
            sleep(max(2**attempt, int(retry_after)) if retry_after.isdecimal() else 2**attempt)
        except (URLError, TimeoutError, HTTPException):
            if attempt == 4:
                raise
            sleep(2**attempt)


def decode_marks(row, raw):
    candles = json.loads(raw)
    if not isinstance(candles, list):
        raise ValueError(f"Expected raw candles, got an unexpected response: {row['name']}")
    by_start = {int(record[0]): float(record[4]) for record in candles}
    if len(by_start) != len(candles) or any(not math.isfinite(close) or close <= 0 for close in by_start.values()):
        raise ValueError(f"Invalid prices or duplicate timestamps: {row['name']}")
    anchor = datetime.fromisoformat(row["anchor"])
    prices = {str(minute): by_start.get(int((anchor + timedelta(minutes=minute - 1)).timestamp()))
              for minute in MARKS}
    return prices


def read_archive(events, source):
    references = {}
    with ZipFile(source) as archive:
        dates = json.loads(archive.read("manifest.json"))
        for recorded, expected in zip(dates, price_plan(events), strict=True):
            if any(recorded[key] != value for key, value in expected.items()):
                raise ValueError("Candle archive uses a different event, asset, or release clock")
            raw = archive.read(recorded["name"])
            if cpi.sha256(raw) != recorded["sha256"]:
                raise ValueError(f"Raw candle checksum mismatch: {recorded['name']}")
            key = recorded["date"], recorded["asset"], recorded["slot"]
            references[key] = decode_marks(recorded, raw)
    return references


def capture(events, destination):
    with ThreadPoolExecutor(max_workers=4) as pool:
        payloads = list(pool.map(retrieve, price_plan(events)))
    temporary = destination.with_suffix(".tmp")
    with ZipFile(temporary, "w", ZIP_DEFLATED) as archive:
        for row, raw in payloads:
            archive.writestr(row["name"], raw)
        archive.writestr("manifest.json", json.dumps([row for row, _ in payloads], indent=2))
    read_archive(events, temporary)
    temporary.replace(destination)


def prices_by_asset(events, references):
    prices, missing = {}, []
    for event in events:
        date = event["release_date"]
        matrix = np.empty((len(SLOTS), len(ASSETS), len(MINUTES)))
        valid = True
        for i, slot in enumerate(SLOTS):
            for j, asset in enumerate(ASSETS):
                marks = (event[slot]["close_usd_by_end_minute"] if asset == "BTC"
                         else references[date, asset, slot])
                absent = [minute for minute in (0, *MINUTES) if marks.get(str(minute)) is None]
                if absent:
                    valid = False
                    missing.append({"date": date, "asset": asset, "slot": slot, "end_minutes": absent})
                    continue
                matrix[i, j] = [cpi.return_at({"close_usd_by_end_minute": marks}, m) for m in MINUTES]
        if valid:
            prices[date] = matrix
    return prices, missing


def combined_market_rows(events, data):
    old_archive = data / "Kalshi_CPI公告前预期_2022-2025.zip"
    holdout_archive = data / "CPI市场预期与分钟价_2026留出.zip"
    snapshot = {"events": events}
    for age in (24, 6):
        old, _ = market.read_quotes({"events": events[:-11]}, old_archive, max_age_hours=age)
        recent, _ = market.read_quotes({"events": events[-11:]}, holdout_archive, max_age_hours=age)
        yield age, windows.matched_events(snapshot, old | recent)


def timing_ratio_bounds(returns, surprise_bounds):
    early, late = [returns[:, MINUTES.index(minute)] for minute in (1, 30)]
    early, late = early - early.mean(), late - late.mean()
    late_edges = late[:, None] * surprise_bounds
    if late_edges.max(axis=1).sum() < 0:
        early, late, late_edges = -early, -late, -late_edges
    low_late = late_edges.min(axis=1).sum()
    high_late = late_edges.max(axis=1).sum()
    if low_late <= 0:
        return {"kind": "denominator_can_vanish"}
    early_edges = early[:, None] * surprise_bounds
    low_early, high_early = early_edges.min(axis=1).sum(), early_edges.max(axis=1).sum()
    bracket = np.array([low_early, high_early])[:, None] / np.array([low_late, high_late])
    extrema = []
    for envelope in (np.min, np.max):
        lower, upper = bracket.min(), bracket.max()
        for _ in range(60):
            ratio = (lower + upper) / 2
            edges = (early - ratio * late)[:, None] * surprise_bounds
            if envelope(edges, axis=1).sum() > 0:
                lower = ratio
            else:
                upper = ratio
        extrema.append(float((lower + upper) / 2))
    midpoint = surprise_bounds.mean(axis=1)
    estimate = (early @ midpoint) / (late @ midpoint)
    assert extrema[0] - 1e-12 <= estimate <= extrema[1] + 1e-12
    return {"kind": "bounded", "bounds": extrema}


def describe_timing(events, prices):
    matrix = np.stack([prices[e["release_date"]] for e in events])
    actual = np.array([e["actual_clipped"] for e in events])
    bounds = np.array([e["market_bounds"] for e in events])
    surprise_bounds = actual[:, None] - bounds[:, ::-1]
    surprise = surprise_bounds.mean(axis=1)
    public = actual - np.array([e["public_normal"] for e in events])
    results = {}
    dependence = {}
    for kind, returns in zip((*SLOTS, "announcement_minus_prior_week"),
                             (matrix[:, 0], matrix[:, 1], matrix[:, 0] - matrix[:, 1]), strict=True):
        results[kind] = {}
        traded = np.concatenate((returns, returns.mean(axis=1, keepdims=True)), axis=1)
        for j, label in enumerate((*ASSETS, "equal_weight_basket")):
            outcome = traded[:, j]
            centered = outcome - outcome.mean(axis=0)
            extremes = centered[:, :, None] * surprise_bounds[:, None, :]
            results[kind][label] = {
                "market_midpoint": summarize(covariance_products(surprise[:, None], outcome)[:, 0], 3, True),
                "public_normal": summarize(covariance_products(public[:, None], outcome)[:, 0], 3, True),
                "market_covariance_feasible_range": dict(zip(MINUTES,
                    np.column_stack((extremes.min(axis=2).mean(axis=0),
                                     extremes.max(axis=2).mean(axis=0))).tolist(), strict=True)),
                "market_timing_ratio_feasible_range": timing_ratio_bounds(outcome, surprise_bounds),
            }
        dependence[kind] = basket_variance(returns, surprise)
    return {"events": [e["release_date"] for e in events],
            "first_minute_return_correlation": np.corrcoef(matrix[:, 0, :, MINUTES.index(1)], rowvar=False).tolist(),
            "moments": results, "basket_variance": dependence}


def basket_variance(returns, surprise):
    result = {}
    for index, minute in enumerate(MINUTES):
        own = covariance_products(surprise[:, None], returns[:, :, index])[:, 0]
        cross = covariance_of_means(own, 3)
        event_variance = cross.mean()
        drop_covariance = np.trace(cross) / len(ASSETS)**2
        np.testing.assert_allclose(event_variance, covariance_of_means(own.mean(axis=1, keepdims=True), 3)[0, 0],
                                   atol=1e-12, rtol=1e-12)
        result[minute] = {"variance_with_paired_assets": float(event_variance),
                          "variance_if_cross_asset_terms_ignored": float(drop_covariance),
                          "variance_ratio": float(event_variance / drop_covariance)}
    return result


def response_regression(news, returns):
    design = np.column_stack((np.ones(len(news)), news))
    if np.linalg.matrix_rank(design) != 3:
        raise ValueError("CPI direction regressors are not full rank")
    return np.linalg.lstsq(design, returns, rcond=None)[0][1:].T


def circular_blocks(size):
    rng = np.random.default_rng(28021)
    start = rng.integers(size, size=(4000, (size + 2) // 3))
    return ((start[:, :, None] + np.arange(3)) % size).reshape(len(start), -1)[:, :size]


def determinant_check(news, returns):
    coefficient = response_regression(news, returns)
    samples = circular_blocks(len(news))
    design = np.concatenate((np.ones((*samples.shape, 1)), news[samples]), axis=-1)
    full_rank = np.linalg.matrix_rank(design) == design.shape[-1]
    coefficients = np.linalg.pinv(design[full_rank]) @ returns[samples[full_rank]]
    estimates = np.transpose(coefficients[:, 1:], (0, 2, 1))
    comparison = {}
    for j, asset in enumerate(ASSETS[1:], start=1):
        first = coefficient[[0, j]]
        exact = coefficient[0, 0] * coefficient[j, 1] - coefficient[0, 1] * coefficient[j, 0]
        np.testing.assert_allclose(np.linalg.det(first), exact, atol=1e-9)
        sample_determinants = np.linalg.det(estimates[:, [0, j]])
        comparison[asset] = {
            "determinant": float(exact),
            "three_release_circular_block_95": np.quantile(sample_determinants, [.025, .975]).tolist(),
        }
    return {"slopes_bps_per_pp": dict(zip(ASSETS, coefficient.tolist(), strict=True)),
            "bootstrap_rank_deficient_draws": int((~full_rank).sum()),
            "determinants_relative_to_BTC": comparison}


def directions(events, prices):
    days = [e["release_date"] for e in events]
    surprise = np.array([np.subtract(e["actual_percent"], e["forecast"]["1"]["percent"]) for e in events])
    news = cpi.cpi_directions(surprise)
    outcomes = np.stack([prices[day] for day in days])
    return {"events": days, "direction_order": ("common_shift", "headline_vs_core"),
            "moments": {
                slot: {str(horizon): determinant_check(news, outcomes[:, i, :, MINUTES.index(horizon)])
                       for horizon in (1, 30)}
                for i, slot in enumerate(SLOTS)
            }}


def audit(events, data, source):
    references = read_archive(events, source)
    prices, missing = prices_by_asset(events, references)
    old = [e for e in events[:-11] if e["release_date"] in prices]
    new = [e for e in events[-11:] if e["release_date"] in prices]
    timing, by_age = {}, dict(combined_market_rows(events, data))
    old_dates = {e["release_date"] for e in old}
    liquid_dates = {e["release_date"] for e in by_age[6]}
    for age, matched in by_age.items():
        timing[age] = {}
        for label, period in (("2021_2025", old), ("2026", new)):
            dates = {e["release_date"] for e in period}
            selected = [e for e in matched if e["release_date"] in dates]
            timing[age][label] = describe_timing(selected, prices)
    old_matched = [e for e in by_age[24] if e["release_date"] in old_dates]
    old_eligible = {}
    for name, selected in (("also_covered_at_6h", [e for e in old_matched if e["release_date"] in liquid_dates]),
                           ("not_covered_at_6h", [e for e in old_matched if e["release_date"] not in liquid_dates])):
        old_eligible[name] = describe_timing(selected, prices)
    return {"source_responses": len(references), "excluded_missing_observation": missing, "timing": timing,
            "fixed_24h_benchmark_split_by_6h_quote_eligibility": old_eligible,
            "news_directions": {"2021_2025": directions(old, prices), "2026": directions(new, prices)}}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument("--capture", action="store_true")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    events = load_events(args.data)
    source = args.data / NEW_ARCHIVE
    if args.capture:
        capture(events, source)
    result = json.dumps(audit(events, args.data, source), indent=2, allow_nan=False)
    if args.output:
        args.output.write_text(result + "\n", encoding="utf-8")
    else:
        print(result)

