"""Collect pre-release quotes for CPI threshold contracts and score probabilities."""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime, time, timedelta
from decimal import Decimal, ROUND_HALF_UP
import json
import math
from pathlib import Path
from time import sleep
from urllib.error import HTTPError
from urllib.parse import urlencode
from urllib.request import Request, urlopen
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np

from audit_cpi_announcement_windows import NY, sha256


API = "https://external-api.kalshi.com/trade-api/v2"
LISTING = API + "/historical/markets?series_ticker=KXCPI&limit=1000"
MIN_HISTORY = 18
QUOTE_MAX_AGE_HOURS = 6
CAPTURE_HOURS = 36


def request(url):
    resource = Request(url, headers={"User-Agent": "Macroeconomic forecast reproducibility"})
    for delay in (0.0, 0.5, 1.0, 2.0, 4.0):
        if delay:
            sleep(delay)
        try:
            with urlopen(resource, timeout=25) as response:
                return response.read()
        except HTTPError as error:
            if error.code not in {429, 500, 502, 503, 504} or delay == 4:
                raise


def target_date(row):
    return date.fromisoformat(row["release_date"])


def rounded_cpi(value):
    return float(Decimal(str(value)).quantize(Decimal("0.1"), rounding=ROUND_HALF_UP))


def contract_plan(snapshot, listing):
    events = {datetime.fromisoformat(row["period"] + "-01").strftime("%y%b").upper(): row
              for row in snapshot["events"]}
    for market in listing["markets"]:
        key = market["event_ticker"].rsplit("-", 1)[-1]
        if key not in events or market.get("strike_type") != "greater" or market.get("floor_strike") is None:
            continue
        event = events[key]
        strike = float(market["floor_strike"])
        reported = rounded_cpi(event["actual_percent"][0])
        outcome = reported > strike
        if market["result"] not in {"yes", "no"} or (market["result"] == "yes") != outcome:
            raise ValueError(f"BLS rounding/settlement mismatch in {market['ticker']}")
        release = datetime.combine(target_date(event), time(8, 30), NY)
        cutoff = int(datetime.combine(target_date(event), time(8), NY).timestamp())
        close = int(datetime.fromisoformat(market["close_time"]).timestamp())
        start = cutoff - CAPTURE_HOURS * 3600
        end = min(cutoff, close, int(release.timestamp()) - 1)
        url = None
        if start < end:
            params = urlencode({"start_ts": start, "end_ts": end, "period_interval": 60})
            endpoint = "/series/KXCPI" if market.get("_tier") == "live" else "/historical"
            url = f"{API}{endpoint}/markets/{market['ticker']}/candlesticks?{params}"
        yield {"ticker": market["ticker"], "period": event["period"], "cutoff": cutoff,
               "strike": strike, "outcome": int(outcome), "url": url}


def capture(snapshot, archive):
    listing_raw = request(LISTING)
    capture_market_responses(snapshot, archive, listing_raw)


def capture_market_responses(snapshot, archive, listing_raw, extra_files=None):
    listing = json.loads(listing_raw)
    if listing.get("cursor"):
        raise ValueError("Historical CPI listing exceeds a single page")
    plans = list(contract_plan(snapshot, listing))

    def candles(plan):
        if plan["url"] is None:
            return plan, None
        payload = request(plan["url"])
        if json.loads(payload)["ticker"] != plan["ticker"]:
            raise ValueError("Received a candle series for a different contract")
        return {**plan, "sha256": sha256(payload)}, payload

    with ThreadPoolExecutor(max_workers=4) as pool:
        responses = list(pool.map(candles, plans))
    manifest = {"listing_url": LISTING, "listing_sha256": sha256(listing_raw),
                "contracts": [plan for plan, _ in responses]}
    stage = archive.with_suffix(".tmp")
    with ZipFile(stage, "w", compression=ZIP_DEFLATED) as z:
        z.writestr("listing.json", listing_raw)
        for plan, payload in responses:
            if payload is not None:
                z.writestr(plan["ticker"] + ".json", payload)
        z.writestr("manifest.json", json.dumps(manifest, indent=2, allow_nan=False))
        for name, raw in (extra_files or {}).items():
            z.writestr(name, raw)
    stage.replace(archive)


def latest_quote(candles, cutoff, max_age_hours):
    for bar in sorted(candles, key=lambda row: row["end_period_ts"], reverse=True):
        age = cutoff - bar["end_period_ts"]
        if not 0 <= age <= max_age_hours * 3600:
            continue
        # Fixed-point fields are dollar probabilities in the public archive.
        bid = bar["yes_bid"].get("close_dollars", bar["yes_bid"].get("close"))
        ask = bar["yes_ask"].get("close_dollars", bar["yes_ask"].get("close"))
        if bid is None or ask is None:
            continue
        bid, ask = float(bid), float(ask)
        if 0 <= bid <= ask <= 1 and ask > 0 and bid < 1:
            return bid, ask, age / 3600
    return None


def read_quotes(snapshot, archive, max_age_hours=QUOTE_MAX_AGE_HOURS, *, hours_before_cutoff=0):
    if hours_before_cutoff < 0 or max_age_hours < 0 or hours_before_cutoff + max_age_hours > CAPTURE_HOURS:
        raise ValueError("Requested quote window is outside the captured candles")
    quotes, coverage = defaultdict(list), Counter()
    with ZipFile(archive) as z:
        manifest = json.loads(z.read("manifest.json"))
        listing_raw = z.read("listing.json")
        if sha256(listing_raw) != manifest["listing_sha256"]:
            raise ValueError("Listing hash mismatch")
        plans = list(contract_plan(snapshot, json.loads(listing_raw)))
        for expected, plan in zip(plans, manifest["contracts"], strict=True):
            if any(plan.get(k) != v for k, v in expected.items()):
                raise ValueError("Snapshot and frozen market manifest disagree")
            coverage["eligible_contracts"] += 1
            if plan["url"] is None:
                coverage["closed_outside_download_window"] += 1
                continue
            recorded = z.read(plan["ticker"] + ".json")
            if sha256(recorded) != plan["sha256"]:
                raise ValueError(f"Quote hash mismatch for {plan['ticker']}")
            quote_cutoff = plan["cutoff"] - hours_before_cutoff * 3600
            quote = latest_quote(json.loads(recorded)["candlesticks"], quote_cutoff, max_age_hours)
            if quote is None:
                coverage["without_recent_valid_quote"] += 1
                continue
            bid, ask, age = quote
            quotes[plan["period"]].append({"strike": plan["strike"], "outcome": plan["outcome"],
                                           "bid": bid, "ask": ask, "age_hours": age})
    return quotes, coverage


def normal_tail_probability(cut, location, scale):
    return (1 - math.erf((cut - location) / (math.sqrt(2) * scale))) / 2


def score(snapshot, quotes, coverage):
    errors, scored = [], []
    previous = None
    for row in snapshot["events"]:
        day = target_date(row)
        if previous is not None and day <= previous:
            raise ValueError("The forecast history must strictly precede every scored release")
        previous = day
        period = row["period"]
        forecast = row["forecast"]["1"]
        if date.fromisoformat(forecast["date"]) >= day:
            raise ValueError("The public nowcast was not frozen before release")
        location = forecast["percent"][0]
        if len(errors) >= MIN_HISTORY and period in quotes:
            bias = float(np.mean(errors))
            scale = float(np.std(errors, ddof=1))
            prior_outcomes = np.array([rounded_cpi(location + error) for error in errors])
            predictions = []
            for quote in quotes[period]:
                strike = quote["strike"]
                if not np.isclose(strike * 10, round(strike * 10), atol=1e-10, rtol=0):
                    raise ValueError("Settlement strike is not on the one-decimal grid")
                boundary = strike + .05
                naive = float((np.count_nonzero(prior_outcomes > strike) + .5) / (len(prior_outcomes) + 1))
                predictions.append({**quote, "kalshi": (quote["bid"] + quote["ask"]) / 2,
                                    "public_normal": normal_tail_probability(boundary, location + bias, scale),
                                    "public_empirical": naive})
            scored.append({"period": period, "release_date": day.isoformat(),
                           "prior_events": len(errors), "quotes": sorted(predictions, key=lambda x: x["strike"])})
        errors.append(row["actual_percent"][0] - location)
    return {"coverage": dict(coverage), "min_prior_events": MIN_HISTORY, "events": scored}


def clipped_mean_interval(quotes):
    quotes = sorted(quotes, key=lambda row: row["strike"])
    stakes = {round(q["strike"] * 10): q for q in quotes}
    if len(stakes) != len(quotes):
        raise ValueError("Duplicated threshold contract in one event")
    first, last = min(stakes), max(stakes)
    lows, highs = [], []
    for threshold in range(first, last + 1):
        lows.append(max((q["bid"] for k, q in stakes.items() if k >= threshold), default=0.0))
        highs.append(min((q["ask"] for k, q in stakes.items() if k <= threshold), default=1.0))
    if any(low > high + 1e-12 for low, high in zip(lows, highs, strict=True)):
        return None
    return {"support_used_for_clipping": [first / 10, (last + 1) / 10],
            "clipped_mean_percentage_points": [(first + sum(lows)) / 10, (first + sum(highs)) / 10]}


def paired_interval(values, block_size):
    groups = np.arange(len(values)) // block_size
    totals = np.bincount(groups, weights=values)
    counts = np.bincount(groups)
    rng = np.random.default_rng(385)
    sample = rng.integers(len(totals), size=(4000, len(totals)))
    empirical = totals[sample].sum(axis=1) / counts[sample].sum(axis=1)
    return np.quantile(empirical, (0.025, 0.975)).tolist()


def forecast_results(events, maximum_spread, nontrivial=False):
    phase = []
    for event in events:
        quotes = [quote for quote in event["quotes"] if quote["ask"] - quote["bid"] <= maximum_spread + 1e-12]
        if nontrivial:
            quotes = [quote for quote in quotes if 0.2 <= quote["public_normal"] <= 0.8]
        if not quotes:
            continue
        loss = defaultdict(list)
        for q in quotes:
            actual = q["outcome"]
            probabilities = {key: q[key] for key in ("kalshi", "public_normal", "public_empirical")}
            probabilities["equal_combination"] = (q["kalshi"] + q["public_normal"]) / 2
            probabilities["constant_half"] = .5
            for name, chance in probabilities.items():
                loss[name].append((chance - actual)**2)
            bounds = [(q[key] - actual)**2 for key in ("bid", "ask")]
            loss["kalshi_lowest_loss_within_quotes"].append(min(bounds))
            loss["kalshi_highest_loss_within_quotes"].append(max(bounds))
        phase.append((event["period"], len(quotes), {name: float(np.mean(outcomes)) for name, outcomes in loss.items()}))
    if not phase:
        raise ValueError("Spread filter removed every event")
    methods = phase[0][2].keys()
    scores = {key: np.array([row[2][key] for row in phase]) for key in methods}
    contrasts = {}
    for baseline in ("public_normal", "public_empirical", "equal_combination"):
        advantage = scores[baseline] - scores["kalshi"]
        contrasts[baseline] = {"market_brier_improvement": float(advantage.mean()),
                               "one_event_block_95": paired_interval(advantage, 1),
                               "three_event_block_95": paired_interval(advantage, 3)}
    return {"calendar_event_count": len(phase), "quote_count": sum(row[1] for row in phase),
            "first_period": phase[0][0], "last_period": phase[-1][0],
            "mean_brier": {key: float(value.mean()) for key, value in scores.items()}, "contrasts": contrasts}


def full_report(snapshot, quotes, coverage):
    output = score(snapshot, quotes, coverage)
    ladders = {period: clipped_mean_interval(rungs) for period, rungs in sorted(quotes.items()) if len(rungs) >= 2}
    output["clipped_means"] = ladders
    output["forecast_comparisons"] = {str(spread): forecast_results(output["events"], spread)
                                     for spread in (1.0, 0.10)}
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("snapshot", type=Path)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--capture", action="store_true")
    args = parser.parse_args()
    snapshot = json.loads(args.snapshot.read_text(encoding="utf-8"))
    if args.capture:
        capture(snapshot, args.archive)
    quotes, coverage = read_quotes(snapshot, args.archive)
    output = full_report(snapshot, quotes, coverage)
    older_quotes, older_coverage = read_quotes(snapshot, args.archive, max_age_hours=24)
    older = full_report(snapshot, older_quotes, older_coverage)
    output["24_hour_quote_sensitivity"] = {
        "coverage": older["coverage"],
        "forecast_comparisons": older["forecast_comparisons"],
        "clipped_means": older["clipped_means"],
        "public_normal_probability_between_20_and_80_percent": forecast_results(older["events"], 1, nontrivial=True),
    }
    print(json.dumps(output, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
