"""Replay the 2026 release holdout using the frozen CPI and BTC study rules."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime, time, timedelta, timezone
import json
from pathlib import Path
from urllib.parse import urlencode
from zipfile import ZipFile

import numpy as np

import audit_cpi_announcement_windows as cpi
import audit_cpi_market_price_windows as windows
import audit_cpi_prediction_market as market


BLS_SCHEDULE = "https://www.bls.gov/schedule/2026/home.htm"
LIVE_LISTING = market.API + "/markets?series_ticker=KXCPI&limit=1000"
# These dates and 08:30 ET agree with the BLS release calendar.
CALENDAR = ("2026-01-13", "2026-02-13", "2026-03-11", "2026-04-10", "2026-05-12", "2026-06-10",
            "2026-07-14", "2026-08-12", "2026-09-11", "2026-10-14", "2026-11-10")
PRIMARY_MARKS = tuple(sorted(set(windows.PRE_MARKS + cpi.END_MINUTES)))


def select_releases(raw):
    events = cpi.release_events(raw, "2025-12", "2026-10", expected_count=len(CALENDAR))
    if tuple(e["release_date"] for e in events) != CALENDAR:
        raise ValueError("The Cleveland Fed release dates differ from the BLS calendar")
    return events


def price_plan(events):
    for event in events:
        day = date.fromisoformat(event["release_date"])
        for kind, lag, marks in (("announcement", 0, PRIMARY_MARKS), ("one_week_earlier", 7, cpi.END_MINUTES)):
            anchor = datetime.combine(day - timedelta(days=lag), time(8, 30), cpi.NY).astimezone(timezone.utc)
            query = urlencode({"granularity": 60, "start": (anchor + timedelta(minutes=marks[0] - 1)).isoformat(),
                               "end": (anchor + timedelta(minutes=marks[-1])).isoformat()})
            yield {"name": f"btc_{day}_{kind}.json", "date": day.isoformat(), "kind": kind,
                   "marks": list(marks), "anchor": anchor.isoformat(), "url": f"{cpi.COINBASE}?{query}"}


def source_files(events):
    plan = list(price_plan(events))
    with ThreadPoolExecutor(max_workers=4) as pool:
        responses = list(pool.map(cpi.fetch_bytes, [entry["url"] for entry in plan]))
    content = {entry["name"]: raw for entry, raw in zip(plan, responses, strict=True)}
    content["btc_manifest.json"] = json.dumps([{**e, "sha256": cpi.sha256(raw)}
                                                for e, raw in zip(plan, responses, strict=True)], indent=2).encode()
    return content


def select_markets(events, historical_raw, live_raw):
    periods = {datetime.fromisoformat(event["period"] + "-01").strftime("%y%b").upper() for event in events}
    selected = {}
    for tier, payload in (("live", live_raw), ("historical", historical_raw)):
        listing = json.loads(payload)
        if listing.get("cursor"):
            raise ValueError(f"The {tier} market listing requires pagination")
        for row in listing["markets"]:
            if row["event_ticker"].rsplit("-", 1)[-1] in periods:
                selected[row["ticker"]] = {**row, "_tier": tier}
    return {"markets": [selected[ticker] for ticker in sorted(selected)]}


def capture(destination, chart):
    chart_raw = chart.read_bytes() if chart is not None else cpi.fetch_bytes(cpi.NOWCAST_CHART)
    events = select_releases(chart_raw)
    years_months = {tuple(map(int, e["period"].split("-"))) for e in events}
    relevant = [row for row in json.loads(chart_raw)
                if tuple(map(int, row["chart"]["subcaption"].split("-"))) in years_months]
    with ThreadPoolExecutor(max_workers=2) as pool:
        historical, live = pool.map(market.request, (market.LISTING, LIVE_LISTING))
    listing = select_markets(events, historical, live)
    listing_raw = json.dumps(listing, separators=(",", ":")).encode()
    extras = source_files(events)
    extras.update({"cleveland_holdout.json": json.dumps(relevant, separators=(",", ":")).encode(),
                   "kalshi_historical_listing.json": historical, "kalshi_live_listing.json": live})
    extras["holdout_manifest.json"] = json.dumps({"bls_schedule": BLS_SCHEDULE, "chart": cpi.NOWCAST_CHART,
                                                 "full_chart_sha256": cpi.sha256(chart_raw),
                                                 "historical_url": market.LISTING, "live_url": LIVE_LISTING,
                                                 "input_hashes": {key: cpi.sha256(value) for key, value in extras.items()}},
                                                indent=2).encode()
    market.capture_market_responses({"events": events}, destination, listing_raw, extras)


def read_holdout(source):
    with ZipFile(source) as archive:
        metadata = json.loads(archive.read("holdout_manifest.json"))
        extra = {name: archive.read(name) for name in metadata["input_hashes"]}
        if any(cpi.sha256(raw) != metadata["input_hashes"][name] for name, raw in extra.items()):
            raise ValueError("Holdout raw file hash mismatch")
        events = select_releases(extra["cleveland_holdout.json"])
        listing = select_markets(events, extra["kalshi_historical_listing.json"], extra["kalshi_live_listing.json"])
        if listing != json.loads(archive.read("listing.json")):
            raise ValueError("The merged market listing does not reconcile to the archived source tiers")
    prices, pre_returns = {}, {}
    plan = price_plan(events)
    for expected, recorded in zip(plan, json.loads(extra["btc_manifest.json"]), strict=True):
        if any(recorded[key] != value for key, value in expected.items()):
            raise ValueError("BTC price source used a different release clock")
        raw = extra[recorded["name"]]
        if cpi.sha256(raw) != recorded["sha256"]:
            raise ValueError("BTC candle checksum mismatch")
        anchor = datetime.fromisoformat(recorded["anchor"])
        candles = {row[0]: row[4] for row in json.loads(raw)}
        marks = {str(m): float(candles[int((anchor + timedelta(minutes=m - 1)).timestamp())])
                 for m in recorded["marks"]}
        if not all(np.isfinite(value) and value > 0 for value in marks.values()):
            raise ValueError("Invalid price at a scheduled observation")
        data = {"anchor_utc": anchor.isoformat(), "close_usd_by_end_minute": marks}
        prices.setdefault(recorded["date"], {})[recorded["kind"]] = data
        if recorded["kind"] == "announcement":
            pre_returns[recorded["date"]] = 1e4 * np.diff(np.log([marks[str(m)] for m in windows.PRE_MARKS]))
    return [{**event, **prices[event["release_date"]]} for event in events], pre_returns


def compare_quote_cutoffs(events, early_quotes):
    early_losses, late_losses, public_losses = [], [], []
    quote_count = 0
    for event in events:
        early = {quote["strike"]: quote for quote in early_quotes.get(event["period"], [])}
        matched = [(early[q["strike"]], q) for q in event["quotes"] if q["strike"] in early]
        if not matched:
            continue
        assert all(q0["outcome"] == q1["outcome"] for q0, q1 in matched)
        early_losses.append(np.mean([((q0["bid"] + q0["ask"]) / 2 - q1["outcome"])**2 for q0, q1 in matched]))
        late_losses.append(np.mean([(q1["kalshi"] - q1["outcome"])**2 for _, q1 in matched]))
        public_losses.append(np.mean([(q1["public_normal"] - q1["outcome"])**2 for _, q1 in matched]))
        quote_count += len(matched)
    if not quote_count:
        return {"event_count": 0, "quote_count": 0}
    improvement = np.array(early_losses) - np.array(late_losses)
    return {"event_count": len(improvement), "quote_count": quote_count,
            "early_market_brier": float(np.mean(early_losses)), "late_market_brier": float(np.mean(late_losses)),
            "public_normal_brier": float(np.mean(public_losses)), "releases_with_improvement": int(sum(improvement > 0)),
            "early_minus_late_one_event_block_95": market.paired_interval(improvement, 1)}


def aligned_quote_path(snapshot, archive, age, maximum_spread=1):
    by_time = [market.read_quotes(snapshot, archive, age, hours_before_cutoff=lead)[0] for lead in (12, 6, 0)]
    aligned = []
    for event in snapshot["events"]:
        period = event["period"]
        maps = [{q["strike"]: q for q in quotes.get(period, ())} for quotes in by_time]
        strikes = sorted(set.intersection(*(
            {strike for strike, q in quotes.items() if q["ask"] - q["bid"] <= maximum_spread + 1e-12}
            for quotes in maps
        )))
        if not strikes:
            continue
        path = [[level[strike] for level in maps] for strike in strikes]
        outcomes = np.array([[q["outcome"] for q in row] for row in path])
        np.testing.assert_equal(outcomes, np.repeat(outcomes[:, :1], 3, axis=1))
        bounds = np.array([[[q["bid"], q["ask"]] for q in row] for row in path])
        probability = bounds.mean(axis=2)
        error = outcomes - probability
        step = np.diff(probability, axis=1)
        revision = probability[:, 2] - probability[:, 0]
        loss_at_quote_bounds = (outcomes[:, :, None] - bounds)**2
        min_gain = loss_at_quote_bounds[:, 0].min(axis=1) - loss_at_quote_bounds[:, 2].max(axis=1)
        max_gain = loss_at_quote_bounds[:, 0].max(axis=1) - loss_at_quote_bounds[:, 2].min(axis=1)
        aligned.append({"period": period, "contracts": len(strikes), "brier": (error**2).mean(axis=0),
                        "revision_squared": float(np.mean(revision**2)),
                        "late_error_cross_term": float(2 * np.mean(error[:, 2] * revision)),
                        "adjacent_revision_product": float(np.mean(step[:, 0] * step[:, 1])),
                        "early_error_revision_product": float(np.mean(error[:, 0] * revision)),
                        "mean_spread_by_cutoff": np.diff(bounds, axis=2).mean(axis=0).ravel(),
                        "score_gain_bounds": [float(min_gain.mean()), float(max_gain.mean())]})
    return aligned


def quote_revision_summary(rows, historical_weight=None):
    if not rows:
        raise ValueError("No CPI contracts have quotes at all three cutoffs")
    losses = np.stack([e["brier"] for e in rows])
    improvement = losses[:, 0] - losses[:, 2]
    square = np.array([e["revision_squared"] for e in rows])
    cross = np.array([e["late_error_cross_term"] for e in rows])
    product = np.array([e["adjacent_revision_product"] for e in rows])
    slope = np.array([e["early_error_revision_product"] for e in rows])
    np.testing.assert_allclose(improvement, square + cross, rtol=0, atol=1e-14)
    output = {
        "release_count": len(rows), "contract_count": sum(e["contracts"] for e in rows),
        "brier_by_cutoff": losses.mean(axis=0).tolist(), "early_minus_late": float(improvement.mean()),
        "early_minus_late_three_release_block_95": market.paired_interval(improvement, 3),
        "mean_square_revision": float(square.mean()), "late_error_cross_term": float(cross.mean()),
        "late_error_cross_term_three_release_block_95": market.paired_interval(cross, 3),
        "mean_adjacent_revision_product": float(product.mean()),
        "adjacent_revision_product_three_release_block_95": market.paired_interval(product, 3),
        "mean_spread_by_cutoff": np.mean([e["mean_spread_by_cutoff"] for e in rows], axis=0).tolist(),
        "feasible_brier_gain_from_quote_bounds": np.mean([e["score_gain_bounds"] for e in rows], axis=0).tolist(),
        "periods": [e["period"] for e in rows],
    }
    if historical_weight is None:
        output["fitted_revision_weight"] = float(np.clip(slope.mean() / square.mean(), 0, 1)) if square.any() else 0.0
    else:
        blended_loss = losses[:, 0] - 2 * historical_weight * slope + historical_weight**2 * square
        output["historical_revision_weight"] = historical_weight
        output["historically_blended_brier"] = float(blended_loss.mean())
        output["historical_blend_minus_late_three_release_block_95"] = market.paired_interval(blended_loss - losses[:, 2], 3)
    return output


def compare(history, source, historical_quotes=None):
    events, pre = read_holdout(source)
    old_dates = [row["release_date"] for row in history["events"]]
    if old_dates != sorted(set(old_dates)) or old_dates[-1] >= events[0]["release_date"]:
        raise ValueError("History and new CPI releases overlap or are not in order")
    combined = {"events": history["events"] + events}
    output = {"scheduled_releases": len(events), "history_releases": len(old_dates), "quotes": {}, "price_windows": {}}
    for age in (24, 6):
        values, coverage = market.read_quotes({"events": events}, source, max_age_hours=age)
        scored = market.score(combined, values, coverage)
        results = {"coverage": scored["coverage"], "scored_dates": [e["release_date"] for e in scored["events"]]}
        if scored["events"]:
            results["forecast_comparison"] = market.forecast_results(scored["events"], 1)
            if any(.2 <= q["public_normal"] <= .8 for event in scored["events"] for q in event["quotes"]):
                results["uncertain_thresholds"] = market.forecast_results(scored["events"], 1, nontrivial=True)
            results["dates_market_beats_public_brier"] = {
                name: [
                    event["release_date"] for event in scored["events"]
                    if sum((q[name] - q["outcome"])**2 - (q["kalshi"] - q["outcome"])**2
                           for q in event["quotes"]) > 0
                ]
                for name in ("public_normal", "public_empirical")
            }
        early, _ = market.read_quotes({"events": events}, source, max_age_hours=age, hours_before_cutoff=12)
        results["paired_quote_cutoffs"] = compare_quote_cutoffs(scored["events"], early)
        output["quotes"][str(age)] = results
        rows = windows.matched_events(combined, values)
        estimates = {"event_count": len(rows)}
        if len(rows) > 3:
            estimates = windows.report(rows)
            estimates["stepped_pre_release_windows"] = windows.stepped_pre_release_windows(rows, pre)
        output["price_windows"][str(age)] = estimates
        if historical_quotes is not None:
            old_path = aligned_quote_path(history, historical_quotes, age)
            new_path = aligned_quote_path({"events": events}, source, age)
            fitted = quote_revision_summary(old_path)
            results["quote_revisions"] = {
                "historical": fitted,
                "holdout": quote_revision_summary(new_path, fitted["fitted_revision_weight"]),
            }
            old_narrow = aligned_quote_path(history, historical_quotes, age, .1)
            new_narrow = aligned_quote_path({"events": events}, source, age, .1)
            if old_narrow and new_narrow:
                fitted_narrow = quote_revision_summary(old_narrow)
                results["quote_revisions_spread_at_most_10_points"] = {
                    "historical": fitted_narrow,
                    "holdout": quote_revision_summary(new_narrow, fitted_narrow["fitted_revision_weight"]),
                }
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("historical_snapshot", type=Path)
    parser.add_argument("holdout_archive", type=Path)
    parser.add_argument("--historical-quotes", type=Path, help="Test a quote revision weight fitted before 2026.")
    parser.add_argument("--capture", action="store_true")
    parser.add_argument("--cleveland-chart", type=Path)
    args = parser.parse_args()
    if args.capture:
        capture(args.holdout_archive, args.cleveland_chart)
    previous = json.loads(args.historical_snapshot.read_text(encoding="utf-8"))
    print(json.dumps(compare(previous, args.holdout_archive, args.historical_quotes), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
