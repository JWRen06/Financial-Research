"""Revalue frozen Binance forecast and weight paths with Coinbase USD prices."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from hashlib import sha256
import json
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import Request, urlopen
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
import pandas as pd

import audit_exposure_budget as budget
import risk_decision as risk
import run_study as study


WINDOWS = {"validation": ("2025-01-31T23:00:00", "2025-03-01T00:00:00"),
           "holdout": ("2026-06-30T19:00:00", "2026-11-01T00:00:00")}
COINBASE_API = "https://api.exchange.coinbase.com/products"


def candle_requests():
    span = timedelta(hours=240)
    for asset in study.TARGETS:
        for window, dates in WINDOWS.items():
            start, end = (datetime.fromisoformat(day).replace(tzinfo=timezone.utc) for day in dates)
            while start < end:
                limit = min(start + span, end)
                query = urlencode({"start": start.isoformat(), "end": limit.isoformat(), "granularity": 3600})
                url = f"{COINBASE_API}/{asset}-USD/candles?{query}"
                yield {"asset": asset, "window": window, "start": int(start.timestamp()),
                       "end": int(limit.timestamp()), "url": url,
                       "name": f"{asset}_{window}_{start:%Y%m%dT%H}.json"}
                start = limit


def capture(path):
    def fetch(request):
        with urlopen(Request(request["url"], headers={"User-Agent": "Research data reproducibility"}), timeout=25) as f:
            payload = f.read()
        request["sha256"] = sha256(payload).hexdigest()
        return request, payload

    with ThreadPoolExecutor(max_workers=4) as pool:
        documents = list(pool.map(fetch, candle_requests()))
    stage = path.with_suffix(".tmp")
    with ZipFile(stage, "w", compression=ZIP_DEFLATED) as archive:
        for request, payload in documents:
            archive.writestr(request["name"], payload)
        archive.writestr("sources.json", json.dumps([request for request, _ in documents], indent=2))
    read_closes(stage)
    stage.replace(path)


def read_closes(path):
    records = {(asset, window): {} for asset in study.TARGETS for window in WINDOWS}
    with ZipFile(path) as archive:
        manifest = json.loads(archive.read("sources.json"))
        expected = list(candle_requests())
        if len(manifest) != len(expected):
            raise ValueError("Incomplete set of candle requests")
        for request, spec in zip(manifest, expected, strict=True):
            if any(request.get(key) != value for key, value in spec.items()):
                raise ValueError("Unexpected request in the frozen candle manifest")
            payload = archive.read(request["name"])
            if sha256(payload).hexdigest() != request["sha256"]:
                raise ValueError(f"Hash mismatch for {request['name']}")
            if not isinstance(rows := json.loads(payload), list):
                raise ValueError(f"Unrecognized response for {request['name']}")
            observed = records[request["asset"], request["window"]]
            for row in rows:
                time, _, _, _, close, *_ = row
                if not request["start"] <= time < request["end"]:
                    continue
                if time in observed or not np.isfinite(close) or close <= 0:
                    raise ValueError(f"Invalid candle at {time} for {request['asset']}")
                observed[time] = close

    result = {}
    for (asset, window), observed in records.items():
        utc_index = pd.date_range(*WINDOWS[window], freq="h", inclusive="left")
        start_seconds = utc_index.as_unit("s").asi8
        if set(start_seconds) != observed.keys():
            missing = len(set(start_seconds) - observed.keys())
            raise ValueError(f"Coinbase {asset} {window} has {missing} missing and "
                             f"{len(observed.keys() - set(start_seconds))} unexpected hourly closes")
        result[asset, window] = pd.Series([observed[t] for t in start_seconds],
                                          index=utc_index + pd.Timedelta(hours=1))
    return result, manifest


def aligned_market(closes, table, window):
    variance, following, incoming = (np.full(len(table), np.nan) for _ in range(3))
    for asset in study.TARGETS:
        ids = np.flatnonzero(table["asset"].eq(asset))
        positions = table.index[ids]
        series = closes[asset, window]
        marks = np.column_stack([series.reindex(positions + pd.Timedelta(hours=offset)).to_numpy()
                                 for offset in range(5)])
        returns = 100 * np.diff(np.log(marks), axis=1)
        variance[ids] = np.maximum(np.mean(returns**2, axis=1), 1e-7)
        following[ids] = marks[:, -1] / marks[:, 0]
        if window == "holdout":
            previous = series.reindex(positions - pd.Timedelta(hours=4)).to_numpy()
            incoming[ids] = marks[:, 0] / previous
    fields = (variance, following, incoming) if window == "holdout" else (variance, following)
    if not all(np.isfinite(values).all() for values in fields):
        raise ValueError(f"One or more Coinbase settlement marks were absent in {window}")
    return variance, following, incoming


def intervals(mark_index, width, seed=174):
    weeks = mark_index.to_period("W-SUN")
    codes = weeks.unique().sort_values().get_indexer(weeks) // width
    count = codes.max() + 1
    rng = np.random.default_rng(seed)
    return codes, np.vstack((np.arange(count), rng.integers(count, size=(4000, count))))


def pair_summary(gains):
    return {"pct_reduction": float(gains[0]), "block_95_pct": np.quantile(gains[1:], [0.025, 0.975]).tolist()}


def forecast_comparison(test, log_ridge, log_blend, outcomes):
    output = {}
    for width in (1, 2):
        blocks, sampled = intervals(test.index, width)
        gains = {}
        for venue, log_actual in outcomes.items():
            original = np.bincount(blocks, weights=(log_actual - log_ridge)**2)[sampled].sum(axis=1)
            blended = np.bincount(blocks, weights=(log_actual - log_blend)**2)[sampled].sum(axis=1)
            gains[venue] = 100 * (1 - blended / original)
        output[str(width)] = {**{venue: pair_summary(gain) for venue, gain in gains.items()},
                              "Coinbase minus Binance_pp": pair_summary(gains["Coinbase"] - gains["Binance"])}
    return output


def value_paths(test, markets, paths, reference, match_exposure):
    positions = np.arange(len(test))
    report = {}
    risk_index = 2 if match_exposure else 1
    for width in (1, 2):
        _, sampled = intervals(test.index, width, seed=254)
        by_venue = {}
        for venue, (marks, variance, incoming) in markets.items():
            metrics = {name: risk.block_metrics(marks, w, np.abs(prior - w), variance, positions, sampled, width)
                       for name, (w, prior) in paths.items()}
            for name, numbers in metrics.items():
                if name == reference:
                    continue
                gain = 100 * (1 - numbers[risk_index] / metrics[reference][risk_index])
                by_venue[venue, name] = gain
            if width == 1:
                report[venue] = {name: {
                    "mean_exposure": float(numbers[0, 0]),
                    "risk": float(numbers[1, 0]),
                    "matched_exposure_risk": float(numbers[2, 0]),
                    "fees": risk.execution_scenarios(marks, *paths[name], incoming, positions),
                } for name, numbers in metrics.items()}
        report[f"week_block_{width}"] = {
            name: {**{venue: pair_summary(by_venue[venue, name]) for venue in markets},
                   "Coinbase minus Binance_pp": pair_summary(by_venue["Coinbase", name] - by_venue["Binance", name])}
            for name in paths if name != reference
        }
    return report


def replay_cross_venue(closes, validation, test, forecasts, holdout):
    periods = np.arange(holdout.start, holdout.stop)
    selected = test.iloc[holdout]
    cb_valid, _, _ = aligned_market(closes, validation, "validation")
    cb_real, cb_after, cb_before = aligned_market(closes, selected, "holdout")
    cb_variance = cb_real.copy()
    for asset in study.TARGETS:
        cb_variance[selected["asset"].eq(asset)] /= cb_valid[validation["asset"].eq(asset)].mean()
    cb_test = selected.assign(next_gross_return=cb_after, next_log_rv=np.log(cb_real))
    base_before = risk.incoming_gross_returns(validation, test)[holdout]
    log_anchor = selected["rv24"].to_numpy() + forecasts["Ridge"][0][1][holdout]
    log_blend = selected["rv24"].to_numpy() + forecasts["Blend"][0][1][holdout]
    bn_log = selected["next_log_rv"].to_numpy()
    output = {"observations": len(periods), "weeks": selected.index.to_period("W-SUN").nunique(),
              "forecast": forecast_comparison(selected, log_anchor, log_blend,
                                               {"Binance": bn_log, "Coinbase": np.log(cb_real)}),
              "by_asset_return_correlation": {}, "trading": {}}
    for asset in study.TARGETS:
        mask = selected["asset"].eq(asset)
        bn_gross = selected.loc[mask, "next_gross_return"].to_numpy()
        output["by_asset_return_correlation"][asset] = float(np.corrcoef(np.log(bn_gross), np.log(cb_after[mask]))[0, 1])

    chosen = {name: forecasts[name] for name in ("Ridge", "Blend")}
    chosen["Inverse variance"] = chosen["Ridge"]
    months = list(budget.asset_months(test))
    for response in risk.RESPONSIVENESS:
        baseline, bn_variance = risk.weight_paths(validation, test, chosen, response, daily_reference=True,
                                                  variance_powers={"Inverse variance": 1.0})
        markets = {"Binance": (selected, bn_variance[holdout], base_before),
                   "Coinbase": (cb_test, cb_variance, cb_before)}
        rows = {}
        for mode in ("daily_target", *budget.MODES):
            names = ("Ridge", "Blend", "Inverse variance")
            if mode == "daily_target":
                paths = {name: baseline[name] for name in names}
            else:
                paths = {name: budget.budget_paths(baseline[name], months, mode)[:2] for name in names}
            sliced = {name: (weights[:, holdout], previous[:, holdout]) for name, (weights, previous) in paths.items()}
            rows[mode] = value_paths(selected, markets, sliced, "Ridge", match_exposure=mode == "daily_target")
        output["trading"][str(response)] = rows
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--capture", action="store_true")
    args = parser.parse_args()
    if args.capture:
        capture(args.archive)
    closes, manifest = read_closes(args.archive)
    print(json.dumps({"requests": len(manifest),
                      "hours": {f"{asset}_{window}": len(series) for (asset, window), series in closes.items()}},
                     indent=2))


if __name__ == "__main__":
    main()
