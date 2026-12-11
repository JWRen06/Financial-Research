"""Separate a learned prior from the value of additional target labels."""

import argparse
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import Request, urlopen
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
import pandas as pd

import audit_compute_allocation as allocation
import audit_model_combination as combination
import run_study as study


CALIBRATION_DAYS = (1, 2, 4, 7)
PENALTIES = (.001, .01, .1, 1., 10.)
EXTENDED_PENALTIES = (*PENALTIES, 100., 1000.)
COVARIANCE_FLOOR = .05
NOVEMBER_START = pd.Timestamp("2026-11-01")
NOVEMBER_END = pd.Timestamp("2026-12-01")
PERIODS = {
    **allocation.PERIODS,
    "2026_Jul_Oct": (allocation.HOLDOUT_END, str(NOVEMBER_START.date())),
    "2026_Nov": (str(NOVEMBER_START.date()), str(NOVEMBER_END.date())),
}
NOVEMBER_ARCHIVE = Path(__file__).parents[1] / "数据" / "Binance四资产小时线_2026Nov.zip"
CORE_MODELS = ("source_only", "intercept_only", "parameter_ridge", "source_diagonal", "source_covariance")


def november_url(asset):
    start = int(NOVEMBER_START.tz_localize("UTC").timestamp() * 1000)
    end = int(NOVEMBER_END.tz_localize("UTC").timestamp() * 1000)
    query = urlencode({"symbol": f"{asset}USDT", "interval": "1h", "startTime": start,
                       "endTime": end - 1, "limit": 1000})
    return f"https://data-api.binance.vision/api/v3/klines?{query}"


def decode_november(payload):
    rows = pd.DataFrame(json.loads(payload))
    expected = pd.date_range(NOVEMBER_START, NOVEMBER_END, freq="h", inclusive="left")
    opened = pd.DatetimeIndex(pd.to_datetime(rows[0], unit="ms"))
    closed = pd.DatetimeIndex(pd.to_datetime(rows[6], unit="ms"))
    if not opened.equals(expected) or not closed.equals(expected + pd.Timedelta(hours=1, milliseconds=-1)):
        raise ValueError("Expected complete, ordered, UTC one-hour November candles")
    bars = rows[[1, 2, 3, 4, 7, 8, 10]].astype(float)
    bars.columns = ["open", "high", "low", "close", "volume", "trades", "buy"]
    bars.index = opened + pd.Timedelta(hours=1)
    if (not np.isfinite(bars.to_numpy()).all() or (bars[["open", "high", "low", "close"]] <= 0).any().any()
            or bars[["open", "close"]].max(axis=1).gt(bars["high"]).any()
            or bars[["open", "close"]].min(axis=1).lt(bars["low"]).any()
            or (bars[["volume", "trades", "buy"]] < 0).any().any()
            or (bars["buy"] > bars["volume"]).any()):
        raise ValueError("Invalid November candle prices or quantities")
    return bars.drop(columns="open")


def capture_november(path, assets=study.TARGETS):
    payloads = {}
    for asset in assets:
        url = november_url(asset)
        with urlopen(Request(url, headers={"User-Agent": "Mozilla/5.0"}), timeout=18) as response:
            payload = response.read()
        decode_november(payload)
        payloads[asset] = payload
    manifest = {"retrieved_at_utc": datetime.now(timezone.utc).isoformat(), "assets": {}}
    with ZipFile(path, "x", ZIP_DEFLATED) as archive:
        for asset, payload in payloads.items():
            manifest["assets"][asset] = {"url": november_url(asset), "sha256": sha256(payload).hexdigest()}
            archive.writestr(f"{asset}USDT.json", payload)
        archive.writestr("provenance.json", json.dumps(manifest, indent=2))


def append_november(frames, path, assets=study.TARGETS):
    with ZipFile(path) as archive:
        manifest = json.loads(archive.read("provenance.json"))
        for asset in assets:
            payload = archive.read(f"{asset}USDT.json")
            if manifest["assets"][asset] != {"url": november_url(asset), "sha256": sha256(payload).hexdigest()}:
                raise ValueError(f"November provenance mismatch for {asset}")
            bars = decode_november(payload)
            if frames[asset].index.max() + pd.Timedelta(hours=1) != bars.index.min():
                raise ValueError(f"October–November series does not join at the expected hour for {asset}")
            frames[asset] = pd.concat([frames[asset], bars])
    return manifest["assets"]


def adapted_head(prior, design, labels, val_design, val_labels, penalty, columns, strengths):
    """Select only the strength of a fixed prior-centred penalty."""
    fit = design[:, columns]
    gram = fit.T @ fit / len(fit)
    residual = labels - design @ prior
    score = fit.T @ residual / len(fit)
    val_residual = val_labels - val_design @ prior
    candidates = []
    for shrinkage in strengths:
        delta = np.linalg.solve(gram + shrinkage * penalty, score)
        val_loss = float(np.mean((val_design[:, columns] @ delta - val_residual) ** 2))
        candidates.append((val_loss, shrinkage, delta))
    val_loss, shrinkage, delta = min(candidates, key=lambda item: item[0])
    beta = prior.copy()
    beta[columns] += delta
    effective_df = np.trace(np.linalg.solve(gram + shrinkage * penalty, gram))
    return beta, {"validation_mse": val_loss, "lambda": shrinkage, "effective_df": float(effective_df)}


def source_metrics(features):
    centered = features - features.mean(axis=0)
    covariance = centered.T @ centered / len(features)
    covariance /= np.trace(covariance) / len(covariance)
    identity = np.eye(features.shape[1])
    regularized = (1 - COVARIANCE_FLOOR) * covariance + COVARIANCE_FLOOR * identity
    metrics = {"parameter_ridge": identity, "source_diagonal": np.diag(np.diag(regularized)),
               "source_covariance": regularized}
    for name, matrix in metrics.items():
        prior_penalty = np.zeros((len(matrix) + 1, len(matrix) + 1))
        prior_penalty[0, 0] = .01
        prior_penalty[1:, 1:] = matrix
        metrics[name] = prior_penalty
    return metrics


def fit_adaptation(source, x, y, source_days, masks, strengths=PENALTIES):
    x_source, x_train, x_validation, x_test = x
    y_source, y_train, y_validation, _ = y
    train, validation, test = (np.column_stack((np.ones(len(table)), table))
                               for table in (x_train, x_validation, x_test))
    dates = source.index.normalize()
    universe = dates.unique().sort_values().to_numpy()
    choices = {window: {name: [] for name in CORE_MODELS} for window in masks}
    for seed in study.SEEDS:
        order = np.random.default_rng(seed + 100).permutation(universe)
        source_mask = dates.isin(order[:source_days])
        chosen = x_source[source_mask]
        prior = study.ridge_fit(chosen, y_source[source_mask], .002)
        penalties = source_metrics(chosen)
        penalties["intercept_only"] = np.array([[.01]])
        for window, mask in masks.items():
            source_loss = float(np.mean((validation @ prior - y_validation) ** 2))
            choices[window]["source_only"].append((test @ prior, {"validation_mse": source_loss, "effective_df": 0.}))
            for name, metric in penalties.items():
                columns = np.arange(len(metric))
                beta, stats = adapted_head(prior, train[mask], y_train[mask], validation, y_validation,
                                           metric, columns, strengths)
                stats["source_prediction_change_rms"] = float(np.sqrt(np.mean(
                    (beta[0] - prior[0] + chosen @ (beta[1:] - prior[1:])) ** 2)))
                choices[window][name].append((test @ beta, stats))
    return choices


def calibration_window(table, first, end):
    return np.asarray((table.index >= first) & (table.index < end) & (table["label_end"] <= end))


def historical_sensitivity(source, x, y, calibration, slices, test, source_days, primary_masks):
    """Check date placement and the penalty-grid ceiling without reading November scores."""
    periods = {key: part for key, part in slices.items() if key != "2026_Nov"}
    end = max(part.stop for part in periods.values())
    known_x, known_y = [*x[:-1], x[-1][:end]], [*y[:-1], y[-1][:end]]
    start = pd.Timestamp(study.CALIBRATION_START)
    masks = {}
    for days in CALIBRATION_DAYS:
        for shift in range(8 - days):
            first = start + pd.Timedelta(days=shift)
            masks[(days, str(first.date()))] = calibration_window(calibration, first, first + pd.Timedelta(days=days))
    fits = fit_adaptation(source, known_x, known_y, source_days, masks)
    placement = {str(days): {} for days in CALIBRATION_DAYS}
    for (days, first), models in fits.items():
        summary = summarize(models, known_y[-1], periods, test.iloc[:end])
        placement[str(days)][first] = {"training_count": int(masks[(days, first)].sum()), "models": {
            name: {"validation_mse": entry["validation_mse"], "holdout_mse": entry["holdout_mse"]}
            for name, entry in summary.items()}}
    extension = fit_adaptation(source, known_x, known_y, source_days, {7: primary_masks[7]}, EXTENDED_PENALTIES)
    return {"window_placement": placement,
            "wider_penalty_grid_seven_days": summarize(extension[7], known_y[-1], periods, test.iloc[:end])}


def summarize(choices, labels, slices, test):
    panel = {}
    november = slices.get("2026_Nov")
    for name, forecasts in choices.items():
        predictions, traces = zip(*forecasts, strict=True)
        losses = np.mean((np.stack(predictions) - labels) ** 2, axis=0)
        info = {"validation_mse": float(np.mean([trace["validation_mse"] for trace in traces])),
                "seeds": list(traces), "holdout_mse": {period: float(losses[window].mean())
                                                      for period, window in slices.items()}}
        if november is not None:
            frame = test.iloc[november]
            nov_losses = losses[november]
            dates = (frame.index - NOVEMBER_START).days // 7 + 1
            info["november_by_asset"] = {asset: float(nov_losses[frame["asset"] == asset].mean())
                                         for asset in study.TARGETS}
            info["november_by_week"] = {str(week): float(nov_losses[dates == week].mean())
                                        for week in np.unique(dates)}
        panel[name] = info
    return panel


def analyze(args, reference):
    if list(study.SEEDS) != reference["seeds"]:
        raise ValueError("Historical results use different fitting seeds")
    records = list(study.sources(forward=True, extra_holdout=True, extra_holdout_months=10))
    frames, provenance = study.asset_frames(args.data, records)
    combined_reference = json.loads(Path(__file__).with_name("模型组合结果.json").read_text(encoding="utf-8"))
    known_inputs = reference["source_files"] | combined_reference["additional_source_files"]
    if known_inputs != provenance:
        raise ValueError("The 160 existing input files differ from the previous research")
    periods = PERIODS.copy()
    if args.no_november:
        del periods["2026_Nov"]
    november_sources = {} if args.no_november else append_november(frames, args.november_archive)
    source, test, x, y, slices, _ = allocation.prepare(frames, periods)
    calibration = study.split(pd.concat([study.make_examples(frames[asset], asset) for asset in study.TARGETS]),
                              study.CALIBRATION_START, study.CALIBRATION_END)
    np.testing.assert_array_equal(calibration["correction"], y[1])
    final_day = pd.Timestamp(study.CALIBRATION_END)
    masks = {days: calibration_window(calibration, final_day - pd.Timedelta(days=days), final_day)
             for days in CALIBRATION_DAYS}
    choices = fit_adaptation(source, x, y, reference["selected_ridge_days"], masks)
    counts = {days: int(mask.sum()) for days, mask in masks.items()}
    ridge, network = combination.predict_selected(source, x, y, reference)
    historical_slices = {name: slices[name] for name in allocation.PERIODS}
    ridge_reference = reference["ridge"][str(reference["selected_ridge_days"])]
    network_reference = next(cell for cell in reference["all_cells"]
                             if [cell["reference_budget"], cell["width"], cell["source_days"]] ==
                             reference["selected_overall_mlp"])
    combination.verify_reference(ridge, y[2:], historical_slices, ridge_reference)
    combination.verify_reference(network, y[2:], historical_slices, network_reference)
    _, width, _ = reference["selected_overall_mlp"]
    target_budget = allocation.rescale_steps(allocation.FINETUNE, width)
    target_only = [study.tune_mlp(study.initialize(len(study.FEATURES), seed, width),
                                  x[1], y[1], x[2], y[2], x[3], seed + 1, target_budget)
                   for seed in study.SEEDS]
    combination.verify_reference(target_only, y[2:], historical_slices, reference["mlp_target_only"][str(width)])
    for trial, baseline in zip(choices[7]["parameter_ridge"], ridge, strict=True):
        np.testing.assert_allclose(trial[0], baseline[1], atol=1e-10, rtol=1e-10)
        assert trial[1]["lambda"] == baseline[2]
    for name, predictions in (("frozen_mlp_reference", network), ("same_width_mlp_target_only", target_only)):
        choices[7][name] = [(pred, {"validation_mse": float(np.mean((val - y[2]) ** 2)),
                                   "finetune_updates": selected})
                            for val, pred, selected in predictions]
    report = {days: summarize(methods, y[-1], slices, test) for days, methods in choices.items()}
    selected_seven_day = min(CORE_MODELS, key=lambda name: report[7][name]["validation_mse"])
    sensitivity = historical_sensitivity(source, x, y, calibration, slices, test,
                                         reference["selected_ridge_days"], masks)
    return {"calibration_counts": counts, "november_source_files": november_sources,
            "test_counts": {name: part.stop - part.start for name, part in slices.items()},
            "validation_selected_seven_day_head": selected_seven_day, "results": report,
            "historical_sensitivity": sensitivity}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True, help="Directory for the 160 frozen monthly source files")
    parser.add_argument("--november-archive", type=Path, default=NOVEMBER_ARCHIVE)
    parser.add_argument("--capture-november", action="store_true")
    parser.add_argument("--no-november", action="store_true", help="Run the historical checks before the new holdout")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.capture_november and args.no_november:
        parser.error("--capture-november and --no-november are mutually exclusive")
    if args.capture_november:
        capture_november(args.november_archive)
    reference = json.loads(Path(__file__).with_name("算力分配结果.json").read_text(encoding="utf-8"))
    report = analyze(args, reference)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
