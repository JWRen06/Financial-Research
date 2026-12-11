"""Replay matched date-coverage forecasts at identical actual monthly exposure."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

import audit_date_coverage as coverage
import audit_exposure_budget as budget
import audit_target_adaptation as target
import risk_decision as risk
import run_study as study


LEVELS = (1, 6)
MODELS = ("ridge", "mlp")
MODES = ("paced", "projection")
FEE = 10 / 1e4
FIELDS = ("mean_exposure", "risk", "mean_path_risk", "sampling_risk", "notional",
          "notional_without_fee", "mean_gap_notional", "sampling_gap_notional", "fee_drag",
          "budget_adjustment", "clamped")


def rebuild_frozen_forecasts(source, x, y, wave):
    x_source, _, x_val, x_test = x
    y_source = y[0]
    masks, union = coverage.matched_partitions(source, coverage.DATE_SEED + wave)
    seed = coverage.INITIAL_SEED + coverage.INITIAL_SEED_STEP * wave
    initial = study.initialize(len(study.FEATURES), seed, width=coverage.WIDTH)
    steps = study.PILOT_STEPS
    forecasts = {(model, level): [] for model in MODELS for level in LEVELS}
    for level in LEVELS:
        for mask in masks[level]:
            ridge = study.ridge_fit(x_source[mask], y_source[mask], .002)
            neural = study.train_checkpoints(initial, x_source[mask], y_source[mask],
                                             steps, .002, seed + 50, (steps,))[steps]
            forecasts["ridge", level].append((study.linear_predict(x_val, ridge), study.linear_predict(x_test, ridge)))
            forecasts["mlp", level].append((study.predict(neural, x_val), study.predict(neural, x_test)))
    return forecasts, sha256(union.tobytes()).hexdigest()


def monthly_metrics(base, months, month_codes, variance, gross, mode):
    weights, previous, clamped = budget.budget_paths(base, months, mode)
    risk_paths = (weights**2 * variance).mean(axis=0)
    mean_path_risk = weights.mean(axis=0)**2 * variance
    sampling_risk = weights.var(axis=0) * variance
    np.testing.assert_allclose(risk_paths, mean_path_risk + sampling_risk, atol=1e-11, rtol=1e-13)
    pre_trade = risk.drifted_weight(previous, gross)
    delta = weights - pre_trade
    mean_absolute_trade = np.abs(delta).mean(axis=0)
    mean_gap_trade = np.abs(delta.mean(axis=0))
    sampling_gap_trade = mean_absolute_trade - mean_gap_trade
    assert sampling_gap_trade.min() >= -1e-14
    notional, charge = risk.notional_and_fee(weights, previous, gross, FEE)
    fields = (weights.mean(axis=0), risk_paths, mean_path_risk, sampling_risk,
              notional.mean(axis=0), mean_absolute_trade, mean_gap_trade, sampling_gap_trade,
              (-np.log1p(-charge)).mean(axis=0), np.abs(weights - base[0]).mean(axis=0), clamped.mean(axis=0))
    return np.stack([np.bincount(month_codes, weights=values) for values in fields], axis=1)


def location_diagnostic(predictions, validation_assets, test_assets, y_validation, y_test):
    """Remove each fit's fixed February forecast bias before measuring dispersion."""
    before = np.stack([val for val, _ in predictions])
    test = np.stack([out for _, out in predictions])
    adjusted = test.copy()
    for asset in study.TARGETS:
        val_rows = validation_assets == asset
        offset = (before[:, val_rows] - y_validation[val_rows]).mean(axis=1)
        adjusted[:, test_assets == asset] -= offset[:, None]
    return np.stack(((test - y_test).var(axis=0), (adjusted - y_test).var(axis=0),
                     np.mean((adjusted - y_test)**2, axis=0)))


def report_change(base, candidate, counts, resample):
    """Inputs hold sums over whole months, with matching marks in both arms."""
    total = counts.sum() * len(base)
    left, right = (array.sum(axis=(0, 1)) / total for array in (base, candidate))
    difference = left - right
    positions = {name: index for index, name in enumerate(FIELDS)}
    exposure = positions["mean_exposure"]
    np.testing.assert_allclose([left[exposure], right[exposure]], risk.TARGET_WEIGHT, atol=1e-12, rtol=0)
    a, b, c = (positions[key] for key in ("risk", "mean_path_risk", "sampling_risk"))
    np.testing.assert_allclose(difference[a], difference[b] + difference[c], atol=2e-14)
    item = {str(level): dict(zip(FIELDS, values.tolist(), strict=True))
            for level, values in ((14, left), (84, right))}
    item["date_spread"] = {"differences_14_minus_84": dict(zip(FIELDS, difference.tolist(), strict=True)),
                           "improvement_pct": {name: float(100 * difference[positions[name]] / left[positions[name]])
                                               for name in ("risk", "sampling_risk", "notional", "fee_drag")}}
    for name in ("risk", "notional"):
        idx = positions[name]
        wins = candidate[:, :, idx].sum(axis=1) < base[:, :, idx].sum(axis=1)
        item["date_spread"][f"{name}_waves_lower"] = int(wins.sum())
    if resample:
        rng = np.random.default_rng(41213)
        waves = rng.integers(len(base), size=(3000, len(base)))
        months = rng.integers(len(counts), size=(3000, len(counts)))
        item["date_spread"]["month_wave_interval_95_pct"] = {}
        for name in ("risk", "notional"):
            idx = positions[name]
            left_draw = base[waves[:, :, None], months[:, None, :], idx].sum(axis=(1, 2))
            right_draw = candidate[waves[:, :, None], months[:, None, :], idx].sum(axis=(1, 2))
            item["date_spread"]["month_wave_interval_95_pct"][name] = np.quantile(
                100 * (1 - right_draw / left_draw), [.025, .975]).tolist()
    return item


def evaluate(data, november_archive, reference):
    source, test, x, y, slices, validation, provenance = coverage.prepare_study(
        data, november_archive, include_returns=True)
    months = list(budget.asset_months(test))
    calendar = test.index.to_period("M")
    ordered = calendar.unique().sort_values()
    codes = ordered.get_indexer(calendar)
    counts = np.bincount(codes)
    subperiods = {period: np.unique(codes[section]) for period, section in slices.items()}
    for period, section in slices.items():
        assert counts[subperiods[period]].sum() == section.stop - section.start
    subperiods["pooled"] = np.arange(len(ordered))
    gross = risk.incoming_gross_returns(validation, test)
    monthly = {(str(response), mode, model, level): [] for response in risk.RESPONSIVENESS
               for mode in MODES for model in MODELS for level in LEVELS}
    losses = {(model, level): [] for model in MODELS for level in LEVELS}
    calibration = {key: [] for key in losses}
    validation_assets = validation["asset"].to_numpy()
    test_assets = test["asset"].to_numpy()
    for wave in range(coverage.WAVES):
        forecasts, source_hash = rebuild_frozen_forecasts(source, x, y, wave)
        if source_hash != reference["matched_source_hashes"][wave]:
            raise ValueError("Asset-date cells differ from the existing matched comparison")
        for key, predictions in forecasts.items():
            fitted = np.stack([pair[1] for pair in predictions])
            losses[key].append(np.mean((fitted - y[-1])**2, axis=0))
            calibration[key].append(location_diagnostic(predictions, validation_assets, test_assets, y[2], y[-1]))
        for response in risk.RESPONSIVENESS:
            paths, variance = risk.weight_paths(validation, test, forecasts, response)
            for model in MODELS:
                for level in LEVELS:
                    base = paths[model, level]
                    for mode in MODES:
                        monthly[str(response), mode, model, level].append(
                            monthly_metrics(base, months, codes, variance, gross, mode))
    output = {}
    for (model, level), waves in losses.items():
        values = np.stack(waves)
        for period, slc in slices.items():
            published = reference["results"][f"{model}_frozen"][period][str(coverage.STRATA * level)]["mean_mse"]
            np.testing.assert_allclose(values[:, slc].mean(), published, atol=1e-10, rtol=0)
    diagnostics = {}
    for (model, level), waves in calibration.items():
        values = np.stack(waves)
        by_period = {period: dict(zip(("raw_dispersion", "centered_dispersion", "centered_mse"),
                                      values[:, :, part].mean(axis=(0, 2)).tolist(), strict=True))
                     for period, part in {**slices, "pooled": slice(None)}.items()}
        diagnostics.setdefault(model, {})[str(coverage.STRATA * level)] = by_period
    for response in map(str, risk.RESPONSIVENESS):
        output[response] = {}
        for mode in MODES:
            output[response][mode] = {}
            for model in MODELS:
                base, candidate = (np.stack(monthly[response, mode, model, level]) for level in LEVELS)
                output[response][mode][model] = {
                    period: report_change(base[:, indices], candidate[:, indices], counts[indices],
                                          resample=period == "pooled")
                    for period, indices in subperiods.items()}
    return {"november_source_files": provenance, "data_matches": reference["test_counts"],
            "waves": coverage.WAVES, "fee_bps": 10000 * FEE, "calendar_months": [str(value) for value in ordered],
            "policies": output, "fixed_location_diagnostic": diagnostics}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--november-archive", type=Path, default=target.NOVEMBER_ARCHIVE)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    reference = json.loads(Path(__file__).with_name("日期覆盖与样本效率结果.json").read_text(encoding="utf-8"))
    result = evaluate(args.data, args.november_archive, reference)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
