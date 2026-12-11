"""Measure the incremental forecast value of the selected pretrained network."""

import argparse
import json
from pathlib import Path

import numpy as np

import audit_compute_allocation as allocation
import run_study as study


def predict_selected(source, x, y, reference):
    x_source, x_train, x_validation, x_test = x
    y_source, y_train, y_validation, _ = y
    budget, width, network_days = reference["selected_overall_mlp"]
    ridge_days = reference["selected_ridge_days"]
    steps, = allocation.rescale_steps((budget,), width)
    fine_tune = allocation.rescale_steps(allocation.FINETUNE, width)
    days = source.index.normalize()
    dates = days.unique().sort_values().to_numpy()
    ridge, network = [], []
    for seed in study.SEEDS:
        order = np.random.default_rng(seed + 100).permutation(dates)
        ridge_mask = days.isin(order[:ridge_days])
        network_mask = days.isin(order[:network_days])
        prior = study.ridge_fit(x_source[ridge_mask], y_source[ridge_mask], 0.002)
        ridge.append(study.select_linear(x_train, y_train, x_validation, y_validation, x_test, prior))
        initial = study.initialize(len(study.FEATURES), seed, width)
        pretrained = study.train_checkpoints(initial, x_source[network_mask], y_source[network_mask],
                                            steps, 0.002, seed + 50, (steps,))[steps]
        network.append(study.tune_mlp(pretrained, x_train, y_train, x_validation, y_validation,
                                     x_test, seed + 1, fine_tune))
    return ridge, network


def verify_reference(predictions, labels, slices, reference):
    y_validation, y_test = labels
    validation, test, selected = zip(*predictions, strict=True)
    np.testing.assert_allclose(np.mean((np.stack(validation) - y_validation)**2),
                               reference["validation_log_mse"], rtol=1e-10)
    if list(selected) != reference["targets_selected"]:
        raise ValueError("The refitted target hyperparameters differ from the published run")
    for name, section in slices.items():
        error = np.stack(test)[:, section] - y_test[section]
        np.testing.assert_allclose(np.mean(error**2, axis=1),
                                   reference["holdouts"][name]["seed_mse"], rtol=1e-10)


def squared_weight(residual, delta):
    denominator = np.mean(delta**2)
    return float(np.clip(np.mean(residual * delta) / denominator, 0, 1)) if denominator > 0 else 0.0


def qlike_weight(residual, delta):
    def derivative(weight):
        shifted = residual - weight * delta
        odds = np.exp(shifted - shifted.max())
        return delta.mean() - np.average(delta, weights=odds)

    if derivative(0) >= 0:
        return 0.0
    if derivative(1) <= 0:
        return 1.0
    lower, upper = 0.0, 1.0
    for _ in range(50):
        midpoint = (lower + upper) / 2
        if derivative(midpoint) > 0:
            upper = midpoint
        else:
            lower = midpoint
    return (lower + upper) / 2


def fit_and_score(ridge, network, labels, test, slices, validation=None, include_risk=False,
                  variance_target=False, exposure_budget=False, coinbase_archive=None):
    y_validation, y_test = labels
    ridge_val, ridge_test = (np.mean([row[index] for row in ridge], axis=0) for index in (0, 1))
    net_val, net_test = (np.mean([row[index] for row in network], axis=0) for index in (0, 1))
    val_difference = net_val - ridge_val
    test_difference = net_test - ridge_test
    residual = y_validation - ridge_val
    # Give the ridge and the blend the same freedom to calibrate a level shift.
    centered_difference = test_difference - val_difference.mean()
    raw_error = y_test - ridge_test
    shifted_error = raw_error - residual.mean()
    raw_weight = squared_weight(residual, val_difference)
    mse_weight = squared_weight(residual - residual.mean(), val_difference - val_difference.mean())
    q_weight = qlike_weight(residual, val_difference)
    seed_predictions = {"ridge": np.stack([row[1] for row in ridge]),
                        "network": np.stack([row[1] for row in network])}
    ridge_assets = test["asset"].to_numpy()
    losses = {"mse": {}, "qlike": {}, "uncalibrated_mse": {}}
    for name, weight in {"ridge": 0.0, "equal_weight": 0.5, "network": 1.0,
                         "validation_weight": mse_weight}.items():
        losses["mse"][name] = (shifted_error - weight * centered_difference)**2
    for name, weight in {"ridge": 0.0, "equal_weight": 0.5, "network": 1.0,
                         "validation_weight": raw_weight}.items():
        losses["uncalibrated_mse"][name] = (raw_error - weight * test_difference)**2
    losses["uncalibrated_mse"]["centered_update"] = (raw_error - mse_weight * centered_difference)**2
    for name, weight in {"ridge": 0.0, "equal_weight": 0.5, "network": 1.0,
                         "validation_weight": q_weight}.items():
        val_error = residual - weight * val_difference
        log_scale = np.log(np.exp(val_error).mean())
        test_error = y_test - ridge_test - weight * test_difference - log_scale
        losses["qlike"][name] = np.expm1(test_error) - test_error

    comparisons = {
        metric: {name: allocation.contrast([{"squared_errors": values}],
                                           [{"squared_errors": policies["ridge"]}], test, slices)
                 for name, values in policies.items() if name != "ridge"}
        for metric, policies in losses.items()
    }
    periods = {}
    for period, section in slices.items():
        error, delta = shifted_error[section], centered_difference[section]
        baseline = np.mean(error**2)
        calibration_bridge = {}
        for name, predictions in seed_predictions.items():
            by_seed = predictions[:, section]
            actual = y_test[section]
            seed_average = float(np.mean((by_seed - actual)**2))
            ensemble = float(np.mean((by_seed.mean(axis=0) - actual)**2))
            disagreement = float(by_seed.var(axis=0).mean())
            np.testing.assert_allclose(seed_average, ensemble + disagreement, rtol=1e-12)
            calibration_bridge[name] = {
                "mean_seed_mse_raw": seed_average,
                "ensemble_mse_raw": ensemble,
                "seed_disagreement": disagreement,
                "ensemble_mse_calibrated": float(losses["mse"][name][section].mean()),
            }
        by_asset = {}
        for asset in study.TARGETS:
            mask = ridge_assets[section] == asset
            candidate_loss = losses["mse"]["validation_weight"][section][mask].mean()
            baseline_loss = losses["mse"]["ridge"][section][mask].mean()
            by_asset[asset] = float(100 * (1 - candidate_loss / baseline_loss))
        periods[period] = {
            "loss": {metric: {name: float(values[section].mean()) for name, values in policies.items()}
                     for metric, policies in losses.items()},
            "mse_direction_pct": float(200 * np.mean(error * delta) / baseline),
            "mse_update_square_pct": float(100 * np.mean(delta**2) / baseline),
            "mse_hindsight_weight": squared_weight(error, delta),
            "mse_from_individual_to_ensemble": calibration_bridge,
            "by_asset_mse_pct": by_asset,
        }
    output = {"validation_weights": {"uncalibrated_mse": raw_weight, "mse": mse_weight, "qlike": q_weight},
              "periods": periods, "contrasts": comparisons}
    if include_risk or exposure_budget or coinbase_archive is not None:
        blend_val = ridge_val + mse_weight * (val_difference - val_difference.mean())
        blend_test = ridge_test + mse_weight * centered_difference
        forecasts = {"Ridge": [(ridge_val, ridge_test)], "Network": [(net_val, net_test)],
                     "Blend": [(blend_val, blend_test)]}
    if include_risk:
        from audit_combination_risk import compare_policies

        output["risk_replay"] = compare_policies(validation, test, forecasts, slices)
    if variance_target:
        from audit_variance_target import compare_decision_targets

        output["variance_target"] = compare_decision_targets(validation, test, ridge_val, ridge_test, slices)
    if exposure_budget:
        from audit_exposure_budget import replay_equal_budget

        policies = {model: forecasts[model] for model in ("Ridge", "Blend")}
        policies["Inverse variance"] = forecasts["Ridge"]
        output["exposure_budget"] = replay_equal_budget(validation, test, policies, slices)
    if coinbase_archive is not None:
        from hashlib import file_digest
        from audit_cross_venue import read_closes, replay_cross_venue

        closes, manifest = read_closes(coinbase_archive)
        with coinbase_archive.open("rb") as stream:
            digest = file_digest(stream, "sha256").hexdigest()
        output["cross_venue"] = {"coinbase_archive_sha256": digest, "coinbase_requests": len(manifest),
                                 **replay_cross_venue(closes, validation, test, forecasts, slices["2026_Jul_Oct"])}
    return output


def estimate(data, reference, records, periods, include_risk=False, variance_target=False, exposure_budget=False,
             coinbase_archive=None):
    if list(study.SEEDS) != reference["seeds"]:
        raise ValueError("The reference uses a different set of seeds")
    frames, provenance = study.asset_frames(data, records)
    original_sources = reference["source_files"]
    if {name: provenance.get(name) for name in original_sources} != original_sources:
        raise ValueError("The hourly input hashes differ from the published run")
    source, test, x, y, slices, validation = allocation.prepare(frames, periods,
                                                                 include_returns=(include_risk or variance_target
                                                                                  or exposure_budget
                                                                                  or coinbase_archive is not None))
    ridge, network = predict_selected(source, x, y, reference)
    labels = y[2:]
    ridge_reference = reference["ridge"][str(reference["selected_ridge_days"])]
    cell_key = ("reference_budget", "width", "source_days")
    network_reference = next(cell for cell in reference["all_cells"]
                             if [cell[key] for key in cell_key] == reference["selected_overall_mlp"])
    original_slices = {name: slices[name] for name in allocation.PERIODS}
    verify_reference(ridge, labels, original_slices, ridge_reference)
    verify_reference(network, labels, original_slices, network_reference)
    new_sources = {name: meta for name, meta in provenance.items() if name not in original_sources}
    counts = {**reference["counts"], **{name: s.stop - s.start for name, s in slices.items()}}
    return {"counts": counts, "seeds": reference["seeds"], "additional_source_files": new_sources,
            **fit_and_score(ridge, network, labels, test, slices, validation, include_risk,
                            variance_target, exposure_budget, coinbase_archive)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True, help="Directory of the original hourly ZIP files")
    parser.add_argument("--reference", type=Path, default=Path(__file__).with_name("算力分配结果.json"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--forward-2026", action="store_true", help="Include July through October 2026")
    parser.add_argument("--risk-replay", action="store_true", help="Replay the shared capped risk policy and costs")
    parser.add_argument("--variance-target", action="store_true",
                        help="Compare conditional scale calibration and inverse-variance sizing")
    parser.add_argument("--exposure-budget", action="store_true",
                        help="Enforce equal average exposure within each calendar month")
    parser.add_argument("--coinbase-archive", type=Path, help="Revalue 2026 July–October weights on Coinbase USD")
    args = parser.parse_args()
    if args.coinbase_archive and not args.forward_2026:
        parser.error("--coinbase-archive requires --forward-2026")
    reference = json.loads(args.reference.read_text(encoding="utf-8"))
    periods = dict(allocation.PERIODS)
    if args.forward_2026:
        periods["2026_Jul_Oct"] = (allocation.HOLDOUT_END, "2026-11-01")
    records = list(study.sources(forward=True, extra_holdout=True,
                                 extra_holdout_months=10 if args.forward_2026 else 6))
    if args.download:
        study.fetch_inputs(args.data, records)
    results = estimate(args.data, reference, records, periods, args.risk_replay, args.variance_target,
                       args.exposure_budget, args.coinbase_archive)
    args.output.write_text(json.dumps(results, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
