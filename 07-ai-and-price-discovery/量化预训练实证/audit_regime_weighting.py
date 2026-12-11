"""Keep source dates fixed and compare two estimators of a stress-weighted objective."""

import argparse
import json
from pathlib import Path

import numpy as np

import audit_date_coverage as coverage
import audit_new_target_assets as heldout
import audit_regime_sampling as selection
import run_study as study


METHODS = ("uniform", "weight_loss", "weight_sampling", "high_dates")
RATE = .002
RIDGE_PENALTY = .002


def match_stress_mass(stress, target):
    share = stress.mean()
    if not (0 < share < 1 and 0 < target < 1):
        raise ValueError("Both market states must be represented in the source design")
    ratio = target * (1 - share) / (share * (1 - target))
    weights = study.normalized_weights(np.where(stress, ratio, 1.0), len(stress))
    np.testing.assert_allclose(weights[stress].sum() / weights.sum(), target, atol=2e-14, rtol=0)
    return weights, float(ratio)


def gradient_noise(parameters, x, y, weights):
    w, b, v, c = parameters
    h = np.tanh(x @ w + b)
    e = h @ v + c[0] - y
    hidden_gradient = e[:, None] * v * (1 - h**2)
    gradient = np.column_stack(((x[:, :, None] * hidden_gradient[:, None, :]).reshape(len(y), -1),
                                hidden_gradient, e[:, None] * h, e))
    mean_gradient = np.average(gradient, axis=0, weights=weights)
    norm_squared = np.sum(gradient**2, axis=1)
    squared_mean = mean_gradient @ mean_gradient
    loss = np.mean(weights**2 * norm_squared) - squared_mean
    sampling = np.mean(weights * norm_squared) - squared_mean
    np.testing.assert_allclose(loss - sampling, np.mean((weights**2 - weights) * norm_squared), atol=5e-13)
    return {"batch_gradient_cov_trace_weight_loss": float(loss / study.BATCH_SIZE),
            "batch_gradient_cov_trace_weight_sampling": float(sampling / study.BATCH_SIZE),
            "weight_loss_over_weight_sampling": float(loss / sampling)}


def train(source, xs, ys, xt, yt, stress_test, published):
    date_index, groups, _ = selection.complete_day_groups(source)
    elevated = (source["rv24"] - source["rv168"]).to_numpy() >= np.log(heldout.ELEVATED_VARIANCE_RATIO)
    estimates, diagnostics = {}, {}
    for seed in study.SEEDS:
        dates = selection.samples_by_rule(groups, seed)
        init = study.initialize(xs.shape[1], seed, width=selection.WIDTH)
        details = {}
        for count in selection.SOURCE_DAYS:
            base, concentrated = (date_index.isin(dates[rule, count]) for rule in ("diverse", "high"))
            for rule in ("diverse", "high"):
                expected = published["source_designs"][str(seed)][f"{rule}_{count}"]["dates"]
                if dates[rule, count].strftime("%Y-%m-%d").tolist() != expected:
                    raise ValueError("Source dates differ from the previously released experiment")
            x, y = xs[base], ys[base]
            weights, ratio = match_stress_mass(elevated[base], elevated[concentrated].mean())
            detail = {"uniform_stress_share": float(elevated[base].mean()),
                      "matched_stress_share": float(weights[elevated[base]].sum() / weights.sum()),
                      "stress_over_other_weight": ratio, "effective_weight_count": float(weights.sum()**2 / (weights @ weights)),
                      "gradient_noise_at_initialization": gradient_noise(init, x, y, weights)}
            optimizer_path = {}
            for approach in METHODS:
                dx, dy = (xs[concentrated], ys[concentrated]) if approach == "high_dates" else (x, y)
                weight = weights if approach in ("weight_loss", "weight_sampling") else None
                models = study.train_checkpoints(init, dx, dy, max(selection.UPDATES), RATE, seed + 50, selection.UPDATES,
                                                 weights=weight, sample_by_weight=approach == "weight_sampling")
                for step, model in models.items():
                    estimates.setdefault(f"mlp_{approach}_{count}_{step}", []).append(study.predict(model, xt))
                    local_error = (study.predict(model, x) - y)**2
                    optimizer_path[f"{approach}_{step}"] = float(np.average(local_error, weights=weights))
                if approach == "uniform":
                    detail["gradient_noise_at_uniform_512"] = gradient_noise(models[512], x, y, weights)
                if approach != "weight_sampling":
                    ridge = study.ridge_fit(dx, dy, RIDGE_PENALTY, weights=weight)
                    estimates.setdefault(f"ridge_{approach}_{count}", []).append(study.linear_predict(xt, ridge))
            detail["fixed_broad_training_weighted_mse"] = optimizer_path
            details[str(count)] = detail
        diagnostics[str(seed)] = details
    predictions = {key: np.stack(values).mean(axis=0) for key, values in estimates.items()}
    baseline = published["holdout"]["all"]["all"]["scores"]
    for n in selection.SOURCE_DAYS:
        for step in selection.UPDATES:
            for name, old in (("uniform", "diverse"), ("high_dates", "high")):
                value = np.mean((predictions[f"mlp_{name}_{n}_{step}"] - yt)**2)
                np.testing.assert_allclose(value, baseline[f"mlp_{old}_{n}_{step}_fixed"]["log_mse"], atol=1e-12, rtol=0)
    predictions["ridge_all_dates"] = study.linear_predict(xt, study.ridge_fit(xs, ys, RIDGE_PENALTY))
    individual = {model: np.mean((np.stack(estimates[model])[:, stress_test] - yt[stress_test])**2, axis=1).tolist()
                  for model in (f"mlp_{name}_36_512" for name in METHODS)}
    return predictions, diagnostics, individual


def report_scores(test, loss, common, elevated):
    periods = (("all", "2026-01-01", "2026-12-01"), ("Jan_Jun", "2026-01-01", "2026-07-01"),
               ("Jul_Oct", "2026-07-01", "2026-11-01"), ("November", "2026-11-01", "2026-12-01"))
    groups = (("all", np.ones(len(test), dtype=bool)), ("stress", elevated), ("rest", ~elevated))
    scores = {}
    for label, start, end in periods:
        period = (test.index >= start) & (test.index < end)
        scores[label] = {}
        for group, where in groups:
            rows = period & where
            windows = {"log_mse": rows, "qlike_raw": rows & common, "qlike_online_7d": rows & common,
                       "qlike_online_28d": rows & common}
            values = {key: {metric: float(stats[metric][marks].mean()) for metric, marks in windows.items()}
                      for key, stats in loss.items()}
            comparisons = {"changes_vs_uniform": {}, "sampling_vs_weighted_loss": {}}

            def paired(model, base):
                return {key: {"improvement_pct": 100 * (1 - values[model][key] / values[base][key]),
                              **coverage.block_summary(loss[base][key][None, marks], loss[model][key][None, marks],
                                                       test.index[marks], 14)}
                        for key, marks in windows.items() if key in ("log_mse", "qlike_online_28d")}

            for model in values:
                if "weight" not in model:
                    continue
                base = model.replace("weight_loss", "uniform").replace("weight_sampling", "uniform")
                comparisons["changes_vs_uniform"][model] = paired(model, base)
                if "weight_sampling" in model:
                    comparisons["sampling_vs_weighted_loss"][model] = paired(model, model.replace("weight_sampling", "weight_loss"))
            scores[label][group] = {"mse_rows": int(rows.sum()), "qlike_rows": int((rows & common).sum()),
                                    "scores": values, **comparisons}
    return scores


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    root = Path(__file__).resolve().parent
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--reference", type=Path, default=root / "市场状态选样结果.json")
    parser.add_argument("--target-archive", type=Path, default=heldout.ARCHIVE)
    parser.add_argument("--november-archive", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    original, prepared = heldout.old_inputs(args.data)
    source, _, (xs, _, _, _), (ys, _, _, _), _, _ = prepared
    test, files = selection.test_data(args.target_archive, args.november_archive)
    jan = source.loc[source.index < "2024-02-01", list(study.FEATURES)]
    xt = (test[list(study.FEATURES)].to_numpy() - jan.mean().to_numpy()) / jan.std().to_numpy()
    published = json.loads(args.reference.read_text(encoding="utf-8"))
    elevated = (test["rv24"] - test["rv168"]).to_numpy() >= np.log(heldout.ELEVATED_VARIANCE_RATIO)
    predictions, diagnostics, individual = train(source, xs, ys, xt, test["correction"].to_numpy(), elevated, published)
    loss, online, common, stress = selection.forecast_losses(test, predictions)
    models = [f"mlp_{name}_36_512" for name in METHODS] + ["ridge_uniform_36", "ridge_weight_loss_36"]
    result = {"seeds": original["seeds"], "source_assets": study.DONORS, "holdout_assets": heldout.ASSETS,
              "source_days": selection.SOURCE_DAYS, "updates": selection.UPDATES, "width": selection.WIDTH,
              "batch_size": study.BATCH_SIZE, "learning_rate": RATE, "november_source_files": files,
              "weighted_gradient_and_support": diagnostics, "main_single_seed_stress_mse": individual,
              "heldout": report_scores(test, loss, common, stress),
              "equal_exposure_policies": selection.risk_replay(test, online, common, stress, models=models)}
    args.output.write_text(json.dumps(result, ensure_ascii=False, allow_nan=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
