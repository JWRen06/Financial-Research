"""Compare data coverage and model width at matched pretraining budgets."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

import run_study as study


REFERENCE_WIDTH = 24
WIDTHS = (12, 24, 48, 96)
BUDGETS = (64, 128, 256, 512, 1024)
FINETUNE = (0, 16, 64, 256)
HOLDOUT_END = "2026-07-01"
PERIODS = {
    "2025_Mar_Jun": (study.TEST_START, study.TEST_END),
    "2025_Jul_Dec": (study.TEST_END, study.FORWARD_END),
    "2026_Jan_Jun": (study.FORWARD_END, HOLDOUT_END),
}


def prepare(frames, periods=PERIODS, include_returns=False):
    features = {asset: study.make_examples(frame, asset, include_returns=include_returns)
                for asset, frame in frames.items()}
    source = pd.concat([study.split(features[asset], "2024-01-01", "2025-01-01")
                        for asset in study.DONORS])
    targets = pd.concat([features[asset] for asset in study.TARGETS])
    calibration = study.split(targets, study.CALIBRATION_START, study.CALIBRATION_END)
    validation = study.split(targets, study.VALIDATION_START, study.TEST_START)
    holdouts = [study.split(targets, start, end) for start, end in periods.values()]
    ordered = [source, calibration, validation, *holdouts]
    for first, second in zip(ordered, ordered[1:]):
        if first.empty or second.empty or first["label_end"].max() > second.index.min():
            raise ValueError("Training and holdout labels must stay in chronological order")
    if not set(source["asset"]).isdisjoint(targets["asset"]):
        raise ValueError("Pretraining assets must be held out from all target periods")
    test = pd.concat(holdouts)
    names = list(study.FEATURES)
    reference = source.loc[source.index < pd.Timestamp("2024-02-01"), names]
    center, scale = reference.mean().to_numpy(), reference.std().to_numpy()
    if not np.all(scale > 0):
        raise ValueError("Expected positive source feature scales")
    tables = (source, calibration, validation, test)
    x = [(table[names].to_numpy() - center) / scale for table in tables]
    y = [table["correction"].to_numpy() for table in tables]
    ends = np.cumsum([0, *map(len, holdouts)]).tolist()
    slices = {name: slice(start, end) for name, start, end in zip(periods, ends[:-1], ends[1:], strict=True)}
    return source, test, x, y, slices, validation


def rescale_steps(reference_steps, width):
    return tuple(steps * REFERENCE_WIDTH // width for steps in reference_steps)


def trial(validation, pred, selected, yv, yt, source_rows):
    error = pred - yt
    level_shift = np.log(np.exp(yv - validation).mean())
    adjusted_error = error + level_shift
    return {
        "validation_mse": float(np.mean((validation - yv)**2)),
        "squared_errors": error**2,
        "qlike": np.expm1(-adjusted_error) + adjusted_error,
        "target_selection": selected,
        "source_rows": int(source_rows),
    }


def fitted_trials(source, x, y):
    x0, xtarg, xv, xt = x
    y0, ytarg, yv, yt = y
    days = source.index.normalize()
    dates = days.unique().sort_values().to_numpy()
    if len(dates) < max(study.SCALES):
        raise ValueError("Not enough source trading dates for all data budgets")
    models = {(budget, width, scale): [] for budget in BUDGETS for width in WIDTHS
              for scale in study.SCALES}
    ridge_models = {scale: [] for scale in study.SCALES}
    scratch = {width: [] for width in WIDTHS}
    for seed in study.SEEDS:
        order = np.random.default_rng(seed + 100).permutation(dates)
        subsets = {scale: days.isin(order[:scale]) for scale in study.SCALES}
        for scale, mask in subsets.items():
            prior = study.ridge_fit(x0[mask], y0[mask], 0.002)
            ridge = study.select_linear(xtarg, ytarg, xv, yv, xt, prior)
            ridge_models[scale].append(trial(*ridge, yv, yt, mask.sum()))
        for width in WIDTHS:
            start = study.initialize(len(study.FEATURES), seed, width)
            steps = rescale_steps(BUDGETS, width)
            finetune = rescale_steps(FINETUNE, width)
            tuned = study.tune_mlp(start, xtarg, ytarg, xv, yv, xt, seed + 1, finetune)
            scratch[width].append(trial(*tuned, yv, yt, 0))
            for scale, mask in subsets.items():
                trained = study.train_checkpoints(
                    start, x0[mask], y0[mask], steps[-1], 0.002, seed + 50, steps
                )
                for budget, stop in zip(BUDGETS, steps, strict=True):
                    tuned = study.tune_mlp(trained[stop], xtarg, ytarg, xv, yv, xt, seed + 1, finetune)
                    models[budget, width, scale].append(trial(*tuned, yv, yt, mask.sum()))
    return models, ridge_models, scratch


def model_summary(trials, slices):
    losses = np.stack([candidate["squared_errors"] for candidate in trials])
    qlike = np.stack([candidate["qlike"] for candidate in trials])
    return {
        "validation_log_mse": float(np.mean([candidate["validation_mse"] for candidate in trials])),
        "targets_selected": [candidate["target_selection"] for candidate in trials],
        "source_rows": [candidate["source_rows"] for candidate in trials],
        "holdouts": {
            name: {
                "log_mse": float(losses[:, section].mean()),
                "qlike_february_calibration": float(qlike[:, section].mean()),
                "seed_mse": losses[:, section].mean(axis=1).tolist(),
            }
            for name, section in slices.items()
        },
    }


def contrast(candidate, baseline, test, slices):
    candidate_loss = np.mean([row["squared_errors"] for row in candidate], axis=0)
    baseline_loss = np.mean([row["squared_errors"] for row in baseline], axis=0)
    output = {}
    for name, section in slices.items():
        trial_loss, base_loss = candidate_loss[section], baseline_loss[section]
        weeks = test.index[section].to_period("W-SUN")
        codes = weeks.unique().sort_values().get_indexer(weeks)
        result = {"pct_reduction": float(100 * (1 - trial_loss.mean() / base_loss.mean()))}
        for n in (1, 2):
            groups = codes // n
            trial_totals = np.bincount(groups, weights=trial_loss)
            base_totals = np.bincount(groups, weights=base_loss)
            draw = np.random.default_rng(174).integers(len(base_totals), size=(4000, len(base_totals)))
            gains = 100 * (1 - trial_totals[draw].sum(axis=1) / base_totals[draw].sum(axis=1))
            result[f"week_block_{n}_95_pct"] = np.quantile(gains, (0.025, 0.975)).tolist()
        output[name] = result
    return output


def estimate(frames):
    source, test, x, y, slices, _ = prepare(frames)
    models, ridge_models, scratch = fitted_trials(source, x, y)
    summaries = {cell: model_summary(trials, slices) for cell, trials in models.items()}
    ridge = {scale: model_summary(trials, slices) for scale, trials in ridge_models.items()}
    selected = {
        budget: min((cell for cell in models if cell[0] == budget),
                    key=lambda cell: summaries[cell]["validation_log_mse"])
        for budget in BUDGETS
    }
    best = min(selected.values(), key=lambda cell: summaries[cell]["validation_log_mse"])
    ridge_choice = min(ridge, key=lambda scale: ridge[scale]["validation_log_mse"])
    comparisons = {
        "224_vs_56_dates_at_width_24_steps_512": (models[512, 24, 224], models[512, 24, 56]),
        "1024_vs_512_steps_at_width_24_days_56": (models[1024, 24, 56], models[512, 24, 56]),
        "1024_vs_512_steps_at_width_24_days_224": (models[1024, 24, 224], models[512, 24, 224]),
        "selected_mlp_vs_selected_ridge": (models[best], ridge_models[ridge_choice]),
        "selected_mlp_vs_same_width_target_only": (models[best], scratch[best[1]]),
        "original_mlp_vs_same_width_target_only": (models[512, 24, 224], scratch[24]),
        "original_mlp_vs_ridge_at_224_days": (models[512, 24, 224], ridge_models[224]),
    }
    return {
        "batch_size": study.BATCH_SIZE,
        "reference_width": REFERENCE_WIDTH,
        "seeds": study.SEEDS,
        "counts": {"source": len(y[0]), "calibration": len(y[1]), "validation": len(y[2]),
                   **{name: section.stop - section.start for name, section in slices.items()}},
        "selected_by_budget": selected,
        "selected_overall_mlp": best,
        "selected_ridge_days": ridge_choice,
        "all_cells": [
            {
                "reference_budget": budget,
                "width": width,
                "parameters": width * (len(study.FEATURES) + 2) + 1,
                "source_days": days,
                "source_steps": rescale_steps((budget,), width)[0],
                **summary,
            }
            for (budget, width, days), summary in summaries.items()
        ],
        "ridge": ridge,
        "mlp_target_only": {width: model_summary(trials, slices) for width, trials in scratch.items()},
        "fixed_comparisons": {name: contrast(*pair, test, slices) for name, pair in comparisons.items()},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True, help="Directory for the public monthly ZIPs")
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    inputs = list(study.sources(forward=True, extra_holdout=True))
    if args.download:
        study.fetch_inputs(args.data, inputs)
    frames, provenance = study.asset_frames(args.data, inputs)
    results = estimate(frames)
    results["source_files"] = provenance
    args.output.write_text(json.dumps(results, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps({key: value for key, value in results.items()
                      if key not in {"all_cells", "mlp_target_only", "ridge", "source_files"}}, indent=2))


if __name__ == "__main__":
    main()
