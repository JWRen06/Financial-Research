"""Compare matched-budget source-date selection on held-out volatility forecasts."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

import audit_date_coverage as coverage
import audit_new_target_assets as heldout
from audit_exposure_budget import replay_equal_budget
from audit_target_adaptation import NOVEMBER_END, NOVEMBER_START, append_november
import run_study as study


RULES = ("diverse", "high", "calm")
SOURCE_DAYS = (36, 72)
UPDATES = (128, 512)
LEARNING_RATES = (.001, .002, .004)
WIDTH = 24


def complete_day_groups(source):
    day = source.index.normalize()
    counts = pd.crosstab(day, source["asset"]).reindex(columns=study.DONORS)
    complete = counts.index[counts.eq(6).all(axis=1)]
    midnight = source.loc[(source.index == day) & day.isin(complete)]
    state = (midnight["rv24"] - midnight["rv168"]).groupby(level=0).mean()
    pd.testing.assert_index_equal(state.index, complete, check_names=False)
    groups = []
    for _, month in state.groupby(state.index.to_period("M")):
        ranked = month.sort_values(kind="stable").index.to_numpy()
        groups.append(tuple(np.array_split(ranked, 3)))
    if len(groups) != 12 or any(len(group) < 6 for month in groups for group in month):
        raise ValueError("Equal source-month quotas require 12 months with enough complete days")
    return day, groups, state


def samples_by_rule(groups, seed):
    rng = np.random.default_rng(seed + 4301)
    priorities = [tuple(rng.permutation(bucket) for bucket in month) for month in groups]
    selection = {}
    for total in SOURCE_DAYS:
        per_month = total // len(groups)
        for rule in RULES:
            if rule == "diverse":
                subsets = [bucket[:per_month // 3] for month in priorities for bucket in month]
            else:
                subsets = [month[2 if rule == "high" else 0][:per_month] for month in priorities]
            dates = pd.DatetimeIndex(np.sort(np.concatenate(subsets)))
            if len(dates) != total or not dates.is_unique or set(dates.to_period("M").value_counts()) != {per_month}:
                raise ValueError("A date-selection rule changed the date count or monthly balance")
            selection[rule, total] = dates
    for rule in RULES:
        if not selection[rule, 36].isin(selection[rule, 72]).all():
            raise ValueError("The source-date scaling comparison must remain nested")
    return selection


def test_data(archive, november):
    _, bars = heldout.new_bars(archive)
    provenance = append_november(bars, november, heldout.ASSETS)
    tables = [study.split(study.make_examples(bars[a], a, include_returns=True), "2026-01-01", NOVEMBER_END)
              for a in heldout.ASSETS]
    expected = pd.date_range("2026-01-01", NOVEMBER_END, freq="4h", inclusive="left")
    for table in tables:
        pd.testing.assert_index_equal(table.index, expected, check_names=False)
    return pd.concat(tables), provenance


def training_runs(source, xs, ys, xv, yv, xt):
    date_index, groups, state = complete_day_groups(source)
    elevated = (source["rv24"] - source["rv168"]).to_numpy() >= np.log(heldout.ELEVATED_VARIANCE_RATIO)
    bank = {}
    calibration = {}
    source_designs = {}
    for seed in study.SEEDS:
        selections = samples_by_rule(groups, seed)
        initial = study.initialize(xs.shape[1], seed, width=WIDTH)
        date_record = {}
        for (rule, count), dates in selections.items():
            chosen = date_index.isin(dates)
            if chosen.sum() != 36 * count or set(source.loc[chosen, "asset"].value_counts()) != {6 * count}:
                raise ValueError("Source label counts are not matched")
            date_record[f"{rule}_{count}"] = {"dates": dates.strftime("%Y-%m-%d").tolist(),
                                              "mean_midnight_log_variance_ratio": float(state.loc[dates].mean()),
                                              "elevated_feature_share_in_training_rows": float(elevated[chosen].mean())}
            x, y = xs[chosen], ys[chosen]
            ridge = study.ridge_fit(x, y, .002)
            bank.setdefault(("ridge", rule, count, 0, 0), []).append(study.linear_predict(xt, ridge))
            for lr in LEARNING_RATES:
                checkpoints = study.train_checkpoints(initial, x, y, max(UPDATES), lr, seed + 50, UPDATES)
                for steps, parameters in checkpoints.items():
                    key = ("mlp", rule, count, steps, lr)
                    calibration.setdefault(key, []).append(study.predict(parameters, xv))
                    bank.setdefault(key, []).append(study.predict(parameters, xt))
        source_designs[str(seed)] = date_record
    selected, val = {}, {}
    for name, predictions in calibration.items():
        val[name] = float(np.mean((np.stack(predictions).mean(axis=0) - yv)**2))
    for rule in RULES:
        for count in SOURCE_DAYS:
            for steps in UPDATES:
                key = ("mlp", rule, count, steps)
                selected[key] = min(LEARNING_RATES, key=lambda lr: val[(*key, lr)])
    predictions = {"ridge_all_dates": study.linear_predict(xt, study.ridge_fit(xs, ys, .002)),
                   "last_24_hour_variance": np.zeros(len(xt))}
    validation = {}
    for key, estimates in bank.items():
        model, rule, count, steps, lr = key
        if model == "ridge":
            predictions[f"ridge_{rule}_{count}"] = np.stack(estimates).mean(axis=0)
            continue
        label = f"mlp_{rule}_{count}_{steps}"
        if lr == .002:
            predictions[f"{label}_fixed"] = np.stack(estimates).mean(axis=0)
        if lr == selected[key[:-1]]:
            predictions[f"{label}_tuned"] = np.stack(estimates).mean(axis=0)
            validation[label] = {"lr": lr, "original_validation_mse_by_lr": {str(rate): val[(*key[:-1], rate)]
                                                                           for rate in LEARNING_RATES}}
    individual = {rule: np.stack(bank["mlp", rule, 36, 512, .002]) for rule in RULES}
    return predictions, validation, source_designs, individual


def forecast_losses(test, predictions):
    labels = test["correction"].to_numpy()
    residuals = {name: pred - labels for name, pred in predictions.items()}
    shifts, common = heldout.rolling_level_shifts(residuals, test, (7, 28))
    online = {name: prediction + shifts[name][28] for name, prediction in predictions.items()}
    loss = {}
    for name, residual in residuals.items():
        loss[name] = {"log_mse": residual**2}
        for label, adjusted in (("raw", residual), ("online_7d", residual + shifts[name][7]),
                                ("online_28d", residual + shifts[name][28])):
            loss[name][f"qlike_{label}"] = np.expm1(-adjusted) + adjusted
        loss[name]["variance_ratio_actual_to_forecast"] = np.exp(-residual - shifts[name][28])
    stress = (test["rv24"] - test["rv168"]).to_numpy() >= np.log(heldout.ELEVATED_VARIANCE_RATIO)
    return loss, online, common, stress


def metrics(test, predictions):
    loss, online, common, stress = forecast_losses(test, predictions)
    scores = {}
    for period, start, end in (("Jan_Jun", "2026-01-01", "2026-07-01"),
                               ("Jul_Oct", "2026-07-01", "2026-11-01"),
                               ("November", "2026-11-01", "2026-12-01"),
                               ("all", "2026-01-01", "2026-12-01")):
        window = (test.index >= start) & (test.index < end)
        scores[period] = {}
        for regime, eligible in (("all", np.ones(len(test), dtype=bool)), ("stress", stress), ("rest", ~stress)):
            rows = window & eligible
            score = {name: {key: float(values[rows if key == "log_mse" else rows & common].mean())
                            for key, values in losses.items()} for name, losses in loss.items()}
            contrasts = {}
            for suffix in ("fixed", "tuned"):
                for count in SOURCE_DAYS:
                    for steps in UPDATES:
                        left, right = (f"mlp_{rule}_{count}_{steps}_{suffix}" for rule in ("diverse", "high"))
                        contrasts[right] = {key: {"gain_pct": 100 * (1 - score[right][key] / score[left][key]),
                                                 **coverage.block_summary(loss[left][key][None, marks],
                                                                          loss[right][key][None, marks], test.index[marks], 14)}
                                            for key, marks in (("log_mse", rows), ("qlike_online_28d", rows & common))}
            scores[period][regime] = {"n_mse": int(rows.sum()), "n_qlike": int((rows & common).sum()),
                                      "scores": score, "high_minus_diverse": contrasts}
    return scores, online, common, stress


def risk_replay(test, online, common, stress, *, models=None):
    marks = np.argsort(test.index.to_numpy(), kind="stable")
    reference = marks[common[marks] & (test.index[marks] < "2026-03-01")]
    positions = marks[test.index[marks] >= "2026-03-01"]
    if not common[positions].all():
        raise ValueError("Trailing level estimates must precede every evaluation decision")
    history, future = test.iloc[reference], test.iloc[positions]
    parts = {"Mar_Oct": slice(0, future.index.searchsorted(NOVEMBER_START)),
             "November": slice(future.index.searchsorted(NOVEMBER_START), len(future))}
    keys = ([f"{model}_{rule}_36{suffix}" for model, suffix in (("ridge", ""), ("mlp", "_512_fixed"))
             for rule in RULES] if models is None else models)
    predictors = {key: [(online[key][reference], online[key][positions])] for key in keys}
    benchmark = online["ridge_all_dates"]
    predictors["Ridge"] = [(benchmark[reference], benchmark[positions])]
    regimes = {"stress": stress[positions], "rest": ~stress[positions]}
    return replay_equal_budget(history, future, predictors, parts,
                               variance_powers={key: 1 for key in predictors}, states=regimes)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--target-archive", type=Path, default=heldout.ARCHIVE)
    parser.add_argument("--november-archive", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    original, prepared = heldout.old_inputs(args.data)
    source, _, (xs, _, xv, _), (ys, _, yv, _), _, _ = prepared
    test, november_files = test_data(args.target_archive, args.november_archive)
    january = source.loc[source.index < "2024-02-01", list(study.FEATURES)]
    xt = (test[list(study.FEATURES)].to_numpy() - january.mean().to_numpy()) / january.std().to_numpy()
    predictions, selection, dates, individual = training_runs(source, xs, ys, xv, yv, xt)
    scores, online, common, stress = metrics(test, predictions)
    labels = test["correction"].to_numpy()
    individual_losses = {rule: {name: np.mean((values[:, positions] - labels[positions])**2, axis=1).tolist()
                                for name, positions in (("all", np.ones(len(test), dtype=bool)), ("stress", stress))}
                         for rule, values in individual.items()}
    output = {"seeds": original["seeds"], "source_assets": study.DONORS, "holdout_assets": heldout.ASSETS,
              "source_days": SOURCE_DAYS, "updates": UPDATES, "width": WIDTH, "batch_size": study.BATCH_SIZE,
              "november_source_files": november_files, "source_designs": dates, "learning_rate_selection": selection,
              "holdout": scores, "main_single_seed_log_mse": individual_losses,
              "equal_exposure_policies": risk_replay(test, online, common, stress)}
    args.output.write_text(json.dumps(output, ensure_ascii=False, allow_nan=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
