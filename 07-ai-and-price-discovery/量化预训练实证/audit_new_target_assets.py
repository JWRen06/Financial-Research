"""Apply the existing volatility baselines to six unused target assets."""

import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
from time import sleep
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen
from zipfile import ZIP_STORED, ZipFile

import numpy as np
import pandas as pd

import audit_compute_allocation as allocation
from audit_date_coverage import block_summary
from audit_exposure_budget import replay_equal_budget
import audit_model_combination as combination
from audit_stochastic_budget import replay_stochastic_budget
from audit_target_adaptation import NOVEMBER_END, NOVEMBER_START, append_november
from risk_decision import TARGET_WEIGHT
import run_study as study


ASSETS = ("DOGE", "UNI", "ATOM", "NEAR", "XLM", "ETC")
VARIANCE_RATIO_KNOTS = (1, 2)
ELEVATED_VARIANCE_RATIO = 2
WINDOWS = (("calibration", 2025, 1), ("warmup", 2025, 12),
           *(("evaluation", 2026, month) for month in range(1, 11)))
PROJECT = Path(__file__).resolve().parent
ARCHIVE = PROJECT.parent / "数据" / "Binance六个新目标资产小时线_2025-2026.zip"


def sources():
    for asset in ASSETS:
        symbol = asset + "USDT"
        for use, year, month in WINDOWS:
            name = f"{symbol}-1h-{year}-{month:02d}.zip"
            url = f"https://data.binance.vision/data/spot/monthly/klines/{symbol}/1h/{name}"
            yield {"asset": asset, "year": year, "month": month, "purpose": use, "name": name, "url": url}


def download(url):
    request = Request(url, headers={"User-Agent": "PublicVolatilityHoldout/1.0"})
    for attempt in range(4):
        try:
            with urlopen(request, timeout=25) as response:
                return response.read()
        except HTTPError as error:
            if error.code not in (429, 500, 502, 503, 504) or attempt == 3:
                raise
        except (URLError, TimeoutError):
            if attempt == 3:
                raise
        sleep(2**attempt)


def check_bytes(row, raw, published):
    fields = published.decode("utf-8-sig").split()
    digest = sha256(raw).hexdigest()
    if len(fields) != 2 or fields[0] != digest or fields[1].lstrip("*") != row["name"]:
        raise ValueError(f"Source checksum or archive identity mismatch: {row['name']}")
    return digest


def fetch(row):
    raw = download(row["url"])
    published = download(row["url"] + ".CHECKSUM")
    digest = check_bytes(row, raw, published)
    return {**row, "sha256": digest}, raw, published


def capture(destination):
    with ThreadPoolExecutor(max_workers=5) as pool:
        files = list(pool.map(fetch, sources()))
    temporary = destination.with_suffix(".tmp")
    with ZipFile(temporary, "w", ZIP_STORED) as saved:
        for row, raw, checksum in files:
            saved.writestr(row["name"], raw)
            saved.writestr(row["name"] + ".CHECKSUM", checksum)
        saved.writestr("manifest.json", json.dumps([row for row, _, _ in files], indent=2))
    new_bars(temporary)
    temporary.replace(destination)


def new_bars(source):
    calibration, test = {}, defaultdict(list)
    with ZipFile(source) as archive:
        manifest = json.loads(archive.read("manifest.json"))
        for expected, row in zip(sources(), manifest, strict=True):
            if any(row[key] != value for key, value in expected.items()):
                raise ValueError(f"Unexpected date, asset, or source in frozen input: {row['name']}")
            raw = archive.read(row["name"])
            published = archive.read(row["name"] + ".CHECKSUM")
            if check_bytes(row, raw, published) != row["sha256"]:
                raise ValueError(f"Frozen package differs from manifest: {row['name']}")
            parsed = study.decode_monthly_bars(raw, row["name"], row["year"], row["month"])
            if row["purpose"] == "calibration":
                calibration[row["asset"]] = parsed
            else:
                test[row["asset"]].append(parsed)
    return calibration, {symbol: pd.concat(parts).asfreq("h") for symbol, parts in test.items()}


def new_examples(source):
    calibration, evaluation = new_bars(source)
    training = pd.concat([study.split(study.make_examples(calibration[asset], asset),
                                     study.CALIBRATION_START, study.CALIBRATION_END) for asset in ASSETS])
    test = pd.concat([study.split(study.make_examples(evaluation[asset], asset, include_returns=True),
                                  "2026-01-01", "2026-11-01") for asset in ASSETS])
    if set(training["asset"].value_counts()) != {41} or set(test["asset"].value_counts()) != {1824}:
        raise ValueError("An asset has a different number of fitted or holdout labels")
    dates = [test.loc[test["asset"] == asset].index for asset in ASSETS]
    for entered in dates[1:]:
        pd.testing.assert_index_equal(dates[0], entered)
    return training, test


def old_inputs(path):
    reference = json.loads((PROJECT / "算力分配结果.json").read_text(encoding="utf-8"))
    later = json.loads((PROJECT / "模型组合结果.json").read_text(encoding="utf-8"))
    records = list(study.sources(forward=True, extra_holdout=True, extra_holdout_months=10))
    frames, provenance = study.asset_frames(path, records)
    if provenance != reference["source_files"] | later["additional_source_files"]:
        raise ValueError("The 160 original market files failed to match their frozen hashes")
    if reference["seeds"] != list(study.SEEDS):
        raise ValueError("The modeling seeds have changed")
    return reference, allocation.prepare(frames)


def volatility_spline_inputs(tables, source_reference, center, scale):
    """Add two fixed hinge terms in the trailing log variance ratio to ridge."""
    short, long = (study.FEATURES.index(name) for name in ("rv24", "rv168"))
    knots = np.log(VARIANCE_RATIO_KNOTS)

    def hinges(x):
        variance_short = x[:, short] * scale[short] + center[short]
        variance_long = x[:, long] * scale[long] + center[long]
        return np.maximum((variance_short - variance_long)[:, None] - knots, 0)

    normalization_sample = hinges(source_reference)
    hinge_center = normalization_sample.mean(axis=0)
    hinge_scale = normalization_sample.std(axis=0, ddof=1)
    return tuple(np.column_stack((x, (hinges(x) - hinge_center) / hinge_scale)) for x in tables)


def reproduce_forecasts(reference, prepared, training, test):
    source, _, x, y, slices, _ = prepared
    xs, xtarg, xv, xt = x
    ys, ytarg, yv, _ = y
    names = list(study.FEATURES)
    reference_month = source.loc[source.index < "2024-02-01", names]
    center, scale = reference_month.mean().to_numpy(), reference_month.std().to_numpy()
    np.testing.assert_array_equal((source[names].to_numpy() - center) / scale, xs)
    new_training, new_test = [(table[names].to_numpy() - center) / scale for table in (training, test)]
    new_labels = training["correction"].to_numpy()
    if set(ASSETS) & (set(study.DONORS) | set(study.TARGETS)):
        raise ValueError("New assets overlap training or model-selection assets")
    joined = np.vstack((xt, new_training, new_test))
    joined_inputs = (xs, xtarg, xv, joined)
    transfer, network = combination.predict_selected(source, joined_inputs, y, reference)
    budget, width, source_days = reference["selected_overall_mlp"]
    network_reference = next(cell for cell in reference["all_cells"]
                             if [cell["reference_budget"], cell["width"], cell["source_days"]] ==
                             [budget, width, source_days])
    prior_config = reference["ridge"][str(reference["selected_ridge_days"])]
    for fitted, saved in ((network, network_reference), (transfer, prior_config)):
        historical = [(val, result[:len(xt)], steps) for val, result, steps in fitted]
        combination.verify_reference(historical, y[2:], slices, saved)
    if any(update for _, _, update in network):
        raise ValueError("The reference network is no longer a frozen source model")
    end_calibration = len(xt) + len(new_training)
    forecasts = {
        "network_frozen": [(val, result[len(xt):end_calibration], result[end_calibration:])
                           for val, result, _ in network],
        "ridge_adapted_on_original_assets": [(val, result[len(xt):end_calibration], result[end_calibration:])
                                             for val, result, _ in transfer],
        "ridge_frozen": [], "volatility_spline_ridge_frozen": [], "network_one_week_target_only": [],
    }
    days = source.index.normalize()
    universe = days.unique().sort_values().to_numpy()
    spline_source, spline_validation, spline_training, spline_test = volatility_spline_inputs(
        (xs, xv, new_training, new_test), xs[source.index < "2024-02-01"], center, scale)
    source_ridge_penalty = .002
    target_network = []
    steps = allocation.rescale_steps(allocation.FINETUNE, width)
    old_count = reference["mlp_target_only"][str(width)]["targets_selected"]
    for seed, old_selection in zip(study.SEEDS, old_count, strict=True):
        # The data and order match the earlier frozen source-ridge benchmark.
        selected = np.random.default_rng(seed + 100).permutation(universe)[:reference["selected_ridge_days"]]
        cells = days.isin(selected)
        beta = study.ridge_fit(xs[cells], ys[cells], source_ridge_penalty)
        forecasts["ridge_frozen"].append((study.linear_predict(xv, beta), study.linear_predict(new_training, beta),
                                          study.linear_predict(new_test, beta)))
        spline_beta = study.ridge_fit(spline_source[cells], ys[cells], source_ridge_penalty)
        forecasts["volatility_spline_ridge_frozen"].append(tuple(
            study.linear_predict(design, spline_beta) for design in (spline_validation, spline_training, spline_test)))
        initial = study.initialize(len(names), seed, width)
        before = study.tune_mlp(initial, xtarg, ytarg, xv, yv, xt, seed + 1, steps)
        target_network.append(before)
        if old_selection != before[2]:
            raise ValueError("Target-only step count changed on the original assets")
        scratch = study.train_checkpoints(initial, new_training, new_labels, old_selection, study.TARGET_LEARNING_RATE,
                                          seed + 1, (old_selection,))[old_selection]
        forecasts["network_one_week_target_only"].append((before[0], study.predict(scratch, new_training),
                                                          study.predict(scratch, new_test)))
    combination.verify_reference(target_network, y[2:], slices, reference["mlp_target_only"][str(width)])
    (ridge_v, _, ridge_penalty) = study.select_linear(xtarg, ytarg, xv, yv, xt)
    ridge_new = study.ridge_fit(new_training, new_labels, ridge_penalty)
    forecasts["ridge_one_week_target_only"] = [(ridge_v, study.linear_predict(new_training, ridge_new),
                                                study.linear_predict(new_test, ridge_new))]
    forecasts["last_24_hour_variance"] = [(np.zeros_like(yv), np.zeros(len(training)), np.zeros(len(test)))]
    averages = {method: tuple(np.mean(value, axis=0) for value in zip(*pairs, strict=True))
                for method, pairs in forecasts.items()}
    val_ridge = averages["ridge_frozen"][0]
    val_mlp = averages["network_frozen"][0]
    weight = combination.squared_weight(yv - val_ridge, val_mlp - val_ridge)
    averages["old_validation_blend"] = tuple(ridge + weight * (mlp - ridge)
                                             for ridge, mlp in zip(averages["ridge_frozen"],
                                                                   averages["network_frozen"], strict=True))
    return averages, yv, {"one_week_ridge_penalty": ridge_penalty, "one_week_mlp_updates": old_count,
                          "frozen_network_width": width, "frozen_network_source_days": source_days,
                          "frozen_ridge_source_days": reference["selected_ridge_days"],
                          "frozen_spline_ridge_variance_ratio_knots": VARIANCE_RATIO_KNOTS,
                          "frozen_network_weight_in_blend": weight}


def qlike_calibrations(predictions, y_validation, training, test):
    actual = test["correction"].to_numpy()
    target_labels = training["correction"].to_numpy()
    losses = {}
    residuals = {}
    for name, (validation, calibration, forecast) in predictions.items():
        residual = forecast - actual
        residuals[name] = residual
        target_shift = target_labels - calibration
        by_asset = {asset: np.log(np.exp(target_shift[training["asset"].eq(asset)]).mean()) for asset in ASSETS}
        shifts = {"qlike": 0,
                  "qlike_old_level_shift": np.log(np.exp(y_validation - validation).mean()),
                  "qlike_one_week_pooled_level": np.log(np.exp(target_shift).mean()),
                  "qlike_one_week_asset_level": test["asset"].map(by_asset).to_numpy()}
        loss = {"mse": residual**2}
        for metric, shift in shifts.items():
            adjusted = residual + shift
            loss[metric] = np.expm1(-adjusted) + adjusted
        losses[name] = loss
    return losses, residuals


def rolling_level_shifts(residuals, test, lookbacks):
    dates = test.index
    common = np.zeros(len(test), dtype=bool)
    shifts = {name: {days: np.full(len(test), np.nan) for days in lookbacks} for name in residuals}
    for asset in ASSETS:
        cells = np.flatnonzero(test["asset"].eq(asset).to_numpy())
        asset_dates = dates[cells]
        known_after = pd.DatetimeIndex(test["label_end"].iloc[cells])
        pd.testing.assert_index_equal(asset_dates[1:], known_after[:-1], check_names=False)
        common[cells[6 * max(lookbacks):]] = True
        for name, residual in residuals.items():
            values = residual[cells]
            past_ratios = pd.Series(np.exp(-values)).shift(1)
            for days in lookbacks:
                shifts[name][days][cells] = np.log(past_ratios.rolling(6 * days).mean().to_numpy())
    return shifts, common


def rolling_qlike(residuals, losses, test):
    lookbacks = (7, 28)
    shifts, common = rolling_level_shifts(residuals, test, lookbacks)
    scores = {}
    for name, horizons in shifts.items():
        scores[name] = {}
        for days, shift in horizons.items():
            adjusted = residuals[name] + shift
            scores[name][days] = np.expm1(-adjusted) + adjusted
    dates = test.index
    result = {
        "common_holdout_rows": int(common.sum()),
        "first_common_date": str(dates[common].min()),
        "scores": {name: {"raw": float(losses[name]["qlike"][common].mean()),
                          "old_validation_level": float(losses[name]["qlike_old_level_shift"][common].mean()),
                          **{f"rolling_{days}_day_level": float(values[common].mean())
                             for days, values in horizons.items()}} for name, horizons in scores.items()},
    }
    for benchmark in ("ridge_frozen", "last_24_hour_variance"):
        rows = {}
        for days in lookbacks:
            base = scores[benchmark][days][common]
            candidate = scores["network_frozen"][days][common]
            rows[str(days)] = {"gain_pct": float(100 * (1 - candidate.mean() / base.mean())),
                               **block_summary(base[None], candidate[None], dates[common], 14)}
        result[f"MLP_vs_{benchmark}"] = rows
    return result, scores, common


def volatility_regimes(losses, rolling_scores, common, test):
    """Compare model gains when trailing variance has already risen sharply."""
    block_days = 14
    log_variance_ratio = test["rv24"] - test["rv168"]
    variance_ratio = np.exp(log_variance_ratio.to_numpy()[common])
    contrasts = {
        "network_vs_frozen_ridge": ("network_frozen", "ridge_frozen"),
        "network_vs_volatility_spline_ridge": ("network_frozen", "volatility_spline_ridge_frozen"),
        "volatility_spline_ridge_vs_frozen_ridge": ("volatility_spline_ridge_frozen", "ridge_frozen"),
        "network_transfer": ("network_frozen", "network_one_week_target_only"),
        "ridge_transfer": ("ridge_frozen", "ridge_one_week_target_only"),
        "network_vs_last_24_hours": ("network_frozen", "last_24_hour_variance"),
    }
    eligible_dates = test.index[common]
    blocks = (eligible_dates - eligible_dates.min()).days.to_numpy() // block_days
    block_count = blocks.max() + 1
    rng = np.random.default_rng(9317 + block_days)
    block_draws = rng.integers(block_count, size=(3000, block_count))
    scores = {"mse": {name: values["mse"][common] for name, values in losses.items()},
              "qlike_28_day_level": {name: values[28][common] for name, values in rolling_scores.items()}}
    boundary = ELEVATED_VARIANCE_RATIO
    stress = variance_ratio >= boundary
    groups = {"rest": ~stress, "elevated": stress}
    assets = test["asset"].to_numpy()[common]
    result = {
        "trailing_24h_to_168h_variance_ratio": boundary,
        "block_days": block_days,
        "rows": {label: int(mask.sum()) for label, mask in groups.items()},
        "blocks": {label: int(np.unique(blocks[mask]).size) for label, mask in groups.items()},
        "rows_by_asset": {
            asset: {label: int((mask & (assets == asset)).sum())
                    for label, mask in groups.items()} for asset in ASSETS},
        "contrasts": {},
        "network_vs_ridge_sensitivity": {},
    }
    for metric, by_name in scores.items():
        result["contrasts"][metric] = {}
        for label, (model, benchmark) in contrasts.items():
            by_regime, bootstrap = {}, {}
            for regime, mask in groups.items():
                base = np.bincount(blocks[mask], by_name[benchmark][mask], minlength=block_count)
                candidate = np.bincount(blocks[mask], by_name[model][mask], minlength=block_count)
                denominator = base[block_draws].sum(axis=1)
                numerator = candidate[block_draws].sum(axis=1)
                if np.any(denominator <= 0):
                    raise ValueError(f"Some {regime} draws lack positive {metric} benchmark loss")
                bootstrap[regime] = 100 * (1 - numerator / denominator)
                by_regime[regime] = {
                    "gain_pct": float(100 * (1 - candidate.sum() / base.sum())),
                    "paired_interval_pct": np.quantile(bootstrap[regime], [.025, .975]).tolist(),
                }
            by_regime["elevated_minus_rest"] = {
                "gain_pp": by_regime["elevated"]["gain_pct"] - by_regime["rest"]["gain_pct"],
                "paired_interval_pp": np.quantile(bootstrap["elevated"] - bootstrap["rest"],
                                                   [.025, .975]).tolist(),
            }
            result["contrasts"][metric][label] = by_regime
        ridge_loss = by_name["ridge_frozen"]
        reduction = ridge_loss - by_name["network_frozen"]
        threshold_checks = {}
        for threshold in (1.5, boundary, 3):
            high = variance_ratio >= threshold
            threshold_checks[str(threshold)] = {
                "rows": int(high.sum()),
                "elevated_gain_pct": float(100 * reduction[high].sum() / ridge_loss[high].sum()),
                "rest_gain_pct": float(100 * reduction[~high].sum() / ridge_loss[~high].sum()),
            }
        result["network_vs_ridge_sensitivity"][metric] = {
            "threshold_checks": threshold_checks,
            "elevated_loss_reduction_excluding_asset_pct": {
                asset: float(100 * reduction[stress & (assets != asset)].sum()
                             / ridge_loss[stress & (assets != asset)].sum()) for asset in ASSETS},
            "elevated_loss_reduction_per_holdout_row": float(reduction[stress].sum() / len(reduction)),
            "rest_loss_reduction_per_holdout_row": float(reduction[~stress].sum() / len(reduction)),
        }
    return result


def summarize(predictions, y_validation, training, test):
    actual = test["correction"].to_numpy()
    losses, residuals = qlike_calibrations(predictions, y_validation, training, test)
    dates = test.index
    first_half = dates < "2026-07-01"
    partitions = {"Jan_Oct": np.ones(len(test), dtype=bool), "Jan_Jun": first_half, "Jul_Oct": ~first_half}
    benchmarks = ("ridge_frozen", "volatility_spline_ridge_frozen", "network_one_week_target_only",
                  "ridge_one_week_target_only")
    result = {}
    for period, mask in partitions.items():
        main = losses["network_frozen"]["mse"][mask]
        outcome = {"rows": int(np.count_nonzero(mask))}
        outcome["loss"] = {name: {metric: float(values[mask].mean()) for metric, values in scores.items()}
                           for name, scores in losses.items()}
        for name, values in residuals.items():
            selected = values[mask]
            oracle_shift = np.log(np.exp(-selected).mean())
            centered = selected + oracle_shift
            expected_shape_loss = selected.mean() + oracle_shift
            np.testing.assert_allclose(np.mean(np.expm1(-centered) + centered), expected_shape_loss, atol=1e-12)
            outcome["loss"][name]["qlike_ex_post_level_diagnostic"] = float(expected_shape_loss)
        outcome["neural_improvement"] = {}
        for benchmark in benchmarks:
            base = losses[benchmark]["mse"][mask]
            details = block_summary(base[None, :], main[None, :], dates[mask], 14)
            outcome["neural_improvement"][benchmark] = {"pct": float(100 * (1 - main.mean() / base.mean())), **details}
        frozen = losses["ridge_frozen"]["mse"][mask]
        local = losses["ridge_one_week_target_only"]["mse"][mask]
        outcome["linear_transfer_improvement"] = {
            "pct": float(100 * (1 - frozen.mean() / local.mean())),
            **block_summary(local[None], frozen[None], dates[mask], 14),
        }
        by_asset = {}
        gains = losses["ridge_frozen"]["mse"] - losses["network_frozen"]["mse"]
        correction = predictions["network_frozen"][-1] - predictions["ridge_frozen"][-1]
        alignment = 2 * (actual - predictions["ridge_frozen"][-1]) * correction
        np.testing.assert_allclose(gains, alignment - correction**2, atol=1e-11, rtol=1e-11)
        for asset in ASSETS:
            own = mask & test["asset"].eq(asset).to_numpy()
            others = mask & ~own
            base = losses["ridge_frozen"]["mse"][own]
            by_asset[asset] = {
                "ridge_frozen_mse": float(base.mean()),
                "neural_mse_gain_pct": float(100 * gains[own].mean() / base.mean()),
                "ridge_error_alignment": float(alignment[own].mean()),
                "neural_disagreement": float(np.mean(correction[own]**2)),
                "neural_gain_leaving_this_asset_out_pct": float(
                    100 * gains[others].mean() / losses["ridge_frozen"]["mse"][others].mean()),
            }
        outcome["by_asset"] = by_asset
        result[period] = outcome
    levels, rolling_scores, common = rolling_qlike(residuals, losses, test)
    return result, levels, volatility_regimes(losses, rolling_scores, common, test)


def state_dependent_exposure(combined, forecasts):
    """Replay a fixed rule that uses the network only when recent variance is elevated."""
    ratio = np.exp((combined["rv24"] - combined["rv168"]).to_numpy())
    ridge = forecasts["volatility_spline_ridge_frozen"][-1]
    network = forecasts["network_frozen"][-1]
    corrections = {"Ridge": ridge, "Network": network,
                   "State-dependent": np.where(ratio >= ELEVATED_VARIANCE_RATIO, network, ridge)}
    actual = combined["correction"].to_numpy()
    shifts, common = rolling_level_shifts({name: value - actual for name, value in corrections.items()},
                                          combined, (28,))
    # The first two months provide a contiguous month-end reference for targeting.
    begin = pd.Timestamp("2026-03-01")
    sorted_rows = np.argsort(combined.index.to_numpy(), kind="stable")
    reference_rows = sorted_rows[common[sorted_rows] & (combined.index[sorted_rows] < begin)]
    test_rows = sorted_rows[combined.index[sorted_rows] >= begin]
    if not common[test_rows].all():
        raise ValueError("Calibrated forecasts must be available for every replay mark")
    reference, test = combined.iloc[reference_rows], combined.iloc[test_rows]
    cut = test.index.searchsorted(NOVEMBER_START)
    slices = {"Mar_Oct": slice(0, cut), "Nov": slice(cut, len(test))}
    elevated = ratio[test_rows] >= ELEVATED_VARIANCE_RATIO
    calibrated = {}
    for name, values in corrections.items():
        online = values + shifts[name][28]
        calibrated[name] = [(online[reference_rows], online[test_rows])]
    forecast_losses = {}
    for period, section in slices.items():
        realized = actual[test_rows][section]
        forecast_losses[period] = {}
        for name, fitted in calibrated.items():
            error = corrections[name][test_rows][section] - realized
            online_error = fitted[0][1][section] - realized
            forecast_losses[period][name] = {"log_mse": float(np.mean(error**2)),
                                             "calibrated_qlike": float(np.mean(np.expm1(-online_error) + online_error))}
    return {
        "reference_rows": len(reference),
        "first_reference_mark": str(reference.index[0]),
        "first_replay_mark": str(test.index[0]),
        "mean_exposure_per_asset_month": TARGET_WEIGHT,
        "forecast_loss": forecast_losses,
        "policies": replay_equal_budget(reference, test, calibrated, slices,
                                        variance_powers={name: 1.0 for name in calibrated},
                                        states={"elevated": elevated, "rest": ~elevated}),
        "stochastic_budget": replay_stochastic_budget(
            reference, test, calibrated, ratio[reference_rows] >= ELEVATED_VARIANCE_RATIO, elevated, slices),
    }


def november_holdout(source, november_archive, fitted_reference, training, test):
    _, evaluation = new_bars(source)
    provenance = append_november(evaluation, november_archive, ASSETS)
    examples = [study.split(study.make_examples(evaluation[asset], asset, include_returns=True),
                            NOVEMBER_START, NOVEMBER_END)
                for asset in ASSETS]
    expected = pd.date_range(NOVEMBER_START, NOVEMBER_END, freq="4h", inclusive="left")
    for asset_rows in examples:
        pd.testing.assert_index_equal(asset_rows.index, expected, check_names=False)
    combined = pd.concat([test, *examples])
    forecasts, yv, _ = reproduce_forecasts(*fitted_reference, training, combined)
    losses, residuals = qlike_calibrations(forecasts, yv, training, combined)
    _, rolling_scores, common = rolling_qlike(residuals, losses, combined)
    forward = combined.index >= NOVEMBER_START
    if not common[forward].all():
        raise ValueError("The November holdout is missing trailing calibration history")
    ratio = np.exp((combined["rv24"] - combined["rv168"]).to_numpy())
    elevated = ratio >= ELEVATED_VARIANCE_RATIO
    masks = {"rest": forward & ~elevated, "elevated": forward & elevated}
    asset_ids = combined["asset"].to_numpy()
    blocks = (combined.index - NOVEMBER_START).days.to_numpy() // 14
    result = {
        "start": str(NOVEMBER_START), "end_exclusive": str(NOVEMBER_END),
        "benchmark": "volatility_spline_ridge_frozen",
        "trailing_24h_to_168h_variance_ratio": ELEVATED_VARIANCE_RATIO,
        "source_files": provenance,
        "rows": {key: int(mask.sum()) for key, mask in masks.items()},
        "rows_by_asset": {asset: {key: int((mask & (asset_ids == asset)).sum()) for key, mask in masks.items()}
                          for asset in ASSETS},
        "two_week_blocks": {key: int(np.unique(blocks[mask]).size) for key, mask in masks.items()},
    }
    for metric, scores in (("mse", {key: value["mse"] for key, value in losses.items()}),
                           ("qlike_28_day_level", {key: value[28] for key, value in rolling_scores.items()})):
        comparison = {}
        for regime, mask in masks.items():
            ridge = float(scores["volatility_spline_ridge_frozen"][mask].mean())
            network = float(scores["network_frozen"][mask].mean())
            comparison[regime] = {"benchmark_loss": ridge, "network_loss": network,
                                  "gain_pct": 100 * (1 - network / ridge)}
        comparison["elevated_minus_rest_pp"] = comparison["elevated"]["gain_pct"] - comparison["rest"]["gain_pct"]
        result[metric] = comparison
    return result, state_dependent_exposure(combined, forecasts)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=ARCHIVE)
    parser.add_argument("--capture", action="store_true")
    parser.add_argument("--data", type=Path, help="Directory containing the 160 original monthly input files")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--november-archive", type=Path, help="Optional separate six-asset November candles")
    args = parser.parse_args()
    if args.capture:
        capture(args.archive)
    if args.data:
        training, test = new_examples(args.archive)
        fitted_reference = old_inputs(args.data)
        predictions, yv, metadata = reproduce_forecasts(*fitted_reference, training, test)
        periods, level_test, regimes = summarize(predictions, yv, training, test)
        result = {"assets": ASSETS, "settings": metadata, "new_training_rows": len(training),
                  "periods": periods, "online_qlike_level": level_test, "volatility_regime_diagnostic": regimes}
        if args.november_archive:
            result["november_time_holdout"], result["state_dependent_exposure"] = november_holdout(
                args.archive, args.november_archive, fitted_reference, training, test)
        output = json.dumps(result, indent=2, allow_nan=False)
        if args.output:
            args.output.write_text(output + "\n", encoding="utf-8")
        else:
            print(output)
    elif not args.capture:
        parser.error("pass --data to fit and evaluate models, or --capture to freeze the public target inputs")

