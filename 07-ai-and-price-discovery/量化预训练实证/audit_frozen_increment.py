"""Test whether the frozen neural forecast adds to a strong nonlinear ridge baseline."""

import argparse
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

import audit_new_target_assets as parent
import run_study as study


HERE = Path(__file__).resolve().parent
NOVEMBER_ARCHIVE = HERE.parent / "数据" / "Binance六资产小时线_2026Nov.zip"
ARTIFACT = HERE / "新目标资产留出结果.json"


def load_prediction_panel(donor_cache, target_archive, november_archive):
    training, test = parent.new_examples(target_archive)
    _, evaluation = parent.new_bars(target_archive)
    parent.append_november(evaluation, november_archive, parent.ASSETS)
    extra = [study.split(study.make_examples(evaluation[asset], asset, include_returns=True),
                         parent.NOVEMBER_START, parent.NOVEMBER_END) for asset in parent.ASSETS]
    expected = pd.date_range(parent.NOVEMBER_START, parent.NOVEMBER_END, freq="4h", inclusive="left")
    for asset_rows in extra:
        pd.testing.assert_index_equal(asset_rows.index, expected, check_names=False)
    combined = pd.concat([test, *extra])
    predictions, _, _ = parent.reproduce_forecasts(*parent.old_inputs(donor_cache), training, combined)
    panel = combined.loc[:, ["asset", "correction", "label_end"]].copy()
    for key in ("network_frozen", "ridge_frozen", "volatility_spline_ridge_frozen"):
        panel[key] = predictions[key][-1]
    recorded = json.loads(ARTIFACT.read_text(encoding="utf-8"))["periods"]["Jan_Oct"]
    for key in ("network_frozen", "ridge_frozen", "volatility_spline_ridge_frozen"):
        actual = panel.loc[panel.index < parent.NOVEMBER_START]
        check = np.mean((actual[key] - actual["correction"]) ** 2)
        np.testing.assert_allclose(check, recorded["loss"][key]["mse"], rtol=1e-11)
    return panel.sort_index(kind="stable")


def daily_matrix(values, panel):
    dates = panel.index.normalize()
    a = pd.DataFrame({"date": dates, "asset": panel.asset.to_numpy(), "loss": values})
    rows = a.groupby(["date", "asset"]).size().unstack()
    if rows.shape[1] != len(parent.ASSETS) or rows.isna().any().any() or not (rows == 6).all().all():
        raise ValueError("Every calendar day must contain all six scheduled predictions for each asset")
    return a.groupby(["date", "asset"])["loss"].mean().unstack().reindex(columns=parent.ASSETS)


def synchronized_asset_intervals(benchmark, alternative, block):
    b, a = benchmark.to_numpy(), alternative.to_numpy()
    n = len(b)
    rng = np.random.default_rng(90261205 + block)
    starts = rng.integers(0, n, size=(5000, math.ceil(n / block)))
    indices = ((starts[:, :, None] + np.arange(block)) % n).reshape(len(starts), -1)[:, :n]
    b_chosen, a_chosen = b[indices].mean(axis=1), a[indices].mean(axis=1)
    g = 100 * (1 - a.mean(axis=0) / b.mean(axis=0))
    draws = 100 * (1 - a_chosen / b_chosen)
    total_draw = 100 * (1 - a_chosen.sum(axis=1) / b_chosen.sum(axis=1))
    pooled = 100 * (1 - a.mean() / b.mean())
    scale = draws.std(axis=0, ddof=1)
    standardized = np.divide(draws - g, scale, out=np.zeros_like(draws), where=scale > 0)
    critical = np.quantile(np.max(np.abs(standardized), axis=1), 0.95)
    simultaneous = np.column_stack([g - critical * scale, g + critical * scale])
    total = (b_chosen - a_chosen).sum(axis=1, keepdims=True)
    leave_out = 100 * (total - (b_chosen - a_chosen)) / (b_chosen.sum(axis=1, keepdims=True) - b_chosen)
    loss_reduction = (b - a).sum(axis=0)
    leave_points = 100 * (loss_reduction.sum() - loss_reduction) / (b.sum() - b.sum(axis=0))
    return {
        "pooled_point_gain_pct": pooled,
        "pooled_two_sided_95_pct": np.quantile(total_draw, [0.025, 0.975]).tolist(),
        "pooled_two_sided_90_pct": np.quantile(total_draw, [0.05, 0.95]).tolist(),
        "simultaneous_asset_95_pct": {asset: band.tolist() for asset, band in zip(parent.ASSETS, simultaneous)},
        "pointwise_asset_95_pct": {asset: band.tolist() for asset, band in zip(parent.ASSETS, np.quantile(draws, [0.025, 0.975], axis=0).T)},
        "leave_asset_out_gain_pct": dict(zip(parent.ASSETS, leave_points)),
        "leave_asset_out_95_pct": {asset: band.tolist() for asset, band in zip(parent.ASSETS, np.quantile(leave_out, [0.025, 0.975], axis=0).T)},
    }


def mse_weight(residual, adjustment):
    denominator = adjustment @ adjustment
    if denominator == 0:
        return 0.0
    return float(np.clip((residual @ adjustment) / denominator, 0, 1))


def differences(panel, reference, cutoff):
    actual = panel.correction.to_numpy()
    base = panel[reference].to_numpy()
    candidate = panel.network_frozen.to_numpy()
    residual = actual - base
    adjustment = candidate - base
    calibration = panel.label_end.to_numpy() < np.datetime64(cutoff)
    assert calibration.sum() < (panel.index < cutoff).sum()
    asset_ids = panel.asset.to_numpy()
    weight = mse_weight(residual[calibration], adjustment[calibration])
    leave_weights = {asset: mse_weight(residual[calibration & (asset_ids != asset)],
                                      adjustment[calibration & (asset_ids != asset)]) for asset in parent.ASSETS}
    forecasts = {
        "fixed_ridge": base, "fixed_network": candidate,
        "equal_blend": base + 0.5 * adjustment, "first_half_blend": base + weight * adjustment,
        "first_half_other_asset_blend": base + np.array([leave_weights[a] for a in asset_ids]) * adjustment,
    }
    pooled_losses, qlike = {}, {}
    for name, pred in forecasts.items():
        error = pred - actual
        shifts, common = parent.rolling_level_shifts({name: error}, panel, (28,))
        assert common[~calibration].all()
        pooled_losses[name] = daily_matrix(error**2, panel)
        online = error + shifts[name][28]
        qlike[name] = daily_matrix(np.expm1(-online) + online, panel)
    dates = next(iter(pooled_losses.values())).index
    groups = {"Jan_Jun": dates < cutoff, "Jul_Oct": (dates >= cutoff) & (dates < parent.NOVEMBER_START),
              "Nov": dates >= parent.NOVEMBER_START, "Jul_Nov": dates >= cutoff}
    result = {}
    for name, mask in groups.items():
        result[name] = {}
        for label, scores in (("mse", pooled_losses), ("qlike_28d", qlike)):
            baseline = scores["fixed_ridge"].loc[mask]
            baseline_mean = baseline.to_numpy().mean()
            if baseline.isna().any().any():
                continue
            stats = {model: float(100 * (1 - outcomes.loc[mask].to_numpy().mean() / baseline_mean))
                     for model, outcomes in scores.items()}
            result[name][label] = {"n": int(mask.sum()) * 6 * len(parent.ASSETS), "point_gains_pct": stats}
            if name in ("Jul_Oct", "Jul_Nov"):
                result[name][label]["blends_block_14"] = {
                    model: synchronized_asset_intervals(baseline, scores[model].loc[mask], 14)["pooled_two_sided_95_pct"]
                    for model in ("fixed_network", "first_half_blend", "first_half_other_asset_blend")
                }
                direct = synchronized_asset_intervals(scores["fixed_network"].loc[mask],
                                                      scores["first_half_blend"].loc[mask], 14)
                result[name][label]["first_half_blend_vs_fixed_network_block_14"] = {
                    "gain_pct": direct["pooled_point_gain_pct"], "paired_95_pct": direct["pooled_two_sided_95_pct"],
                }
    base_loss = pooled_losses["fixed_ridge"]
    net_loss = pooled_losses["fixed_network"]
    observed = base_loss.index < parent.NOVEMBER_START
    monthly = []
    for month, mask in ((m, base_loss.index.to_period("M") == m) for m in base_loss.index.to_period("M").unique()):
        basset = base_loss.loc[mask].mean().to_numpy()
        nasset = net_loss.loc[mask].mean().to_numpy()
        monthly.append({"month": str(month), "days": int(mask.sum()),
                        "pooled_gain_pct": 100 * (1 - nasset.sum() / basset.sum()),
                        "asset_gains_pct": dict(zip(parent.ASSETS, 100 * (1 - nasset / basset)))})
    gain = (base_loss - net_loss).loc[observed].sum(axis=0)
    pooled_set = panel.index < parent.NOVEMBER_START
    row_base = residual[pooled_set] ** 2
    row_net = (candidate[pooled_set] - actual[pooled_set]) ** 2
    ratios = row_net.mean() / row_base.mean()
    centered = row_net - ratios * row_base
    naive_se = 100 * centered.std(ddof=1) / (np.sqrt(len(centered)) * row_base.mean())
    naive_ci = 100 * (1 - ratios) + 1.95996398454005 * naive_se * np.array([-1, 1])
    intervals = {size: synchronized_asset_intervals(base_loss.loc[observed], net_loss.loc[observed], size) for size in (7, 14, 28)}
    return {
        "Jan_to_Oct_frozen_network_block_intervals": intervals,
        "deliberately_independent_row_normal_95_pct_diagnostic": naive_ci.tolist(),
        "asset_share_of_pooled_Jan_to_Oct_absolute_mse_gain": (gain / gain.sum()).to_dict(),
        "monthly_frozen_network_pct": monthly,
        "calibration_labels_available_strictly_before_Jul_1": int(calibration.sum()),
        "globally_fitted_weight_Jan_to_Jun": weight, "other_five_fitted_weight_Jan_to_Jun": leave_weights,
        "forecast_combinations": result,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--target", type=Path, default=parent.ARCHIVE)
    parser.add_argument("--november", type=Path, default=NOVEMBER_ARCHIVE)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    panel = load_prediction_panel(args.data, args.target, args.november)
    cutoff = pd.Timestamp("2026-07-01")
    results = {reference: differences(panel, reference, cutoff)
               for reference in ("ridge_frozen", "volatility_spline_ridge_frozen")}
    output = json.dumps(results, indent=2, allow_nan=False) + "\n"
    if args.output:
        args.output.write_text(output, encoding="utf-8")
    else:
        print(output)
