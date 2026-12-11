"""Compare volatility policies with an exactly matched causal monthly exposure budget."""

import numpy as np
import pandas as pd

import risk_decision as risk


MODES = ("projection", "paced", "full_month_reference")


def enforce_budget(desired, target, lower, upper, pace):
    """Use only the current desired weight and the announced number of marks."""
    desired = np.asarray(desired, dtype=float)
    weights = np.empty(desired.shape)
    clamped = np.zeros(desired.shape, dtype=bool)
    marks = desired.shape[-1]
    remaining = np.full(desired.shape[:-1], target * marks)
    for i in range(marks):
        next_weight = desired[..., i]
        count = marks - i
        if pace:
            next_weight = next_weight + (remaining / count - target)
        if count == 1:
            weights[..., i] = remaining
        else:
            lo = np.maximum(lower, remaining - (count - 1) * upper)
            hi = np.minimum(upper, remaining - (count - 1) * lower)
            weights[..., i] = np.clip(next_weight, lo, hi)
        clamped[..., i] = np.abs(next_weight - weights[..., i]) > 1e-10
        remaining -= weights[..., i]
    np.testing.assert_allclose(weights.mean(axis=-1), target, atol=1e-12, rtol=0)
    if weights.min() < lower - 1e-10 or weights.max() > upper + 1e-10:
        raise ValueError("The exposure projection violated the allowed weight range")
    return weights, clamped


def asset_months(test):
    assets = test["asset"].to_numpy()
    months = test.index.to_period("M")
    for asset in np.unique(assets):
        rows = np.flatnonzero(assets == asset)
        for month in months[rows].unique().sort_values():
            expected = pd.date_range(month.start_time, (month + 1).start_time, freq="4h", inclusive="left")
            positions = rows[months[rows] == month]
            if not test.index[positions].equals(expected):
                raise ValueError(f"The monthly budget needs all scheduled marks for {asset} {month}")
            yield asset, positions


def full_month_projection(desired, target, lower, upper):
    """Retrospective nearest feasible path, using the entire month's desired weights."""
    lo = lower - desired.max(axis=-1, keepdims=True)
    hi = upper - desired.min(axis=-1, keepdims=True)
    for _ in range(56):
        shift = (lo + hi) / 2
        weights = np.clip(desired + shift, lower, upper)
        needs_more = weights.mean(axis=-1, keepdims=True) < target
        lo = np.where(needs_more, shift, lo)
        hi = np.where(needs_more, hi, shift)
    np.testing.assert_allclose(weights.mean(axis=-1), target, atol=1e-12, rtol=0)
    at_bounds = (weights <= lower + 1e-10) | (weights >= upper - 1e-10)
    return weights, at_bounds


def budget_paths(base, months, mode):
    desired, unconstrained_prior = base
    weights = np.empty_like(desired)
    previous = np.empty_like(desired)
    clamped = np.zeros_like(desired, dtype=bool)
    # Months arrive in calendar order within each asset, so previous weights carry across month boundaries.
    prior_asset, prior_weight = None, None
    for asset, rows in months:
        desired_weights = desired[:, rows]
        if mode == "full_month_reference":
            fitted, touched = full_month_projection(desired_weights, risk.TARGET_WEIGHT,
                                                      risk.LOWER_WEIGHT, risk.UPPER_WEIGHT)
        else:
            fitted, touched = enforce_budget(desired_weights, risk.TARGET_WEIGHT,
                                             risk.LOWER_WEIGHT, risk.UPPER_WEIGHT, mode == "paced")
        weights[:, rows], clamped[:, rows] = fitted, touched
        start_weight = prior_weight if asset == prior_asset else unconstrained_prior[:, rows[0]]
        previous[:, rows] = np.column_stack((start_weight, fitted[:, :-1]))
        prior_asset, prior_weight = asset, fitted[:, -1]
    return weights, previous, clamped


def state_risk_contributions(weight, ridge, variance, states):
    delta = weight - ridge
    baseline = np.sum(ridge**2 * variance)
    linear = -2 * variance * ridge * delta
    quadratic = -variance * delta**2
    total = 100 * (linear + quadratic).sum() / baseline
    np.testing.assert_allclose(total, 100 * (1 - np.sum(weight**2 * variance) / baseline), atol=1e-12)
    return {name: {"risk_reduction_pp": float(100 * (linear + quadratic)[mask].sum() / baseline),
                   "linear_risk_reduction_pp": float(100 * linear[mask].sum() / baseline),
                   "quadratic_risk_reduction_pp": float(100 * quadratic[mask].sum() / baseline),
                   "mean_exposure_delta_pp": float(100 * delta[mask].mean())}
            for name, mask in states.items()}


def replay_equal_budget(validation, test, forecasts, slices, variance_powers=None, states=None):
    months = list(asset_months(test))
    gross = risk.incoming_gross_returns(validation, test)
    variance_powers = {"Inverse variance": 1.0} if variance_powers is None else variance_powers
    output = {}
    for response in risk.RESPONSIVENESS:
        base, variance = risk.weight_paths(validation, test, forecasts, response, daily_reference=True,
                                           variance_powers=variance_powers)
        output[str(response)] = {}
        for mode in MODES:
            policies = {name: budget_paths(paths, months, mode) for name, paths in base.items()}
            report = {}
            for name, section in slices.items():
                positions = np.arange(section.start, section.stop)
                weeks = test.index[positions].to_period("W-SUN").nunique()
                assessments = {}
                for block_weeks in (1, 2):
                    count = (weeks + block_weeks - 1) // block_weeks
                    rng = np.random.default_rng(254)
                    draws = np.vstack((np.arange(count), rng.integers(count, size=(4000, count))))
                    metrics = {model: risk.block_metrics(test, w, np.abs(w - prior), variance, positions,
                                                         draws, block_weeks)
                               for model, (w, prior, _) in policies.items()}
                    baseline = metrics["Ridge"][1]
                    for model, values in metrics.items():
                        gain = 100 * (1 - values[1] / baseline)
                        entry = assessments.setdefault(model, {"actual_risk_proxy": float(values[1, 0]),
                                                               "mean_exposure": float(values[0, 0]),
                                                               "risk_reduction_vs_ridge_pct": float(gain[0])})
                        entry[f"week_block_{block_weeks}_95_pct"] = np.quantile(gain[1:], [0.025, 0.975]).tolist()
                ends = np.array([rows[-6:] for _, rows in months if section.start <= rows[0] < section.stop]).ravel()
                calendar_months = test.index[positions].to_period("M")
                ridge_weights, ridge_previous, _ = policies["Ridge"]
                ridge_weight = ridge_weights[0, positions]
                ridge_risk = ridge_weight**2 * variance[positions]
                if states is not None:
                    regime_masks = {label: mask[positions] for label, mask in states.items()}
                    ridge_sale = np.maximum(
                        risk.drifted_weight(ridge_previous[0, positions], gross[positions]) - ridge_weight, 0)
                for model, (w, prior, clamped) in policies.items():
                    entry = assessments[model]
                    np.testing.assert_allclose(entry["mean_exposure"], risk.TARGET_WEIGHT, atol=1e-12, rtol=0)
                    entry["mean_budget_adjustment_pp"] = float(100 * np.abs(w[:, positions] - base[model][0][:, positions]).mean())
                    clip_key = "bound_fraction" if mode == "full_month_reference" else "clamped_fraction"
                    entry[clip_key] = float(clamped[:, positions].mean())
                    entry["month_end_adjustment_pp"] = float(100 * np.abs(w[:, ends] - base[model][0][:, ends]).mean())
                    entry["trading_scenarios_bps"] = risk.execution_scenarios(test, w, prior, gross, positions)
                    policy_risk = w[0, positions]**2 * variance[positions]
                    if states is not None:
                        entry["state_risk_contributions"] = state_risk_contributions(
                            w[0, positions], ridge_weight, variance[positions], regime_masks)
                        sale = np.maximum(risk.drifted_weight(prior[0, positions], gross[positions])
                                          - w[0, positions], 0)
                        entry["sell_notional_overlap_with_ridge_pct"] = float(
                            200 * np.minimum(sale, ridge_sale).sum() / (sale + ridge_sale).sum())
                    omitted = {}
                    for month in calendar_months.unique().sort_values():
                        keep = calendar_months != month
                        if keep.any():
                            omitted[str(month)] = float(100 * (1 - policy_risk[keep].mean() / ridge_risk[keep].mean()))
                    entry["risk_reduction_omitting_month_pct"] = omitted
                report[name] = {"weeks": weeks, "observations": len(positions), "policies": assessments}
            output[str(response)][mode] = report
    return output
