"""Value the unused monthly exposure budget with a frozen two-state risk model."""

import numpy as np

from audit_date_coverage import block_summary
from audit_exposure_budget import asset_months
import risk_decision as risk


GRID_STEP = .0125
COARSE_STEP = .025


def continuation_slopes(state_risks, transition, max_marks, step):
    """Solve the Bellman recursion on a bounded, equally spaced exposure grid."""
    lower, upper = risk.LOWER_WEIGHT, risk.UPPER_WEIGHT
    increments = round((upper - lower) / step)
    np.testing.assert_allclose(lower + step * increments, upper, rtol=0, atol=1e-12)
    previous = np.zeros((len(state_risks), 1))
    slopes = []
    for marks in range(1, max_marks + 1):
        future = transition @ previous
        current_slopes = np.diff(future, axis=1) / step
        if np.any(np.diff(current_slopes, axis=1) < -1e-8):
            raise ValueError("Future cost must be convex in remaining exposure")
        slopes.append(current_slopes)
        current = np.full((len(state_risks), marks * increments + 1), np.inf)
        for action in range(increments + 1):
            implied_budget = slice(action, action + previous.shape[1])
            action_risk = state_risks[:, None] * (lower + action * step)**2
            current[:, implied_budget] = np.minimum(current[:, implied_budget], future + action_risk)
        previous = current
    return slopes


def choose_weight(variance, remaining, marks, slopes, step):
    """Minimize current quadratic risk plus a piecewise-linear continuation value."""
    lower, upper = risk.LOWER_WEIGHT, risk.UPPER_WEIGHT
    if marks == 1:
        return remaining
    future_marks = marks - 1
    low = max(lower, remaining - future_marks * upper)
    high = min(upper, remaining - future_marks * lower)
    if slopes is None:
        # Future variance is known and fixed at its normalized reference mean of one.
        return float(np.clip(remaining / (1 + variance * future_marks), low, high))
    future_minimum = future_marks * lower
    for _ in range(33):
        mid = (low + high) / 2
        segment = int((remaining - mid - future_minimum) / step)
        segment = max(0, min(segment, slopes.size - 1))
        if 2 * variance * mid < slopes[segment]:
            low = mid
        else:
            high = mid
    return (low + high) / 2


def month_weights(variances, states, future, step=GRID_STEP):
    """Apply the first decision, then reveal the next forecast and update the budget."""
    count = len(variances)
    remaining = risk.TARGET_WEIGHT * count
    weights = np.empty(count)
    for i, (variance, state) in enumerate(zip(variances, states, strict=True)):
        marks = count - i
        slopes = None if future is None else future[marks - 1][state]
        weights[i] = choose_weight(variance, remaining, marks, slopes, step)
        remaining -= weights[i]
    np.testing.assert_allclose(weights.mean(), risk.TARGET_WEIGHT, rtol=0, atol=1e-12)
    if weights.min() < risk.LOWER_WEIGHT - 1e-10 or weights.max() > risk.UPPER_WEIGHT + 1e-10:
        raise ValueError("Budget optimizer exceeded the exposure bounds")
    return weights


def fit_states(reference, reference_state):
    transition_counts = np.zeros((2, 2), dtype=int)
    sums = np.zeros(2)
    counts = np.zeros(2, dtype=int)
    scales = {}
    for asset in reference["asset"].unique():
        own = reference["asset"].eq(asset).to_numpy()
        values = np.exp(reference.loc[own, "next_log_rv"].to_numpy())
        scales[asset] = float(values.mean())
        bits = reference_state[own]
        np.add.at(counts, bits, 1)
        np.add.at(sums, bits, values / scales[asset])
        np.add.at(transition_counts, (bits[:-1], bits[1:]), 1)
    if np.any(counts == 0):
        raise ValueError("Both states need realized variance in the reference window")
    risks = sums / counts
    markov = transition_counts + 1
    markov = markov / markov.sum(axis=1, keepdims=True)
    iid = np.tile(counts / counts.sum(), (2, 1))
    return risks, markov, iid, scales, counts, transition_counts


def risk_terms(weight, realized):
    deviation = weight - risk.TARGET_WEIGHT
    signal = np.mean(realized * risk.TARGET_WEIGHT * deviation)
    curvature = np.mean(realized * deviation**2)
    return float(signal), float(curvature)


def previous_weights(weight, asset_rows):
    previous = np.empty(len(weight))
    for rows in asset_rows:
        previous[rows] = np.r_[risk.TARGET_WEIGHT, weight[rows[:-1]]]
    return previous


def shrink_exposure(test, optimized, realized, asset_rows, before, slices):
    """Shrink the causal inverse-risk path toward the constant exposure."""
    development = slices["Mar_Oct"]
    signal, curvature = risk_terms(optimized[development], realized[development])
    fitted = float(np.clip(-signal / curvature, 0, 1)) if curvature else 0.0
    output = {"weights_fit_period": "Mar_Oct", "periods": {}}
    for period, section in slices.items():
        positions = np.arange(section.start, section.stop)
        flat_path = risk.TARGET_WEIGHT**2 * realized[positions]
        flat = flat_path.mean()
        first, second = risk_terms(optimized[positions], realized[positions])
        entries = {}
        for label, intensity in (("fixed_half", .5), ("fitted_on_Mar_Oct", fitted)):
            weight = risk.TARGET_WEIGHT + intensity * (optimized - risk.TARGET_WEIGHT)
            loss = weight[positions]**2 * realized[positions]
            variance = loss.mean()
            np.testing.assert_allclose(variance, flat + 2 * intensity * first + intensity**2 * second, atol=1e-12)
            previous = previous_weights(weight, asset_rows)
            entries[label] = {
                "intensity": intensity,
                "risk_reduction_vs_constant_weight_pct": float(100 * (1 - variance / flat)),
                "risk_reduction_vs_unshrunk_pct": float(100 * (1 - variance / (flat + 2 * first + second))),
                "flat_paired_95": block_summary(flat_path[None], loss[None], test.index[positions], 14),
                "trading_scenarios_bps": risk.execution_scenarios(
                    test, weight[None], previous[None], before, positions),
            }
        output["periods"][period] = {"linear_coefficient_relative_to_flat_pct": 200 * first / flat,
                                     "quadratic_coefficient_relative_to_flat_pct": 100 * second / flat,
                                     "rules": entries}
    return output


def replay_stochastic_budget(reference, test, calibrated, reference_state, test_state, slices):
    reference_state = reference_state.astype(np.intp)
    test_state = test_state.astype(np.intp)
    if reference["label_end"].max() > test.index.min():
        raise ValueError("The state model cannot use a label unavailable at the first trade")
    risks, markov, iid, scales, counts, transitions = fit_states(reference, reference_state)
    asset_scale = test["asset"].map(scales).to_numpy()
    realized = np.exp(test["next_log_rv"].to_numpy()) / asset_scale
    forecast_variance = {name: np.exp(test["rv24"].to_numpy() + fitted[0][1]) / asset_scale
                         for name, fitted in calibrated.items()}
    groups = list(asset_months(test))
    max_marks = max(len(rows) for _, rows in groups)
    futures = {
        "constant_mean": (None, GRID_STEP),
        "iid_state": (continuation_slopes(risks, iid, max_marks, GRID_STEP), GRID_STEP),
        "markov_state": (continuation_slopes(risks, markov, max_marks, GRID_STEP), GRID_STEP),
        "markov_coarse_grid": (continuation_slopes(risks, markov, max_marks, COARSE_STEP), COARSE_STEP),
    }
    paths = {mode: {} for mode in futures}
    assets = test["asset"].to_numpy()
    asset_rows = [np.flatnonzero(assets == asset) for asset in scales]
    for mode, (future, step) in futures.items():
        for label, prediction in forecast_variance.items():
            weight = np.empty(len(test))
            for _, rows in groups:
                weight[rows] = month_weights(prediction[rows], test_state[rows], future, step)
            paths[mode][label] = weight, previous_weights(weight, asset_rows)
    before = risk.incoming_gross_returns(reference, test)
    flat_weight = np.full((1, len(test)), risk.TARGET_WEIGHT)
    policies = {}
    for period, section in slices.items():
        positions = np.arange(section.start, section.stop)
        dates = test.index[positions]
        flat_risk = risk.TARGET_WEIGHT**2 * realized[positions]
        policies[period] = {
            "observations": len(positions),
            "constant_weight_risk": float(flat_risk.mean()),
            "constant_weight_trading": risk.execution_scenarios(test, flat_weight, flat_weight, before, positions),
            "controllers": {},
        }
        for mode, scenarios in paths.items():
            ridge_loss = scenarios["Ridge"][0][positions]**2 * realized[positions]
            comparison = {}
            for label, (weight, previous) in scenarios.items():
                loss = weight[positions]**2 * realized[positions]
                comparison[label] = {
                    "mean_risk": float(loss.mean()),
                    "risk_reduction_vs_constant_weight_pct": float(100 * (1 - loss.mean() / flat_risk.mean())),
                    "risk_reduction_vs_same_controller_ridge_pct": float(100 * (1 - loss.mean() / ridge_loss.mean())),
                    "ridge_paired_95": block_summary(ridge_loss[None], loss[None], dates, 14),
                    "flat_paired_95": block_summary(flat_risk[None], loss[None], dates, 14),
                    "trading_scenarios_bps": risk.execution_scenarios(
                        test, weight[None], previous[None], before, positions),
                }
            policies[period]["controllers"][mode] = comparison
        policies[period]["markov_coarse_grid_mean_abs_weight_delta_pp"] = {
            name: float(100 * np.abs(paths["markov_state"][name][0][positions]
                                    - paths["markov_coarse_grid"][name][0][positions]).mean())
            for name in calibrated}
    return {
        "first_state_training_mark": str(reference.index.min()),
        "last_state_training_label_end": str(reference["label_end"].max()),
        "grid_step": GRID_STEP, "coarse_grid_step": COARSE_STEP,
        "state_counts": counts.tolist(), "transition_counts": transitions.tolist(),
        "normalized_state_variance": risks.tolist(),
        "markov": markov.tolist(), "iid": iid.tolist(), "holdouts": policies,
        "constant_future_ridge_shrinkage": shrink_exposure(
            test, paths["constant_mean"]["Ridge"][0], realized, asset_rows, before, slices),
    }
