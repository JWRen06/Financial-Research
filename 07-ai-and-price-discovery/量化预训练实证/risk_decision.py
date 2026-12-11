"""Audit a capped inverse-volatility rule using frozen variance forecasts."""

import numpy as np


TARGET_WEIGHT = 0.60
LOWER_WEIGHT = 0.25
UPPER_WEIGHT = 1.0
RESPONSIVENESS = (1.0, 0.25)
REFERENCE_FORECASTS = 28 * 6
COSTS_BPS = (0, 5, 10, 25)


def exposure_path(inverse_volatility, scale, response, initial):
    desired = (scale * inverse_volatility).clip(LOWER_WEIGHT, UPPER_WEIGHT)
    if response == 1:
        return desired
    weights = np.empty_like(desired)
    previous = initial
    for idx, target in enumerate(desired):
        previous += response * (target - previous)
        weights[idx] = previous
    return weights


def validate_weight_scale(inverse_volatility, response):
    low, high = 0.0, UPPER_WEIGHT / inverse_volatility.min()
    for _ in range(56):
        midpoint = (low + high) / 2
        weights = exposure_path(inverse_volatility, midpoint, response, TARGET_WEIGHT)
        if weights.mean() < TARGET_WEIGHT:
            low = midpoint
        else:
            high = midpoint
    np.testing.assert_allclose(weights.mean(), TARGET_WEIGHT, atol=1e-9)
    return midpoint, weights[-1]


def daily_reference_path(validation, forecast, dates, response, initial):
    if len(validation) < REFERENCE_FORECASTS:
        raise ValueError("Daily exposure targeting requires 28 days of previous forecasts")
    history = np.concatenate([validation, forecast])
    weights = np.empty_like(forecast)
    boundaries = np.r_[0, np.flatnonzero(dates[1:] != dates[:-1]) + 1, len(forecast)]
    previous = initial
    for start, end in zip(boundaries[:-1], boundaries[1:], strict=True):
        known_end = len(validation) + start
        scale, _ = validate_weight_scale(history[known_end - REFERENCE_FORECASTS:known_end], 1)
        weights[start:end] = exposure_path(forecast[start:end], scale, response, previous)
        previous = weights[end - 1]
    return weights


def weight_paths(validation, test, forecasts, response, daily_reference=False, variance_powers=None):
    v_real = np.exp(validation["next_log_rv"].to_numpy())
    t_real = np.exp(test["next_log_rv"].to_numpy())
    v_center = validation["rv24"].to_numpy()
    t_center = test["rv24"].to_numpy()
    variance = np.empty(len(test))
    assets = sorted(test["asset"].unique())
    rows = {}
    for asset in assets:
        v_ids = np.flatnonzero(validation["asset"].eq(asset))
        t_ids = np.flatnonzero(test["asset"].eq(asset))
        assert validation.index[v_ids].is_monotonic_increasing and test.index[t_ids].is_monotonic_increasing
        rows[asset] = (v_ids, t_ids)
        variance[t_ids] = t_real[t_ids] / v_real[v_ids].mean()

    constant = np.full((1, len(test)), TARGET_WEIGHT)
    results = {"Constant 60%": (constant, constant)}
    variance_powers = variance_powers or {}
    for model, fitted in forecasts.items():
        draws = np.empty((len(fitted), len(test)))
        previous = np.empty_like(draws)
        power = variance_powers.get(model, 0.5)
        for draw, (v_delta, t_delta) in enumerate(fitted):
            v_inverse = np.exp(-power * (v_center + v_delta))
            t_inverse = np.exp(-power * (t_center + t_delta))
            for v_ids, t_ids in rows.values():
                scale, final_validation = validate_weight_scale(v_inverse[v_ids], response)
                if daily_reference:
                    path = daily_reference_path(v_inverse[v_ids], t_inverse[t_ids],
                                                test.index[t_ids].normalize().to_numpy(), response, final_validation)
                else:
                    path = exposure_path(t_inverse[t_ids], scale, response, final_validation)
                draws[draw, t_ids] = path
                previous[draw, t_ids] = np.r_[final_validation, path[:-1]]
            if model == "Persistence" and draw == 0:
                # A uniform multiplicative calibration of variance disappears after weight-scale fitting.
                sample_v, sample_t = next(iter(rows.values()))
                original, initial = validate_weight_scale(v_inverse[sample_v], response)
                adjusted, alternate = validate_weight_scale(v_inverse[sample_v] / 3, response)
                np.testing.assert_allclose(exposure_path(t_inverse[sample_t], original, response, initial),
                                           exposure_path(t_inverse[sample_t] / 3, adjusted, response, alternate), atol=1e-12)
        results[model] = draws, previous
    return results, variance


def block_metrics(test, weights, turnover, variance, positions, resamples, block_weeks=1):
    times = test.index[positions]
    asset_names = test["asset"].to_numpy()[positions]
    periods = times.to_period("W-SUN")
    weeks = periods.unique().sort_values()
    groups = weeks.get_indexer(periods) // block_weeks
    weight = weights[:, positions]
    trading = turnover[:, positions]
    risk = weight**2 * variance[positions]
    total = []
    for asset in sorted(np.unique(asset_names)):
        where = asset_names == asset
        blocks = [np.flatnonzero(where & (groups == group)) for group in range(groups.max() + 1)]
        counts = np.array([len(block) for block in blocks])
        def sums(array):
            return np.column_stack([array[:, block].sum(axis=1) for block in blocks])
        count = counts[resamples].sum(axis=1)
        mean_w = sums(weight)[:, resamples].sum(axis=-1) / count
        mean_risk = sums(risk)[:, resamples].sum(axis=-1) / count
        mean_trade = sums(trading)[:, resamples].sum(axis=-1) / count
        relative_scale = TARGET_WEIGHT / mean_w
        total.append(np.stack([mean_w, mean_risk, mean_risk * relative_scale**2,
                               mean_trade, mean_trade * relative_scale]))
    return np.stack(total).mean(axis=(0, 2))


def incoming_gross_returns(validation, test):
    """A rebalance uses the gross price move ending at its current execution mark."""
    before = np.empty(len(test))
    known = test["next_gross_return"].to_numpy()
    for asset in test["asset"].unique():
        v = validation.loc[validation["asset"].eq(asset)]
        t_ids = np.flatnonzero(test["asset"].eq(asset))
        if v["label_end"].iloc[-1] != test.index[t_ids[0]]:
            raise ValueError("Validation and test marks must be consecutive for the trading replay")
        if np.any(test["label_end"].to_numpy()[t_ids[:-1]] != test.index[t_ids[1:]]):
            raise ValueError("Trading replay requires contiguous 4-hour marks for each asset")
        before[t_ids] = np.r_[v["next_gross_return"].iloc[-1], known[t_ids[:-1]]]
    return before


def drifted_weight(previous, gross_return):
    equity = previous * gross_return
    return equity / (1 - previous + equity)


def notional_and_fee(target, previous, gross_return, fee):
    """Trade as a fraction of pre-trade wealth, targeting a post-fee weight."""
    pre_trade = drifted_weight(previous, gross_return)
    gap = target - pre_trade
    trade = gap / (1 + fee * target * np.sign(gap))
    charge = fee * np.abs(trade)
    np.testing.assert_allclose((pre_trade + trade) / (1 - charge), target, atol=1e-12)
    return np.abs(trade), charge


def execution_scenarios(test, weights, prior_weights, before, positions):
    assets = test["asset"].to_numpy()[positions]
    target = weights[:, positions]
    previous = prior_weights[:, positions]
    incoming = before[positions]
    subsequent = test["next_gross_return"].to_numpy()[positions]
    gross_log_return = np.log1p(target * (subsequent - 1))
    by_asset = [np.flatnonzero(assets == asset) for asset in sorted(np.unique(assets))]
    output = {}
    for bps in COSTS_BPS:
        notional, charge = notional_and_fee(target, previous, incoming, bps / 1e4)
        # The net and no-fee paths use the same prescribed weights, so their wealth ratio is a product of fee factors.
        log_drag = -np.log1p(-charge)
        relative_drag = [-np.expm1(-log_drag[:, ids].sum(axis=1)).mean() for ids in by_asset]
        net_returns = [np.expm1((gross_log_return[:, ids] - log_drag[:, ids]).sum(axis=1)).mean()
                       for ids in by_asset]
        output[str(bps)] = {"asset_notional_per_4h": float(np.mean([notional[:, ids].mean() for ids in by_asset])),
                            "wealth_drag_percent": float(100 * np.mean(relative_drag)),
                            "mean_asset_sleeve_return_percent": float(100 * np.mean(net_returns))}
    return output


def decision_results(validation, test, forecasts, periods, daily_reference=False):
    selected = {name: forecasts[name] for name in ("Persistence", "EWMA", "HAR target only", "MLP target only",
                                                   "MLP 224 source days", "Ridge 224 source days")}
    before = incoming_gross_returns(validation, test)
    output = {}
    states = {}
    for response in RESPONSIVENESS:
        decisions, variance = weight_paths(validation, test, selected, response, daily_reference)
        if daily_reference:
            states[str(response)] = decisions, variance
        results = {}
        for name, positions in periods.items():
            weeks = test.index[positions].to_period("W-SUN").nunique()
            rng = np.random.default_rng(254)
            draws = np.vstack((np.arange(weeks), rng.integers(weeks, size=(2000, weeks))))
            metrics = {model: block_metrics(test, w, np.abs(w - prior), variance, positions, draws)
                       for model, (w, prior) in decisions.items()}
            summaries = {}
            for model, values in metrics.items():
                summary = dict(zip(("mean_exposure", "realized_variance_proxy", "comparable_exposure_variance_proxy",
                                    "exposure_change_per_4h", "comparable_exposure_change_per_4h"), values[:, 0].tolist()))
                weights, priors = decisions[model]
                summary["trading_scenarios_bps"] = execution_scenarios(test, weights, priors, before, positions)
                for baseline in ("Constant 60%", "Persistence", "EWMA", "Ridge 224 source days"):
                    improvement = 100 * (1 - values[2] / metrics[baseline][2])
                    summary[f"risk_reduction_vs_{baseline}"] = {"percent": float(improvement[0]),
                                                                  "weekly_bootstrap_95": np.quantile(improvement[1:], [0.025, 0.975]).tolist()}
                summaries[model] = summary
            results[name] = summaries
        output[str(response)] = results
    if not daily_reference:
        return output, None
    from order_overlap import overlap_results

    return output, overlap_results(validation, test, before, periods, states, drifted_weight, TARGET_WEIGHT)
