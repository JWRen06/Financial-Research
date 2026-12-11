"""Measure hypothetical order overlap and sensitivity to impact persistence."""

import numpy as np


ORDER_CUTOFF = 0.01
VOLATILITY_RATIO = 2.0
IMPACT_HALFLIVES_HOURS = (0, 4, 12, 24, 72)


def asset_rows(test):
    return {name: np.flatnonzero(test["asset"].eq(name)) for name in sorted(test["asset"].unique())}


def delay_targets(test, previous):
    target = previous.copy()
    prior = np.full_like(target, np.nan)
    for ids in asset_rows(test).values():
        prior[:, ids[1:]] = previous[:, ids[:-1]]
    return target, prior


def visible_volatility_shock(validation, test):
    """Compare the four hours just observed with the trailing baseline at their start."""
    shock = np.zeros(len(test), dtype=bool)
    next_rv = test["next_log_rv"].to_numpy()
    trailing = test["rv24"].to_numpy()
    for asset, ids in asset_rows(test).items():
        initial = validation.loc[validation["asset"].eq(asset)].iloc[-1]
        log_variance_ratio = np.r_[initial["next_log_rv"] - initial["rv24"], next_rv[ids[:-1]] - trailing[ids[:-1]]]
        shock[ids] = log_variance_ratio > np.log(VOLATILITY_RATIO)
    return shock


def simultaneous_sales(orders_a, orders_b, shock, blocks, draws):
    sales_a, sales_b = np.maximum(-orders_a, 0), np.maximum(-orders_b, 0)
    both = (sales_a >= ORDER_CUTOFF) & (sales_b >= ORDER_CUTOFF)
    overlap = np.minimum(sales_a, sales_b)
    volume = sales_a + sales_b
    additions = {
        "joint_sales": both,
        "joint_sales_on_shock": both & shock,
        "joint_sales_without_shock": both & ~shock,
        "sum_sales": volume,
        "overlap_sales": overlap,
        "gross_order": np.abs(orders_a) + np.abs(orders_b),
    }
    result = {key: float(values.mean()) for key, values in additions.items()}
    result["joint_sales_given_shock"] = result.pop("joint_sales_on_shock") / shock.mean()
    result["joint_sales_given_no_shock"] = result.pop("joint_sales_without_shock") / (1 - shock.mean())
    span = np.array([overlap[:, ids].sum(axis=1) for ids in blocks]).T
    all_sales = np.array([volume[:, ids].sum(axis=1) for ids in blocks]).T
    rates = (2 * span[:, draws].sum(axis=-1) / all_sales[:, draws].sum(axis=-1)).mean(axis=0)
    result["overlap_fraction"] = float(rates[0])
    result["overlap_fraction_weekly_bootstrap_95"] = np.quantile(rates[1:], [0.025, 0.975]).tolist()
    return result


def overlap_on_coarser_clocks(orders_a, orders_b, marks, asset_names):
    _, assets = np.unique(asset_names, return_inverse=True)
    rates = {}
    for hours in (12, 24):
        timestamps = marks.floor(f"{hours}h").asi8
        _, groups = np.unique(np.column_stack([assets, timestamps]), axis=0, return_inverse=True)
        fractions = []
        for x, y in zip(orders_a, orders_b, strict=True):
            pooled_a = np.bincount(groups, weights=np.maximum(-x, 0))
            pooled_b = np.bincount(groups, weights=np.maximum(-y, 0))
            fractions.append(2 * np.minimum(pooled_a, pooled_b).sum() / (pooled_a + pooled_b).sum())
        rates[f"overlap_fraction_{hours}h_bin"] = float(np.mean(fractions))
    return rates


def impact_cross_terms(orders_a, orders_b, by_asset):
    """Average a symmetric order-product sum per asset mark under each decay."""
    values = np.zeros(len(IMPACT_HALFLIVES_HOURS))
    for ids in by_asset:
        center = len(ids) - 1
        lags = 4 * np.abs(np.arange(-center, center + 1))
        kernels = np.vstack([
            np.exp2(-lags / hours) if hours else lags == 0
            for hours in IMPACT_HALFLIVES_HOURS
        ])
        correlations = np.array([
            np.correlate(a[ids], b[ids], mode="full")
            for a, b in zip(orders_a, orders_b, strict=True)
        ])
        values += kernels @ correlations.mean(axis=0)
    return {str(hours): float(value) / orders_a.shape[1]
            for hours, value in zip(IMPACT_HALFLIVES_HOURS, values, strict=True)}


def weighted_risk(test, weights, variance, positions, target_weight):
    values = []
    for rows in asset_rows(test).values():
        ids = np.intersect1d(rows, positions)
        weight = weights[:, ids]
        relative_scale = target_weight / weight.mean(axis=1)
        values.append(np.mean((weight**2 * variance[ids]).mean(axis=1) * relative_scale**2))
    return float(np.mean(values))


def overlap_results(validation, test, incoming, periods, decision_paths, drifted_weight, target_weight):
    shock = visible_volatility_shock(validation, test)
    fast, variance = decision_paths["1.0"]
    slow, _ = decision_paths["0.25"]

    def orders(paths):
        target, previous = paths
        return target - drifted_weight(previous, incoming)

    base_model = "Ridge 224 source days"
    network = "MLP 224 source days"
    delayed = delay_targets(test, fast[base_model][1])
    comparisons = {
        "ewma_and_ridge": (fast["EWMA"], fast[base_model]),
        "ewma_and_delayed_ridge": (fast["EWMA"], delayed),
        "ewma_and_slow_ridge": (fast["EWMA"], slow[base_model]),
        "ridge_and_mlp": (fast[base_model], fast[network]),
        "ewma_and_constant_60": (fast["EWMA"], fast["Constant 60%"]),
    }
    output = {"material_sale_threshold": ORDER_CUTOFF, "volatility_shock_ratio": VOLATILITY_RATIO, "periods": {}}
    for period, population in periods.items():
        relevant = population[np.isfinite(delayed[1][0, population])]
        marks = test.index[relevant].to_period("W-SUN")
        blocks = [np.flatnonzero(marks == mark) for mark in marks.unique().sort_values()]
        labels = test["asset"].to_numpy()[relevant]
        by_asset = [np.flatnonzero(labels == asset) for asset in np.unique(labels)]
        for ids in by_asset:
            if not np.all(np.diff(test.index[relevant[ids]]) == np.timedelta64(4, "h")):
                raise ValueError("Impact comparison needs an uninterrupted four-hour grid in each asset")
        rng = np.random.default_rng(311)
        resamples = np.vstack((np.arange(len(blocks)), rng.integers(len(blocks), size=(2000, len(blocks)))))
        phase = {"asset_marks": len(relevant), "shock_marks": int(shock[relevant].sum())}
        for name, (one, other) in comparisons.items():
            x, y = np.broadcast_arrays(orders(one)[:, relevant], orders(other)[:, relevant])
            summary = simultaneous_sales(x, y, shock[relevant], blocks, resamples)
            summary.update(overlap_on_coarser_clocks(x, y, test.index[relevant], labels))
            assert summary["overlap_fraction"] <= summary["overlap_fraction_12h_bin"] + 1e-12
            assert summary["overlap_fraction_12h_bin"] <= summary["overlap_fraction_24h_bin"] + 1e-12
            summary["second_rule_risk_equal_exposure"] = weighted_risk(test, other[0], variance, relevant, target_weight)
            summary["signed_order_corr_mean_across_assets"] = float(np.mean([
                np.corrcoef(a[ids], b[ids])[0, 1]
                for a, b in zip(x, y, strict=True)
                for ids in by_asset
            ]))
            summary["linear_impact_cross_terms"] = {
                "sells_only": impact_cross_terms(np.maximum(-x, 0), np.maximum(-y, 0), by_asset),
                "signed_orders": impact_cross_terms(x, y, by_asset),
            }
            phase[name] = summary
        output["periods"][period] = phase
    return output
