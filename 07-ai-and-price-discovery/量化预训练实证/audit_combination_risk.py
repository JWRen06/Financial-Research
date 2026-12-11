"""Compare the forecast blend with ridge under the same sizing and cost rules."""

import numpy as np

import order_overlap as overlap
import risk_decision as decision


def risk_decomposition(test, positions, baseline, candidate, variance):
    assets = test["asset"].to_numpy()[positions]
    per_asset = []
    for asset in np.unique(assets):
        select = positions[assets == asset]
        ridge = baseline[select]
        model = candidate[select]
        ridge = decision.TARGET_WEIGHT * ridge / ridge.mean()
        model = decision.TARGET_WEIGHT * model / model.mean()
        delta = model - ridge
        realized = variance[select]
        per_asset.append([np.mean(realized * ridge**2), np.mean(-2 * realized * ridge * delta),
                          np.mean(realized * delta**2), np.mean(np.abs(delta))])
    risk, direction, penalty, gap = np.mean(per_asset, axis=0)
    return {"direction_pct": float(100 * direction / risk),
            "square_penalty_pct": float(100 * penalty / risk),
            "mean_matched_exposure_gap_pp": float(100 * gap)}


def compare_policies(validation, test, forecasts, slices, variance_powers=None):
    before = decision.incoming_gross_returns(validation, test)
    shock = overlap.visible_volatility_shock(validation, test)
    output = {}
    fields = ("mean_exposure", "realized_variance_proxy", "same_exposure_variance_proxy",
              "target_weight_change_per_4h", "same_exposure_weight_change_per_4h")
    for response in decision.RESPONSIVENESS:
        weights, variance = decision.weight_paths(validation, test, forecasts, response, daily_reference=True,
                                                   variance_powers=variance_powers)
        orders = {model: w - decision.drifted_weight(prior, before) for model, (w, prior) in weights.items()}
        reports = {}
        for period, section in slices.items():
            positions = np.arange(section.start, section.stop)
            weeks = test.index[positions].to_period("W-SUN")
            week_codes = weeks.unique().sort_values().get_indexer(weeks)
            n_weeks = weeks.nunique()
            comparisons = {}
            for block_weeks in (1, 2):
                count = (n_weeks + block_weeks - 1) // block_weeks
                rng = np.random.default_rng(254)
                draws = np.vstack((np.arange(count), rng.integers(count, size=(4000, count))))
                if block_weeks == 1:
                    weekly_draws = draws
                metrics = {name: decision.block_metrics(test, w, np.abs(w - prior), variance,
                                                        positions, draws, block_weeks)
                           for name, (w, prior) in weights.items()}
                ridge = metrics["Ridge"]
                for model, values in metrics.items():
                    gain = 100 * (1 - values[2] / ridge[2])
                    entry = comparisons.setdefault(model, {**dict(zip(fields, values[:, 0].tolist(), strict=True)),
                                                          "same_exposure_risk_reduction_pct": float(gain[0])})
                    np.testing.assert_allclose(entry["same_exposure_risk_reduction_pct"], gain[0], atol=1e-12)
                    entry[f"week_block_{block_weeks}_95_pct"] = np.quantile(gain[1:], (0.025, 0.975)).tolist()
            for model, (w, prior) in weights.items():
                entry = comparisons[model]
                entry["trading_scenarios_bps"] = decision.execution_scenarios(test, w, prior, before, positions)
                split = risk_decomposition(test, positions, weights["Ridge"][0][0], w[0], variance)
                np.testing.assert_allclose(split["direction_pct"] - split["square_penalty_pct"],
                                           entry["same_exposure_risk_reduction_pct"], atol=1e-10)
                entry["risk_decomposition"] = split
            weekly_blocks = [np.flatnonzero(week_codes == week) for week in range(n_weeks)]
            common_sales = {}
            for model in (name for name in ("Network", "Blend") if name in orders):
                a, b = orders["Ridge"][:, positions], orders[model][:, positions]
                summary = overlap.simultaneous_sales(a, b, shock[positions], weekly_blocks, weekly_draws)
                clocks = overlap.overlap_on_coarser_clocks(a, b, test.index[positions],
                                                           test["asset"].to_numpy()[positions])
                common_sales[model] = {"overlap_fraction_4h": summary["overlap_fraction"],
                                       "week_block_1_95_fraction": summary["overlap_fraction_weekly_bootstrap_95"],
                                       "joint_material_sale_given_shock": summary["joint_sales_given_shock"],
                                       "joint_material_sale_given_no_shock": summary["joint_sales_given_no_shock"],
                                       **clocks}
            reports[period] = {"utc_weeks": n_weeks, "observations": len(positions),
                               "already_visible_shocks": int(shock[positions].sum()),
                               "policies": comparisons, "common_sales_with_ridge": common_sales}
        output[str(response)] = reports
    return output
