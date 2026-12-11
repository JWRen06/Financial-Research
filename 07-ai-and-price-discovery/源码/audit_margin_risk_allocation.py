"""Test conditional covariance forecasts and portfolio policies under a margin budget."""

import argparse
from itertools import combinations, product
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from audit_cme_margin_exposure import ASSETS, JULY_MARGINS, UNITS, read_verified_month


HORIZONS = (12, 48, 168)
STEP = 4
EXPENSIVE_ASSET_LIMITS = (0.0, 0.1, 0.25, 0.5, 0.75, 1.0)
RISK_SCALES = (0.75, 1.0, 1.25)


def load_month(archive, month):
    closes, sources = [], {}
    for asset in ASSETS:
        name, source, rows = read_verified_month(archive, asset, month)
        sources[name] = source
        closes.append([close for _, _, close in rows])
    return np.asarray(closes).T, sources


def moments(closes):
    returns = 100 * np.diff(np.log(closes), axis=0)
    outer = returns[:, :, None] * returns[:, None, :]
    first = ((max(HORIZONS) + STEP) // STEP) * STEP - 1
    times = np.arange(first, len(closes) - STEP, STEP)
    features = np.asarray([[outer[t - h:t].mean(axis=0) for h in HORIZONS] for t in times])
    future = np.asarray([outer[t:t + STEP].mean(axis=0) for t in times])
    return features, future


def normalized_design(features, targets):
    scale = np.trace(features[:, -1], axis1=1, axis2=2)
    design = features / scale[:, None, None, None]
    labels = targets / scale[:, None, None]
    return design.reshape(len(design), len(HORIZONS), -1).transpose(0, 2, 1), labels.reshape(len(labels), -1)


def simplex_fit(features, targets):
    design, labels = normalized_design(features, targets)
    x = design.reshape(-1, design.shape[-1])
    y = labels.ravel()
    candidates = []
    for count in range(1, len(HORIZONS) + 1):
        for active in combinations(range(len(HORIZONS)), count):
            block = x[:, active]
            last = block[:, -1]
            first_weights = np.linalg.lstsq(block[:, :-1] - last[:, None], y - last, rcond=None)[0]
            weights = np.append(first_weights, 1 - first_weights.sum())
            if np.all(weights >= -1e-12):
                on_simplex = np.maximum(weights, 0)
                coefficient = np.zeros(len(HORIZONS))
                coefficient[list(active)] = on_simplex / on_simplex.sum()
                candidates.append((np.mean((x @ coefficient - y) ** 2), coefficient))
    return min(candidates, key=lambda row: row[0])[1]


def predict(features, coefficients):
    return np.einsum("nijk,i->njk", features, coefficients)


def loss(features, targets, coefficients):
    design, labels = normalized_design(features, targets)
    return ((design @ coefficients - labels) ** 2).sum(axis=1)


def variance(weights, matrices):
    return np.einsum("ni,nij,nj->n", weights, matrices, weights)


def minimum_risk_first_share(matrices):
    curvature = matrices[:, 0, 0] + matrices[:, 1, 1] - 2 * matrices[:, 0, 1]
    if (curvature <= 0).any():
        raise ValueError("Expected positive variance of the relative hourly return")
    return np.clip((matrices[:, 1, 1] - matrices[:, 0, 1]) / curvature, 0, 1)


def weights_from_share(share):
    return np.column_stack((share, 1 - share))


def fixed_exposure_weights(matrices, expensive_limit):
    return weights_from_share(np.maximum(minimum_risk_first_share(matrices), 1 - expensive_limit))


def scale_only(matrices, margin, budget, ceiling):
    weights = weights_from_share(minimum_risk_first_share(matrices))
    exposure = np.minimum(1, np.minimum(budget / (weights @ margin), np.sqrt(ceiling / variance(weights, matrices))))
    return weights * exposure[:, None]


def joint_allocate(matrices, margin, budget, ceiling):
    """Maximize long gross exposure, min risk as the tie-break at that exposure."""
    best_share = minimum_risk_first_share(matrices)
    low = np.zeros(len(matrices))
    high = np.full(len(matrices), min(1, budget / margin[0]))

    def portfolio(exposure):
        minimum_first_share = (margin[1] - budget / np.maximum(exposure, 1e-14)) / (margin[1] - margin[0])
        share = np.clip(np.maximum(best_share, minimum_first_share), 0, 1)
        return weights_from_share(share) * exposure[:, None]

    # At each exposure, minimizing variance on the feasible share interval
    # certifies feasibility for the corresponding risk budget.
    for _ in range(52):
        midpoint = (low + high) / 2
        feasible = variance(portfolio(midpoint), matrices) <= ceiling
        low = np.where(feasible, midpoint, low)
        high = np.where(feasible, high, midpoint)
    return portfolio(low)


def decision_stats(weights, realized, ceiling=None):
    var = variance(weights, realized)
    stats = {"average_realized_variance": float(var.mean()), "realized_rms_hourly_return_pct": float(np.sqrt(var.mean())),
             "average_exposure_fraction": float(weights.sum(axis=1).mean())}
    if ceiling is not None:
        stats["realized_risk_budget_breach_fraction"] = float(np.mean(var > ceiling))
    return stats


def window_results(features, future, model_coefficients, margin, reference):
    predictions = {key: predict(features, coefficients) for key, coefficients in model_coefficients.items()}
    result = {
        "observations": len(features),
        "covariance_losses": {key: float(loss(features, future, coefficients).mean()) for key, coefficients in model_coefficients.items()},
        "fixed_exposure": {},
        "joint_risk_and_margin": {},
    }
    for expensive_limit in EXPENSIVE_ASSET_LIMITS:
        portfolios = {key: fixed_exposure_weights(matrix, expensive_limit) for key, matrix in predictions.items()}
        stats = {key: decision_stats(p, future) for key, p in portfolios.items()}
        stats["margin_budget_per_exposure"] = float(margin[0] + (margin[1] - margin[0]) * expensive_limit)
        stats["identical_mixture_and_best_single_fraction"] = float(
            np.mean(np.all(np.isclose(portfolios["mixture"], portfolios["best_single"], atol=1e-12, rtol=0), axis=1))
        )
        stats["both_only_lower_margin_asset_fraction"] = float(
            np.mean((portfolios["mixture"][:, 1] <= 1e-12) & (portfolios["best_single"][:, 1] <= 1e-12))
        )
        margin_boundary = {
            key: np.isclose(portfolio[:, 1], expensive_limit, atol=1e-12, rtol=0)
            for key, portfolio in portfolios.items()
        }
        stats["both_at_margin_limit_fraction"] = float(
            np.mean(margin_boundary["mixture"] & margin_boundary["best_single"])
        )
        for key in portfolios:
            stats[key]["margin_binds_fraction"] = float(np.mean(margin_boundary[key]))
        result["fixed_exposure"][str(expensive_limit)] = stats

    for expensive_limit, risk_scale in product((0.1, 0.25, 0.5), RISK_SCALES):
        budget = margin[0] + (margin[1] - margin[0]) * expensive_limit
        ceiling = reference * risk_scale ** 2
        policies = {}
        for key, matrix in predictions.items():
            scaled = scale_only(matrix, margin, budget, ceiling)
            joint = joint_allocate(matrix, margin, budget, ceiling)
            scaled_exposure = scaled.sum(axis=1)
            joint_exposure = joint.sum(axis=1)
            matched = joint * (scaled_exposure / joint_exposure)[:, None]
            for position in (scaled, joint, matched):
                if (position @ margin > budget + 1e-12).any() or (variance(position, matrix) > ceiling + 1e-12).any():
                    raise ValueError("Policy violated an ex-ante constraint")
            if (joint_exposure + 1e-12 < scaled_exposure).any():
                raise ValueError("Joint policy attained less exposure than a feasible comparator")
            policies[key] = {
                "scale_only": decision_stats(scaled, future, ceiling),
                "joint": decision_stats(joint, future, ceiling),
                "joint_mix_at_scale_only_exposure": decision_stats(matched, future, ceiling),
                "average_exposure_gain_pp": float(100 * (joint_exposure - scaled_exposure).mean()),
            }
        result["joint_risk_and_margin"][f"{expensive_limit},{risk_scale}"] = policies
    return result


def bootstrap_ratio(differences, baselines, block=42, trials=3000):
    """Resample paired non-overlapping seven-day blocks within each month."""
    rng = np.random.default_rng(735)
    total_change = np.zeros(trials)
    total_base = np.zeros(trials)
    for delta, base in zip(differences, baselines, strict=True):
        offsets = np.arange(0, len(delta), block)
        selections = rng.integers(len(offsets), size=(trials, len(offsets)))
        total_change += np.add.reduceat(delta, offsets)[selections].sum(axis=1)
        total_base += np.add.reduceat(base, offsets)[selections].sum(axis=1)
    return np.quantile(100 * total_change / total_base, (0.025, 0.975)).tolist()


def audit(earlier, later):
    months, source_files = {}, {}
    for file, numbers in ((earlier, (7, 9)), (later, (8, 10))):
        with ZipFile(file) as archive:
            for month in numbers:
                closes, sources = load_month(archive, month)
                source_files.update(sources)
                months[month] = moments(closes)
                if month == 7:
                    initial_prices = closes[20]  # July 1 at 21:00 UTC.

    calibration, target = months.pop(7)
    months = dict(sorted(months.items()))
    singles = np.eye(len(HORIZONS))
    best = min(singles, key=lambda candidate: loss(calibration, target, candidate).mean())
    weights = {"mixture": simplex_fit(calibration, target), "best_single": best, "48_hour": singles[1], "168_hour": singles[2]}
    initial_margins = JULY_MARGINS["2026-07-01"][0]
    margin = np.asarray([m / (UNITS[a] * p) for a, m, p in zip(ASSETS, initial_margins, initial_prices, strict=True)])
    reference_prediction = predict(calibration, best)
    reference = np.median(variance(fixed_exposure_weights(reference_prediction, 0.25), reference_prediction))
    features = np.concatenate([f for f, _ in months.values()])
    future = np.concatenate([v for _, v in months.values()])
    delta_loss, base_loss, delta_risk, base_risk = [], [], [], []
    for xs, ys in months.values():
        single_loss = loss(xs, ys, best)
        base_loss.append(single_loss)
        delta_loss.append(loss(xs, ys, weights["mixture"]) - single_loss)
        single_risk = variance(fixed_exposure_weights(predict(xs, best), 0.25), ys)
        base_risk.append(single_risk)
        delta_risk.append(variance(fixed_exposure_weights(predict(xs, weights["mixture"]), 0.25), ys) - single_risk)
    return {
        "hourly_sources": source_files,
        "calibration_month": 7,
        "calibration_windows": len(calibration),
        "calibration_losses": {str(h): float(loss(calibration, target, c).mean()) for h, c in zip(HORIZONS, singles, strict=True)},
        "horizons_hours": HORIZONS,
        "forecast_coefficients": {key: c.tolist() for key, c in weights.items()},
        "constant_margin_scenario_per_dollar": dict(zip(ASSETS, margin.tolist(), strict=True)),
        "common_reference_hourly_variance_pct_squared": float(reference),
        "by_month": {f"2026-{month:02d}": window_results(x, y, weights, margin, reference) for month, (x, y) in months.items()},
        "pooled": window_results(features, future, weights, margin, reference),
        "stress_swapped_margin_rates": {
            "allocation_column_order": list(reversed(ASSETS)),
            # Reverse asset order, not the margin vector, so the cheaper slot
            # still comes first while BTC now pays the higher margin rate.
            "result": window_results(features[..., ::-1, ::-1], future[..., ::-1, ::-1], weights, margin, reference),
        },
        "weekly_block_95pct_relative_change_intervals": {
            "mixture_vs_best_single_covariance_loss": bootstrap_ratio(delta_loss, base_loss),
            "mixture_vs_best_single_equal_exposure_risk_eth_limit_25pct": bootstrap_ratio(delta_risk, base_risk),
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--earlier-archive", type=Path, required=True)
    parser.add_argument("--later-archive", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = audit(args.earlier_archive, args.later_archive)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
