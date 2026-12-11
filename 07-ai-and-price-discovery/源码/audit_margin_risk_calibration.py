"""Recalibrate a realized variance budget before solving the margin allocation."""

import argparse
from hashlib import sha256
import json
from math import ceil
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from audit_margin_risk_allocation import ASSETS, joint_allocate, load_month, moments, predict, variance


NOVEMBER_START = 1793491200000
NOVEMBER_HOURS = 720
NOVEMBER_URL = (
    "https://data-api.binance.vision/api/v3/klines?symbol={asset}USDT"
    "&interval=1h&startTime=1793491200000&endTime=1796083199999&limit=1000"
)
WEEK_WINDOWS = 42
TAIL_LEVELS = (0.05, 0.10, 0.20)


def read_november(path):
    with ZipFile(path) as archive:
        rows = json.loads(archive.read("provenance.json").decode("utf-8-sig"))
        expected = {f"{asset}USDT.json": NOVEMBER_URL.format(asset=asset) for asset in ASSETS}
        if len(rows) != len(expected) or {row["name"]: row["url"] for row in rows} != expected:
            raise ValueError("Unexpected November source manifest")
        result = []
        for name in expected:
            raw = archive.read(name)
            record = next(row for row in rows if row["name"] == name)
            if sha256(raw).hexdigest() != record["sha256"]:
                raise ValueError(f"November archive hash mismatch: {name}")
            hourly = json.loads(raw)
            if len(hourly) != NOVEMBER_HOURS:
                raise ValueError(f"Wrong number of hourly observations: {name}")
            for i, row in enumerate(hourly):
                start = NOVEMBER_START + i * 3600000
                if row[0] != start or row[6] != start + 3599999:
                    raise ValueError(f"Noncontinuous November clock: {name}")
            close = np.asarray([float(row[4]) for row in hourly])
            if (close <= 0).any() or not np.isfinite(close).all():
                raise ValueError(f"Invalid close prices: {name}")
            result.append(close)
    return np.column_stack(result), rows


def long_only_upper_ratio(prediction, realized):
    """Maximum actual-to-predicted risk ratio over all nonzero long positions."""
    root = np.linalg.cholesky(prediction)
    root_transposed = root.swapaxes(1, 2)
    left_normalized = np.linalg.solve(root, realized)
    normalized = np.linalg.solve(root, left_normalized.swapaxes(1, 2)).swapaxes(1, 2)
    eigenvalue, eigenvector = np.linalg.eigh((normalized + normalized.swapaxes(1, 2)) / 2)
    top_portfolio = np.linalg.solve(root_transposed, eigenvector[:, :, -1:])[:, :, 0]
    has_long_direction = top_portfolio[:, 0] * top_portfolio[:, 1] >= 0
    endpoints = np.max(
        np.diagonal(realized, axis1=1, axis2=2) / np.diagonal(prediction, axis1=1, axis2=2), axis=1
    )
    return np.where(has_long_direction, eigenvalue[:, -1], endpoints)


def conservative_quantile(scores, alpha):
    rank = ceil((len(scores) + 1) * (1 - alpha))
    if not 1 <= rank <= len(scores):
        raise ValueError(f"Risk quantile needs more observations at alpha={alpha}")
    return float(np.partition(scores, rank - 1)[rank - 1])


def budget_multiplier(historical, future, alpha, history_size):
    if history_size is None:
        return np.full(len(future), max(1, conservative_quantile(historical, alpha)))
    combined = np.concatenate((historical, future))
    # Row i sees only completed four-hour windows, ending before its own label.
    return np.asarray([
        max(1, conservative_quantile(combined[end - history_size:end], alpha))
        for end in range(len(historical), len(combined))
    ])


def ratio(positions, prediction, realized):
    return variance(positions, realized) / variance(positions, prediction)


def summarize(positions, realized, cap, margin, budget):
    risk = variance(positions, realized) / cap
    breached = risk > 1 + 1e-12
    return {
        "mean_exposure": float(positions.sum(axis=1).mean()),
        "breaches": int(breached.sum()),
        "mean_realized_risk_as_share_of_cap": float(risk.mean()),
        "mean_excess_as_share_of_cap": float(np.maximum(risk - 1, 0).mean()),
        "max_realized_risk_as_share_of_cap": float(risk.max()),
        "margin_binding_windows": int(np.isclose(positions @ margin, budget, atol=1e-12, rtol=0).sum()),
        "breaches_by_week": [
            int(breached[start:start + WEEK_WINDOWS].sum()) for start in range(0, len(breached), WEEK_WINDOWS)
        ],
    }


def compare_rules(history, future, margin, budget, cap):
    hist_prediction, hist_realized = history
    prediction, realized = future
    hist_raw = joint_allocate(hist_prediction, margin, budget, cap)
    raw = joint_allocate(prediction, margin, budget, cap)
    hist_direction = ratio(hist_raw, hist_prediction, hist_realized)
    test_direction = ratio(raw, prediction, realized)
    hist_all = long_only_upper_ratio(hist_prediction, hist_realized)
    test_all = long_only_upper_ratio(prediction, realized)
    if (test_direction > test_all + 1e-9).any():
        raise ValueError("A chosen direction exceeded the long-only worst-case ratio")

    result = {"windows": len(prediction), "uncalibrated": summarize(raw, realized, cap, margin, budget), "calibrated": {}}
    for alpha in TAIL_LEVELS:
        proportional = np.sqrt(min(1, cap / conservative_quantile(variance(hist_raw, hist_realized), alpha)))
        cases = {"fixed_proportional_scaling": {
            **summarize(raw * proportional, realized, cap, margin, budget), "scale": proportional,
        }}
        for name, historical, test, count in (
            ("fixed_direction", hist_direction, test_direction, None),
            ("rolling_direction_14d", hist_direction, test_direction, 2 * WEEK_WINDOWS),
            ("fixed_all_directions", hist_all, test_all, None),
            ("rolling_all_directions_14d", hist_all, test_all, 2 * WEEK_WINDOWS),
            ("rolling_all_directions_7d", hist_all, test_all, WEEK_WINDOWS),
        ):
            multiplier = budget_multiplier(historical, test, alpha, count)
            positions = joint_allocate(prediction, margin, budget, cap / multiplier)
            adjusted_ratio = ratio(positions, prediction, realized)
            actual = variance(positions, realized)
            if (variance(positions, prediction) * multiplier > cap + 1e-12).any():
                raise ValueError("A calibrated allocation exceeded its prediction budget")
            if "all_directions" in name and ((actual > cap + 1e-12) & (test_all <= multiplier)).any():
                raise ValueError("The all-direction bound failed to account for a risk exceedance")
            cases[name] = {
                **summarize(positions, realized, cap, margin, budget),
                "median_variance_multiplier": float(np.median(multiplier)),
                "score_exceedances": int((test > multiplier).sum()),
                "chosen_direction_ratio_exceedances": int((adjusted_ratio > multiplier).sum()),
            }
        result["calibrated"][str(alpha)] = cases
    return result


def audit(earlier, later, november, reference):
    frozen = json.loads(reference.read_text(encoding="utf-8"))
    months = {}
    for path, months_in_file in ((earlier, (7, 9)), (later, (8, 10))):
        with ZipFile(path) as archive:
            for month in months_in_file:
                closing, sources = load_month(archive, month)
                for name, source in sources.items():
                    if source != frozen["hourly_sources"][name]:
                        raise ValueError(f"Historical input changed: {name}")
                months[month] = closing
    seen, nov_sources = read_november(november)
    coefficients = np.asarray(frozen["forecast_coefficients"]["mixture"])
    october_tail = months[10][-172:]
    features, labels = moments(np.vstack((october_tail, seen)))
    if len(features) * 4 != NOVEMBER_HOURS:
        raise ValueError("Expected decisions from November 1st 00:00 UTC through month end")
    historical = [moments(months[month]) for month in (8, 9, 10)]
    hist_features, hist_labels = (np.concatenate(parts) for parts in zip(*historical, strict=True))
    hist_pred = predict(hist_features, coefficients)
    test_pred = predict(features, coefficients)
    margin = np.asarray([frozen["constant_margin_scenario_per_dollar"][asset] for asset in ASSETS])
    budget = margin[0] + 0.25 * (margin[1] - margin[0])
    cap = frozen["common_reference_hourly_variance_pct_squared"]

    return {
        "november_sources": nov_sources,
        "july_frozen_covariance_mixture": coefficients.tolist(),
        "historical_calibration_windows": len(hist_pred),
        "unscaled_target_hourly_variance_pct_squared": cap,
        "margin_budget_per_dollar_of_max_exposure": float(budget),
        "scenarios": {
            "estimated_margin_order": compare_rules((hist_pred, hist_labels), (test_pred, labels), margin, budget, cap),
            "swapped_margin_order": compare_rules(
                (hist_pred[:, ::-1, ::-1], hist_labels[:, ::-1, ::-1]),
                (test_pred[:, ::-1, ::-1], labels[:, ::-1, ::-1]),
                margin, budget, cap,
            ),
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for argument in ("earlier-archive", "later-archive", "november-archive", "reference", "output"):
        parser.add_argument(f"--{argument}", type=Path, required=True)
    args = parser.parse_args()
    result = audit(args.earlier_archive, args.later_archive, args.november_archive, args.reference)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
