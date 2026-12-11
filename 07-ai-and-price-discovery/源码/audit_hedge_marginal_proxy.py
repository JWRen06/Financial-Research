"""Measure the marginal value of adding DBMF to a KMLM hedge."""

import argparse
import itertools
import json
from pathlib import Path

import numpy as np

from audit_etf_hedge_replay import ARCHIVE, CLOSE_ARCHIVE, TEST_START_TRADE, market_returns, pnl_with_turnover
from audit_hedge_product_holdout import HOLDOUT, holdout_returns
from audit_hedge_stress import FIXED_BAND, VOL_ARCHIVE, conditional_variance_intervals, volatility_closes


def quadratic_cell(matrix, linear, lower, upper, budget):
    """Candidates for a quadratic on a box intersected with h.sum() <= budget."""
    if lower.sum() > budget + 1e-12:
        return []
    candidates = []
    point = np.linalg.solve(matrix, linear)
    if np.all(point >= lower) and np.all(point <= upper) and point.sum() <= budget:
        candidates.append(point)
    for i, j in ((0, 1), (1, 0)):
        for fixed in (lower[i], upper[i]):
            limit = min(upper[j], budget - fixed)
            if limit >= lower[j] - 1e-12:
                point = np.empty(2)
                point[i] = fixed
                point[j] = np.clip((linear[j] - matrix[j, i] * fixed) / matrix[j, j], lower[j], max(lower[j], limit))
                candidates.append(point)
    line = np.array([1.0, -1.0])
    anchor = np.array([0.0, budget])
    left = max(lower[0], budget - upper[1])
    right = min(upper[0], budget - lower[1])
    if left <= right:
        coordinate = np.clip((line @ (linear - matrix @ anchor)) / (line @ matrix @ line), left, right)
        candidates.append(anchor + coordinate * line)
    return candidates


def minimize(matrix, linear, previous, penalties, budget, allowed):
    upper = budget * allowed
    if allowed.sum() == 1:
        i = int(np.argmax(allowed))
        center = linear[i] / matrix[i, i]
        width = penalties[i] / (2 * matrix[i, i])
        position = np.zeros(2)
        position[i] = np.clip(np.clip(previous[i], center - width, center + width), 0, budget)
        return position
    if not penalties.any():
        candidates = quadratic_cell(matrix, linear, np.zeros(2), upper, budget)
    else:
        candidates = []
        for sign in itertools.product((-1, 1), repeat=2):
            positive = np.asarray(sign) > 0
            low = np.where(positive, previous, 0)
            high = np.where(positive, upper, previous)
            adjusted = linear - 0.5 * penalties * sign
            candidates.extend(quadratic_cell(matrix, adjusted, low, high, budget))
    return min(candidates, key=lambda x: x @ matrix @ x - 2 * linear @ x + penalties @ np.abs(x - previous))


def split_fixed_total(matrix, linear, previous, penalties, total):
    if total == 0:
        return np.zeros(2)
    origin = np.array([0.0, total])
    direction = np.array([1.0, -1.0])
    cuts = sorted({0, total, np.clip(previous[0], 0, total), np.clip(total - previous[1], 0, total)})
    curvature = direction @ matrix @ direction
    slope = direction @ (linear - matrix @ origin)
    candidates = []
    for a, b in zip(cuts[:-1], cuts[1:]):
        sign = np.sign(origin + (a + b) * 0.5 * direction - previous)
        center = (slope - 0.5 * (penalties * sign) @ direction) / curvature
        candidates.append(origin + np.clip(center, a, b) * direction)
    return min(candidates, key=lambda x: x @ matrix @ x - 2 * linear @ x + penalties @ np.abs(x - previous))


def schedule(gross, first, budget, allowed, step, use_penalty, window=63, matched_total=None):
    weights = np.empty((len(gross) - first, 2))
    previous = np.zeros(2)
    for i in range(first, len(gross), step):
        # Returns at rows i-1 and later end too late for an order at close i.
        moments = np.cov(gross[i - 1 - window:i - 1].T, ddof=1)
        matrix, linear = moments[1:, 1:], moments[1:, 0]
        assert np.linalg.det(matrix) > 0 and matrix[0, 0] > 0
        penalty = 2 * FIXED_BAND * np.diag(matrix) if use_penalty and i != first else np.zeros(2)
        if matched_total is None:
            previous = minimize(matrix, linear, previous, penalty, budget, allowed)
        else:
            previous = split_fixed_total(matrix, linear, previous, penalty, matched_total[i - first])
        weights[i - first:i - first + step] = previous
    assert np.all(weights >= -1e-12) and np.all(weights.sum(axis=1) <= budget + 1e-12)
    return weights


def book(raw, gross, positions):
    pnl = gross[:, 0] - np.sum(positions * gross[:, 1:], axis=1)
    short = np.vstack([positions[0], np.abs(positions[1:] - positions[:-1] * (1 + raw[:-1, 1:]))])
    short[-1] += positions[-1] * (1 + raw[-1, 1:])
    long = np.r_[1.0, np.abs(raw[:-1, 0])]
    long[-1] += 1 + raw[-1, 0]
    return pnl, long, short


def result(path, mask):
    gross = path["gross"][mask]
    unhedged = path["unhedged"][mask]
    dates = path["calendar_days"][mask].sum()
    turnover = path["short_turnover"][mask]
    n = int(mask.sum())
    k = max(1, (n + 9) // 10)
    annual = 365.25 / dates
    return {
        "n": n, "variance_reduction": 1 - gross.var(ddof=1) / unhedged.var(ddof=1),
        "expected_shortfall_10pct_bps": -np.sort(gross)[:k].mean() * 10_000,
        "annual_turnover_per_short_leg": (turnover.sum(axis=0) * annual).tolist(),
        "short_nominal_mean_per_leg": path["positions"][mask].mean(axis=0).tolist(),
        "net_pnl_per_long_dollar_by_fee_and_borrow": {
            f"trade_{fee}_borrow_{borrow}": (gross - (fee * path["total_turnover"][mask]
             + borrow * path["borrow_exposure_calendar"][mask] / 365.25) / 10_000).sum() * annual
            for fee, borrow in ((0, 0), (5, 100), (15, 100), (15, 300))
        },
    }


def regression_value(returns):
    y, dbmf, kmlm = (returns - returns.mean(axis=0)).T
    y_one = y - (y @ kmlm) / (kmlm @ kmlm) * kmlm
    z = dbmf - (dbmf @ kmlm) / (kmlm @ kmlm) * kmlm
    full_fit = np.linalg.lstsq(np.column_stack([dbmf, kmlm]), y, rcond=None)[0]
    y_two = y - np.column_stack([dbmf, kmlm]) @ full_fit
    delta = ((y_one @ z)**2 / (z @ z)) / (y @ y)
    assert np.isclose(delta, (y_one @ y_one - y_two @ y_two) / (y @ y), atol=1e-14)
    return {"extra_r_squared": delta, "standalone_kmlm_hindsight_r_squared": 1 - (y_one @ y_one) / (y @ y),
            "unconstrained_full_sample_weights": full_fit.tolist()}


def report(market, nav, holdout, volatility):
    dates, raw, gross, _, _ = market_returns(nav, market)
    kr, kg, _ = holdout_returns(holdout, dates)
    raw = np.column_stack([raw, kr])
    gross = np.column_stack([gross, kg])
    first = int(np.searchsorted(dates, TEST_START_TRADE))
    trade_end = dates[first + 1:]
    days = np.diff(dates[first:].astype("datetime64[D]")).astype(int)
    vix, ovx = volatility_closes(volatility)
    lagged = dates[first - 1:-2]
    calibration = np.flatnonzero((dates[:-1] >= "2023-01-03") & (dates[:-1] < "2023-12-29"))
    ovx_threshold = np.quantile([ovx[dates[i - 1]] for i in calibration], 0.8)
    assert np.isclose(ovx_threshold, 40.132)
    states = {"full": np.ones(len(days), dtype=bool),
              "ovx_high": np.array([ovx[d] >= ovx_threshold for d in lagged]),
              "vix_at_least_20": np.array([vix[d] >= 20 for d in lagged])}
    states.update({str(year): np.char.startswith(trade_end, str(year)) for year in (2024, 2025, 2026)})
    cases = ((1, False, "daily"), (21, False, "every_21"), (1, True, "penalized_daily"))
    allowed = {"KMLM": np.array([0, 1]), "DBMF_and_KMLM": np.array([1, 1]), "matched_total": np.array([1, 1])}
    output, intervals = {}, {}
    for budget in (1.0, 2.0):
        paths = {"unhedged": {"gross": gross[first:, 0]}}
        for step, penalty, label in cases:
            for name, permit in allowed.items():
                total = paths[f"KMLM_{label}"]["positions"].sum(axis=1) if name == "matched_total" else None
                pos = schedule(gross, first, budget, permit, step, penalty, matched_total=total)
                if total is not None:
                    assert np.allclose(pos.sum(axis=1), total, atol=1e-15)
                pnl, long, short = book(raw[first:], gross[first:], pos)
                if name == "KMLM":
                    singular = pnl_with_turnover(raw[first:, [0, 2]], gross[first:, [0, 2]], pos[:, 1])
                    assert all(np.allclose(a, b, atol=1e-15) for a, b in zip((pnl, long, short[:, 1]), singular))
                paths[f"{name}_{label}"] = {
                    "gross": pnl, "unhedged": gross[first:, 0], "calendar_days": days,
                    "positions": pos, "short_turnover": short, "total_turnover": long + short.sum(axis=1),
                    "borrow_exposure_calendar": pos.sum(axis=1) * days,
                }
        output[budget] = {case: {state: result(path, mask) for state, mask in states.items()}
                          for case, path in paths.items() if case != "unhedged"}
        comparisons = tuple((f"{name}_{label}", f"KMLM_{label}") for name in ("DBMF_and_KMLM", "matched_total")
                            for _, _, label in cases)
        intervals[budget] = conditional_variance_intervals(paths, {k: states[k] for k in ("full", "ovx_high", "vix_at_least_20")}, 20, comparisons)
    return {
        "short_leg_order": ["DBMF", "KMLM"], "n": len(days), "first": str(trade_end[0]), "last": str(trade_end[-1]),
        "same_sample_marginal_regression": {name: regression_value(gross[first:][mask]) for name, mask in states.items()},
        "cases_by_total_short_budget": output, "paired_block_20_by_total_short_budget": intervals,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--market", type=Path, default=CLOSE_ARCHIVE)
    parser.add_argument("--nav", type=Path, default=ARCHIVE)
    parser.add_argument("--holdout", type=Path, default=HOLDOUT)
    parser.add_argument("--volatility", type=Path, default=VOL_ARCHIVE)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result_json = json.dumps(report(args.market, args.nav, args.holdout, args.volatility), indent=2, allow_nan=False) + "\n"
    if args.output:
        args.output.write_text(result_json, encoding="utf-8")
    else:
        print(result_json)
