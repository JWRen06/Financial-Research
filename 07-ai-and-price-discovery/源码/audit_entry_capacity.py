"""Verify two interacting capacity markets under fixed-cost entry."""

import argparse
from functools import lru_cache
from itertools import product
import json
from pathlib import Path

import numpy as np


TOLERANCE = 1e-10
TECHNOLOGIES = ("shared_strategy", "specialized_strategy")


def constrained_quantity(impact, edge, available):
    """Solve the two-dimensional nonnegative quadratic program by its active set."""
    for active in ((0, 1), (0,), (1,), ()):
        if any(not available[index] for index in active):
            continue
        indices = list(active)
        quantity = np.zeros(2)
        quantity[indices] = np.linalg.solve(impact[np.ix_(indices, indices)], edge[indices])
        residual = edge - impact @ quantity
        inactive = available.copy()
        inactive[indices] = False
        if (quantity >= -TOLERANCE).all() and (residual[inactive] <= TOLERANCE).all():
            np.testing.assert_allclose(residual[indices], 0, atol=TOLERANCE)
            return np.maximum(quantity, 0)
    raise ValueError("No active set satisfies the capacity conditions")


def relaxed_entry(impact, edge, fee):
    per_firm_at_break_even = np.sqrt(fee / np.diag(impact))
    effective_edge = edge - np.sqrt(fee * np.diag(impact))
    quantity = constrained_quantity(impact, effective_edge, np.ones(2, dtype=bool))
    counts = quantity / per_firm_at_break_even
    return {"firms": counts.tolist(), "quantity": quantity.tolist(),
            "total_quantity": float(quantity.sum()), "fixed_research_outlay": float(counts @ fee)}


def integer_entry(impact, edge, fee):
    @lru_cache(maxsize=None)
    def trade(counts):
        active = np.array(counts) > 0
        n = np.array(counts)
        own_impact = np.diag(impact)
        extra = np.divide(own_impact, n, out=np.zeros(2), where=active)
        group = constrained_quantity(impact + np.diag(extra), edge, active)
        per_firm = np.divide(group, n, out=np.zeros(2), where=active)
        margin = edge - impact @ group
        np.testing.assert_allclose(per_firm[active], np.maximum(margin[active], 0) / own_impact[active],
                                   atol=TOLERANCE, rtol=0)
        return group, own_impact * per_firm**2 - fee

    # The own-technology bound follows from ignoring nonnegative cross-impact.
    maximum = np.maximum(0, np.floor(edge / np.sqrt(np.diag(impact) * fee) - 1 + TOLERANCE)).astype(int)
    result = []
    increment = np.eye(2, dtype=int)
    for first in range(maximum[0] + 1):
        for second in range(maximum[1] + 1):
            counts = (first, second)
            active = np.array(counts) > 0
            quantity, net = trade(counts)
            if (net[active] < -TOLERANCE).any():
                continue
            gains = [trade(tuple(np.array(counts) + increment[j]))[1][j] for j in range(2)]
            if max(gains) > TOLERANCE:
                continue
            switch_gains = {}
            for j in np.flatnonzero(active):
                k = 1 - j
                switched = tuple(np.array(counts) - increment[j] + increment[k])
                switch_gains[TECHNOLOGIES[j]] = float(trade(switched)[1][k] - net[j])
            result.append({
                "firms": list(counts),
                "quantity": quantity.tolist(),
                "total_quantity": float(quantity.sum()),
                "fixed_research_outlay": float(np.asarray(counts) @ fee),
                "net_profit_per_incumbent": [float(net[j]) if active[j] else None for j in range(2)],
                "marginal_entrant_net_profit": [float(value) for value in gains],
                "switch_profit_gain_by_previous_technology": switch_gains,
                "stable_if_incumbents_can_switch_technologies": max(switch_gains.values(), default=0) <= TOLERANCE,
            })
    return result


def compare_fee_paths():
    cases = {
        "equal_own_impact": (np.array([[1., .7], [.7, 1.]]), np.array([1., .63])),
        "unequal_own_impact": (np.array([[2., .8], [.8, .5]]), np.array([1., .37])),
    }
    schedule = (.16, .09, .04, .02, .01, .0036, .0009, .0001)
    paths = {}
    for label, (impact, edge) in cases.items():
        rows = []
        for fee_shared in schedule:
            fee = np.array([fee_shared, .01])
            rows.append({"shared_fixed_cost": fee_shared, "specialized_fixed_cost": float(fee[1]),
                         "relaxed": relaxed_entry(impact, edge, fee),
                         "integer": integer_entry(impact, edge, fee)})
        paths[label] = {"impact": impact.tolist(), "edge": edge.tolist(),
                        "interior_total_quantity_sensitivity_to_shared_effective_edge":
                            float((impact[1, 1] - impact[0, 1]) / np.linalg.det(impact)),
                        "fees": rows}
    return paths


def changing_edge():
    return {str(power): [
        {"fixed_cost": fee, "gross_edge": 2.4 * fee**power,
         "relaxed_firms": max(0., 2.4 * fee**(power - .5) - 1),
         "relaxed_total_quantity": max(0., 2.4 * fee**power - np.sqrt(fee))}
        for fee in (1e-2, 1e-4, 1e-6, 1e-8)]
        for power in (.25, .5, .75)}


def sensitivity_grid():
    """Count parameter perturbations preserving each directional comparison."""
    low_fee, high_fee = np.array([.0036, .01]), np.array([.09, .01])
    records = []
    for shift_shared, shift_specialized, shift_cross in product((.95, 1., 1.05), repeat=3):
        edge = np.array([shift_shared, .37 * shift_specialized])
        cross = .8 * shift_cross
        impact = np.array([[2., cross], [cross, .5]])
        before = integer_entry(impact, edge, high_fee)
        after = integer_entry(impact, edge, low_fee)
        switches = [(i, j) for i, j in product(before, after)
                    if i["stable_if_incumbents_can_switch_technologies"]
                    and j["stable_if_incumbents_can_switch_technologies"]]
        records.append({
            "edge": edge.tolist(), "cross_impact": float(cross),
            "before": [r["firms"] for r in before], "after": [r["firms"] for r in after],
            "tested_switch_stable_pairs": len(switches),
            "all_pairs_more_firms": bool(switches) and all(sum(right["firms"]) > sum(left["firms"])
                                                       for left, right in switches),
            "all_pairs_less_quantity": bool(switches) and all(right["total_quantity"] < left["total_quantity"]
                                                           for left, right in switches),
            "all_pairs_less_research_outlay": bool(switches) and all(
                right["fixed_research_outlay"] < left["fixed_research_outlay"] for left, right in switches),
        })
    return {"cases": records, "cases_with_switch_stable_pairs": sum(r["tested_switch_stable_pairs"] > 0 for r in records),
            "cases_satisfying_all_three": sum(r["all_pairs_more_firms"] and r["all_pairs_less_quantity"]
                                            and r["all_pairs_less_research_outlay"] for r in records)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = {"technology_order": TECHNOLOGIES, "fixed_edge_fee_paths": compare_fee_paths(),
              "single_strategy_shrinking_edge": changing_edge(), "sensitivity_grid": sensitivity_grid()}
    args.output.write_text(json.dumps(result, ensure_ascii=False, allow_nan=False, indent=2) + "\n",
                           encoding="utf-8")
