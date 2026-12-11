"""Check fixed-volume timing games on finite and refined execution grids."""

from itertools import combinations
import json
import math

import numpy as np

from audit_execution_timing_game import first_date_share


def impact_matrices(count, end_to_end_decay):
    times = np.linspace(0.0, 1.0, count)
    kernel = np.exp(-end_to_end_decay * np.abs(times[:, None] - times[None, :]))
    causal = np.tril(kernel, -1) + np.eye(count) / 2
    return kernel, causal


def variational_gap(matrix, allocation):
    gradient = matrix @ allocation
    return float(allocation @ gradient - gradient.min())


def small_grid_equilibrium(matrix):
    """Enumerate supports and certify the marginal-cost inequalities."""
    count = len(matrix)
    for size in range(1, count + 1):
        for active in combinations(range(count), size):
            indices = np.array(active)
            constrained = np.block([[matrix[np.ix_(indices, indices)], -np.ones((size, 1))],
                                    [np.ones((1, size)), np.zeros((1, 1))]])
            solution = np.linalg.solve(constrained, np.r_[np.zeros(size), 1])
            weight, threshold = solution[:-1], solution[-1]
            if weight.min() < -1e-11:
                continue
            allocation = np.zeros(count)
            allocation[indices] = weight
            gradient = matrix @ allocation
            if gradient.min() >= threshold - 1e-11:
                return allocation
    raise RuntimeError("No equilibrium support passed the marginal-cost check")


def infinite_trader_allocation(count, end_to_end_decay):
    """Use the causal marginal-cost recursion, with its cutoff normalized to 1/2."""
    remaining = math.exp(-end_to_end_decay / (count - 1))
    trades = np.zeros(count)
    inherited = 0.0
    for time in range(count):
        trades[time] = max(1 - 2 * inherited, 0.0)
        inherited = remaining * (inherited + trades[time])
    return trades / trades.sum()


def efficient_allocation(count, end_to_end_decay):
    remaining = math.exp(-end_to_end_decay / (count - 1))
    weights = np.full(count, 1 - remaining)
    weights[[0, -1]] = 1
    return weights / weights.sum()


def normalized_common_cost(kernel, allocation):
    return float(allocation @ kernel @ allocation / 2)


def run():
    finite_cases = 0
    largest_gap = 0.0
    examples = []
    for end_to_end_decay in (.15, -math.log(.55), math.log(2), 1.0, 1.6, 4):
        for count in (2, 4, 8):
            kernel, causal = impact_matrices(count, end_to_end_decay)
            baseline = efficient_allocation(count, end_to_end_decay)
            np.testing.assert_allclose(kernel @ baseline, np.full(count, baseline @ kernel @ baseline), atol=1e-12)
            efficient_cost = normalized_common_cost(kernel, baseline)
            for n in (1, 2, 4, 8, 16, 128):
                for temporary in (0.0, .1, .7):
                    matrix = (kernel + temporary * np.eye(count) + (n - 1) * causal) / n
                    allocation = small_grid_equilibrium(matrix)
                    gap = variational_gap(matrix, allocation)
                    largest_gap = max(largest_gap, abs(gap))
                    finite_cases += 1
                    np.testing.assert_allclose(gap, 0, atol=3e-11)
                    if count == 2:
                        expected = first_date_share(n, math.exp(-end_to_end_decay), temporary)
                        np.testing.assert_allclose(allocation[0], expected, atol=3e-11)
                    if not math.isclose(math.exp(-end_to_end_decay), (n + 1 + 2 * temporary) / (2 * n),
                                        abs_tol=1e-11):
                        assert (allocation[0] > 1 - 1e-10) == (
                            math.exp(-end_to_end_decay) > (n + 1 + 2 * temporary) / (2 * n))
                    if end_to_end_decay == -math.log(.55) and temporary == .1 and n in (2, 8, 16):
                        cost = normalized_common_cost(kernel, allocation)
                        examples.append({"dates": count, "traders": n, "first_date_share": float(allocation[0]),
                                         "extra_common_cost_pct": 100 * (cost / efficient_cost - 1)})
            numerical_limit = small_grid_equilibrium(causal)
            np.testing.assert_allclose(infinite_trader_allocation(count, end_to_end_decay), numerical_limit, atol=3e-11)

    limit_checks = []
    for theta in (.25, math.log(2), 1.0, 2.0, 4.0):
        analytic_first = 2 / (2 + max(theta - math.log(2), 0))
        analytic_excess = 100 * ((2 + theta) / (2 + max(theta - math.log(2), 0)) - 1)
        for count in (33, 129, 1025):
            kernel, causal = impact_matrices(count, theta)
            allocation = infinite_trader_allocation(count, theta)
            cooperative = efficient_allocation(count, theta)
            np.testing.assert_allclose(variational_gap(causal, allocation), 0, atol=3e-11)
            cost = normalized_common_cost(kernel, allocation)
            efficient_cost = normalized_common_cost(kernel, cooperative)
            np.testing.assert_allclose(cost, allocation[0] / 2, atol=3e-11)
            np.testing.assert_allclose(kernel @ cooperative, np.full(count, 2 * efficient_cost), atol=1e-11)
            if count == 1025:
                assert abs(allocation[0] - analytic_first) < .001
                assert abs(100 * (cost / efficient_cost - 1) - analytic_excess) < .06
                limit_checks.append({"decay_over_horizon": theta, "analytic_first_date_share": analytic_first,
                                     "refined_grid_first_date_share": float(allocation[0]),
                                     "analytic_extra_common_cost_pct": analytic_excess,
                                     "refined_grid_extra_common_cost_pct": 100 * (cost / efficient_cost - 1)})
    return {"finite_cases": finite_cases, "largest_marginal_cost_gap": largest_gap,
            "finite_examples_at_end_to_end_retention_55_pct": examples, "iterated_limit_checks": limit_checks}


if __name__ == "__main__":
    print(json.dumps(run(), indent=2, allow_nan=False))
