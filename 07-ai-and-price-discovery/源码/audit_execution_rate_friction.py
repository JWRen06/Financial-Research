"""Compare private and shared trading-rate costs under the same initial calibration."""

import json
import math

import numpy as np

from audit_execution_time_grid import normalized_common_cost, variational_gap


def average_impact(count, theta):
    """Integrate each kernel entry over a pair of equal-width time bins."""
    width = theta / count
    if width == 0:
        kernel = np.ones((count, count))
    else:
        index = np.arange(count)
        distance = np.abs(index[:, None] - index)
        outside = (-math.expm1(-width) / width) ** 2
        kernel = outside * np.exp(-width * np.maximum(distance - 1, 0))
        average_diagonal = 2 * (width + math.expm1(-width)) / width**2
        np.fill_diagonal(kernel, average_diagonal)
    causal = np.tril(kernel) - np.diag(np.diag(kernel)) / 2
    return kernel, causal


def certified_all_positive_solution(matrix):
    """Solve equal marginal costs and check feasibility on the simplex."""
    raw = np.linalg.solve(matrix, np.ones(len(matrix)))
    allocation = raw / raw.sum()
    if allocation.min() < -1e-10:
        raise ValueError("The equal-marginal-cost solution violates nonnegative trading")
    allocation = np.maximum(allocation, 0)
    allocation /= allocation.sum()
    np.testing.assert_allclose(variational_gap(matrix, allocation), 0, atol=2e-10)
    return allocation


def compare(kernel, causal, traders, private, shared):
    count = len(kernel)
    symmetric_rate = private / traders + shared * (1 + 1 / traders)
    total_rate = private / traders + 2 * shared
    game = kernel / traders + (1 - 1 / traders) * causal + (symmetric_rate * count) * np.eye(count)
    planner = kernel + (total_rate * count) * np.eye(count)
    equilibrium = certified_all_positive_solution(game)
    benchmark = certified_all_positive_solution(planner)
    eq_impact = normalized_common_cost(kernel, equilibrium)
    opt_impact = normalized_common_cost(kernel, benchmark)
    eq_total = eq_impact + (total_rate * count / 2) * (equilibrium @ equilibrium)
    opt_total = opt_impact + (total_rate * count / 2) * (benchmark @ benchmark)
    assert eq_total >= opt_total - 1e-10
    return equilibrium, {
        "first_tenth_share": float(equilibrium[: count // 10].sum()),
        "extra_total_cost_pct": float(100 * (eq_total / opt_total - 1)),
        "extra_total_cost_normalized": float(eq_total - opt_total),
    }


def permanent_impact(traders, private, shared):
    b = private / traders + shared * (1 + 1 / traders)
    d = private / traders + 2 * shared
    decay = (1 - 1 / traders) / b
    if decay == 0:
        return 0.1, 0
    early = math.expm1(-decay / 10) / math.expm1(-decay)
    relative_cost = d * (decay / (2 * math.tanh(decay / 2)) - 1) / (1 + d)
    return early, relative_cost


def continuous_private(traders, theta, private, cutoff):
    """Solve the positive-rate ODE and integrate its exponential basis exactly."""
    inverse_count = 1 / traders
    b = private * inverse_count
    slope = (1 - inverse_count) / b
    product = theta * (theta + (1 + inverse_count) / b)
    negative = -(slope + math.sqrt(slope**2 + 4 * product)) / 2
    positive = -product / negative
    steady = 1 / (1 + inverse_count + b * theta)
    start = np.exp(-positive)
    system = np.array([[1, start],
                       [(1 + b * (negative + theta)) * np.exp(negative),
                        1 + b * (positive + theta)]])
    early, late = np.linalg.solve(system, [-steady, 1 - (1 + b * theta) * steady])
    powers = np.array([0, negative, positive])
    offsets = np.array([0, 0, -positive])
    state = np.array([steady, early, late])
    rate = state * (powers + theta)
    assert rate.min() >= -1e-12

    def integrate(power, offset, end):
        length = abs(power * end)
        average = -math.expm1(-length) / length if length else 1
        return end * math.exp(max(offset, offset + power * end)) * average

    def volume(end):
        return sum(amplitude * integrate(power, offset, end)
                   for amplitude, power, offset in zip(rate, powers, offsets))

    mass = volume(1)
    rate /= mass
    state /= mass
    gram = np.array([[integrate(power + other_power, offset + other_offset, 1)
                      for other_power, other_offset in zip(powers, offsets)]
                     for power, offset in zip(powers, offsets)])
    return volume(cutoff), float(rate @ gram @ state), float(b * (rate @ gram @ rate) / 2)


def mixture_renewal(time, fast, slow, fast_weight):
    """Return the cumulative renewal mass, including the initial unit order."""
    shift = (1 - fast_weight) * fast + fast_weight * slow
    initial = fast_weight * fast + (1 - fast_weight) * slow
    if shift == 0:
        return 1 + initial * time
    steady = fast * slow / shift
    return 1 + steady * time + (initial - steady) * (-np.expm1(-shift * time)) / shift


def check_mixture_limits():
    retention = .55
    atom_upper = 1 / (1 - math.log(retention))
    fast_slow_pairs = ((-math.log(retention), 0), (12, .08), (60, 0))
    grid = np.linspace(0, 1, 8001)
    delta = grid[1]
    cases = []
    for fast, slow in fast_slow_pairs:
        weight = (math.exp(-slow) - retention) / (math.exp(-slow) - math.exp(-fast))
        closed = mixture_renewal(grid, fast, slow, weight)
        density = weight * fast * np.exp(-fast * grid) + (1 - weight) * slow * np.exp(-slow * grid)
        renewal = np.ones(len(grid))
        for step in range(1, len(grid)):
            past = density[step - 1:0:-1] @ renewal[1:step]
            renewal[step] = (1 + delta * (past + density[step] / 2)) / (1 - delta * density[0] / 2)
        renewal_error = float(np.max(np.abs(closed - renewal)))
        assert renewal_error < 3e-5
        atom = float(1 / closed[-1])
        assert retention - 1e-12 <= atom <= atom_upper + 1e-12
        early = float(closed[(len(grid) - 1) // 10] * atom)
        limit = np.array([early, atom - atom**2 / 2, atom**2 / 4])
        finite = []
        for count in (640, 1280):
            kernel_fast, _ = average_impact(count, fast)
            kernel_slow, _ = average_impact(count, slow)
            kernel = weight * kernel_fast + (1 - weight) * kernel_slow
            causal = np.tril(kernel) - np.diag(np.diag(kernel)) / 2
            for n in (16, 64, 128):
                b = .24 / n
                matrix = causal + causal.T / n + b * count * np.eye(count)
                allocation = certified_all_positive_solution(matrix)
                observed = np.array([allocation[:count // 10].sum(), normalized_common_cost(kernel, allocation),
                                     b * count * (allocation @ allocation) / 2])
                finite.append({"traders": n, "bins": count, "metrics": observed.tolist(),
                               "max_gap_to_limit": float(np.max(np.abs(observed - limit)))})
        assert finite[-1]["max_gap_to_limit"] < finite[-3]["max_gap_to_limit"]
        assert finite[-1]["max_gap_to_limit"] < .025
        cases.append({"fast_rate": fast, "slow_rate": slow, "fast_weight": weight,
                      "opening_atom": atom, "first_tenth": early,
                      "first_quarter": float(closed[(len(grid) - 1) // 4] * atom),
                      "common_impact": float(limit[1]), "private_rate_fee": float(limit[2]),
                      "max_renewal_error": renewal_error, "finite": finite})
    return cases


def run():
    regimes = {"private": (.24, 0), "shared": (0, .08)}
    end_decay = -math.log(.55)
    results = []
    all_cases = 0
    for theta in (0, end_decay, 2):
        for count in (80, 320, 640):
            kernel, causal = average_impact(count, theta)
            np.testing.assert_allclose(causal + causal.T, kernel, atol=1e-14)
            for n in (1, 2, 8, 16, 32):
                two_trader_solutions = []
                for mechanism, (private, shared) in regimes.items():
                    equilibrium, result = compare(kernel, causal, n, private, shared)
                    all_cases += 1
                    if n == 1:
                        np.testing.assert_allclose(result["extra_total_cost_pct"], 0, atol=2e-10)
                    if n == 2:
                        two_trader_solutions.append(equilibrium)
                    if count == 640 and theta == 0:
                        early, relative_cost = permanent_impact(n, private, shared)
                        np.testing.assert_allclose(result["first_tenth_share"], early, atol=.0003, rtol=0)
                        np.testing.assert_allclose(result["extra_total_cost_pct"], 100 * relative_cost, atol=.35, rtol=0)
                    if count == 640 and theta > 0 and mechanism == "private" and n > 1:
                        exact, _, _ = continuous_private(n, theta, private, .1)
                        np.testing.assert_allclose(result["first_tenth_share"], exact, atol=.0003, rtol=0)
                    if count == 640 and n in (2, 8, 16, 32):
                        results.append({"decay_over_horizon": theta, "traders": n, "mechanism": mechanism, **result})
                if n == 2:
                    np.testing.assert_allclose(*two_trader_solutions, atol=1e-12, rtol=0)
    limits = []
    for theta in (end_decay, 2):
        atom = 1 / (1 + theta)
        predicted = (atom * (1 + theta / 10), atom**2 * (.5 + theta), atom**2 / 4)
        for n in (32, 128, 512, 4096):
            exact = continuous_private(n, theta, regimes["private"][0], .1)
            limits.append({"decay_over_horizon": theta, "traders": n,
                           "first_tenth_share": exact[0], "common_cost": exact[1], "private_rate_cost": exact[2]})
            if n == 4096:
                np.testing.assert_allclose(exact, predicted, atol=.0005, rtol=0)
    return {"cases": all_cases, "fine_grid_bins": 640, "metrics": results,
            "continuous_private_cost_convergence": limits, "mixture_kernels": check_mixture_limits()}


if __name__ == "__main__":
    print(json.dumps(run(), indent=2, allow_nan=False))
