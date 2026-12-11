"""Check the two-date equilibrium with fixed aggregate order size."""

import json

import numpy as np


def first_date_share(traders, persistence, temporary_ratio):
    decay = 1 - persistence
    unconstrained = .5 + persistence * (traders - 1) / (2 * (2 * temporary_ratio + (traders + 1) * decay))
    return min(unconstrained, 1.0)


def total_cost(early, quantity, persistence, temporary_ratio):
    late = quantity - early
    early_total, late_total = early.sum(), late.sum()
    common_impact = .5 * (early_total**2 + late_total**2) + persistence * early_total * late_total
    temporary = .5 * temporary_ratio * (early @ early + late @ late)
    return common_impact, common_impact + temporary


def private_cost(early, quantity, trader, persistence, temporary_ratio):
    late = quantity - early
    own_first, own_last = early[trader], late[trader]
    current_price_cost = (own_first * early.sum() + own_last * late.sum()) / 2
    inherited_price_cost = persistence * early.sum() * own_last
    temporary_cost = temporary_ratio * (own_first**2 + own_last**2) / 2
    return current_price_cost + inherited_price_cost + temporary_cost


def best_response(early, quantity, i, persistence, temporary_ratio):
    # Recover the private quadratic from its costs, without using the
    # equilibrium's coefficient or derivative formulas.
    trial = early.copy()
    values = []
    for share in (0, .5, 1):
        trial[i] = share * quantity[i]
        values.append(private_cost(trial, quantity, i, persistence, temporary_ratio))
    at_zero, at_half, at_one = values
    quadratic = 2 * (at_one + at_zero - 2 * at_half)
    linear = at_one - at_zero - quadratic
    return float(np.clip(-linear / (2 * quadratic), 0, 1) * quantity[i])


def solve_numerically(quantity, persistence, temporary_ratio, start):
    early = start.copy()
    for _ in range(8000):
        old = early.copy()
        for i in range(len(early)):
            early[i] = best_response(early, quantity, i, persistence, temporary_ratio)
        if np.max(np.abs(old - early)) < 2e-13:
            return early
    raise RuntimeError("Best responses did not converge")


def run():
    rng = np.random.default_rng(872)
    cases = [(int(rng.integers(1, 17)), float(rng.uniform(0, .97)), float(rng.uniform(0, 1.2)))
             for _ in range(80)]
    cases.extend([(1, .75, 0), (4, 0, 0), (4, .9, 0), (4, .625, 0), (8, .998, .05)])
    maximum_error = 0.0
    for traders, persistence, temporary_ratio in cases:
        quantity = np.full(traders, 1 / traders)
        share = first_date_share(traders, persistence, temporary_ratio)
        equilibrium = share * quantity
        start = rng.uniform(0, 1, traders) * quantity
        numeric = solve_numerically(quantity, persistence, temporary_ratio, start)
        maximum_error = max(maximum_error, float(np.max(np.abs(equilibrium - numeric))))
        np.testing.assert_allclose(numeric, equilibrium, atol=5e-10, rtol=0)
        private_sum = sum(private_cost(equilibrium, quantity, i, persistence, temporary_ratio) for i in range(traders))
        common, total = total_cost(equilibrium, quantity, persistence, temporary_ratio)
        common_ref, total_ref = total_cost(quantity / 2, quantity, persistence, temporary_ratio)
        np.testing.assert_allclose(private_sum, total, atol=1e-13, rtol=0)
        np.testing.assert_allclose(common - common_ref, (1 - persistence) * (share - .5)**2, atol=1e-13, rtol=0)
        np.testing.assert_allclose(total - total_ref, (1 - persistence + temporary_ratio / traders) * (share - .5)**2,
                                   atol=1e-13, rtol=0)

    for traders in (2, 4, 8, 16, 32):
        cap = (traders + 1) / (2 * traders)
        grid = sorted(set(np.linspace(0, .9999, 3001).tolist() + [cap]))
        excess = [(1 - k) * (first_date_share(traders, k, 0) - .5)**2 for k in grid]
        peak = int(np.argmax(excess))
        np.testing.assert_allclose((grid[peak], excess[peak]), (cap, (traders - 1) / (8 * traders)), atol=1e-14, rtol=0)
    for k in (0, .25, .55, .8, .99):
        for temporary_ratio in (0, .1, 1):
            shares = [first_date_share(n, k, temporary_ratio) for n in range(1, 101)]
            if np.min(np.diff(shares)) < 0:
                raise ValueError("The equal-order Nash timing share must be nondecreasing in participation")

    heterogeneous = []
    for allocation, expected in (([.45, .55], first_date_share(2, .55, .1)),
                                 ([.10, .90], .10 + .5 / 1.1)):
        quantity = np.array(allocation)
        early = solve_numerically(quantity, .55, .1, quantity / 2)
        np.testing.assert_allclose(early.sum(), expected, atol=1e-10, rtol=0)
        heterogeneous.append({"quantity_shares": allocation, "first_date_share": float(early.sum())})

    example = []
    for n in (2, 4, 8, 16):
        early = first_date_share(n, .55, .1)
        extra = .45 * (early - .5)**2
        example.append({"traders": n, "first_date_share": early, "extra_common_cost_per_lambda_Q_squared": extra,
                        "extra_common_cost_vs_balanced_pct": 100 * extra / (1.55 / 4)})
    return {"numerical_equal_order_equilibria": len(cases), "max_first_date_quantity_error": maximum_error,
            "equal_order_example": example, "unequal_order_example": heterogeneous}


if __name__ == "__main__":
    print(json.dumps(run(), indent=2, allow_nan=False))
