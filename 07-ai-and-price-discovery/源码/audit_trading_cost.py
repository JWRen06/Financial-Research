"""Check net information-profit bounds with quadratic execution cost."""

import json
import math

import numpy as np


def maximize_linear_trade(signal_sd, noise_sd, cost, sequential=False):
    """Return the standardized Gaussian order size and expected net profit."""
    penalty = cost * noise_sd / signal_sd
    exponent = 1 if sequential else 2
    low, high = 0.0, 1.0
    for _ in range(75):
        size = (low + high) / 2
        derivative = (1 - size**2) / (1 + size**2)**exponent - 2 * penalty * size
        if derivative > 0:
            low = size
        else:
            high = size
    size = (low + high) / 2
    profit = signal_sd * noise_sd * size / (1 + size**2) - cost * (size * noise_sd)**2
    return size, profit


def check_discrete_markets():
    rng = np.random.default_rng(20261203)
    noise = np.arange(-5, 6)
    cost = 0.2
    errors = []
    capacity_errors = []
    for market in range(1000):
        signal = rng.permutation(np.arange(-4, 5))
        p_signal = rng.dirichlet(np.ones(len(signal)))
        p_noise = rng.dirichlet(np.ones(len(noise)))
        if market % 2:
            order = np.rint(rng.uniform(0.1, 2.25) * signal)
        else:
            order = rng.integers(-8, 9, size=len(signal))
        volume = (order[:, None] + noise).ravel()
        _, bucket = np.unique(volume, return_inverse=True)
        probabilities = (p_signal[:, None] * p_noise).ravel()
        payoff = np.repeat(signal, len(noise))
        price = np.bincount(bucket, weights=probabilities * payoff) / np.bincount(
            bucket, weights=probabilities
        )
        profit = np.sum(probabilities * (payoff - price[bucket]) * np.repeat(order, len(noise)))
        profit_net = profit - cost * (p_signal @ (order**2))
        signal_sd = math.sqrt(p_signal @ (signal - p_signal @ signal)**2)
        order_sd = math.sqrt(p_signal @ (order - p_signal @ order)**2)
        noise_sd = math.sqrt(p_noise @ (noise - p_noise @ noise)**2)
        capacity = min(order_sd / noise_sd, 1)
        capacity_max = signal_sd * noise_sd * capacity / (1 + capacity**2)
        net_max = maximize_linear_trade(signal_sd, noise_sd, cost)[1]
        capacity_errors.append(abs(profit) - capacity_max)
        errors.append(profit_net - net_max)
    return {"markets": len(errors), "maximum_net_bound_excess": max(errors),
            "maximum_capacity_bound_excess": max(capacity_errors)}


def precision_table():
    rows = []
    noise_sd, cost, private_precision = 1.0, 0.25, 1.0
    for public_precision in (1, 4, 16, 64, 256):
        complete_information_sd = 1 / math.sqrt(public_precision)
        finite_signal_sd = math.sqrt(
            private_precision / (public_precision * (public_precision + private_precision))
        )
        size, net = maximize_linear_trade(complete_information_sd, noise_sd, cost)
        equilibrium_size, equilibrium_net = maximize_linear_trade(
            complete_information_sd, noise_sd, cost, sequential=True
        )
        finite_net = maximize_linear_trade(finite_signal_sd, noise_sd, cost)[1]
        rows.append({
            "public_precision": public_precision,
            "perfect_signal_gross_limit": complete_information_sd * noise_sd / 2,
            "perfect_signal_net_limit": net,
            "perfect_signal_optimal_order_sd": size * noise_sd,
            "perfect_signal_sequential_net": equilibrium_net,
            "perfect_signal_sequential_order_sd": equilibrium_size * noise_sd,
            "finite_signal_net_limit": finite_net,
        })
    return rows


def check_splitting():
    liquidity_cost, noise_per_time = 0.3, 0.7
    partitions = [np.ones(1), np.full(20, 1 / 20), np.full(400, 1 / 400)]
    rng = np.random.default_rng(20261204)
    irregular = rng.dirichlet(np.full(100, 0.7))
    partitions.append(irregular)
    rows = []
    for duration in partitions:
        for initial_variance in (0.25, 0.01, 0.0001):
            posterior = initial_variance
            net = 0.0
            for step in duration:
                cost = liquidity_cost / step
                noise_variance = noise_per_time * step
                updated = 1 / (1 / posterior + 1 / (4 * cost**2 * noise_variance))
                net += (2 * updated - posterior) / (4 * cost)
                posterior = updated
            upper = initial_variance / (4 * liquidity_cost)
            error_limit = initial_variance**2 / (8 * liquidity_cost**3 * noise_per_time)
            rows.append({
                "rounds": len(duration),
                "initial_signal_variance": initial_variance,
                "policy_net": net,
                "bound": upper,
                "fraction_of_bound": net / upper,
                "gap": upper - net,
                "uniform_gap_limit": error_limit,
            })
    return rows


def main():
    discrete = check_discrete_markets()
    rows = precision_table()
    partitions = check_splitting()
    assert discrete["maximum_capacity_bound_excess"] <= 1e-10
    assert discrete["maximum_net_bound_excess"] <= 1e-10
    assert all(0 <= row["gap"] <= row["uniform_gap_limit"] for row in partitions)
    assert all(row["perfect_signal_sequential_net"] <= row["perfect_signal_net_limit"]
               and row["perfect_signal_optimal_order_sd"] <= row["perfect_signal_sequential_order_sd"]
               for row in rows)
    grid = np.linspace(0, 1, 10001)
    for cost in (0, 0.02, 0.1, 0.5, 1, 5, 10, 50):
        value = maximize_linear_trade(1, 1, cost)[1]
        grid_value = np.max(grid / (1 + grid**2) - cost * grid**2)
        assert 0 <= value - grid_value + 1e-14 < 1e-6
    print(json.dumps({"discrete_market_check": discrete, "one_round": rows,
                      "fixed_horizon": partitions}, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
