"""Reproduce rare-trade profits with a minimum order size and execution fees."""

import json
import math

import numpy as np


def normal_tail(point):
    return 0.5 * math.erfc(point / math.sqrt(2))


def normal_density(point):
    return math.exp(-point**2 / 2) / math.sqrt(2 * math.pi)


def call_value(signal_sd, strike):
    standardized = strike / signal_sd
    return signal_sd * normal_density(standardized) - strike * normal_tail(standardized)


def hidden_order_profit(signal_sd, noise_sd, lot, spread, cost, nodes, weights):
    threshold = spread + cost * lot
    standardized = threshold / signal_sd
    probability = normal_tail(standardized)
    conditional_mean = signal_sd * normal_density(standardized) / probability
    total = lot + math.sqrt(2) * noise_sd * nodes
    buy_ratio = np.exp((lot * total - lot**2 / 2) / noise_sd**2)
    sell_ratio = np.exp((-lot * total - lot**2 / 2) / noise_sd**2)
    price_given_total = conditional_mean * probability * (buy_ratio - sell_ratio) / (
        1 - 2 * probability + probability * (buy_ratio + sell_ratio)
    )
    price_given_buy = float(weights @ price_given_total / math.sqrt(math.pi))
    first_step = 2 * lot * call_value(signal_sd, threshold)
    # The fixed-price oracle is a sum of incremental option payoffs. Keep
    # the first term and truncate the remaining thresholds beyond 14 SDs.
    max_lot = max(1, math.ceil((14 * signal_sd - threshold) / (2 * cost * lot)))
    oracle = 2 * lot * sum(
        call_value(signal_sd, threshold + 2 * step * cost * lot) for step in range(max_lot)
    )
    normal_approximation = (
        2 * lot * signal_sd**3 / threshold**2 * normal_density(standardized)
    )
    return {
        "signal_sd": signal_sd,
        "cutoff": threshold,
        "trade_probability": 2 * probability,
        "fixed_price_oracle_truncated": oracle,
        "threshold_policy_net": first_step - 2 * lot * probability * price_given_buy,
        "one_lot_without_price_response": first_step,
        "leading_term": normal_approximation,
        "price_increment_for_buy_orders": price_given_buy,
    }


def lattice_example():
    signal = np.arange(-2, 3, dtype=float)
    masses = np.array([0.1, 0.2, 0.4, 0.2, 0.1])
    order = np.sign(signal)
    independent_flow = np.array([-3, 0, 3])
    total = (order[:, None] + independent_flow).ravel()
    weights = np.repeat(masses / len(independent_flow), len(independent_flow))
    payoff = np.repeat(signal, len(independent_flow))
    repeated_order = np.repeat(order, len(independent_flow))
    _, index = np.unique(total, return_inverse=True)
    price = np.bincount(index, weights=weights * payoff) / np.bincount(index, weights=weights)
    return {
        "aggregate_values": len(price),
        "maximum_order_recovery_error": float(np.max(np.abs((total + 1) % 3 - 1 - repeated_order))),
        "information_profit_gross": float(weights @ ((payoff - price[index]) * repeated_order)),
    }


def main():
    nodes, weights = np.polynomial.hermite.hermgauss(96)
    check_nodes, check_weights = np.polynomial.hermite.hermgauss(160)
    rows = []
    for signal_sd in (0.25, 0.125, 0.0625, 0.03125, 0.015625):
        args = (signal_sd, 1.0, 1.0, 0.0, 0.25)
        row = hidden_order_profit(*args, nodes, weights)
        check = hidden_order_profit(*args, check_nodes, check_weights)
        assert math.isclose(row["price_increment_for_buy_orders"],
                            check["price_increment_for_buy_orders"], rel_tol=1e-10)
        assert row["threshold_policy_net"] <= row["one_lot_without_price_response"]
        assert row["one_lot_without_price_response"] <= row["fixed_price_oracle_truncated"]
        rows.append(row)
    assert abs(rows[-1]["threshold_policy_net"] / rows[-1]["leading_term"] - 1) < 0.02
    lattice = lattice_example()
    assert lattice["maximum_order_recovery_error"] == 0
    assert abs(lattice["information_profit_gross"]) < 1e-14
    print(json.dumps({"gaussian": rows, "observable_order_lattice": lattice},
                     allow_nan=False, indent=2))


if __name__ == "__main__":
    main()
