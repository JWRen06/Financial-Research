"""Check the two-deadline execution model against individual best responses."""

import numpy as np


def closed_form(depth, edge, mandatory_slots, order, active_count):
    """Rates in impact units, so traded shares are rate times depth."""
    mandatory_depth = depth[mandatory_slots]
    mandatory_edge = edge[mandatory_slots]
    low = 0.0
    high = 2 * order / mandatory_depth.sum() + mandatory_edge.max()
    for _ in range(75):
        shadow = (low + high) / 2
        interior = ((active_count + 1) * shadow - active_count * mandatory_edge) / (active_count + 2)
        mandatory_rate = np.clip(interior, 0, shadow / 2)
        if mandatory_depth @ mandatory_rate < order:
            low = shadow
        else:
            high = shadow
    rigid = np.zeros_like(depth)
    rigid[mandatory_slots] = mandatory_rate
    active = np.maximum(edge - rigid, 0) / (active_count + 1)
    return rigid, active


def rigid_best_response(depth, competitors, order):
    sorted_slots = np.argsort(competitors)
    sorted_depth = depth[sorted_slots]
    sorted_impact = competitors[sorted_slots]
    candidates = (2 * order + np.cumsum(sorted_depth * sorted_impact)) / np.cumsum(sorted_depth)
    next_impact = np.r_[sorted_impact[1:], np.inf]
    threshold = candidates[np.flatnonzero(candidates <= next_impact)[0]]
    return np.maximum(threshold - competitors, 0) / 2


def iterated_best_responses(depth, edge, mandatory_slots, order, active_count):
    rigid = np.zeros_like(depth)
    active = np.zeros((active_count, len(depth)))
    for _ in range(4000):
        old_rigid, old_active = rigid.copy(), active.copy()
        rigid[mandatory_slots] = rigid_best_response(
            depth[mandatory_slots], active[:, mandatory_slots].sum(axis=0), order
        )
        for trader in range(active_count):
            other_impact = active.sum(axis=0) - active[trader]
            active[trader] = np.maximum(edge - rigid - other_impact, 0) / 2
        if max(np.max(np.abs(rigid - old_rigid)), np.max(np.abs(active - old_active))) < 1e-11:
            return rigid, active
    raise RuntimeError("Individual best responses did not converge")


def verify_case(depth, edge, slots, order, active_count):
    rigid, active = closed_form(depth, edge, slots, order, active_count)
    numeric_rigid, numeric_active = iterated_best_responses(depth, edge, slots, order, active_count)
    np.testing.assert_allclose(rigid, numeric_rigid, atol=2e-9, rtol=1e-9)
    np.testing.assert_allclose(np.tile(active, (active_count, 1)), numeric_active, atol=2e-9, rtol=1e-9)
    np.testing.assert_allclose(depth @ rigid, order, rtol=1e-10)
    threshold_applies = order / depth[slots].sum() >= edge[slots].max()
    assert np.all(active[slots] <= 1e-12) == threshold_applies
    return rigid, active


def binary_signal_risk(standardized_gap, prior=0.5):
    nodes, weights = np.polynomial.hermite.hermgauss(80)
    states = np.array([0, 1])
    flow = standardized_gap * states[:, None] + np.sqrt(2) * nodes
    log_odds = np.log(prior / (1 - prior)) + standardized_gap * (flow - standardized_gap / 2)
    posterior = np.exp(-np.logaddexp(0, -log_odds))
    mixture_weights = np.array([1 - prior, prior])
    state_risk = (posterior * (1 - posterior)) @ weights / np.sqrt(np.pi)
    separate_risk = ((posterior - states[:, None])**2) @ weights / np.sqrt(np.pi)
    np.testing.assert_allclose(mixture_weights @ state_risk, mixture_weights @ separate_risk, atol=1e-9)
    return float(mixture_weights @ state_risk)


def audit_price_information():
    alpha = np.array([0.04, 0.12])
    depth = 40 / 1e-5
    noise_std = 20_000 * np.sqrt(40)
    priors = (0.2, 0.5, 0.8)
    risks = []
    net_flows = []
    print("rigid shares | mean net shares | state gap shares | prior variance removed (%)")
    for order in (0, 160_000, 240_000, 360_000, 480_000, 560_000):
        active = np.maximum(depth * alpha - order, 0) / 2
        gap = float(active[1] - active[0])
        risk_by_prior = np.array([binary_signal_risk(gap / noise_std, p) for p in priors])
        risk = risk_by_prior[1]
        flows = order + active.mean()
        risks.append(risk_by_prior)
        net_flows.append(flows)
        explained = max(0.0, 100 * (1 - risk / 0.25))
        print(f"{order:12d} | {flows:15.0f} | {gap:16.0f} | {explained:25.2f}")
    assert np.all(np.diff(risks, axis=0) >= -1e-12)
    assert np.all(np.diff(net_flows) > 0)
    np.testing.assert_allclose(risks[-1], [p * (1 - p) for p in priors], atol=1e-12)

    print("rigid shares | state gap with costless shorting | state gap with 0.05 USD/share cost")
    order_grid = np.array([0, 240_000, 320_000, 480_000, 720_000])
    edge = alpha[None, :] - order_grid[:, None] / depth
    unrestricted = depth * edge / 2
    with_cost = depth * np.sign(edge) * np.maximum(np.abs(edge) - 0.05, 0) / 2
    unrestricted_gap = unrestricted[:, 1] - unrestricted[:, 0]
    cost_gap = with_cost[:, 1] - with_cost[:, 0]
    np.testing.assert_allclose(unrestricted_gap, 160_000)
    np.testing.assert_allclose(cost_gap, [140_000, 20_000, 0, 60_000, 160_000], atol=1e-9)
    for order, wide, narrow in zip(order_grid, unrestricted_gap, cost_gap):
        print(f"{order:12d} | {wide:31.0f} | {narrow:33.0f}")


def main():
    alpha, impact, order = 0.12, 1e-5, 240_000
    depth = np.full(60, 1 / impact)
    edge = np.full(60, alpha)
    print("minutes | active shares before deadline | rigid cost USD | overlap cost USD | active net profit USD")
    for deadline in (40, 20, 10):
        slots = np.arange(len(depth)) < deadline
        rigid, active = verify_case(depth, edge, slots, order, active_count=1)
        print(f"{deadline:7d} | {depth[slots] @ active[slots]:29.0f} | "
              f"{depth @ (rigid * (rigid + active)):14.0f} | {2 * depth @ (rigid * active):16.0f} | "
              f"{depth @ active**2:21.0f}")

    rng = np.random.default_rng(20261202)
    for _ in range(160):
        depth = rng.uniform(0.3, 3.0, 30)
        edge = rng.uniform(0, 0.25, 30)
        slots = np.arange(30) < int(rng.integers(4, 30))
        pressure = rng.uniform(0.1, 1.5) * edge[slots].max()
        verify_case(depth, edge, slots, pressure * depth[slots].sum(), int(rng.integers(1, 9)))
    print("160 variable-depth and variable-edge cases matched individual best responses")
    audit_price_information()


if __name__ == "__main__":
    main()
