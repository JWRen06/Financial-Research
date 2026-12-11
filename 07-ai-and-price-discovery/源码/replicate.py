"""Reproduce the synthetic equilibria and manuscript tables and figure."""

import argparse
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from reportlab.pdfgen.canvas import Canvas


@dataclass(frozen=True)
class Economy:
    coverage: np.ndarray
    mass: np.ndarray
    cost_low: np.ndarray
    cost_width: np.ndarray
    private_precision: np.ndarray
    supply_sd: np.ndarray
    risk_aversion: float = 1.0

    def signal_value(self, informed, public_precision):
        k = self.private_precision
        t = (self.risk_aversion * self.supply_sd) ** 2
        denom = k * informed ** 2 + t
        j = (k * informed) ** 2 / denom
        j_m = 2 * k ** 2 * informed * t / denom ** 2
        value = np.log1p((k - j) / (public_precision + j)) / (2 * self.risk_aversion)
        return value, j, j_m

    def solve(self, public_precision, cost_relief=None, start=None):
        """Cyclic exact minimization of the convex adoption potential."""
        if cost_relief is None:
            cost_relief = np.zeros_like(self.mass)
        if start is None:
            start = np.zeros_like(self.mass)
        x = start.copy()
        for _ in range(5000):
            previous = x.copy()
            for g, maximum in enumerate(self.mass):
                membership = self.coverage[:, g]
                m_without_g = self.coverage @ x - membership * x[g]

                def slope(amount):
                    value, _, _ = self.signal_value(m_without_g + membership * amount, public_precision)
                    return (self.cost_low[g] + self.cost_width[g] * amount / maximum
                            - cost_relief[g] - membership @ value)

                if slope(0.0) >= 0.0:
                    x[g] = 0.0
                elif slope(maximum) <= 0.0:
                    x[g] = maximum
                else:
                    low, high = 0.0, maximum
                    for _ in range(45):
                        mid = 0.5 * (low + high)
                        if slope(mid) > 0.0:
                            high = mid
                        else:
                            low = mid
                    x[g] = 0.5 * (low + high)
            if np.max(np.abs(x - previous)) < 3e-13:
                break
        else:
            raise RuntimeError("Coordinate solver did not converge")

        informed = self.coverage @ x
        value, price_precision, price_precision_gradient = self.signal_value(informed, public_precision)
        willingness = self.coverage.T @ value + cost_relief
        implied_x = self.mass * np.clip((willingness - self.cost_low) / self.cost_width, 0.0, 1.0)
        residual = float(np.max(np.abs(x - implied_x)))
        if residual > 1e-10:
            raise ArithmeticError(f"Adoption residual exceeds tolerance: {residual:g}")

        rent = x * (willingness - self.cost_low) - self.cost_width * x ** 2 / (2 * self.mass)
        return {
            "x": x, "m": informed, "v": value, "j": price_precision,
            "j_m": price_precision_gradient, "mse": 1 / (public_precision + price_precision),
            "rent": rent, "residual": residual,
        }

    def derivatives(self, public_precision, outcome):
        """Local derivatives with respect to public precision and cost relief."""
        margin = (outcome["x"] > 1e-10) & (outcome["x"] < self.mass - 1e-10)
        density = np.where(margin, self.mass / self.cost_width, 0.0)
        h, k, j = public_precision, self.private_precision, outcome["j"]
        g = outcome["j_m"] / (2 * self.risk_aversion * (h + j))
        ell = (k - j) / (2 * self.risk_aversion * (h + k) * (h + j))
        incidence = self.coverage
        cross = (incidence * density) @ incidence.T
        system = np.eye(len(h)) + cross * g
        coverage_public = -np.linalg.solve(system, cross * ell)
        coverage_cost = np.linalg.solve(system, incidence * density)
        precision_public = np.eye(len(h)) + outcome["j_m"][:, None] * coverage_public
        precision_cost = outcome["j_m"][:, None] * coverage_cost
        return {
            "m_h": coverage_public, "m_b": coverage_cost,
            "mse_h": -outcome["mse"][:, None] ** 2 * precision_public,
            "mse_b": -outcome["mse"][:, None] ** 2 * precision_cost,
            "ell": ell,
        }


def scenarios():
    return {
        "chain": (
            Economy(np.array([[1., 0.], [1., 1.], [0., 1.]]), np.array([.5, .5]),
                    np.array([.05, .05]), np.array([.60, .60]),
                    np.array([1.5, 1.5, 1.5]), np.array([.70, .70, .70])),
            np.array([.75, .75, .75]), .60,
        ),
        "bundle": (
            Economy(np.ones((2, 1)), np.ones(1), np.array([.70]), np.array([.40]),
                    np.array([1., .30]), np.array([1.40, .15])),
            np.array([.50, .05]), .10,
        ),
    }


def validate(economy, h, outcome):
    delta = 1e-5
    exact = economy.derivatives(h, outcome)
    other = economy.solve(h, start=economy.mass)
    np.testing.assert_allclose(outcome["x"], other["x"], atol=1e-10, rtol=0)
    discrepancies = []
    for shock_type, width in [("h", len(h)), ("b", len(economy.mass))]:
        for i in range(width):
            shock = np.eye(width)[i] * delta
            if shock_type == "h":
                up, down = economy.solve(h + shock), economy.solve(h - shock)
            else:
                up, down = economy.solve(h, cost_relief=shock), economy.solve(h, cost_relief=-shock)
            for key in ("m", "mse"):
                numerical = (up[key] - down[key]) / (2 * delta)
                analytical = exact[f"{key}_{shock_type}"][:, i]
                discrepancies.extend(np.abs(numerical - analytical))
    error = max(discrepancies)
    if error >= 2e-7:
        raise ArithmeticError(f"Finite-difference discrepancy: {error:g}")
    return error


def audit_asset_market(economy, h, outcome):
    """Independently check conditional precision and information values in draws."""
    rng = np.random.default_rng(20261128)
    draws = 750_000
    errors = []
    ce_errors = []
    gamma = economy.risk_aversion
    for i, m in enumerate(outcome["m"]):
        k = economy.private_precision[i]
        j = outcome["j"][i]
        payoff = rng.normal(size=draws) / np.sqrt(h[i])
        signal = payoff + rng.normal(size=draws) / np.sqrt(k)
        supply = rng.normal(size=draws) * economy.supply_sd[i]
        order_signal = signal - gamma * supply / (m * k)
        price = (m * k + (1 - m) * j) * order_signal / (h[i] + m * k + (1 - m) * j)
        posterior_uninformed = j * order_signal / (h[i] + j)
        posterior_informed = k * signal / (h[i] + k)
        pos_i = (h[i] + k) * (posterior_informed - price) / gamma
        pos_u = (h[i] + j) * (posterior_uninformed - price) / gamma
        np.testing.assert_allclose(m * pos_i + (1 - m) * pos_u, supply, atol=1e-12, rtol=0)
        estimated_mse = np.mean((payoff - posterior_uninformed) ** 2)
        errors.append(abs(estimated_mse / outcome["mse"][i] - 1))
        eu_i = np.mean(np.exp(-0.5 * (posterior_informed - price) ** 2 * (h[i] + k)))
        eu_u = np.mean(np.exp(-0.5 * (posterior_uninformed - price) ** 2 * (h[i] + j)))
        estimated_ce = np.log(eu_u / eu_i) / gamma
        ce_errors.append(abs(estimated_ce - outcome["v"][i]))
    if max(errors) >= .01 or max(ce_errors) >= .002:
        raise ArithmeticError("Asset market draw audit exceeds tolerance")
    return max(errors), max(ce_errors)


def plot_chain(path, economy, start, shock):
    xs = np.linspace(0, shock, 61)
    baseline = economy.solve(start)
    values = [economy.solve(start + np.array([change, 0, 0])) for change in xs]
    variances = 100 * (np.array([row["mse"] for row in values]) / baseline["mse"] - 1)
    adoption = 100 * (np.array([row["x"] for row in values]) - baseline["x"])
    ink, muted = "#182937", "#5c6670"
    colors = ["#176799", "#b64b36", "#257563"]
    canvas = Canvas(str(path), pagesize=(492, 203), invariant=1)
    canvas.setTitle("Public information and research participation")
    canvas.setFillColor(ink)
    canvas.setFont("Helvetica", 9)
    canvas.drawCentredString(246, 12, "Increase in public precision for asset A")

    def panel(left, data, title, unit, labels, line_colors, ticks):
        bottom, top, width = 43, 148, 191

        def sy(value):
            return bottom + (top - bottom) * (value - ticks[0]) / (ticks[-1] - ticks[0])

        canvas.setFillColor(ink)
        canvas.setFont("Helvetica-Bold", 10)
        canvas.drawString(left, 188, title)
        canvas.setFont("Helvetica", 8.3)
        canvas.drawString(left, 173, unit)
        canvas.setFillColor(muted)
        for tick in ticks:
            y = sy(tick)
            canvas.setStrokeColor("#9ca6ad" if tick == 0 else "#e0e5e8")
            canvas.setLineWidth(.65)
            canvas.line(left, y, left + width, y)
            canvas.drawRightString(left - 5, y - 2.7, f"{tick:g}")
        for tick in np.linspace(0, shock, 4):
            x = left + width * tick / shock
            canvas.drawCentredString(x, bottom - 12, f"{tick:.1f}")
        patterns = ((), (5, 2), (1, 2.2))
        for i, (label, color) in enumerate(zip(labels, line_colors)):
            points = canvas.beginPath()
            points.moveTo(left, sy(data[0, i]))
            for x, y in zip(xs[1:], data[1:, i]):
                points.lineTo(left + width * x / shock, sy(y))
            canvas.setStrokeColor(color)
            canvas.setDash(patterns[i])
            canvas.setLineWidth(1.7)
            canvas.drawPath(points)
            legend_x = left + 59 * i
            canvas.line(legend_x, 160, legend_x + 9, 160)
            canvas.setFillColor(ink)
            canvas.drawString(legend_x + 12, 157, label)
        canvas.setDash()

    panel(34, variances, "A. Price informativeness", "Posterior variance change (%)",
          ("Asset A", "Asset B", "Asset C"), colors, [-35, -28, -21, -14, -7, 0, 7])
    panel(280, adoption, "B. Research participation", "Adoption change (percentage points)",
          ("A and B", "B and C"), [colors[0], colors[2]], [-5, -4, -3, -2, -1, 0, 1])
    canvas.save()


def display_row(values):
    return " & ".join(f"{value:.6f}" for value in values) + r" \\"


def menu_example():
    """Compare joint purchase and mutually exclusive research at matched coverage."""
    h_before = np.array([.75, .75])
    h_after = np.array([.90, .75])
    economy = Economy(np.ones((2, 1)), np.ones(1), np.array([0.]), np.array([.60]),
                      np.array([1.5, 1.5]), np.array([.70, .70]))
    initial_value, _, _ = economy.signal_value(np.array([.5, .5]), h_before)
    center_cost = float(np.sum(initial_value))
    joint = Economy(economy.coverage, economy.mass, np.array([center_cost - .30]),
                    economy.cost_width, economy.private_precision, economy.supply_sd)
    joint_before, joint_after = joint.solve(h_before), joint.solve(h_after)

    def specialized(h):
        low, high = 0.0, 1.0
        for _ in range(45):
            m_a = 0.5 * (low + high)
            value, j, _ = economy.signal_value(np.array([m_a, 1 - m_a]), h)
            expected_m_a = np.clip((value[0] - value[1] + .15) / .30, 0.0, 1.0)
            if m_a > expected_m_a:
                high = m_a
            else:
                low = m_a
        m_a = 0.5 * (low + high)
        value, j, _ = economy.signal_value(np.array([m_a, 1 - m_a]), h)
        assert np.min(value) > .20  # Both options dominate non-purchase for every type.
        return np.array([m_a, 1 - m_a]), 1 / (h + j)

    m_before, mse_before = specialized(h_before)
    m_after, mse_after = specialized(h_after)
    np.testing.assert_allclose(m_before, joint_before["m"], atol=1e-10, rtol=0)
    np.testing.assert_allclose(mse_before, joint_before["mse"], atol=1e-10, rtol=0)
    assert joint_after["mse"][1] > mse_before[1] > mse_after[1]
    print("menu: identical baseline", m_before, mse_before)
    print("menu: joint purchase after", joint_after["m"], joint_after["mse"])
    print("menu: specialization after", m_after, mse_after)
    return [
        "共同基准 & " + display_row([*m_before, *mse_before]),
        "共同采购 & " + display_row([*joint_after["m"], *joint_after["mse"]]),
        "二选一研究 & " + display_row([*m_after, *mse_after]),
    ]


def audit_correlated_bundle(h, k, omega, direction, m0, gamma, slope):
    dimension = len(direction)
    tech = np.outer(direction, direction)
    k_inv = np.linalg.inv(k)
    scaled_noise = gamma**2 * k_inv @ omega @ k_inv

    def private_price_precision(m):
        if m == 0:
            return np.zeros((dimension, dimension))
        return np.linalg.inv(k_inv + scaled_noise / m**2)

    def value(h0, j0):
        return (np.linalg.slogdet(h0 + k)[1] - np.linalg.slogdet(h0 + j0)[1]) / (2 * gamma)

    j = private_price_precision(m0)
    j_prime = 2 / m0**3 * j @ scaled_noise @ j
    public = np.linalg.inv(h + j)
    informed = np.linalg.inv(h + k)
    baseline_cost = value(h, j)
    dm = direction @ (informed - public) @ direction / (
        2 * gamma * slope + np.trace(public @ j_prime)
    )
    deriv = -public @ (tech + dm * j_prime) @ public
    own_bound = -(direction @ public @ direction) * (direction @ informed @ direction)
    assert direction @ deriv @ direction <= own_bound + 1e-14

    def solve(shock):
        h0 = h + shock * tech
        low, high = 0.0, 1.0
        for _ in range(65):
            mid = (low + high) / 2
            marginal_cost = baseline_cost * np.exp(slope * (mid - m0) / baseline_cost)
            if value(h0, private_price_precision(mid)) > marginal_cost:
                low = mid
            else:
                high = mid
        return np.linalg.inv(h0 + private_price_precision((low + high) / 2))

    step = 1e-5
    numerical = (solve(step) - solve(-step)) / (2 * step)
    return deriv, numerical


def correlated_examples():
    rng = np.random.default_rng(20261128)
    matrix_error, direct_error = 0.0, 0.0
    for trial in range(120):
        dimension = 2 + trial % 4
        gamma, slope = rng.uniform(0.5, 2.0, 2)
        m0 = rng.uniform(0.2, 0.8)
        factors = rng.normal(size=(3, dimension, dimension)) / np.sqrt(dimension)
        identity = np.eye(dimension)
        h, k, omega = (factor @ factor.T + 0.4 * identity for factor in factors)
        a = rng.normal(size=dimension)
        a /= np.linalg.norm(a)
        analytical, numerical = audit_correlated_bundle(h, k, omega, a, m0, gamma, slope)
        error = numerical - analytical
        matrix_error = max(matrix_error, float(np.max(np.abs(error))))
        direct_error = max(direct_error, abs(float(a @ error @ a)))
    assert matrix_error < 1e-7
    print(f"120 systems, dimensions 2–5, max matrix error {matrix_error:.3g}, max direct error {direct_error:.3g}")

    v0, k, m0, tau, gamma, slope = 0.65, 1.5, 0.5, 0.7, 1.0, 0.60
    supply_term = (gamma * tau)**2
    denominator = k * m0**2 + supply_term
    j = k**2 * m0**2 / denominator
    g = 2 * k**2 * supply_term * m0 / denominator**2
    t = (k - j) * v0
    eta = 2 * gamma * slope / (g * v0)
    polynomial = [t + (1 + eta) * t**2, 2 * t - (2 + eta) * (1 + t)**2, t * (1 + t)]
    cutoff = np.sqrt(min(np.roots(polynomial)))
    assert j * v0 * 2 < 1
    print(f"Posterior correlation cutoff {cutoff:.8f}")
    identity = np.eye(2)
    a = np.array([1.0, 0.0])
    for rho in [0.0, 0.20, 0.35, cutoff, 0.45, 0.65, 0.90]:
        public = v0 * np.array([[1.0, rho], [rho, 1.0]])
        h = np.linalg.inv(public) - j * identity
        analytical, numerical = audit_correlated_bundle(
            h, k * identity, tau**2 * identity, a, m0, gamma, slope
        )
        np.testing.assert_allclose(analytical, numerical, atol=1e-7, rtol=0)
        own, cross = np.diag(analytical)
        assert own < 0
        if rho == cutoff:
            assert abs(cross) < 1e-12
        else:
            assert (cross > 0) == (rho < cutoff)
        print(f"rho={rho:.6f}, dMSE_A={own:.8f}, dMSE_B={cross:.8f}")


def common_precision_example():
    baseline_h = np.array([0.10, 0.98])
    baseline_j = np.array([0.40, 0.02])
    k, m0, slope = 20.0, 0.50, 0.025
    supply_variance = m0**2 * (k**2 / baseline_j - k)
    baseline_cost = np.log((baseline_h + k) / (baseline_h + baseline_j)).sum() / 2

    def research_cost(m):
        return baseline_cost + slope * (m - m0)

    def price_precision(m):
        return k**2 * m**2 / (k * m**2 + supply_variance)

    def equilibrium(exposure, discount=0.0):
        h = baseline_h * exposure

        def residual(m):
            value = np.log((h + k) / (h + price_precision(m))).sum() / 2
            return value - research_cost(m) + discount

        low, high = 0.0, 1.0
        if residual(low) <= 0:
            m = low
        elif residual(high) >= 0:
            m = high
        else:
            for _ in range(65):
                mid = (low + high) / 2
                if residual(mid) > 0:
                    low = mid
                else:
                    high = mid
            m = (low + high) / 2
        return m, 1 / (h + price_precision(m))

    v = 1 / (baseline_h + baseline_j)
    w = 1 / (baseline_h + k)
    j_prime = (2 / m0) * baseline_j * (1 - baseline_j / k)
    denominator = 2 * slope + v @ j_prime
    dm = -(baseline_h @ (v - w)) / denominator
    derivative = -v**2 * (baseline_h + dm * j_prime)
    step = 1e-5
    numerical = (equilibrium(1 + step)[1] - equilibrium(1 - step)[1]) / (2 * step)
    np.testing.assert_allclose(numerical, derivative, atol=1e-7, rtol=0)
    assert derivative[0] > 0 > derivative[1] and derivative.sum() > 0
    print("Common public scaling derivatives:", dm, derivative, derivative.sum())
    for asset in range(2):
        own_dm = -baseline_h[asset] * (v[asset] - w[asset]) / denominator
        own = -v[asset]**2 * (baseline_h[asset] + own_dm * j_prime[asset])
        assert own < 0
        print(f"Raise public precision only for asset {asset}: own MSE derivative {own:.8f}")

    ratio_a, ratio_b = k / baseline_h
    target = np.expm1(2 * research_cost(0))
    exit_scale = (ratio_a + ratio_b + np.sqrt(
        (ratio_a + ratio_b)**2 + 4 * target * ratio_a * ratio_b
    )) / (2 * target)
    recovery_scale = (1 / baseline_h).sum() / v.sum()
    for exposure in (1.0, 1.01, 1.10, 1.50, 2.0, exit_scale, recovery_scale, 6.0):
        m, mse = equilibrium(exposure)
        print(f"scale={exposure:.8f}, m={m:.8f}, MSE={mse}, total={mse.sum():.8f}")
    assert equilibrium(1.10)[1].sum() > v.sum()
    assert abs(equilibrium(recovery_scale)[1].sum() - v.sum()) < 1e-12
    assert equilibrium(6.0)[1].sum() < v.sum()

    def minimum_discount(exposure):
        h = baseline_h * exposure
        if (1 / h).sum() <= v.sum():
            return 0.0, 0.0
        low, high = 0.0, m0
        for _ in range(65):
            mid = (low + high) / 2
            if (1 / (h + price_precision(mid))).sum() > v.sum():
                low = mid
            else:
                high = mid
        required = (low + high) / 2
        value = np.log((h + k) / (h + price_precision(required))).sum() / 2
        return required, max(0.0, research_cost(required) - value)

    for exposure in (1.10, 2.0, 3.0, 3.5, recovery_scale - 1e-8, recovery_scale + 1e-8):
        required, discount = minimum_discount(exposure)
        adoption, mse = equilibrium(exposure, discount)
        assert abs(adoption - required) < 1e-9 and mse.sum() <= v.sum() + 1e-10
        if discount:
            assert equilibrium(exposure, discount - 1e-6)[1].sum() > v.sum()
        print(f"scale={exposure:.8f}, minimum adoption={required:.8f}, "
              f"discount={discount:.8f}, outlay={required * discount:.8f}")
    h_recovery = baseline_h * recovery_scale
    limit = research_cost(0) - np.log((h_recovery + k) / h_recovery).sum() / 2
    root_coefficient = np.sqrt(v.sum() / (
        recovery_scale * (k**2 / supply_variance) @ (1 / h_recovery**2)
    ))
    near = 1e-7
    required, discount = minimum_discount(recovery_scale - near)
    np.testing.assert_allclose(required / np.sqrt(near), root_coefficient, rtol=1e-4)
    print(f"Discount left limit {limit:.8f}; adoption square-root coefficient {root_coefficient:.8f}")


def audit_vendor_revenue():
    gamma, tau = 1.3, 0.8
    supply_term = (gamma * tau)**2

    def common_revenue(h, m, k):
        j = k**2 * m**2 / (k * m**2 + supply_term)
        return m * np.log1p((k - j) / (h + j)) / (2 * gamma)

    def personalized_revenue(h, m, common_variance, personal_variance):
        e, r = common_variance, personal_variance
        low, high = 0.0, 1 / (e + r)
        for _ in range(70):
            x = (low + high) / 2
            if (e + r) * x + e * r * m**2 * x**3 / supply_term < 1:
                low = x
            else:
                high = x
        x = (low + high) / 2
        price_noise = supply_term / (m * x)**2
        public_j = 1 / (e + price_noise)
        informed_j = 1 / (e + r * price_noise / (r + price_noise))
        return m * np.log1p((informed_j - public_j) / (h + public_j)) / (2 * gamma)

    def ratio_increment(t):
        return 1 / (t * (t + 2))

    low, high = 1e-12, np.sqrt(2)
    for _ in range(70):
        t = (low + high) / 2
        if np.log1p(ratio_increment(t)) > 2 / ((t + 1) * (t + 2)):
            low = t
        else:
            high = t
    cutoff = (low + high) / 2
    common_coefficient = cutoff * np.log1p(ratio_increment(cutoff)) / 2
    print(f"Common copies cutoff {cutoff:.8f}; revenue coefficient {common_coefficient:.8f} times tau")

    rng = np.random.default_rng(20261201)
    largest_common_ratio = 0.0
    largest_personalized_ratio = 0.0
    for _ in range(2048):
        h, scale_k, e, r = np.exp(rng.uniform(-5, 5, size=4))
        m = np.exp(rng.uniform(-8, 0))
        t_max = np.sqrt(h) / (gamma * tau)
        t = min(cutoff, t_max)
        common_bound = tau * t * np.log1p(ratio_increment(t)) / (2 * np.sqrt(h))
        personalized_bound = np.log1p(1 / (2 * t_max)) / (2 * gamma)
        gross_common = common_revenue(h, m, h * scale_k)
        gross_personalized = personalized_revenue(h, m, e / h, r / h)
        largest_common_ratio = max(largest_common_ratio, gross_common / common_bound)
        largest_personalized_ratio = max(largest_personalized_ratio, gross_personalized / personalized_bound)
        assert gross_common <= common_bound * (1 + 1e-12)
        assert gross_personalized <= personalized_bound * (1 + 1e-12)
    print(f"2048 random designs, maximum ratios to caps: {largest_common_ratio:.7f}, {largest_personalized_ratio:.7f}")

    for h in (0.02, 1.0, 10.0, 100.0, 10000.0):
        t_max = np.sqrt(h) / (gamma * tau)
        t = min(cutoff, t_max)
        common_m, common_k = t / t_max, h / t
        expected_common = tau * t * np.log1p(ratio_increment(t)) / (2 * np.sqrt(h))
        expected_personalized = np.log1p(1 / (2 * t_max)) / (2 * gamma)
        common = common_revenue(h, common_m, common_k)
        personalized = personalized_revenue(h, 1, 0.0, 1 / (gamma * tau * np.sqrt(h)))
        np.testing.assert_allclose([common, personalized], [expected_common, expected_personalized], rtol=1e-10)
        print(f"h={h:g}, common adoption={common_m:.6f}, common k/h={common_k / h:.6f}, "
              f"scaled common={common * np.sqrt(h) / tau:.6f}, "
              f"scaled personalized={personalized * np.sqrt(h) / tau:.6f}")


def audit_trading_profit_bounds():
    rng = np.random.default_rng(20261201)
    values = np.arange(-2, 3, dtype=float)
    maximum_discrete_ratio = 0.0
    for _ in range(1000):
        mass_v = rng.dirichlet(np.ones(len(values)))
        mass_u = rng.dirichlet(np.ones(len(values)))
        joint = np.outer(mass_v, mass_u)
        order = rng.integers(-4, 5, size=(len(values), 1))
        flow = (order + values).astype(int) + 6
        weights = np.bincount(flow.ravel(), weights=joint.ravel(), minlength=13)
        value_weights = np.bincount(flow.ravel(), weights=(joint * values[:, None]).ravel(), minlength=13)
        price_by_flow = np.divide(value_weights, weights, out=np.zeros(13), where=weights > 0)
        price = price_by_flow[flow]
        sigma_v_squared = mass_v @ (values - mass_v @ values)**2
        sigma_u_squared = mass_u @ (values - mass_u @ values)**2
        price_variance = np.sum(joint * (price - mass_v @ values)**2)
        expected_profit = np.sum(joint * (values[:, None] - price) * order)
        covariance = np.sum(joint * (price - mass_v @ values) * (values - mass_u @ values))
        cap = np.sqrt(max(0, sigma_u_squared * price_variance * (1 - price_variance / sigma_v_squared)))
        np.testing.assert_allclose(expected_profit, covariance, atol=1e-12, rtol=0)
        assert abs(expected_profit) <= cap + 1e-12
        if cap > 1e-10:
            maximum_discrete_ratio = max(maximum_discrete_ratio, abs(expected_profit) / cap)
    print(f"1000 non-Gaussian discrete systems; peak ratio to information-conditional cap {maximum_discrete_ratio:.7f}")

    for dimension in range(2, 7):
        for _ in range(20):
            identity = np.eye(dimension)
            matrices = rng.normal(size=(2, dimension, dimension))
            pay, noise = (matrix @ matrix.T + 0.25 * identity for matrix in matrices)
            pay_eval, pay_vec = np.linalg.eigh(pay)
            noise_eval, noise_vec = np.linalg.eigh(noise)
            pay_sqrt = (pay_vec * np.sqrt(pay_eval)) @ pay_vec.T
            noise_sqrt = (noise_vec * np.sqrt(noise_eval)) @ noise_vec.T
            left, singular, right_t = np.linalg.svd(noise_sqrt @ pay_sqrt)
            order_loading = noise_sqrt @ left @ right_t @ np.linalg.inv(pay_sqrt)
            price_loading = pay @ order_loading.T @ np.linalg.inv(order_loading @ pay @ order_loading.T + noise)
            np.testing.assert_allclose(
                [np.trace(price_loading @ noise), np.trace(price_loading @ order_loading @ pay)],
                [singular.sum() / 2, np.trace(pay) / 2], atol=1e-9, rtol=0
            )
    print("100 Gaussian covariance pairs, dimensions 2–6: bound and posterior variance checks passed")

    n_simulations = 250000
    payoff = rng.normal(size=n_simulations)
    for rounds in (1, 2, 5, 20, 100, 400):
        tau = 1 / np.sqrt(rounds)
        future_cap = 0.0
        sqrt_fractions = []
        for _ in range(rounds):
            root = 2 * tau / (future_cap + np.sqrt(future_cap**2 + 8 * tau**2))
            sqrt_fractions.append(root)
            future_cap = np.sqrt(1 - root**2) * (tau * root + future_cap)
        print(f"{rounds:3d} rounds, total noise variance 1, normalized profit cap {future_cap:.8f}")
        if rounds > 20:
            continue
        sigma, price = 1.0, np.zeros(n_simulations)
        gains = np.zeros(n_simulations)
        for root in reversed(sqrt_fractions):
            beta = tau * root / (sigma * np.sqrt(1 - root**2))
            order = beta * (payoff - price)
            flow = order + rng.normal(scale=tau, size=n_simulations)
            price += (sigma**2 * beta / (tau**2 + beta**2 * sigma**2)) * flow
            gains += order * (payoff - price)
            sigma *= np.sqrt(1 - root**2)
        standard_error = gains.std(ddof=1) / np.sqrt(n_simulations)
        assert abs(gains.mean() - future_cap) < 5 * standard_error
        print(f"  simulation {gains.mean():.8f}, standard error {standard_error:.8f}")

    tau = 1 / np.sqrt(2)
    low, high = 0.0, 1 / np.sqrt(2)
    for _ in range(65):
        r = (low + high) / 2
        if 1 - 2 * r**2 - r * (1 - r**2) > 0:
            low = r
        else:
            high = r
    sequential_r = (low + high) / 2
    tomorrow_cap = tau / 2
    committed_r = 2 * tau / (tomorrow_cap + np.sqrt(tomorrow_cap**2 + 8 * tau**2))
    profits = [
        np.sqrt(1 - r**2) * (tau * r + tomorrow_cap) for r in (sequential_r, committed_r)
    ]
    assert sequential_r < committed_r and profits[0] < profits[1]
    print(f"Two-round sequential and committed optima: first-round shares "
          f"{sequential_r**2:.8f}, {committed_r**2:.8f}; profits {profits[0]:.8f}, {profits[1]:.8f}")

    def two_round_frontier(terminal_variance):
        def profit(intermediate):
            return tau * (
                np.sqrt((1 - intermediate) * intermediate)
                + np.sqrt((intermediate - terminal_variance) * terminal_variance / intermediate)
            )

        low, high = terminal_variance, 1.0
        for _ in range(80):
            first = (2 * low + high) / 3
            second = (low + 2 * high) / 3
            if profit(first) < profit(second):
                low = first
            else:
                high = second
        return profit((low + high) / 2)

    optimal_terminal_variance = (1 - committed_r**2) / 2
    assert abs(two_round_frontier(optimal_terminal_variance) - profits[1]) < 1e-12
    for terminal_variance in (0.05, 0.25, optimal_terminal_variance, 0.50, 0.75):
        bound = two_round_frontier(terminal_variance)
        assert bound <= np.sqrt(1 - terminal_variance)
        print(f"Two-round frontier: remaining variance {terminal_variance:.8f}, profit cap {bound:.8f}")


def plot_profit_frontier(path):
    grid = np.linspace(0, 1, 801)
    prior = grid[:, None]
    later = grid[None, :]
    positive_prior = np.where(prior > 0, prior, 1.0)
    step_payoff = np.sqrt(np.maximum((prior - later) * later / positive_prior, 0.0))
    step_payoff = np.where(later <= prior, step_payoff, -np.inf)
    previous = np.full(len(grid), -np.inf)
    previous[-1] = 0.0
    curves = {}
    for rounds in range(1, 21):
        previous = (previous[:, None] + step_payoff).max(axis=0)
        if rounds in (1, 2, 5, 20):
            curves[rounds] = previous / np.sqrt(rounds)

    np.testing.assert_allclose(curves[1], np.sqrt(grid * (1 - grid)), atol=1e-12, rtol=0)
    np.testing.assert_allclose(curves[2][[40, 200, 400]], [0.50364715, 0.61650411, 0.59493461], atol=2e-6, rtol=0)
    for payoff in curves.values():
        assert np.all(payoff <= np.sqrt(1 - grid) + 1e-12)

    chart = Canvas(str(path), pagesize=(500, 260), invariant=True)
    chart.setTitle("Information profits at a given terminal price error")
    x0, y0, width, height = 58, 51, 412, 177
    chart.setFont("Helvetica", 10)
    for level in np.linspace(0, 1, 5):
        y = y0 + height * level
        chart.setStrokeColorRGB(0.87, 0.89, 0.91)
        chart.setLineWidth(0.45)
        chart.line(x0, y, x0 + width, y)
        chart.setFillColorRGB(0.25, 0.29, 0.33)
        chart.drawRightString(x0 - 7, y - 3, f"{level:g}")
        x = x0 + width * level
        chart.drawCentredString(x, y0 - 15, f"{level:g}")
    chart.setStrokeColorRGB(0.25, 0.29, 0.33)
    chart.setLineWidth(0.7)
    chart.line(x0, y0, x0, y0 + height)
    chart.line(x0, y0, x0 + width, y0)
    chart.drawCentredString(x0 + width / 2, 17, "Fraction of initial variance remaining in the final price")
    chart.saveState()
    chart.translate(17, y0 + height / 2)
    chart.rotate(90)
    chart.drawCentredString(0, 0, "Expected profit upper bound")
    chart.restoreState()

    plotted = [
        ("1 round", curves[1], (0.49, 0.25, 0.56), (1.1, 2.0)),
        ("2 rounds", curves[2], (0.68, 0.28, 0.12), (4.0, 2.0)),
        ("5 rounds", curves[5], (0.20, 0.49, 0.37), (6.0, 2.0, 1.0, 2.0)),
        ("20 rounds", curves[20], (0.04, 0.28, 0.54), ()),
        ("Fine-round limit", np.sqrt(1 - grid), (0.30, 0.33, 0.36), (5.0, 3.0)),
    ]
    for i, (label, values, color, dashes) in enumerate(plotted):
        chart.setStrokeColorRGB(*color)
        chart.setLineWidth(1.45)
        chart.setDash(list(dashes))
        line = chart.beginPath()
        for j, (fraction, profit) in enumerate(zip(grid, values)):
            # Zero is the one-sided Gaussian limit, not a finite Gaussian order size.
            x, y = x0 + width * fraction, y0 + height * profit
            if j == 0:
                line.moveTo(x, y)
            else:
                line.lineTo(x, y)
        chart.drawPath(line)
        chart.setFillColorRGB(0.18, 0.23, 0.27)
        legend = [59, 127, 199, 271, 352][i]
        chart.line(legend, 244, legend + 15, 244)
        chart.drawString(legend + 19, 240.5, label)
    chart.save()


def audit_staged_disclosure():
    """Verify timing ambiguity while keeping terminal prices and outcomes fixed."""
    rng = np.random.default_rng(81671)
    sample_size = 750_000
    final = rng.standard_normal(sample_size)
    outcome = final + rng.standard_normal(sample_size)
    latent = rng.standard_normal(sample_size)
    for early_share in (0.2, 0.5, 0.8):
        first = early_share * final + np.sqrt(early_share * (1 - early_share)) * latent
        second = final - first
        np.testing.assert_allclose(first + second, final, atol=1e-15, rtol=0)
        split_covariance = np.cov(first, second, ddof=0)
        np.testing.assert_allclose(split_covariance, np.diag([early_share, 1 - early_share]), atol=0.004, rtol=0)
        net_centered = final - final.mean()
        second_centered = second - second.mean()
        residual = second_centered - (second_centered @ net_centered / (net_centered @ net_centered)) * net_centered
        manufactured_covariance = float((first - first.mean()) @ residual / sample_size)
        np.testing.assert_allclose(manufactured_covariance, -np.mean(residual**2), atol=1e-13)
        gross = np.mean(np.abs(first) + np.abs(second))
        cancellation = 1 - np.mean(np.abs(final)) / gross
        predicted_cancellation = 1 - 1 / (np.sqrt(early_share) + np.sqrt(1 - early_share))
        np.testing.assert_allclose(cancellation, predicted_cancellation, atol=0.002, rtol=0)
        print("scalar stages", {"error_reduction_share": early_share, "covariance": split_covariance.tolist(),
                                "cancellation": cancellation, "net_residual_cross": manufactured_covariance,
                                "terminal_mse": float(np.mean((outcome - final)**2))})

    sigma = np.array([[1.0, 0.4], [0.4, 0.7]])
    lower = np.linalg.cholesky(sigma)
    final = rng.standard_normal((sample_size, 2)) @ lower.T
    outcome = final + rng.standard_normal(final.shape)
    rotation = np.array([[0.8, -0.6], [0.6, 0.8]])
    q = lower @ rotation @ np.diag([0.15, 0.9]) @ rotation.T @ lower.T
    bridge = np.linalg.solve(sigma, q).T
    independent = rng.standard_normal(final.shape) @ np.linalg.cholesky(q - bridge @ q).T
    first = final @ bridge.T + independent
    second = final - first
    np.testing.assert_allclose(first + second, final, atol=2e-15, rtol=0)
    observed_split = np.cov(np.column_stack((first, second)), rowvar=False, ddof=0)
    np.testing.assert_allclose(observed_split[:2, :2], q, atol=0.004, rtol=0)
    np.testing.assert_allclose(observed_split[2:, 2:], sigma - q, atol=0.004, rtol=0)
    np.testing.assert_allclose(observed_split[:2, 2:], 0, atol=0.004, rtol=0)
    np.testing.assert_allclose(np.cov(final.T, outcome.T, ddof=0)[:2, 2:], sigma, atol=0.006, rtol=0)
    print("vector stages", {"first_covariance": observed_split[:2, :2].tolist(),
                            "last_covariance": observed_split[2:, 2:].tolist()})


def main():
    directory = Path(__file__).resolve().parent
    design = scenarios()
    lines = ["% Generated by replicate.py. Do not edit."]
    for name, (economy, h, shock) in design.items():
        h_after = h.copy()
        h_after[0] += shock
        before = economy.solve(h)
        after = economy.solve(h_after)
        diff_error = validate(economy, h, before)
        mc_mse, mc_ce = audit_asset_market(economy, h, before)
        values = [before["residual"], after["residual"], diff_error, mc_mse, mc_ce]
        print(name, dict(zip(("residual_before", "residual_after", "derivative_error", "mse_relative_error", "ce_absolute_error"), values)))
        for scenario, state in [("before", before), ("after", after)]:
            print(scenario, {key: value.tolist() for key, value in state.items() if key in ("x", "j", "mse", "rent")})

        if name == "chain":
            assert np.all(np.sign(after["mse"] - before["mse"]) == [-1, 1, -1])
            assert np.all(np.sign(after["x"] - before["x"]) == [-1, 1])
            plot_chain(directory / "chain_results.pdf", economy, h, shock)
            chain_rows = ["基准 & " + display_row([*before["x"], *before["mse"]]),
                          "提高 A 的公开精度 & " + display_row([*after["x"], *after["mse"]])]
        else:
            assert np.sum(after["mse"]) > np.sum(before["mse"])
            bundle_rows = ["基准 & " + display_row([*before["x"], *before["mse"], np.sum(before["mse"])]),
                           "提高 A 的公开精度 & " + display_row([*after["x"], *after["mse"], np.sum(after["mse"])])]
            relief_exact = float(economy.coverage[:, 0] @ (before["v"] - economy.signal_value(before["m"], h_after)[0]))
            fixed = economy.solve(h_after, np.array([relief_exact]))
            np.testing.assert_allclose(fixed["x"], before["x"], atol=1e-10, rtol=0)
            print(f"bundle cost relief for unchanged coverage: {relief_exact:.9f}")

    menu_rows = menu_example()
    lines += [r"\newcommand{\ChainRows}{", *chain_rows, "}",
              r"\newcommand{\BundleRows}{", *bundle_rows, "}",
              r"\newcommand{\MenuRows}{", *menu_rows, "}",
              rf"\newcommand{{\BundleRelief}}{{{relief_exact:.5f}}}"]
    (directory / "model_results.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    scenario_options = parser.add_mutually_exclusive_group()
    scenario_options.add_argument("--correlated", action="store_true", help="Run the correlated-asset checks")
    scenario_options.add_argument("--vendors", action="store_true", help="Check the private information vendor revenue bounds")
    scenario_options.add_argument("--trading-bound", action="store_true", help="Check aggregate informed trading profit bounds")
    scenario_options.add_argument("--frontier-figure", action="store_true", help="Rebuild the finite-round profit frontier chart")
    scenario_options.add_argument("--staged-disclosure", action="store_true", help="Check staged-disclosure timing results")
    options = parser.parse_args()
    if options.correlated:
        correlated_examples()
        common_precision_example()
    elif options.vendors:
        audit_vendor_revenue()
    elif options.trading_bound:
        audit_trading_profit_bounds()
    elif options.frontier_figure:
        plot_profit_frontier(Path(__file__).resolve().with_name("profit_frontier.pdf"))
    elif options.staged_disclosure:
        audit_staged_disclosure()
    else:
        main()
