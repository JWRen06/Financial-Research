"""Decompose CPI price responses and replay delayed, fixed-sign exposures."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

import audit_cpi_announcement_windows as cpi
import audit_cpi_cross_asset as cross


MARKS = (0, 1, 5, 20, 30)
FEE_BPS = (0, 5, 10, 25)
OLD_CUTOFF = "2026-01-01"
INPUTS = ("CPI公告BTC分钟窗口_2021-2025.json", "CPI市场预期与分钟价_2026留出.zip",
          "Kalshi_CPI公告前预期_2022-2025.zip", cross.NEW_ARCHIVE)


def price_cube(events, data):
    """Return log marks indexed by event, slot, asset, and end minute."""
    references = cross.read_archive(events, data / cross.NEW_ARCHIVE)
    values = np.empty((len(events), len(cross.SLOTS), len(cross.ASSETS), len(MARKS)))
    for i, event in enumerate(events):
        date = event["release_date"]
        for j, slot in enumerate(cross.SLOTS):
            for k, asset in enumerate(cross.ASSETS):
                marks = (event[slot]["close_usd_by_end_minute"] if asset == "BTC"
                         else references[date, asset, slot])
                raw = [marks[str(t)] for t in MARKS]
                if any(value is None or value <= 0 or not np.isfinite(value) for value in raw):
                    raise ValueError(f"Missing or invalid candle at {date}, {slot}, {asset}")
                values[i, j, k] = np.log(raw)
    return values


def exposure_vectors(prices, history):
    """Estimate BTC hedge ratios on old prior-week windows only."""
    placebo = prices[history, 1, :, -1] - prices[history, 1, :, 0]
    design = np.column_stack((np.ones(len(placebo)), placebo[:, 0]))
    hedge = np.linalg.lstsq(design, placebo[:, 1:], rcond=None)[0][1]
    vectors = {"BTC": np.array([1., 0., 0.]), "basket": np.ones(3) / 3}
    for i, symbol in enumerate(cross.ASSETS[1:], start=1):
        weights = np.eye(3)[i]
        weights[0] = -hedge[i - 1]
        vectors[f"{symbol}_hedged_with_BTC"] = weights / np.abs(weights).sum()
    return vectors, dict(zip(cross.ASSETS[1:], hedge.tolist(), strict=True))


def interval(samples, values):
    return np.quantile(np.mean(values[samples], axis=1), [.025, .975]).tolist()


def quote_sign_range(net_price_return, bound):
    """Vary the signal sign over the public quote-implied surprise interval."""
    lower, upper = np.where(np.abs(bound) < 1e-12, 0, bound).T
    lo = -np.sign(upper) * net_price_return
    hi = -np.sign(lower) * net_price_return
    minimum, maximum = np.minimum(lo, hi), np.maximum(lo, hi)
    contains_zero = (lower <= 0) & (upper >= 0)
    minimum[contains_zero] = np.minimum(minimum[contains_zero], 0)
    maximum[contains_zero] = np.maximum(maximum[contains_zero], 0)
    return [float(minimum.mean()), float(maximum.mean())]


def simultaneous_intervals(matrix, samples):
    """Centered bootstrap band for comparing candidate post-release entries."""
    estimate = matrix.mean(axis=0)
    draws = matrix[samples].mean(axis=1)
    spread = draws.std(axis=0, ddof=1)
    if np.any(spread <= 0):
        raise ValueError("The timing contrasts need variation")
    score = np.max(np.abs((draws - estimate) / spread), axis=1)
    critical = np.quantile(score, .95)
    return np.column_stack((estimate - critical * spread, estimate + critical * spread)).tolist()


def replay(prices, surprise, weights, samples, quote_bounds, dates):
    signed_position = -np.sign(np.where(np.abs(surprise) < 1e-12, 0, surprise))
    if not np.any(signed_position):
        raise ValueError("All surprises are zero")
    np.testing.assert_allclose(np.abs(weights).sum(), 1, atol=1e-12, rtol=0)
    centered_surprise = surprise - surprise.mean()
    variance = centered_surprise @ centered_surprise
    if variance <= 0:
        raise ValueError("The surprise has no variation")
    adjustment = len(surprise) / (len(surprise) - 1)
    excluded_variance = variance - adjustment * centered_surprise**2
    identifiable = excluded_variance > 1e-15
    if not identifiable.any():
        raise ValueError("No leave-one-event-out surprise slope can be identified")
    log_paths = (prices.transpose(0, 1, 3, 2) @ weights) * 1e4
    full_slope = centered_surprise @ (log_paths[:, 0, -1] - log_paths[:, 0, 0]) / variance
    result = {}
    delayed_net_at_five = []
    for i, minute in enumerate(MARKS[:-1]):
        income = np.expm1(prices[..., -1] - prices[..., i])
        signed_without_signal = income @ weights * 1e4
        gross = signed_position[:, None] * signed_without_signal
        exit_notional = (1 + income) @ np.abs(weights)
        turnover = np.abs(signed_position[:, None]) * (1 + exit_notional)
        raw = gross[:, 0]
        placebo = gross[:, 1]
        early_slope = centered_surprise @ (log_paths[:, 0, i] - log_paths[:, 0, 0]) / variance
        remaining = log_paths[:, 0, -1] - log_paths[:, 0, i]
        cross_product = centered_surprise @ remaining
        remaining_slope = cross_product / variance
        np.testing.assert_allclose(full_slope, early_slope + remaining_slope, atol=1e-10)
        signed_log = signed_position * remaining
        abs_surprise = np.abs(surprise)
        directional = abs_surprise.mean() * signed_log.mean()
        amplitude = np.mean((abs_surprise - abs_surprise.mean()) * (signed_log - signed_log.mean()))
        unconditional_means = surprise.mean() * remaining.mean()
        np.testing.assert_allclose(directional + amplitude + unconditional_means,
                                   -centered_surprise @ remaining / len(surprise), atol=1e-9)
        pnl_net = raw[:, None] - turnover[:, 0, None] * np.array(FEE_BPS)
        if minute > 0:
            delayed_net_at_five.append(pnl_net[:, FEE_BPS.index(5)])
        omitted = (raw.sum() - raw) / (len(raw) - 1)
        excluded_cross = cross_product - adjustment * centered_surprise * (remaining - remaining.mean())
        excluded_slopes = .1 * excluded_cross[identifiable] / excluded_variance[identifiable]
        excluded_dates = dates[identifiable]
        view = {
            "log_return_response_bps_per_0p1pp": float(0.1 * remaining_slope),
            "gross_signed_price_mark_bps": float(raw.mean()),
            "gross_three_event_block_95_bps": interval(samples, raw),
            "gross_leave_one_event_out_range_bps": [float(omitted.min()), float(omitted.max())],
            "response_leave_one_event_out": {
                "range_bps_per_0p1pp": [float(excluded_slopes.min()), float(excluded_slopes.max())],
                "largest_slope_excluding_date": str(excluded_dates[excluded_slopes.argmax()]),
            },
            "prior_week_same_sign_bps": float(placebo.mean()),
            "minus_prior_week_bps": float((raw - placebo).mean()),
            "minus_prior_week_three_event_block_95_bps": interval(samples, raw - placebo),
            "break_even_one_way_fee_bps": float(raw.sum() / turnover[:, 0].sum()),
            "net_bps_by_one_way_fee": {str(fee): float(pnl_net[:, j].mean()) for j, fee in enumerate(FEE_BPS)},
            "negative_news_price_covariance_decomposition": {
                "mean_signed_log_return_bps": float(signed_log.mean()),
                "mean_abs_news_times_signed_return": float(directional),
                "news_magnitude_and_signed_return_covariance": float(amplitude),
                "mean_news_times_mean_price_change": float(unconditional_means),
            },
        }
        if quote_bounds is not None:
            view["gross_signed_price_mark_range_over_quote_signs_bps"] = quote_sign_range(
                signed_without_signal[:, 0], quote_bounds)
        result[str(minute)] = view
    simultaneous = simultaneous_intervals(np.column_stack(delayed_net_at_five), samples)
    signed_steps = np.diff(log_paths[:, 0], axis=1) * signed_position[:, None]
    return {
        "event_triggers": int(np.count_nonzero(signed_position)),
        "delay_to_minute_30": result,
        "net_at_five_bps_simultaneous_95_across_delayed_entries": dict(zip(
            (str(t) for t in MARKS[1:-1]), simultaneous, strict=True)),
        "signed_log_bps_adjacent_windows": {f"{start}_{end}": float(signed_steps[:, j].mean())
                                            for j, (start, end) in enumerate(zip(MARKS[:-1], MARKS[1:], strict=True))},
    }


def audit(data):
    events = cross.load_events(data)
    dates = np.array([row["release_date"] for row in events])
    historical = dates < OLD_CUTOFF
    prices = price_cube(events, data)
    vectors, hedge = exposure_vectors(prices, historical)
    release = np.array([row["actual_percent"] for row in events])
    forecast = np.array([row["forecast"]["1"]["percent"] for row in events])
    common = cpi.cpi_directions(release - forecast)[:, 0]
    quote_age, market_rows = next(cross.combined_market_rows(events, data))
    if quote_age != 24:
        raise ValueError("This comparison uses the 24-hour eligibility definition")
    rows = {row["release_date"]: row for row in market_rows}
    reports = {}
    for period, keep in (("through_2025", historical), ("holdout_2026", ~historical)):
        all_pos = np.flatnonzero(keep)
        quote_pos = np.array([pos for pos in all_pos if dates[pos] in rows])
        matched = [rows[dates[pos]] for pos in quote_pos]
        actual = np.array([row["actual_clipped"] for row in matched])
        bounds = actual[:, None] - np.array([row["market_bounds"] for row in matched])[:, ::-1]
        settings = (
            ("public_common_all", all_pos, common[all_pos], None),
            ("public_headline_matched", quote_pos, actual - np.array([row["public_normal"] for row in matched]), None),
            ("kalshi_headline_matched", quote_pos, bounds.mean(axis=1), bounds),
        )
        reports[period] = {}
        for label, pos, surprise, quote_bounds in settings:
            samples = cross.circular_blocks(len(pos))
            reports[period][label] = {
                "events": dates[pos].tolist(),
                "portfolios": {name: replay(prices[pos], surprise, vector, samples, quote_bounds, dates[pos])
                               for name, vector in vectors.items()},
            }
    return {
        "inputs_sha256": {name: sha256((data / name).read_bytes()).hexdigest() for name in INPUTS},
        "hedge_training": {"slot": "one_week_earlier", "window_minutes": [0, 30],
                           "events": int(historical.sum()), "raw_BTC_hedge_ratios": hedge},
        "gross_normalized_weights": {name: vector.tolist() for name, vector in vectors.items()},
        "primary_entry_minute": 1, "end_minute": 30,
        "maximum_quote_age_hours": quote_age, "one_way_fee_bps": FEE_BPS,
        "periods": reports,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=cross.DATA)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.write_text(json.dumps(audit(args.data), ensure_ascii=False, allow_nan=False, indent=2) + "\n",
                           encoding="utf-8")
