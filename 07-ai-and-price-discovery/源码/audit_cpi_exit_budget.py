"""Compare entry latency at matched, exit-constrained inventory in CPI event replays."""

import argparse
from decimal import Decimal
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

import audit_cpi_cross_asset as cross
import audit_cpi_seconds as seconds
import audit_cpi_trade_flow as flow
from audit_cpi_delayed_entry import interval


ENTRIES = (1, 5)
HORIZONS = (1, 6)
SHARE = 0.10
BUDGET = 10_000
START = 4
FEE = flow.FEE_BPS / 10_000


def eligible_units(trades, sell):
    return SHARE * sum(q for _, _, q, m in trades if m == sell)


def bars_units(bars, sell):
    volumes = (Decimal(bar[5]) - Decimal(bar[9]) if sell else Decimal(bar[9]) for bar in bars)
    return SHARE * float(sum(volumes))


def markets(candles, windows, tails, slot):
    prices = np.array([[candles[release, slot, asset][-1][3] for asset in seconds.ASSETS] for release in seconds.CALENDAR])
    sides = (True, False)  # Exit taker sell for a long, exit taker buy for a short.
    capacity = np.zeros((len(seconds.CALENDAR), len(seconds.ASSETS), len(sides), len(HORIZONS)))
    for i, release in enumerate(seconds.CALENDAR):
        for j, asset in enumerate(seconds.ASSETS):
            key = f"{release}_{asset}_{slot}_{flow.EXIT}"
            exit_tape, _ = windows[key]
            for k, sell in enumerate(sides):
                for h, horizon in enumerate(HORIZONS):
                    capacity[i, j, k, h] = eligible_units(exit_tape, sell) + bars_units(tails[key][:horizon - 1], sell)
    return prices, capacity * prices[:, :, None, None]


def budgets(capacity_usdt):
    both_direction_capacity = capacity_usdt.min(axis=(1, 2))
    n = len(capacity_usdt)
    targets = {"fixed_1000": np.full_like(both_direction_capacity, 1_000),
               "fixed_10000": np.full_like(both_direction_capacity, BUDGET)}
    for label, quantile in (("past_min", 0.0), ("past_median", 0.5)):
        result = np.full((n, len(HORIZONS)), np.nan)
        for i in range(START, n):
            result[i] = np.minimum(BUDGET, np.quantile(both_direction_capacity[:i], quantile, axis=0))
        targets[label] = result
    return targets, both_direction_capacity


def replay(release, asset, slot, window_data, tails, horizon, sell, target, exit_capacity, price):
    tape = [window_data[f"{release}_{asset}_{slot}_{t}"][0] for t in ENTRIES]
    fills = np.array([min(target, eligible_units(x, sell) * price) for x in tape])
    common = float(min(exit_capacity, *fills))
    units = common / price
    legs = [flow.transact(x, sell, SHARE, units, "base") for x in tape]
    if any(not np.isclose(q, units, atol=1e-13, rtol=1e-11) for q, _ in legs):
        raise ValueError(f"Matched quantity was not filled for {release}/{asset}")
    sign = -1 if sell else 1
    # Equal inventory at the same exit time has identical exit cash flows and fees.
    saving = (sign + FEE) * (legs[1][1] - legs[0][1])
    exit_key = f"{release}_{asset}_{slot}_{flow.EXIT}"
    exit_tape, close = window_data[exit_key]
    pnl_bounds = []
    for entry_tape, nominal in zip(tape, fills, strict=True):
        entered, entry_cash = flow.transact(entry_tape, sell, SHARE, nominal / price, "base")
        closed, exit_cash = flow.transact(exit_tape, not sell, SHARE, entered, "base")
        remaining = entered - closed
        low = high = 0.0
        if horizon > 1:
            remaining, low, high, close = flow.exit_tail_value(tails[exit_key][:horizon - 1], not sell, SHARE, remaining)
        np.testing.assert_allclose(remaining * price, max(nominal - exit_capacity, 0), atol=1e-7)
        pnl_bounds.append(sorted(sign * (exit_cash + value + remaining * close - entry_cash)
                                 - FEE * (entry_cash + exit_cash + value) for value in (low, high)))
    return fills, common, saving, pnl_bounds


def outcome(marked_exit_capacity, signal, prices, windows, tails, horizon, target, slot):
    records = []
    for i, (release, position) in enumerate(zip(seconds.CALENDAR, signal, strict=True)):
        if not np.isfinite(target[i]):
            continue
        exit_capacity = marked_exit_capacity[i, :, int(position < 0)]
        if position == 0:
            records.append({"release": release, "signal": 0, "target_per_asset_usdt": 0.0,
                            "exit_capacity_per_asset_usdt": None, "matched_pre_release_value_usdt": 0.0,
                            "faster_advantage_usdt": 0.0, "unmatched_policy_net_bounds_usdt_by_time": [[0.0, 0.0], [0.0, 0.0]]})
            continue
        entries, matched, saving, pnl = [], [], [], []
        for j, asset in enumerate(seconds.ASSETS):
            fills, common, advantage, bounds = replay(release, asset, slot, windows, tails, horizon, position < 0,
                                                       target[i], exit_capacity[j], prices[i, j])
            entries.append(fills)
            matched.append(common)
            saving.append(advantage)
            pnl.append(bounds)
        entered = np.sum(entries, axis=0)
        residual = np.maximum(np.array(entries) - exit_capacity[:, None], 0).sum(axis=0)
        records.append({"release": release, "signal": int(position), "target_per_asset_usdt": float(target[i]),
                        "exit_capacity_per_asset_usdt": exit_capacity.tolist(), "matched_pre_release_value_usdt": sum(matched),
                        "faster_advantage_usdt": sum(saving), "entered_usdt_by_time": entered.tolist(),
                        "unclosed_usdt_by_time": residual.tolist(), "unmatched_policy_net_bounds_usdt_by_time": np.sum(pnl, axis=0).tolist()})
    return records


def summarize(records):
    used = [row for row in records if row["signal"]]
    dollars = np.array([row["faster_advantage_usdt"] for row in records])
    matched = sum(row["matched_pre_release_value_usdt"] for row in records)
    residual = np.array([row["unclosed_usdt_by_time"] for row in used])
    targets = np.array([row["target_per_asset_usdt"] for row in used])
    bottleneck = np.array([min(row["exit_capacity_per_asset_usdt"]) for row in used])
    samples = cross.circular_blocks(len(records))
    pnl = np.array([row["unmatched_policy_net_bounds_usdt_by_time"] for row in records]).mean(axis=0)
    return {"release_count": len(records), "signed_events": len(used),
            "mean_target_per_asset_usdt_if_signed": float(targets.mean()),
            "mean_matched_basket_pre_release_value_usdt_if_signed": matched / len(used),
            "mean_speed_advantage_usdt_per_release": float(dollars.mean()),
            "mean_speed_advantage_usdt_three_event_block_95": interval(samples, dollars),
            "speed_advantage_bps_per_20000_reference": float(1e4 * dollars.mean() / (2 * BUDGET)),
            "speed_advantage_bps_per_matched_usdt": float(1e4 * dollars.sum() / matched) if matched else None,
            "requested_basket_exit_covered_count": int((targets <= bottleneck + 1e-8).sum()),
            "any_actual_entry_unclosed_count_by_time": (residual > 1e-8).sum(axis=0).tolist(),
            "sum_unclosed_usdt_by_time": residual.sum(axis=0).tolist(),
            "unmatched_policy_mean_net_usdt_bounds_by_time": pnl.tolist(),
            "unmatched_policy_faster_advantage_usdt_bounds": [float(pnl[0, 0] - pnl[1, 1]), float(pnl[0, 1] - pnl[1, 0])],
            "bottleneck_capacity_usdt_if_signed": np.quantile(bottleneck, [0.25, 0.5, 0.75]).tolist(),
            "by_release": records}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default=cross.DATA, type=Path)
    parser.add_argument("--candles", required=True, type=Path)
    parser.add_argument("--tape", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    windows, tails, checks = flow.load_windows(args.candles, args.tape)
    candles = seconds.load_bars(args.candles)
    _, surprises = seconds.benchmark_inputs(args.data)
    report = {"entry_seconds": ENTRIES, "exit_horizons_seconds": HORIZONS, "exit_start_second": flow.EXIT,
              "participation": SHARE, "initial_calibration_events": START, "fee_bps": flow.FEE_BPS,
              "candle_sha256": sha256(args.candles.read_bytes()).hexdigest(),
              "tape_sha256": sha256(args.tape.read_bytes()).hexdigest(), "reconciliation": checks, "benchmarks": {}}
    slot = "announcement"
    prices, capacities = markets(candles, windows, tails, slot)
    target_rules, history = budgets(capacities)
    report["min_capacity_across_both_directions_and_assets_by_release"] = dict(zip(seconds.CALENDAR, history.tolist(), strict=True))
    for name, (surprise, _) in surprises.items():
        signal = np.where(np.abs(surprise) < 1e-12, 0, -np.sign(surprise))
        result = {}
        for h, horizon in enumerate(HORIZONS):
            cases = {}
            for label, targets in target_rules.items():
                records = outcome(capacities[..., h], signal, prices, windows, tails, horizon, targets[:, h], slot)
                holdout = [rec for rec in records if rec["release"] >= seconds.CALENDAR[START]]
                cases[label] = {"chronological_holdout": summarize(holdout)}
                if len(records) > len(holdout):
                    cases[label]["all_releases"] = summarize(records)
            result[str(horizon)] = cases
        report["benchmarks"][name] = result
    args.output.write_text(json.dumps(report, ensure_ascii=False, allow_nan=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
