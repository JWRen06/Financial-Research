"""Replay fixed-size CPI positions against signed public Binance trade flow."""

import argparse
from decimal import Decimal
from hashlib import sha256
import json
from pathlib import Path
from urllib.parse import urlencode
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

import numpy as np

import audit_cpi_cross_asset as cross
import audit_cpi_seconds as seconds
from audit_cpi_delayed_entry import interval, simultaneous_intervals


API = "https://data-api.binance.vision/api/v3/aggTrades"
ENTRIES = (1, 5, 10)
EXIT = 180
EXIT_LAST = 185
PARTICIPATION = (0.01, 0.10, 1.00)
TARGETS = (1_000, 10_000, 100_000)
FEE_BPS = 5


def plan():
    for spec in seconds.capture_plan():
        if spec["first_second"] != -30:
            continue
        for offset in (*ENTRIES, EXIT):
            name = f"{spec['release']}_{spec['asset']}_{spec['slot']}_{offset}"
            start = spec["anchor_ms"] + 1000 * offset
            yield name, spec, start


def page_info(name, asset, first, last):
    query = urlencode({"symbol": asset + "USDT", "startTime": first, "endTime": last, "limit": 1000})
    return {"name": f"{name}_{first}_{last}.json", "first": first, "last": last, "url": f"{API}?{query}"}


def pack(responses, output):
    stage = output.with_suffix(".tmp")
    with ZipFile(stage, "w") as archive:
        manifest = {}
        for name, spec, start in plan():
            pages = []
            for path in sorted(responses.glob(f"{name}_*.json")):
                first, last = map(int, path.stem.rsplit("_", 2)[-2:])
                info = page_info(name, spec["asset"], first, last)
                payload = path.read_bytes()
                archive.writestr(ZipInfo(info["name"]), payload, compress_type=ZIP_DEFLATED)
                pages.append({**info, "sha256": sha256(payload).hexdigest()})
            manifest[name] = sorted(pages, key=lambda page: page["first"])
        archive.writestr(ZipInfo("sources.json"), json.dumps(manifest, indent=2), compress_type=ZIP_DEFLATED)
    return stage


def load_windows(price_path, tape_path):
    seconds.load_bars(price_path)
    windows = {}
    exit_tail = {}
    aggregate_count = underlying_count = 0
    with ZipFile(price_path) as candles, ZipFile(tape_path) as tape:
        sources = json.loads(tape.read("sources.json"))
        expected = list(plan())
        if set(sources) != {name for name, _, _ in expected}:
            raise ValueError("The aggregate tape has missing or unexpected windows")
        used_members = ["sources.json"]
        for name, spec, start in expected:
            cursor = start
            trades = []
            for page in sources[name]:
                stop = page["last"]
                approved = page_info(name, spec["asset"], cursor, stop)
                if not cursor <= stop < start + 1000 or any(page[key] != value for key, value in approved.items()):
                    raise ValueError(f"Missing or overlapping page for {name}")
                used_members.append(page["name"])
                payload = tape.read(page["name"])
                if sha256(payload).hexdigest() != page["sha256"]:
                    raise ValueError(f"Changed public response for {name}")
                rows = json.loads(payload)
                if not isinstance(rows, list) or len(rows) >= 1000 or any(not cursor <= r["T"] <= stop for r in rows):
                    raise ValueError(f"Unexpected data or truncated page for {name}")
                trades.extend(rows)
                cursor = stop + 1
            if cursor != start + 1000:
                raise ValueError(f"Incomplete coverage for {name}")
            bars = json.loads(candles.read(spec["name"]))
            offset = (start - spec["anchor_ms"]) // 1000
            index = offset - spec["first_second"]
            candle = bars[index]
            underlying_count += reconcile(name, trades, candle)
            aggregate_count += len(trades)
            windows[name] = ([(row["T"] - start, float(row["p"]), float(row["q"]), row["m"]) for row in trades],
                             float(candle[4]))
            if offset == EXIT:
                tail = bars[index + 1:index + 1 + EXIT_LAST - EXIT]
                if len(tail) != EXIT_LAST - EXIT or any(
                    not 0 <= Decimal(bar[9]) <= Decimal(bar[5]) or not 0 <= Decimal(bar[10]) <= Decimal(bar[7])
                    for bar in tail
                ):
                    raise ValueError(f"Invalid supplemental candles for {name}")
                exit_tail[name] = tail
        if sorted(used_members) != sorted(tape.namelist()):
            raise ValueError("Unexpected archive members")
    return windows, exit_tail, {"matched_seconds": len(windows), "aggregate_trades": aggregate_count,
                                "underlying_trades": underlying_count}


def reconcile(name, rows, candle):
    if any(not isinstance(row["m"], bool) or row["f"] > row["l"] for row in rows):
        raise ValueError(f"Invalid trade fields for {name}")
    for left, right in zip(rows, rows[1:]):
        if left["a"] + 1 != right["a"] or left["l"] >= right["f"] or left["T"] > right["T"]:
            raise ValueError(f"Invalid trade sequence for {name}")
    price = [Decimal(row["p"]) for row in rows]
    quantity = [Decimal(row["q"]) for row in rows]
    if any(not value.is_finite() or value <= 0 for value in price + quantity):
        raise ValueError(f"Invalid trade price or quantity for {name}")
    trade_count = sum(row["l"] - row["f"] + 1 for row in rows)
    if trade_count != candle[8] or sum(quantity) != Decimal(candle[5]):
        raise ValueError(f"Trade count or base volume does not reconcile for {name}")
    if price and [price[0], max(price), min(price), price[-1]] != list(map(Decimal, candle[1:5])):
        raise ValueError(f"OHLC does not reconcile for {name}")
    quote = [p * q for p, q in zip(price, quantity, strict=True)]
    buys = [i for i, row in enumerate(rows) if not row["m"]]
    if sum(quantity[i] for i in buys) != Decimal(candle[9]):
        raise ValueError(f"Buyer-initiated base volume does not reconcile for {name}")
    for total, reported in ((sum(quote), candle[7]), (sum(quote[i] for i in buys), candle[10])):
        if abs(total - Decimal(reported)) > Decimal("0.000001"):
            raise ValueError(f"Quote volume does not reconcile for {name}")
    return trade_count


def transact(trades, sell, participation, limit, unit):
    base = cash = 0.0
    for _, price, volume, buyer_is_maker in trades:
        if buyer_is_maker != sell:
            continue
        remaining = max(0, (limit - cash) / price if unit == "cash" else limit - base)
        quantity = min(participation * volume, remaining)
        base += quantity
        cash += quantity * price
    return base, cash


def exit_tail_value(bars, sell, participation, remaining):
    """Bound tail proceeds where only side volume and whole-bar price extrema are available."""
    min_cash = max_cash = 0.0
    for bar in bars:
        if remaining <= 0:
            break
        buy_base, buy_quote = Decimal(bar[9]), Decimal(bar[10])
        base = Decimal(bar[5]) - buy_base if sell else buy_base
        quote = Decimal(bar[7]) - buy_quote if sell else buy_quote
        capacity = participation * float(base)
        if not capacity:
            continue
        if remaining >= capacity:
            remaining -= capacity
            proceeds = participation * float(quote)
            min_cash += proceeds
            max_cash += proceeds
        else:
            min_cash += remaining * float(bar[3])
            max_cash += remaining * float(bar[2])
            remaining = 0.0
    return remaining, min_cash, max_cash, float(bars[-1][4])


def replay_entry(entry, signal, windows, exit_tail, participation, target):
    shape = (len(seconds.CALENDAR), len(seconds.SLOTS), len(seconds.ASSETS))
    net, entry_share, exit_share, trades_at_open = (np.zeros(shape) for _ in range(4))
    entry_side_usdt, exit_side_usdt = np.zeros(shape), np.zeros(shape)
    tail_net = np.zeros((*shape, 2))
    tail_exit_share = np.zeros(shape)
    for i, release in enumerate(seconds.CALENDAR):
        direction = signal[i]
        if not direction:
            continue
        for j, slot in enumerate(seconds.SLOTS):
            for k, asset in enumerate(seconds.ASSETS):
                start, _ = windows[f"{release}_{asset}_{slot}_{entry}"]
                exit_key = f"{release}_{asset}_{slot}_{EXIT}"
                finish, close = windows[exit_key]
                sold = direction < 0
                entry_side_usdt[i, j, k] = sum(p * q for _, p, q, m in start if m == sold)
                exit_side_usdt[i, j, k] = sum(p * q for _, p, q, m in finish if m != sold)
                size, spent = transact(start, sold, participation, target, "cash")
                closed, received = transact(finish, not sold, participation, size, "base")
                # Value any residual at the last exit-window price. Fee on liquidation remains separate.
                net[i, j, k] = 1e4 * direction * (received + (size - closed) * close - spent) / target
                net[i, j, k] -= FEE_BPS * (spent + received) / target
                entry_share[i, j, k] = spent / target
                exit_share[i, j, k] = closed / size if size else 0
                residual, low, high, tail_close = exit_tail_value(exit_tail[exit_key], not sold, participation, size - closed)
                tail_exit_share[i, j, k] = (size - residual) / size if size else 0
                constant = 1e4 * direction * (received + residual * tail_close - spent) - FEE_BPS * (spent + received)
                bounds = [(constant + (1e4 * direction - FEE_BPS) * proceeds) / target for proceeds in (low, high)]
                tail_net[i, j, k] = sorted(bounds)
                if start:
                    _, price, volume, _ = start[0]
                    trades_at_open[i, j, k] = price * volume
    used = signal != 0
    by_event = net.mean(axis=2)
    full = (entry_share[used] >= 1 - 1e-10) & (exit_share[used] >= 1 - 1e-10)
    tail_full = (entry_share[used] >= 1 - 1e-10) & (tail_exit_share[used] >= 1 - 1e-10)
    return net, entry_share, {
        "net_at_5bps_by_release_and_slot": by_event.tolist(),
        "mean_entry_fraction_by_slot": entry_share[used].mean(axis=(0, 2)).tolist(),
        "mean_residual_original_size_fraction_by_slot": (entry_share * (1 - exit_share))[used].mean(axis=(0, 2)).tolist(),
        "fully_entered_and_exited_legs_by_slot": full.sum(axis=(0, 2)).tolist(),
        "fully_entered_and_exited_baskets_by_slot": full.all(axis=2).sum(axis=0).tolist(),
        "exit_through_second_185": {
            "mean_net_bps_bounds_by_slot": tail_net.mean(axis=(0, 2)).tolist(),
            "mean_residual_original_size_fraction_by_slot": (entry_share * (1 - tail_exit_share))[used].mean(axis=(0, 2)).tolist(),
            "fully_entered_and_exited_legs_by_slot": tail_full.sum(axis=(0, 2)).tolist(),
            "fully_entered_and_exited_baskets_by_slot": tail_full.all(axis=2).sum(axis=0).tolist(),
        },
        "median_first_aggregate_notional_by_slot": np.median(trades_at_open[used], axis=(0, 2)).tolist(),
        "median_entry_same_direction_notional_by_slot": np.median(entry_side_usdt[used], axis=(0, 2)).tolist(),
        "median_exit_same_direction_notional_by_slot": np.median(exit_side_usdt[used], axis=(0, 2)).tolist(),
    }


def examine(signal, windows, exit_tail, samples):
    results = {}
    family = []
    primary_pairs = []
    for share in PARTICIPATION:
        for target in TARGETS:
            pairs = {}
            cases = {entry: replay_entry(entry, signal, windows, exit_tail, share, target) for entry in ENTRIES}
            for fast, slow in ((1, 5), (5, 10)):
                fast_net, fast_size, _ = cases[fast]
                slow_net, slow_size, _ = cases[slow]
                common = np.minimum(fast_size, slow_size)
                fast_per_filled = np.divide(fast_net, fast_size, out=np.zeros_like(fast_net), where=fast_size > 0)
                slow_per_filled = np.divide(slow_net, slow_size, out=np.zeros_like(slow_net), where=slow_size > 0)
                common_contribution = common * (fast_per_filled - slow_per_filled)
                differential_contribution = (fast_size - common) * fast_per_filled - (slow_size - common) * slow_per_filled
                np.testing.assert_allclose(common_contribution + differential_contribution, fast_net - slow_net, atol=1e-10)
                announcement, placebo = (fast_net - slow_net).mean(axis=2).T
                report = {"mean_bps": float(announcement.mean()), "block_95_bps": interval(samples, announcement),
                          "common_filled_fraction_contribution_bps": float(common_contribution[:, 0].mean()),
                          "different_filled_fraction_contribution_bps": float(differential_contribution[:, 0].mean()),
                          "minus_prior_week_bps": float((announcement - placebo).mean()),
                          "minus_prior_week_block_95_bps": interval(samples, announcement - placebo)}
                pairs[f"{fast},{slow}"] = report
                family.append(announcement)
                primary_pairs.append(report)
            results[f"{share:.2f},{target}"] = {
                "entries": {entry: {**desc, "mean_net_bps_by_slot": values.mean(axis=(0, 2)).tolist(),
                                    "absolute_announcement_block_95_bps": interval(samples, values[:, 0].mean(axis=1))}
                           for entry, (values, _, desc) in cases.items()},
                "fast_minus_slow": pairs,
            }
    for report, band in zip(primary_pairs, simultaneous_intervals(np.column_stack(family), samples), strict=True):
        report["simultaneous_18_contrast_block_95_bps"] = band
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default=cross.DATA, type=Path)
    parser.add_argument("--candles", required=True, type=Path)
    parser.add_argument("--tape", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--responses", type=Path, help="Pack pre-fetched public responses before replaying")
    args = parser.parse_args()
    tape = pack(args.responses, args.tape) if args.responses else args.tape
    windows, exit_tail, checks = load_windows(args.candles, tape)
    _, surprises = seconds.benchmark_inputs(args.data)
    samples = cross.circular_blocks(len(seconds.CALENDAR))
    result = {
        "releases": seconds.CALENDAR, "assets": seconds.ASSETS, "slots": seconds.SLOTS, "exit_second": EXIT,
        "entry_and_exit_window_milliseconds": 1000, "one_way_fee_bps": FEE_BPS, "reconciliation": checks,
        "candle_sha256": sha256(args.candles.read_bytes()).hexdigest(), "tape_sha256": sha256(tape.read_bytes()).hexdigest(),
        "benchmarks": {name: examine(np.where(np.abs(surprise) < 1e-12, 0, -np.sign(surprise)), windows, exit_tail, samples)
                       for name, (surprise, _) in surprises.items()},
    }
    if args.responses:
        tape.replace(args.tape)
    args.output.write_text(json.dumps(result, ensure_ascii=False, allow_nan=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
