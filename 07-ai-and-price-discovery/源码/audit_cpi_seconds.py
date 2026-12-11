"""Measure CPI response and delayed price marks at second resolution."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime, time, timedelta
from hashlib import sha256
import json
from pathlib import Path
from urllib.parse import urlencode
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np

import audit_cpi_announcement_windows as cpi
import audit_cpi_cross_asset as cross
from audit_cpi_2026_holdout import CALENDAR
from audit_cpi_delayed_entry import interval, quote_sign_range, simultaneous_intervals


API = "https://data-api.binance.vision/api/v3/klines"
ASSETS = ("BTC", "ETH")
SLOTS = ("announcement", "one_week_earlier")
MARKS = (0, 1, 5, 10, 30, 60, 180, 1800)
ENTRIES = (0, 1, 5, 10, 30, 60, 120)
EXITS = (180, 1800)
FILL_WAIT = 5
ONE_WAY_FEES = (0, 2, 5, 10)


def capture_plan():
    for release in CALENDAR:
        for slot, lag in zip(SLOTS, (0, 7), strict=True):
            day = date.fromisoformat(release) - timedelta(days=lag)
            anchor = int(datetime.combine(day, time(8, 30), cpi.NY).timestamp()) * 1000
            for asset in ASSETS:
                for first, last in ((-30, 180 + FILL_WAIT), (1799, 1800 + FILL_WAIT)):
                    query = urlencode({
                        "symbol": asset + "USDT", "interval": "1s", "startTime": anchor + first * 1000,
                        "endTime": anchor + last * 1000 + 999, "limit": last - first + 1,
                    })
                    yield {
                        "name": f"{release}_{asset}_{slot}_{first}.json", "release": release, "asset": asset,
                        "slot": slot, "anchor_ms": anchor, "first_second": first, "last_second": last,
                        "url": f"{API}?{query}",
                    }


def parse_bars(spec, payload):
    rows = json.loads(payload)
    offsets = range(spec["first_second"], spec["last_second"] + 1)
    if not isinstance(rows, list) or len(rows) != len(offsets):
        raise ValueError(f"Incomplete second-level observations for {spec['name']}")
    output = {}
    for row, offset in zip(rows, offsets, strict=True):
        start_ms = spec["anchor_ms"] + 1000 * offset
        if row[0] != start_ms or row[6] != start_ms + 999:
            raise ValueError(f"Unexpected candle time for {spec['name']}")
        opening, high, low, close = map(float, row[1:5])
        count, volume_usdt = row[8], float(row[7])
        if (not 0 < low <= min(opening, close) <= max(opening, close) <= high < np.inf
                or count < 0 or not 0 <= volume_usdt < np.inf):
            raise ValueError(f"Unexpected candle prices or count for {spec['name']}")
        output[offset] = (opening, high, low, close, count, volume_usdt)
    return output


def capture(path, responses=None):
    plan = list(capture_plan())
    records = []
    stage = path.with_suffix(".tmp")

    def read_response(spec):
        if responses is not None:
            return (responses / spec["name"]).read_bytes()
        return cpi.fetch_bytes(spec["url"])

    with ThreadPoolExecutor(max_workers=3) as pool, ZipFile(stage, "w", compression=ZIP_DEFLATED) as archive:
        for spec, document in zip(plan, pool.map(read_response, plan), strict=True):
            parse_bars(spec, document)
            archive.writestr(spec["name"], document)
            records.append({**spec, "sha256": sha256(document).hexdigest()})
        archive.writestr("sources.json", json.dumps(records, indent=2))
    stage.replace(path)


def load_bars(path):
    result = {}
    with ZipFile(path) as archive:
        sources = json.loads(archive.read("sources.json"))
        plan = list(capture_plan())
        if len(sources) != len(plan) or set(archive.namelist()) != {"sources.json", *(x["name"] for x in plan)}:
            raise ValueError("Incomplete frozen price source")
        for spec, row in zip(plan, sources, strict=True):
            if any(row.get(key) != value for key, value in spec.items()):
                raise ValueError(f"Unexpected source identity for {spec['name']}")
            payload = archive.read(spec["name"])
            if sha256(payload).hexdigest() != row["sha256"]:
                raise ValueError(f"Invalid response hash for {spec['name']}")
            key = (spec["release"], spec["slot"], spec["asset"])
            result.setdefault(key, {}).update(parse_bars(spec, payload))
    return result


def first_traded_bar(bars, earliest):
    for offset in range(earliest, earliest + FILL_WAIT + 1):
        if bars[offset][4]:
            return offset, bars[offset]
    raise ValueError(f"No printed trade within {FILL_WAIT} seconds of {earliest}")


def benchmark_inputs(data):
    whole = cross.load_events(data)
    event_map = {row["release_date"]: row for row in whole}
    age, eligible = next(cross.combined_market_rows(whole, data))
    by_release = {row["release_date"]: row for row in eligible}
    events = [event_map[release] for release in CALENDAR]
    if age != 24 or any(release not in by_release for release in CALENDAR):
        raise ValueError("Expected all 11 later events to have matched 24-hour surprises")
    matched = [by_release[release] for release in CALENDAR]
    actual = np.array([row["actual_clipped"] for row in matched])
    market = actual[:, None] - np.array([row["market_bounds"] for row in matched])[:, ::-1]
    public = actual - np.array([row["public_normal"] for row in matched])
    return events, {"event_market_midpoint": (market.mean(axis=1), market), "public_forecast": (public, None)}


def select_prices(bars):
    log_at_mark = []
    trades = []
    drifts = []
    executions = list(dict.fromkeys((*ENTRIES, *EXITS)))
    for release in CALENDAR:
        event_marks, event_prices = [], []
        for slot in SLOTS:
            slot_marks, slot_prices = [], []
            for asset in ASSETS:
                path = bars[release, slot, asset]
                slot_marks.append(np.log([path[mark - 1][3] for mark in MARKS]))
                eligible = [first_traded_bar(path, moment) for moment in executions]
                drifts.extend(offset - moment for (offset, _), moment in zip(eligible, executions, strict=True))
                slot_prices.append([row[:3] for _, row in eligible])
            event_marks.append(slot_marks)
            event_prices.append(slot_prices)
        log_at_mark.append(event_marks)
        trades.append(event_prices)
    marks = np.asarray(log_at_mark)
    return marks - marks[..., :1], np.exp(marks[..., 0]), np.asarray(trades), executions, {
        "max_wait_seconds": max(drifts), "seconds_with_additional_wait": int(np.count_nonzero(drifts)),
        "marks_checked_for_printed_trade": len(drifts),
    }


def activity_phases(bars):
    activity = {}
    for first, last in ((-30, 0), (0, 1), (1, 5), (5, 10), (10, 30), (30, 60), (60, 180)):
        stats = {}
        for slot in SLOTS:
            # Sum across BTC and ETH for each second, then average over events.
            sums = np.zeros(2)
            for release in CALENDAR:
                for asset in ASSETS:
                    phase = [bars[release, slot, asset][t][4:] for t in range(first, last)]
                    sums += np.sum(phase, axis=0)
            trades, volume = sums / (len(CALENDAR) * (last - first))
            stats[slot] = {"trades_per_second": float(trades), "volume_usdt_per_second": float(volume)}
        activity[f"{first},{last}"] = stats
    return activity


def benchmark_coinbase(events, marks, surprise):
    new = marks[:, 0, 0][:, [MARKS.index(60), MARKS.index(1800)]] * 1e4
    old = np.array([[event["announcement"]["close_usd_by_end_minute"][str(m)] for m in (0, 1, 30)] for event in events])
    old = np.log(old[:, 1:] / old[:, :1]) * 1e4
    centered = surprise - surprise.mean()
    slope = lambda ret: 0.1 * (centered @ ret) / (centered @ centered)
    return {"seconds": [60, 1800], "correlation_across_events": [
        float(np.corrcoef(new[:, i], old[:, i])[0, 1]) for i in range(2)
    ], "binance_btc_slopes": slope(new).tolist(), "coinbase_btc_slopes": slope(old).tolist()}


def examine(marks, pre_release_prices, trades, executions, surprise, bounds, samples):
    centered = surprise - surprise.mean()
    signal = -np.sign(np.where(np.abs(surprise) < 1e-12, 0, surprise))
    cumulative = marks.mean(axis=2) * 1e4
    slope = 0.1 * (centered @ cumulative[:, 0, :]) / (centered @ centered)
    first_prices = trades[:, 0, :, executions.index(0), 0]
    first_trade_gap = signal * np.mean(first_prices / pre_release_prices[:, 0] - 1, axis=1) * 1e4
    result = {
        "events_with_signed_position": int(np.count_nonzero(signal)),
        "response_bps_per_0p1pp": dict(zip(map(str, MARKS), slope.tolist(), strict=True)),
        "mean_signed_cumulative_mark_bps": dict(zip(map(str, MARKS), (signal @ cumulative[:, 0, :] / len(signal)).tolist(), strict=True)),
        "mean_signed_pre_release_close_to_first_trade_bps": float(first_trade_gap.mean()),
        "exits": {},
    }
    position = signal[:, None, None]
    paired_columns = {}
    for exit_second in EXITS:
        section, net_columns, price_columns = {}, {}, {}
        finish = trades[:, :, :, executions.index(exit_second)]
        for entry in ENTRIES:
            begin = trades[:, :, :, executions.index(entry)]
            price_ratio = finish[..., 0] / begin[..., 0]
            adverse_ratio = np.where(position > 0, finish[..., 2] / begin[..., 1], finish[..., 1] / begin[..., 2])
            gross = (position * (price_ratio - 1)).mean(axis=2) * 1e4
            adverse = (position * (adverse_ratio - 1)).mean(axis=2) * 1e4
            turnover = np.abs(position[:, :, 0]) * (1 + price_ratio.mean(axis=2))
            turnover_adverse = np.abs(position[:, :, 0]) * (1 + adverse_ratio.mean(axis=2))
            net = {str(fee): float(np.mean(gross[:, 0] - fee * turnover[:, 0])) for fee in ONE_WAY_FEES}
            net_columns[entry] = gross - 5 * turnover
            price_columns[entry] = (price_ratio[:, 0] - 1).mean(axis=1) * 1e4
            section[str(entry)] = {
                "open_print_gross_bps": float(gross[:, 0].mean()),
                "gross_three_event_block_95_bps": interval(samples, gross[:, 0]),
                "adverse_within_second_gross_bps": float(adverse[:, 0].mean()),
                "break_even_one_way_bps": float(gross[:, 0].sum() / turnover[:, 0].sum()),
                "net_at_one_way_bps": net,
                "adverse_net_at_one_way_5bps": float((adverse[:, 0] - 5 * turnover_adverse[:, 0]).mean()),
                "prior_week_gross_bps": float(gross[:, 1].mean()),
                "minus_prior_week_gross_bps": float((gross[:, 0] - gross[:, 1]).mean()),
                "gross_by_release_bps": dict(zip(CALENDAR, gross[:, 0].tolist(), strict=True)),
            }
            if bounds is not None:
                section[str(entry)]["gross_range_over_quote_signs_bps"] = quote_sign_range(
                    (price_ratio[:, 0] - 1).mean(axis=1) * 1e4, bounds
                )
        paired = {}
        for faster, slower in ((0, 1), (1, 5), (5, 10), (1, 60), (30, 60)):
            pair = f"{faster},{slower}"
            gain = net_columns[faster] - net_columns[slower]
            paired_columns[exit_second, pair] = gain[:, 0]
            delta = gain[:, 0] - gain[:, 1]
            omitted = (gain[:, 0].sum() - gain[:, 0]) / (len(gain) - 1)
            paired[pair] = {
                "average_bps": float(gain[:, 0].mean()), "block_95_bps": interval(samples, gain[:, 0]),
                "median_bps": float(np.median(gain[:, 0])),
                "positive_release_count": int((gain[:, 0] > 0).sum()),
                "leave_one_release_out_range_bps": [float(omitted.min()), float(omitted.max())],
                "minus_prior_week_bps": float(delta.mean()), "minus_prior_week_block_95_bps": interval(samples, delta),
            }
            if bounds is not None:
                paired[pair]["gross_gain_range_over_quote_signs_bps"] = quote_sign_range(
                    price_columns[faster] - price_columns[slower], bounds
                )
        result["exits"][str(exit_second)] = {
            "entry": section, "net5_simultaneous_95_bps": dict(zip(
                map(str, ENTRIES), simultaneous_intervals(np.column_stack([col[:, 0] for col in net_columns.values()]), samples),
                strict=True
            )),
            "paired_faster_entry_gains_at_5bps": paired,
        }
    bands = simultaneous_intervals(np.column_stack(list(paired_columns.values())), samples)
    for (exit_second, pair), band in zip(paired_columns, bands, strict=True):
        result["exits"][str(exit_second)]["paired_faster_entry_gains_at_5bps"][pair]["simultaneous_block_95_bps"] = band
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default=cross.DATA, type=Path)
    parser.add_argument("--archive", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--capture", action="store_true")
    parser.add_argument("--responses", type=Path, help="Pack pre-fetched public responses from this directory")
    args = parser.parse_args()
    if args.capture or args.responses is not None:
        capture(args.archive, args.responses)
    bars = load_bars(args.archive)
    marks, before, trades, executions, clocks = select_prices(bars)
    release_info, surprises = benchmark_inputs(args.data)
    samples = cross.circular_blocks(len(CALENDAR))
    result = {
        "second_price_archive_sha256": sha256(args.archive.read_bytes()).hexdigest(),
        "assets": ASSETS, "release_dates": CALENDAR,
        "execution_clocks": clocks,
        "activity_phases": activity_phases(bars),
        "benchmarks": {name: {
            **examine(marks, before, trades, executions, surprise, bounds, samples),
            "btc_venue_crosscheck": benchmark_coinbase(release_info, marks, surprise),
        } for name, (surprise, bounds) in surprises.items()},
    }
    args.output.write_text(json.dumps(result, ensure_ascii=False, allow_nan=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
