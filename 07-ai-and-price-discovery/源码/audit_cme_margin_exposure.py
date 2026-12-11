"""Compare contract counts and fixed spot-equivalent exposure under CME margin snapshots."""

import argparse
import csv
from calendar import monthrange
from datetime import datetime, timedelta, timezone
from hashlib import sha256
from io import BytesIO, TextIOWrapper
import json
from pathlib import Path
from zipfile import ZipFile


ASSETS = ("BTC", "ETH")
UNITS = {"BTC": 5, "ETH": 50}
CME = "https://www.cmegroup.com/clearing/risk-management/files/"
SOURCES = {
    "BTC_margin": CME + "BTC-2020-to-present.pdf",
    "ETH_margin": CME + "ETH-2021-to-present.pdf",
    "contract_units": "https://www.cmegroup.com/articles/faqs/frequently-asked-questions-cryptocurrency-futures.html",
}

# Consecutive visible report dates, in dollars per outright contract. Each
# maturity pair is (BTC, ETH). The September extract covers rank 10.
JULY_MARGINS = {
    "2026-07-01": ((72216, 25928), (77904, 28192)),
    "2026-07-02": ((73986, 27272), (79722, 29624)),
    "2026-07-03": ((73986, 27272), (79722, 29624)),
    "2026-07-06": ((76662, 28760), (82680, 31232)),
    "2026-07-07": ((76776, 28720), (80706, 31160)),
    "2026-07-08": ((74916, 27928), (80754, 30304)),
    "2026-07-09": ((76062, 28016), (82002, 30432)),
    "2026-07-10": ((76902, 28736), (82878, 31200)),
    "2026-07-13": ((74820, 28432), (80706, 30872)),
}
SEPTEMBER_RANK_10 = {"2026-09-29": (99523, 43988), "2026-09-30": (99506, 43635)}
BUDGET_MULTIPLIERS = (1.0, 1.025, 1.05, 1.10, 1.15)
VALUATION_SLICES = {"00UTC": (0, "open"), "21UTC": (20, "close"), "24UTC": (23, "close")}


def read_verified_month(archive, asset, month, year=2026):
    symbol = f"{asset}USDT"
    name = f"{symbol}-1h-{year}-{month:02d}.zip"
    raw = archive.read(name)
    checksum = archive.read(f"{name}.CHECKSUM").decode("ascii").split()
    digest = sha256(raw).hexdigest()
    if len(checksum) != 2 or digest != checksum[0].lower() or checksum[1] != name:
        raise ValueError(f"Hash or filename mismatch for {name}")
    url = f"https://data.binance.vision/data/spot/monthly/klines/{symbol}/1h/{name}"
    provenance = {"url": url, "checksum_url": f"{url}.CHECKSUM", "sha256": digest}
    start = datetime(year, month, 1, tzinfo=timezone.utc)
    values = []
    with ZipFile(BytesIO(raw)) as monthly:
        inner = name.replace(".zip", ".csv")
        if monthly.namelist() != [inner]:
            raise ValueError(f"Bad member name in {name}")
        with TextIOWrapper(monthly.open(inner), encoding="utf-8") as stream:
            for index, row in enumerate(csv.reader(stream)):
                current = start + timedelta(hours=index)
                open_microseconds = int(current.timestamp()) * 1_000_000
                if int(row[0]) != open_microseconds or int(row[6]) != open_microseconds + 3_599_999_999:
                    raise ValueError(f"Invalid candle time in {name}, row {index + 1}")
                opening, close = float(row[1]), float(row[4])
                if not (0 < opening < float("inf") and 0 < close < float("inf")):
                    raise ValueError(f"Invalid price in {name}, row {index + 1}")
                values.append((current, opening, close))
    if len(values) != 24 * monthrange(year, month)[1]:
        raise ValueError(f"Missing candles in {name}")
    return name, provenance, values


def price_snapshots(path):
    quotes = {stamp: {} for stamp in VALUATION_SLICES}
    provenance = {}
    with ZipFile(path) as archive:
        for asset in ASSETS:
            for month in (7, 9):
                name, source, values = read_verified_month(archive, asset, month)
                provenance[name] = source
                for current, opening, close in values:
                    prices = {"open": opening, "close": close}
                    for stamp, (hour, field) in VALUATION_SLICES.items():
                        if current.hour == hour:
                            quotes[stamp].setdefault(current.date().isoformat(), {})[asset] = prices[field]
    return quotes, provenance


def value_path(margins, quotes):
    first_day = next(iter(margins))
    anchors = quotes[first_day]
    initial_margins = dict(zip(ASSETS, margins[first_day], strict=True))
    rows = {}
    for day, levels in margins.items():
        current_margins = dict(zip(ASSETS, levels, strict=True))
        spot = quotes[day]
        # Re-price one contract of each asset holding its initial margin ratio fixed.
        price_only = sum(initial_margins[a] * spot[a] / anchors[a] for a in ASSETS)
        # Scale the equivalent contract counts to fix dollar exposure by asset.
        fixed_exposure = sum(current_margins[a] * anchors[a] / spot[a] for a in ASSETS)
        rows[day] = {
            "spot_usdt_per_coin": spot,
            "cme_margin_one_contract_usd": current_margins,
            "spot_equivalent_margin_rate_pct": {a: 100 * current_margins[a] / (UNITS[a] * spot[a]) for a in ASSETS},
            "two_contract_margin_usd": sum(levels),
            "price_only_margin_usd": price_only,
            "two_contract_margin_minus_price_only_usd": sum(levels) - price_only,
            "fixed_exposure_margin_usd": fixed_exposure,
        }
    return rows


def summarize(rows):
    first = next(iter(rows.values()))
    initial = first["two_contract_margin_usd"]
    absolute_budgets = [initial * buffer for buffer in BUDGET_MULTIPLIERS]
    if initial < 100_000:
        absolute_budgets.append(100_000)
    actual = [row["two_contract_margin_usd"] for row in rows.values()]
    price_only = [row["price_only_margin_usd"] for row in rows.values()]
    fixed = [row["fixed_exposure_margin_usd"] for row in rows.values()]
    peak_date = max(rows, key=lambda date: rows[date]["two_contract_margin_usd"])
    peak = rows[peak_date]
    thresholds = {}
    for budget in sorted(absolute_budgets):
        thresholds[f"{budget:.2f}"] = {
            "days_over_budget_one_contract_each": sum(amount > budget + 1e-8 for amount in actual),
            "days_over_budget_price_only": sum(amount > budget + 1e-8 for amount in price_only),
            "days_over_budget_fixed_exposure": sum(amount > budget + 1e-8 for amount in fixed),
            "max_fractional_size_cut_one_contract_each_pct": 100 * max(0, 1 - budget / max(actual)),
        }
    return {
        "observations": len(rows),
        "initial_pair_margin_usd": initial,
        "peak_pair_margin_date": peak_date,
        "peak_pair_margin_usd": peak["two_contract_margin_usd"],
        "price_only_on_peak_pair_date_usd": peak["price_only_margin_usd"],
        "peak_prices_only_margin_usd": max(price_only),
        "low_fixed_exposure_margin_usd": min(fixed),
        "peak_fixed_exposure_margin_usd": max(fixed),
        "budget_sensitivity": thresholds,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spot-archive", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    quotes, provenance = price_snapshots(args.spot_archive)
    windows = {
        "july_rank_01": {day: ranks[0] for day, ranks in JULY_MARGINS.items()},
        "july_rank_10": {day: ranks[1] for day, ranks in JULY_MARGINS.items()},
        "september_rank_10": SEPTEMBER_RANK_10,
    }
    report = {"cme_sources": SOURCES, "binance_sources": provenance, "contract_units": UNITS, "results": {}}
    for window, margins in windows.items():
        report["results"][window] = {}
        for stamp, spot in quotes.items():
            rows = value_path(margins, spot)
            report["results"][window][stamp] = {"summary": summarize(rows), "dates": rows}
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
