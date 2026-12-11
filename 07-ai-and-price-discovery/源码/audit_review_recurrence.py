"""Repeat the fixed stock-pair event comparison across the 2026 MSCI reviews."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
from urllib.parse import quote, urlencode
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
import pandas as pd

from audit_etf_overlap import historical_equity, load_inputs, verify_hashes
from audit_holdings_placebos import REVIEW_WINDOWS, review_snapshots
from audit_index_review import (
    END, MARKET, SHORT_SESSION, START, historical_panels, match_sample, pair_metric,
    parse_history, window_exposures,
)


QUOTE_CODES = {"BRKB": ("BRK.B", "BRK/B")}
FIRST_DATE = "2025-11-03"
LAST_DATE = "2026-08-31"
REVIEW_EVES = {"20260227": "20260226", "20260529": "20260528", "20260831": "20260828", "20261130": "20261127"}
# Official split dates and ratios reconcile retrospective Nasdaq quotes to contemporaneous iShares marks.
SPLIT_ADJUSTMENTS = {"SNDK": ("20261120", 8), "CRWD": ("20260702", 4)}


def symbols_in(pairs):
    return set(pairs["target"]) | set(pairs["control"]) | {MARKET}


def price_url(symbol):
    code, _ = QUOTE_CODES.get(symbol, (symbol, symbol))
    query = urlencode({"assetclass": "etf" if symbol == MARKET else "stocks",
                       "fromdate": FIRST_DATE, "todate": LAST_DATE, "limit": 500})
    return f"https://api.nasdaq.com/api/quote/{quote(code, safe='')}/historical?{query}"


def older_prices(path, symbols, freeze):
    names = [f"{symbol}.json" for symbol in sorted(symbols)]
    if path.is_dir():
        raw = {name: (path / name).read_bytes() for name in names}
    else:
        with ZipFile(path) as source:
            provenance = json.loads(source.read("provenance.json"))
            raw = {name: source.read(name) for name in names}
        verify_hashes(raw, {name: provenance[name]["sha256"] for name in names})
    prices = {}
    for symbol in sorted(symbols):
        _, reply = QUOTE_CODES.get(symbol, (symbol, symbol))
        prices[symbol] = parse_history(raw[f"{symbol}.json"], reply, end_date=None)
    if freeze:
        provenance = {name: {"sha256": sha256(payload).hexdigest(), "url": price_url(Path(name).stem)}
                      for name, payload in raw.items()}
        with ZipFile(freeze, "x", ZIP_DEFLATED) as target:
            for name, payload in raw.items():
                target.writestr(name, payload)
            target.writestr("provenance.json", json.dumps(provenance, indent=2))
    return prices


def verified_pairs(pairs, history, quotes, start, end, review_window):
    failures = {}
    symbols = symbols_in(pairs) - {MARKET}
    for date in (start, end):
        stock = historical_equity(history[f"{date}-{MARKET}.json"], date, MARKET)
        reference = stock.drop_duplicates("ticker", keep=False).set_index("ticker")["unitPrice"]
        day = pd.Timestamp(date)
        for symbol in sorted(symbols):
            price = quotes[symbol]["close"].get(day, np.nan)
            benchmark = reference.get(symbol, np.nan)
            split_date, ratio = SPLIT_ADJUSTMENTS.get(symbol, (date, 1))
            if date < split_date:
                price *= ratio
            if not np.isfinite(price) or not np.isfinite(benchmark):
                failures.setdefault(symbol, []).append(f"{date} missing quote or IWB position")
            elif abs(price - benchmark) > max(0.02, 0.005 * benchmark):
                failures.setdefault(symbol, []).append(f"{date} Nasdaq={price:g}, IWB={benchmark:g}")
    for symbol in sorted(symbols):
        if quotes[symbol].reindex(review_window)[["close", "volume"]].isna().any().any():
            failures.setdefault(symbol, []).append("incomplete 20-day comparison or baseline")
    bad = pairs["target"].isin(failures) | pairs["control"].isin(failures)
    if bad.any():
        print(f"{end} quote/calendar exclusions: {failures}")
    return pairs.loc[~bad].copy()


def compare_review(history, quotes, start, end, pairs):
    date, placebo = pd.Timestamp(end), pd.Timestamp(start)
    calendar = quotes[MARKET].index.drop(SHORT_SESSION, errors="ignore")
    calendar = calendar[calendar <= date]
    prior = calendar[calendar < date][-20:]
    if len(prior) != 20 or date not in calendar or placebo not in calendar or calendar.get_loc(placebo) < 20:
        raise ValueError(f"Missing complete event or nonreview month-end calendar for {end}")
    first_comparison = min(prior[0], placebo)
    needed = calendar[calendar.get_loc(first_comparison) - 20:]
    allowed = verified_pairs(pairs, history, quotes, start, end, needed)
    volume = pd.DataFrame({symbol: quotes[symbol]["volume"].reindex(calendar) for symbol in sorted(symbols_in(allowed))})
    close = pd.DataFrame({symbol: quotes[symbol]["close"] for symbol in sorted(symbols_in(allowed))}).sort_index()
    ratio = volume / volume.shift(1).rolling(20).median()
    returns = 1e4 * np.log(close / close.shift(1))
    comparisons = [
        ("matched", allowed),
        ("size ratio <= 3", allowed.loc[allowed["size_ratio"] <= 3]),
    ]
    results = []
    for label, cohort in comparisons:
        differences = pair_metric(ratio, cohort)
        means = differences.mean(axis=1)
        event = means.loc[date]
        month_end = means.loc[placebo]
        direction = cohort.set_index("target")["direction"]
        directional = pair_metric(returns, cohort).loc[date] * direction
        row = {"review": end, "sample": label, "pairs": len(cohort),
               "target volume ratio": ratio.loc[date, cohort["target"]].mean(),
               "control volume ratio": ratio.loc[date, cohort["control"]].mean(),
               "volume gap": event, "prior month-end gap": month_end,
               "over prior month-end": event - month_end,
               "volume gap rank of 21": 1 + int(means.loc[prior].gt(event).sum()),
               "pairs higher volume": int(differences.loc[date].gt(0).sum()),
               "signed closing return gap bps": directional.mean(),
               "pairs aligned price": int(directional.gt(0).sum())}
        results.append(row)
    return results


def decompose_review(history, start, end, pairs):
    exposure = window_exposures(history, start, end, split_at=REVIEW_EVES[end]).set_index("ticker")
    exposure = exposure[["prior_price_net", "event_net"]]
    compatible = pairs.loc[pairs["target"].isin(exposure.index) & pairs["control"].isin(exposure.index)]
    targets = exposure.loc[compatible["target"]]
    control = exposure.loc[compatible["control"]]
    prior = targets["prior_price_net"]
    event = targets["event_net"]
    n_active = int(event.ne(0).sum())
    whole_prior = exposure["prior_price_net"]
    whole_event = exposure["event_net"]
    return {"review": end, "common stocks": len(exposure), "targets surviving price checks": len(targets),
            "active event directions": n_active,
            "same direction": int((prior * event).gt(0).sum()),
            "full-universe rank corr": whole_prior.rank().corr(whole_event.rank()),
            "directional event share": float((np.sign(prior) * event).sum() / prior.abs().sum()),
            "pre-event allocation L1 vs month all": float((whole_prior - whole_event).abs().sum() / whole_prior.abs().sum()),
            "pre-event allocation L1 vs month targets": float((prior - event).abs().sum() / prior.abs().sum()),
            "median abs event flow target USDm": event.abs().median() / 1e6,
            "median abs event flow control USDm": control["event_net"].abs().median() / 1e6}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("older_holdings", type=Path)
    parser.add_argument("november_holdings", type=Path)
    parser.add_argument("older_prices", type=Path)
    parser.add_argument("november_prices", type=Path)
    parser.add_argument("--freeze", type=Path)
    parser.add_argument("--eves", type=Path)
    parser.add_argument("--freeze-eves", type=Path)
    args = parser.parse_args()
    if args.freeze and not args.older_prices.is_dir():
        parser.error("--freeze requires an older price source directory")
    if args.freeze_eves and not args.eves:
        parser.error("--freeze-eves requires --eves")
    history = review_snapshots(args.older_holdings, None)
    _, _, latest, _ = load_inputs(args.november_holdings)
    history.update(latest)
    windows = (*REVIEW_WINDOWS, (START, END))
    pairs = {end: match_sample(window_exposures(history, start, end)) for start, end in windows}
    history_symbols = set.union(*(symbols_in(pairs[end]) for _, end in REVIEW_WINDOWS))
    early = older_prices(args.older_prices, history_symbols, args.freeze)
    late = historical_panels(args.november_prices, sorted(symbols_in(pairs[END])), None)
    rows = [row for start, end in windows
            for row in compare_review(history, late if end == END else early, start, end, pairs[end])]
    print(pd.DataFrame(rows).round(4).to_string(index=False))
    if args.eves:
        history.update(review_snapshots(args.eves, args.freeze_eves, dates=REVIEW_EVES.values()))
        decomposed = [decompose_review(history, start, end, pairs[end]) for start, end in windows]
        print("\nEvent-day versus month-long net ETF allocation using the same marks and capitalization:")
        print(pd.DataFrame(decomposed).round(4).to_string(index=False))


if __name__ == "__main__":
    main()
