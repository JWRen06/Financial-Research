"""Fit random negative controls to historical ETF reallocations."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
import pandas as pd

from audit_etf_overlap import (
    FACTORS,
    HISTORY_API,
    PRODUCTS,
    allocation_changes,
    historical_equity,
    holdings_matrix,
    load_inputs,
    verify_hashes,
)


WINDOWS = (("20260930", "20261030"), ("20261030", "20261130"))
REVIEW_WINDOWS = (("20260130", "20260227"), ("20260430", "20260529"), ("20260731", "20260831"))
SIGNALS = 14
SEED = 20261202


def review_snapshots(path, destination, dates=None):
    if dates is None:
        dates = tuple(date for window in REVIEW_WINDOWS for date in window)
    expected = {f"{date}-{ticker}.json" for date in dates for ticker in PRODUCTS}
    if path.is_dir():
        history = {name: (path / name).read_bytes() for name in sorted(expected)}
        provenance = {}
        for name, payload in history.items():
            date, ticker = Path(name).stem.split("-")
            product_id = PRODUCTS[ticker].split("/")[0]
            url = (f"{HISTORY_API}?appSubType=ISHARES&appType=PRODUCT_PAGE&component=holdings.all"
                   f"&locale=en_US&portfolioId={product_id}&targetSite=us-ishares&userType=individual"
                   f"&excludeContent=true&asOfDate={date}&includeConfig=true")
            provenance[name] = {"url": url, "sha256": sha256(payload).hexdigest()}
    else:
        with ZipFile(path) as archive:
            history = {name: archive.read(name) for name in sorted(expected)}
            provenance = json.loads(archive.read("provenance.json"))
        verify_hashes(history, {name: provenance[name]["sha256"] for name in history})
    for name, payload in history.items():
        date, ticker = Path(name).stem.split("-")
        historical_equity(payload, date, ticker)
    if destination:
        with ZipFile(destination, "x", ZIP_DEFLATED) as archive:
            for name, payload in history.items():
                archive.writestr(name, payload)
            archive.writestr("provenance.json", json.dumps(provenance, indent=2))
    return history


def allocation_inputs(history, start, end):
    old, new = (
        {ticker: historical_equity(history[f"{period}-{ticker}.json"], period, ticker)
         for ticker in PRODUCTS}
        for period in (start, end)
    )
    old_usd = holdings_matrix(old, "marketValue").fillna(0)
    new_usd = holdings_matrix(new, "marketValue").fillna(0)
    old_quotes = holdings_matrix(old, "unitPrice")
    new_quotes = holdings_matrix(new, "unitPrice")
    _, _, _, comparable = allocation_changes(old_usd, new_usd, old_quotes, new_quotes, 0.55, 1.80)
    keep = comparable.index
    prior_price = old_quotes.where(old_quotes > 0).median(axis=1).reindex(keep)
    old_ref, new_ref = (
        holdings_matrix(period, "unitsHeld").reindex(keep).fillna(0).mul(prior_price, axis=0)
        for period in (old, new)
    )
    if prior_price.isna().any() or (old_ref.to_numpy() < 0).any() or (new_ref.to_numpy() < 0).any():
        raise ValueError(f"Invalid reference valuations for {start}–{end}")
    old_weight = old_ref / old_ref.sum()
    delta_bps = 10_000 * (new_ref / new_ref.sum() - old_weight)
    benchmark = old["IWB"][["sectorName", "marketValue"]].rename(columns={"marketValue": "proxy_size"})
    return old_weight, delta_bps, prior_price, benchmark


def cohort(inputs, ticker):
    weights, target, price, benchmark = inputs
    table = pd.DataFrame({"prior_bps": weights[ticker] * 10_000,
                          "delta_bps": target[ticker], "price": price})
    table = table.join(benchmark, how="inner").dropna()
    table = table.loc[table["prior_bps"].gt(0) & table["sectorName"].ne("")].sort_index()
    return table


def design(table):
    sector, _ = pd.factorize(table["sectorName"], sort=True)
    raw = np.column_stack([np.log(table["proxy_size"]), np.log(table["price"]),
                           table["prior_bps"]])
    controls = np.column_stack([np.ones(len(table)), (raw - raw.mean(0)) / raw.std(0)])
    indicators = np.eye(sector.max() + 1)[sector, 1:]
    return controls, indicators, sector, table["delta_bps"].to_numpy()


def stock_folds(sector, rng):
    order = np.concatenate([rng.permutation(np.flatnonzero(sector == group))
                            for group in np.unique(sector)])
    labels = np.empty(len(order), dtype=int)
    labels[order] = np.arange(len(order)) % 5
    return labels


def squared_error(x, y):
    residual = y - x @ np.linalg.lstsq(x, y, rcond=None)[0]
    return residual @ residual


def heldout_error(x, y, folds):
    total = 0.0
    for group in np.unique(folds):
        test = folds == group
        fit = np.linalg.lstsq(x[~test], y[~test], rcond=None)[0]
        error = y[test] - x[test] @ fit
        total += error @ error
    return total


def temporal_error(train, test, y_train, y_test):
    fit = np.linalg.lstsq(train, y_train, rcond=None)[0]
    residual = y_test - test @ fit
    return residual @ residual


def temporal_placebos(cohorts, test_end, repeat):
    rng = np.random.default_rng(SEED + 1)
    for ticker in FACTORS:
        training = pd.concat([table for (end, symbol), table in cohorts.items() if end < test_end and symbol == ticker])
        testing = cohorts[(test_end, ticker)]
        combined = pd.concat([training, testing])
        before = len(training)
        # Stock IDs and sector labels index shared placebo draws across dates.
        # Controls in the regression are measured at the start of each window.
        stock, _ = pd.factorize(combined.index, sort=True)
        sector, _ = pd.factorize(combined["sectorName"], sort=True)
        sectors = np.eye(sector.max() + 1)[sector, 1:]
        x = np.column_stack([np.ones(len(combined)), np.log(combined["proxy_size"]),
                             np.log(combined["price"]), combined["prior_bps"]])
        y = combined["delta_bps"].to_numpy()
        all_designs = {"baseline": x, "sector baseline": np.column_stack([x, sectors])}
        def score(design_matrix):
            return temporal_error(design_matrix[:before], design_matrix[before:], y[:before], y[before:])
        base_errors = {name: score(value) for name, value in all_designs.items()}
        denominators = np.array([base_errors["baseline"]] * 3 + [base_errors["sector baseline"]])
        if (denominators <= 0).any():
            raise ValueError(f"{ticker} has a degenerate temporal comparison")
        gains = []
        for _ in range(repeat):
            independent = rng.normal(size=(stock.max() + 1, SIGNALS))[stock]
            group = rng.normal(size=(sector.max() + 1, SIGNALS))[sector] + 0.25 * independent
            models = (base_errors["sector baseline"], score(np.column_stack([x, independent])),
                      score(np.column_stack([x, group])),
                      score(np.column_stack([all_designs["sector baseline"], group])))
            gains.append(100 * (1 - np.array(models) / denominators))
        print(ticker, before, len(testing), "seen IDs", len(set(testing.index) & set(training.index)),
              "sector / random / correlated / correlated with sector:",
              *np.round(np.median(gains, axis=0), 2))


def run_cohort(table, size, repeat, rng):
    for _ in range(repeat):
        selected = table if size == len(table) else table.iloc[rng.choice(len(table), size, replace=False)].sort_index()
        x, sector_indicators, sectors, y = design(selected)
        xs = np.column_stack([x, sector_indicators])
        stocks = stock_folds(sectors, rng)
        base_in = squared_error(x, y)
        base_stock = heldout_error(x, y, stocks)
        base_sector = heldout_error(x, y, sectors) if size == len(table) else np.nan
        base_explicit = heldout_error(xs, y, stocks)
        if min(base_in, base_stock, base_explicit) <= 0:
            raise ValueError("A placebo cohort has a degenerate reference error")
        independent = rng.normal(size=(size, SIGNALS))
        group_component = rng.normal(size=(sectors.max() + 1, SIGNALS))[sectors]
        for family, proxy in (("independent", independent),
                              ("sector correlated", group_component + 0.25 * independent)):
            augmented = np.column_stack([x, proxy])
            within_sectors = np.column_stack([xs, proxy])
            yield {
                "type": family,
                "in": 1 - squared_error(augmented, y) / base_in,
                "stock": 1 - heldout_error(augmented, y, stocks) / base_stock,
                "sector": 1 - heldout_error(augmented, y, sectors) / base_sector if np.isfinite(base_sector) else np.nan,
                "stock_with_sector_controls": 1 - heldout_error(within_sectors, y, stocks) / base_explicit,
                "iid_null_in": SIGNALS / (size - x.shape[1]),
            }


def display(results):
    measures = ("in", "stock", "sector", "stock_with_sector_controls")
    rows = []
    for (size, family), frame in results.groupby(["size", "type"], sort=False):
        summary = {"size": size, "type": family, "draws": len(frame),
                   "iid_null": frame["iid_null_in"].mean() * 100}
        for measure in measures:
            values = frame[measure].dropna()
            summary[f"{measure} mean"] = values.mean() * 100
            summary[f"{measure} median"] = values.median() * 100
            summary[f"{measure} >0"] = values.gt(0).mean() * 100
        rows.append(summary)
    print(pd.DataFrame(rows).round(2).to_string(index=False))
    print("\nFull samples, median percent improvement across placebo draws:")
    medians = results.loc[results["size"].eq("full")].groupby(["end", "fund", "type"])[list(measures)].median()
    print((100 * medians).round(2).to_string())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("issuer_archive", type=Path)
    parser.add_argument("--repeat", type=int, default=120)
    parser.add_argument("--review-source", type=Path, help="Additional review windows as a source directory or ZIP")
    parser.add_argument("--freeze-review", type=Path, help="Write a compact ZIP of the additional review windows")
    args = parser.parse_args()
    if args.repeat < 1:
        parser.error("--repeat must be positive")
    if args.freeze_review and not args.review_source:
        parser.error("--freeze-review needs --review-source")
    _, _, history, _ = load_inputs(args.issuer_archive)
    rng = np.random.default_rng(SEED)
    results = []
    cohorts = {}
    windows = WINDOWS
    if args.review_source:
        history.update(review_snapshots(args.review_source, args.freeze_review))
        windows += REVIEW_WINDOWS
    for start, end in windows:
        inputs = allocation_inputs(history, start, end)
        for ticker in FACTORS:
            table = cohort(inputs, ticker)
            if len(table) <= 50:
                raise ValueError(f"{ticker} {start} requires more than 50 stocks, found {len(table)}")
            cohorts[(end, ticker)] = table
            print(start, end, ticker, len(table), table["sectorName"].nunique(),
                  round(float(table["delta_bps"].abs().sum()) / 200, 4), flush=True)
            for label, size in [("50", 50), ("100", 100), ("full", len(table))]:
                if label != "full" and size >= len(table):
                    continue
                for result in run_cohort(table, size, args.repeat, rng):
                    results.append({"end": end, "fund": ticker, "size": label, **result})
    results = pd.DataFrame(results)
    original = {end for _, end in WINDOWS}
    print("\nOriginal two windows:")
    display(results.loc[results["end"].isin(original)])
    if args.review_source:
        print("\nAdditional three review windows:")
        display(results.loc[~results["end"].isin(original)])
        print("\nTrain on February, May and August review months, test on November:")
        review_ends = {end for _, end in REVIEW_WINDOWS} | {"20261130"}
        temporal_placebos({key: table for key, table in cohorts.items() if key[0] in review_ends},
                          "20261130", args.repeat)


if __name__ == "__main__":
    main()
