"""Compare public ETF equity weights with historical return comovement."""

import argparse
import csv
import hashlib
from html.parser import HTMLParser
from io import StringIO
from itertools import combinations
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
import pandas as pd


PRODUCTS = {
    "IVV": "239726/ishares-core-s-p-500-etf",
    "IWB": "239707/ishares-russell-1000-etf",
    "MTUM": "251614/ishares-msci-usa-momentum-factor-etf",
    "VLUE": "251616/ishares-msci-usa-value-factor-etf",
    "QUAL": "256101/ishares-msci-usa-quality-factor-etf",
    "USMV": "239695/ishares-msci-usa-min-vol-factor-etf",
    "LRGF": "272824/ishares-u-s-equity-factor-etf",
}
BENCHMARKS = ("IVV", "IWB")
FACTORS = tuple(symbol for symbol in PRODUCTS if symbol not in BENCHMARKS)
MSCI_FACTORS = ("MTUM", "VLUE", "QUAL", "USMV")
IDENTIFIERS = ["Ticker", "Exchange", "Market Currency"]
HISTORY_DATES = ("20251231", "20260930", "20261030", "20261130")
HISTORY_API = "https://www.ishares.com/varnish-api/blk-one01-product-data/product-data/api/v2/get-product-data"


class ProductChart(HTMLParser):
    chart = None

    def handle_starttag(self, tag, attrs):
        attributes = dict(attrs)
        if self.chart is None and attributes.get("componentkey") == "PerformanceV3":
            content = json.loads(attributes["componentprops"])
            self.chart = content["containersByNameMap"]["chart"]["dataPointsByNameMap"]


def extract_growth(html, symbol):
    parser = ProductChart()
    parser.feed(html.decode("utf-8-sig"))
    if parser.chart is None or parser.chart["ticker"]["value"] != symbol:
        raise ValueError(f"Missing or mismatched issuer return chart for {symbol}")
    points = parser.chart["performanceData"]
    return pd.DataFrame({"date": points["asOfDate"], "growth": points["value"]})


def load_inputs(source):
    if source.is_file():
        with ZipFile(source) as data:
            snapshots = {symbol: data.read(f"holdings/{symbol}.csv") for symbol in PRODUCTS}
            growth_files = {symbol: data.read(f"growth/{symbol}.csv") for symbol in PRODUCTS}
            manifest = json.loads(data.read("provenance.json"))
            histories = {name: data.read(f"history/{name}") for name in manifest["history"]}
        verify_hashes(snapshots, {s: v["holdings_sha256"] for s, v in manifest["products"].items()})
        verify_hashes(growth_files, {s: v["growth_csv_sha256"] for s, v in manifest["products"].items()})
        verify_hashes(histories, {name: v["sha256"] for name, v in manifest["history"].items()})
        growth = {symbol: pd.read_csv(StringIO(value.decode("utf-8"))) for symbol, value in growth_files.items()}
        return snapshots, growth, histories, manifest

    snapshots = {}
    growth = {}
    provenance = {"products": {}, "history": {}}
    for symbol, path in PRODUCTS.items():
        snapshots[symbol] = (source / f"{symbol}.csv").read_bytes()
        html = (source / f"{symbol}.html").read_bytes()
        growth[symbol] = extract_growth(html, symbol)
        product_url = f"https://www.ishares.com/us/products/{path}"
        provenance["products"][symbol] = {
            "growth_url": product_url,
            "growth_html_sha256": hashlib.sha256(html).hexdigest(),
            "growth_csv_sha256": hashlib.sha256(growth[symbol].to_csv(index=False).encode()).hexdigest(),
            "holdings_url": f"{product_url}/latest-holdings.csv?download=1",
            "holdings_sha256": hashlib.sha256(snapshots[symbol]).hexdigest(),
        }

    histories = {}
    historical_dir = source / "history"
    if historical_dir.is_dir():
        for date in HISTORY_DATES:
            for symbol, path in PRODUCTS.items():
                name = f"{date}-{symbol}.json"
                histories[name] = (historical_dir / name).read_bytes()
                product_id = path.split("/")[0]
                url = (f"{HISTORY_API}?appSubType=ISHARES&appType=PRODUCT_PAGE&component=holdings.all"
                       f"&locale=en_US&portfolioId={product_id}&targetSite=us-ishares&userType=individual"
                       f"&excludeContent=true&asOfDate={date}&includeConfig=true")
                provenance["history"][name] = {"url": url, "sha256": hashlib.sha256(histories[name]).hexdigest()}
    return snapshots, growth, histories, provenance


def verify_hashes(inputs, hashes):
    for name, payload in inputs.items():
        if hashlib.sha256(payload).hexdigest() != hashes[name]:
            raise ValueError(f"Input hash mismatch for {name}")


def freeze_inputs(freeze, snapshots, growth, histories, provenance):
    with ZipFile(freeze, "x", ZIP_DEFLATED) as data:
        for symbol in PRODUCTS:
            data.writestr(f"holdings/{symbol}.csv", snapshots[symbol])
            data.writestr(f"growth/{symbol}.csv", growth[symbol].to_csv(index=False))
        for name, payload in histories.items():
            data.writestr(f"history/{name}", payload)
        data.writestr("provenance.json", json.dumps(provenance, indent=2))


def equity_holdings(snapshot):
    lines = list(csv.reader(StringIO(snapshot.decode("utf-8-sig"))))
    asof = pd.to_datetime(next(row[1] for row in lines if row and row[0] == "Fund Holdings as of"),
                          format="%b %d, %Y")
    header = next(index for index, row in enumerate(lines) if row and row[0] == "Ticker")
    columns = lines[header]
    positions = pd.DataFrame([row for row in lines[header + 1:] if len(row) == len(columns)], columns=columns)
    equity = positions.loc[positions["Asset Class"].eq("Equity")].copy()
    equity["usd"] = pd.to_numeric(equity["Market Value"].str.replace(",", "", regex=False), errors="raise")
    equity = equity.loc[equity["usd"] > 0].copy()
    for identifier in IDENTIFIERS:
        equity[identifier] = equity[identifier].str.strip().str.upper()
    if not equity["Currency"].eq("USD").all() or equity.empty or equity["Ticker"].isin(["", "-"]).any():
        raise ValueError("Expected positive equity positions with ticker identifiers and USD market value")
    if equity.duplicated(IDENTIFIERS).any():
        raise ValueError("Equity security identifiers must be unique within each fund")
    equity["weight"] = equity["usd"] / equity["usd"].sum()
    return asof, equity.set_index(IDENTIFIERS)[["Name", "weight", "usd"]]


def historical_equity(snapshot, date, symbol):
    info = json.loads(snapshot)
    points = info["componentsByNameMap"]["holdings"]["containersByNameMap"]["all"]["dataPointsByNameMap"]
    if int(info["productId"]) != int(PRODUCTS[symbol].split("/")[0]) or points["asOfDate"]["value"] != int(date):
        raise ValueError(f"Historical data for {symbol} do not match requested date {date}")
    fields = ("ticker", "isin", "cusip", "assetClass", "unitPrice", "currencyCode", "unitsHeld", "sectorName", "exchange")
    value_field = "marketValue" if "marketValue" in points else "ceMarketValue"
    positions = pd.DataFrame({field: points[field]["value"] for field in fields})
    positions["marketValue"] = points[value_field]["value"]
    equity = positions.loc[positions["assetClass"].eq("Equity") & positions["marketValue"].gt(0)].copy()
    isin = equity["isin"].fillna("").str.strip().str.upper()
    cusip = equity["cusip"].fillna("").str.strip().str.upper()
    equity["id"] = isin.where(isin.str.fullmatch(r"[A-Z]{2}[A-Z0-9]{9}[0-9]"), cusip)
    if not equity["currencyCode"].eq("USD").all() or equity.empty or equity["id"].isin(["", "-"]).any():
        raise ValueError(f"Expected USD equity positions with security identifiers for {symbol} {date}")
    if equity["id"].duplicated().any():
        raise ValueError(f"Duplicate security identifiers for {symbol} {date}")
    return equity.set_index("id")


def holdings_matrix(portfolios, column):
    return pd.concat({symbol: values[column] for symbol, values in portfolios.items()}, axis=1)


def cosine(left, right):
    denominator = np.linalg.norm(left) * np.linalg.norm(right)
    return float(left @ right / denominator) if denominator > 0 else np.nan


def monthly_returns(growth):
    series = {}
    for symbol, values in growth.items():
        dates = pd.to_datetime(values["date"].astype(str), format="%Y%m%d")
        levels = pd.to_numeric(values["growth"], errors="raise").to_numpy()
        frame = pd.Series(levels, index=pd.DatetimeIndex(dates)).sort_index()
        if frame.index.has_duplicates or not (frame > 0).all():
            raise ValueError(f"Expected unique dates and positive index values for {symbol}")
        monthly = frame.groupby(frame.index.to_period("M")).last()
        series[symbol] = monthly
    aligned = pd.concat(series, axis=1).sort_index()
    full_index = pd.period_range(aligned.index.min(), aligned.index.max(), freq="M")
    return aligned.reindex(full_index).pct_change(fill_method=None)


def pair_table(weights, returns):
    by_benchmark = {}
    for benchmark in BENCHMARKS:
        active_weights = weights[list(FACTORS)].sub(weights[benchmark], axis=0)
        active_returns = returns[list(FACTORS)].sub(returns[benchmark], axis=0)
        market = np.column_stack((np.ones(len(returns)), returns[benchmark].to_numpy()))
        response = returns[list(FACTORS)].to_numpy()
        coefficients = np.linalg.lstsq(market, response, rcond=None)[0]
        residuals = pd.DataFrame(response - market @ coefficients, columns=FACTORS)
        by_benchmark[benchmark] = (active_weights, active_returns.corr(), residuals.corr())

    raw_return = returns.corr()
    records = []
    for left, right in combinations(FACTORS, 2):
        first = weights[left].to_numpy()
        second = weights[right].to_numpy()
        result = {
            "left": left, "right": right,
            "long_overlap": np.minimum(first, second).sum(),
            "raw_corr": raw_return.loc[left, right],
        }
        for benchmark, (active_weights, active_corr, residual_corr) in by_benchmark.items():
            a, b = active_weights[[left, right]].to_numpy().T
            result[f"active_{benchmark}"] = cosine(a, b)
            result[f"excess_{benchmark}"] = active_corr.loc[left, right]
            result[f"residual_{benchmark}"] = residual_corr.loc[left, right]
        records.append(result)
    return pd.DataFrame(records)


def print_historical_overlap(matrices):
    for date, usd in matrices.items():
        weights = usd.div(usd.sum(axis=0), axis=1)
        rows = []
        for left, right in combinations(FACTORS, 2):
            row = {"left": left, "right": right, "long_overlap": np.minimum(weights[left], weights[right]).sum()}
            for benchmark in BENCHMARKS:
                a = weights[left] - weights[benchmark]
                b = weights[right] - weights[benchmark]
                row[f"active_{benchmark}"] = cosine(a, b)
                row[f"shared_underweight_{benchmark}"] = (a * b)[(a < 0) & (b < 0)].sum() / (np.linalg.norm(a) * np.linalg.norm(b))
            rows.append(row)
        print(f"\nIssuer security-ID holdings {date}, {len(usd)} securities:")
        print(pd.DataFrame(rows).round(5).to_string(index=False))


def allocation_changes(previous, current, previous_quotes, current_quotes, lower, upper):
    def price(frame):
        valid = frame.where(frame > 0)
        mid = valid.median(axis=1)
        spread = (valid.max(axis=1) - valid.min(axis=1)) / mid
        return mid.where(spread <= 0.005)

    relative_prices = price(current_quotes) / price(previous_quotes)
    observed = relative_prices[relative_prices.between(lower, upper)]
    old_usd = previous.reindex(observed.index, fill_value=0.0)
    new_usd = current.reindex(observed.index, fill_value=0.0)
    coverage = pd.DataFrame({"previous": old_usd.sum() / previous.sum(), "current": new_usd.sum() / current.sum()})
    drift = old_usd.mul(observed, axis=0)
    delta = new_usd.div(new_usd.sum(), axis=1) - drift.div(drift.sum(), axis=1)
    shares = delta.abs().sum() / 2
    rows = []
    for left, right in combinations(FACTORS, 2):
        a, b = delta[[left, right]].to_numpy().T
        same_direction = np.sign(a) * np.sign(b) > 0
        minimum_turnover = min(shares[left], shares[right])
        rows.append({"left": left, "right": right, "change_cosine": cosine(a, b),
                     "same_direction_share": np.minimum(abs(a), abs(b))[same_direction].sum() / (2 * minimum_turnover)
                     if minimum_turnover > 0 else np.nan})
    return coverage, shares, pd.DataFrame(rows), delta


def aggregate_allocation(delta, capital):
    changes = delta[list(MSCI_FACTORS)].mul(capital[list(MSCI_FACTORS)], axis=1)
    gross = changes.abs().sum(axis=1)
    net = changes.sum(axis=1)
    return pd.DataFrame({"gross": gross, "net": net, "canceled": gross - net.abs()})


def print_aggregate_allocation(delta, previous, current, portfolios):
    ticker = holdings_matrix(portfolios, "ticker").bfill(axis=1).iloc[:, 0]
    for label, usd in (("previous", previous), ("current", current)):
        capital = usd.reindex(delta.index, fill_value=0.0).sum()
        securities = aggregate_allocation(delta, capital)
        all_gross = securities["gross"].sum()
        all_canceled = securities["canceled"].sum()
        rank = securities["net"].abs().nlargest(10).index
        top_share = securities.loc[rank, "net"].abs().sum() / securities["net"].abs().sum()
        print(f"Four MSCI ETFs, {label} equity capital scaling: gross={all_gross/1e9:.5f} USD bn, "
              f"net abs={(all_gross - all_canceled)/1e9:.5f} USD bn, canceled={all_canceled/all_gross:.5%}, "
              f"top 10 share={top_share:.5%}")
        if label == "previous":
            view = securities.loc[rank].mul(1e-6).assign(ticker=ticker.reindex(rank))
            print(view[["ticker", "net", "gross", "canceled"]].round(3).to_string())


def print_history(histories, latest_csv):
    reports = {
        date: {symbol: historical_equity(histories[f"{date}-{symbol}.json"], date, symbol) for symbol in PRODUCTS}
        for date in HISTORY_DATES
    }
    usd = {date: holdings_matrix(data, "marketValue").fillna(0.0) for date, data in reports.items()}
    quotes = {date: holdings_matrix(data, "unitPrice") for date, data in reports.items()}
    latest = max(reports)
    print("\nLatest issuer JSON minus same-day CSV (positive equity positions, USD):")
    print(pd.DataFrame({"rows": {s: len(reports[latest][s]) - len(latest_csv[s]) for s in PRODUCTS},
                        "usd": usd[latest].sum() - pd.Series({s: latest_csv[s]["usd"].sum() for s in PRODUCTS})}).round(2).to_string())
    print_historical_overlap(usd)
    for first, second in zip(HISTORY_DATES[:-1], HISTORY_DATES[1:], strict=True):
        elapsed = pd.Period(pd.to_datetime(second, format="%Y%m%d"), freq="M").ordinal - pd.Period(
            pd.to_datetime(first, format="%Y%m%d"), freq="M").ordinal
        if elapsed == 1:
            for lower, upper in ((0.55, 1.8), (0.70, 1.43)):
                coverage, changes, results, delta = allocation_changes(
                    usd[first], usd[second], quotes[first], quotes[second], lower, upper)
                print(f"\nPrice-drift-adjusted equity allocation {first} to {second}; price ratio {lower} to {upper}:")
                print(coverage.assign(half_l1_change=changes).round(5).to_string())
                print(results.round(5).to_string(index=False))
                print_aggregate_allocation(delta, usd[first], usd[second], reports[second])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="Issuer CSV/HTML directory or frozen zip from --freeze")
    parser.add_argument("--freeze", type=Path, help="Save input snapshots and extracted issuer index levels")
    parser.add_argument("--end", default="2026-10", help="Last month retained from the chart")
    args = parser.parse_args()
    if args.freeze and not args.source.is_dir():
        parser.error("--freeze requires a directory of issuer CSV and HTML files")
    snapshots, growth, histories, provenance = load_inputs(args.source)
    parsed = {symbol: equity_holdings(data) for symbol, data in snapshots.items()}
    dates = {date for date, _ in parsed.values()}
    if len(dates) != 1:
        raise ValueError(f"All portfolios must use one snapshot date, got {dates}")
    holdings = {symbol: equity for symbol, (_, equity) in parsed.items()}
    names = pd.concat({symbol: equity["Name"] for symbol, equity in holdings.items()}, axis=1)
    names_disagree = int((names.nunique(axis=1) > 1).sum())
    weights = pd.concat({symbol: equity["weight"] for symbol, equity in holdings.items()}, axis=1).fillna(0.0)
    print(f"Holdings date {next(iter(dates)).date()}; equity IDs {len(weights)}; discrepant issuer names {names_disagree}")
    print(pd.DataFrame({"equities": {s: len(h) for s, h in holdings.items()},
                        "usd_bn": {s: h["usd"].sum() / 1e9 for s, h in holdings.items()}}).round(4).to_string())
    returns = monthly_returns(growth)
    for length in (12, 36, 60):
        months = pd.period_range(end=args.end, periods=length, freq="M")
        sample = returns.reindex(months)
        if sample.isna().any().any():
            raise ValueError(f"Missing monthly returns in {months[0]} through {months[-1]}")
        print(f"\nReturns {months[0]} through {months[-1]} ({length} months):")
        print(pair_table(weights, sample).round(5).to_string(index=False))
    if histories:
        print_history(histories, holdings)
    if args.freeze:
        freeze_inputs(args.freeze, snapshots, growth, histories, provenance)


if __name__ == "__main__":
    main()
