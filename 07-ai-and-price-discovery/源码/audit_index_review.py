"""Compare the November 2026 MSCI review day with dates and stocks in a fixed sample."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
from urllib.parse import urlencode
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
import pandas as pd

from audit_etf_overlap import (
    PRODUCTS,
    aggregate_allocation,
    allocation_changes,
    historical_equity,
    holdings_matrix,
    load_inputs,
)


START = "20261030"
END = "20261130"
EVENT = pd.Timestamp("2026-11-30")
SHORT_SESSION = pd.Timestamp("2026-11-27")
HISTORY_FIRST = "2026-09-01"
SAMPLE_PER_SIDE = 12
SECTOR_ETFS = {
    "Information Technology": "XLK",
    "Energy": "XLE",
    "Health Care": "XLV",
    "Industrials": "XLI",
    "Communication": "XLC",
}
MARKET = "IWB"
RISK_CONTROLS = {MARKET, *SECTOR_ETFS.values()}
AUCTION_MINUTES = ("15:55:00", "15:56:00", "15:57:00", "15:58:00", "15:59:00", "16:00:00")
NYSE_CHARTS = "https://www.nyse.com/api/auction-charts"


def exposures(source):
    _, _, history, _ = load_inputs(source)
    return window_exposures(history, START, END)


def window_exposures(history, start, end, split_at=None):
    periods = (start, end) if split_at is None else (start, split_at, end)
    reports = {
        date: {symbol: historical_equity(history[f"{date}-{symbol}.json"], date, symbol) for symbol in PRODUCTS}
        for date in periods
    }
    old = reports[start]
    new = reports[end]
    previous = holdings_matrix(old, "marketValue").fillna(0.0)
    current = holdings_matrix(new, "marketValue").fillna(0.0)
    previous_quotes = holdings_matrix(old, "unitPrice")
    current_quotes = holdings_matrix(new, "unitPrice")
    _, _, _, portfolio_delta = allocation_changes(previous, current, previous_quotes, current_quotes, 0.55, 1.80)
    ids = portfolio_delta.index
    if split_at is not None:
        eve = reports[split_at]
        eve_value = holdings_matrix(eve, "marketValue").fillna(0.0)
        eve_quotes = holdings_matrix(eve, "unitPrice")
        _, _, _, eve_delta = allocation_changes(previous, eve_value, previous_quotes, eve_quotes, 0.55, 1.80)
        ids = ids.intersection(eve_delta.index)
        portfolio_delta = portfolio_delta.reindex(ids)
    prior_price = previous_quotes.where(previous_quotes > 0).median(axis=1).reindex(ids)
    if prior_price.isna().any():
        raise ValueError("A matched security lacks a reference price at the start of the window")
    previous_units = holdings_matrix(old, "unitsHeld").reindex(ids).fillna(0.0)
    current_units = holdings_matrix(new, "unitsHeld").reindex(ids).fillna(0.0)
    for units, usd in ((previous_units, previous), (current_units, current)):
        if ((units <= 0) & (usd.reindex(ids, fill_value=0.0) > 0)).any().any():
            raise ValueError("A matched positive position lacks a holding quantity")
    old_reference = previous_units.mul(prior_price, axis=0)
    new_reference = current_units.mul(prior_price, axis=0)
    capital = old_reference.sum()
    reference_delta = new_reference.div(new_reference.sum()) - old_reference.div(capital)
    allocation = aggregate_allocation(reference_delta, capital).rename(columns={"net": "prior_price_net"})
    allocation["current_price_net"] = aggregate_allocation(portfolio_delta, previous.reindex(ids).sum())["net"]
    if split_at is not None:
        eve_units = holdings_matrix(eve, "unitsHeld").reindex(ids).fillna(0.0)
        if ((eve_units <= 0) & (eve_value.reindex(ids, fill_value=0.0) > 0)).any().any():
            raise ValueError("A matched positive position on the review eve lacks a holding quantity")
        eve_reference = eve_units.mul(prior_price, axis=0)
        eve_weights = eve_reference.div(eve_reference.sum())
        eve_to_end = new_reference.div(new_reference.sum()) - eve_weights
        allocation["event_net"] = aggregate_allocation(eve_to_end, capital)["net"]
    metadata = old["IWB"][["ticker", "sectorName", "exchange", "marketValue"]].rename(columns={"marketValue": "iwb_usd"})
    full = allocation.join(metadata, how="inner")
    full["ticker"] = full["ticker"].str.upper()
    full["exchange"] = full["exchange"].str.upper()
    full = full.loc[full["ticker"].str.fullmatch(r"[A-Z]{1,5}") & full["exchange"].isin(["NYSE", "NASDAQ"])]
    if full["ticker"].duplicated().any():
        raise ValueError("Expected distinct chart symbols")
    return full.sort_index()


def match_sample(full):
    exposure = full["prior_price_net"]
    buys = full.loc[exposure > 0].nlargest(SAMPLE_PER_SIDE, "prior_price_net")
    sells = full.loc[exposure < 0].nsmallest(SAMPLE_PER_SIDE, "prior_price_net")
    if min(len(buys), len(sells)) < SAMPLE_PER_SIDE:
        raise ValueError("Insufficient exposures for symmetric sampling")
    targets = pd.concat([buys, sells]).assign(absolute=lambda x: x["prior_price_net"].abs())
    targets = targets.sort_values("absolute", ascending=False, kind="stable")
    controls = full.loc[(exposure.abs() <= 25e6) & (exposure.abs() <= 0.12 * full["iwb_usd"])]
    controls = controls.drop(index=targets.index, errors="ignore")

    pairs = []
    for row_id, target in targets.iterrows():
        comparable = controls.loc[(controls["exchange"] == target["exchange"]) & (controls["sectorName"] == target["sectorName"])]
        if comparable.empty:
            raise ValueError(f"No control in the same sector and exchange as {target['ticker']}")
        distance = np.log(comparable["iwb_usd"] / target["iwb_usd"]).abs()
        match_id = distance.idxmin()
        control = comparable.loc[match_id]
        pairs.append({"target": target["ticker"], "control": control["ticker"], "direction": int(np.sign(target["prior_price_net"])),
                      "exchange": target["exchange"], "sector": target["sectorName"], "target_id": row_id,
                      "net_usd_m": target["prior_price_net"] / 1e6, "net_current_prices_m": target["current_price_net"] / 1e6,
                      "control_usd_m": control["prior_price_net"] / 1e6, "size_ratio": float(np.exp(distance.loc[match_id]))})
        controls = controls.drop(index=match_id)
    return pd.DataFrame(pairs)


def parse_history(raw, symbol, end_date=EVENT, columns=("open", "close", "high", "low", "volume")):
    source = json.loads(raw)
    reply = source["data"]
    if reply["symbol"].upper() != symbol:
        raise ValueError(f"Historical reply did not match {symbol}")
    frame = pd.DataFrame(reply["tradesTable"]["rows"])
    frame["date"] = pd.to_datetime(frame["date"], format="%m/%d/%Y")
    frame = frame.set_index("date").sort_index()
    for column in columns:
        frame[column] = pd.to_numeric(frame[column].str.replace(r"[\$,]", "", regex=True), errors="raise")
    selected = frame[list(columns)]
    if frame.index.has_duplicates or not (selected > 0).all().all():
        raise ValueError(f"Nonpositive prices or volume, or duplicate dates for {symbol}")
    if end_date is not None and frame.index.max() != end_date:
        raise ValueError(f"History does not end on the requested date for {symbol}")
    return selected


def historical_panels(path, symbols, freeze):
    if path.is_dir():
        inputs = {symbol: (path / f"{symbol}.json").read_bytes() for symbol in symbols}
    else:
        with ZipFile(path) as archive:
            metadata = json.loads(archive.read("provenance.json"))
            inputs = {symbol: archive.read(f"nasdaq/{symbol}.json") for symbol in symbols}
        for symbol, raw in inputs.items():
            if sha256(raw).hexdigest() != metadata[symbol]["sha256"]:
                raise ValueError(f"Input hash mismatch for {symbol}")
    panels = {symbol: parse_history(raw, symbol) for symbol, raw in inputs.items()}
    if freeze:
        with ZipFile(freeze, "x", ZIP_DEFLATED) as archive:
            metadata = {}
            for symbol, raw in inputs.items():
                archive.writestr(f"nasdaq/{symbol}.json", raw)
                asset = "etf" if symbol in RISK_CONTROLS else "stocks"
                metadata[symbol] = {
                    "url": f"https://api.nasdaq.com/api/quote/{symbol}/historical?assetclass={asset}&fromdate={HISTORY_FIRST}"
                           f"&todate={EVENT.date()}&limit=120",
                    "sha256": sha256(raw).hexdigest(), "records": len(panels[symbol]),
                }
            archive.writestr("provenance.json", json.dumps(metadata, indent=2))
    return panels


def daily_metrics(histories):
    close = pd.concat({symbol: frame["close"] for symbol, frame in histories.items()}, axis=1)
    open_ = pd.concat({symbol: frame["open"] for symbol, frame in histories.items()}, axis=1)
    volume = pd.concat({symbol: frame["volume"] for symbol, frame in histories.items()}, axis=1)
    if any(panel.isna().any().any() for panel in (close, open_, volume)):
        raise ValueError("Expected the same trading calendar for all stocks")
    previous_close = close.shift(1)
    overnight = 1e4 * np.log(open_ / previous_close)
    intraday = 1e4 * np.log(close / open_)
    prior_full_volume = volume.drop(index=SHORT_SESSION).shift(1).rolling(20).median()
    return {"close": close, "turnover_usd": close * volume, "volume": volume / prior_full_volume,
            "overnight": overnight, "intraday": intraday, "close_close": overnight + intraday}


def pair_metric(panel, pairs):
    left = panel[pairs["target"]].to_numpy()
    right = panel[pairs["control"]].to_numpy()
    return pd.DataFrame(left - right, index=panel.index, columns=pairs["target"])


def risk_residual(panel, pairs):
    changes = pair_metric(panel, pairs)
    estimation_dates = panel.loc[:"2026-10-29"].dropna().index[-40:]
    if len(estimation_dates) != 40:
        raise ValueError("Expected 40 full historical sessions to fit sector and market effects")
    fit = {}
    for row in pairs.itertuples(index=False):
        sector = SECTOR_ETFS[row.sector]
        design = pd.DataFrame({"intercept": 1.0, "market": panel[MARKET], "sector_less_market": panel[sector] - panel[MARKET]})
        coefficients = np.linalg.lstsq(design.loc[estimation_dates], changes.loc[estimation_dates, row.target], rcond=None)[0]
        fit[row.target] = changes[row.target] - design @ coefficients
    return pd.DataFrame(fit)


def study_results(pairs, metrics):
    signed = {key: pair_metric(metrics[key], pairs).mul(pairs.set_index("target")["direction"], axis=1)
              for key in ("overnight", "intraday", "close_close")}
    volume = pair_metric(metrics["volume"], pairs)
    detail = pairs.copy().set_index("target")
    signs = detail["direction"]
    residual = {label: risk_residual(metrics[label], pairs).mul(signs, axis=1) for label in ("close_close", "intraday")}
    for label, daily in signed.items():
        detail[f"signed_{label}_bps"] = daily.loc[EVENT]
    detail["signed_market_sector_adjusted_close_bps"] = residual["close_close"].loc[EVENT]
    detail["volume_ratio_target"] = metrics["volume"].loc[EVENT, detail.index]
    detail["volume_ratio_control"] = metrics["volume"].loc[EVENT, detail["control"]].to_numpy()
    trailing_adv = metrics["turnover_usd"].drop(index=SHORT_SESSION).loc[:EVENT].iloc[-21:-1].median()
    detail["abs_flow_to_adv"] = detail["net_usd_m"].abs() * 1e6 / trailing_adv[detail.index]
    detail["abs_flow_to_event_turnover"] = detail["net_usd_m"].abs() * 1e6 / metrics["turnover_usd"].loc[EVENT, detail.index]
    prior_dates = signed["close_close"].drop(index=SHORT_SESSION).loc[:EVENT].index[-21:-1]
    summaries = []
    for name, selection in (("all", detail.index), ("buys", detail.index[detail["direction"] > 0]),
                            ("sells", detail.index[detail["direction"] < 0]),
                            ("size ratio <= 3", detail.index[detail["size_ratio"] <= 3])):
        series = pd.DataFrame({key: panel[selection].mean(axis=1) for key, panel in signed.items()})
        series["adjusted_close"] = residual["close_close"][selection].mean(axis=1)
        series["adjusted_intraday"] = residual["intraday"][selection].mean(axis=1)
        series["vol_ratio_difference"] = volume[selection].mean(axis=1)
        event = series.loc[EVENT]
        past = series.loc[prior_dates]
        row = {"sample": name, "n": len(selection), **event.to_dict(),
               "vol_ratio_target": detail.loc[selection, "volume_ratio_target"].mean(),
               "vol_ratio_control": detail.loc[selection, "volume_ratio_control"].mean(),
               "target_higher_volume_count": int((detail.loc[selection, "volume_ratio_target"] >
                                                   detail.loc[selection, "volume_ratio_control"]).sum()),
               "median_signed_close": detail.loc[selection, "signed_close_close_bps"].median(),
               "non_event_close_median": past["close_close"].median(),
               "non_event_close_min": past["close_close"].min(), "non_event_close_max": past["close_close"].max(),
               "rank_high_to_low": 1 + int((past["close_close"] > event["close_close"]).sum()),
               "rank_intraday": 1 + int((past["intraday"] > event["intraday"]).sum()),
               "rank_adjusted_close": 1 + int((past["adjusted_close"] > event["adjusted_close"]).sum()),
               "rank_volume_ratio_difference": 1 + int((past["vol_ratio_difference"] > event["vol_ratio_difference"]).sum()),
               "oct30_close": series.loc[pd.Timestamp("2026-10-30"), "close_close"],
               "nov19_to_27_close": series.loc["2026-11-19":"2026-11-27", "close_close"].sum(),
               "nov19_to_27_adjusted_close": series.loc["2026-11-19":"2026-11-27", "adjusted_close"].sum()}
        summaries.append(row)
    return detail, pd.DataFrame(summaries)


def parse_auction(raw, day, symbol):
    rows = json.loads(raw)
    stamps = tuple(f"{day.date()} {minute}" for minute in AUCTION_MINUTES)
    if (tuple(row["tradeDate"] for row in rows) != stamps or
            {row["symbol"] for row in rows} != {symbol} or {row["mic"] for row in rows} != {"XNYS"}):
        raise ValueError(f"Missing or mismatched NYSE chart for {symbol} on {day.date()}")
    volume, price = rows[-1]["quantity"], rows[-1]["price"]
    if (not isinstance(volume, int) or volume <= 0 or not np.isfinite(price) or price <= 0 or
            any(row["quantity"] != volume or row["price"] != price for row in rows)):
        raise ValueError(f"Invalid or inconsistent auction result for {symbol} on {day.date()}")
    records = {"auction_volume": volume, "auction_price": price}
    for stamp, row in zip(AUCTION_MINUTES, rows):
        paired = row["avgPairedQty"]
        if not isinstance(paired, int) or paired < 0:
            raise ValueError(f"Invalid paired quantity for {symbol} on {day.date()} at {stamp}")
        records[f"paired_{stamp[:5]}"] = paired
    for label, row in (("1555", rows[0]), ("1559", rows[-2])):
        reference = row["avgBookClearingPrice"]
        records[f"reference_{label}"] = reference
        records[f"price_move_{label}"] = 1e4 * np.log(price / reference) if reference and reference > 0 else np.nan
        records[f"imbalance_{label}"] = row["avgImbalanceQty"]
    return records


def auction_panels(source, symbols, dates, freeze):
    keys = [f"{day.date()}_{symbol}.json" for day in dates for symbol in symbols]
    if source.is_dir():
        raw = {key: (source / key).read_bytes() for key in keys}
    else:
        with ZipFile(source) as archive:
            provenance = json.loads(archive.read("provenance.json"))
            raw = {key: archive.read(key) for key in keys}
        if any(sha256(payload).hexdigest() != provenance[key]["sha256"] for key, payload in raw.items()):
            raise ValueError("A NYSE auction input failed its hash check")
    data = {symbol: pd.DataFrame([parse_auction(raw[f"{day.date()}_{symbol}.json"], day, symbol)
                                 for day in dates], index=dates) for symbol in symbols}
    if freeze:
        provenance = {}
        with ZipFile(freeze, "x", ZIP_DEFLATED) as archive:
            for day in dates:
                for symbol in symbols:
                    key = f"{day.date()}_{symbol}.json"
                    query = urlencode({"symbol": symbol, "tradeDate": day.strftime("%m-%d-%Y"),
                                       "auctionType": "closing"})
                    provenance[key] = {"url": f"{NYSE_CHARTS}?{query}", "sha256": sha256(raw[key]).hexdigest()}
                    archive.writestr(key, raw[key])
            archive.writestr("provenance.json", json.dumps(provenance, indent=2))
    return data


def study_auctions(pairs, histories, source, freeze):
    pairs = pairs.loc[pairs["exchange"] == "NYSE"].copy()
    symbols = sorted(set(pairs["target"]) | set(pairs["control"]))
    calendar = histories[symbols[0]].index
    dates = calendar[calendar < SHORT_SESSION][-20:].append(pd.DatetimeIndex([EVENT]))
    data = auction_panels(source, symbols, dates, freeze)
    panels = {field: pd.DataFrame({symbol: frame[field] for symbol, frame in data.items()})
              for field in data[symbols[0]].columns}
    daily_volume = pd.DataFrame({symbol: histories[symbol].loc[dates, "volume"] for symbol in symbols})
    daily_close = pd.DataFrame({symbol: histories[symbol].loc[dates, "close"] for symbol in symbols})
    auction_volume = panels["auction_volume"]
    outside_volume = daily_volume - auction_volume
    if not (outside_volume > 0).all().all():
        raise ValueError("NYSE auction volume should be a subset of consolidated volume")
    baseline = dates[:-1]
    auction_median = auction_volume.loc[baseline].median()
    mean_volume = daily_volume.loc[baseline].mean()
    auction_extra = (auction_volume - auction_volume.loc[baseline].mean()) / mean_volume
    outside_extra = (outside_volume - outside_volume.loc[baseline].mean()) / mean_volume
    np.testing.assert_allclose(auction_extra + outside_extra, daily_volume / mean_volume - 1, atol=1e-12)
    volume_metrics = {"auction_ratio": auction_volume / auction_median,
                      "non_auction_ratio": outside_volume / outside_volume.loc[baseline].median(),
                      "daily_ratio": daily_volume / daily_volume.loc[baseline].median(),
                      "auction_share_pp": 100 * auction_volume / daily_volume,
                      "auction_excess_common_scale_pp": 100 * auction_extra,
                      "non_auction_excess_common_scale_pp": 100 * outside_extra}
    signed_metrics = {**{f"price_move_{x}": panels[f"price_move_{x}"] for x in ("1555", "1559")},
                      **{f"imbalance_{x}_pct": 100 * panels[f"imbalance_{x}"] / auction_median for x in ("1555", "1559")}}
    signs = pairs.set_index("target")["direction"]
    differences = {key: pair_metric(panel, pairs) for key, panel in volume_metrics.items()}
    for key, panel in signed_metrics.items():
        differences[key] = pair_metric(panel, pairs).mul(signs, axis=1)
    price_gap = (panels["auction_price"] - daily_close).abs()
    print(f"NYSE sample: {len(pairs)} pairs; {len(dates)} sessions; {len(dates) * len(symbols)} complete charts.")
    print(f"NYSE auction prices differing by more than one cent from Nasdaq daily close: "
          f"{int((price_gap > 0.010001).sum().sum())}; maximum absolute difference {price_gap.max().max():.3f} USD.")
    daily_high = pd.DataFrame({symbol: histories[symbol].loc[dates, "high"] for symbol in symbols})
    daily_low = pd.DataFrame({symbol: histories[symbol].loc[dates, "low"] for symbol in symbols})
    for minute in ("1555", "1559"):
        indications = panels[f"reference_{minute}"]
        valid = indications.gt(0)
        outside_range = valid & (indications.gt(daily_high) | indications.lt(daily_low))
        print(f"{minute} indicative prices: {int((~valid).sum().sum())} zero or missing; "
              f"{int(outside_range.sum().sum())} positive values outside consolidated daily price range; "
              f"{int(outside_range.loc[EVENT].sum())} outside on the event day.")
    event_data = pairs.set_index("target")[["control", "direction", "size_ratio"]].copy()
    for key, frame in differences.items():
        event_data[key] = frame.loc[EVENT]
    print(event_data.round(4).to_string())
    groups = {"all": event_data.index, "size ratio <= 3": event_data.index[event_data["size_ratio"] <= 3]}
    summary = []
    for name, targets in groups.items():
        controls = event_data.loc[targets, "control"]
        auction_contributions = differences["auction_excess_common_scale_pp"].loc[EVENT, targets]
        total_contributions = auction_contributions + differences["non_auction_excess_common_scale_pp"].loc[EVENT, targets]
        total_gap = total_contributions.sum()
        if total_gap != 0:
            print(f"{name} fraction of the total volume gap associated with the auction: "
                  f"{auction_contributions.sum() / total_gap:.4%}.")
        omitted_totals = total_gap - total_contributions
        omitted_shares = (auction_contributions.sum() - auction_contributions) / omitted_totals.replace(0, np.nan)
        print(f"{name} leave-one-pair-out auction fraction range: {omitted_shares.min():.4%} to {omitted_shares.max():.4%}.")
        for label, frame in differences.items():
            complete = frame[targets].notna().all(axis=0)
            valid = targets[complete.to_numpy()]
            if valid.empty:
                continue
            means = frame[valid].mean(axis=1)
            daily = means.loc[EVENT]
            row = {"sample": name, "metric": label, "pairs": len(valid), "event": daily,
                   "rank": 1 + int(means.loc[baseline].gt(daily).sum()), "prior median": means.loc[baseline].median(),
                   "prior month-end": means.loc[pd.Timestamp(START)]}
            if label in volume_metrics:
                row["target"] = volume_metrics[label].loc[EVENT, targets].mean()
                row["control"] = volume_metrics[label].loc[EVENT, controls].mean()
            summary.append(row)
    print(pd.DataFrame(summary).round(4).to_string(index=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("holdings", type=Path, help="Frozen ETF holdings archive")
    parser.add_argument("--prices", type=Path, help="Directory of Nasdaq JSON files or frozen archive")
    parser.add_argument("--freeze", type=Path, help="Save checked Nasdaq inputs and provenance to a new zip")
    parser.add_argument("--symbols", action="store_true", help="Print only the selected stock symbols, one per line")
    parser.add_argument("--auctions", type=Path, help="Check NYSE closing charts in a directory or frozen archive")
    parser.add_argument("--freeze-auctions", type=Path, help="Save checked NYSE chart inputs to a new zip")
    args = parser.parse_args()
    if args.freeze and (not args.prices or not args.prices.is_dir()):
        parser.error("--freeze requires an input directory of Nasdaq history")
    if args.auctions and (not args.prices or args.symbols):
        parser.error("--auctions requires --prices, without --symbols")
    if args.freeze_auctions and (not args.auctions or not args.auctions.is_dir()):
        parser.error("--freeze-auctions requires an input directory of NYSE auction charts")
    sample = exposures(args.holdings)
    pairs = match_sample(sample)
    symbols = sorted(set(pairs["target"]) | set(pairs["control"]))
    if args.symbols:
        print("\n".join(symbols))
    elif args.prices:
        histories = historical_panels(args.prices, sorted({*symbols, *RISK_CONTROLS}), args.freeze)
        if args.auctions:
            study_auctions(pairs, histories, args.auctions, args.freeze_auctions)
            return
        detail, summary = study_results(pairs, daily_metrics(histories))
        print(f"Eligible universe: {len(sample)} stocks; median target-to-control size distance: {pairs['size_ratio'].median():.3f}x")
        print(f"Median and range of sample net allocation divided by typical daily dollar volume: "
              f"{detail['abs_flow_to_adv'].median():.5f}, {detail['abs_flow_to_adv'].min():.5f} to {detail['abs_flow_to_adv'].max():.5f}")
        event_turnover = detail["abs_flow_to_event_turnover"]
        print(f"Median and range of allocation divided by event-day dollar volume proxy: "
              f"{event_turnover.median():.5f}, {event_turnover.min():.5f} to {event_turnover.max():.5f}")
        print(f"All {len(histories)} Nasdaq source symbols cover {len(next(iter(histories.values())))} common trading sessions.")
        print("Stock-level comparisons:")
        print(detail.round(4).to_string())
        print("\nEvent and non-event days (log-return differences in bps):")
        print(summary.round(4).to_string(index=False))
    else:
        print(pairs.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
