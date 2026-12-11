"""Repeat the ETF placebo on the reported US large-cap equity slice of three 13Fs."""

import argparse
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
import pandas as pd

from audit_etf_overlap import HISTORY_API, cosine, historical_equity, load_inputs, verify_hashes
from audit_holdings_placebos import SEED, design, run_cohort


FILINGS = {
    "AQR": (1167557, (("000116755726000115", 3739, 218_373_976_700),
                      ("000116755726000226", 3900, 286_847_511_937),
                      ("000116755726000324", 4057, 337_406_348_561))),
    "TSI": (1179392, (("000089914026000547", 4546, 123_930_684_213),
                      ("000089914026000855", 5017, 138_117_670_065),
                      ("000089914026001341", 4830, 141_912_496_371))),
    "Citadel": (1423053, (("000110465926062477", 12857, 618_473_172_395),
                          ("000110465926104387", 13572, 875_011_794_337),
                          ("000110465926128228", 13843, 899_604_780_240))),
}
FIELDS = ("ticker", "issuer", "class", "cusip", "thousand_usd", "percent",
          "shares", "principal", "option")
QUARTER_END = {1: "20260331", 2: "20260630", 3: "20260930"}


def urls_and_counts(quarter_numbers):
    for manager, (cik, filings) in FILINGS.items():
        for quarter in quarter_numbers:
            accession, rows, sec_value = filings[quarter - 1]
            number = f"{accession[:10]}-{accession[10:12]}-{accession[12:]}"
            yield f"{manager}-Q{quarter}.json", {
                "url": f"https://13f.info/data/13f/{accession}",
                "filing_index": f"https://www.sec.gov/Archives/edgar/data/{cik}/{accession}/{number}-index.html",
                "entries_grouped_in_mirror": rows,
                "sec_cover_total_usd": sec_value,
            }
    for quarter in quarter_numbers[:-1]:
        date = QUARTER_END[quarter]
        yield f"IWB-{date}.json", {"url": (f"{HISTORY_API}?appSubType=ISHARES&appType=PRODUCT_PAGE&component=holdings.all"
                                          f"&locale=en_US&portfolioId=239707&targetSite=us-ishares&userType=individual"
                                          f"&excludeContent=true&asOfDate={date}&includeConfig=true")}


def inputs(source, quarter_numbers):
    manifest = dict(urls_and_counts(quarter_numbers))
    if source.is_dir():
        raw = {name: (source / name).read_bytes() for name in manifest}
        for name, payload in raw.items():
            manifest[name]["sha256"] = sha256(payload).hexdigest()
    else:
        with ZipFile(source) as archive:
            provenance = json.loads(archive.read("provenance.json"))
            raw = {name: archive.read(name) for name in manifest}
        verify_hashes(raw, {name: provenance[name]["sha256"] for name in raw})
        for name in manifest:
            manifest[name]["sha256"] = provenance[name]["sha256"]
    return raw, manifest


def positions(raw, expected, sec_value):
    data = json.loads(raw)["data"]
    if len(data) != expected or any(len(row) != len(FIELDS) for row in data):
        raise ValueError("Unexpected number or structure of 13F position rows")
    frame = pd.DataFrame(data, columns=FIELDS)
    value_gap = 1000 * frame["thousand_usd"].sum() - sec_value
    if abs(value_gap) > expected * 1000:
        raise ValueError("Mirror valuation does not reconcile with SEC within rounding tolerance")
    print("COVER CHECK", expected, sec_value, int(value_gap))
    shares = frame.loc[frame["option"].isna() & frame["principal"].isna() &
                       frame["shares"].gt(0) & frame["cusip"].str.fullmatch(r"[A-Z0-9]{9}", na=False)]
    return shares.groupby("cusip")[["shares", "thousand_usd"]].sum()


def benchmark(start, end, start_date, end_date):
    frames = {}
    for date, raw in ((start_date, start), (end_date, end)):
        frame = historical_equity(raw, date, "IWB")
        frame["cusip"] = frame["cusip"].str.strip().str.upper()
        frame = frame.loc[frame["cusip"].str.fullmatch(r"[A-Z0-9]{9}", na=False)]
        if frame["cusip"].duplicated().any():
            raise ValueError("Ambiguous benchmark CUSIP")
        frames[date] = frame.set_index("cusip")
    table = frames[start_date][["unitPrice", "sectorName", "marketValue", "ticker"]].rename(
        columns={"unitPrice": "price", "marketValue": "proxy_size"})
    return table.join(frames[end_date]["unitPrice"].rename("endPrice"), how="inner").sort_index()


def aligned_samples(bench, reports, lower, upper, price_tolerance=0.02):
    frame = bench.loc[(bench["endPrice"] / bench["price"]).between(lower, upper)].copy()
    shares = {}
    usable = pd.Series(True, index=frame.index)
    for manager, quarters in reports.items():
        stock = pd.DataFrame(index=frame.index)
        for quarter, price_col in zip(sorted(quarters), ("price", "endPrice"), strict=True):
            reported = quarters[quarter].reindex(frame.index)
            stock[quarter] = reported["shares"].fillna(0)
            implied = reported["thousand_usd"] * 1000 / reported["shares"]
            agrees = (implied / frame[price_col] - 1).abs().le(price_tolerance)
            # Vendor values are in rounded thousands. For smaller positions
            # allow two thousand dollars of aggregate value rounding.
            rounding = (reported["thousand_usd"] * 1000 -
                        reported["shares"] * frame[price_col]).abs().le(2_000)
            discrepant = stock[quarter].gt(0) & ~(agrees | rounding)
            usable &= ~discrepant
            print("PRICE CHECK", lower, upper, manager, quarter,
                  int(stock[quarter].gt(0).sum()), int(discrepant.sum()))
        shares[manager] = stock
    frame = frame.loc[usable].drop(columns="endPrice")
    print("UNIVERSE", lower, upper, len(frame), "price mismatches excluded", int((~usable).sum()))
    samples = {}
    for manager, stock in shares.items():
        usd = stock.loc[frame.index].mul(frame["price"], axis=0)
        weight = usd.div(usd.sum(axis=0), axis=1)
        old_weight, new_weight = weight.to_numpy().T
        sample = frame.assign(prior_bps=10_000 * old_weight,
                              delta_bps=10_000 * (new_weight - old_weight))
        samples[manager] = sample
        print("PORTFOLIO", manager, "prior positive", int(sample["prior_bps"].gt(0).sum()),
              "half absolute reallocation (%)", round(float(sample["delta_bps"].abs().sum() / 200), 3))
    return samples


def common_ids(samples, ids):
    restricted = {}
    for manager, sample in samples.items():
        rows = sample.loc[ids]
        old = rows["prior_bps"]
        new = old + rows["delta_bps"]
        prior_bps = 10_000 * old / old.sum()
        restricted[manager] = rows.assign(prior_bps=prior_bps,
                                          delta_bps=10_000 * new / new.sum() - prior_bps)
    return restricted


def residuals(sample):
    x, sectors, industry, y = design(sample)
    controls = np.column_stack([x, sectors])
    residual = y - controls @ np.linalg.lstsq(controls, y, rcond=None)[0]
    return y, residual, industry


def pair_overlap(samples):
    rng = np.random.default_rng(SEED + 3)
    for left, right in combinations(samples, 2):
        a, b = samples[left], samples[right]
        y_a, a_res, sector_codes = residuals(a)
        y_b, b_res, _ = residuals(b)
        sign = (np.sign(y_a) == np.sign(y_b))[(y_a != 0) & (y_b != 0)]
        blocks = []
        proxy_size = a["proxy_size"].to_numpy()
        for group in np.unique(sector_codes):
            indexes = np.flatnonzero(sector_codes == group)
            ordered = indexes[np.argsort(proxy_size[indexes])]
            blocks.extend(np.array_split(ordered, min(4, len(ordered))))
        null = []
        for _ in range(1999):
            perm = np.empty(len(a), dtype=int)
            for block in blocks:
                perm[block] = rng.permutation(block)
            null.append(cosine(a_res, b_res[perm]))
        print("PAIR", left, right, len(a), "raw cosine", round(cosine(y_a, y_b), 4),
              "controlled cosine", round(cosine(a_res, b_res), 4), "signed overlap", round(float(sign.mean()), 4),
              "permutation 95% reference", *np.round(np.quantile(null, (0.025, 0.975)), 4))


def tail_overlap(samples):
    for left, right in combinations(samples, 2):
        _, a, _ = residuals(samples[left])
        _, b, _ = residuals(samples[right])
        product = a * b
        magnitude = np.abs(product)
        strongest = np.argsort(-magnitude, kind="stable")[:10]
        remaining = np.ones(len(a), dtype=bool)
        remaining[strongest] = False
        ranks = pd.DataFrame({"left": a, "right": b}).rank()
        rank_correlation = float(np.corrcoef(ranks.to_numpy().T)[0, 1])
        signs = (np.sign(a) == np.sign(b))[(a != 0) & (b != 0)]
        clips = []
        for quantile in (0.99, 0.95):
            a_limit, b_limit = np.quantile(np.abs([a, b]), quantile, axis=1)
            clips.append(cosine(a.clip(-a_limit, a_limit), b.clip(-b_limit, b_limit)))
        print("TAIL", left, right, "all", round(cosine(a, b), 4),
              "1% clipped / 5% clipped", *np.round(clips, 4),
              "without top 10 / top 10 share of abs. product",
              round(cosine(a[remaining], b[remaining]), 4), round(float(magnitude[strongest].sum() / magnitude.sum()), 4),
              "rank / same sign", round(rank_correlation, 4), round(float(signs.mean()), 4),
              "three largest absolute products", *samples[left]["ticker"].iloc[strongest[:3]])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("issuer_archive", type=Path)
    parser.add_argument("--freeze", type=Path)
    parser.add_argument("--repeat", type=int, default=120)
    parser.add_argument("--earlier", action="store_true", help="Also compare March to June")
    args = parser.parse_args()
    if args.repeat < 1:
        parser.error("--repeat must be positive")
    quarter_numbers = (1, 2, 3) if args.earlier else (2, 3)
    raw, provenance = inputs(args.source, quarter_numbers)
    reports = {}
    for manager in FILINGS:
        reports[manager] = {}
        for quarter in quarter_numbers:
            name = f"{manager}-Q{quarter}.json"
            source = provenance[name]
            reports[manager][quarter] = positions(raw[name], source["entries_grouped_in_mirror"],
                                                   source["sec_cover_total_usd"])
    _, _, history, etf_sources = load_inputs(args.issuer_archive)
    end_date = QUARTER_END[3]
    before = QUARTER_END[2]
    filename = f"{end_date}-IWB.json"
    bench = benchmark(raw[f"IWB-{before}.json"], history[filename], before, end_date)
    if args.freeze:
        provenance["IWB end from issuer_archive"] = etf_sources["history"][filename]
        with ZipFile(args.freeze, "x", ZIP_DEFLATED) as archive:
            for name, payload in raw.items():
                archive.writestr(name, payload)
            archive.writestr("provenance.json", json.dumps(provenance, indent=2))
    current_reports = {key: {2: value[2], 3: value[3]} for key, value in reports.items()}
    print("June to September")
    main_samples = aligned_samples(bench, current_reports, 0.67, 1.50)
    pair_overlap(main_samples)
    pair_overlap(aligned_samples(bench, current_reports, 0.55, 1.80))
    print("Sensitivity when the price filter uses only the managers in the pair:")
    pair_overlap(aligned_samples(bench, {key: current_reports[key] for key in ("TSI", "Citadel")}, 0.67, 1.50))
    rng = np.random.default_rng(SEED + 2)
    metrics = ["in", "stock", "sector", "stock_with_sector_controls"]
    for manager, sample in main_samples.items():
        sample = sample.loc[sample["prior_bps"] > 0]
        draws = pd.DataFrame(run_cohort(sample, len(sample), args.repeat, rng))
        print(manager, len(sample), "observed rows")
        print((100 * draws.groupby("type")[metrics].median()).round(3).to_string())

    if args.earlier:
        start_date = QUARTER_END[1]
        early_bench = benchmark(raw[f"IWB-{start_date}.json"], raw[f"IWB-{before}.json"], start_date, before)
        early_reports = {key: {1: value[1], 2: value[2]} for key, value in reports.items()}
        print("March to June")
        early_samples = aligned_samples(early_bench, early_reports, 0.67, 1.50)
        pair_overlap(early_samples)
        ids = early_samples["AQR"].index.intersection(main_samples["AQR"].index).sort_values()
        early_common, main_common = common_ids(early_samples, ids), common_ids(main_samples, ids)
        print("March to June, common stocks passing in both quarters")
        pair_overlap(early_common)
        tail_overlap(early_common)
        print("June to September, common stocks passing in both quarters")
        pair_overlap(main_common)
        tail_overlap(main_common)
        print("Sensitivity to 5% disclosure price tolerance, March to June:")
        loose_early = aligned_samples(early_bench, early_reports, 0.67, 1.50, price_tolerance=0.05)
        print("Sensitivity to 5% disclosure price tolerance, June to September:")
        loose_main = aligned_samples(bench, current_reports, 0.67, 1.50, price_tolerance=0.05)
        loose_ids = loose_early["AQR"].index.intersection(loose_main["AQR"].index).sort_values()
        print("March to June, common stocks at 5% tolerance")
        pair_overlap(common_ids(loose_early, loose_ids))
        print("June to September, common stocks at 5% tolerance")
        pair_overlap(common_ids(loose_main, loose_ids))


if __name__ == "__main__":
    main()
