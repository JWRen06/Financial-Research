"""Compare lagged ETF hedges using published closes and cash distributions."""

import argparse
import hashlib
import json
from datetime import datetime
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np

from audit_managed_futures_overlap import ARCHIVE, END, TRAIN_END, load_levels


SOURCE = {
    f"nasdaq-{ticker}-close.json": (
        f"https://api.nasdaq.com/api/quote/{ticker}/historical?assetclass=etf"
        f"&fromdate=2022-03-07&todate={END}&limit=2000"
    ) for ticker in ("CTA", "DBMF")
}
DBMF_PRICE_CHART = "https://www.imgp.com/us/fund/US53700T8273/"
CLOSE_ARCHIVE = ARCHIVE.with_name("管理期货ETF收盘价对冲归档_2026-12-05.zip")
TEST_START_TRADE = "2024-01-02"


def archive_closes(directory, output):
    files = {name: (directory / name).read_bytes() for name in SOURCE}
    html = (directory / "dbmf.html").read_bytes()
    source = html.decode("utf-8-sig")
    label = '"benchmark":"iMGP DBi Managed Futures Strategy ETF (Price)","benchmark_index_id":"104"'
    assert label in source
    rows, _ = json.JSONDecoder().raw_decode(source.split("const fund_line_chart = ", 1)[1])
    files["dbmf-market-total-return.json"] = json.dumps([
        row for row in rows if row["benchmark_index_id"] == "104"
    ], separators=(",", ":")).encode()
    manifest = {
        "sources": {**SOURCE, "dbmf-market-total-return.json": DBMF_PRICE_CHART},
        "full_dbmf_html_sha256": hashlib.sha256(html).hexdigest(), "retrieved": "2026-12-05",
        "sha256": {name: hashlib.sha256(data).hexdigest() for name, data in files.items()},
    }
    with ZipFile(output, "w", ZIP_DEFLATED) as snap:
        for name, data in files.items():
            snap.writestr(name, data)
        snap.writestr("manifest.json", json.dumps(manifest, indent=2))


def nasdaq_closes(blob, ticker):
    response = json.loads(blob)
    assert response["status"]["rCode"] == 200
    data = response["data"]
    assert data["symbol"] == ticker
    rows = data["tradesTable"]["rows"]
    closes = {
        datetime.strptime(row["date"], "%m/%d/%Y").date().isoformat(): float(row["close"].replace(",", ""))
        for row in rows
    }
    assert len(closes) == len(rows) == data["totalRecords"] and all(price > 0 for price in closes.values())
    return closes


def market_returns(nav_archive, close_archive):
    nav_dates, levels, _ = load_levels(nav_archive)
    with ZipFile(nav_archive) as z:
        distributions = {row["date"]: float(row["value"]) for row in json.loads(z.read("cta-distributions.json"))}
    with ZipFile(close_archive) as z:
        hashes = json.loads(z.read("manifest.json"))["sha256"]
        for name, sha in hashes.items():
            assert hashlib.sha256(z.read(name)).hexdigest() == sha, name
        long_close = nasdaq_closes(z.read("nasdaq-CTA-close.json"), "CTA")
        short_close = nasdaq_closes(z.read("nasdaq-DBMF-close.json"), "DBMF")
        dbmf_total = {
            row["value_date"][:10]: float(row["benchmark_value_base100"])
            for row in json.loads(z.read("dbmf-market-total-return.json"))
        }
    matched = np.array([d in long_close and d in short_close and d in dbmf_total for d in nav_dates])
    dates = nav_dates[matched]
    marks = np.array([(long_close[d], short_close[d], dbmf_total[d]) for d in dates])
    raw = marks[1:, :2] / marks[:-1, :2] - 1
    dbmf_chart_return = marks[1:, 2] / marks[:-1, 2] - 1
    cta_gross = np.array([sum(v for d, v in distributions.items() if left < d <= right)
                          for left, right in zip(dates[:-1], dates[1:])])
    implied_cash = (dbmf_chart_return - raw[:, 1]) * marks[:-1, 1]
    assert implied_cash.min() >= -0.0002
    # The issuer's adjusted and Nasdaq unadjusted return differ on payout dates and at sub-cent rounding precision.
    dbmf_gross = np.round(np.where(implied_cash > 0.001, implied_cash, 0.0), 4)
    assert np.max(np.abs(implied_cash - dbmf_gross)) <= 0.0002
    assert dict(zip(dates[1:], dbmf_gross))["2022-12-28"] == 2.2474
    gross = raw + np.column_stack([cta_gross, dbmf_gross]) / marks[:-1, :2]
    factor = levels[matched, 2]
    expected = {"CTA": 0.1277, "DBMF": 0.0675}
    q3 = (dates[1:] > "2026-06-30") & (dates[1:] <= "2026-09-30")
    calculated = (1 + gross[q3]).prod(axis=0) - 1
    checks = {ticker: {"reconstructed": calculated[idx], "published": target,
                       "difference_bps": (calculated[idx] - target) * 10_000}
              for idx, (ticker, target) in enumerate(expected.items())}
    assert max(abs(x["difference_bps"]) for x in checks.values()) < 10
    exchange_dates = np.array(sorted(long_close.keys() & short_close.keys()))
    details = {
        "quarter_3_2026_crosschecks": checks,
        "nav_dates_without_both_closes": nav_dates[~matched].tolist(),
        "unavailable_factor_dates_with_both_closes": np.setdiff1d(exchange_dates, dates).tolist(),
        "dbmf_implied_distributions": {d: value for d, value in zip(dates[1:], dbmf_gross) if value > 0},
        "dbmf_max_non_distribution_adjustment_dollars": float(np.max(np.abs(implied_cash - dbmf_gross))),
    }
    return dates, raw, gross, factor[1:] / factor[:-1] - 1, details


def hedge_estimates(y, x, factor):
    sy, sx, sf = np.cov(np.vstack((y, x, factor)), ddof=1)
    b_y, b_x = sf[:2] / sf[2]
    minvar = sx[0] / sx[1]
    neutral = b_y / b_x
    penalty = sf[2]
    balanced = (sx[0] + penalty * b_x * b_y) / (sx[1] + penalty * b_x**2)
    assert min(minvar, neutral) - 1e-12 <= balanced <= max(minvar, neutral) + 1e-12
    return np.array([minvar, balanced, neutral])


def rolling_schedule(gross, factor, start, window, step, lag):
    path = np.empty((len(factor) - start, 3))
    estimate_dates = np.empty(len(path), dtype=int)
    clipped = np.zeros(3, dtype=int)
    for i in range(start, len(factor), step):
        # Return row j ends at close j+1, so a fit used at close i stops before row i-1 with lag=1.
        fit_end = i - lag
        fit = slice(fit_end - window, fit_end)
        assert fit.start >= 0 and fit_end <= i - 1
        estimate = hedge_estimates(gross[fit, 0], gross[fit, 1], factor[fit])
        cap = np.clip(estimate, 0, 2)
        clipped += estimate != cap
        out = slice(i - start, min(i - start + step, len(path)))
        path[out] = cap
        estimate_dates[out] = fit_end
    assert np.all(estimate_dates < np.arange(start, len(factor)))
    return path, clipped.tolist()


def pnl_with_turnover(raw, gross, hedge):
    long_turnover = np.r_[1, np.abs(raw[:-1, 0])]
    short_turnover = np.r_[hedge[0], np.abs(hedge[1:] - hedge[:-1] * (1 + raw[:-1, 1]))]
    long_turnover[-1] += 1 + raw[-1, 0]
    short_turnover[-1] += hedge[-1] * (1 + raw[-1, 1])
    pnl = gross[:, 0] - hedge * gross[:, 1]
    return pnl, long_turnover, short_turnover


def follow_inside_band(target, width):
    position = np.empty_like(target)
    position[0] = target[0]
    for i in range(1, len(position)):
        position[i] = np.clip(position[i - 1], max(0, target[i] - width), min(2, target[i] + width))
    return position


def portfolio_summary(pnl, factor, hedge, short_turn, long_turn, elapsed_days, base_variance):
    n = len(pnl)
    per_year = 365.25 / elapsed_days.sum()
    pnl_variance = pnl.var(ddof=1)
    beta = np.cov(pnl, factor, ddof=1)[0, 1] / np.var(factor, ddof=1)
    path_costs = {}
    for trade_bps in (0, 5, 15, 30):
        for borrow_bps in (0, 25, 100, 300):
            fees = (trade_bps * (short_turn + long_turn) + borrow_bps * hedge * elapsed_days / 365.25) / 10_000
            path_costs[f"trade{trade_bps}_borrow{borrow_bps}"] = float((pnl - fees).sum() * per_year)
    return {
        "N": n, "hedge_mean": hedge.mean(), "hedge_q05_q95": np.quantile(hedge, [0.05, 0.95]).tolist(),
        "annualized_vol": np.sqrt(252 * pnl_variance), "variance_reduction_vs_unhedged": 1 - pnl_variance / base_variance,
        "beta_to_sg": beta, "annual_long_turnover": long_turn.sum() * per_year,
        "annual_short_turnover": short_turn.sum() * per_year,
        "annual_arithmetic_pnl_by_scenario": path_costs,
    }


def paired_variance_differences(pnl_paths):
    specs = (
        ("w63_step21_lag1_minimum_variance", "unhedged"),
        ("w63_step21_lag1_minimum_variance", "frozen_minimum_variance"),
        ("w63_step21_lag1_minimum_variance", "w63_step1_lag1_minimum_variance"),
        ("w63_step21_lag1_minimum_variance", "w63_step21_lag1_index_beta_neutral"),
        ("calibrated_minimum_variance_band", "w63_step1_lag1_minimum_variance"),
        ("calibrated_minimum_variance_band", "w63_step21_lag1_minimum_variance"),
    )
    n = len(pnl_paths["unhedged"])
    names = {name for pair in specs for name in pair}
    response = {}
    for size in (5, 20):
        rng = np.random.default_rng(20261205)
        starts = rng.integers(n, size=(3000, (n + size - 1) // size))
        indices = ((starts[:, :, None] + np.arange(size)) % n).reshape(len(starts), -1)[:, :n]
        variances = {name: pnl_paths[name][indices].var(axis=1, ddof=1) for name in names}
        response[size] = {
            f"{a}_vs_{b}": np.quantile((variances[b] - variances[a]) / variances["unhedged"], [0.025, 0.975]).tolist()
            for a, b in specs
        }
    return response


def report(nav_archive, close_archive):
    dates, raw, gross, factor, checks = market_returns(nav_archive, close_archive)
    start = int(np.searchsorted(dates, TEST_START_TRADE))
    assert dates[start] == TEST_START_TRADE and dates[start - 1] == TRAIN_END
    static = hedge_estimates(gross[:start - 1, 0], gross[:start - 1, 1], factor[:start - 1])
    y, x, f = gross[start:, 0], gross[start:, 1], factor[start:]
    elapsed_days = np.diff(dates[start:].astype("datetime64[D]")).astype(int)
    base_variance = y.var(ddof=1)
    paths = {"unhedged": np.zeros(len(y)), "one_for_one": np.ones(len(y))}
    modes = ("minimum_variance", "penalized_beta", "index_beta_neutral")
    clips = {}
    for i, name in enumerate(modes):
        paths[f"frozen_{name}"] = np.full(len(y), np.clip(static[i], 0, 2))
    for window, step, lag in ((63, 1, 1), (63, 5, 1), (63, 21, 1), (126, 21, 1), (252, 21, 1), (63, 21, 2)):
        path, capped = rolling_schedule(gross, factor, start, window, step, lag)
        tag = f"w{window}_step{step}_lag{lag}"
        clips[tag] = capped
        for i, name in enumerate(modes):
            paths[f"{tag}_{name}"] = path[:, i]
    calibration_start = int(np.searchsorted(dates, "2023-01-03"))
    calibration_stop = start - 1
    fit_slice = slice(calibration_start, calibration_stop)
    historical_daily = rolling_schedule(gross[:calibration_stop], factor[:calibration_stop], calibration_start, 63, 1, 1)[0][:, 0]
    widths = (0.0, 0.025, 0.05, 0.1, 0.2, 0.3)
    historical_variances = {
        width: (gross[fit_slice, 0] - follow_inside_band(historical_daily, width) * gross[fit_slice, 1]).var(ddof=1)
        for width in widths
    }
    calibrated = min(widths, key=historical_variances.__getitem__)
    daily = paths["w63_step1_lag1_minimum_variance"]
    paths["calibrated_minimum_variance_band"] = follow_inside_band(daily, calibrated)
    assert np.array_equal(daily, follow_inside_band(daily, 0))
    outcomes = {}
    pnl_paths = {}
    for key, hedge in paths.items():
        pnl, long_turn, short_turn = pnl_with_turnover(raw[start:], gross[start:], hedge)
        pnl_paths[key] = pnl
        outcomes[key] = portfolio_summary(pnl, f, hedge, short_turn, long_turn, elapsed_days, base_variance)
    hindsight = hedge_estimates(y, x, f)
    for h in (0.0, 1.0, static[0], static[2]):
        q = np.var(y - h * x, ddof=1) - np.var(y - hindsight[0] * x, ddof=1)
        assert np.isclose(q, np.var(x, ddof=1) * (h - hindsight[0])**2, rtol=1e-12, atol=1e-14)
    return {
        "data_check": checks, "first_test_return_ends": str(dates[start + 1]), "last": str(dates[-1]),
        "initial_fit_returns": start - 1, "N": len(y), "static_raw_hedges": static.tolist(),
        "hedge_mode_order": modes, "unconstrained_hindsight_constant_hedges": hindsight.tolist(),
        "rolling_clipped_fit_counts": clips, "policies": outcomes,
        "exploratory_band_calibration": {
            "trade_start": str(dates[calibration_start]), "last_return_ends": str(dates[calibration_stop]),
            "N": len(historical_daily), "width": calibrated, "variances_by_width": historical_variances,
        },
        "paired_block_95_variance_difference_over_unhedged_variance": paired_variance_differences(pnl_paths),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--nav-archive", type=Path, default=ARCHIVE)
    parser.add_argument("--close-archive", type=Path, default=CLOSE_ARCHIVE)
    parser.add_argument("--stage-downloads", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.stage_downloads:
        archive_closes(args.stage_downloads, args.close_archive)
    result = json.dumps(report(args.nav_archive, args.close_archive), indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    if args.output:
        args.output.write_text(result, encoding="utf-8")
    else:
        print(result)
