"""Compare the disclosed Simplify CTA strategy change with two peer funds."""

import argparse
import hashlib
import json
import math
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
import xlrd

from audit_managed_futures_overlap import ARCHIVE, TRAIN_END, load_levels


SOURCE = {
    "aqr-PriceFiles.xls": "https://funds.aqr.com/-/media/Files/Fund-Documents/PriceFiles/ELSZCMF.xls?sc_lang=en",
    "aqr-TrackRecords.xls": "https://funds.aqr.com/-/media/Files/Fund-Documents/TrackRecords/ELSZCMF.xls?sc_lang=en",
}
PEER_ARCHIVE = ARCHIVE.with_name("AQR趋势基金发行人净值_2026-12-05.zip")
FUNDS = ("DBMF", "Simplify CTA", "AQR QNZRX")


def archive_peer(staging, archive):
    files = {name: (staging / name).read_bytes() for name in SOURCE}
    manifest = {
        "retrieved": "2026-12-05", "sources": SOURCE,
        "sha256": {name: hashlib.sha256(data).hexdigest() for name, data in files.items()},
    }
    with ZipFile(archive, "w", ZIP_DEFLATED) as out:
        for name, data in files.items():
            out.writestr(name, data)
        out.writestr("manifest.json", json.dumps(manifest, indent=2))


def peer_nav(archive):
    with ZipFile(archive) as snap:
        files = {name: snap.read(name) for name in SOURCE}
        manifest = json.loads(snap.read("manifest.json"))
        for name, data in files.items():
            assert hashlib.sha256(data).hexdigest() == manifest["sha256"][name]
    price = xlrd.open_workbook(file_contents=files["aqr-PriceFiles.xls"])
    pr = price.sheet_by_name("Price History")
    assert pr.cell_value(14, 9) == "Class R6" and pr.cell_value(15, 10) == "Adj. NAV**"
    nav = {}
    rebuild = 1.0
    max_rebuild_error_bps = 0.0
    for row in range(17, pr.nrows):
        assert pr.cell_type(row, 1) == xlrd.XL_CELL_DATE
        d = xlrd.xldate_as_datetime(pr.cell_value(row, 1), price.datemode).date().isoformat()
        assert d not in nav
        base, payout, adjusted = pr.row_values(row, 8)
        assert base > 0 and adjusted > 0
        rebuild *= 1 + float(payout or 0) / base
        max_rebuild_error_bps = max(max_rebuild_error_bps, abs(base * rebuild / adjusted - 1) * 10_000)
        nav[d] = adjusted
    assert list(nav) == sorted(nav)
    assert max_rebuild_error_bps < 0.1

    months = {d[:7]: value for d, value in nav.items()}
    stats = xlrd.open_workbook(file_contents=files["aqr-TrackRecords.xls"])
    sh = stats.sheet_by_name("Monthly Returns")
    assert sh.cell_value(13, 4) == "QNZRX"
    monthly_errors = []
    prev = None
    for row in range(15, sh.nrows):
        if sh.cell_type(row, 1) != xlrd.XL_CELL_DATE or sh.cell_type(row, 4) != xlrd.XL_CELL_NUMBER:
            continue
        month = xlrd.xldate_as_datetime(sh.cell_value(row, 1), stats.datemode).date().isoformat()[:7]
        if prev is not None and month in months:
            monthly_errors.append(abs(months[month] / months[prev] - 1 - sh.cell_value(row, 4)))
        prev = month
    assert len(monthly_errors) > 50 and max(monthly_errors) < 0.0001
    checks = {
        "daily_prices": len(nav), "first": min(nav), "last": max(nav),
        "adjusted_vs_rebuilt_max_error_bps": max_rebuild_error_bps,
        "monthly_returns_compared": len(monthly_errors), "monthly_max_error_bps": max(monthly_errors) * 10_000,
    }
    return nav, checks


def fit_beta(y, x):
    y = y - y.mean(axis=-2, keepdims=True)
    x = x - x.mean(axis=-1, keepdims=True)
    cross = np.sum(y * x[..., None], axis=-2)
    beta = cross / np.sum(x**2, axis=-1)[..., None]
    return beta, y


def fit_period(funds, factor, freeze):
    beta, centered = fit_beta(funds, factor)
    residual = centered - (factor - factor.mean())[:, None] * freeze
    return {"n": len(factor), "betas": beta.tolist(), "raw_correlation": np.corrcoef(centered.T).tolist(),
            "frozen_residual_correlation": np.corrcoef(residual.T).tolist()}


def draw_period(funds, factor, size, rng):
    n = len(factor)
    starts = rng.integers(n, size=(3000, math.ceil(n / size)))
    index = ((starts[:, :, None] + np.arange(size)) % n).reshape(3000, -1)[:, :n]
    return fit_beta(funds[index], factor[index])[0]


def compare(pre, post, returns, factor, freeze):
    earlier = fit_period(returns[pre], factor[pre], freeze)
    later = fit_period(returns[post], factor[post], freeze)
    change = np.array(later["betas"]) - earlier["betas"]
    boot_ranges = {}
    for size in (5, 20):
        rng = np.random.default_rng(20261205)
        draws = draw_period(returns[post], factor[post], size, rng) - draw_period(returns[pre], factor[pre], size, rng)
        contrast = draws[:, 1:2] - draws[:, (0, 2)]
        boot_ranges[size] = np.quantile(contrast, [0.025, 0.975], axis=0).T.tolist()
    return {
        "before": earlier, "after": later, "beta_change": change.tolist(),
        "CTA_beta_change_minus_DBMF_and_AQR": (change[1] - change[[0, 2]]).tolist(),
        "paired_product_bootstrap_95_by_block": boot_ranges,
    }


def report(archive, aqr_archive):
    dates, levels, _ = load_levels(archive)
    nav, validation = peer_nav(aqr_archive)
    common = np.array([d in nav for d in dates])
    absent = dates[~common].tolist()
    dates = dates[common]
    levels = np.column_stack([levels[common, :2], [nav[d] for d in dates], levels[common, 2]])
    chg = levels[1:] / levels[:-1] - 1
    d = dates[1:]
    r, f = chg[:, :3], chg[:, 3]
    train = d <= TRAIN_END
    freeze = fit_beta(r[train], f[train])[0]

    pre = (d >= "2024-01-01") & (d < "2026-03-01")
    post = d >= "2026-04-01"
    recent_pre = pre & (d >= d[pre][-int(post.sum())])
    adjacent_dates = {}
    for year in range(2022, 2027):
        start = f"{year}-04-01" if year == 2026 else f"{year}-01-01"
        end = f"{year + 1}-01-01"
        i = np.flatnonzero((d[:-2] >= start) & (d[2:] < end)) + 1
        adjacent_dates[year] = {
            "n": len(i),
            "beta_by_benchmark_date": {offset: fit_beta(r[i], f[i + offset])[0].tolist() for offset in (-1, 0, 1)},
        }
    return {
        "fund_order": FUNDS, "peer_sources": SOURCE, "peer_disclosure_checks": validation,
        "omitted_primary_dates": absent, "common_end": str(d[-1]),
        "frozen_betas_from_2022_to_2023": freeze.tolist(),
        "all_test": fit_period(r[~train], f[~train], freeze),
        "full_before_vs_after": compare(pre, post, r, f, freeze),
        "equal_length_before_vs_after": compare(recent_pre, post, r, f, freeze),
        "recent_pre_first": str(d[recent_pre][0]), "post_first": str(d[post][0]),
        "adjacent_date_beta_diagnostic_2026_april_onward": adjacent_dates,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--primary", type=Path, default=ARCHIVE)
    parser.add_argument("--peer", type=Path, default=PEER_ARCHIVE)
    parser.add_argument("--stage-issuer-downloads", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.stage_issuer_downloads:
        archive_peer(args.stage_issuer_downloads, args.peer)
    result = json.dumps(report(args.primary, args.peer), indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    if args.output:
        args.output.write_text(result, encoding="utf-8")
    else:
        print(result)
