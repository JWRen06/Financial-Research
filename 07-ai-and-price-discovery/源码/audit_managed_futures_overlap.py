"""Compare distribution-adjusted issuer NAVs and the SG CTA Index."""

import argparse
import hashlib
import json
import math
from datetime import date
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np


ARCHIVE = Path(__file__).resolve().parents[1] / "数据" / "管理期货产品NAV及共同基准_2026-12-05.zip"
TRAIN_END = "2023-12-29"
END = "2026-11-20"
COLUMNS = ("DBMF NAV total return", "Simplify CTA NAV total return", "SG CTA Index", "Bloomberg US Aggregate Bond Index")
SOURCES = {
    "DBMF": "https://www.imgp.com/us/fund/US53700T8273/",
    "CTA": "https://www.simplify.us/etfs/cta-simplify-managed-futures-strategy-etf",
    "CTA NAV": "https://www.simplify.us/api/etfs/976/historical-growth",
    "CTA distributions": "https://www.simplify.us/api/etfs/976/distributions",
}


def save_snapshot(staging, archive):
    files = {name: (staging / name).read_bytes() for name in (
        "dbmf.html", "cta-growth.json", "cta-distributions.json", "simplify-growth.js"
    )}
    html_bytes = files.pop("dbmf.html")
    html = html_bytes.decode("utf-8-sig")
    chart = html.split("const fund_line_chart = ", 1)[1]
    rows, _ = json.JSONDecoder().raw_decode(chart)
    ids = {"72": "Bloomberg US Aggregate Bond Index", "116": "SG CTA Index"}
    for index_id, label in ids.items():
        assert f'"benchmark":"{label}","benchmark_index_id":"{index_id}"' in html
    rows = [row for row in rows if row["benchmark_index_id"] in ids]
    files["dbmf-chart-extract.json"] = json.dumps(rows, separators=(",", ":")).encode()
    metadata = {
        "retrieved": "2026-12-05",
        "sources": SOURCES,
        "dbmf_issuer_chart_index_ids": ids,
        "dbmf_original_html_sha256": hashlib.sha256(html_bytes).hexdigest(),
        "sha256": {name: hashlib.sha256(data).hexdigest() for name, data in files.items()},
    }
    # Keep the observable inputs, including the issuer's reinvestment code.
    with ZipFile(archive, "w", ZIP_DEFLATED) as snapshot:
        for name, data in files.items():
            snapshot.writestr(name, data)
        snapshot.writestr("provenance.json", json.dumps(metadata, indent=2))


def load_levels(archive):
    with ZipFile(archive) as snapshot:
        metadata = json.loads(snapshot.read("provenance.json"))
        for name, sha in metadata["sha256"].items():
            assert hashlib.sha256(snapshot.read(name)).hexdigest() == sha, name
        db_rows = json.loads(snapshot.read("dbmf-chart-extract.json"))
        cta_rows = json.loads(snapshot.read("cta-growth.json"))
        distribution_rows = json.loads(snapshot.read("cta-distributions.json"))
    sg_rows = {row["value_date"][:10]: row for row in db_rows if row["benchmark_index_id"] == "116"}
    agg_rows = {row["value_date"][:10]: row for row in db_rows if row["benchmark_index_id"] == "72"}
    assert len(db_rows) == 2 * len(sg_rows) == 2 * len(agg_rows)
    assert set(sg_rows) == set(agg_rows)
    assert all(sg_rows[d]["share_class_value_base100"] == agg_rows[d]["share_class_value_base100"] for d in sg_rows)
    cta_nav = {row["field_date"]: float(row["field_nav"]) for row in cta_rows}
    dividends = {row["date"]: float(row["value"]) for row in distribution_rows}
    assert all(cta_nav[row["field_date"]] == float(row["field_nav"]) for row in cta_rows)
    assert len(dividends) == len(distribution_rows)
    assert sorted(cta_nav) == list(cta_nav)
    assert all(d in cta_nav for d in dividends if min(cta_nav) <= d <= END)

    # Match the issuer's ex-date reinvestment at same-day NAV.
    cta_total = {}
    shares = 10_000 / cta_nav[min(cta_nav)]
    for d, nav in cta_nav.items():
        assert nav > 0
        shares *= 1 + dividends.get(d, 0.0) / nav
        cta_total[d] = shares * nav
    dates = sorted(d for d in sg_rows.keys() & cta_total.keys() if d <= END)
    levels = np.array([
        (float(sg_rows[d]["share_class_value_base100"]), cta_total[d],
         float(sg_rows[d]["benchmark_value_base100"]), float(agg_rows[d]["benchmark_value_base100"]))
        for d in dates
    ])
    assert np.all(np.isfinite(levels) & (levels > 0))
    cta_only_dates = sorted(d for d in cta_nav.keys() - sg_rows.keys() if dates[0] <= d <= END)
    dbmf_only_dates = sorted(d for d in sg_rows.keys() - cta_nav.keys() if dates[0] <= d <= END)
    assert not dbmf_only_dates
    nonsingle_session_ends = sorted(min(d for d in dates if d > missing) for missing in cta_only_dates)
    for i, d in enumerate(dates[1:], 1):
        if d in dividends and d not in nonsingle_session_ends:
            assert math.isclose(levels[i, 1] / levels[i - 1, 1], (cta_nav[d] + dividends[d]) / cta_nav[dates[i - 1]])
    diagnostics = {
        "first_level": dates[0], "last_level": dates[-1], "aligned_levels": len(dates),
        "cta_duplicate_rows_same_nav": len(cta_rows) - len(cta_nav),
        "cta_only_dates": cta_only_dates, "dbmf_only_dates": dbmf_only_dates,
        "multisession_interval_end_dates": nonsingle_session_ends,
        "cta_reinvested_distributions": sum(dates[0] < d <= dates[-1] for d in dividends),
    }
    return np.array(dates), levels, diagnostics


def fit_betas(returns):
    design = np.column_stack([np.ones(len(returns)), returns[:, 2:]])
    fit, _, rank, _ = np.linalg.lstsq(design, returns[:, :2], rcond=None)
    assert rank == design.shape[1]
    return fit[1:]


def covariance_parts(returns, beta):
    funds = returns[:, :2]
    common = returns[:, 2:] @ beta
    residuals = funds - common
    cov = np.cov(common.T, residuals.T, ddof=1)
    parts = np.array([cov[0, 1], cov[0, 3], cov[2, 1], cov[2, 3]])
    raw_covariance = np.cov(funds.T, ddof=1)[0, 1]
    assert math.isclose(parts.sum(), raw_covariance, rel_tol=1e-12, abs_tol=1e-14)
    return {
        "betas": beta.tolist(), "raw_correlation": np.corrcoef(funds.T)[0, 1],
        "residual_correlation": np.corrcoef(residuals.T)[0, 1],
        "covariance_bps_squared": (parts * 1e8).tolist(),
        "covariance_fractions": (parts / raw_covariance).tolist(),
        "residual_variance_fractions": (residuals.var(axis=0, ddof=1) / funds.var(axis=0, ddof=1)).tolist(),
    }


def sensitivity(returns, beta, block_size):
    generator = np.random.default_rng(20261205)
    funds = returns[:, :2]
    residuals = funds - returns[:, 2:] @ beta
    count = len(funds)
    starts = generator.integers(0, count, (3000, math.ceil(count / block_size)))
    indexes = ((starts[:, :, None] + np.arange(block_size)) % count).reshape(3000, -1)[:, :count]
    bootstrap_pairs = np.column_stack([funds, residuals])[indexes]
    centered = bootstrap_pairs - bootstrap_pairs.mean(axis=1, keepdims=True)
    norm = np.sqrt(np.sum(centered**2, axis=1))
    corr = (centered[:, :, ::2] * centered[:, :, 1::2]).sum(axis=1) / (norm[:, ::2] * norm[:, 1::2])
    interval = np.quantile(corr, [0.025, 0.975], axis=0).T
    return {
        "raw": interval[0].tolist(), "residual": interval[1].tolist(),
        "raw_minus_residual_paired": np.quantile(corr[:, 0] - corr[:, 1], [0.025, 0.975]).tolist(),
    }


def report(archive):
    dates, levels, coverage = load_levels(archive)
    checks = {}
    for name, column, start, end, expected, tolerance_bps in (
        ("DBMF 2026 H1", 0, "2025-12-31", "2026-06-30", 0.1011, 0.5),
        ("SG CTA 2026 H1", 2, "2025-12-31", "2026-06-30", 0.0940, 0.5),
        ("Simplify CTA fiscal 2026", 1, "2025-06-30", "2026-06-30", 0.0162, 10),
        ("Simplify CTA 2026 Q3", 1, "2026-06-30", "2026-09-30", 0.1290, 10),
        ("SG CTA fiscal 2026", 2, "2025-06-30", "2026-06-30", 0.1823, 1),
    ):
        first, last = (levels[np.searchsorted(dates, d), column] for d in (start, end))
        assert all(dates[np.searchsorted(dates, d)] == d for d in (start, end))
        change = last / first - 1
        checks[name] = {"reconstructed": change, "reported": expected, "difference_bps": (change - expected) * 10_000}
        assert abs(change - expected) * 10_000 <= tolerance_bps, (name, change, expected)

    returns = levels[1:] / levels[:-1] - 1
    training = dates[1:] <= TRAIN_END
    train, test = returns[training], returns[~training]
    freeze = fit_betas(train[:, :3])
    test_fit = fit_betas(test[:, :3])
    frozen = covariance_parts(test[:, :3], freeze)
    retrospective = covariance_parts(test[:, :3], test_fit)
    assert max(abs(x) for x in retrospective["covariance_fractions"][1:3]) < 1e-12

    risk_scaled = test[:, :2] / train[:, :2].std(axis=0, ddof=1)
    risk_scaled_residual = risk_scaled - (test[:, 2:3] @ freeze) / train[:, :2].std(axis=0, ddof=1)
    raw_variance = risk_scaled.var(axis=0, ddof=1)
    residual_variance = risk_scaled_residual.var(axis=0, ddof=1)
    mix_var = risk_scaled.mean(axis=1).var(ddof=1)
    residual_mix_var = risk_scaled_residual.mean(axis=1).var(ddof=1)

    iso_week = [date.fromisoformat(str(d)).isocalendar()[:2] for d in dates]
    week_end = np.array([a != b for a, b in zip(iso_week[:-1], iso_week[1:])] + [True])
    week_levels, week_dates = levels[week_end], dates[week_end]
    week_returns = week_levels[1:] / week_levels[:-1] - 1
    week_training = week_dates[1:] <= TRAIN_END
    week_freeze = fit_betas(week_returns[week_training, :3])
    week_test = week_returns[~week_training, :3]
    single = ~np.isin(dates[1:][~training], coverage["multisession_interval_end_dates"])
    test_dates = dates[1:][~training]
    annual = {}
    for year in (2024, 2025, 2026):
        selection = np.char.startswith(test_dates, str(year))
        annual[year] = {"n": int(selection.sum()), **covariance_parts(test[selection, :3], freeze)}
    # Simplify disclosed a March 2026 change in signal emphasis. Its exact day is unspecified.
    strategy_change = {}
    for period, selection in {
        "through February 2026": test_dates < "2026-03-01",
        "from April 2026": test_dates >= "2026-04-01",
    }.items():
        segment = test[selection, :3]
        strategy_change[period] = {
            "n": len(segment), **covariance_parts(segment, freeze),
            "segment_refit_betas": fit_betas(segment).ravel().tolist(),
        }
    return {
        "sources": SOURCES, "column_order": COLUMNS, "coverage": coverage,
        "disclosure_crosschecks": checks,
        "train": {"n": len(train), "first": str(dates[1]), "last": TRAIN_END},
        "test": {"n": len(test), "first": str(dates[1:][~training][0]), "last": END},
        "covariance_part_order": ["common-common", "common-residual", "residual-common", "residual-residual"],
        "test_frozen_sg": frozen, "test_refit_sg": retrospective,
        "both_raw_realized_equal_vol_variance_reduction": (1 - frozen["raw_correlation"]) / 2,
        "train_vol_scaled_raw_mix_reduction": 1 - mix_var / raw_variance.mean(),
        "train_vol_scaled_residual_mix_reduction": 1 - residual_mix_var / residual_variance.mean(),
        "frozen_hedge_mix_variance_reduction": 1 - residual_mix_var / mix_var,
        "test_circular_block_95_correlation_ranges": {size: sensitivity(test[:, :3], freeze, size) for size in (5, 20)},
        "strict_single_session_n": int(single.sum()),
        "strict_single_session": covariance_parts(test[single, :3], freeze),
        "weekly_n": len(week_test), "weekly_frozen": covariance_parts(week_test, week_freeze),
        "test_frozen_sg_and_bonds": covariance_parts(test, fit_betas(train)),
        "test_by_year": annual, "exploratory_march_2026_strategy_change": strategy_change,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot", type=Path, default=ARCHIVE)
    parser.add_argument("--stage-issuer-downloads", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.stage_issuer_downloads:
        save_snapshot(args.stage_issuer_downloads, args.snapshot)
    result = json.dumps(report(args.snapshot), indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    if args.output:
        args.output.write_text(result, encoding="utf-8")
    else:
        print(result)
