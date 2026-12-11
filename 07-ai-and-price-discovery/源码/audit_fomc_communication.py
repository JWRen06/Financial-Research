"""Check what is lost when FOMC statement and press-conference moves are pooled."""

import argparse
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd


ARCHIVE = Path(__file__).resolve().parents[1] / "数据" / "USMPD公开原表_2026-12-04.zip"
CHANNELS = ("statement", "press", "full")
SHEETS = ("Statements", "Press Conferences", "Monetary Events")
RATE_REGRESSORS = ("OIS1Y", "OIS2Y")
OUTCOMES = ("UST2Y", "UST10Y", "SP500", "SPFUT", "DXY")
START_MAIN = "2019-01-01"
START_TEST = "2023-01-01"
BLOCK = 4


def load(source):
    with ZipFile(source) as archive:
        manifest = json.loads(archive.read("manifest.json"))
        if {row["name"] for row in manifest} != {"USMPD.xlsx", "monetary-policy-surprises.zip"}:
            raise ValueError("Unexpected USMPD archive contents")
        for row in manifest:
            if sha256(archive.read(row["name"])).hexdigest() != row["sha256"]:
                raise ValueError(f"Changed USMPD source: {row['name']}")
        workbook = BytesIO(archive.read("USMPD.xlsx"))
    fields = (*RATE_REGRESSORS, *OUTCOMES)
    tables = {}
    with pd.ExcelFile(workbook) as book:
        for channel, sheet in zip(CHANNELS, SHEETS, strict=True):
            frame = pd.read_excel(book, sheet, index_col="Date")
            pd.testing.assert_index_equal(frame.index, frame.index.normalize())
            if not frame.index.is_unique or not frame.index.is_monotonic_increasing:
                raise ValueError(f"Expected one chronologically ordered record per day in {sheet}")
            fields_for_sheet = ("date_time", *fields) if channel == "press" else ("date_time", "Unscheduled", *fields)
            tables[channel] = frame[list(fields_for_sheet)]
    matched = pd.concat(tables, axis=1, join="inner")
    if not matched.index.equals(tables["press"].index):
        raise ValueError("Press records do not fully match the statement and combined event dates")
    if matched.loc[:, (slice(None), ["OIS1Y", *OUTCOMES])].isna().to_numpy().any():
        raise ValueError("A matched meeting has a missing yield or return")
    scheduled = matched[("statement", "Unscheduled")] == 0
    scheduled_full = matched[("full", "Unscheduled")] == 0
    if not scheduled.equals(scheduled_full):
        raise ValueError("The scheduled status differs across statement and full windows")
    return matched[scheduled]


def values(panel, channel, instrument):
    series = panel[channel, instrument].to_numpy(dtype=float)
    if instrument in ("SP500", "SPFUT", "DXY"):
        if np.any(series <= -100):
            raise ValueError("A simple return cannot be converted into a log return")
        return 10_000 * np.log1p(series / 100)
    return 100 * series


def block_draws(number, seed=28981):
    rng = np.random.default_rng(seed)
    beginnings = rng.integers(number, size=(4000, (number + BLOCK - 1) // BLOCK))
    draws = (beginnings[:, :, None] + np.arange(BLOCK)) % number
    return draws.reshape(len(beginnings), -1)[:, :number]


def interval(draws):
    return np.quantile(draws, [.025, .975]).tolist()


def cancellation(panel):
    results = {}
    for name in (*RATE_REGRESSORS, *OUTCOMES):
        first, second, observed = [values(panel, channel, name) for channel in CHANNELS]
        available = np.isfinite(first) & np.isfinite(second) & np.isfinite(observed)
        first, second, observed = first[available], second[available], observed[available]
        activity = np.abs(first) + np.abs(second)
        cancellation_amount = activity - np.abs(first + second)
        np.testing.assert_allclose(cancellation_amount, 2 * np.minimum(np.abs(first), np.abs(second))
                                   * (first * second < 0), atol=1e-10)
        gap = observed - first - second
        results[name] = {
            "events": len(first),
            "opposite_sign_count": int(np.count_nonzero(first * second < 0)),
            "nonzero_in_both_count": int(np.count_nonzero(first * second)),
            "statement_median_abs_bps": float(np.median(np.abs(first))),
            "press_median_abs_bps": float(np.median(np.abs(second))),
            "cancellation_fraction_of_gross_stage_moves": float(cancellation_amount.sum() / activity.sum()),
            "median_absolute_combined_window_minus_sum_bps": float(np.median(np.abs(gap))),
            "max_absolute_combined_window_minus_sum_bps": float(np.max(np.abs(gap))),
        }
    return results


def predict_later_move(train, test):
    scores = {}
    draw = block_draws(len(test))
    for name in ("OIS1Y", "UST2Y", "UST10Y", "SP500", "DXY"):
        start = values(train, "statement", name)
        end = values(train, "press", name)
        slope = estimate(np.column_stack((np.ones(len(train)), start)), end)
        statement = values(test, "statement", name)
        press = values(test, "press", name)
        raw = (press - end.mean())**2
        fitted = (press - (slope[0] + slope[1] * statement))**2
        centered = (statement - statement.mean()) * (press - press.mean())
        np.testing.assert_allclose(np.var(statement + press), np.var(statement) + np.var(press)
                                   + 2 * centered.mean(), atol=1e-10, rtol=1e-12)
        sample_start, sample_press = statement[draw], press[draw]
        boot_cov = ((sample_start - sample_start.mean(axis=1, keepdims=True))
                    * (sample_press - sample_press.mean(axis=1, keepdims=True))).mean(axis=1)
        scores[name] = {
            "training_press_on_statement_slope": float(slope[1]),
            "holdout_mse_gain_over_training_press_mean_pct": float(100 * (1 - fitted.mean() / raw.mean())),
            "holdout_statement_press_covariance_bps_squared": float(centered.mean()),
            "four_meeting_covariance_interval": interval(boot_cov),
        }
    return scores


def designs(panel, rate):
    full = values(panel, "full", rate)
    press = values(panel, "press", rate)
    return np.column_stack((np.ones(len(panel)), full, press))


def outcomes(panel):
    return np.column_stack([values(panel, "full", name) for name in OUTCOMES])


def estimate(design, target):
    if np.linalg.matrix_rank(design) != design.shape[1]:
        raise ValueError("The rate regressors are collinear")
    return np.linalg.lstsq(design, target, rcond=None)[0]


def bootstrap_refit(features, target, future, realized, test_draws):
    training_draws = block_draws(len(features), seed=51871)
    designs = features[training_draws]
    valid = np.linalg.matrix_rank(designs) == designs.shape[-1]
    fit_x = designs[valid]
    fit_y = target[training_draws[valid]]
    base = np.linalg.pinv(fit_x[:, :, :2]) @ fit_y
    separate = np.linalg.pinv(fit_x) @ fit_y
    held_x = future[test_draws[valid]]
    held_y = realized[test_draws[valid]]
    base_loss = ((held_y - held_x[:, :, :2] @ base)**2).sum(axis=1)
    separate_loss = ((held_y - held_x @ separate)**2).sum(axis=1)
    return 100 * (1 - separate_loss / base_loss)


def compare_holdout(train, test, rate):
    columns = [("full", rate), ("press", rate)]
    train = train.dropna(subset=columns)
    test = test.dropna(subset=columns)
    features = designs(train, rate)
    train_target = outcomes(train)
    beta_full = estimate(features[:, :2], train_target)
    beta_split = estimate(features, train_target)
    future = designs(test, rate)
    realized = outcomes(test)
    full_loss = (realized - future[:, :2] @ beta_full)**2
    split_loss = (realized - future @ beta_split)**2
    draw = block_draws(len(test))
    boot_gain = 100 * (1 - split_loss[draw].sum(axis=1) / full_loss[draw].sum(axis=1))
    boot_refit = bootstrap_refit(features, train_target, future, realized, draw)
    loo_gain = 100 * (1 - (split_loss.sum(axis=0) - split_loss) / (full_loss.sum(axis=0) - full_loss))
    rows = {}
    for k, name in enumerate(OUTCOMES):
        rows[name] = {
            "training_meetings": len(train),
            "holdout_meetings": len(test),
            "train_full_window_slope": float(beta_full[1, k]),
            "train_conditional_press_slope": float(beta_split[2, k]),
            "RMSE_full_rate_bps": float(np.sqrt(full_loss[:, k].mean())),
            "RMSE_with_separate_press_rate_bps": float(np.sqrt(split_loss[:, k].mean())),
            "MSE_gain_pct": float(100 * (1 - split_loss[:, k].mean() / full_loss[:, k].mean())),
            "fixed_models_four_meeting_block_95_pct": interval(boot_gain[:, k]),
            "refit_four_meeting_block_95_pct": interval(boot_refit[:, k]),
            "leave_one_holdout_meeting_out_gain_pct": [float(loo_gain[:, k].min()), float(loo_gain[:, k].max())],
        }
    return rows


def compare_directions(panel, rate):
    design = designs(panel, rate)
    target = outcomes(panel)
    estimated = estimate(design, target)
    press = design[:, 2]
    weighted_by_full = estimate(design[:, :2], press)
    innovation = press - design[:, :2] @ weighted_by_full
    earlier_component = design[:, 1] - press
    residual_covariance = (earlier_component - earlier_component.mean()) @ innovation / len(panel)
    np.testing.assert_allclose(residual_covariance, -np.mean(innovation**2), atol=1e-12)
    restricted_residual = target - design[:, :2] @ estimate(design[:, :2], target)
    joint_residual = target - design @ estimated
    np.testing.assert_allclose((restricted_residual**2 - joint_residual**2).mean(axis=0),
                               np.mean(innovation**2) * estimated[2]**2, atol=1e-11, rtol=1e-11)
    draw = block_draws(len(panel))
    design_draws = design[draw]
    valid = np.linalg.matrix_rank(design_draws) == design.shape[1]
    samples = (np.linalg.pinv(design_draws[valid]) @ target[draw[valid]])[:, 1:]
    comparisons = {}
    for name in ("UST10Y", "SP500", "DXY"):
        columns = [0, OUTCOMES.index(name)]
        determinant = np.linalg.det(estimated[1:, columns])
        comparisons[name] = {
            "determinant_relative_to_UST2Y": float(determinant),
            "four_meeting_block_95": interval(np.linalg.det(samples[:, :, columns])),
        }
    return {
        "slope_full_rate": dict(zip(OUTCOMES, estimated[1].tolist(), strict=True)),
        "slope_press_controlling_for_full_rate": dict(zip(OUTCOMES, estimated[2].tolist(), strict=True)),
        "press_rate_residual_sd_bps": float(np.sqrt(np.mean(innovation**2))),
        "covariance_earlier_component_with_press_residual_bps_squared": float(residual_covariance),
        "rank_checks": comparisons, "bootstrap_singular_draws": int((~valid).sum()),
    }


def audit(panel):
    early = panel.loc[panel.index < START_MAIN]
    train = panel.loc[(panel.index >= START_MAIN) & (panel.index < START_TEST)]
    test = panel.loc[panel.index >= START_TEST]
    periods = {"2011_2018": early, "2019_2022": train, "2023_2026": test}
    schedule = (panel[("press", "date_time")] - panel[("statement", "date_time")]).dt.total_seconds() / 60
    main = panel.loc[panel.index >= START_MAIN]
    return {
        "meeting_counts": {label: len(rows) for label, rows in periods.items()},
        "matching_starts_gap_minutes": {
            key: {int(k): int(v) for k, v in schedule.loc[rows.index].value_counts().sort_index().items()}
            for key, rows in periods.items()},
        "last_meeting": panel.index[-1].date().isoformat(),
        "cancellation": {label: cancellation(rows) for label, rows in periods.items()},
        "predict_press_from_prior_statement": predict_later_move(train, test),
        "out_of_sample": {
            rate: {"trained_since_2019": compare_holdout(train, test, rate),
                   "trained_since_2011": compare_holdout(pd.concat((early, train)), test, rate)}
            for rate in RATE_REGRESSORS},
        "response_directions": {
            rate: {label: compare_directions(rows, rate)
                   for label, rows in {"2019_2026": main, "2019_2022": train, "2023_2026": test}.items()}
            for rate in RATE_REGRESSORS},
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=ARCHIVE)
    args = parser.parse_args()
    print(json.dumps(audit(load(args.source)), indent=2, allow_nan=False))
