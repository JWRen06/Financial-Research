"""Measure conditional price and future-flow associations with four-hour taker flow."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from run_study import FORWARD_END, TARGETS, TEST_END, TEST_START, asset_frames, sources


HORIZONS = (4, 12, 24)
PERIODS = {"Mar–Jun": (TEST_START, TEST_END), "Jul–Dec": (TEST_END, FORWARD_END)}
PAST_LAGS = (1, 2, 3)
BOOTSTRAPS = 2000


def panel(frames):
    parts = []
    for asset in TARGETS:
        frame = frames[asset]
        if not ((frame["volume"] > 0) & frame["buy"].between(0, frame["volume"])).all():
            raise ValueError(f"Unexpected total or buyer-initiated quote turnover for {asset}")
        bars = frame.resample("4h", label="right", closed="right")
        price = 1e4 * np.log(bars["close"].last())
        trade_flow = 10 * (2 * bars["buy"].sum() / bars["volume"].sum() - 1)
        interval_return = price.diff()
        table = pd.DataFrame({"asset": asset, "flow": trade_flow, "current_return": interval_return})
        for lag in PAST_LAGS:
            table[f"before_flow_{lag}"] = trade_flow.shift(lag)
            table[f"before_return_{lag}"] = interval_return.shift(lag)
        table["past_realized_vol"] = np.sqrt(interval_return.pow(2).rolling(6).mean()).shift(1)
        table["older_return"] = price.shift(4) - price.shift(7)
        for hours in HORIZONS:
            steps = hours // 4
            table[f"post_return_{hours}h"] = price.shift(-steps) - price
            table[f"post_flow_{hours}h"] = trade_flow.rolling(steps).mean().shift(-steps)
        parts.append(table)
    table = pd.concat(parts).sort_index()
    by_mark = table.groupby(level=0)["current_return"]
    table["peer_current_return"] = (by_mark.transform("sum") - table["current_return"]) / (len(TARGETS) - 1)
    table["utc_slot"] = table.index.hour // 4
    return table.dropna().sort_index()


def design(table, add_peers):
    columns = ["flow", "past_realized_vol"]
    columns += [f"before_{kind}_{lag}" for kind in ("flow", "return") for lag in PAST_LAGS]
    if add_peers:
        columns.append("peer_current_return")
    data = table[columns].to_numpy(copy=True)
    # Scale nuisance regressors for the block normal equations. Keep the flow unit.
    data[:, 1:] = (data[:, 1:] - data[:, 1:].mean(axis=0)) / data[:, 1:].std(axis=0)
    categorical = pd.get_dummies(table[["asset", "utc_slot"]].astype(str), drop_first=True, dtype=float)
    return np.column_stack([np.ones(len(table)), data, categorical.to_numpy()])


def block_coefficients(x, y, weeks, width, rng):
    bins = (weeks.asi8 - weeks.asi8.min()) // width
    ids = [np.flatnonzero(bins == b) for b in np.unique(bins)]
    xx = np.stack([x[g].T @ x[g] for g in ids])
    xy = np.stack([x[g].T @ y[g] for g in ids])
    weights = np.vstack([np.ones(len(ids)), rng.multinomial(len(ids), np.ones(len(ids)) / len(ids), BOOTSTRAPS)])
    a = (weights @ xx.reshape(len(ids), -1)).reshape(-1, *xx.shape[1:])
    b = (weights @ xy.reshape(len(ids), -1)).reshape(-1, *xy.shape[1:])
    coefficients = np.linalg.solve(a, b)[:, 1, :]
    np.testing.assert_allclose(coefficients[0], np.linalg.lstsq(x, y, rcond=None)[0][1], rtol=1e-8, atol=1e-10)
    return len(ids), coefficients


def estimates(table, controls, seed=222):
    price_targets = ["current_return", "older_return"] + [f"post_return_{h}h" for h in HORIZONS]
    flow_targets = [f"post_flow_{h}h" for h in HORIZONS]
    targets = price_targets + flow_targets
    x = design(table, controls)
    y = table[targets].to_numpy()
    output = {}
    weeks = table.index.to_period("W-SUN")
    for width in (1, 2):
        count, estimates_by_draw = block_coefficients(x, y, weeks, width, np.random.default_rng(seed))
        cumulative = estimates_by_draw[:, 2:2 + len(HORIZONS)] + estimates_by_draw[:, :1]
        names = targets + [f"cumulative_return_{h}h" for h in HORIZONS]
        values = np.column_stack([estimates_by_draw, cumulative])
        limits = np.quantile(values[1:], [0.025, 0.975], axis=0).T
        output[f"{width}_week_blocks"] = {
            "blocks": count,
            "metrics": {
                key: {"coefficient": float(value), "interval_95": limit.tolist()}
                for key, value, limit in zip(names, values[0], limits, strict=True)
            },
        }
    output["per_asset_return_coefficients"] = {}
    for asset, rows in table.groupby("asset"):
        sub_design = design(rows, controls)
        coefficients = np.linalg.lstsq(sub_design, rows[price_targets].to_numpy(), rcond=None)[0][1]
        output["per_asset_return_coefficients"][asset] = dict(zip(price_targets, coefficients.tolist(), strict=True))
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, type=Path, help="Existing input directory from run_study.py --forward")
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    frames, provenance = asset_frames(args.data, sources(True))
    table = panel(frames)
    output = {"assets": TARGETS, "bootstrap_draws": BOOTSTRAPS, "periods": {},
              "units": {"regressor": "10 percentage points of signed taker quote share",
                        "return_coefficients": "log-return basis points",
                        "flow_coefficients": "10 percentage points of signed taker quote share"},
              "source_files": {name: record for name, record in provenance.items() if "-2025-" in name}}
    for name, (start, end) in PERIODS.items():
        sample = table.loc[(table.index - pd.Timedelta(hours=4) >= pd.Timestamp(start)) &
                           (table.index + pd.Timedelta(hours=max(HORIZONS)) <= pd.Timestamp(end))]
        output["periods"][name] = {"asset_marks": len(sample),
                                   "past_controls": estimates(sample, False),
                                   "including_peer_return": estimates(sample, True)}
    args.output.write_text(json.dumps(output, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
