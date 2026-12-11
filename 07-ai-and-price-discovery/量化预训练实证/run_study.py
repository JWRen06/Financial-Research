"""Predict four-hour realized variance on assets and times held out from pretraining."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
from threading import Event
from time import perf_counter
from urllib.request import Request, urlopen
from zipfile import ZipFile

import numpy as np
import pandas as pd


DONORS = ("BTC", "ETH", "SOL", "XRP", "ADA", "LINK")
TARGETS = ("LTC", "BCH", "DOT", "AVAX")
SEEDS = (121, 202, 372, 611, 940)
SCALES = (14, 56, 224)
PILOT_STEPS = 512
BATCH_SIZE = 64
TARGET_LEARNING_RATE = 0.001
CALIBRATION_START = "2025-01-08"
CALIBRATION_END = "2025-01-15"
VALIDATION_START = "2025-02-01"
TEST_START = "2025-03-01"
TEST_END = "2025-07-01"
FORWARD_END = "2026-01-01"
FEATURES = ("rv4", "rv24", "rv168", "range4", "range24", "range168", "vol4_168", "vol24_168",
            "trades4_168", "trades24_168", "buy_share4", "buy_share24", "signed_return4", "signed_return24")
EWMA_HALFLIVES = (6, 12, 24, 48, 96)


def sources(forward=False, extra_holdout=False, extra_holdout_months=6):
    windows = [(DONORS, 2024, 12), (TARGETS, 2025, 12 if forward or extra_holdout else 6)]
    if extra_holdout:
        windows.append((TARGETS, 2026, extra_holdout_months))
    for assets, year, last in windows:
        for asset in assets:
            for month in range(1, last + 1):
                symbol = asset + "USDT"
                name = f"{symbol}-1h-{year}-{month:02d}.zip"
                yield asset, year, month, name, f"https://data.binance.vision/data/spot/monthly/klines/{symbol}/1h/{name}"


def fetch_inputs(path, records):
    stopped = Event()
    path.mkdir(parents=True, exist_ok=True)

    def fetch(record):
        _, _, _, name, url = record
        target = path / name
        if target.exists() or stopped.is_set():
            return
        try:
            with urlopen(Request(url, headers={"User-Agent": "Mozilla/5.0"}), timeout=30) as response:
                payload = response.read()
            if not payload.startswith(b"PK\x03\x04"):
                raise ValueError(f"Invalid archive from {url}")
            target.write_bytes(payload)
        except (OSError, ValueError):
            stopped.set()
            raise

    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(fetch, records))


def decode_monthly_bars(raw, name, year, month):
    with ZipFile(BytesIO(raw)) as archive:
        if archive.namelist() != [name.replace(".zip", ".csv")]:
            raise ValueError(f"Unexpected CSV identity in {name}")
        with archive.open(archive.namelist()[0]) as handle:
            bars = pd.read_csv(handle, header=None, usecols=[0, 2, 3, 4, 7, 8, 10])
    bars.columns = ["time", "high", "low", "close", "volume", "trades", "buy"]
    timestamp = pd.to_datetime(bars.pop("time"), unit="us" if year >= 2025 else "ms", utc=True).dt.tz_localize(None)
    if not ((timestamp.dt.year == year) & (timestamp.dt.month == month) &
            (timestamp.dt.minute == 0) & (timestamp.dt.second == 0)).all():
        raise ValueError(f"Unexpected timestamp encoding or month in {name}")
    month_start = pd.Timestamp(year, month, 1)
    expected = pd.date_range(month_start, month_start + pd.offsets.MonthBegin(1), freq="h", inclusive="left")
    if not pd.DatetimeIndex(timestamp).equals(expected):
        raise ValueError(f"Incomplete or duplicate hourly bars in {name}")
    if not np.isfinite(bars.to_numpy()).all() or (bars[["high", "low", "close"]] <= 0).any().any():
        raise ValueError(f"Invalid price or quantity in {name}")
    bars.index = timestamp + pd.Timedelta(hours=1)
    return bars


def asset_frames(path, records):
    parts = {}
    provenance = {}
    for asset, year, month, name, url in records:
        raw = (path / name).read_bytes()
        provenance[name] = {"sha256": sha256(raw).hexdigest(), "url": url}
        parts.setdefault(asset, []).append(decode_monthly_bars(raw, name, year, month))
    return {asset: pd.concat(frames).sort_index().asfreq("h") for asset, frames in parts.items()}, provenance


def make_examples(frame, asset, include_ewma=False, include_returns=False):
    returns = 100 * np.log(frame["close"]).diff()
    rv = {n: returns.pow(2).rolling(n).mean().clip(lower=1e-7) for n in (4, 24, 168)}
    range_ = 100 * np.log(frame["high"] / frame["low"])
    x = {f"rv{n}": np.log(rv[n]) for n in rv}
    x.update({f"range{n}": np.log(range_.rolling(n).mean().clip(lower=1e-6)) for n in rv})
    for col, key in (("volume", "vol"), ("trades", "trades")):
        baseline = np.log1p(frame[col].rolling(168).mean())
        for n in (4, 24):
            x[f"{key}{n}_168"] = np.log1p(frame[col].rolling(n).mean()) - baseline
    for n in (4, 24):
        x[f"buy_share{n}"] = frame["buy"].rolling(n).sum() / frame["volume"].rolling(n).sum()
        x[f"signed_return{n}"] = returns.rolling(n).mean() / np.sqrt(rv[24])
    table = pd.DataFrame(x)
    table["next_log_rv"] = np.log(rv[4].shift(-4))
    table["correction"] = table["next_log_rv"] - table["rv24"]
    table["asset"] = asset
    table["label_end"] = table.index + pd.Timedelta(hours=4)
    if include_ewma or include_returns:
        table["next_gross_return"] = frame["close"].shift(-4) / frame["close"]
    if include_ewma:
        for halflife in EWMA_HALFLIVES:
            ewma = returns.pow(2).ewm(halflife=halflife, adjust=False, min_periods=168).mean().clip(lower=1e-7)
            table[f"ewma{halflife}"] = np.log(ewma) - table["rv24"]
    return table.loc[table.index.hour % 4 == 0].replace([np.inf, -np.inf], np.nan).dropna()


def split(table, first, end):
    return table.loc[(table.index >= pd.Timestamp(first)) & (table["label_end"] <= pd.Timestamp(end)) &
                     (table.index < pd.Timestamp(end))].copy()


def normalized_weights(weights, size):
    values = np.asarray(weights, dtype=float)
    if (values.shape != (size,) or not np.isfinite(values).all()
            or (values < 0).any() or not 0 < values.sum() < np.inf):
        raise ValueError("Sample weights must be finite, nonnegative, and have positive total mass")
    return values / values.mean()


def ridge_fit(x, y, penalty, prior=None, *, weights=None):
    design = np.column_stack((np.ones(len(x)), x))
    regularizer = penalty * np.eye(design.shape[1])
    regularizer[0, 0] *= 0.01
    weighted = design if weights is None else design * normalized_weights(weights, len(x))[:, None]
    hessian = design.T @ weighted / len(x) + regularizer
    rhs = weighted.T @ y / len(x)
    if prior is not None:
        rhs += regularizer @ prior
    return np.linalg.solve(hessian, rhs)


def linear_predict(x, beta):
    return beta[0] + x @ beta[1:]


def select_linear(x, y, xv, yv, xt, prior=None):
    candidates = [(p, ridge_fit(x, y, p, prior)) for p in (0.001, 0.01, 0.1, 1., 10.)]
    penalty, fitted = min(candidates, key=lambda item: np.mean((linear_predict(xv, item[1]) - yv) ** 2))
    return linear_predict(xv, fitted), linear_predict(xt, fitted), penalty


def initialize(size, seed, width=24):
    rng = np.random.default_rng(seed)
    return [rng.normal(0, 0.45 / np.sqrt(size), (size, width)), np.zeros(width),
            rng.normal(0, 0.08, width), np.zeros(1)]


def predict(parameters, x):
    w, b, v, c = parameters
    return np.tanh(x @ w + b) @ v + c[0]


def train_checkpoints(parameters, x, y, steps, lr, seed, checkpoints, *, weights=None, sample_by_weight=False):
    rng = np.random.default_rng(seed)
    if sample_by_weight and weights is None:
        raise ValueError("Weighted sampling requires sample weights")
    scale = None if weights is None else normalized_weights(weights, len(y))
    probability = scale / scale.sum() if sample_by_weight else None
    current = [part.copy() for part in parameters]
    moments = [np.zeros_like(part) for part in current]
    squares = [np.zeros_like(part) for part in current]
    snapshots = {0: [part.copy() for part in current]} if 0 in checkpoints else {}
    for step in range(1, steps + 1):
        rows = (rng.integers(len(y), size=BATCH_SIZE) if probability is None
                else rng.choice(len(y), size=BATCH_SIZE, p=probability))
        at, labels = x[rows], y[rows]
        w, b, v, c = current
        hidden = np.tanh(at @ w + b)
        error = (hidden @ v + c[0] - labels) / len(rows)
        if scale is not None and not sample_by_weight:
            error *= scale[rows]
        dh = error[:, None] * v * (1 - hidden**2)
        gradients = (at.T @ dh, dh.sum(axis=0), hidden.T @ error, np.array([error.sum()]))
        for parameter, first, second, gradient in zip(current, moments, squares, gradients):
            first *= 0.9
            first += 0.1 * gradient
            second *= 0.999
            second += 0.001 * gradient**2
            parameter -= (lr / (1 - 0.9**step)) * first / (np.sqrt(second / (1 - 0.999**step)) + 1e-8)
        if step in checkpoints:
            snapshots[step] = [part.copy() for part in current]
    return snapshots


def tune_mlp(parameters, x, y, xv, yv, xt, seed, grid=(0, 16, 64, 256)):
    snapshots = train_checkpoints(parameters, x, y, max(grid), TARGET_LEARNING_RATE, seed, grid)
    step = min(grid, key=lambda point: np.mean((predict(snapshots[point], xv) - yv)**2))
    return predict(snapshots[step], xv), predict(snapshots[step], xt), step


def audit_optimization(x, y, certify=False):
    design = np.column_stack((np.ones(len(x)), x))
    h = design.T @ design / len(x) + 0.002 * np.eye(design.shape[1])
    v = design.T @ y / len(x)
    star = np.linalg.solve(h, v)
    np.testing.assert_allclose(h @ star, v, atol=1e-12)
    diagonal = np.sqrt(np.diag(h))

    def runs(method, transform):
        adjusted = h / transform[:, None] / transform[None, :]
        eigs = np.linalg.eigvalsh(adjusted)
        smallest, largest = eigs[[0, -1]]
        if method == "Stable GD":
            lr, momentum = 2 / (smallest + largest), 0.
        else:
            a, b = np.sqrt(smallest), np.sqrt(largest)
            lr, momentum = 4 / (a + b)**2, ((b - a) / (b + a))**2
        scaled_rhs = v / transform
        init_gap = star @ h @ star / 2
        target_relative_gap = .01

        def iterates():
            weights = np.zeros_like(v)
            prior = weights.copy()
            for step in range(1, 10001):
                update = weights - lr * (adjusted @ weights - scaled_rhs) + momentum * (weights - prior)
                prior, weights = weights, update
                yield step, weights

        def solve():
            for step, weights in iterates():
                error = weights / transform - star
                if error @ h @ error / 2 <= target_relative_gap * init_gap:
                    return step
            raise RuntimeError("Optimization threshold was not reached")

        def certificate(spectrum, basis):
            low_count = basis.shape[1]
            if not scaled_rhs.any():
                return {"steps": 0, "upper_relative_gap": 0.0, "actual_relative_gap": 0.0}
            for step, weights in iterates():
                product = adjusted @ weights
                gradient = product - scaled_rhs
                observed_decrease = scaled_rhs @ weights - (weights @ product) / 2
                projection = basis.T @ gradient
                remainder = gradient - basis @ projection
                upper_gap = np.sum(projection**2 / (2 * spectrum[:low_count]))
                if low_count < len(spectrum):
                    upper_gap += (remainder @ remainder) / (2 * spectrum[low_count])
                # If initial gap = observed decrease + remaining gap, this
                # stopping rule guarantees the requested relative accuracy.
                if upper_gap <= target_relative_gap / (1 - target_relative_gap) * observed_decrease:
                    error = weights / transform - star
                    actual_fraction = error @ h @ error / (2 * init_gap)
                    if actual_fraction > target_relative_gap + 1e-12:
                        raise ValueError("The certificate did not bound the measured gap")
                    return {"steps": step, "upper_relative_gap": float(upper_gap / (observed_decrease + upper_gap)),
                            "actual_relative_gap": float(actual_fraction)}
            raise RuntimeError("The stopping certificate was not reached")

        timings = []
        steps = solve()
        for _ in range(21):
            start = perf_counter()
            assert solve() == steps
            timings.append(1e3 * (perf_counter() - start))
        result = {"method": method, "condition": float(largest / smallest), "steps": steps,
                  "median_ms": float(np.median(timings))}
        if certify:
            spectrum, basis = np.linalg.eigh(adjusted)
            result["certificate"] = certificate(spectrum, basis[:, :0])
            result["spectral_certificates"] = {
                str(count): certificate(spectrum, basis[:, :count]) for count in (1, 3) if count < len(spectrum)
            }
        return result
    return [runs("Stable GD", np.ones_like(diagonal)), runs("Polyak", np.ones_like(diagonal)),
            runs("Diagonal preconditioned Polyak", diagonal)]


def equal_asset_time_budgets(source, seed):
    """Keep 14 days per asset, sharing the dates or spreading them across the same time strata."""
    daily = source.index.normalize()
    asset = source["asset"].to_numpy()
    counts = pd.crosstab(daily, asset).reindex(columns=DONORS)
    complete = counts.index[counts.eq(6).all(axis=1)].to_numpy()
    rng = np.random.default_rng(seed + 740)
    shared = np.zeros(len(source), dtype=bool)
    spread = np.zeros(len(source), dtype=bool)
    for stratum in np.array_split(complete, 14):
        days = rng.choice(stratum, size=len(DONORS), replace=False)
        shared |= daily == days[0]
        for name, day in zip(DONORS, days, strict=True):
            spread |= (asset == name) & (daily == day)
    for mask, distinct_dates in ((shared, 14), (spread, 84)):
        assert len(np.unique(daily[mask])) == distinct_dates
        assert set(source.loc[mask, "asset"].value_counts()) == {84}
        assert int(mask.sum()) == 504
    return shared, spread


def evaluate_forecasts(test, positions, forecasts, yv, yt, two_week_sensitivity=False):
    times = test.index[positions]
    asset_names = test["asset"].to_numpy()[positions]
    periods = times.to_period("W-SUN")
    months = times.to_period("M")
    weeks = periods.unique().sort_values()
    week_ids = [np.flatnonzero(periods == period) for period in weeks]
    rng = np.random.default_rng(174)
    resamples = rng.integers(len(week_ids), size=(4000, len(week_ids)))
    if two_week_sensitivity:
        groups = [np.concatenate(week_ids[start:start + 2]) for start in range(0, len(week_ids), 2)]
        group_resamples = rng.integers(len(groups), size=(4000, len(groups)))

    def intervals(loss, base, blocks, draws):
        block_loss = np.array([loss[rows].sum() for rows in blocks])
        block_base = np.array([base[rows].sum() for rows in blocks])
        estimate = 100 * (1 - block_loss[draws].sum(axis=1) / block_base[draws].sum(axis=1))
        return np.quantile(estimate, [0.025, 0.975]).tolist()

    results = {}
    labels = yt[positions]
    baselines = ["HAR target only", "Ridge all features target only", "Ridge all features transfer",
                 "Ridge 224 source days", "MLP target only", "MLP 14 source days"]
    if "MLP 14 shared dates" in forecasts:
        baselines.extend(("MLP 14 shared dates", "Ridge 14 shared dates"))
    for model, draws in forecasts.items():
        valid_forecasts, test_forecasts = map(np.stack, zip(*draws))
        error = test_forecasts[:, positions] - labels
        level_shift = np.log(np.exp(yv - valid_forecasts).mean(axis=1, keepdims=True))
        calibrated = error + level_shift
        squared = (error**2).mean(axis=0)
        savings = {}
        for baseline in baselines:
            base_forecasts = np.stack([forecast[positions] for _, forecast in forecasts[baseline]])
            comparison = ((base_forecasts - labels)**2).mean(axis=0)
            contrast = {"improvement_pct": float(100 * (1 - squared.mean() / comparison.mean())),
                        "weekly_bootstrap_95": intervals(squared, comparison, week_ids, resamples)}
            if two_week_sensitivity:
                contrast["two_week_bootstrap_95"] = intervals(squared, comparison, groups, group_resamples)
            savings[baseline] = contrast
        results[model] = {"log_mse": float(squared.mean()),
                          "qlike": float((np.expm1(-error) + error).mean()),
                          "qlike_calibrated_on_february": float((np.expm1(-calibrated) + calibrated).mean()),
                          "seed_mse": (error**2).mean(axis=1).tolist(), "relative": savings,
                          "per_asset_mse": {asset: float(squared[asset_names == asset].mean()) for asset in TARGETS},
                          "monthly_mse": {str(month): float(squared[months == month].mean())
                                          for month in months.unique().sort_values()}}
    return len(weeks), results


def run(frames, forward=False, allocation=False, optimizer_only=False):
    features = {asset: make_examples(frame, asset, include_ewma=allocation) for asset, frame in frames.items()}
    source = pd.concat([split(features[asset], "2024-01-01", "2025-01-01") for asset in DONORS])
    future = pd.concat([features[asset] for asset in TARGETS])
    calibration = split(future, CALIBRATION_START, CALIBRATION_END)
    validation = split(future, VALIDATION_START, TEST_START)
    pilot = split(future, TEST_START, TEST_END)
    later = split(future, TEST_END, FORWARD_END) if forward else pilot.iloc[0:0]
    test = pd.concat([pilot, later])
    normalizer = source.loc[source.index < pd.Timestamp("2024-02-01"), list(FEATURES)]
    center, scale = normalizer.mean().to_numpy(), normalizer.std().to_numpy()
    if (scale <= 0).any():
        raise ValueError("Expected positive pretraining feature normalizer scales")
    x0, x, xv, xt = [(data.loc[:, list(FEATURES)].to_numpy() - center) / scale
                     for data in (source, calibration, validation, test)]
    y0, y, yv, yt = [data["correction"].to_numpy() for data in (source, calibration, validation, test)]
    assert set(source["asset"]).isdisjoint(set(test["asset"]))
    assert source["label_end"].max() < calibration.index.min() and calibration["label_end"].max() < validation.index.min()
    assert validation["label_end"].max() <= test.index.min()
    if optimizer_only:
        return {"optimizer_rows": len(y), "optimizer_parameters": len(FEATURES) + 1,
                "optimization": audit_optimization(x, y, certify=True)}
    forecasts = {"Persistence": [(np.zeros_like(yv), np.zeros_like(yt))]}
    details = {}
    for label, size in (("HAR", 3), ("Ridge all features", len(FEATURES))):
        val_forecast, forecast, penalty = select_linear(x[:, :size], y, xv[:, :size], yv, xt[:, :size])
        forecasts[label + " target only"] = [(val_forecast, forecast)]
        details[label + " target only"] = {"validation_penalty": penalty}
        prior = ridge_fit(x0[:, :size], y0, 0.002)
        val_forecast, forecast, penalty = select_linear(x[:, :size], y, xv[:, :size], yv, xt[:, :size], prior)
        forecasts[label + " transfer"] = [(val_forecast, forecast)]
        details[label + " transfer"] = {"validation_penalty": penalty}

    trading_days = source.index.normalize().unique().sort_values()
    for seed_index, seed in enumerate(SEEDS):
        initial = initialize(len(FEATURES), seed)
        validation_guess, guess, selected = tune_mlp(initial, x, y, xv, yv, xt, seed + 1)
        forecasts.setdefault("MLP target only", []).append((validation_guess, guess))
        details.setdefault("MLP target only", []).append({"finetune_steps": selected})
        order = np.random.default_rng(seed + 100).permutation(trading_days.to_numpy())
        choices = [(f"MLP {days} source days", days, None) for days in SCALES]
        choices.append(("MLP 84 source days one asset", 84, DONORS[seed_index]))
        masks = {}
        for label, days, asset in choices:
            mask = source.index.normalize().isin(order[:days])
            if asset is not None:
                mask &= source["asset"].eq(asset).to_numpy()
            masks[label] = mask
        if forward:
            shared, spread = equal_asset_time_budgets(source, seed)
            masks.update({"MLP 14 shared dates": shared, "MLP 84 spread dates": spread})
        for label, mask in masks.items():
            warmstart = train_checkpoints(initial, x0[mask], y0[mask], PILOT_STEPS, 0.002,
                                          seed + 50, (PILOT_STEPS,))[PILOT_STEPS]
            validation_guess, guess, selected = tune_mlp(warmstart, x, y, xv, yv, xt, seed + 1)
            forecasts.setdefault(label, []).append((validation_guess, guess))
            details.setdefault(label, []).append({"source_rows": int(mask.sum()), "finetune_steps": selected})
            ridge_label = label.replace("MLP", "Ridge", 1)
            prior = ridge_fit(x0[mask], y0[mask], 0.002)
            val_forecast, forecast, penalty = select_linear(x, y, xv, yv, xt, prior)
            forecasts.setdefault(ridge_label, []).append((val_forecast, forecast))
            details.setdefault(ridge_label, []).append({"source_rows": int(mask.sum()), "validation_penalty": penalty})

    sample_weeks, pilot_results = evaluate_forecasts(test, np.arange(len(pilot)), forecasts, yv, yt)
    output = {"counts": {"donor": len(source), "calibration": len(calibration), "validation": len(validation),
                         "test": len(pilot), "test_weeks": sample_weeks,
                         "hourly_gaps": {asset: int(frame["close"].isna().sum()) for asset, frame in frames.items()}},
              "models": pilot_results, "selection": details, "optimization": audit_optimization(x, y)}
    if forward:
        if later.empty or pilot["label_end"].max() > later.index.min():
            raise ValueError("Expected a separate, nonoverlapping July–December holdout")
        forward_weeks, later_results = evaluate_forecasts(test, np.arange(len(pilot), len(test)), forecasts, yv, yt,
                                                          two_week_sensitivity=True)
        output["forward_holdout"] = {"start": TEST_END, "end_exclusive": FORWARD_END,
                                     "samples": len(later), "weeks": forward_weeks, "models": later_results}
    if allocation:
        from risk_decision import decision_results

        ewma = min(EWMA_HALFLIVES, key=lambda hours: np.mean((validation[f"ewma{hours}"].to_numpy() - yv)**2))
        slot = f"ewma{ewma}"
        forecasts["EWMA"] = [(validation[slot].to_numpy(), test[slot].to_numpy())]
        periods = {"Mar–Jun": np.arange(len(pilot)), "Jul–Dec": np.arange(len(pilot), len(test))}
        frozen, _ = decision_results(validation, test, forecasts, periods)
        daily, overlap = decision_results(validation, test, forecasts, periods, True)
        output["allocation"] = {"ewma_halflife_hours": ewma,
                                "rules": frozen, "daily_reference_rules": daily, "order_overlap": overlap}
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True, help="Directory for the public monthly ZIPs")
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--forward", action="store_true", help="Also score the frozen models on July–December 2025")
    parser.add_argument("--allocation", action="store_true", help="Evaluate capped risk sizing on both test periods")
    parser.add_argument("--optimizer-only", action="store_true", help="Check the linear optimizer and stopping certificate")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.allocation and not args.forward:
        parser.error("--allocation requires --forward")
    inputs = list(sources(args.forward))
    if args.download:
        fetch_inputs(args.data, inputs)
    frames, provenance = asset_frames(args.data, inputs)
    results = run(frames, args.forward, args.allocation, args.optimizer_only)
    results["source_files"] = provenance
    args.output.write_text(json.dumps(results, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({key: value for key, value in results.items() if key != "source_files"}, indent=2))


if __name__ == "__main__":
    main()
