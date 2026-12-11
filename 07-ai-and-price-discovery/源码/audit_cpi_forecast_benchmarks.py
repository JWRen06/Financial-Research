"""Compare raw event-price covariances across predetermined CPI forecasts."""

import argparse
from datetime import date, timedelta
import json
from pathlib import Path

import numpy as np

from audit_cpi_announcement_windows import cpi_directions, ratio_interval, return_at


MINUTES = (-10, 1, 30)
NEWS_DIRECTIONS = ("headline", "core", "common_shift", "headline_vs_core")
REFERENCE_Z = 1.959963984540054


def covariance_products(predictors, returns):
    centered_forecast = predictors - predictors.mean(axis=0)
    centered_returns = returns - returns.mean(axis=0)
    return centered_forecast[:, :, None] * centered_returns[:, None, :]


def covariance_of_means(products, lags):
    n = len(products)
    influences = products - products.mean(axis=0)
    covariance = influences.T @ influences
    for lag in range(1, lags + 1):
        lag_products = influences[lag:].T @ influences[:-lag]
        covariance += (1 - lag / (lags + 1)) * (lag_products + lag_products.T)
    return covariance / (n * (n - 1))


def summarize(products, lags, include_ratio):
    points = products.mean(axis=0)
    uncertainty = covariance_of_means(products, lags)
    widths = REFERENCE_Z * np.sqrt(np.diag(uncertainty))
    out = {"covariance_bps_times_percentage_points": dict(zip(MINUTES, points.tolist(), strict=True)),
           "normal_reference_95_intervals": dict(zip(MINUTES,
                                                       np.column_stack((points - widths, points + widths)).tolist(),
                                                       strict=True))}
    if include_ratio:
        early = MINUTES.index(1)
        late = MINUTES.index(30)
        out["one_minute_share"] = float(points[early] / points[late]) if points[late] != 0 else None
        out["one_minute_share_95_set"] = ratio_interval(points[early], points[late], uncertainty[early, early],
                                                        uncertainty[late, late], uncertainty[early, late])
    return out


def report(snapshot):
    events = snapshot["events"]
    release_days = [row["release_date"] for row in events]
    if release_days != sorted(set(release_days)):
        raise ValueError("Expected one observation per release, in chronological order")
    actual = np.array([row["actual_percent"] for row in events])
    forecasts = {}
    for lag in ("1", "7"):
        delay = timedelta(days=int(lag))
        if any(date.fromisoformat(row["forecast"][lag]["date"]) > date.fromisoformat(row["release_date"]) - delay
               for row in events):
            raise ValueError("A public forecast falls after its declared information cutoff")
        forecasts[lag] = np.array([row["forecast"][lag]["percent"] for row in events])
    returns = np.array([[return_at(row["announcement"], end) for end in MINUTES] for row in events])
    benchmarks = {"actual_without_subtraction": actual, "latest_public_forecast": actual - forecasts["1"],
                  "older_public_forecast": actual - forecasts["7"]}
    products = {name: covariance_products(np.column_stack((values, cpi_directions(values))), returns)
                for name, values in benchmarks.items()}
    latest = products["latest_public_forecast"]
    differences = {"latest_minus_raw": latest - products["actual_without_subtraction"],
                   "latest_minus_older": latest - products["older_public_forecast"]}
    forecast_update = forecasts["1"] - forecasts["7"]
    neg_update_products = covariance_products(-np.column_stack((forecast_update, cpi_directions(forecast_update))),
                                               returns)
    np.testing.assert_allclose(differences["latest_minus_older"], neg_update_products, atol=1e-12)
    output = {"events": len(events), "newer_and_older_forecasts_differed": int(np.any(forecast_update != 0, axis=1).sum()),
              "benchmark_covariances": {}, "paired_benchmark_differences": {}}
    for table, collection, ratios in (("benchmark_covariances", products, True),
                                      ("paired_benchmark_differences", differences, False)):
        for name, influence in collection.items():
            output[table][name] = {
                direction: {str(lags): summarize(influence[:, j, :], lags, ratios) for lags in (0, 3)}
                for j, direction in enumerate(NEWS_DIRECTIONS)
            }
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("snapshot", type=Path)
    args = parser.parse_args()
    print(json.dumps(report(json.loads(args.snapshot.read_text(encoding="utf-8"))), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
