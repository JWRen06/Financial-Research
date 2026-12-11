"""Replay CPI release windows using forecast errors formed independently of prices."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime, time, timedelta, timezone
import hashlib
import json
import math
from pathlib import Path
import re
from urllib.parse import urlencode
from urllib.request import Request, urlopen
from zoneinfo import ZoneInfo

import numpy as np


NOWCAST_CHART = (
    "https://www.clevelandfed.org/-/media/files/webcharts/"
    "inflationnowcasting/nowcast_month.json?sc_lang=en"
)
COINBASE = "https://api.exchange.coinbase.com/products/BTC-USD/candles"
EXCLUDED_MONTHS = {
    "2025-10": "BLS did not publish an October CPI report.",
    "2025-11": "BLS did not publish one-month headline and core changes for November.",
}
NY = ZoneInfo("America/New_York")
END_MINUTES = (-10, 0, 1, 5, 20, 30)


def fetch_bytes(url):
    request = Request(url, headers={"User-Agent": "public-cpi-event-study/1.0"})
    with urlopen(request, timeout=25) as response:
        return response.read()


def sha256(raw):
    return hashlib.sha256(raw).hexdigest()


def dated_values(series, year, month):
    values = {}
    for point in series:
        if point["value"] == "":
            continue
        # Tooltip dates are attached to the values. The chart's axis omits
        # different holidays and can lag the date attached to a point.
        label = point["tooltext"].split("{br}")[1]
        if not re.fullmatch(r"\d{2}/\d{2}", label):
            raise ValueError(f"Unexpected forecast date {label!r}")
        obs_month, day = map(int, label.split("/"))
        obs_date = date(year + (obs_month < month), obs_month, day)
        if obs_date in values:
            raise ValueError(f"Duplicate forecast date {obs_date}")
        values[obs_date] = float(point["value"])
    return values


def release_events(raw, first_period="2020-12", last_period="2025-11", expected_count=58):
    events = []
    for chart in json.loads(raw):
        year, month = map(int, chart["chart"]["subcaption"].split("-"))
        period = f"{year:04d}-{month:02d}"
        if not first_period <= period <= last_period or period in EXCLUDED_MONTHS:
            continue
        fields = {item["seriesname"]: item["data"] for item in chart["dataset"]}
        headline, core = (
            dated_values(fields[name], year, month)
            for name in ("Actual CPI Inflation", "Actual Core CPI Inflation")
        )
        if len(headline) != 1 or headline.keys() != core.keys():
            raise ValueError(f"Expected exactly one common first release for {period}")
        release_date = next(iter(headline))
        if not 1 <= (release_date - date(year, month, 1)).days <= 70:
            raise ValueError(f"Unexpected release date {release_date} for {period}")
        forecast_h, forecast_c = (
            dated_values(fields[name], year, month)
            for name in ("CPI Inflation", "Core CPI Inflation")
        )
        actual = [headline[release_date], core[release_date]]
        forecasts = {}
        for lag in (1, 7):
            cutoff = release_date - timedelta(days=lag)
            vintage = max(day for day in forecast_h.keys() & forecast_c.keys() if day <= cutoff)
            forecasts[str(lag)] = {
                "date": vintage.isoformat(),
                "percent": [forecast_h[vintage], forecast_c[vintage]],
            }
        archive = f"https://www.bls.gov/news.release/archives/cpi_{release_date:%m%d%Y}.htm"
        events.append({
            "period": period,
            "release_date": release_date.isoformat(),
            "bls_archive": archive,
            "actual_percent": actual,
            "forecast": forecasts,
        })
    events.sort(key=lambda row: row["period"])
    if len(events) != expected_count or len({row["release_date"] for row in events}) != expected_count:
        raise ValueError(f"Expected {expected_count} unique releases for {first_period} through {last_period}")
    return events


def observed_prices(day):
    anchor = datetime.combine(day, time(8, 30), NY).astimezone(timezone.utc)
    # A candle labeled 08:30 covers 08:30 to 08:31. Use the close of the
    # candle that ends at each requested horizon, including the pre-event baseline.
    starts = {minute: anchor + timedelta(minutes=minute - 1) for minute in END_MINUTES}
    query = urlencode({
        "granularity": 60,
        "start": min(starts.values()).isoformat(),
        "end": (max(starts.values()) + timedelta(minutes=1)).isoformat(),
    })
    url = f"{COINBASE}?{query}"
    raw = fetch_bytes(url)
    closes = {row[0]: float(row[4]) for row in json.loads(raw)}
    prices = {str(minute): closes[int(stamp.timestamp())] for minute, stamp in starts.items()}
    if not all(math.isfinite(price) and price > 0 for price in prices.values()):
        raise ValueError(f"Invalid candle close for {day}")
    return {
        "anchor_utc": anchor.isoformat(),
        "source": url,
        "sha256": sha256(raw),
        "close_usd_by_end_minute": prices,
    }


def add_prices(event):
    release_date = date.fromisoformat(event["release_date"])
    return {
        **event,
        "announcement": observed_prices(release_date),
        "one_week_earlier": observed_prices(release_date - timedelta(days=7)),
    }


def capture(forecast_json):
    raw = forecast_json.read_bytes() if forecast_json else fetch_bytes(NOWCAST_CHART)
    events = release_events(raw)
    with ThreadPoolExecutor(max_workers=4) as pool:
        observations = list(pool.map(add_prices, events))
    return {
        "cleveland_fed_chart": NOWCAST_CHART,
        "chart_sha256": sha256(raw),
        "chart_snapshot": json.loads(raw)[0]["chart"]["_comment"],
        "excluded_periods": EXCLUDED_MONTHS,
        "events": observations,
    }


def return_at(prices, minute):
    ends = prices["close_usd_by_end_minute"]
    start, end = sorted((0, minute))
    return 10_000 * math.log(ends[str(end)] / ends[str(start)])


def ratio_interval(top, bottom, variance_top, variance_bottom, covariance):
    # Invert the normal-reference test for top - ratio * bottom.
    squared_critical = 1.959963984540054**2
    a = bottom**2 - squared_critical * variance_bottom
    b = -2 * (top * bottom - squared_critical * covariance)
    c = top**2 - squared_critical * variance_top
    if a == 0:
        if b == 0:
            return {"kind": "all_real" if c <= 0 else "empty"}
        return {"kind": "rays", "bounds": [None, -c / b] if b > 0 else [-c / b, None]}
    discriminant = b**2 - 4 * a * c
    if discriminant < 0:
        return {"kind": "all_real" if a < 0 else "empty"}
    bounds = sorted(((-b - math.sqrt(discriminant)) / (2 * a),
                     (-b + math.sqrt(discriminant)) / (2 * a)))
    return {"kind": "bounded" if a > 0 else "disjoint_rays", "bounds": bounds}


def fit_windows(surprises, returns, names, covariance_lags=0):
    design = np.column_stack((np.ones(len(surprises)), surprises))
    if np.linalg.matrix_rank(design) != design.shape[1]:
        raise ValueError("Surprise regressors are not full rank")
    weights = np.linalg.pinv(design)
    coefficients = weights @ returns
    leverage = np.sum(design.T * weights, axis=0)
    adjusted_residual = (returns - design @ coefficients) / (1 - leverage[:, None])
    first_minute = END_MINUTES.index(1)
    se_key = "bartlett_hac_se" if covariance_lags else "hc3_se"
    output = {}
    for j, name in enumerate(names, start=1):
        influence = weights[j, :, None] * adjusted_residual
        covariance = influence.T @ influence
        for lag in range(1, covariance_lags + 1):
            lagged = influence[lag:].T @ influence[:-lag]
            covariance += (1 - lag / (covariance_lags + 1)) * (lagged + lagged.T)
        beta = coefficients[j]
        output[name] = {
            "slope_bps_per_surprise_percentage_point": dict(zip(END_MINUTES, beta, strict=True)),
            se_key: dict(zip(END_MINUTES, np.sqrt(np.diag(covariance)), strict=True)),
            "covariance_lags": covariance_lags,
            "increment_from_1_to_30_minutes": {
                "slope": float(beta[-1] - beta[first_minute]),
                se_key: math.sqrt(
                    covariance[-1, -1] + covariance[first_minute, first_minute]
                    - 2 * covariance[first_minute, -1]
                ),
            },
            "share_of_30_minute_response": {
                str(minute): {
                    "estimate": float(beta[k] / beta[-1]) if beta[-1] != 0 else None,
                    "normal_reference_95_percent_set": ratio_interval(
                        beta[k], beta[-1], covariance[k, k], covariance[-1, -1],
                        covariance[k, -1],
                    ),
                }
                for k, minute in enumerate(END_MINUTES) if 0 < minute < 30
            },
        }
    return output


def cpi_directions(surprises):
    headline, core = surprises.T
    return np.column_stack(((headline + core) / 2, (headline - core) / 2))


def estimate(snapshot):
    events = snapshot["events"]
    actual = np.array([event["actual_percent"] for event in events])
    names = ["headline", "core"]
    news_returns = np.array([
        [return_at(event["announcement"], minute) for minute in END_MINUTES]
        for event in events
    ])
    placebo_returns = np.array([
        [return_at(event["one_week_earlier"], minute) for minute in END_MINUTES]
        for event in events
    ])
    surprises = {
        lag: actual - np.array([event["forecast"][lag]["percent"] for event in events])
        for lag in ("1", "7")
    }
    primary = surprises["1"]
    directional = cpi_directions(primary)
    direction_names = ["common_shift", "headline_vs_core"]
    forecast_rms = {lag: dict(zip(names, np.sqrt(np.mean(values**2, axis=0)), strict=True))
                    for lag, values in surprises.items()}
    loo = []
    for excluded in range(len(events)):
        retained = np.arange(len(events)) != excluded
        fit = fit_windows(primary[retained], news_returns[retained], names)
        loo.append([fit[name]["share_of_30_minute_response"]["1"]["estimate"] for name in names])
    return {
        "event_count": len(events),
        "first_release": events[0]["release_date"],
        "last_release": events[-1]["release_date"],
        "forecast_rms_percentage_points": forecast_rms,
        "surprise_correlation": np.corrcoef(primary.T)[0, 1],
        "joint_regression": fit_windows(primary, news_returns, names),
        "joint_regression_older_forecasts": fit_windows(surprises["7"], news_returns, names),
        "joint_regression_placebo": fit_windows(primary, placebo_returns, names),
        "joint_regression_minus_placebo": fit_windows(primary, news_returns - placebo_returns, names),
        "headline_only": fit_windows(primary[:, :1], news_returns, ["headline"]),
        "headline_only_minus_placebo": fit_windows(
            primary[:, :1], news_returns - placebo_returns, ["headline"]
        ),
        "core_only": fit_windows(primary[:, 1:], news_returns, ["core"]),
        "directional_surprise_sd_percentage_points": dict(
            zip(direction_names, np.std(directional, axis=0, ddof=1), strict=True)
        ),
        "directional_regression": fit_windows(directional, news_returns, direction_names),
        "directional_regression_lag3": fit_windows(
            directional, news_returns, direction_names, covariance_lags=3
        ),
        "directional_regression_minus_placebo": fit_windows(
            directional, news_returns - placebo_returns, direction_names
        ),
        "directional_regression_older_forecasts": fit_windows(
            cpi_directions(surprises["7"]), news_returns, direction_names
        ),
        "one_minute_share_leave_one_release_out": {
            name: [min(row[j] for row in loo), max(row[j] for row in loo)]
            for j, name in enumerate(names)
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="mode", required=True)
    acquisition = subparsers.add_parser("capture")
    acquisition.add_argument("snapshot", type=Path)
    acquisition.add_argument("--forecast-json", type=Path)
    analysis = subparsers.add_parser("estimate")
    analysis.add_argument("snapshot", type=Path)
    args = parser.parse_args()
    if args.mode == "capture":
        snapshot = capture(args.forecast_json)
        args.snapshot.write_text(json.dumps(snapshot, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    else:
        snapshot = json.loads(args.snapshot.read_text(encoding="utf-8"))
        print(json.dumps(estimate(snapshot), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
