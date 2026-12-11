"""Evaluate wider historical factor search with fixed five-year evaluation windows."""

import argparse
from functools import lru_cache
from hashlib import sha256
from math import comb
from pathlib import Path

import numpy as np
import pandas as pd


START_YEARS = (2000, 2005, 2010, 2015, 2020)
SEARCH_SIZES = (1, 4, 16, 32, 64, 128)
TEST_MONTHS = 60


@lru_cache(maxsize=None)
def winner_weights(pool_size, search_size):
    """Chance that each fixed training rank wins a uniform subset without replacement."""
    denominator = comb(pool_size, search_size)
    weights = [
        comb(pool_size - rank - 1, search_size - 1) / denominator
        for rank in range(pool_size - search_size + 1)
    ]
    weights.extend([0.0] * (search_size - 1))
    return np.asarray(weights)


def read_inputs(returns_path, metadata_path):
    if returns_path.suffix.casefold() == ".parquet":
        returns = pd.read_parquet(returns_path)
    else:
        returns = pd.read_csv(returns_path)
    dates = pd.to_datetime(returns.pop("date"), errors="raise").dt.to_period("M")
    returns.index = pd.PeriodIndex(dates, freq="M")
    if returns.index.has_duplicates:
        raise ValueError("Expected one return row per calendar month")
    returns = returns.sort_index()

    metadata = pd.read_csv(metadata_path).set_index("Acronym")
    if not metadata.index.is_unique:
        raise ValueError("Expected one metadata record per signal acronym")
    metadata = metadata.loc[metadata["Cat.Signal"].str.strip().str.casefold() == "predictor"].copy()
    for column in ("Year", "SampleEndYear"):
        metadata[column] = pd.to_numeric(metadata[column], errors="coerce")
    return returns, metadata


def factor_windows(returns, metadata, start_year, train_months, post_publication, balanced):
    first_test_month = pd.Period(f"{start_year}-01", freq="M")
    train_index = pd.period_range(end=first_test_month - 1, periods=train_months, freq="M")
    test_index = pd.period_range(start=first_test_month, periods=TEST_MONTHS, freq="M")
    if test_index[-1] > returns.index.max():
        return pd.DataFrame(), pd.DataFrame(), 0

    eligibility_year = train_index[0].year if post_publication else start_year
    eligible = metadata.index[
        (metadata["Year"] < eligibility_year) & (metadata["SampleEndYear"] < eligibility_year)
    ]
    train = returns.reindex(index=train_index, columns=eligible).dropna(axis=1)
    train = train.loc[:, train.std() > 0]
    test = returns.reindex(index=test_index, columns=train.columns)
    incomplete = int(test.isna().any().sum())
    if balanced:
        # Sensitivity check only. It conditions on future data availability.
        test = test.dropna(axis=1)
        train = train[test.columns]
    else:
        # Keep the formation universe fixed. Stop at the first unavailable return.
        test = test.where(test.notna().cummin(), 0.0)
    return train, test, incomplete


def score_windows(returns, metadata, start_year, train_months, post_publication, balanced):
    train, test, incomplete = factor_windows(returns, metadata, start_year, train_months, post_publication, balanced)
    if train.empty:
        return pd.DataFrame(), incomplete
    scores = pd.DataFrame({
        "train_sharpe": np.sqrt(12) * train.mean() / train.std(),
        "test_sharpe": (np.sqrt(12) * test.mean() / test.std()).fillna(0.0),
        "train_gross_pct_per_year": 12 * train.mean(),
        "test_gross_pct_per_year": 12 * test.mean(),
    }).sort_index()
    return scores.sort_values("train_sharpe", ascending=False, kind="stable"), incomplete


def evaluate(scores, start_year, incomplete):
    size = len(scores)
    rows = []
    for search_size in SEARCH_SIZES:
        if search_size > size:
            continue
        weights = winner_weights(size, search_size)
        rows.append({
            "start_year": start_year,
            "pool_size": size,
            "incomplete_test_series": incomplete,
            "k": search_size,
            **dict(zip(scores.columns, weights @ scores.to_numpy(), strict=True)),
            "prob_positive_test_mean": weights @ (scores["test_gross_pct_per_year"] > 0).to_numpy(),
        })
    return rows


def compare_revisions(returns, peer, metadata):
    print("\nRevision check on common predictors, ten-year training, change from k=32 to k=128:")
    for year in START_YEARS:
        current, _ = score_windows(returns, metadata, year, 120, False, False)
        earlier, _ = score_windows(peer, metadata, year, 120, False, False)
        common = current.index.intersection(earlier.index)
        size = len(common)
        if size < 128:
            continue

        probability_change = winner_weights(size, 128) - winner_weights(size, 32)
        old_scores = earlier.loc[earlier.index.isin(common), "test_sharpe"]
        new_scores = current.loc[current.index.isin(common), "test_sharpe"]
        old_weights = pd.Series(probability_change, index=old_scores.index)
        new_weights = pd.Series(probability_change, index=new_scores.index)
        old_gain = old_weights.dot(old_scores)
        new_gain = new_weights.dot(new_scores)
        selection = (new_weights - old_weights).dot((old_scores + new_scores) / 2)
        measurement = ((old_weights + new_weights) / 2).dot(new_scores - old_scores)
        np.testing.assert_allclose(new_gain - old_gain, selection + measurement, atol=1e-12)
        print(f"{year}: n={size}; earlier={old_gain:+.4f}; current={new_gain:+.4f}; "
              f"ranking={selection:+.4f}; test-return measurement={measurement:+.4f}")


def validation_ranks(train):
    def sharpe(returns):
        volatility = returns.std()
        return (np.sqrt(12) * returns.mean() / volatility.where(volatility > 0)).fillna(-np.inf)

    early = sharpe(train.iloc[:60])
    late = sharpe(train.iloc[60:])
    worst_half = pd.concat([early, late], axis=1).min(axis=1)
    for label, values in (("ten_year", sharpe(train)), ("first_half", early),
                          ("second_half", late), ("worst_half", worst_half)):
        yield label, values.sort_values(ascending=False, kind="stable")


def compare_validation(returns, peer, metadata, signal):
    print("\nTemporal split check. Test Sharpe for both ranking versions uses corrected returns.")
    for year in START_YEARS:
        corrected, _ = score_windows(returns, metadata, year, 120, False, False)
        earlier, _ = score_windows(peer, metadata, year, 120, False, False)
        common = corrected.index.intersection(earlier.index).sort_values()
        if len(common) < 128 or signal not in common:
            continue
        print(f"{year}: n={len(common)}")
        versions = (("earlier", peer), ("corrected", returns))
        for version, history in versions:
            train, _, _ = factor_windows(history, metadata, year, 120, False, False)
            for rule, ranked in validation_ranks(train[common]):
                rank = ranked.index.get_loc(signal)
                payoff = corrected.loc[ranked.index, "test_sharpe"].to_numpy()
                statistics = []
                for size in (32, 128):
                    weights = winner_weights(len(common), size)
                    statistics.append(f"k={size}: p={weights[rank]:.5f}, test={weights @ payoff:.5f}")
                print(f"{version}, {rule}: rank={rank + 1}, score={ranked.iloc[rank]:.5f}; "
                      + "; ".join(statistics))


def risk_matrices(test):
    centered = test.to_numpy() - test.mean().to_numpy()
    lengths = np.linalg.norm(centered, axis=0)
    standardized = np.divide(centered, lengths, out=np.zeros_like(centered), where=lengths > 0)
    correlation = standardized.T @ standardized

    bottom_months = len(test) // 5
    bottom = np.argsort(test.to_numpy(), axis=0, kind="stable")[:bottom_months]
    tail = np.zeros_like(centered)
    np.put_along_axis(tail, bottom, 1.0, axis=0)
    tail[:, lengths == 0] = 0.0
    return correlation, tail.T @ tail / bottom_months, lengths > 0


def strategy_overlap(returns, metadata, balanced):
    records = []
    for year in START_YEARS:
        train, test, incomplete = factor_windows(returns, metadata, year, 120, False, balanced)
        if train.empty:
            continue
        train = train.sort_index(axis=1)
        test = test[train.columns]
        count = train.shape[1]
        order = {label: ranked.index for label, ranked in validation_ranks(train)}
        correlation, tail, active = risk_matrices(test)
        for size in SEARCH_SIZES:
            if size > count:
                continue
            weights = {
                label: pd.Series(winner_weights(count, size), index=index).loc[train.columns].to_numpy()
                for label, index in order.items()
            }
            full = weights["ten_year"]
            for right in ("ten_year", "worst_half", "second_half"):
                other = weights[right]
                same = full @ other
                both_active = full[active].sum() * other[active].sum()
                co_movement = full @ correlation @ other
                active_same = (full * other)[active].sum()
                active_different = both_active - active_same
                records.append({
                    "year": year, "n": count, "k": size, "right": right,
                    "incomplete": incomplete, "zero_risk": int(np.count_nonzero(~active)),
                    "same": same, "corr": co_movement / both_active if both_active > 0 else np.nan,
                    "corr_given_different": (co_movement - active_same) / active_different
                    if active_different > 1e-15 else np.nan,
                    "tail": (full @ tail @ other) / both_active if both_active > 0 else np.nan,
                })
    return pd.DataFrame(records)


def print_overlap(returns, metadata):
    for balanced in (False, True):
        results = strategy_overlap(returns, metadata, balanced)
        if not results.empty:
            print(f"\nIllustrative factor selection overlap; balanced={balanced}")
            print(results.round(5).to_string(index=False))
            metrics = ["same", "corr", "corr_given_different", "tail"]
            for small, large in ((1, 32), (32, 128)):
                common_years = results.loc[results["k"] == large, "year"].unique()
                matched = results[results["year"].isin(common_years) & results["k"].isin((small, large))]
                if not matched.empty:
                    print(f"\nMatched windows for k={small} and k={large}: {list(common_years)}")
                    print(matched.groupby(["k", "right"])[metrics].mean().round(5).to_string())


def isolate_revision(returns, peer, metadata, signal):
    aligned_peer = peer.reindex(index=returns.index, columns=returns.columns)
    other_columns = returns.columns.drop(signal)
    other_delta = (returns[other_columns] - aligned_peer[other_columns]).abs().max().max()
    other_missing_changes = (returns[other_columns].isna() != aligned_peer[other_columns].isna()).sum().sum()
    print(f"\nChange only {signal}; other series' maximum absolute revision: {other_delta:.3g} "
          f"percentage points; other changed missing entries: {other_missing_changes}")
    patched = peer.assign(**{signal: returns[signal]})
    compare_revisions(patched, peer, metadata)
    print(f"\nExclude {signal} from both versions:")
    compare_revisions(returns, peer, metadata.drop(index=signal))
    compare_validation(patched, peer, metadata, signal)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("returns", type=Path, help="Monthly long-short returns, in percent")
    parser.add_argument("metadata", type=Path, help="Open Source Asset Pricing SignalDoc.csv")
    parser.add_argument("--peer", type=Path, help="Earlier returns reconstruction for a revision comparison")
    parser.add_argument("--isolate", help="With --peer, compare changing only this signal, then leaving it out")
    parser.add_argument("--crowding", action="store_true", help="Measure expected overlap between two searches")
    args = parser.parse_args()
    if args.isolate and not args.peer:
        parser.error("--isolate requires --peer")
    if args.crowding and args.peer:
        parser.error("--crowding and --peer are separate analyses")
    returns, metadata = read_inputs(args.returns, args.metadata)
    for path in (args.returns, args.metadata):
        print(f"{path.name} SHA-256 = {sha256(path.read_bytes()).hexdigest()}")
    print(f"Returns from {returns.index.min()} through {returns.index.max()}; {returns.shape[1]} columns")
    if args.crowding:
        print_overlap(returns, metadata)
        return
    specifications = ((120, False, False), (60, False, False), (120, True, False), (120, False, True))
    for history_months, post_publication, balanced in specifications:
        rows = []
        for year in START_YEARS:
            scores, incomplete = score_windows(returns, metadata, year, history_months, post_publication, balanced)
            rows.extend(evaluate(scores, year, incomplete))
        print(f"\nTraining months={history_months}; post-publication training={post_publication}; balanced={balanced}")
        if rows:
            detail = pd.DataFrame(rows)
            print(detail.round(4).to_string(index=False))
            # Match windows separately at each comparison size, so pool growth cannot change the dates.
            matched = detail.merge(detail[detail.k == 1], on="start_year", suffixes=("", "_baseline"))
            metrics = [column for column in detail if column.endswith("sharpe") or column.endswith("per_year")]
            differences = pd.DataFrame({metric: matched[metric] - matched[metric + "_baseline"] for metric in metrics})
            paired = differences.groupby(matched.k).agg(["count", "mean"])
            print("Window-matched differences from k=1 (equal weights across windows):")
            print(paired.round(4).to_string())
    if args.peer:
        print(f"{args.peer.name} SHA-256 = {sha256(args.peer.read_bytes()).hexdigest()}")
        peer, _ = read_inputs(args.peer, args.metadata)
        compare_revisions(returns, peer, metadata)
        if args.isolate:
            isolate_revision(returns, peer, metadata, args.isolate)


if __name__ == "__main__":
    main()
