"""Vary same-date overlap while reusing exactly the same asset-date cells."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import pandas as pd

import audit_compute_allocation as allocation
import audit_target_adaptation as target
import run_study as study


STRATA = 14
OVERLAP_LEVELS = (1, 2, 3, 6)
REPETITIONS = len(study.DONORS)
WAVES = 12
WIDTH = 24
DATE_SEED = 32719
INITIAL_SEED = 2101
INITIAL_SEED_STEP = 131
FIT_NAMES = ("ridge_frozen", "mlp_frozen", "ridge_adapted", "mlp_adapted")


def matched_partitions(source, seed):
    dates = source.index.normalize()
    assets = source["asset"].to_numpy()
    counts = pd.crosstab(dates, assets).reindex(columns=study.DONORS)
    complete_dates = counts.index[counts.eq(6).all(axis=1)].to_numpy()
    rng = np.random.default_rng(seed)
    masks = {level: np.zeros((REPETITIONS, len(source)), dtype=bool) for level in OVERLAP_LEVELS}
    for stratum in np.array_split(complete_dates, STRATA):
        selected = rng.choice(stratum, size=REPETITIONS, replace=False)
        for slot, asset in enumerate(rng.permutation(study.DONORS)):
            cells = [((dates == day) & (assets == asset)) for day in selected]
            for level, partitions in masks.items():
                shift = (slot % level) * (REPETITIONS // level)
                for rep in range(REPETITIONS):
                    partitions[rep] |= cells[(rep + shift) % REPETITIONS]
    combined = masks[1].sum(axis=0)
    assert np.count_nonzero(combined) == STRATA * REPETITIONS**2 * 6
    for level, partitions in masks.items():
        np.testing.assert_array_equal(partitions.sum(axis=0), combined)
        for mask in partitions:
            assert mask.sum() == 504 and len(np.unique(dates[mask])) == STRATA * level
            assert set(source.loc[mask, "asset"].value_counts()) == {84}
    return masks, combined.astype(bool)


def fit_wave(source, x, y, wave):
    x_source, x_calibration, x_validation, x_test = x
    y_source, y_calibration, y_validation, y_test = y
    masks, union = matched_partitions(source, DATE_SEED + wave)
    model_seed = INITIAL_SEED + INITIAL_SEED_STEP * wave
    initial = study.initialize(len(study.FEATURES), model_seed, width=WIDTH)
    pooled = study.ridge_fit(x_source[union], y_source[union], .002)
    design = np.column_stack((np.ones(len(x_source)), x_source))
    scores = (design @ pooled - y_source)[:, None] * design
    common_gradient = scores[union].mean(axis=0)
    gradient_variance = {}
    predictions = {name: {} for name in FIT_NAMES}
    for level, partitions in masks.items():
        gradient = np.stack([scores[mask].mean(axis=0) for mask in partitions])
        np.testing.assert_allclose(gradient.mean(axis=0), common_gradient, atol=2e-14, rtol=0)
        gradient_variance[level] = float(np.mean(np.sum((gradient - common_gradient) ** 2, axis=1)))
        estimates = {name: [] for name in FIT_NAMES}
        for mask in partitions:
            source_x, source_y = x_source[mask], y_source[mask]
            ridge = study.ridge_fit(source_x, source_y, .002)
            estimates["ridge_frozen"].append(study.linear_predict(x_test, ridge))
            estimates["ridge_adapted"].append(study.select_linear(
                x_calibration, y_calibration, x_validation, y_validation, x_test, ridge)[1])
            steps = study.PILOT_STEPS
            pretrained = study.train_checkpoints(initial, source_x, source_y, steps, .002,
                                                 model_seed + 50, (steps,))[steps]
            estimates["mlp_frozen"].append(study.predict(pretrained, x_test))
            estimates["mlp_adapted"].append(study.tune_mlp(
                pretrained, x_calibration, y_calibration, x_validation, y_validation, x_test, model_seed + 1)[1])
        for name, draws in estimates.items():
            matrix = np.stack(draws)
            mean_loss = np.mean((matrix - y_test) ** 2, axis=0)
            ensemble_loss = (matrix.mean(axis=0) - y_test) ** 2
            dispersion = matrix.var(axis=0)
            np.testing.assert_allclose(mean_loss, ensemble_loss + dispersion, atol=1e-12, rtol=1e-13)
            predictions[name][level] = np.stack((mean_loss, ensemble_loss, dispersion))
    return predictions, gradient_variance, sha256(union.tobytes()).hexdigest()


def block_summary(base, candidate, dates, block_days):
    """Resample paired selection waves and contiguous UTC time blocks."""
    blocks = (dates - dates.min()).days // block_days
    counts = np.bincount(blocks)
    columns = [blocks == block for block in range(len(counts))]
    base_sums = np.stack([base[:, mask].sum(axis=1) for mask in columns], axis=1)
    candidate_sums = np.stack([candidate[:, mask].sum(axis=1) for mask in columns], axis=1)
    rng = np.random.default_rng(9317 + block_days)
    wave_draws = rng.integers(len(base), size=(3000, len(base)))
    block_draws = rng.integers(len(counts), size=(3000, len(counts)))
    denominator = base_sums[wave_draws[:, :, None], block_draws[:, None, :]].sum(axis=(1, 2))
    numerator = candidate_sums[wave_draws[:, :, None], block_draws[:, None, :]].sum(axis=(1, 2))
    return {"blocks": len(counts), "paired_interval_pct": np.quantile(100 * (1 - numerator / denominator),
                                                                      [.025, .975]).tolist()}


def summarize(waves, test, slices):
    results = {}
    for name in FIT_NAMES:
        results[name] = {}
        for period, window in slices.items():
            panel = {level: np.stack([wave[name][level][:, window] for wave in waves])
                     for level in OVERLAP_LEVELS}
            base = panel[1][:, 0]
            candidate = panel[6][:, 0]
            view = {STRATA * level: dict(zip(("mean_mse", "ensemble_mse", "prediction_dispersion"),
                                            values.mean(axis=(0, 2)).tolist(), strict=True))
                    for level, values in panel.items()}
            components = (panel[1] - panel[6]).mean(axis=(0, 2))
            view["spread_vs_shared"] = {
                "gain_pct": float(100 * (1 - candidate.mean() / base.mean())),
                "mse_difference": float(components[0]),
                "ensemble_mse_difference": float(components[1]),
                "dispersion_difference": float(components[2]),
                "waves_spread_lower": int((candidate.mean(axis=1) < base.mean(axis=1)).sum()),
                "by_wave_gain_pct": (100 * (1 - candidate.mean(axis=1) / base.mean(axis=1))).tolist(),
            }
            if period != "2026_Nov":
                view["spread_vs_shared"]["paired_two_week"] = block_summary(base, candidate, test.index[window], 14)
            results[name][period] = view
    return results


def prepare_study(data, november_archive, include_returns=False):
    project = Path(__file__).parent
    reference = json.loads((project / "算力分配结果.json").read_text(encoding="utf-8"))
    later = json.loads((project / "模型组合结果.json").read_text(encoding="utf-8"))
    records = list(study.sources(forward=True, extra_holdout=True, extra_holdout_months=10))
    frames, provenance = study.asset_frames(data, records)
    if provenance != reference["source_files"] | later["additional_source_files"]:
        raise ValueError("Prior monthly inputs do not match their established hashes")
    november = target.append_november(frames, november_archive)
    source, test, x, y, slices, validation = allocation.prepare(frames, target.PERIODS,
                                                                include_returns=include_returns)
    return source, test, x, y, slices, validation, november


def analyze(data, november_archive):
    source, test, x, y, slices, _, november = prepare_study(data, november_archive)
    runs = [fit_wave(source, x, y, wave) for wave in range(WAVES)]
    predictions, gradient, hashes = zip(*runs, strict=True)
    assert len(set(hashes)) == WAVES
    return {"source_rows_per_fit": 504, "pretraining_steps": study.PILOT_STEPS, "width": WIDTH,
            "test_counts": {name: window.stop - window.start for name, window in slices.items()},
            "november_source_files": november, "waves": WAVES, "fits_per_wave_per_setting": REPETITIONS,
            "matched_source_hashes": hashes,
            "linear_source_gradient_variance": {STRATA * level: [wave[level] for wave in gradient]
                                               for level in OVERLAP_LEVELS},
            "results": summarize(predictions, test, slices)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--november-archive", type=Path, default=target.NOVEMBER_ARCHIVE)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = analyze(args.data, args.november_archive)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
