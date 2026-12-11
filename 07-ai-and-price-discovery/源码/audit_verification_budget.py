"""Price a finite review queue in a controlled factor-family stress test."""

import argparse
import json
from hashlib import sha256
from math import comb
from pathlib import Path

import numpy as np

from audit_factor_search import (
    START_YEARS,
    factor_windows,
    read_inputs,
    risk_matrices,
    score_windows,
    winner_weights,
)


def selection_mass(clean_count, affected_count, k):
    """Return joint mass of affected count and rank of best unaffected candidate."""
    denominator = comb(clean_count + affected_count, k)
    minimum = max(0, k - clean_count)
    maximum = min(k, affected_count)
    for affected in range(minimum, maximum + 1):
        clean = k - affected
        probability = comb(affected_count, affected) * comb(clean_count, clean) / denominator
        weights = winner_weights(clean_count, clean) if clean else np.zeros(clean_count)
        yield affected, clean, probability, probability * weights


def budget_curves(clean_scores, before, affected_count, k, risk=None):
    """Each unaffected winner needs an approval after higher-ranked rejections."""
    clean_scores = np.asarray(clean_scores)
    clean_count = len(clean_scores)
    ranks = np.arange(clean_count)
    budgets = np.arange(1, min(k, affected_count + 1) + 1)
    approvals = np.zeros((2, len(budgets), clean_count))
    audit_mass = np.zeros(approvals.shape[:2])
    all_affected = 0.0

    for affected, clean, probability, rank_mass in selection_mass(clean_count, affected_count, k):
        if not clean:
            all_affected += probability
            audit_mass[0] += probability * np.minimum(budgets, affected)
            audit_mass[1] += probability
            continue
        affected_ahead = affected * (ranks >= before)
        for row, required in enumerate((affected_ahead + 1, (affected_ahead > 0) + 1)):
            passes = budgets[:, None] >= required
            approvals[row] += passes * rank_mass
            audit_mass[row] += np.minimum(budgets[:, None], required) @ rank_mass

    limit = 1 - all_affected
    probabilities = approvals.sum(axis=-1)
    score_mass = approvals @ clean_scores
    np.testing.assert_allclose(probabilities[:, -1], limit, atol=1e-12)
    np.testing.assert_array_less(-1e-12, probabilities[1] - probabilities[0])
    output = {
        "valid_candidate_present": limit,
        "independent_audits": summarize(budgets, probabilities[0], score_mass[0], audit_mass[0]),
        "family_audits": summarize(budgets, probabilities[1], score_mass[1], audit_mass[1]),
    }
    pairings = {"both_candidate_audits": (0, 0), "candidate_and_family": (0, 1), "both_family_audits": (1, 1)}
    output["two_firms_independent_draws"] = {
        label: {
            str(budget): pair_metrics(x, y, risk)
            for budget, x, y in zip(budgets, approvals[left], approvals[right], strict=True)
        }
        for label, (left, right) in pairings.items()
    }
    return output


def pair_metrics(left, right, risk):
    both = left.sum() * right.sum()
    same = left @ right
    result = {
        "both_approve_probability": float(both),
        "both_approve_same_factor_probability": float(same),
        "same_factor_given_both_approve": float(same / both) if both > 0 else None,
    }
    if risk is not None:
        correlation, tail_overlap, active = risk
        active_mass = left[active].sum() * right[active].sum()
        result.update({
            "both_approve_nonconstant_test_returns_probability": float(active_mass),
            "mean_return_correlation_given_both_nonconstant": (
                float(left @ correlation @ right / active_mass) if active_mass > 0 else None
            ),
            "mean_lower_tail_overlap_given_both_nonconstant": (
                float(left @ tail_overlap @ right / active_mass) if active_mass > 0 else None
            ),
        })
    return result


def summarize(budgets, probabilities, score_mass, audit_mass):
    by_budget = {
        str(int(budget)): {
            "approved_probability": float(approval),
            "mean_audits": float(audits),
            "mean_test_sharpe_given_approval": float(scores / approval) if approval > 0 else None,
        }
        for budget, approval, audits, scores in zip(budgets, probabilities, audit_mass, score_mass, strict=True)
    }
    reaches_target = np.flatnonzero(probabilities >= 0.95)
    return {
        "min_budget_for_95_percent": int(budgets[reaches_target[0]]) if len(reaches_target) else None,
        "budgets": by_budget,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("corrected", type=Path)
    parser.add_argument("earlier", type=Path)
    parser.add_argument("metadata", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    corrected, meta = read_inputs(args.corrected, args.metadata)
    earlier, _ = read_inputs(args.earlier, args.metadata)
    affected = "AnnouncementReturn"
    report = {
        "affected_factor": affected,
        "scenario": "One observed issue, cloned at its old rank; affected candidates are held for repair.",
        "source_hashes": {
            path.name: sha256(path.read_bytes()).hexdigest()
            for path in (args.corrected, args.earlier, args.metadata)
        },
        "periods": {},
    }
    for year in START_YEARS:
        repaired, _ = score_windows(corrected, meta, year, 120, False, False)
        stale, _ = score_windows(earlier, meta, year, 120, False, False)
        if repaired.empty or stale.empty:
            continue
        old_rank = stale.index.intersection(repaired.index, sort=False)
        if len(old_rank) < 128 or affected not in old_rank:
            continue
        before = old_rank.get_loc(affected)
        eligible = old_rank.drop(affected)
        clean_payoffs = repaired.loc[eligible, "test_sharpe"].to_numpy()
        _, test, _ = factor_windows(corrected, meta, year, 120, False, False)
        risk = risk_matrices(test[eligible])
        compare = {}
        for variants in (1, 8, 16):
            for k in (32, 128):
                compare[f"{variants}_variants_{k}_draws"] = budget_curves(clean_payoffs, before, variants, k, risk)
        report["periods"][str(year)] = {
            "original_pool": len(old_rank), "earlier_factor_rank": before + 1, "comparisons": compare,
        }
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
