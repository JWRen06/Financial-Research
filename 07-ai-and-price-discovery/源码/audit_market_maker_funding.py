"""Check what market makers' financing disclosures say about balance and rate paths."""

import argparse
from datetime import date
from fractions import Fraction
import json
from pathlib import Path


SEC = "https://www.sec.gov/Archives/edgar/data/1592386/"
VIRTU_FILINGS = {
    "2024-09-30": "000159238624000101",
    "2024-12-31": "000159238626000009",  # Comparative balances in the 2025 10-K.
    "2025-03-31": "000159238625000080",
    "2025-06-30": "000159238625000123",
    "2025-09-30": "000159238625000149",
    "2025-12-31": "000159238626000009",
    "2026-03-31": "000159238626000016",
    "2026-06-30": "000159238626000028",
    "2026-09-30": "000159238626000034",
}
VIRTU_SNAPSHOTS = {
    # Period-end outstanding balance ($m), weighted annual rate (%).
    "2024-09-30": (143.940, 7.26),
    "2024-12-31": (122.953, 6.69),
    "2025-03-31": (158.076, 6.64),
    "2025-06-30": (174.386, 6.52),
    "2025-09-30": (123.218, 6.27),
    "2025-12-31": (203.816, 5.71),
    "2026-03-31": (398.529, 5.67),
    "2026-06-30": (261.259, 5.70),
    "2026-09-30": (272.230, 6.11),
}
VIRTU_QUARTER_INTEREST = {
    "2025-03-31": 2.5,
    "2025-06-30": 2.5,
    "2025-09-30": 3.0,
    "2026-03-31": 4.1,
    "2026-06-30": 5.6,
    "2026-09-30": 2.6,
}
VIRTU_ANNUAL_AND_NINE_MONTH_INTEREST = {"2024": (9.7, 7.4), "2025": (10.3, 8.0)}
FLOW_FILINGS = {
    "2024 annual": ("https://www.flowtraders.com/media/yxgpd4ii/flow-traders-annual-report-2024.pdf", "Trading payables, PDF p. 120"),
    "2025 H1": ("https://www.flowtraders.com/media/cj4dlg0o/half-year-report-2025_flow-traders.pdf", "Trading payables, printed p. 46"),
    "2025 annual": ("https://www.flowtraders.com/media/2s2pdl01/flow-traders-annual-report-2025.pdf", "Trading payables and interest rate risk, printed pp. 129 and 141"),
    "2026 H1": ("https://www.flowtraders.com/media/3l4fhfyk/half-year-report-2026_final.pdf", "Consolidated profit or loss and trading payables, printed pp. 27, 42–43"),
}


def increase_pct(old, new):
    return 100 * (new / old - 1)


def quarter_check(start, end, interest, interest_rounding, day_basis):
    days = (date.fromisoformat(end) - date.fromisoformat(start)).days
    factor = days / (100 * day_basis)
    b_start, r_start = VIRTU_SNAPSHOTS[start]
    b_end, r_end = VIRTU_SNAPSHOTS[end]
    # Widen the published endpoint bounds for the precision in the filings.
    b_low, b_high = min(b_start, b_end) - 0.0005, max(b_start, b_end) + 0.0005
    r_low, r_high = min(r_start, r_end) - 0.005, max(r_start, r_end) + 0.005
    estimated = factor * (b_start * r_start + b_end * r_end) / 2
    model_low, model_high = factor * b_low * r_low, factor * b_high * r_high
    actual_low, actual_high = interest - interest_rounding, interest + interest_rounding
    relation = "overlap"
    if actual_high < model_low:
        relation = "below"
    elif actual_low > model_high:
        relation = "above"
    return {
        "days": days,
        "reported_interest_m": interest,
        "reported_interest_rounding_halfwidth_m": interest_rounding,
        "endpoint_average_interest_m": estimated,
        "interest_if_both_series_stay_between_endpoints_m": [model_low, model_high],
        "observed_interest_vs_conditional_range": relation,
        "average_balance_if_rates_stay_between_endpoints_m": [
            actual_low / (factor * r_high), actual_high / (factor * r_low),
        ],
        "effective_rate_upper_if_average_balance_at_least_lower_endpoint_pct": actual_high / (factor * b_low),
    }


def margin_example():
    margin = (1, 3)
    budget = 4
    results = {}
    for edge in ((2, 4), (2, 5)):
        capital_price = Fraction(sum(m * a for m, a in zip(margin, edge)) - budget,
                                 sum(m * m for m in margin))
        quantities = [a - capital_price * m for m, a in zip(margin, edge)]
        used = sum(m * q for m, q in zip(margin, quantities))
        if capital_price <= 0 or min(quantities) <= 0 or used != budget:
            raise ValueError("Expected an interior allocation with a binding margin budget")
        profit = sum(a * q - q * q / 2 for a, q in zip(edge, quantities))
        results[str(edge[1])] = {
            "edge": edge,
            "margin_shadow_price": float(capital_price),
            "notional_by_product": [float(q) for q in quantities],
            "total_notional": float(sum(quantities)),
            "margin_used": float(used),
            "conditional_profit": float(profit),
        }
    return {"margin_per_notional": margin, "margin_budget": budget, "allocations": results}


def audit():
    dates = list(VIRTU_SNAPSHOTS)
    interest = {end: (amount, 0.05) for end, amount in VIRTU_QUARTER_INTEREST.items()}
    for year, (annual, through_september) in VIRTU_ANNUAL_AND_NINE_MONTH_INTEREST.items():
        # Two independently rounded disclosures can introduce up to $0.10m.
        interest[f"{year}-12-31"] = (round(annual - through_september, 1), 0.10)
    checks = {
        str(basis): {end: quarter_check(start, end, *interest[end], basis) for start, end in zip(dates, dates[1:])}
        for basis in (365, 360)
    }
    failures = {
        basis: [end for end, result in rows.items() if result["observed_interest_vs_conditional_range"] != "overlap"]
        for basis, rows in checks.items()
    }

    flow_draw = {"2024-12-31": 1884.583, "2025-06-30": 3029.630, "2025-12-31": 2719.665, "2026-06-30": 4346.526}
    flow_limit_2024 = {"original": 5041, "global_counterparties_comparative": 11364}
    flow_expense = {"2025H1": 72.640, "2026H1": 99.634}
    return {
        "virtu_sources": {
            as_of: f"{SEC}{accession}/virt-{('2025-12-31' if as_of == '2024-12-31' else as_of).replace('-', '')}.htm"
            for as_of, accession in VIRTU_FILINGS.items()
        },
        "virtu_source_section": "Borrowings — Prime Brokerage Credit Facilities",
        "virtu_period_end": {key: {"drawn_usd_m": b, "annual_rate_pct": r} for key, (b, r) in VIRTU_SNAPSHOTS.items()},
        "virtu_annual_and_nine_month_interest_m": VIRTU_ANNUAL_AND_NINE_MONTH_INTEREST,
        "virtu_quarter_checks_by_day_basis": checks,
        "virtu_violations_by_day_basis": failures,
        "flow_sources": FLOW_FILINGS,
        "flow_portfolio_credit_drawn_eur_m": flow_draw,
        "flow_2024_same_date_limit_eur_m": flow_limit_2024,
        "flow_2024_same_date_drawn_to_reported_limit_pct": {
            key: 100 * flow_draw["2024-12-31"] / limit for key, limit in flow_limit_2024.items()
        },
        "flow_trading_financial_expenses_eur_m": flow_expense,
        "flow_h1_yoy_drawn_change_pct": increase_pct(flow_draw["2025-06-30"], flow_draw["2026-06-30"]),
        "flow_h1_yoy_expense_change_pct": increase_pct(flow_expense["2025H1"], flow_expense["2026H1"]),
        "margin_allocation_example": margin_example(),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    report = json.dumps(audit(), ensure_ascii=False, indent=2) + "\n"
    if args.output:
        args.output.write_text(report, encoding="utf-8")
    else:
        print(report, end="")


if __name__ == "__main__":
    main()
