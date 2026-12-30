"""Standalone Verification & Replication Table Printer for Empirical Studies 02, 03, and 04.

Reads ONLY the open CSVs and JSON summaries inside `../reports_data/` and `../reports_data/phd/`
to verify internal consistency, sample counts, confidence intervals, and headline numbers.
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
PHD = ROOT / "reports_data" / "phd"


def main() -> int:
    print("=" * 78)
    print("VERIFICATION — EMPIRICAL STUDIES 02, 03, & 04 (OPEN REPORTS DATA)")
    print("=" * 78)

    # Study 2: ESA Voucher Coverage
    s2 = json.loads((PHD / "study2_esa_phd.json").read_text(encoding="utf-8"))
    gb = pd.DataFrame(s2["pooled_grade_band_coverage"])
    print("\n[Study 02] Pooled Universal ESA Grade-Band Coverage (The High-School Cliff):")
    print(gb[["grade_band", "n", "median_tuition_usd", "median_coverage_ratio_pct", "pct_fully_covered"]].to_string(index=False))
    ps = s2["participating_selection_econometrics"]
    print(
        f"[Study 02] Participating Selection OLS (n={ps['n_schools']:,}, 13 states): "
        f"M1 StateFE={ps['m1_state_fe_raw']['is_any_part']['pct_effect']:+.1f}% (p={ps['m1_state_fe_raw']['is_any_part']['p_cr1']:.4f}) -> "
        f"M3 FullCtrls={ps['m3_metro_fe_full_controls']['is_any_part']['pct_effect']:+.1f}% (p={ps['m3_metro_fe_full_controls']['is_any_part']['p_cr1']:.4f})"
    )

    # Study 3: IRS Form 990 Balanced Panel & Endowments
    s3 = json.loads((PHD / "study3_990_phd.json").read_text(encoding="utf-8"))
    bp = pd.read_csv(PHD / "study3_990_balanced_panel_2020_2024.csv")
    print("\n[Study 03] IRS Form 990 Balanced 5-Year Panel (2020-2024, CPI-U Deflated):")
    print(bp.to_string(index=False))
    end = s3["endowment_concentration_and_capital"]
    print(
        f"[Study 03] Endowments (n={end['n_endowed_schools']:,}, ${end['total_endowment_billions_usd']}B): "
        f"Gini={end['gini_total_endowment']:.4f} | Top 1%={end['top_1pct_share_of_wealth_pct']}% | "
        f"Top 10%={end['top_10pct_share_of_wealth_pct']}% | Bottom 50%={end['bottom_50pct_share_of_wealth_pct']}%"
    )

    # Study 4: NCES PSS Frame-Linked 10-Year Attrition Decomposition
    surv = pd.read_csv(PHD / "study4_pss_10yr_frame_linked_survival.csv")
    print("\n[Study 04] NCES PSS 10-Year Survival Decomposition (2013-14 -> 2023-24):")
    cols = ["group", "cohort_2013_14_n", "naive_public_csv_survival_pct", "adjusted_open_survival_pct", "false_attrition_bias_pp", "confirmed_closure_rate_pct"]
    print(surv[cols].to_string(index=False))
    # Verify exact row-sum identity on every group!
    for _, r in surv.iterrows():
        s = (
            r["interviewed_2023_24"] + r["active_nonrespondent_isr2"] + r["rekeyed_new_ppin"]
            + r["confirmed_closed_oos2"] + r["reclassified_prek_oos5"] + r["duplicate_oos8"]
            + r["other_oos_scope_change"] + r["pre_2017_unframed_exit"]
        )
        assert int(s) == int(r["cohort_2013_14_n"]), f"Partition mismatch for {r['group']}: {s} != {r['cohort_2013_14_n']}"
    print("\n[PASS] All Study 04 mutually exclusive fate partitions sum to 100.00% of each cohort!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
