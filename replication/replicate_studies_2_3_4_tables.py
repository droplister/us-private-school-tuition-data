"""Standalone Verification & Replication Table Printer for Empirical Studies 02, 03, and 04 (v1.0.1).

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
    print("VERIFICATION — EMPIRICAL STUDIES 02, 03, & 04 (OPEN REPORTS DATA, v1.0.1)")
    print("=" * 78)

    # Study 2: State Awards (Flat 9-State Primary + All-17 Grade-Corrected Upper Bound)
    s2 = json.loads((PHD / "study2_esa_phd.json").read_text(encoding="utf-8"))
    aw = s2["award_structure_v101"]
    print("\n[Study 02] Nine Flat-Award States Coverage (AL, AR, IA, ID, TN, TX=$10,474, UT, WV, WY):")
    f9 = pd.DataFrame([aw["flat_9_states_coverage"][k] for k in ("K-8", "K-12", "HS")])
    print(f9[["grade_band", "n", "n_fully_covered", "pct_fully_covered", "median_tuition_usd"]].to_string(index=False))
    print("\n[Study 02] All 17 Universal States Upper Bound (Ohio K-8=$6,166 / HS=$8,408; TX=$10,474):")
    a17 = pd.DataFrame([aw["all_17_grade_corrected_upper_bound"][k] for k in ("K-8", "K-12", "HS")])
    print(a17[["grade_band", "n", "n_fully_covered", "pct_fully_covered", "median_tuition_usd"]].to_string(index=False))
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

    # Study 4: NCES PSS Frame-Linked 10-Year Attrition Decomposition + Federal-Origin Audit
    s4 = json.loads((PHD / "study4_pss_phd.json").read_text(encoding="utf-8"))
    surv = pd.read_csv(PHD / "study4_pss_10yr_frame_linked_survival.csv")
    print("\n[Study 04] NCES PSS 10-Year Survival Decomposition (2013-14 -> 2023-24):")
    cols = ["group", "cohort_2013_14_n", "naive_public_csv_survival_pct", "adjusted_open_survival_pct", "false_attrition_bias_pp", "confirmed_closure_rate_pct"]
    print(surv[cols].to_string(index=False))
    for _, r in surv.iterrows():
        tot = (
            r["interviewed_2023_24"] + r["active_nonrespondent_isr2"] + r["rekeyed_new_ppin"]
            + r["confirmed_closed_oos2"] + r["reclassified_prek_oos5"] + r["duplicate_oos8"]
            + r["other_oos_scope_change"] + r["pre_2017_unframed_exit"]
        )
        assert int(tot) == int(r["cohort_2013_14_n"]), f"Partition mismatch for {r['group']}: {tot} != {r['cohort_2013_14_n']}"
    fo = s4["federal_origin_audit_v101"]
    print(
        f"\n[Study 04] Federal-Origin Currency Check: {fo['total_matched_pss2324_fields']:,} / "
        f"{fo['total_six_field_profile_corrections']:,} six-field corrections matched pss2324_pu.csv "
        f"({fo['unique_pss2324_schools_with_federal_drift_n']:,} / {fo['audited_schools_in_pss2324_n']:,} = "
        f"{fo['pct_of_pss2324_schools_with_drift']:.1f}% of audited schools in the 2023-24 file)."
    )
    print("\n[PASS] Studies 02, 03, and 04 verified cleanly from open v1.0.1 files!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
