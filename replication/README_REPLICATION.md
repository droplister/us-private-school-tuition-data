# Replication Package — PrivateSchool.org Empirical Research Series (2026)

This folder provides deterministic Python replication scripts and open CSV inputs corresponding to **Empirical Studies No. 01–04** published by [PrivateSchool.org](https://privateschool.org).

## Software Requirements

- Python 3.10+
- `numpy`, `scipy`, `pandas`, `scikit-learn` (uses the built-in HiGHS linear-programming solver for exact unregularized quantile regression)

```bash
pip install numpy scipy pandas scikit-learn
```

## Quick Execution

```bash
# Replicate Study 01 national benchmarks, bootstrap 95% CIs, CR1 Metro-FE OLS/WLS,
# HiGHS LP quantile regressions (Q25-Q90), and Oaxaca-Blinder decomposition from public CSV:
python replicate_study1_tuition.py

# Verify & print all headline tables and partition identities for Studies 02, 03, and 04:
python replicate_studies_2_3_4_tables.py
```

## Study-to-Data & Table Mapping

| Empirical Study | Primary Public Input Files | Key Estimators |
|---|---|---|
| **01. Private School Tuition (2026–27)** | `dataset/schools_tuition_2026_27.csv`, `dataset/summary_by_state_2026_27.csv`, `reports_data/phd/study1_*.csv` | 5-fold OOF Logistic IPW (`AUC=0.728`, max `\|SMD\|=0.030`), 1,000-rep Bootstrap 95% CIs, Liang–Zeger CR1 State-Clustered OLS/WLS (`193` Metro FE, `R²=0.786`), Exact LP Quantiles (`Q25–Q90`), Neumark Oaxaca–Blinder Decomposition |
| **02. State ESA & Voucher Coverage** | `reports_data/esa_voucher_coverage_2026_27.csv`, `reports_data/phd/study2_*.csv` | Grade-band & within-state metro coverage with Wilson & Bootstrap 95% CIs, CR1 State-Clustered Participating Selection OLS (`N=2,807`), State Mann–Whitney U tests |
| **03. IRS Form 990 Nonprofit Economics** | `reports_data/phd/study3_990_balanced_panel_2020_2024.csv`, `reports_data/irs_990_*.csv` | BLS CPI-U deflated 2020–2024 balanced panel (`N=2,505`), 1%–99% winsorization & strict TY2024 robustness, Lorenz/Gini endowment concentration (`$35.34B`), CR1 Schedule I discount regressions |
| **04. Auditing the Federal NCES PSS** | `reports_data/phd/study4_*.csv`, `reports_data/pss_audit_*.csv` | Multi-frame (`frame2017-18`..`frame2023-24`) + address/name record linkage (`N=20,705` cohort), Wilson score 95% CIs on per-field discrepancy rates (`N=17,094`) |

## Note on Microdata Privacy & Reproducibility Scope

- `replicate_study1_tuition.py` runs **100% standalone** against `dataset/schools_tuition_2026_27.csv` (`7,542` schools, CC BY 4.0) with zero proprietary dependencies. Note that the full IPW selection-propensity model (Table 2) and Model (5) founding-age/990 specification incorporate the broader `17,054`-school profiled universe (including non-publishing schools and IRS 990 indicators), whose exact diagnostic outputs are archived in `reports_data/phd/study1_tuition_phd.json` and `study1_ipw_covariate_balance.csv`.
- All random seeds are fixed (`2026`, `101`, `102`, `106`, etc.) for exact bit-level reproducibility across platforms.

## License

- **Datasets (`dataset/*.csv`, `reports_data/**/*.csv`):** CC BY 4.0 (Attribution to PrivateSchool.org)
- **Replication Code (`replication/*.py`):** MIT License
