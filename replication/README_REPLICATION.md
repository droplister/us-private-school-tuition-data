# Replication Package — PrivateSchool.org Empirical Research Series (v1.0.1)

This folder provides deterministic Python replication scripts and open CSV inputs corresponding to **Empirical Studies No. 01–05** published by Dan Anderson / [PrivateSchool.org](https://privateschool.org/reports).

## Software Requirements

- Python 3.10+
- `numpy`, `scipy`, `pandas`, `scikit-learn` (uses the built-in HiGHS linear-programming solver for exact unregularized quantile regression)

```bash
pip install numpy scipy pandas scikit-learn
```

## Quick Execution (Zero Private Dependencies)

Run directly from a fresh clone or Zenodo download:

```bash
# Study 01: National tuition benchmarks, bootstrap 95% CIs, CR1 Metro-FE OLS/WLS,
# HiGHS LP quantile regressions (Q25-Q90), and Oaxaca-Blinder decomposition:
python replication/replicate_study1_tuition.py

# Studies 02, 03, & 04: State awards (9 flat-award states + all 17 grade-corrected),
# IRS Form 990 5-year balanced panel (N=2,507) & endowments (N=1,107),
# NCES PSS 10-year frame-linked survival (N=20,705) & federal-origin check (6,411 matched):
python replication/replicate_studies_2_3_4_tables.py

# Study 05: Paired student-teacher ratios (N=21,717), 3-way 990 vs. district spending
# (N=1,845), 144-metro charter correlations, n=137 metro OLS (HC3 + State CR1 + 19,999-draw
# Wild Cluster Bootstrap), and school-level Tiebout elasticity (2,491 district clusters):
python replication/replicate_study5_public_private.py
```

## Study-to-Data & Table Mapping

| Empirical Study | Primary Public Input Files | Key Estimators |
|---|---|---|
| **01. What Private School Costs (2026–27)** | `data/schools_tuition_2026_27.csv`, `data/summary_by_state_2026_27.csv`, `reports_data/phd/study1_*.csv` | 5-fold OOF Logistic IPW (`N=17,058`, `AUC=0.728`, max `\|SMD\|=0.030`), 1,000-rep Bootstrap 95% CIs, Liang–Zeger CR1 State-Clustered OLS/WLS (`R²=0.784–0.806`), Exact LP Quantiles (`Q25–Q90`), Neumark Oaxaca–Blinder Decomposition |
| **02. What State Education Awards Cover** | `reports_data/esa_voucher_coverage_2026_27.csv`, `reports_data/phd/study2_*.csv` | Nine flat-award states (`32.6%` K–8, `28.6%` K–12, `7.4%` HS) + all 17 universal states grade-corrected (`OH` K–8 `$6,166` / HS `$8,408`; `TX` `$10,474`), CR1 State-Clustered Participating Selection OLS (`N=2,818`) |
| **03. What Private Schools Spend (Form 990)** | `reports_data/phd/study3_990_balanced_panel_2020_2024.csv`, `reports_data/irs_990_*.csv` | BLS CPI-U deflated 2020–2024 balanced panel (`N=2,507`), 1%–99% winsorization & strict TY2024 robustness, Lorenz/Gini endowment concentration (`$35.34B`, `N=1,107`), CR1 Schedule I discount regressions |
| **04. What the Federal School Survey Misses** | `reports_data/phd/study4_*.csv`, `reports_data/pss_audit_*.csv` | Multi-frame (`frame2017-18`..`frame2023-24`) + address/name record linkage (`N=20,705` cohort), exact `pss2324_pu.csv` match audit (`6,411` matched fields across `5,220` of `14,576` audited federal-file schools), Wilson 95% CIs (`N=17,098`) |
| **05. Private Schools and Their Public Districts** | `reports_data/study5_*.csv`, `data/schools_tuition_2026_27.csv` | Exact NCES EDGE 2025–26 polygon linkage (`25,383` schools across `13,260` districts), paired Wilcoxon ratio tests (`N=21,717`), 3-way 990 vs. F-33 audit (`N=1,845`), 144-metro Spearman (`rho=-0.069`), `n=137` OLS with State CR1 + Wild Cluster Bootstrap, district-clustered Tiebout elasticity (`2,491` clusters) |

## Note on Microdata Privacy & Reproducibility Scope

- `replicate_study1_tuition.py` and `replicate_study5_public_private.py` run **100% standalone** against `data/schools_tuition_2026_27.csv` (`7,572` schools, CC BY 4.0) and `reports_data/*.csv` with zero proprietary dependencies. Full IPW selection weights and Model (5) founding-age/990 checks incorporate the broader `17,058`-school profiled universe, whose diagnostic outputs are archived in `reports_data/phd/study1_tuition_phd.json` and `study1_ipw_covariate_balance.csv`.
- All random seeds are fixed for deterministic reproduction across platforms.

## License

- **Datasets (`data/*.csv`, `reports_data/**/*.csv`):** CC BY 4.0 (Attribution to Dan Anderson / PrivateSchool.org)
- **Replication Code (`replication/*.py`):** MIT License
