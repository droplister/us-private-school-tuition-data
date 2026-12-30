# Data Dictionary — U.S. Private School Tuition Dataset (2026–27)

**Source:** [PrivateSchool.org](https://privateschool.org)  
**License:** CC BY 4.0 (attribution required: link to `https://privateschool.org/reports` or dataset DOI)  
**Coverage:** `7,572` active U.S. private K–12 schools with primary-source verified tuition (`7,150` for `2026–27`, `422` for `2025–26`), linked to federal NCES Private School Survey (`PPIN`) IDs and exact polygon-zoned public school districts (`zoned_public_leaid`).

> **Looking for current-year tuition, fee & financial aid breakdowns, and live school profiles?**  
> This release is an archived academic-year snapshot. Every row links directly to its live profile on [PrivateSchool.org](https://privateschool.org), where current-year schedules and school profiles are updated continuously.

## Files Included

1. **`schools_tuition_2026_27.csv`** (`7,572` rows) — One row per verified school.
2. **`summary_by_state_2026_27.csv`** (`51` rows: 50 states + DC) — State-level `2026–27` day/boarding medians, quartiles, total listed/profiled counts, and Census ACS 2024 median household income ratios.
3. **`summary_by_metro_2026_27.csv`** (`115` rows) — U.S. metro areas with `>= 10` verified `2026–27` day tuition schools.
4. **`summary_by_school_type_2026_27.csv`** — National `2026–27` medians and quartiles by day/boarding, grade band, learning-differences specialty, and religious affiliation.

## Columns in `schools_tuition_2026_27.csv`

| Column | Type | Description |
|---|---|---|
| `ppin` | string | Official NCES Private School Survey Permanent School ID (joins directly to public NCES PSS files; blank only for new/unnumbered schools). |
| `school_name` | string | Cleaned canonical school display name. |
| `city`, `state_code`, `zip` | string | School city, 2-letter U.S. state/DC code, and 5-digit ZIP code. |
| `metro_name` | string | Primary U.S. metro area label where applicable. |
| `locale` | enum | NCES urbanicity category (`city`, `suburb`, `town`, `rural`). |
| `school_type` | enum | `day`, `boarding_and_day`, or `boarding_only`. |
| `is_boarding`, `is_day`, `is_learning_diff` | int (`0`/`1`) | Binary indicators for boarding, day, and specialized learning-differences schools. |
| `religious_affiliation` | string | Faith/denomination or `nonsectarian` (normalized lowercase codes). |
| `gender_policy` | string | Co-ed, Boys, or Girls. |
| `grade_low`, `grade_high`, `grade_band` | string | Lowest/highest grades offered and normalized grade band (`Elementary / K-8`, `High School / Upper`, `K-12 / PreK-12`, `Other / Specialized`). |
| `enrollment` | int | Total K–12 enrollment (from verified school reporting, 2024–27 state registries, or NCES PSS). |
| `student_teacher_ratio` | float | Published or NCES student-to-teacher ratio. |
| `tuition_year` | string | Exact academic year published on the school's website (`2026-27` or `2025-26`). |
| `tuition_model` | string | `flat`, `tiered` (varies by grade/division), or `range`. For tiered schools, published top-grade / headline full-pay tuition is reported. |
| `tuition_day_usd` | int | Annual full-pay day tuition in USD (excluding optional fees unless bundled by the school). |
| `tuition_boarding_usd` | int | Annual full-pay 7-day boarding tuition in USD. |
| `tuition_five_day_usd` | int | Annual full-pay 5-day boarding tuition in USD (where offered). |
| `checked_at` | date | ISO date (`YYYY-MM-DD`) when the tuition figure was verified against the school's official site/PDF. |
| `zoned_public_leaid` | string | Official 7-digit NCES local education agency ID (`LEAID`) of the school's exact polygon-zoned public school district (NCES EDGE SY 2025–26 TIGER boundaries; 100.0% coverage, enabling direct joins to Stanford SEDA, Census SAIPE, and state report cards). |
| `zoned_public_district_name` | string | Official canonical name of the polygon-zoned public school district (NYC's 33 CCD sub-districts rolled cleanly into `New York City Department of Education`, `3620580`). |
| `zoned_district_median_ratio` | float | Median student-to-teacher ratio of operational public schools inside the zoned district (NCES CCD SY 2025–26). |
| `zoned_district_fy24_per_pupil_spending` | int | Official FY 2024 U.S. Census Bureau School System Finances (F-33) current expenditure per pupil (`PPCSTOT`, USD) for the zoned public district. |
| `privateschool_url` | url | Canonical profile URL on PrivateSchool.org (for current-year tuition schedules, financial aid rules, and additional fees). |

## Methodology & Known Limitations

- **Primary-source verification:** Every tuition figure was extracted directly from the school's own public website or published PDF tuition schedule (never estimated or imputed from NCES averages) using an audited pipeline combining deterministic quote/table verification, fine-tuned local Qwen3-4B extraction models, and multi-pass spot checks.
- **What is excluded by design:** Schools that do not publish tuition publicly ("inquire for tuition"), schools with unverified/stale pre-2025 rates, and schools that had already rolled over to a newer academic year are excluded from this `2026–27` archived snapshot (check each school's `privateschool_url` for current-year rates).
- **Published sticker price vs. net cost:** Figures represent published full-pay tuition before need-based financial aid, parishioner/member discounts, sibling discounts, or state ESA/voucher scholarships.
- **Tiered tuition convention:** When a school publishes grade-tiered tuition (e.g., Lower/Middle/Upper School), `tuition_day_usd` captures the standard headline/upper rate and `tuition_model` is marked `tiered`.
