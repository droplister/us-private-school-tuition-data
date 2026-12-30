# PrivateSchool.org — Open U.S. Private School Tuition Dataset & Local 8 GB GPU ML Pipeline

[![DOI](https://zenodo.org/badge/github/1517539297.svg)](https://doi.org/10.5281/zenodo.25777403)
[![License: CC BY 4.0 (Data)](https://img.shields.io/badge/Data%20License-CC%20BY%204.0-lightgrey.svg)](https://creativecommons.org/licenses/by/4.0/)
[![License: MIT (Code)](https://img.shields.io/badge/Code%20License-MIT-blue.svg)](LICENSE-CODE-MIT.txt)
[![Live Reports](https://img.shields.io/badge/Research-PrivateSchool.org-00663F.svg)](https://privateschool.org/reports)
[![Hugging Face](https://img.shields.io/badge/Hugging%20Face-PrivateSchool-FFD21E.svg)](https://huggingface.co/PrivateSchool)
[![ZeroGPU Demo](https://img.shields.io/badge/Live%20Demo-ZeroGPU%20Verifier-1D4E6F.svg)](https://huggingface.co/spaces/droplister/web-fact-verifier-demo)

![PrivateSchool.org 2026-27 Tuition and Exact-Polygon District Linkage](assets/tuition_and_districts_hero.png)

This repository publishes two things built for [**PrivateSchool.org**](https://privateschool.org):

1. **Open Data (`CC BY 4.0`):** Primary-source verified **2026–27** (and `2025–26`) tuition for **`7,572` U.S. private schools**, linked both to official federal **NCES `PPIN`** IDs and — at **100.0% coverage** — to each campus's exact polygon-zoned public school district (**7-digit NCES `zoned_public_leaid`**, NCES CCD SY 2025–26 student–teacher ratios, and FY 2024 Census F-33 per-pupil spending), plus state (`51`), metro (`115`), and school-type summaries and standalone Python replication scripts for all **5 live empirical studies** ([privateschool.org/reports](https://privateschool.org/reports)).
2. **Applied ML Engineering Case Study & Open Weights:** How we designed, trained, evaluated, and deployed **four specialized local models** on a **single 8 GB laptop GPU** (NVIDIA RTX 2080 Super Max-Q) to extract structured tuition schedules, verify scraped web quotes against hallucinations, author fee/aid details with calibrated abstention, and curate exterior campus photography at **`$0` recurring cloud inference cost**.

> **Live Freshness:** This repository holds our archived `2026–27` research snapshot. Every row in `data/schools_tuition_2026_27.csv` links directly to its live profile on [PrivateSchool.org](https://privateschool.org), where current-year tuition schedules, financial aid policies, and campus profiles are updated continuously.

---

## 1. 2026–27 National Private School Tuition Snapshot

| Segment (`2026–27` Verified) | Schools (`n`) | Median | 25th–75th Percentile | Mean |
|---|---:|---:|---:|---:|
| **Day Tuition (School-Weighted)** | 7,125 | **$11,400** | $7,700 – $20,555 | $17,014 |
| **Day Tuition (Enrollment-Weighted)** | 7,125 | **$14,900** | *Typical student's school (+30.7%)* | — |
| **7-Day Boarding Tuition** | 228 | **$75,070** | $62,555 – $81,051 | $69,152 |
| **5-Day Boarding Tuition** | 56 | **$60,700** | $50,000 – $69,119 | $58,316 |

### Highest & Lowest Median Day Tuition States (`n >= 20` Verified Schools)

| Most Expensive States | `n` | Median | | Most Affordable States | `n` | Median |
|---|---:|---:|---|---|---:|---:|
| District of Columbia | 31 | $44,247 | | Nebraska | 50 | $5,750 |
| Connecticut | 107 | $25,500 | | Wisconsin | 200 | $6,150 |
| Massachusetts | 231 | $23,170 | | West Virginia | 27 | $6,600 |
| Vermont | 39 | $21,775 | | Minnesota | 155 | $6,716 |
| Rhode Island | 31 | $17,500 | | Kansas | 42 | $7,108 |

See [`data/DATA_DICTIONARY.md`](data/DATA_DICTIONARY.md) for full column definitions, methodology, and limitations, and [`replication/README_REPLICATION.md`](replication/README_REPLICATION.md) to deterministically reproduce all econometric tables from the public CSVs.

### Empirical Research Series Highlights (Reproducible via `replication/`)

1. **What private school costs.** Median 2026–27 day tuition is `$11,400` across `7,125` schools, `$10,468` after adjusting for schools that publish no price, and `$14,900` weighted by enrollment.
2. **What a state award covers.** In the nine states that pay one general amount, the award covers full tuition at `32.6%` of schools that end by grade 8 (`102` of `313`) and `7.4%` of high schools (`6` of `81`).
3. **What private schools spend.** `88.8%` of nonprofit day schools spend more on each student than they collect in tuition.
4. **What the federal school survey misses.** Of schools listed in 2013–14, `60.4%` are in the 2023–24 public file and `76.8%` were still open. Separately, `6,411` facts we corrected in our own profiles were identical to that file.
5. **Private schools and their public districts.** The median private day school has `9.7` students per teacher; the public schools in its district have `14.5`.

---

## 2. Applied ML Engineering: 4 Production Models on One 8 GB Laptop GPU

Rather than burning cloud API tokens on repetitive extraction, verification, and image filtering across 20,000+ messy school websites, we built a **local fine-tuning and blind-evaluation pipeline** on a single consumer **NVIDIA RTX 2080 Super Max-Q (8 GB VRAM, Turing SM 7.5)**.

### Production Model Suite (All Released on [Hugging Face](https://huggingface.co/PrivateSchool))

| Model | Architecture & Footprint | Role in Production | Key Blind Held-Out Result (Unseen Schools) |
|---|---|---|---|
| **[Web-Fact Quote Verifier v2](https://huggingface.co/PrivateSchool/web-fact-verifier-qwen3-4b)** | `Qwen3-4B` QLoRA (`Q4_K_M`, 2.5 GB) | Flags web-extraction hallucinations (`supported` / `revise` / `unsupported`) | **`49.2%` → `74.0%`** 3-way acc; Bad-Fact F1 **`0.759` → `0.894`** (`93.4%` recall); `revise` exact **`15.6%` → `61.5%`** (`n=366`) |
| **[Tuition Extractor](https://huggingface.co/PrivateSchool/tuition-extractor-qwen3-4b)** | `Qwen3-4B` QLoRA (`Q4_K_M`, 2.5 GB) | Structured tuition extraction + `HOLD` abstention | **`91.1%`** HTML precision, **`98.9%`** adj. HOLD safety, **`100%`** text-PDF precision (`n=240+60`) |
| **Details & Fee Author** *(internal v2)* | `Qwen3-4B` QLoRA (`Q4_K_M`, 2.5 GB) | Extracts canonical 8-key fee/aid/particulars JSON | Thin-site clean abstention **`0.0% → 96.0%`** (`3.3×` faster), rich verified yield **`83.3%`** (`n=110`) |
| **[Campus Photo Scorer](https://huggingface.co/PrivateSchool/campus-photo-scorer-siglip2)** | Frozen `SigLIP 2 Base-384` + **`50 KB`** linear head | Filters authentic exterior building photos vs. 97.5% web noise | **`0.970` ROC-AUC** (5-fold school-disjoint OOF, `n=6,204`); **`99.3%`** prec at `p >= 0.90` |

### Engineering Lessons Worth Highlighting

1. **Anti-Leakage Quote-Blind Auditing Caught Dataset Shortcuts Before Training:**  
   Before fine-tuning the Web-Fact Quote Verifier on `14,363` audited extraction fixes, we trained a quote-blind TF-IDF Logistic Regression classifier (`field + claim` *without* the webpage excerpt). It immediately flagged a `59.6%` shortcut driven by Cognia prefix-stripping, NCES `K → PK` grade bias, and long-vs-compact cost formatting. Canonicalizing surface strings, matching sport vocabularies across positive/negative quotes (*"varsity fencing team"* vs. *"football stadium fencing"*), and enforcing balanced per-field splits cut `field_only` accuracy to **`37.7%`** (near `33.3%` chance), proving our fine-tuned model genuinely reads the excerpt (**`74.0%`** vs. untuned base **`49.2%`**).
2. **Blind Benchmarks Caught & Rejected a Regressed Candidate (`v3` Tuition Model):**  
   A continued-fine-tune `v3` candidate with 2× weighted hard negatives looked slightly better on validation loss, but dropped blind text-PDF yield (`53.3% → 40.0%`), OCR yield (`54.8% → 43.3%`), and HTML precision (`91.1% → 90.1%`). Strict school-disjoint blind gates prevented a silent regression from shipping.
3. **Fitting `4,608`-Token QLoRA on 8 GB Turing VRAM (SM 7.5):**  
   PyTorch 2.6 `mem_efficient` SDPA does not support `enable_gqa=True` on Turing GPUs and silently falls back to `O(L²)` math attention (causing 2–3 GB OOM spikes). Patching `use_gqa_in_sdpa = False` + implementing **sliced assistant-only `lm_head` cross-entropy loss** cut logit memory `15×` and kept peak VRAM at `3.2–5.9 GB` in native FP16 (no BF16 on Turing).
4. **Fail-Closed Verification & YoY Refresh Gate:**  
   Every extracted fact is gated by deterministic verbatim-quote verification against cached pages, and a page-hash change detector (`yoy_tuition_diff_gate.py`) ensures future annual refreshes only re-run inference on schools whose tuition pages actually changed (~70% compute reduction).

---

## 3. Web-Fact Quote Verifier — Full Blind Breakdown (`n = 366` Unseen Schools)

![Web-Fact Quote Verifier v2 Blind Evaluation](assets/verifier_v2_benchmark.png)

| Field | `n` | Untuned Base `Qwen3-4B` | **Verifier `v2` (`Q4_K_M`)** | Delta |
|---|---:|---:|---:|---:|
| `academics` | 42 | 38.1% | **33.3%** | -4.8 pts |
| `academics_line` | 12 | 50.0% | **58.3%** | +8.3 pts |
| `accredited_by` | 31 | 38.7% | **80.7%** | +41.9 pts |
| `acres` | 12 | 58.3% | **91.7%** | +33.3 pts |
| `admissions` | 60 | 40.0% | **75.0%** | +35.0 pts |
| `cost_line` | 31 | 25.8% | **45.2%** | +19.4 pts |
| `founded` | 52 | 48.1% | **88.5%** | +40.4 pts |
| `life_line` | 14 | 78.6% | **85.7%** | +7.1 pts |
| `location_line` | 16 | 75.0% | **75.0%** | +0.0 pts |
| `ratio` | 37 | 59.5% | **86.5%** | +27.0 pts |
| `size` | 18 | 77.8% | **94.4%** | +16.7 pts |
| `sports` | 41 | 56.1% | **87.8%** | +31.7 pts |

> **Honest Error Analysis (`v2`):** Structured single-value fields jump dramatically (`size 94.4%`, `acres 91.7%`, `founded 88.5%`, `sports 87.8%`, `ratio 86.5%`, `life_line 85.7%`, `accredited_by 80.7%`, `admissions 75.0%`), pushing binary bad-fact detection to **`85.7%` precision / `93.4%` recall (`F1 = 0.894`)** and `revise` exact correction match to **`61.5%`** (`0.803` token F1) at **`2.95` ex/s**. The remaining hard slice is multi-item prose lists (`academics 33.3%`, `cost_line 45.2%`), where an excerpt only verifies part of a multi-part claim. In production, routing structured fields locally and escalating flagged multi-item prose captures >80% of verification volume at `$0` API cost.

---

## 4. Citation & License

- **Permanent Archival DOI (Zenodo):** [`10.5281/zenodo.25777404`](https://doi.org/10.5281/zenodo.25777404) (`v1.0.0` snapshot) · Concept DOI (always latest): [`10.5281/zenodo.25777403`](https://doi.org/10.5281/zenodo.25777403)
- **Data (`data/*.csv`):** [CC BY 4.0](LICENSE-DATA-CC-BY-4.0.txt) — Attribution to **PrivateSchool.org** (`https://privateschool.org/reports/private-school-tuition-2026-27`).
- **Code & Examples:** [MIT License](LICENSE-CODE-MIT.txt).
- **Models:** Apache-2.0 (`Qwen3-4B` derivatives) / MIT (`SigLIP 2` linear head).

```bibtex
@dataset{privateschool_tuition_2026_27,
  author       = {PrivateSchool.org},
  title        = {U.S. Private School Tuition Dataset (2026-27)},
  year         = {2026},
  version      = {1.0.0},
  publisher    = {Zenodo / PrivateSchool.org},
  doi          = {10.5281/zenodo.25777404},
  url          = {https://privateschool.org/reports/private-school-tuition-2026-27}
}
```
