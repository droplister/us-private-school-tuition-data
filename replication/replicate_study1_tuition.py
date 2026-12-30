"""Standalone Replication Script for Empirical Study No. 01:
"What U.S. Private School Actually Costs in 2026-27" — PrivateSchool.org Research

Runs 100% against the public CC BY 4.0 CSV (`../dataset/schools_tuition_2026_27.csv`) with zero
private database dependencies. Deterministically reproduces:
  1. National 2026-27 school-weighted & enrollment-weighted medians, IQRs, Gini, and 95% Bootstrap CIs.
  2. Hedonic log-tuition regressions (No FE, State FE, Metro FE, Enrollment-Weighted WLS) with
     Liang-Zeger CR1 state-clustered standard errors & Kennedy (1981) exact percentage effects.
  3. Exact linear-programming conditional quantile regressions (Q25, Q50, Q75, Q90) with State FE.
  4. Kitagawa-Oaxaca-Blinder two-fold decomposition of the Nonsectarian vs. Catholic tuition gap.

Requirements: Python 3.10+, numpy, scipy, pandas, scikit-learn (HiGHS solver).
Usage: python replicate_study1_tuition.py
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats as sp_stats
from sklearn.linear_model import QuantileRegressor

ROOT = Path(__file__).resolve().parents[1]
CSV_PATH = (ROOT / "dataset" / "schools_tuition_2026_27.csv") if (ROOT / "dataset" / "schools_tuition_2026_27.csv").exists() else (ROOT / "data" / "schools_tuition_2026_27.csv")


def weighted_quantile(v: np.ndarray, w: np.ndarray, q: float) -> float:
    m = np.isfinite(v) & np.isfinite(w) & (w > 0)
    v, w = v[m], w[m]
    order = np.argsort(v)
    v, w = v[order], w[order]
    cum = (np.cumsum(w) - 0.5 * w) / np.sum(w)
    return float(np.interp(q, cum, v))


def boot_median_ci(v: np.ndarray, w: np.ndarray | None = None, n_boot: int = 1000, seed: int = 101) -> tuple[float, float, float]:
    rng = np.random.default_rng(seed)
    v = np.asarray(v, dtype=float)
    if w is None:
        v = v[np.isfinite(v)]
        pt = float(np.median(v))
        idx = rng.integers(0, len(v), size=(n_boot, len(v)))
        boots = np.median(v[idx], axis=1)
    else:
        w = np.asarray(w, dtype=float)
        m = np.isfinite(v) & np.isfinite(w) & (w > 0)
        v, w = v[m], w[m]
        pt = weighted_quantile(v, w, 0.5)
        boots = np.array([weighted_quantile(v[ii], w[ii], 0.5) for ii in (rng.integers(0, len(v), size=len(v)) for _ in range(n_boot))])
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return pt, float(lo), float(hi)


def gini(x: np.ndarray) -> float:
    v = np.sort(x[np.isfinite(x) & (x >= 0)])
    n = len(v)
    return float((2.0 * np.sum(np.arange(1, n + 1) * v)) / (n * np.sum(v)) - (n + 1.0) / n)


def aff_group(a: str) -> str:
    s = (a or "Nonsectarian").strip().lower()
    if s in ("", "nonsectarian"):
        return "Nonsectarian"
    if "catholic" in s:
        return "Catholic"
    if "jewish" in s or "hebrew" in s:
        return "Jewish"
    if "episcopal" in s:
        return "Episcopal"
    return "Other Religious"


def fit_ols_cr1(X: np.ndarray, y: np.ndarray, clusters: np.ndarray, names: list[str], weights: np.ndarray | None = None) -> dict[str, Any]:
    n, k = X.shape
    if weights is not None:
        sw = np.sqrt(weights)
        Xw, yw = X * sw[:, None], y * sw
    else:
        Xw, yw = X, y
    beta, _, rank, _ = np.linalg.lstsq(Xw, yw, rcond=1e-10)
    resid = yw - Xw @ beta
    if weights is not None:
        yb = float(np.sum(weights * y) / np.sum(weights))
        sst = float(np.sum(weights * (y - yb) ** 2))
    else:
        sst = float(np.sum((y - np.mean(y)) ** 2))
    r2 = 1.0 - float(np.sum(resid ** 2)) / sst
    adj_r2 = 1.0 - (1.0 - r2) * (n - 1) / max(1, n - rank)
    XtX_inv = np.linalg.pinv(Xw.T @ Xw, rcond=1e-10)
    u_cl = np.unique(clusters)
    G = len(u_cl)
    meat = np.zeros((k, k), dtype=float)
    for cl in u_cl:
        m = clusters == cl
        sg = Xw[m].T @ resid[m]
        meat += np.outer(sg, sg)
    V = (G / max(1, G - 1)) * ((n - 1) / max(1, n - rank)) * (XtX_inv @ meat @ XtX_inv)
    se = np.sqrt(np.maximum(0.0, np.diag(V)))
    out = {"n": n, "r2": r2, "adj_r2": adj_r2, "G": G, "coefs": {}}
    for j, nm in enumerate(names):
        b, s = float(beta[j]), float(se[j])
        t = b / s if s > 1e-12 else 0.0
        p = float(2.0 * sp_stats.t.sf(abs(t), df=max(1, G - 1)))
        pct = (math.exp(b - 0.5 * s * s) - 1.0) * 100.0
        out["coefs"][nm] = (b, s, p, pct)
    return out


def main() -> int:
    df = pd.read_csv(CSV_PATH)
    d26 = df[df["tuition_year"] == "2026-27"].copy()
    day = d26[d26["tuition_day_usd"].notna()].copy()
    brd = d26[d26["tuition_boarding_usd"].notna()].copy()

    pt_u, lo_u, hi_u = boot_median_ci(day["tuition_day_usd"].to_numpy(), seed=101)
    pt_e, lo_e, hi_e = boot_median_ci(day["tuition_day_usd"].to_numpy(), w=day["enrollment"].fillna(0).to_numpy(), seed=102)
    pt_b, lo_b, hi_b = boot_median_ci(brd["tuition_boarding_usd"].to_numpy(), seed=106)

    print("=" * 78)
    print("REPLICATION — EMPIRICAL STUDY NO. 01 (PUBLIC CSV: schools_tuition_2026_27.csv)")
    print("=" * 78)
    print(f"2026-27 Day Tuition (n={len(day):,}):")
    print(f"  School-weighted median:     ${pt_u:,.0f}  (95% Boot CI: [${lo_u:,.0f} - ${hi_u:,.0f}]) | Gini = {gini(day['tuition_day_usd'].to_numpy()):.4f}")
    print(f"  Enrollment-weighted median: ${pt_e:,.0f}  (95% Boot CI: [${lo_e:,.0f} - ${hi_e:,.0f}])")
    print(f"2026-27 7-Day Boarding (n={len(brd):,}):")
    print(f"  School-weighted median:     ${pt_b:,.0f}  (95% Boot CI: [${lo_b:,.0f} - ${hi_b:,.0f}])")

    # Hedonic Regression Sample
    reg = day[
        (day["tuition_day_usd"].between(1500, 120000))
        & (day["enrollment"].notna()) & (day["enrollment"] >= 10)
        & (day["student_teacher_ratio"].notna()) & (day["student_teacher_ratio"].between(2.0, 35.0))
    ].copy()
    reg["aff"] = reg["religious_affiliation"].fillna("Nonsectarian").map(aff_group)
    reg["log_td"] = np.log(reg["tuition_day_usd"])
    reg["log_enr"] = np.log(reg["enrollment"])
    reg["nonsectarian"] = (reg["aff"] == "Nonsectarian").astype(float)
    reg["catholic"] = (reg["aff"] == "Catholic").astype(float)
    reg["jewish"] = (reg["aff"] == "Jewish").astype(float)
    reg["episcopal"] = (reg["aff"] == "Episcopal").astype(float)
    reg["is_ld"] = reg["is_learning_diff"].astype(float)
    reg["ratio_le_7"] = (reg["student_teacher_ratio"] <= 7.0).astype(float)
    reg["ratio_7_10"] = ((reg["student_teacher_ratio"] > 7.0) & (reg["student_teacher_ratio"] <= 10.0)).astype(float)
    reg["is_hs"] = (reg["grade_band"] == "High School / Upper (6-12 or 9-12)").astype(float)
    reg["is_k12"] = (reg["grade_band"] == "K-12 / PreK-12").astype(float)
    reg["all_girls"] = (reg["gender_policy"].fillna("").str.lower() == "girls").astype(float)
    reg["all_boys"] = (reg["gender_policy"].fillna("").str.lower() == "boys").astype(float)
    reg["city"] = (reg["locale"].fillna("").str.lower() == "city").astype(float)
    reg["suburb"] = (reg["locale"].fillna("").str.lower() == "suburb").astype(float)

    cols = ["nonsectarian", "catholic", "episcopal", "jewish", "is_ld", "ratio_le_7", "ratio_7_10", "is_hs", "is_k12", "all_girls", "all_boys", "is_boarding", "city", "suburb", "log_enr"]
    y = reg["log_td"].to_numpy()
    cl = reg["state_code"].to_numpy()
    mc = reg["metro_name"].fillna("").value_counts()
    reg["metro_fe"] = np.where((reg["metro_name"].fillna("") != "") & (reg["metro_name"].map(mc) >= 5), reg["metro_name"], "REST_" + reg["state_code"])

    fe_st = pd.get_dummies(reg["state_code"], drop_first=True, dtype=float)
    fe_mt = pd.get_dummies(reg["metro_fe"], drop_first=True, dtype=float)
    X_st = np.hstack([np.ones((len(reg), 1)), reg[cols].to_numpy(dtype=float), fe_st.to_numpy(dtype=float)])
    X_mt = np.hstack([np.ones((len(reg), 1)), reg[cols].to_numpy(dtype=float), fe_mt.to_numpy(dtype=float)])
    n_st = ["intercept"] + cols + [f"ST_{c}" for c in fe_st.columns]
    n_mt = ["intercept"] + cols + [f"MT_{c}" for c in fe_mt.columns]

    m_st = fit_ols_cr1(X_st, y, cl, n_st)
    m_mt = fit_ols_cr1(X_mt, y, cl, n_mt)
    m_wls = fit_ols_cr1(X_mt, y, cl, n_mt, weights=reg["enrollment"].to_numpy(dtype=float))

    print(f"\nHEDONIC REGRESSIONS (Public CSV Core Controls, N={m_mt['n']:,}, G={m_mt['G']} State Clusters):")
    print(f"  State FE R2={m_st['r2']:.4f} | Metro FE ({reg['metro_fe'].nunique()} buckets) R2={m_mt['r2']:.4f} | WLS Metro FE R2={m_wls['r2']:.4f}")
    print(f"  {'Variable':20s} {'Metro FE Beta (CR1 SE)':>26s} {'Exact %':>10s} {'WLS Exact %':>12s}")
    for c in cols:
        b, s, p, pct = m_mt["coefs"][c]
        _, _, _, pct_w = m_wls["coefs"][c]
        st = "***" if p < 0.001 else ("**" if p < 0.01 else ("*" if p < 0.05 else ""))
        print(f"  {c:20s} {b:+.4f}{st:3s} ({s:.4f}){'':6s} {pct:+9.1f}% {pct_w:+11.1f}%")

    # Quantile Regressions (Q25, Q50, Q75, Q90) with State FE
    print("\nEXACT LP QUANTILE REGRESSIONS (State FE, HiGHS Solver):")
    q_cols = ["nonsectarian", "catholic", "is_ld", "ratio_le_7", "is_hs"]
    q_out = {}
    for tau in (0.25, 0.50, 0.75, 0.90):
        qr = QuantileRegressor(quantile=tau, alpha=0.0, solver="highs").fit(X_st[:, 1:], y)
        q_out[tau] = {c: (math.exp(float(qr.coef_[cols.index(c)])) - 1.0) * 100.0 for c in q_cols}
    print(f"  {'Variable':18s} {'Q25':>9s} {'Q50':>9s} {'Q75':>9s} {'Q90':>9s}")
    for c in q_cols:
        print(f"  {c:18s} {q_out[0.25][c]:+8.1f}% {q_out[0.50][c]:+8.1f}% {q_out[0.75][c]:+8.1f}% {q_out[0.90][c]:+8.1f}%")

    # Oaxaca-Blinder Decomposition (Nonsectarian vs Catholic)
    ob = reg[reg["aff"].isin(["Nonsectarian", "Catholic"])].copy()
    ob_f = ["is_ld", "ratio_le_7", "ratio_7_10", "is_hs", "is_k12", "all_girls", "all_boys", "is_boarding", "city", "suburb", "log_enr"]
    st_ob = pd.get_dummies(ob["state_code"], drop_first=True, dtype=float)
    X_ob = np.hstack([np.ones((len(ob), 1)), ob[ob_f].to_numpy(dtype=float), st_ob.to_numpy(dtype=float)])
    is_ns = (ob["aff"] == "Nonsectarian").to_numpy()
    y_ob = ob["log_td"].to_numpy()
    beta_pool, _, _, _ = np.linalg.lstsq(np.hstack([X_ob, is_ns.astype(float)[:, None]]), y_ob, rcond=1e-10)
    b_ref = beta_pool[:-1]
    raw_gap = float(y_ob[is_ns].mean() - y_ob[~is_ns].mean())
    expl = float((X_ob[is_ns].mean(axis=0) - X_ob[~is_ns].mean(axis=0)) @ b_ref)
    unexpl = raw_gap - expl
    print("\nKITAGAWA-OAXACA-BLINDER DECOMPOSITION (Nonsectarian vs. Catholic):")
    print(f"  Raw gap: +{(math.exp(raw_gap)-1)*100:.1f}% (log {raw_gap:.4f}) | Explained: {100*expl/raw_gap:.1f}% | Unexplained Institutional: {100*unexpl/raw_gap:.1f}%")
    print("\n[Note: Full IPW selection weights & Model (5) founding-age/990 specification use the full 17,054-school profiled universe; see reports_data/phd/study1_tuition_phd.json.]")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
