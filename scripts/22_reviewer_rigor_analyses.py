"""22_reviewer_rigor_analyses.py -- Rigor, ablation and sensitivity analyses (T27a..T27g).

Uses earlier results (T00..T26) and writes:
  T27a_bop_ablation_and_zero_origin.csv   -- M4+TRACE vs BOP vs strict tau_b=0 (BOP0/OP0) + Holm + lambda(0, Ra)
  T27b_paddy_upland_physical_ghg.csv      -- Separate paddy vs upland per-tonne physical GHG + unified-GWP & real-SD checks
  T27c_allocation_sensitivities.csv       -- 100-t cereal subsets, BD-dilution SOC stock bounds & economic break-even scenarios
  T27d_shared_control_calibration.csv     -- Same-CK vs diff-CK calibration & raw ln(T) transfer audit
  T27e_pilot_dose_and_distance.csv        -- Absolute pilot dose quantiles (R_lo/R_mid/R_hi), dose-tier & distance strata
  T27f_fdr_and_nonlinear_curves.csv       -- BH-FDR q-values (T21, T22) + within-experiment quadratic curvature tests
  T27g_variance_by_strata.csv             -- Nested variance share by China/non-China, duration and title-inferred setting
"""
from __future__ import annotations
import sys, warnings
warnings.filterwarnings("ignore")
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats
from scipy.optimize import minimize

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from common import load, RES, TAB

E6 = ["CropYield", "SOC", "pH", "TN", "N2O", "GWP"]
SETTING = ["Treatment", "Type_biochar", "PyrolysisTemperature_biochar", "CropType", "TrialDuration", "SoilDepth"]


def study_boot(studies, fn, B=800, seed=42):
    rng = np.random.RandomState(seed)
    st = np.asarray(studies)
    u = np.unique(st)
    if len(u) < 2:
        return np.nan, np.nan, np.nan
    ix = {s: np.where(st == s)[0] for s in u}
    vals = []
    for _ in range(B):
        sel = np.concatenate([ix[s] for s in rng.choice(u, len(u))])
        vals.append(fn(sel))
    vals = np.asarray(vals, float)
    p_le0 = float(np.nanmean(vals <= 0))
    p2 = float(np.clip(2 * min(p_le0, 1 - p_le0), 1.0 / B, 1.0))
    return float(np.nanpercentile(vals, 2.5)), float(np.nanpercentile(vals, 97.5)), p2


def holm_adjust(pvals):
    p = np.asarray(pvals, float)
    order = np.argsort(p)
    m = len(p)
    adj = np.empty(m, float)
    run = 0.0
    for i, idx in enumerate(order):
        run = max(run, (m - i) * p[idx])
        adj[idx] = min(run, 1.0)
    return adj


def bh_fdr(pvals):
    p = np.asarray(pvals, float)
    n = len(p)
    order = np.argsort(p)
    q = np.empty(n, float)
    run = 1.0
    for i in range(n - 1, -1, -1):
        idx = order[i]
        run = min(run, p[idx] * n / (i + 1))
        q[idx] = min(run, 1.0)
    return q


def wr2(y, p, w):
    return float(1.0 - np.sum(w * (y - p) ** 2) / np.sum(w * (y - np.average(y, weights=w)) ** 2))


def skill(y, p, persist, w):
    return float(1.0 - np.sum(w * (y - p) ** 2) / np.sum(w * (y - persist) ** 2))


def fit_bop_general(ra, rt, Ra, Rt, w, same_co, strict_zero=False):
    if strict_zero:
        def lam_fn(th, Ra_, Rt_, sc_):
            c, ts2, sig2 = np.exp(th[0]), np.exp(th[1]), np.exp(th[2])
            rho = 1.0 / (1.0 + np.exp(-th[3]))
            phi_a, phi_t = np.log1p(Ra_ / c), np.log1p(Rt_ / c)
            cov = np.where(sc_, 1.0, rho) * (ts2 * phi_t * phi_a)
            var = ts2 * (phi_a ** 2) + sig2
            return np.clip(cov / (var + 1e-9), 0.0, 1.5)
        starts = [[1.5, -2.0, -3.0, 2.0], [3.0, -1.0, -3.0, 2.0]]
        bounds = [(-2.0, 6.0), (-10, 4), (-10, 4), (-4, 6)]
    else:
        def lam_fn(th, Ra_, Rt_, sc_):
            c, tb2, ts2, sig2 = np.exp(th[0]), np.exp(th[1]), np.exp(th[2]), np.exp(th[3])
            rho = 1.0 / (1.0 + np.exp(-th[4]))
            phi_a, phi_t = np.log1p(Ra_ / c), np.log1p(Rt_ / c)
            cov = np.where(sc_, 1.0, rho) * (tb2 + ts2 * phi_t * phi_a)
            var = tb2 + ts2 * (phi_a ** 2) + sig2
            return np.clip(cov / (var + 1e-9), 0.0, 1.5)
        starts = [[1.5, -2.0, -2.0, -3.0, 2.0], [3.0, -4.0, -1.0, -3.0, 2.0]]
        bounds = [(-2.0, 6.0), (-10, 4), (-10, 4), (-10, 4), (-4, 6)]

    def loss(th):
        pred = lam_fn(th, Ra, Rt, same_co) * ra
        return float(np.average((rt - pred) ** 2, weights=w)) + 1e-5 * np.sum(th ** 2)

    best = None
    for x0 in starts:
        res = minimize(loss, x0, method="L-BFGS-B", bounds=bounds)
        if best is None or res.fun < best.fun:
            best = res
    return best.x, lam_fn


# ==============================================================================
# T27a: BOP ABLATION (M4+TRACE vs BOP vs STRICT ZERO-ORIGIN BOP0)
# ==============================================================================
def run_t27a():
    rows, diff_rows = [], []
    for e in E6:
        R = pd.read_csv(RES / f"x25_bop_pairs_{e}.csv")
        ep = pd.read_csv(RES / f"equalised_pairs_{e}.csv")
        R = R.merge(ep[["rep", "fold", "t", "a", "mundlak4_zero"]], on=["rep", "fold", "t", "a"])
        f_map = R.groupby(["rep", "fold", "t"])["mundlak4_zero"].first()
        R["m4_fa"] = R.set_index(["rep", "fold", "a"]).index.map(f_map).values
        R["m4_ft"] = R["mundlak4_zero"].values
        R["M4_TRACE"] = 0.5 * R["mundlak4"] + 0.5 * R["TRACE"]

        R["OP_strict0"] = np.nan
        R["BOP_strict0"] = np.nan
        lam0_bop_vals, lam0_strict_vals = [], []
        for (rep, fold), te in R.groupby(["rep", "fold"]):
            tr = R[(R.rep == rep) & (R.fold != fold)]
            # Re-check nonzero lambda at R_t = 0 for intercept-included BOP
            th_b, fn_b = fit_bop_general(tr.ya.values - tr.m4_fa.values, tr.y.values - tr.m4_ft.values,
                                         tr.Ra.values, tr.Rt.values, tr.w.values, tr.same_co.values, strict_zero=False)
            lam0_bop_vals.append(float(np.mean(fn_b(th_b, te.Ra.values, np.zeros(len(te)), np.ones(len(te), bool)))))
            # Strict zero-origin (tau_b^2 = 0)
            th_o0, fn_o0 = fit_bop_general(tr.ya.values, tr.y.values, tr.Ra.values, tr.Rt.values, tr.w.values, tr.same_co.values, strict_zero=True)
            R.loc[te.index, "OP_strict0"] = fn_o0(th_o0, te.Ra.values, te.Rt.values, te.same_co.values) * te.ya.values

            th_b0, fn_b0 = fit_bop_general(tr.ya.values - tr.m4_fa.values, tr.y.values - tr.m4_ft.values,
                                           tr.Ra.values, tr.Rt.values, tr.w.values, tr.same_co.values, strict_zero=True)
            R.loc[te.index, "BOP_strict0"] = te.m4_ft.values + fn_b0(th_b0, te.Ra.values, te.Rt.values, te.same_co.values) * (te.ya.values - te.m4_fa.values)
            lam0_strict_vals.append(float(np.mean(fn_b0(th_b0, te.Ra.values, np.zeros(len(te)), np.ones(len(te), bool)))))

        R["BOP0_hyb"] = 0.5 * R["BOP_strict0"] + 0.5 * R["TRACE"]

        for lab, Q in [("all pairs", R), ("same co-treatment", R[R.same_co])]:
            Q = Q.reset_index(drop=True)
            yv, pv, wv = Q.y.values, Q.persist.values, Q.w.values
            st_u = Q.study.unique()
            ix_s = {s_: np.where(Q.study.values == s_)[0] for s_ in st_u}
            rng = np.random.RandomState(0)
            samps = [np.concatenate([ix_s[s_] for s_ in rng.choice(st_u, len(st_u))]) for _ in range(800)]

            for m in ["mundlak4", "TRACE", "M4_TRACE", "BOP_m4", "BOP_strict0", "BOP_hyb", "BOP0_hyb", "OP_pure", "OP_strict0"]:
                rows.append(dict(
                    endpoint=e, subset=lab, method=m,
                    R2=wr2(yv, Q[m].values, wv),
                    contrast_skill=skill(yv, Q[m].values, pv, wv),
                    mean_lambda_at_R0=(float(np.mean(lam0_bop_vals)) if m in ("BOP_m4", "BOP_hyb")
                                       else float(np.mean(lam0_strict_vals)) if m in ("BOP_strict0", "BOP0_hyb", "OP_strict0")
                                       else np.nan),
                ))
            for top, base in [("BOP_hyb", "M4_TRACE"), ("BOP0_hyb", "M4_TRACE"), ("BOP0_hyb", "mundlak4"), ("M4_TRACE", "mundlak4")]:
                vv = np.array([skill(yv[s_], Q[top].values[s_], pv[s_], wv[s_]) - skill(yv[s_], Q[base].values[s_], pv[s_], wv[s_]) for s_ in samps])
                d0 = skill(yv, Q[top].values, pv, wv) - skill(yv, Q[base].values, pv, wv)
                p_le0 = float((vv <= 0).mean())
                p2 = float(np.clip(2 * min(p_le0, 1 - p_le0), 1 / 800, 1.0))
                diff_rows.append(dict(endpoint=e, subset=lab, top=top, base=base, d_skill=d0,
                                      lo=float(np.percentile(vv, 2.5)), hi=float(np.percentile(vv, 97.5)), p=p2))

    D = pd.DataFrame(diff_rows)
    D["p_holm"] = np.nan
    for (sub_, top_, base_), g in D.groupby(["subset", "top", "base"]):
        D.loc[g.index, "p_holm"] = holm_adjust(g.p.values)
    pd.DataFrame(rows).to_csv(TAB / "T27a_bop_ablation_summary.csv", index=False)
    D.to_csv(TAB / "T27a_bop_ablation_tests.csv", index=False)
    print("[T27a] Saved BOP ablation summary & tests.")
    print(D[(D.top == "BOP_hyb") & (D.base == "M4_TRACE")][["subset", "endpoint", "d_skill", "lo", "hi", "p", "p_holm"]].round(4).to_string(index=False))
    print("[T27a] M4_TRACE vs mundlak4:")
    print(D[(D.top == "M4_TRACE") & (D.base == "mundlak4")][["subset", "endpoint", "d_skill", "p_holm"]].round(4).to_string(index=False))


# ==============================================================================
# T27b: PADDY vs UPLAND PER-TONNE PHYSICAL GHG + UNIFIED GWP & REAL-SD CHECKS
# ==============================================================================
def run_t27b(df):
    is_rice = (df["CropClass"].astype(str).str.lower().str.contains("rice") |
               df["CropType"].astype(str).str.lower().str.contains("rice|paddy"))
    d = df.copy()
    d["is_rice"] = is_rice
    rows = []

    for e, unit_str in [("GWP", "kg CO2-eq t-1 biochar"), ("N2O", "kg N2O-N t-1 biochar"), ("CH4", "kg CH4-C t-1 biochar"), ("GHGI", "kg CO2-eq per t grain per t biochar")]:
        sub = d[(d[f"{e}_T"] > 0) & (d[f"{e}_CK"] > 0) & (d.BiocharAddition > 0)].copy()
        sub["CK_r"] = sub[f"{e}_CK"].round(8)
        m = ["StudyID", "ExpID", "CK_r"] + SETTING
        sub = sub.dropna(subset=m).copy()
        for sys_name, mask in [("All croplands", np.ones(len(sub), bool)), ("Rice", sub.is_rice.values), ("Other records", ~sub.is_rice.values)]:
            s = sub[mask]
            pairs = []
            for _, g in s.groupby(m):
                gr = g.groupby("BiocharAddition", as_index=False).agg(T_val=(f"{e}_T", "median"), CK_val=(f"{e}_CK", "median"), st=("StudyID", "first")).sort_values("BiocharAddition")
                for i in range(len(gr)):
                    for j in range(i + 1, len(gr)):
                        a, b = gr.iloc[i], gr.iloc[j]
                        if b.BiocharAddition <= a.BiocharAddition * 1.01:
                            continue
                        ab_ha_lo, ab_ha_hi = -(a.T_val - a.CK_val), -(b.T_val - b.CK_val)
                        ab_t_lo, ab_t_hi = ab_ha_lo / a.BiocharAddition, ab_ha_hi / b.BiocharAddition
                        pairs.append(dict(st=int(a.st), ab_ha_lo=ab_ha_lo, ab_ha_hi=ab_ha_hi,
                                          ab_t_lo=ab_t_lo, ab_t_hi=ab_t_hi,
                                          hi_wins_ha=int(ab_ha_hi > ab_ha_lo + 1e-9),
                                          lo_wins_t=int(ab_t_lo > ab_t_hi + 1e-9)))
            if len(pairs) < 5:
                continue
            P = pd.DataFrame(pairs)
            ha_lo, ha_hi, _ = study_boot(P.st.values, lambda ix: P.hi_wins_ha.values[ix].mean() * 100)
            t_lo, t_hi, _ = study_boot(P.st.values, lambda ix: P.lo_wins_t.values[ix].mean() * 100)
            rows.append(dict(
                endpoint=e, system=sys_name, unit=unit_str,
                n_pairs=len(P), n_studies=int(P.st.nunique()),
                per_ha_hi_wins_pct=float(P.hi_wins_ha.mean() * 100), ha_lo=ha_lo, ha_hi=ha_hi,
                per_tonne_lo_wins_pct=float(P.lo_wins_t.mean() * 100), t_lo=t_lo, t_hi=t_hi,
                med_ab_lo_per_t=float(P.ab_t_lo.median()), med_ab_hi_per_t=float(P.ab_t_hi.median()),
            ))

    # GWP real-SD-only & unified non-CO2 (CH4 + N2O) sensitivity for paddy vs upland slope interaction
    gwp_checks = []
    # Check 1: real-SD GWP (exclude CV ~ 5%)
    g_sub = d[d.y_GWP.notna() & (d.BiocharAddition > 0)].copy()
    is_imp_sd = (np.abs(g_sub.GWP_T_SD / g_sub.GWP_T - 0.05) < 0.002)
    g_real = g_sub[~is_imp_sd].copy()
    # Check 2: GWP rows with co-measured CH4+N2O (unified IPCC AR6 non-CO2 GWP100 = 27.9*(16/12)*CH4-C + 273*(44/28)*N2O)
    # Source dictionary: CH4-C and N2O-N in kg/ha.
    g_both = d[(d.CH4_T > 0) & (d.CH4_CK > 0) & (d.N2O_T > 0) & (d.N2O_CK > 0) & (d.BiocharAddition > 0)].copy()
    g_both["gwp_ar6_T"] = 27.9 * (16.0 / 12.0) * g_both["CH4_T"] + 273.0 * (44.0 / 28.0) * g_both["N2O_T"]
    g_both["gwp_ar6_CK"] = 27.9 * (16.0 / 12.0) * g_both["CH4_CK"] + 273.0 * (44.0 / 28.0) * g_both["N2O_CK"]
    g_both["y_gwp_ar6"] = np.log(g_both["gwp_ar6_T"] / g_both["gwp_ar6_CK"])
    # Check 3: GWP rows WITHOUT co-measured CO2 vs WITH co-measured CO2
    g_no_co2 = g_sub[g_sub.CO2_T.isna()].copy()
    g_with_co2 = g_sub[g_sub.CO2_T.notna()].copy()

    for cname, sdf, ycol in [
        ("Reported GWP (all studies)", g_sub, "y_GWP"),
        ("Reported GWP (crop recorded)", g_sub[g_sub.CropType.notna()], "y_GWP"),
        ("Reported GWP (excluding CV near 5%)", g_real, "y_GWP"),
        ("Reported GWP (no co-measured CO2)", g_no_co2, "y_GWP"),
        ("Reported GWP (with co-measured CO2)", g_with_co2, "y_GWP"),
        ("Reconstructed non-CO2 GWP (CH4+N2O)", g_both, "y_gwp_ar6"),
    ]:
        s = sdf.copy()
        dm_y = s[ycol] - s.groupby("ExpKey")[ycol].transform("mean")
        dm_x = s["logDose"] - s.groupby("ExpKey")["logDose"].transform("mean")
        lad = dm_x.abs() > 1e-9
        s = s[lad].copy()
        if len(s) < 10:
            continue
        yv, xv, rv, st = dm_y[lad].values, dm_x[lad].values, s["is_rice"].astype(float).values, s["StudyID"].values
        if (rv == 1).sum() < 5 or (rv == 0).sum() < 5:
            continue
        X2 = np.column_stack([xv, xv * rv])
        XtX = np.linalg.pinv(X2.T @ X2)
        b = XtX @ (X2.T @ yv)
        res = yv - X2 @ b
        meat = sum(np.outer(X2[st == sid].T @ res[st == sid], X2[st == sid].T @ res[st == sid]) for sid in np.unique(st))
        V = XtX @ meat @ XtX
        se = np.sqrt(np.diag(V))
        b_up, b_diff = float(b[0]), float(b[1])
        b_ri = b_up + b_diff
        se_ri = float(np.sqrt(V[0, 0] + V[1, 1] + 2 * V[0, 1]))
        p_diff = float(2 * (1 - stats.norm.cdf(abs(b_diff / se[1]))))
        p_ri = float(2 * (1 - stats.norm.cdf(abs(b_ri / se_ri))))
        gwp_checks.append(dict(
            check=cname, distinct_studies=len(np.unique(st)),
            n_upland=int((rv == 0).sum()), studies_upland=int(len(np.unique(st[rv == 0]))),
            n_paddy=int((rv == 1).sum()), studies_paddy=int(len(np.unique(st[rv == 1]))),
            upland_pct_2x=float((np.exp(b_up * np.log(2)) - 1) * 100),
            paddy_pct_2x=float((np.exp(b_ri * np.log(2)) - 1) * 100), paddy_p=p_ri,
            diff_theta=b_diff, diff_se=float(se[1]), diff_p=p_diff,
        ))

    pd.DataFrame(rows).to_csv(TAB / "T27b_paddy_upland_physical_ghg.csv", index=False)
    pd.DataFrame(gwp_checks).to_csv(TAB / "T27b_gwp_accounting_sensitivity.csv", index=False)
    print("\n[T27b] Paddy vs Upland physical GHG per tonne:")
    print(pd.DataFrame(rows)[["endpoint", "system", "n_pairs", "n_studies", "per_ha_hi_wins_pct", "per_tonne_lo_wins_pct", "med_ab_lo_per_t", "med_ab_hi_per_t"]].round(2).to_string(index=False))
    print("\n[T27b] GWP accounting & real-SD sensitivity:")
    print(pd.DataFrame(gwp_checks)[["check", "studies_upland", "studies_paddy", "upland_pct_2x", "paddy_pct_2x", "paddy_p", "diff_p"]].round(4).to_string(index=False))


# ==============================================================================
# T27c: 100-t CEREAL SUBSETS, BD-DILUTION SOC STOCK BOUNDS & ECONOMIC SCENARIOS
# ==============================================================================
def run_t27c(df):
    c100 = pd.read_csv(RES / "x23_cereal_100t_pairs.csv")
    study_meta = df.groupby("StudyID").agg(
        country=("Country", "first"),
        max_dur=("TrialDuration", "max"),
        any_pot=("Title", lambda s: bool(s.astype(str).str.lower().str.contains(r"\bpot\b|greenhouse|incubation|microcosm|mesocosm|column|\blab\b", regex=True).any())),
        has_field=("Title", lambda s: bool(s.astype(str).str.lower().str.contains(r"\bfield\b", regex=True).any())),
        co_n_share=("co_N", "mean"),
        sd_imp_rate=("CropYield_T_SD", lambda s: np.nanmean(np.abs(s / df.loc[s.index, "CropYield_T"] - 0.05) < 0.002)),
    ).reset_index()
    cm = c100.merge(study_meta, on="StudyID", how="left")

    sub_rows = []
    for lab, mask in [
        ("All matched cereal groups", np.ones(len(cm), bool)),
        ("Exclude pot/greenhouse/incubation titles", ~cm.any_pot.values),
        ("Explicit 'field' in title", cm.has_field.values),
        ("Multi-year studies (>1 yr)", cm.max_dur.values > 365),
        ("Single-year studies (<=1 yr)", cm.max_dur.values <= 365),
        ("China studies", cm.country.astype(str).str.lower().eq("china").values),
        ("Non-China studies", ~cm.country.astype(str).str.lower().eq("china").values),
        ("Measured SD only (not ~5% CV)", cm.sd_imp_rate.values < 0.5),
        ("Maize", cm.CropClass.astype(str).str.lower().eq("maize").values),
        ("Wheat", cm.CropClass.astype(str).str.lower().eq("wheat").values),
        ("Rice", cm.CropClass.astype(str).str.lower().eq("rice").values),
    ]:
        s = cm[mask]
        if len(s) < 5:
            continue
        d_lo, d_hi, _ = study_boot(s.StudyID.values, lambda ix: np.median(s.delta_spread_minus_conc.values[ix]), B=800, seed=0)
        w_lo, w_hi, _ = study_boot(s.StudyID.values, lambda ix: np.mean(s.delta_spread_minus_conc.values[ix] > 0) * 100, B=800, seed=0)
        sub_rows.append(dict(
            subset=lab, n_groups=len(s), n_studies=int(s.StudyID.nunique()),
            spread_med_t=float(s.grain_100t_spread.median()), conc_med_t=float(s.grain_100t_conc.median()),
            paired_diff_med_t=float(s.delta_spread_minus_conc.median()), diff_lo=d_lo, diff_hi=d_hi,
            spread_win_pct=float((s.delta_spread_minus_conc > 0).mean() * 100), win_lo=w_lo, win_hi=w_hi,
        ))
    pd.DataFrame(sub_rows).to_csv(TAB / "T27c_100t_cereal_sensitivities.csv", index=False)

    # Bulk-density dilution sensitivity on fixed-depth 15-20 cm matched SOC pairs
    soc = df[(df.SOC_T > 0) & (df.SOC_CK > 0) & (df.BiocharAddition > 0) & (df.SoilDepth.isin([15, 20]))].copy()
    soc["CK_r"] = soc["SOC_CK"].round(8)
    m_s = ["StudyID", "ExpID", "CK_r"] + SETTING
    soc = soc.dropna(subset=m_s).copy()
    spairs = []
    for _, g in soc.groupby(m_s):
        gr = g.groupby("BiocharAddition", as_index=False).agg(
            T_val=("SOC_T", "median"), CK_val=("SOC_CK", "median"),
            BD0=("BD_initial", "first"), depth=("SoilDepth", "first"), st=("StudyID", "first"), dur=("TrialDuration", "first")
        ).sort_values("BiocharAddition")
        for i in range(len(gr)):
            for j in range(i + 1, len(gr)):
                a, b = gr.iloc[i], gr.iloc[j]
                if b.BiocharAddition <= a.BiocharAddition * 1.01:
                    continue
                spairs.append(dict(st=int(a.st), R1=a.BiocharAddition, R2=b.BiocharAddition,
                                   T1=a.T_val, T2=b.T_val, CK=a.CK_val,
                                   BD0=a.BD0 if pd.notna(a.BD0) else 1.3, depth=a.depth, dur=a.dur))
    SP = pd.DataFrame(spairs)
    bd_rows = []
    # Fixed-depth stock gain = [SOC_T * BD0*(1 - delta_rate) - SOC_CK * BD0] * depth * 0.1 (t C ha-1)
    # where delta_rate scales proportionally with rate (e.g., delta_at_40t = 0%, 5%, 10%, 15% BD drop per 40 t/ha)
    for d40 in [0.0, 0.05, 0.10, 0.15]:
        bd1 = SP.BD0 * np.maximum(0.6, 1.0 - d40 * (SP.R1 / 40.0))
        bd2 = SP.BD0 * np.maximum(0.6, 1.0 - d40 * (SP.R2 / 40.0))
        st1 = (SP.T1 * bd1 - SP.CK * SP.BD0) * SP.depth * 0.1 / SP.R1  # t C per t biochar
        st2 = (SP.T2 * bd2 - SP.CK * SP.BD0) * SP.depth * 0.1 / SP.R2
        win = (st1 > st2).values
        lo_w, hi_w, _ = study_boot(SP.st.values, lambda ix: win[ix].mean() * 100)
        bd_rows.append(dict(
            bd_drop_per_40t_pct=int(d40 * 100), n_pairs=len(SP), n_studies=int(SP.st.nunique()),
            lo_rate_wins_pct=float(win.mean() * 100), win_lo=lo_w, win_hi=hi_w,
            med_stock_lo_kgC_t=float(np.median(st1) * 1000), med_stock_hi_kgC_t=float(np.median(st2) * 1000),
        ))
    pd.DataFrame(bd_rows).to_csv(TAB / "T27c_soc_bd_sensitivity.csv", index=False)

    # Transparent economic break-even scenario matrix (100 t biochar: 10.0 ha vs 4.44 ha -> +5.56 extra ha)
    # Uses observed median +4.21 t extra grain (and multi-year +4.71 t / non-China +1.61 t)
    extra_ha = 100.0 / 10.0 - 100.0 / 22.5  # 5.556 ha
    econ_rows = []
    for grain_t, glabel in [(4.21, "Global median (+4.21 t)"), (1.61, "Non-China median (+1.61 t)")]:
        for gprice in [200, 300]:
            for spread_cost_ha in [40, 80, 120, 160]:
                # 1-season grain revenue minus one-time extra spreading cost; break-even spreading cost per ha
                net_1yr = grain_t * gprice - extra_ha * spread_cost_ha
                be_cost_ha = grain_t * gprice / extra_ha
                econ_rows.append(dict(
                    scenario=glabel, grain_price_usd_t=gprice, extra_spread_cost_usd_ha=spread_cost_ha,
                    extra_ha=round(extra_ha, 2), grain_rev_1yr_usd=round(grain_t * gprice, 1),
                    extra_logistics_usd=round(extra_ha * spread_cost_ha, 1),
                    net_1yr_usd_per_100t=round(net_1yr, 1), breakeven_cost_usd_ha=round(be_cost_ha, 1),
                ))
    pd.DataFrame(econ_rows).to_csv(TAB / "T27c_economic_scenarios.csv", index=False)
    print("\n[T27c] 100-t cereal sensitivities:")
    print(pd.DataFrame(sub_rows)[["subset", "n_groups", "n_studies", "paired_diff_med_t", "diff_lo", "diff_hi", "spread_win_pct"]].round(2).to_string(index=False))
    print("\n[T27c] Fixed-depth SOC bulk-density dilution sensitivity:")
    print(pd.DataFrame(bd_rows).round(2).to_string(index=False))


# ==============================================================================
# T27d: SHARED-CONTROL vs INDEPENDENT-CONTROL CALIBRATION AUDIT
# ==============================================================================
def run_t27d(df):
    rows = []
    for e in E6:
        d = df[df[f"y_{e}"].notna()].reset_index(drop=True)
        R = pd.read_csv(RES / f"x25_bop_pairs_{e}.csv")
        same_ck = (d[f"{e}_CK"].round(8).values[R.a.values] == d[f"{e}_CK"].round(8).values[R.t.values])
        # Also evaluate raw ln(T) persistence & TRACE reconstructed ln(T_hat) = y_hat + ln(CK_t) vs baseline ln(T_a)
        ck_t = np.log(d[f"{e}_CK"].values[R.t.values])
        lnT_t = np.log(d[f"{e}_T"].values[R.t.values])
        lnT_a = np.log(d[f"{e}_T"].values[R.a.values])
        # Under diff-CK, TRACE predicts y_t - y_a; raw-T persistence is lnT_a
        for lab, mask in [("All pairs", np.ones(len(R), bool)), ("Shared control (same CK)", same_ck), ("Independent control (diff CK)", ~same_ck)]:
            Q = R[mask]
            if len(Q) < 20:
                continue
            r2_p = wr2(Q.y.values, Q.persist.values, Q.w.values)
            r2_tr = wr2(Q.y.values, Q.TRACE.values, Q.w.values)
            sk_tr = skill(Q.y.values, Q.TRACE.values, Q.persist.values, Q.w.values)
            # Raw log-treatment skill (predicting ln(T_t) from ln(T_a) vs ln(T_a) + (TRACE - ya))
            pred_lnT = lnT_a[mask] + (Q.TRACE.values - Q.ya.values)
            sk_rawT = skill(lnT_t[mask], pred_lnT, lnT_a[mask], Q.w.values)
            rows.append(dict(
                endpoint=e, subset=lab, n_pairs=len(Q), share_pct=float(len(Q) / len(R) * 100),
                n_studies=int(Q.study.nunique()), R2_persist=r2_p, R2_TRACE=r2_tr,
                TRACE_skill=sk_tr, raw_lnT_skill=sk_rawT,
            ))
    pd.DataFrame(rows).to_csv(TAB / "T27d_shared_control_calibration.csv", index=False)
    print("\n[T27d] Shared-control vs independent-control calibration:")
    print(pd.DataFrame(rows)[["endpoint", "subset", "n_pairs", "share_pct", "R2_persist", "R2_TRACE", "TRACE_skill"]].round(3).to_string(index=False))


# ==============================================================================
# T27e: PILOT ABSOLUTE DOSE QUANTILES, TIERS & DISTANCE-TO-TARGET STRATA
# ==============================================================================
def run_t27e(df):
    q_rows, tier_rows = [], []
    for e in E6:
        d = df[df[f"y_{e}"].notna()].reset_index(drop=True)
        R = pd.read_csv(RES / f"x25_bop_pairs_{e}.csv")
        Q_sc = R[R.same_co].copy()
        Q_sc["grp"] = d.ExpKey.astype(str).values[Q_sc.a.values] + "_" + d.Treatment.astype(str).values[Q_sc.a.values]
        Q_agg = Q_sc.groupby(["grp", "a", "t"], as_index=False).agg(
            study=("study", "first"), y=("y", "first"), Ra=("Ra", "first"), Rt=("Rt", "first"),
            TRACE=("TRACE", "mean"), mundlak4=("mundlak4", "mean"),
        )
        r_lo_l, r_mid_l, r_hi_l, mids = [], [], [], []
        for grp, g in Q_agg.groupby("grp"):
            ur = np.sort(np.unique(np.concatenate([g.Ra.values, g.Rt.values])))
            if len(ur) < 3:
                continue
            rmin, rmax = ur[0], ur[-1]
            r_lo_l.append(rmin); r_hi_l.append(rmax)
            for rm in ur[1:-1]:
                s_lo = g[np.isclose(g.Rt, rm) & np.isclose(g.Ra, rmin)]
                s_hi = g[np.isclose(g.Rt, rm) & np.isclose(g.Ra, rmax)]
                if len(s_lo) == 0 or len(s_hi) == 0:
                    continue
                r_mid_l.append(rm)
                mids.append(dict(
                    study=int(s_lo.study.iloc[0]), y=float(s_lo.y.mean()),
                    r_lo=rmin, r_mid=rm, r_hi=rmax,
                    d_log_lo=abs(np.log(rm / rmin)), d_log_hi=abs(np.log(rmax / rm)),
                    tr_lo=float(s_lo.TRACE.mean()), tr_hi=float(s_hi.TRACE.mean()),
                ))
        if not mids:
            continue
        MD = pd.DataFrame(mids)
        q_rows.append(dict(
            endpoint=e, n_targets=len(MD), n_studies=int(MD.study.nunique()),
            R_lo_med=float(np.median(r_lo_l)), R_lo_q25=float(np.percentile(r_lo_l, 25)), R_lo_q75=float(np.percentile(r_lo_l, 75)),
            R_mid_med=float(np.median(r_mid_l)), R_mid_q25=float(np.percentile(r_mid_l, 25)), R_mid_q75=float(np.percentile(r_mid_l, 75)),
            R_hi_med=float(np.median(r_hi_l)), R_hi_q25=float(np.percentile(r_hi_l, 25)), R_hi_q75=float(np.percentile(r_hi_l, 75)),
        ))
        if e == "CropYield":
            for tlab, mask in [
                ("All yield mid-targets", np.ones(len(MD), bool)),
                ("High anchor <20 t/ha", (MD.r_hi < 20).values),
                ("High anchor 20-40 t/ha", ((MD.r_hi >= 20) & (MD.r_hi <= 40)).values),
                ("High anchor >40 t/ha", (MD.r_hi > 40).values),
                ("Log-distance closer to R_high", (MD.d_log_hi < MD.d_log_lo).values),
                ("Log-distance closer to R_low (or tie)", (MD.d_log_hi >= MD.d_log_lo).values),
            ]:
                s = MD[mask]
                if len(s) < 15:
                    continue
                se_lo = (s.y - s.tr_lo).values ** 2
                se_hi = (s.y - s.tr_hi).values ** 2
                rmse_lo, rmse_hi = float(np.sqrt(se_lo.mean())), float(np.sqrt(se_hi.mean()))
                pct = (rmse_hi - rmse_lo) / rmse_lo * 100.0
                lo_c, hi_c, p2 = study_boot(s.study.values, lambda ix: (np.sqrt(se_hi[ix].mean()) - np.sqrt(se_lo[ix].mean())) / np.sqrt(se_lo[ix].mean()) * 100.0, B=800, seed=7)
                tier_rows.append(dict(stratum=tlab, n_targets=len(s), n_studies=int(s.study.nunique()),
                                      rmse_lo=rmse_lo, rmse_hi=rmse_hi, pct_rmse_change=pct, lo=lo_c, hi=hi_c, p=p2))

    pd.DataFrame(q_rows).to_csv(TAB / "T27e_pilot_dose_quantiles.csv", index=False)
    pd.DataFrame(tier_rows).to_csv(TAB / "T27e_pilot_yield_strata.csv", index=False)
    print("\n[T27e] Pilot yield absolute-dose & log-distance stratification:")
    print(pd.DataFrame(tier_rows).round(3).to_string(index=False))


# ==============================================================================
# T27f: BH-FDR ADJUSTMENT (T21, T22) & WITHIN-EXPERIMENT NONLINEAR CURVATURE
# ==============================================================================
def run_t27f(df):
    t21 = pd.read_csv(TAB / "T21_all21_elasticities.csv")
    t21["q_fdr"] = bh_fdr(t21.within_p.values)
    t21[["endpoint", "domain", "n_ladder", "studies_ladder", "within_theta", "within_pct_2x", "within_p", "q_fdr"]].to_csv(
        TAB / "T27f_t21_fdr.csv", index=False
    )
    t22 = pd.read_csv(TAB / "T22_paddy_upland_inversion.csv")
    t22["diff_q_fdr"] = bh_fdr(t22.diff_p.values)
    t22[["endpoint", "studies_upland", "studies_rice", "upland_pct_2x", "rice_pct_2x", "diff_theta", "diff_p", "diff_q_fdr"]].to_csv(
        TAB / "T27f_t22_fdr.csv", index=False
    )

    # Within-experiment quadratic model: dm_y ~ b1 * dm_x + b2 * dm_x2 (where x = ln(R), x2 = (ln(R) - mean_lnR)^2)
    # Using experiments with >=3 distinct rates!
    nl_rows = []
    for e in E6:
        sub = df[df[f"y_{e}"].notna() & (df.BiocharAddition > 0)].copy()
        n_rates = sub.groupby("ExpKey").BiocharAddition.transform("nunique")
        sub = sub[n_rates >= 3].copy()
        x_ctr = sub["logDose"] - sub["logDose"].mean()
        sub["x1"] = x_ctr
        sub["x2"] = x_ctr ** 2
        dm_y = sub[f"y_{e}"] - sub.groupby("ExpKey")[f"y_{e}"].transform("mean")
        dm_x1 = sub["x1"] - sub.groupby("ExpKey")["x1"].transform("mean")
        dm_x2 = sub["x2"] - sub.groupby("ExpKey")["x2"].transform("mean")
        X = np.column_stack([dm_x1.values, dm_x2.values])
        yv = dm_y.values
        st = sub["StudyID"].values
        XtX = np.linalg.pinv(X.T @ X)
        b = XtX @ (X.T @ yv)
        res = yv - X @ b
        meat = sum(np.outer(X[st == sid].T @ res[st == sid], X[st == sid].T @ res[st == sid]) for sid in np.unique(st))
        V = XtX @ meat @ XtX
        se = np.sqrt(np.diag(V))
        p1 = float(2 * (1 - stats.norm.cdf(abs(b[0] / se[0]))))
        p2 = float(2 * (1 - stats.norm.cdf(abs(b[1] / se[1]))))
        # Also test piecewise slope <=15 vs >15 t/ha (spline knot at ln(15))
        knot = np.log(15.0)
        sub["sp_hi"] = np.maximum(0.0, sub["logDose"] - knot)
        dm_x = sub["logDose"] - sub.groupby("ExpKey")["logDose"].transform("mean")
        dm_sp = sub["sp_hi"] - sub.groupby("ExpKey")["sp_hi"].transform("mean")
        Xs = np.column_stack([dm_x.values, dm_sp.values])
        XtXs = np.linalg.pinv(Xs.T @ Xs)
        bs = XtXs @ (Xs.T @ yv)
        ress = yv - Xs @ bs
        meats = sum(np.outer(Xs[st == sid].T @ ress[st == sid], Xs[st == sid].T @ ress[st == sid]) for sid in np.unique(st))
        Vs = XtXs @ meats @ XtXs
        ses = np.sqrt(np.diag(Vs))
        p_knot = float(2 * (1 - stats.norm.cdf(abs(bs[1] / ses[1]))))
        nl_rows.append(dict(
            endpoint=e, n_rows=len(sub), n_studies=int(sub.StudyID.nunique()),
            quad_b1=float(b[0]), quad_b2=float(b[1]), quad_b2_se=float(se[1]), quad_p2=p2,
            slope_le15=float(bs[0]), slope_gt15=float(bs[0] + bs[1]), knot_change=float(bs[1]), knot_p=p_knot,
        ))
    pd.DataFrame(nl_rows).to_csv(TAB / "T27f_nonlinear_dose_response.csv", index=False)
    print("\n[T27f] Within-experiment nonlinear curvature (>=3-rate experiments):")
    print(pd.DataFrame(nl_rows).round(4).to_string(index=False))


# ==============================================================================
# T27g: NESTED VARIANCE DECOMPOSITION BY REGION, DURATION & TITLE SETTING
# ==============================================================================
def run_t27g(df):
    t_str = df["Title"].astype(str).str.lower()
    setting_proxy = np.where(
        t_str.str.contains(r"\bpot\b|greenhouse|incubation|microcosm|mesocosm|column|\blab\b", regex=True), "Pot/greenhouse/lab title",
        np.where(t_str.str.contains(r"\bfield\b", regex=True), "Field title", "Unspecified title")
    )
    d = df.copy()
    d["setting_proxy"] = setting_proxy
    d["region_bin"] = np.where(d["Country"].astype(str).str.lower() == "china", "China", "Outside China")
    d["dur_bin"] = np.where(d["TrialDuration"] > 365, "Multi-year (>1 yr)", "Single-year (<=1 yr)")
    rows = []
    for e in ["CropYield", "SOC", "GWP"]:
        sub = d[d[f"y_{e}"].notna()].copy()
        for grp_name, col in [("Region", "region_bin"), ("Duration", "dur_bin"), ("Title setting proxy", "setting_proxy")]:
            for lvl, g in sub.groupby(col):
                if len(g) < 30 or g.StudyID.nunique() < 5:
                    continue
                y = g[f"y_{e}"].values
                ss_tot = float(np.sum((y - y.mean()) ** 2))
                st_mean = g.groupby("StudyID")[f"y_{e}"].transform("mean").values
                ex_mean = g.groupby("ExpKey")[f"y_{e}"].transform("mean").values
                ss_st = float(np.sum((st_mean - y.mean()) ** 2))
                ss_ex = float(np.sum((ex_mean - st_mean) ** 2))
                ss_wi = float(np.sum((y - ex_mean) ** 2))
                rows.append(dict(
                    endpoint=e, stratum=grp_name, level=lvl, n=len(g), studies=int(g.StudyID.nunique()),
                    between_study_pct=ss_st / ss_tot * 100, between_exp_pct=ss_ex / ss_tot * 100,
                    within_exp_pct=ss_wi / ss_tot * 100,
                ))
    pd.DataFrame(rows).to_csv(TAB / "T27g_variance_by_strata.csv", index=False)
    print("\n[T27g] Variance decomposition by region/duration/title setting:")
    print(pd.DataFrame(rows).round(1).to_string(index=False))


def main():
    df = load()
    run_t27a()
    run_t27b(df)
    run_t27c(df)
    run_t27d(df)
    run_t27e(df)
    run_t27f(df)
    run_t27g(df)
    print("\nALL T27 REVIEWER RIGOR ANALYSES COMPLETE.")


if __name__ == "__main__":
    main()
