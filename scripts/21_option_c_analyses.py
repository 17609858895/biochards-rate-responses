"""21_option_c_analyses.py -- Within-experiment rate responses, yield allocation and calibration in BiocharDS.

Generates summary tables (tables/T21..T26_*.csv) and plotting intermediates (results/x21..x26_*.csv):
  T21: All 21-endpoint within-experiment vs pooled rate elasticities & study-bootstrap within-minus-pooled tests
  T22: Formal paddy rice vs upland cropland rate-elasticity interaction + leave-one-study-out jackknife + net climate accounting
  T23: Per-hectare vs per-tonne (fixed biochar supply) allocation paradox:
       - T23_per_tonne_allocation.csv (single-endpoint flips & efficiency ratios, 800 study bootstraps)
       - T23_per_tonne_elasticity.csv (within-experiment efficiency decay elasticity per doubling)
       - T23_soc_retention_robustness.csv (subset & jackknife robustness of apparent SOC retention decay)
       - T23_multi_endpoint_per_tonne.csv (2-endpoint & 27-group 3-endpoint per-ha vs per-tonne flips)
       - T23_fixed_budget_100t.csv (strict matched <=10 vs >=20 t/ha fixed-100t counterfactual + cereal grain tonnes)
       - T23_cereal_physical_returns.csv & T23_cereal_marginal_steps.csv (dose-bin kg/t & 1st-step vs incremental collapse)
  T24: Matched yield-loss risk stratification across soil pH, initial SOC, climate, crop, biochar pH/C:N, upper rate
  T25: Bounded origin-pinned random-slope calibration (OP_pure, BOP_m4, BOP_hyb) vs BLUP4 / Mundlak4 / TRACE
       with 800-resample study-cluster bootstrap & Holm adjustment across 6 endpoints
  T26: Active pilot anchor design: common-target y(R_mid) prediction (Lowest vs Highest anchor) + full >=3-rate ladder skill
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
from common import load, RES, TAB, SEED

E6 = ["CropYield", "SOC", "pH", "TN", "N2O", "GWP"]
SETTING = ["Treatment", "Type_biochar", "PyrolysisTemperature_biochar", "CropType", "TrialDuration", "SoilDepth"]

DOMAIN_MAP = {
    "Ca": "Cations & salinity", "K": "Cations & salinity", "Na": "Cations & salinity", "Mg": "Cations & salinity",
    "SOC": "Soil C & N", "TN": "Soil C & N", "CNRatio": "Soil C & N", "DOC": "Soil C & N",
    "OlsenP": "Nutrients & pH", "NO3_N": "Nutrients & pH", "NH4_N": "Nutrients & pH", "CEC": "Nutrients & pH", "pH": "Nutrients & pH",
    "SMBC": "Microbes", "SMBN": "Microbes",
    "CropYield": "Crop yield",
    "CO2": "Greenhouse gases", "CH4": "Greenhouse gases", "N2O": "Greenhouse gases", "GWP": "Greenhouse gases", "GHGI": "Greenhouse gases",
}


def study_boot(studies, fn, B=800, seed=42):
    rng = np.random.RandomState(seed)
    st = np.asarray(studies)
    u = np.unique(st)
    ix = {s: np.where(st == s)[0] for s in u}
    vals = []
    for _ in range(B):
        sel = np.concatenate([ix[s] for s in rng.choice(u, len(u))])
        vals.append(fn(sel))
    vals = np.asarray(vals, float)
    return float(np.nanpercentile(vals, 2.5)), float(np.nanpercentile(vals, 97.5)), float(np.nanmean(vals <= 0)), float(np.nanmean(vals >= 0))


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


def within_slope_cluster(d, ycol, xcol="logDose", grp="ExpKey"):
    sub = d[d[ycol].notna() & d[xcol].notna()].copy()
    dm_y = sub[ycol] - sub.groupby(grp)[ycol].transform("mean")
    dm_x = sub[xcol] - sub.groupby(grp)[xcol].transform("mean")
    lad = dm_x.abs() > 1e-9
    if lad.sum() < 10:
        return None
    xv = dm_x[lad].values
    yv = dm_y[lad].values
    st = sub.loc[lad, "StudyID"].values
    b = float(np.sum(xv * yv) / np.sum(xv ** 2))
    r = yv - b * xv
    meat = sum((np.sum(xv[st == s] * r[st == s])) ** 2 for s in np.unique(st))
    se = float(np.sqrt(meat) / np.sum(xv ** 2))
    z = b / se if se > 0 else np.nan
    p = float(2 * (1 - stats.norm.cdf(abs(z))))
    # Leave-one-study-out jackknife
    jk = []
    for s in np.unique(st):
        m = st != s
        if np.sum(xv[m] ** 2) > 1e-9:
            jk.append(float(np.sum(xv[m] * yv[m]) / np.sum(xv[m] ** 2)))
    return dict(n=int(lad.sum()), studies=int(len(np.unique(st))), theta=b, se=se,
                lo=b - 1.96 * se, hi=b + 1.96 * se,
                pct_2x=float((np.exp(b * np.log(2)) - 1) * 100),
                pct_lo=float((np.exp((b - 1.96 * se) * np.log(2)) - 1) * 100),
                pct_hi=float((np.exp((b + 1.96 * se) * np.log(2)) - 1) * 100),
                p=p, jk_min=min(jk), jk_max=max(jk))


# ==============================================================================
# T21: ALL 21 ENDPOINTS WITHIN-EXPERIMENT vs POOLED ELASTICITY ATLAS
# ==============================================================================
def run_t21(df):
    rows = []
    ycols = [c for c in df.columns if c.startswith("y_")]
    for c in ycols:
        ep = c[2:]
        sub = df[df[c].notna() & (df["BiocharAddition"] > 0)].copy()
        w = within_slope_cluster(sub, c)
        if w is None:
            continue
        # Pooled OLS + cluster SE
        xp = sub["logDose"].values
        yp = sub[c].values
        stp = sub["StudyID"].values
        xpc = xp - xp.mean()
        ypc = yp - yp.mean()
        bp = float(np.sum(xpc * ypc) / np.sum(xpc ** 2))
        rp = ypc - bp * xpc
        sep = float(np.sqrt(sum((np.sum(xpc[stp == s] * rp[stp == s])) ** 2 for s in np.unique(stp))) / np.sum(xpc ** 2))

        # Study-bootstrap of within - pooled
        ex = sub["ExpKey"].values
        def diff_fn(ix):
            yy, ll, ee_raw = yp[ix], xp[ix], ex[ix]
            # preserve duplicate draw identity by separating consecutive study blocks
            blk = np.cumsum(np.r_[1, np.diff(ix) != 1])
            ee = pd.factorize(pd.Series(ee_raw).astype(str) + "_" + pd.Series(blk).astype(str))[0]
            dy = yy - pd.Series(yy).groupby(ee).transform("mean").values
            dx = ll - pd.Series(ll).groupby(ee).transform("mean").values
            sxx = np.sum(dx * dx)
            if sxx < 1e-9:
                return np.nan
            bw = np.sum(dx * dy) / sxx
            bp_ = np.sum((ll - ll.mean()) * (yy - yy.mean())) / np.sum((ll - ll.mean()) ** 2)
            return bw - bp_

        d_lo, d_hi, _, _ = study_boot(stp, diff_fn, B=800, seed=101)
        rows.append(dict(
            endpoint=ep, domain=DOMAIN_MAP.get(ep, "Other"),
            n_total=len(sub), studies_total=int(sub.StudyID.nunique()),
            n_ladder=w["n"], studies_ladder=w["studies"],
            within_theta=w["theta"], within_se=w["se"], within_lo=w["lo"], within_hi=w["hi"],
            within_pct_2x=w["pct_2x"], within_pct_lo=w["pct_lo"], within_pct_hi=w["pct_hi"], within_p=w["p"],
            jk_min=w["jk_min"], jk_max=w["jk_max"],
            pooled_theta=bp, pooled_se=sep,
            within_minus_pooled=w["theta"] - bp, diff_lo=d_lo, diff_hi=d_hi,
            diff_excludes_zero=bool(d_lo > 0 or d_hi < 0),
        ))
    T = pd.DataFrame(rows).sort_values("within_theta", ascending=False).reset_index(drop=True)
    T.to_csv(TAB / "T21_all21_elasticities.csv", index=False)
    print(f"[T21] Saved {len(T)} endpoints. Top +: {T.iloc[0].endpoint} ({T.iloc[0].within_pct_2x:+.1f}%), Top -: {T.iloc[-1].endpoint} ({T.iloc[-1].within_pct_2x:+.1f}%)")
    return T


# ==============================================================================
# T22: PADDY RICE vs UPLAND CROPLAND INVERSION & NET CLIMATE ACCOUNTING
# ==============================================================================
def run_t22(df):
    is_rice = (df["CropClass"].astype(str).str.lower().str.contains("rice") |
               df["CropType"].astype(str).str.lower().str.contains("rice|paddy")).astype(float)
    d_all = df.copy()
    d_all["is_rice"] = is_rice

    rows = []
    for e in ["CropYield", "SOC", "N2O", "CH4", "CO2", "GWP", "GHGI", "NO3_N", "NH4_N"]:
        d = d_all[d_all[f"y_{e}"].notna() & (d_all["BiocharAddition"] > 0)].copy()
        dm_y = d[f"y_{e}"] - d.groupby("ExpKey")[f"y_{e}"].transform("mean")
        dm_x = d["logDose"] - d.groupby("ExpKey")["logDose"].transform("mean")
        lad = dm_x.abs() > 1e-9
        d = d[lad].copy()
        yv, xv, rv, st = dm_y[lad].values, dm_x[lad].values, d["is_rice"].values, d["StudyID"].values
        X2 = np.column_stack([xv, xv * rv])
        XtX = np.linalg.pinv(X2.T @ X2)
        b = XtX @ (X2.T @ yv)
        res = yv - X2 @ b
        meat = np.zeros((2, 2))
        for s in np.unique(st):
            m = st == s
            v = X2[m].T @ res[m]
            meat += np.outer(v, v)
        V = XtX @ meat @ XtX
        se = np.sqrt(np.diag(V))
        b_up, b_diff = float(b[0]), float(b[1])
        b_ri = b_up + b_diff
        se_up = float(se[0])
        se_diff = float(se[1])
        se_ri = float(np.sqrt(V[0, 0] + V[1, 1] + 2 * V[0, 1]))
        p_up = float(2 * (1 - stats.norm.cdf(abs(b_up / se_up))))
        p_ri = float(2 * (1 - stats.norm.cdf(abs(b_ri / se_ri))))
        p_diff = float(2 * (1 - stats.norm.cdf(abs(b_diff / se_diff))))

        jk_ri, jk_up, jk_df = [], [], []
        for s in np.unique(st):
            m = st != s
            if np.sum(rv[m] > 0) < 5 or np.sum(rv[m] == 0) < 5:
                continue
            Xm = X2[m]
            bm = np.linalg.pinv(Xm.T @ Xm) @ (Xm.T @ yv[m])
            jk_up.append(float(bm[0]))
            jk_ri.append(float(bm[0] + bm[1]))
            jk_df.append(float(bm[1]))

        rows.append(dict(
            endpoint=e,
            n_upland=int((rv == 0).sum()), studies_upland=int(len(np.unique(st[rv == 0]))),
            n_rice=int((rv == 1).sum()), studies_rice=int(len(np.unique(st[rv == 1]))),
            upland_theta=b_up, upland_se=se_up, upland_pct_2x=float((np.exp(b_up * np.log(2)) - 1) * 100), upland_p=p_up,
            rice_theta=b_ri, rice_se=se_ri, rice_pct_2x=float((np.exp(b_ri * np.log(2)) - 1) * 100), rice_p=p_ri,
            diff_theta=b_diff, diff_se=se_diff, diff_p=p_diff,
            rice_jk_min=min(jk_ri), rice_jk_max=max(jk_ri),
            diff_jk_min=min(jk_df), diff_jk_max=max(jk_df),
        ))
    T = pd.DataFrame(rows)
    T.to_csv(TAB / "T22_paddy_upland_inversion.csv", index=False)

    # Save study-level Rice vs Upland GWP slopes for Fig. 2d
    gwp_rows = []
    for sys_lab, rflag in [("Paddy rice", 1.0), ("Upland", 0.0)]:
        sub = d_all[(d_all["is_rice"] == rflag) & d_all["y_GWP"].notna() & (d_all["BiocharAddition"] > 0)].copy()
        sub = sub[sub.groupby("ExpKey").BiocharAddition.transform("nunique") >= 2]
        for sid, gs in sub.groupby("StudyID"):
            dy = gs.y_GWP - gs.groupby("ExpKey").y_GWP.transform("mean")
            dx = gs.logDose - gs.groupby("ExpKey").logDose.transform("mean")
            sxx = float((dx ** 2).sum())
            if sxx > 1e-6:
                gwp_rows.append(dict(system=sys_lab, StudyID=int(sid), Author=gs.Author.iloc[0],
                                     n=len(gs), slope=float((dx * dy).sum() / sxx), sxx=sxx))
    pd.DataFrame(gwp_rows).to_csv(RES / "x22_gwp_study_slopes.csv", index=False)

    # Net climate accounting on co-measured SOC + GWP rows
    nc = df[df.SOC_T.notna() & df.SOC_CK.notna() & df.GWP_T.notna() & df.GWP_CK.notna() & (df.BiocharAddition > 0)].copy()
    nc["BD_use"] = nc["BD_initial"].fillna(1.3)
    nc["Depth_use"] = nc["SoilDepth"].fillna(20.0)
    nc["dSOC_CO2eq_kgha"] = (nc["SOC_T"] - nc["SOC_CK"]) * nc["BD_use"] * nc["Depth_use"] * 0.1 * (44.0 / 12.0) * 1000.0
    nc["neg_dGWP_kgha"] = -(nc["GWP_T"] - nc["GWP_CK"])
    nc["soc_share_abs"] = nc["dSOC_CO2eq_kgha"].abs() / (nc["dSOC_CO2eq_kgha"].abs() + nc["neg_dGWP_kgha"].abs())
    nc[["StudyID", "ExpKey", "BiocharAddition", "dSOC_CO2eq_kgha", "neg_dGWP_kgha", "soc_share_abs"]].to_csv(
        RES / "x22_net_climate_accounting.csv", index=False
    )
    print(f"[T22] Rice vs Upland GWP diff={T.loc[T.endpoint=='GWP','diff_theta'].values[0]:+.3f} (p={T.loc[T.endpoint=='GWP','diff_p'].values[0]:.5f}); "
          f"Net accounting n={len(nc)}, st={nc.StudyID.nunique()}, median SOC share={nc.soc_share_abs.median()*100:.1f}%")
    return T


# ==============================================================================
# T23: BIOCHAR ALLOCATION PARADOX (PER-HECTARE vs PER-TONNE & 100-t COUNTERFACTUAL)
# ==============================================================================
def run_t23(df):
    alloc_rows = []
    elast_rows = []
    ep_dirs = [("CropYield", 1), ("SOC", 1), ("N2O", -1), ("TN", 1), ("pH", 1), ("GWP", -1), ("GHGI", -1), ("CH4", -1), ("CO2", -1)]

    for e, gdir in ep_dirs:
        sub = df[(df[f"{e}_T"] > 0) & (df[f"{e}_CK"] > 0) & (df["BiocharAddition"] > 0)].copy()
        sub["CK_r"] = sub[f"{e}_CK"].round(8)
        m = ["StudyID", "ExpID", "CK_r"] + SETTING
        sub = sub.dropna(subset=m).copy()
        pairs = []
        for _, g in sub.groupby(m):
            gr = g.groupby("BiocharAddition", as_index=False).agg(
                T_val=(f"{e}_T", "median"), CK_val=(f"{e}_CK", "median"), st=("StudyID", "first")
            ).sort_values("BiocharAddition")
            if len(gr) < 2:
                continue
            for i in range(len(gr)):
                for j in range(i + 1, len(gr)):
                    a, b = gr.iloc[i], gr.iloc[j]
                    if b.BiocharAddition <= a.BiocharAddition * 1.01:
                        continue
                    b1_ha = (a.T_val / a.CK_val - 1.0) * gdir
                    b2_ha = (b.T_val / b.CK_val - 1.0) * gdir
                    b1_ton = b1_ha / a.BiocharAddition
                    b2_ton = b2_ha / b.BiocharAddition
                    pairs.append(dict(
                        StudyID=int(a.st), R1=a.BiocharAddition, R2=b.BiocharAddition,
                        b1_ha=b1_ha, b2_ha=b2_ha, b1_ton=b1_ton, b2_ton=b2_ton,
                        hi_wins_ha=int(b2_ha > b1_ha + 1e-9),
                        lo_wins_ton=int(b1_ton > b2_ton + 1e-9),
                        both_pos=int(b1_ha > 0 and b2_ha > 0),
                        eff_ratio=(b1_ton / b2_ton) if (b1_ha > 0 and b2_ha > 0) else np.nan,
                    ))
        P = pd.DataFrame(pairs)
        ha_lo, ha_hi, _, _ = study_boot(P.StudyID.values, lambda ix: P.hi_wins_ha.values[ix].mean(), B=800, seed=42)
        tn_lo, tn_hi, _, _ = study_boot(P.StudyID.values, lambda ix: P.lo_wins_ton.values[ix].mean(), B=800, seed=42)
        pos_p = P[P.both_pos == 1].reset_index(drop=True)
        er_lo, er_hi, _, _ = study_boot(pos_p.StudyID.values, lambda ix: np.median(pos_p.eff_ratio.values[ix]), B=800, seed=42) if len(pos_p) >= 10 else (np.nan, np.nan, np.nan, np.nan)
        alloc_rows.append(dict(
            endpoint=e, n_pairs=len(P), n_studies=int(P.StudyID.nunique()),
            per_ha_hi_wins=float(P.hi_wins_ha.mean()), per_ha_lo=ha_lo, per_ha_hi=ha_hi,
            per_tonne_lo_wins=float(P.lo_wins_ton.mean()), per_tonne_lo=tn_lo, per_tonne_hi=tn_hi,
            n_both_pos=int(len(pos_p)), eff_ratio_med=float(pos_p.eff_ratio.median()) if len(pos_p) else np.nan,
            eff_ratio_lo=er_lo, eff_ratio_hi=er_hi,
        ))

        # Per-tonne efficiency elasticity (beneficial observations inside matched settings)
        if e in ("CropYield", "SOC", "TN", "N2O", "GWP", "GHGI"):
            d_el = sub.copy()
            d_el["ben"] = (d_el[f"{e}_T"] / d_el[f"{e}_CK"] - 1.0) * gdir
            d_el = d_el[d_el["ben"] > 0.001].copy()
            d_el["log_eff"] = np.log(d_el["ben"] / d_el["BiocharAddition"])
            d_el["gid"] = d_el.groupby(m).ngroup()
            w = within_slope_cluster(d_el, "log_eff", "logDose", "gid")
            if w:
                elast_rows.append(dict(endpoint=e, n_rows=w["n"], n_studies=w["studies"],
                                       beta=w["theta"], se=w["se"], lo=w["lo"], hi=w["hi"],
                                       pct_2x=w["pct_2x"], pct_lo=w["pct_lo"], pct_hi=w["pct_hi"],
                                       p=w["p"], jk_min=w["jk_min"], jk_max=w["jk_max"]))

    pd.DataFrame(alloc_rows).to_csv(TAB / "T23_per_tonne_allocation.csv", index=False)
    pd.DataFrame(elast_rows).to_csv(TAB / "T23_per_tonne_elasticity.csv", index=False)

    # SOC retention decay robustness subsets
    soc = df[(df.SOC_T > 0) & (df.SOC_CK > 0) & (df.BiocharAddition > 0)].copy()
    soc["CK_r"] = soc["SOC_CK"].round(8)
    m_s = ["StudyID", "ExpID", "CK_r"] + SETTING
    soc = soc.dropna(subset=m_s).copy()
    soc["dSOC_per_t"] = (soc["SOC_T"] - soc["SOC_CK"]) / soc["BiocharAddition"]
    soc = soc[soc["dSOC_per_t"] > 0].copy()
    soc["log_eff"] = np.log(soc["dSOC_per_t"])
    rob_rows = []
    for lab, mask in [
        ("All matched SOC ladders", np.ones(len(soc), bool)),
        ("Fixed depth 15–20 cm", soc["SoilDepth"].isin([15, 20]).values),
        ("Rates ≤40 t ha⁻¹", (soc["BiocharAddition"] <= 40).values),
        ("Rates 2–50 t ha⁻¹", ((soc["BiocharAddition"] >= 2) & (soc["BiocharAddition"] <= 50)).values),
        ("Duration ≤1 yr", (soc["TrialDuration"] <= 365).values),
        ("Duration >1 yr", (soc["TrialDuration"] > 365).values),
    ]:
        ps = soc[mask].copy()
        ps["gid"] = ps.groupby(m_s).ngroup()
        w = within_slope_cluster(ps, "log_eff", "logDose", "gid")
        if w:
            rob_rows.append(dict(subset=lab, n_rows=w["n"], n_studies=w["studies"],
                                 beta=w["theta"], se=w["se"], lo=w["lo"], hi=w["hi"],
                                 pct_2x=w["pct_2x"], p=w["p"], jk_min=w["jk_min"], jk_max=w["jk_max"]))
    pd.DataFrame(rob_rows).to_csv(TAB / "T23_soc_retention_robustness.csv", index=False)

    # Multi-endpoint per-hectare vs per-tonne flips (2-endpoint pairs + 27-group 3-endpoint)
    me_rows = []
    for e1, d1, e2, d2 in [("CropYield", 1, "SOC", 1), ("CropYield", 1, "N2O", -1), ("SOC", 1, "N2O", -1), ("CropYield", 1, "GHGI", -1)]:
        sub2 = df[(df[f"{e1}_T"] > 0) & (df[f"{e1}_CK"] > 0) & (df[f"{e2}_T"] > 0) & (df[f"{e2}_CK"] > 0) & (df.BiocharAddition > 0)].copy()
        sub2["c1"] = sub2[f"{e1}_CK"].round(8)
        sub2["c2"] = sub2[f"{e2}_CK"].round(8)
        m2 = ["StudyID", "ExpID", "c1", "c2"] + SETTING
        sub2 = sub2.dropna(subset=m2)
        p2 = []
        for _, g in sub2.groupby(m2):
            gr = g.groupby("BiocharAddition", as_index=False).agg(
                r1=(f"{e1}_T", "median"), ck1=(f"{e1}_CK", "median"),
                r2=(f"{e2}_T", "median"), ck2=(f"{e2}_CK", "median"),
                st=("StudyID", "first"),
            ).sort_values("BiocharAddition")
            if len(gr) < 2:
                continue
            for i in range(len(gr)):
                for j in range(i + 1, len(gr)):
                    a, b = gr.iloc[i], gr.iloc[j]
                    if b.BiocharAddition <= a.BiocharAddition * 1.01:
                        continue
                    k = b.BiocharAddition / a.BiocharAddition
                    h1_a, h1_b = (a.r1 / a.ck1 - 1) * d1, (b.r1 / b.ck1 - 1) * d1
                    h2_a, h2_b = (a.r2 / a.ck2 - 1) * d2, (b.r2 / b.ck2 - 1) * d2
                    p2.append(dict(
                        st=int(a.st),
                        ha_both_hi=int(h1_b > h1_a and h2_b > h2_a),
                        ha_both_lo=int(h1_a > h1_b and h2_a > h2_b),
                        ton_both_lo=int(k * h1_a > h1_b and k * h2_a > h2_b),
                        ton_both_hi=int(k * h1_a < h1_b and k * h2_a < h2_b),
                    ))
        P2 = pd.DataFrame(p2)
        tlo_l, tlo_h, _, _ = study_boot(P2.st.values, lambda ix: P2.ton_both_lo.values[ix].mean(), B=800, seed=42)
        thi_l, thi_h, _, _ = study_boot(P2.st.values, lambda ix: P2.ton_both_hi.values[ix].mean(), B=800, seed=42)
        hhi_l, hhi_h, _, _ = study_boot(P2.st.values, lambda ix: P2.ha_both_hi.values[ix].mean(), B=800, seed=42)
        me_rows.append(dict(
            pair=f"{e1}+{e2}", n_pairs=len(P2), n_studies=int(P2.st.nunique()),
            ha_both_hi=float(P2.ha_both_hi.mean()), ha_both_hi_lo=hhi_l, ha_both_hi_hi=hhi_h,
            ha_both_lo=float(P2.ha_both_lo.mean()),
            ton_both_lo=float(P2.ton_both_lo.mean()), ton_both_lo_lo=tlo_l, ton_both_lo_hi=tlo_h,
            ton_both_hi=float(P2.ton_both_hi.mean()), ton_both_hi_lo=thi_l, ton_both_hi_hi=thi_h,
        ))
    pd.DataFrame(me_rows).to_csv(TAB / "T23_multi_endpoint_per_tonne.csv", index=False)

    # Strict 27-group 3-endpoint per-ha vs per-tonne summary (aligned verbatim with Joint_dose_rankings.csv!)
    MATCH3 = ["StudyID", "ExpID", "CropYield_CK", "SOC_CK", "N2O_CK"] + SETTING
    sub3 = df.copy()
    for e in ["CropYield", "SOC", "N2O"]:
        sub3[f"RR_{e}"] = sub3[f"{e}_T"].where(sub3[f"{e}_T"] > 0) / sub3[f"{e}_CK"].where(sub3[f"{e}_CK"] > 0)
    sub3 = sub3.loc[sub3.BiocharAddition > 0].dropna(subset=MATCH3 + ["RR_CropYield", "RR_SOC", "RR_N2O"]).copy()
    for c in ["CropYield_CK", "SOC_CK", "N2O_CK"]:
        sub3[c] = sub3[c].round(8)
    sub3 = sub3[sub3.groupby(MATCH3).BiocharAddition.transform("nunique") >= 2]
    JR = pd.read_csv(ROOT / "tables/joint_rates" / "Joint_dose_rankings.csv")
    ha_map = JR.set_index(MATCH3)["has_joint_best"].to_dict()
    g27 = []
    for key, g in sub3.groupby(MATCH3):
        gr = g.groupby("BiocharAddition", as_index=False).agg(
            Y=("RR_CropYield", "median"), S=("RR_SOC", "median"), N=("RR_N2O", "median"), st=("StudyID", "first")
        ).sort_values("BiocharAddition")
        r_lo, r_hi = gr.iloc[0], gr.iloc[-1]
        k = r_hi.BiocharAddition / r_lo.BiocharAddition
        # Per-ha joint best verbatim from Joint_dose_rankings.csv (9/27)
        ha_joint = int(ha_map.get(key, 0))
        # Per-tonne lowest vs highest
        spY = int(k * (r_lo.Y - 1) > (r_hi.Y - 1))
        spS = int(k * (r_lo.S - 1) > (r_hi.S - 1))
        spN = int(k * (-(r_lo.N - 1)) > (-(r_hi.N - 1)))
        g27.append(dict(StudyID=int(r_lo.st), n_rates=len(gr), R_lo=r_lo.BiocharAddition, R_hi=r_hi.BiocharAddition,
                        ha_joint=ha_joint, spread_Y=spY, spread_S=spS, spread_N=spN,
                        spread_n_wins=spY + spS + spN))
    pd.DataFrame(g27).to_csv(TAB / "T23_three_endpoint_27groups_per_tonne.csv", index=False)

    # Fixed 100-tonne biochar counterfactual (strict matched <=10 vs >=20 t/ha)
    fb_rows = []
    for e, gdir in [("CropYield", 1), ("SOC", 1), ("N2O", -1), ("GWP", -1), ("GHGI", -1), ("TN", 1)]:
        sub = df[(df[f"{e}_T"] > 0) & (df[f"{e}_CK"] > 0) & (df.BiocharAddition > 0)].copy()
        sub["CK_r"] = sub[f"{e}_CK"].round(8)
        m = ["StudyID", "ExpID", "CK_r"] + SETTING
        sub = sub.dropna(subset=m)
        rr = []
        for _, g in sub.groupby(m):
            lo = g[g.BiocharAddition <= 10.0]
            hi = g[g.BiocharAddition >= 20.0]
            if len(lo) == 0 or len(hi) == 0:
                continue
            r_lo = lo.groupby("BiocharAddition", as_index=False).agg(T_val=(f"{e}_T", "median"), CK_val=(f"{e}_CK", "median")).iloc[-1]
            r_hi = hi.groupby("BiocharAddition", as_index=False).agg(T_val=(f"{e}_T", "median"), CK_val=(f"{e}_CK", "median")).iloc[0]
            b_lo = (r_lo.T_val / r_lo.CK_val - 1.0) * gdir
            b_hi = (r_hi.T_val / r_hi.CK_val - 1.0) * gdir
            tot_lo = (100.0 / r_lo.BiocharAddition) * b_lo
            tot_hi = (100.0 / r_hi.BiocharAddition) * b_hi
            rr.append(dict(st=int(g.StudyID.iloc[0]), R_lo=r_lo.BiocharAddition, R_hi=r_hi.BiocharAddition,
                           b_lo_ha=b_lo, b_hi_ha=b_hi, tot_lo=tot_lo, tot_hi=tot_hi,
                           spread_wins=int(tot_lo > tot_hi),
                           ratio=(tot_lo / tot_hi) if (tot_lo > 0 and tot_hi > 0) else np.nan))
        R = pd.DataFrame(rr)
        w_lo, w_hi, _, _ = study_boot(R.st.values, lambda ix: R.spread_wins.values[ix].mean(), B=800, seed=42)
        fb_rows.append(dict(
            endpoint=e, n_groups=len(R), n_studies=int(R.st.nunique()),
            med_R_lo=float(R.R_lo.median()), med_R_hi=float(R.R_hi.median()),
            med_ha_lo_pct=float(R.b_lo_ha.median() * 100), med_ha_hi_pct=float(R.b_hi_ha.median() * 100),
            spread_wins=float(R.spread_wins.mean()), spread_wins_lo=w_lo, spread_wins_hi=w_hi,
            n_both_pos=int(R.ratio.notna().sum()), med_ratio_pos=float(R.ratio.median()),
        ))
    pd.DataFrame(fb_rows).to_csv(TAB / "T23_fixed_budget_100t.csv", index=False)

    # Cereal physical returns (kg grain / t biochar) & 100-tonne paired physical grain gain
    cereal_mask = df["CropClass"].isin(["Wheat", "Maize", "Rice", "Cereal", "Barley", "Sorghum"]) | \
                  df["CropType"].astype(str).str.lower().str.contains("wheat|maize|corn|rice|barley|oat|sorghum|millet")
    yc = df[cereal_mask & (df.CropYield_T > 0) & (df.CropYield_CK >= 0.5) & (df.CropYield_CK <= 25.0) & (df.BiocharAddition > 0)].copy()
    yc["kg_per_t"] = (yc["CropYield_T"] - yc["CropYield_CK"]) * 1000.0 / yc["BiocharAddition"]
    yc["dose_bin"] = pd.cut(yc["BiocharAddition"], [0, 5, 10, 20, 40, 1000], labels=["<=5", "5-10", "10-20", "20-40", ">40"])
    bin_rows = []
    for blab, g in yc.groupby("dose_bin", observed=False):
        ml, mh, _, _ = study_boot(g.StudyID.values, lambda ix: np.median(g.kg_per_t.values[ix]), B=800, seed=42)
        bin_rows.append(dict(dose_bin=str(blab), n=len(g), studies=int(g.StudyID.nunique()),
                             med_rate=float(g.BiocharAddition.median()),
                             med_kg_per_t=float(g.kg_per_t.median()), med_lo=ml, med_hi=mh,
                             q25=float(g.kg_per_t.quantile(0.25)), q75=float(g.kg_per_t.quantile(0.75))))
    pd.DataFrame(bin_rows).to_csv(TAB / "T23_cereal_physical_returns.csv", index=False)
    yc[["StudyID", "ExpKey", "CropClass", "BiocharAddition", "dose_bin", "CropYield_CK", "CropYield_T", "kg_per_t"]].to_csv(
        RES / "x23_cereal_kg_per_t.csv", index=False
    )

    # Strict matched cereal steps & 100-tonne grain counterfactual
    yc["CK_r"] = yc["CropYield_CK"].round(8)
    m_y = ["StudyID", "ExpID", "CK_r"] + SETTING
    yc_m = yc.dropna(subset=m_y)
    steps, c100 = [], []
    for _, g in yc_m.groupby(m_y):
        gr = g.groupby("BiocharAddition", as_index=False).agg(T_val=("CropYield_T", "median"), CK_val=("CropYield_CK", "median"), st=("StudyID", "first")).sort_values("BiocharAddition")
        if len(gr) >= 2:
            r0 = gr.iloc[0]
            first_kg = (r0.T_val - r0.CK_val) * 1000.0 / r0.BiocharAddition
            for j in range(1, len(gr)):
                rj, rp = gr.iloc[j], gr.iloc[j - 1]
                if rj.BiocharAddition <= rp.BiocharAddition * 1.05:
                    continue
                marg_kg = (rj.T_val - rp.T_val) * 1000.0 / (rj.BiocharAddition - rp.BiocharAddition)
                steps.append(dict(StudyID=int(r0.st), R_from=rp.BiocharAddition, R_to=rj.BiocharAddition,
                                  first_kg_t=first_kg, marg_kg_t=marg_kg,
                                  marg_lt_first=int(marg_kg < first_kg), marg_neg=int(marg_kg < 0)))
        lo = g[g.BiocharAddition <= 10.0]
        hi = g[g.BiocharAddition >= 20.0]
        if len(lo) and len(hi):
            rl = lo.groupby("BiocharAddition", as_index=False).agg(T_val=("CropYield_T", "median"), CK_val=("CropYield_CK", "median")).iloc[-1]
            rh = hi.groupby("BiocharAddition", as_index=False).agg(T_val=("CropYield_T", "median"), CK_val=("CropYield_CK", "median")).iloc[0]
            glo = (100.0 / rl.BiocharAddition) * (rl.T_val - rl.CK_val)
            ghi = (100.0 / rh.BiocharAddition) * (rh.T_val - rh.CK_val)
            c100.append(dict(StudyID=int(g.StudyID.iloc[0]), CropClass=str(g.CropClass.iloc[0]),
                             R_lo=rl.BiocharAddition, R_hi=rh.BiocharAddition,
                             grain_100t_spread=glo, grain_100t_conc=ghi, delta_spread_minus_conc=glo - ghi))
    ST = pd.DataFrame(steps)
    C100 = pd.DataFrame(c100)
    ST.to_csv(RES / "x23_cereal_marginal_steps.csv", index=False)
    C100.to_csv(RES / "x23_cereal_100t_pairs.csv", index=False)
    d_lo, d_hi, _, _ = study_boot(C100.StudyID.values, lambda ix: np.median(C100.delta_spread_minus_conc.values[ix]), B=800, seed=0)
    w_lo, w_hi, _, _ = study_boot(C100.StudyID.values, lambda ix: np.mean(C100.delta_spread_minus_conc.values[ix] > 0), B=800, seed=0)
    pd.DataFrame([dict(
        n_steps=len(ST), studies_steps=int(ST.StudyID.nunique()),
        first_step_med_kg_t=float(ST.first_kg_t.median()), marginal_med_kg_t=float(ST.marg_kg_t.median()),
        pct_marg_lt_first=float(ST.marg_lt_first.mean() * 100), pct_marg_neg=float(ST.marg_neg.mean() * 100),
        n_100t_groups=len(C100), studies_100t=int(C100.StudyID.nunique()),
        med_R_lo=float(C100.R_lo.median()), med_R_hi=float(C100.R_hi.median()),
        spread_med_t_grain=float(C100.grain_100t_spread.median()), conc_med_t_grain=float(C100.grain_100t_conc.median()),
        paired_diff_med_t=float(C100.delta_spread_minus_conc.median()), paired_diff_lo=d_lo, paired_diff_hi=d_hi,
        spread_win_share=float((C100.delta_spread_minus_conc > 0).mean()), spread_win_lo=w_lo, spread_win_hi=w_hi,
    )]).to_csv(TAB / "T23_cereal_marginal_steps.csv", index=False)
    print(f"[T23] 100t grain: Spread={C100.grain_100t_spread.median():+.2f} vs Conc={C100.grain_100t_conc.median():+.2f} t "
          f"(diff={C100.delta_spread_minus_conc.median():+.2f} [{d_lo:+.2f},{d_hi:+.2f}], win={((C100.delta_spread_minus_conc>0).mean()*100):.1f}%)")


# ==============================================================================
# T24: MATCHED YIELD-LOSS RISK STRATIFICATION
# ==============================================================================
def run_t24(df):
    y_all = df[(df.CropYield_T > 0) & (df.CropYield_CK > 0) & (df.BiocharAddition > 0)].copy()
    y_all["CK_r"] = y_all["CropYield_CK"].round(8)
    m_y = ["StudyID", "ExpID", "CK_r"] + SETTING
    y_m = y_all.dropna(subset=m_y).copy()
    pr = []
    for _, g in y_m.groupby(m_y):
        gr = g.groupby("BiocharAddition", as_index=False).agg(
            y=("y_CropYield", "median"), st=("StudyID", "first"),
            pH_init=("pH_initial", "first"), SOC_init=("SOC_initial", "first"),
            ClimateZone=("ClimateZone", "first"), CropClass=("CropClass", "first"),
        ).sort_values("BiocharAddition")
        if len(gr) < 2:
            continue
        for i in range(len(gr)):
            for j in range(i + 1, len(gr)):
                a, b = gr.iloc[i], gr.iloc[j]
                if b.BiocharAddition <= a.BiocharAddition * 1.05:
                    continue
                pr.append(dict(
                    StudyID=int(a.st), R1=a.BiocharAddition, R2=b.BiocharAddition,
                    dy=b.y - a.y, hurt=int(b.y < a.y - 1e-6), hurt5=int(b.y < a.y - 0.05),
                    pH_init=a.pH_init, SOC_init=a.SOC_init, ClimateZone=a.ClimateZone, CropClass=a.CropClass,
                ))
    PR = pd.DataFrame(pr)
    rows = []
    def add_row(stratum, level, sub):
        if len(sub) < 20 or sub.StudyID.nunique() < 3:
            return
        h_lo, h_hi, _, _ = study_boot(sub.StudyID.values, lambda ix: sub.hurt.values[ix].mean() * 100, B=800, seed=42)
        h5_lo, h5_hi, _, _ = study_boot(sub.StudyID.values, lambda ix: sub.hurt5.values[ix].mean() * 100, B=800, seed=42)
        rows.append(dict(stratum=stratum, level=level, n_pairs=len(sub), n_studies=int(sub.StudyID.nunique()),
                         pct_hurt=float(sub.hurt.mean() * 100), hurt_lo=h_lo, hurt_hi=h_hi,
                         pct_hurt5=float(sub.hurt5.mean() * 100), hurt5_lo=h5_lo, hurt5_hi=h5_hi,
                         med_dy=float(sub.dy.median())))
    add_row("Overall", "All matched pairs", PR)
    for lab, lo_, hi_ in [("≤10 t/ha", 0, 10), ("10–20 t/ha", 10, 20), ("20–40 t/ha", 20, 40), (">40 t/ha", 40, 1e9)]:
        add_row("Upper rate", lab, PR[(PR.R2 > lo_) & (PR.R2 <= hi_)])
    for lab, lo_, hi_ in [("pH < 5.5", 0, 5.5), ("5.5–6.5", 5.5, 6.5), ("6.5–7.5", 6.5, 7.5), ("pH ≥ 7.5", 7.5, 14)]:
        add_row("Initial soil pH", lab, PR[(PR.pH_init >= lo_) & (PR.pH_init < hi_)])
    for lab, lo_, hi_ in [("SOC < 8", 0, 8), ("8–15", 8, 15), ("SOC ≥ 15 g/kg", 15, 1e9)]:
        add_row("Initial SOC", lab, PR[(PR.SOC_init >= lo_) & (PR.SOC_init < hi_)])
    for cz in ["Subtropic", "Tropic", "Temperate"]:
        add_row("Climate", cz, PR[PR.ClimateZone == cz])
    for cc, cname in [("wheat", "Wheat"), ("maize", "Maize"), ("rice", "Rice"), ("legume_oil", "Legume/oil"), ("vegetable_other", "Vegetable/other"), ("root_tuber", "Root/tuber")]:
        add_row("Crop", cname, PR[PR.CropClass == cc])
    T = pd.DataFrame(rows)
    T.to_csv(TAB / "T24_yield_loss_risk.csv", index=False)
    print(f"[T24] Yield loss risk overall={PR.hurt.mean()*100:.1f}% (n={len(PR)}, st={PR.StudyID.nunique()}); saved {len(T)} strata.")


# ==============================================================================
# T25 & T26: BOUNDED ORIGIN-PINNED KERNEL CALIBRATION & ACTIVE PILOT ANCHOR DESIGN
# ==============================================================================
def wr2(y, p, w):
    return float(1.0 - np.sum(w * (y - p) ** 2) / np.sum(w * (y - np.average(y, weights=w)) ** 2))

def skill(y, p, persist, w):
    return float(1.0 - np.sum(w * (y - p) ** 2) / np.sum(w * (y - persist) ** 2))

def fit_bounded_op(ra, rt, Ra, Rt, w, same_co):
    def pred(th, ra_, Ra_, Rt_, sc_):
        c = np.exp(th[0])
        tb2 = np.exp(th[1])
        ts2 = np.exp(th[2])
        sig2 = np.exp(th[3])
        rho = 1.0 / (1.0 + np.exp(-th[4]))
        phi_a = np.log1p(Ra_ / c)
        phi_t = np.log1p(Rt_ / c)
        cov = np.where(sc_, 1.0, rho) * (tb2 + ts2 * phi_t * phi_a)
        var = tb2 + ts2 * (phi_a ** 2) + sig2
        lam = np.clip(cov / (var + 1e-9), 0.0, 1.5)
        return lam * ra_

    def loss(th):
        return float(np.average((rt - pred(th, ra, Ra, Rt, same_co)) ** 2, weights=w)) + 1e-5 * np.sum(th ** 2)

    best = None
    for x0 in [[1.5, -2.0, -2.0, -3.0, 2.0], [3.0, -4.0, -1.0, -3.0, 2.0]]:
        res = minimize(loss, x0, method="L-BFGS-B", bounds=[(-2.0, 6.0), (-10, 4), (-10, 4), (-10, 4), (-4, 6)])
        if best is None or res.fun < best.fun:
            best = res
    return best.x, pred


def run_t25_t26(df):
    summ_rows, diff_rows, pilot_mid_rows, pilot_all_rows = [], [], [], []
    for e in E6:
        d = df[df[f"y_{e}"].notna()].reset_index(drop=True)
        R = pd.read_csv(RES / f"nested_pairs_{e}.csv").merge(
            pd.read_csv(RES / f"equalised_pairs_{e}.csv"), on=["rep", "fold", "t", "a"], validate="one_to_one"
        )
        R["w"] = 1.0 / R.groupby(["rep", "t"]).y.transform("size")
        R["same_co"] = d.Treatment.values[R.a.values] == d.Treatment.values[R.t.values]
        R["Ra"] = d.BiocharAddition.values[R.a.values]
        R["Rt"] = d.BiocharAddition.values[R.t.values]
        f_map = R.groupby(["rep", "fold", "t"])["mundlak4_zero"].first()
        R["m4_fa"] = R.set_index(["rep", "fold", "a"]).index.map(f_map).values
        R["m4_ft"] = R["mundlak4_zero"].values

        R["OP_pure"] = np.nan
        R["BOP_m4"] = np.nan
        for (rep, fold), te in R.groupby(["rep", "fold"]):
            tr = R[(R.rep == rep) & (R.fold != fold)]
            th_p, fn_p = fit_bounded_op(tr.ya.values, tr.y.values, tr.Ra.values, tr.Rt.values, tr.w.values, tr.same_co.values)
            R.loc[te.index, "OP_pure"] = fn_p(th_p, te.ya.values, te.Ra.values, te.Rt.values, te.same_co.values)

            th_m, fn_m = fit_bounded_op(tr.ya.values - tr.m4_fa.values, tr.y.values - tr.m4_ft.values,
                                        tr.Ra.values, tr.Rt.values, tr.w.values, tr.same_co.values)
            R.loc[te.index, "BOP_m4"] = te.m4_ft.values + fn_m(th_m, te.ya.values - te.m4_fa.values, te.Ra.values, te.Rt.values, te.same_co.values)
        R["BOP_hyb"] = 0.5 * R["BOP_m4"] + 0.5 * R["TRACE"]
        R[["rep", "fold", "t", "a", "study", "y", "ya", "persist", "blup4", "mundlak4", "TRACE", "OP_pure", "BOP_m4", "BOP_hyb", "w", "same_co", "Ra", "Rt"]].to_csv(
            RES / f"x25_bop_pairs_{e}.csv", index=False
        )

        # T25 summaries + 800-resample study bootstrap
        for lab, Q in [("all pairs", R), ("same co-treatment", R[R.same_co])]:
            Q = Q.reset_index(drop=True)
            yv, pv, wv = Q.y.values, Q.persist.values, Q.w.values
            st_u = Q.study.unique()
            ix_s = {s_: np.where(Q.study.values == s_)[0] for s_ in st_u}
            rng = np.random.RandomState(0)
            samps = [np.concatenate([ix_s[s_] for s_ in rng.choice(st_u, len(st_u))]) for _ in range(800)]
            for m in ["blup4", "mundlak4", "TRACE", "OP_pure", "BOP_m4", "BOP_hyb"]:
                r2b = [wr2(yv[s_], Q[m].values[s_], wv[s_]) for s_ in samps]
                skb = [skill(yv[s_], Q[m].values[s_], pv[s_], wv[s_]) for s_ in samps]
                summ_rows.append(dict(
                    endpoint=e, subset=lab, method=m,
                    R2=wr2(yv, Q[m].values, wv), R2_lo=float(np.percentile(r2b, 2.5)), R2_hi=float(np.percentile(r2b, 97.5)),
                    contrast_skill=skill(yv, Q[m].values, pv, wv),
                    skill_lo=float(np.percentile(skb, 2.5)), skill_hi=float(np.percentile(skb, 97.5)),
                ))
            for top, base in [("BOP_hyb", "mundlak4"), ("BOP_hyb", "blup4"), ("BOP_hyb", "TRACE"), ("BOP_m4", "mundlak4"), ("TRACE", "mundlak4")]:
                vv = np.array([skill(yv[s_], Q[top].values[s_], pv[s_], wv[s_]) - skill(yv[s_], Q[base].values[s_], pv[s_], wv[s_]) for s_ in samps])
                d0 = skill(yv, Q[top].values, pv, wv) - skill(yv, Q[base].values, pv, wv)
                p_le0 = float((vv <= 0).mean())
                p2 = float(np.clip(2 * min(p_le0, 1 - p_le0), 1 / 800, 1.0))
                diff_rows.append(dict(endpoint=e, subset=lab, top=top, base=base, d_skill=d0,
                                      lo=float(np.percentile(vv, 2.5)), hi=float(np.percentile(vv, 97.5)),
                                      p_le0=p_le0, p=p2))

        # T26A: Strict common-target y(R_mid) active pilot anchor design (averaged over all 3 reps per target!)
        Q_sc = R[R.same_co].copy()
        Q_sc["grp"] = d.ExpKey.astype(str).values[Q_sc.a.values] + "_" + d.Treatment.astype(str).values[Q_sc.a.values]
        # Average predictions across reps for each (grp, a, t)
        Q_agg = Q_sc.groupby(["grp", "a", "t"], as_index=False).agg(
            study=("study", "first"), y=("y", "first"), Ra=("Ra", "first"), Rt=("Rt", "first"),
            persist=("persist", "mean"), mundlak4=("mundlak4", "mean"), TRACE=("TRACE", "mean"),
            OP_pure=("OP_pure", "mean"), BOP_m4=("BOP_m4", "mean"), BOP_hyb=("BOP_hyb", "mean"),
        )
        mid_recs = []
        pos_recs = []
        for grp, g in Q_agg.groupby("grp"):
            ur = np.sort(np.unique(np.concatenate([g.Ra.values, g.Rt.values])))
            if len(ur) < 3:
                continue
            rmin, rmax = ur[0], ur[-1]
            # Common-target middle rates
            for rm in ur[1:-1]:
                s_lo = g[np.isclose(g.Rt, rm) & np.isclose(g.Ra, rmin)]
                s_hi = g[np.isclose(g.Rt, rm) & np.isclose(g.Ra, rmax)]
                if len(s_lo) == 0 or len(s_hi) == 0:
                    continue
                rd = dict(study=int(s_lo.study.iloc[0]), y_mid=float(s_lo.y.mean()))
                for m in ["persist", "mundlak4", "TRACE", "OP_pure", "BOP_m4", "BOP_hyb"]:
                    rd[f"{m}_LO"] = float(s_lo[m].mean())
                    rd[f"{m}_HI"] = float(s_hi[m].mean())
                mid_recs.append(rd)
            # Full >=3-rate ladder by anchor position
            for a_idx, ga in g.groupby("a"):
                ra = ga.Ra.iloc[0]
                pos = "Lowest" if np.isclose(ra, rmin) else ("Highest" if np.isclose(ra, rmax) else "Middle")
                pos_recs.append(dict(
                    study=int(ga.study.iloc[0]), pos=pos,
                    mse_persist=float(np.mean((ga.y - ga.persist) ** 2)),
                    mse_trace=float(np.mean((ga.y - ga.TRACE) ** 2)),
                    mse_bop_hyb=float(np.mean((ga.y - ga.BOP_hyb) ** 2)),
                    mse_mundlak=float(np.mean((ga.y - ga.mundlak4) ** 2)),
                ))

        MD = pd.DataFrame(mid_recs)
        for m in ["persist", "mundlak4", "TRACE", "OP_pure", "BOP_m4", "BOP_hyb"]:
            se_lo = (MD.y_mid - MD[f"{m}_LO"]).values ** 2
            se_hi = (MD.y_mid - MD[f"{m}_HI"]).values ** 2
            rmse_lo = float(np.sqrt(se_lo.mean()))
            rmse_hi = float(np.sqrt(se_hi.mean()))
            ss_tot = float(np.sum((MD.y_mid - MD.y_mid.mean()) ** 2))
            r2_lo = float(1.0 - se_lo.sum() / ss_tot)
            r2_hi = float(1.0 - se_hi.sum() / ss_tot)
            # Study-cluster bootstrap for % RMSE change (HI - LO)/LO
            d_lo, d_hi, _, p_hi_worse = study_boot(
                MD.study.values,
                lambda ix: (np.sqrt(se_hi[ix].mean()) - np.sqrt(se_lo[ix].mean())) / np.sqrt(se_lo[ix].mean()) * 100.0,
                B=800, seed=7
            )
            p_two = float(np.clip(2 * min(p_hi_worse, 1 - p_hi_worse), 1 / 800, 1.0))
            pilot_mid_rows.append(dict(
                endpoint=e, method=m, n_mid_targets=len(MD), n_studies=int(MD.study.nunique()),
                rmse_from_LO=rmse_lo, rmse_from_HI=rmse_hi,
                r2_from_LO=r2_lo, r2_from_HI=r2_hi,
                pct_rmse_change=(rmse_hi - rmse_lo) / rmse_lo * 100.0,
                pct_lo=d_lo, pct_hi=d_hi, p_two=p_two,
            ))

        PR_pos = pd.DataFrame(pos_recs)
        for pos in ["Lowest", "Middle", "Highest"]:
            gp = PR_pos[PR_pos.pos == pos]
            sp = gp.mse_persist.sum()
            for m_lab, col in [("TRACE", "mse_trace"), ("BOP_hyb", "mse_bop_hyb"), ("Mundlak4", "mse_mundlak")]:
                sk = float(1.0 - gp[col].sum() / sp)
                lo_s, hi_s, _, _ = study_boot(
                    gp.study.values,
                    lambda ix: 1.0 - gp[col].values[ix].sum() / gp.mse_persist.values[ix].sum(),
                    B=800, seed=11
                )
                pilot_all_rows.append(dict(
                    endpoint=e, anchor_pos=pos, method=m_lab,
                    n_anchors=len(gp), n_studies=int(gp.study.nunique()),
                    rmse=float(np.sqrt(gp[col].mean())), skill=sk, skill_lo=lo_s, skill_hi=hi_s,
                ))

    S25 = pd.DataFrame(summ_rows)
    D25 = pd.DataFrame(diff_rows)
    # Apply Holm across 6 endpoints per (subset, top, base)
    D25["p_holm"] = np.nan
    for (sub_, top_, base_), g in D25.groupby(["subset", "top", "base"]):
        D25.loc[g.index, "p_holm"] = holm_adjust(g.p.values)
    S25.to_csv(TAB / "T25_origin_pinned_calibration.csv", index=False)
    D25.to_csv(TAB / "T25_origin_pinned_holm.csv", index=False)
    pd.DataFrame(pilot_mid_rows).to_csv(TAB / "T26_pilot_common_target.csv", index=False)
    pd.DataFrame(pilot_all_rows).to_csv(TAB / "T26_pilot_ladder_skill.csv", index=False)
    print("[T25] Holm-significant wins of BOP_hyb over mundlak4:")
    print(D25[(D25.top == "BOP_hyb") & (D25.base == "mundlak4") & (D25.p_holm < 0.10)][["subset", "endpoint", "d_skill", "lo", "hi", "p_holm"]].round(4).to_string(index=False))
    PM = pd.DataFrame(pilot_mid_rows)
    print("[T26] Common-target y(R_mid) TRACE (HI vs LO anchor):")
    print(PM[PM.method == "TRACE"][["endpoint", "n_mid_targets", "n_studies", "rmse_from_LO", "rmse_from_HI", "r2_from_LO", "r2_from_HI", "pct_rmse_change", "p_two"]].round(4).to_string(index=False))


def main():
    df = load()
    run_t21(df)
    run_t22(df)
    run_t23(df)
    run_t24(df)
    run_t25_t26(df)
    print("\nALL OPTION C ANALYSES COMPLETE.")


if __name__ == "__main__":
    main()
