"""Returns per tonne when biochar is the only input added relative to the control.

BiocharDS codes each record by how the treated plot differs from its control. Code B means that biochar is
the only added input (any fertiliser is common to both). Other codes (BN, BNPK, BM, ...) add an input that
the control lacks, so their response divided by the biochar rate is not a return per tonne of biochar.
This script repeats the per-tonne analyses on code B, with the functions of scripts 21, 22 and 24, and keeps
the full set of codes as a sensitivity analysis. It also gives the share expected if yield gains were
proportional to the rate, and counts the choices changed by a local measurement.

Run after 21, 22 and 24. Outputs: tables/Returns_*.csv
"""
from pathlib import Path
import importlib.util
import sys
import tempfile
import warnings

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
HERE = Path(__file__).resolve().parent
ROOT, OUT = HERE.parent, HERE.parent / "tables"
sys.path.insert(0, str(HERE))
from common import load  # noqa: E402

EPS, BOOT, SEED = 1e-9, 10000, 42
KEYS = ["StudyID", "ExpID", "base", "Treatment", "Type_biochar", "PyrolysisTemperature_biochar", "CropType",
        "TrialDuration", "SoilDepth"]


GAIN = [("≤5", 0, .05), (">5–15", .05, .15), (">15", .15, 1e9)]


def module(name):
    spec = importlib.util.spec_from_file_location("m" + name[:2], HERE / f"{name}.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def save(d, name):
    d.to_csv(OUT / f"Returns_{name}.csv", index=False, encoding="utf-8-sig", float_format="%.10g")
    return d


def share(z):
    """Pair-weighted and study-weighted share favouring the lower rate, with study-bootstrap intervals."""
    s = z.groupby("StudyID").low_wins_tonne.agg(["sum", "size", "mean"])
    ix = np.random.default_rng(SEED).integers(0, len(s), (BOOT, len(s)))
    pair = s["sum"].to_numpy()[ix].sum(1) / s["size"].to_numpy()[ix].sum(1)
    study = s["mean"].to_numpy()[ix].mean(1)
    return dict(pairs=len(z), studies=len(s), lower=int(z.low_wins_tonne.sum()), share=z.low_wins_tonne.mean(),
                lo=np.percentile(pair, 2.5), hi=np.percentile(pair, 97.5), equal_study=s["mean"].mean(),
                eq_lo=np.percentile(study, 2.5), eq_hi=np.percentile(study, 97.5), q_median=z.q_break_even.median())


def yield_checks(df, pairs):
    p = pairs[pairs.subset_414].copy()
    r = df.set_index("row_id").loc[p.row_id_low.map(lambda v: int(str(v).split(",")[0]))]
    p["pH"], p["climate"] = r.pH_initial.to_numpy(float), r.ClimateZone.astype(str).to_numpy()
    title = r.Title.astype(str).str.lower()
    pot = title.str.contains(r"\bpot\b|greenhouse|incubation|microcosm|mesocosm|column|\blab\b", regex=True).to_numpy()
    field = title.str.contains("field").to_numpy() & ~pot
    b = p.Treatment.eq("B").to_numpy()
    q = p[b]
    pot, field = pot[b], field[b]
    rows = [("Primary", "Biochar only", q), ("Added inputs", "All treatment codes", p),
            ("Added inputs", "Other input also added", p[~b]),
            ("Robustness", "Exact doubling", q[np.isclose(q.high, 2 * q.low)]),
            ("Robustness", "Larger gains", q[(q.bL > .05) & (q.bH - q.bL > .05)]),
            ("Robustness", "Same product and mass basis", q[~q.StudyID.isin([51, 81, 96])]),
            ("Robustness", "China", q[q.Country == "China"]), ("Robustness", "Outside China", q[q.Country != "China"]),
            ("Setting", "Field in title", q[field]), ("Setting", "Pot or laboratory in title", q[pot]),
            ("Setting", "Pot or laboratory titles omitted", q[~pot]),
            ("Duration", "≤1 year", q[q.TrialDuration <= 365]), ("Duration", ">1 year", q[q.TrialDuration > 365])]
    for lab, lo, hi in GAIN:
        rows.append(("Gain at lower rate (%)", lab, q[(q.bL > lo) & (q.bL <= hi)]))
    for lab, lo, hi in [("<5.5", -1, 5.5), ("5.5–6.5", 5.5, 6.5), ("6.5–7.5", 6.5, 7.5), ("≥7.5", 7.5, 15)]:
        rows.append(("Initial pH", lab, q[(q.pH >= lo) & (q.pH < hi)]))
    for lab, lo, hi in [("≤5", 0, 5), (">5–10", 5, 10), (">10–20", 10, 20), (">20", 20, 1e9)]:
        rows.append(("Lower rate (t/ha)", lab, q[(q.low > lo) & (q.low <= hi)]))
    for c in ["Wheat", "Maize", "Rice"]:
        rows.append(("Crop", c, q[q.CropType.astype(str).str.contains(c, case=False)]))
    for c in sorted(set(q.climate) - {"nan"}):
        rows.append(("Climate", c, q[q.climate == c]))
    out = pd.DataFrame([dict(group=g, subset=s, **share(z)) for g, s, z in rows if len(z) >= 15])
    loo = [q[q.StudyID != s].low_wins_tonne.mean() for s in q.StudyID.unique()]
    setting = q.groupby(KEYS).low_wins_tonne.mean()
    print(f"biochar only: leave-one-study-out {min(loo):.4f}-{max(loo):.4f}; settings {len(setting)}, "
          f"equal setting {setting.mean():.4f}")
    return q, save(out, "yield_checks"), dict(loo_min=min(loo), loo_max=max(loo), settings=len(setting),
                                              equal_setting=setting.mean())


def land_and_cost(q):
    k = q.high / q.low
    ix = None
    rows = []
    for r in np.linspace(0, 1, 101):
        d = (q.bL * (1 + (k - 1) * r) - q.bH) / q.high
        s = q.assign(w=d > EPS).groupby("StudyID").w.agg(["sum", "size"]).to_numpy()
        if ix is None:
            ix = np.random.default_rng(SEED).integers(0, len(s), (BOOT, len(s)))
        x = s[ix, 0].sum(1) / s[ix, 1].sum(1)
        rows.append([round(r, 2), len(q), int((d > EPS).sum()), int((d < -EPS).sum()), int((d.abs() <= EPS).sum()),
                     (d > EPS).mean(), *np.percentile(x, [2.5, 97.5])])
    save(pd.DataFrame(rows, columns=["q", "pairs", "lower", "higher", "tie", "share", "lo", "hi"]), "land")
    rows = []
    for r in (.25, .5, .75, 1):
        for c in (0, .01, .025, .05):
            d = (q.bL + (k - 1) * (r * q.bL - c) - q.bH) / q.high
            rows.append([r, c, len(q), int((d > EPS).sum()), int((d < -EPS).sum()), int((d.abs() <= EPS).sum()),
                         (d > EPS).mean()])
    return save(pd.DataFrame(rows, columns=["response_fraction", "cost_fraction", "pairs", "low", "high", "tie",
                                            "low_share"]), "cost")


def benchmark(df, observed, reps=4000):
    """Share favouring the lower rate if true gains were proportional to the rate, given reported errors.

    One control draw and one draw per rate in each matched setting, followed by the selection rule and the
    pairing used for the observed data.
    """
    s = df[(df.CropYield_T > 0) & (df.CropYield_CK > 0) & (df.BiocharAddition > 0) & df.Treatment.eq("B")].copy()
    s["base"] = s.CropYield_CK.round(8)
    for k in ("T", "CK"):
        s["se_" + k] = s[f"CropYield_{k}_SD"] / np.sqrt(s[f"CropYield_{k}_N"]) / s.CropYield_CK
    rate, slope, se, se_c, group, a, b, st = [], [], [], [], [], [], [], []
    n = g_id = 0
    for key, g in s.dropna(subset=KEYS).groupby(KEYS):
        m = g.groupby("BiocharAddition")[["CropYield_T", "CropYield_CK", "se_T", "se_CK"]].median()
        if len(m) < 2 or m.isna().any().any():
            continue
        r, y = m.index.to_numpy(float), (m.CropYield_T / m.CropYield_CK - 1).to_numpy()
        for i in range(len(r)):
            for j in range(i + 1, len(r)):
                if r[j] > 1.01 * r[i]:
                    a.append(n + i); b.append(n + j); st.append(key[0])
        rate += list(r); slope += [(r @ y) / (r @ r)] * len(r); se += list(m.se_T); se_c.append(m.se_CK.iloc[0])
        group += [g_id] * len(r); n += len(r); g_id += 1
    rate, slope, se, se_c, group, a, b, st = map(np.asarray, (rate, slope, se, se_c, group, a, b, st))
    codes, double = np.unique(st, return_inverse=True)[1], np.isclose(rate[b], 2 * rate[a])
    rows = []
    for scale in (1, 2):
        for case, true in [("Gain proportional to rate", slope * rate), ("No yield response", 0 * rate)]:
            rng, res = np.random.default_rng(SEED), []
            for _ in range(reps):
                c = 1 + scale * se_c[group] * rng.standard_normal(g_id)[group]
                y = (1 + true + scale * se * rng.standard_normal(n)) / c - 1
                keep = (y[a] > 0) & (y[b] > y[a] + EPS)
                win = y[a] / rate[a] > y[b] / rate[b] + EPS
                cnt = np.bincount(codes[keep], minlength=codes.max() + 1)
                num = np.bincount(codes[keep], win[keep], minlength=codes.max() + 1)
                part = [win[keep & (y[a] > lo) & (y[a] <= hi)].mean() for _, lo, hi in GAIN]
                wide = y[b] > y[a] + EPS  # every pair in which the higher rate gave the larger yield
                ok = y > 1e-3
                size = np.maximum(np.bincount(group[ok], minlength=g_id), 1)
                u, v = np.log(y[ok] / rate[ok]), np.log(rate[ok])
                u = u - (np.bincount(group[ok], u, minlength=g_id) / size)[group[ok]]
                v = v - (np.bincount(group[ok], v, minlength=g_id) / size)[group[ok]]
                res.append([win[keep].mean(), (num[cnt > 0] / cnt[cnt > 0]).mean(), keep.sum(),
                            win[keep & double].mean(), *part, win[wide].mean(), 100 * (2 ** ((u @ v) / (v @ v)) - 1)])
            res = np.array(res)
            rows.append(dict(case=case, error_scale=scale, settings=g_id, candidate_pairs=len(a),
                             selected_pairs=res[:, 2].mean(), share=res[:, 0].mean(),
                             lo=np.percentile(res[:, 0], 2.5), hi=np.percentile(res[:, 0], 97.5),
                             equal_study=res[:, 1].mean(), eq_lo=np.percentile(res[:, 1], 2.5),
                             eq_hi=np.percentile(res[:, 1], 97.5), doubling=np.nanmean(res[:, 3]),
                             above_observed=(res[:, 0] >= observed).mean(),
                             all_higher=res[:, -2].mean(), all_lo=np.percentile(res[:, -2], 2.5),
                             all_hi=np.percentile(res[:, -2], 97.5), per_doubling=res[:, -1].mean(),
                             doubling_lo=np.percentile(res[:, -1], 2.5), doubling_hi=np.percentile(res[:, -1], 97.5),
                             **{f"gain {g[0]}": np.nanmean(res[:, 4 + i]) for i, g in enumerate(GAIN)},
                             **{f"gain {g[0]} hi": np.nanpercentile(res[:, 4 + i], 97.5) for i, g in enumerate(GAIN)}))
    print("median relative SE: control %.3f, treatment %.3f" % (np.median(se_c), np.median(se)))
    return save(pd.DataFrame(rows), "benchmark")


def per_tonne_tables(df):
    """Scripts 21 and 22 on biochar-only records, written to a temporary folder and collected here."""
    oc, rr = module("21_option_c_analyses"), module("22_reviewer_rigor_analyses")
    d = df[df.Treatment.eq("B")].copy()
    with tempfile.TemporaryDirectory() as t:
        t = Path(t)
        oc.TAB = oc.RES = rr.TAB = rr.RES = t
        oc.run_t23(d)
        rr.run_t27b(d)
        rr.run_t27c(d)
        read = lambda f: pd.read_csv(t / f)  # noqa: E731
        e = read("T23_per_tonne_allocation.csv").merge(
            read("T23_per_tonne_elasticity.csv").add_prefix("el_").rename(columns={"el_endpoint": "endpoint"}),
            on="endpoint", how="left")
        save(e, "endpoints")
        save(read("T23_soc_retention_robustness.csv"), "SOC_subsets")
        save(read("T27b_paddy_upland_physical_ghg.csv"), "gas")
        save(read("T27c_soc_bd_sensitivity.csv"), "SOC_density")
    return e


def three_outcomes():
    a = pd.read_csv(OUT / "Allocation_three_outcomes.csv")
    b = save(a[a.Treatment.eq("B")], "three_outcomes")
    print("three outcomes:", len(a), "groups,", len(b), "biochar only, studies", b.StudyID.nunique())
    print(pd.crosstab(b.area_majority, b.tonne_majority).to_string())
    print("joint best per ha / per t:", b.area_joint_best_including_ties.sum(), b.tonne_joint_best_including_ties.sum(),
          "| China", (b.Country == "China").sum())
    return b


def choices(df):
    c = pd.read_csv(OUT / "Allocation_choices.csv")
    c["Treatment"] = df.set_index("row_id").Treatment.reindex(c.low_id).to_numpy()
    save(c, "choices")
    models = ["Covariates", "Persistence", "Mundlak BLUP", "TRACE"]
    rows = []
    for sample, d in [("Biochar only", c[c.Treatment.eq("B")]), ("All treatment codes", c)]:
        for design, z in d.groupby("design"):
            act, sid = z.observed_gap.to_numpy(), np.unique(z.study, return_inverse=True)[1]
            w = np.random.default_rng(SEED).multinomial(sid.max() + 1, np.ones(sid.max() + 1) / (sid.max() + 1), BOOT)[:, sid]
            w = w / w.sum(1, keepdims=True)
            loss = {}
            for m in ["Always low", "Always high", *models]:
                fixed = m.startswith("Always")
                pred = np.full(len(z), 1.0 if m == "Always low" else -1.0) if fixed else z[m].to_numpy()
                wrong = np.where(pred >= 0, act < -EPS, act > EPS)
                loss[m] = 100 * wrong * np.abs(act)
                ch = pred < 0
                delta = loss[m] - loss["Always low"]
                lo, hi = np.percentile(w @ delta, [2.5, 97.5])
                rows.append(dict(sample=sample, design=design, method=m, series=len(z), studies=sid.max() + 1,
                                 rmse=np.nan if fixed else np.sqrt(z[m + "_mse"].mean()), mean_loss=loss[m].mean(),
                                 diff_low=delta.mean(), lo=lo, hi=hi, accuracy=1 - wrong.mean(),
                                 chose_high=int(ch.sum()), right=int((ch & (act < -EPS)).sum()),
                                 wrong=int((ch & (act > EPS)).sum()),
                                 gain_right=100 * -act[ch & (act < -EPS)].sum() / len(z),
                                 loss_wrong=100 * act[ch & (act > EPS)].sum() / len(z),
                                 high_truly_better=int((act < -EPS).sum())))
    return save(pd.DataFrame(rows), "loss")


def anchor_sign(df):
    """Outcomes at the two extreme rates when the measured interior rate raised or reduced yield."""
    c = pd.read_csv(OUT / "Returns_choices.csv")
    z = c[(c.design == "Interior anchor") & c.Treatment.eq("B")].copy()
    y = (df.CropYield_T / df.CropYield_CK - 1).set_axis(df.row_id)
    for k in ("anchor", "low", "high"):
        z["b_" + k] = y.reindex(z[k + "_id"]).to_numpy()
    better, none = z.observed_gap < -EPS, (z.b_low <= 0) & (z.b_high <= 0)
    rows = []
    for lab, m in [("Yield loss", z.b_anchor < 0), ("No loss", z.b_anchor >= 0), ("All", z.b_anchor.notna())]:
        rows.append(dict(anchor=lab, series=int(m.sum()), higher_better=int((m & better).sum()),
                         neither_gains=int((m & none).sum()), higher_better_neither_gains=int((m & better & none).sum()),
                         **{f"{n} chose high": int((m & (z[n] < 0)).sum()) for n in ["Covariates", "Persistence", "Mundlak BLUP", "TRACE"]},
                         trace_right=int((m & (z.TRACE < 0) & better).sum()),
                         trace_right_neither_gains=int((m & (z.TRACE < 0) & better & none).sum())))
    return save(pd.DataFrame(rows), "anchor_sign")


def weighted_means(df):
    """Weighted mean response (the moment estimator of script 02) by whether another input was added."""
    rows = []
    for e in ("CropYield", "SOC", "N2O"):
        d = df[df[f"y_{e}"].notna()]
        for lab, z in [("All treatment codes", d), ("Biochar only", d[d.Treatment.eq("B")]),
                       ("Other input also added", d[~d.Treatment.eq("B")])]:
            y, v = z[f"y_{e}"].to_numpy(float), z[f"v_{e}"].astype(float)
            v = v.clip(upper=v.quantile(.99)).fillna(v.median()).to_numpy()
            w = 1 / (v + max(np.var(y, ddof=1) - v.mean(), 1e-6))
            mu = (w * y).sum() / w.sum()
            se = np.sqrt(pd.Series(w * (y - mu)).groupby(z.StudyID.to_numpy()).sum().pow(2).sum()) / w.sum()
            rows.append(dict(endpoint=e, subset=lab, rows=len(z), studies=z.StudyID.nunique(),
                             pct=100 * np.expm1(mu), lo=100 * np.expm1(mu - 1.96 * se), hi=100 * np.expm1(mu + 1.96 * se)))
    return save(pd.DataFrame(rows), "means")


def main():
    df = load()
    if "row_id" not in df:
        raise SystemExit("row_id missing")
    pairs = pd.read_csv(OUT / "Allocation_yield_pairs.csv")
    allb = pairs[pairs.Treatment.eq("B")]
    print("matched yield pairs, biochar only:", len(allb), "studies", allb.StudyID.nunique(), "| higher wins per ha",
          int(allb.high_wins_area.sum()), "| lower wins per t", int(allb.low_wins_tonne.sum()))
    q, checks, extra = yield_checks(df, pairs)
    print(checks.round(3).to_string(index=False))
    print(land_and_cost(q).round(3).to_string(index=False))
    print(benchmark(df, q.low_wins_tonne.mean()).round(3).to_string(index=False))
    print(per_tonne_tables(df).round(3).to_string(index=False))
    three_outcomes()
    print(choices(df).round(3).to_string(index=False))
    print(anchor_sign(df).T.to_string())
    print(weighted_means(df).round(2).to_string(index=False))
    save(pd.DataFrame([dict(pairs_all=len(allb), studies_all=allb.StudyID.nunique(),
                            higher_per_ha=int(allb.high_wins_area.sum()), lower_per_t=int(allb.low_wins_tonne.sum()),
                            q25=q.q_break_even.quantile(.25), q75=q.q_break_even.quantile(.75),
                            higher_positive=int((allb.high_wins_area & (allb.bH > 0)).sum()),
                            share_all_higher=allb[allb.high_wins_area].low_wins_tonne.mean(), **extra)]), "summary")


if __name__ == "__main__":
    main()
