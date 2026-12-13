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
    # Group pairs by the average of the two yield gains so that both rates carry equal weight.
    middle = (q.bL + q.bH) / 2
    for lab, lo, hi in GAIN:
        rows.append(("Mean gain (%)", lab, q[(middle > lo) & (middle <= hi)]))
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
    """Compare spreading with concentrating the same supply, using common study resamples.

    bL and bH are yield gains relative to the control. A hectare at H covers k=H/L
    hectares at L. Express the difference over that entire area, in percentage
    points of reference output (or its value when an operating cost is charged).
    """
    k = (q.high / q.low).to_numpy(float)
    bL, bH = q.bL.to_numpy(float), q.bH.to_numpy(float)
    if not (np.all(k > 1) and np.all(bH > bL) and np.all(bL > 0)):
        raise ValueError("Expected two positive gains with a larger gain at H.")
    studies, ids = np.unique(q.StudyID, return_inverse=True)
    sizes = np.bincount(ids)
    draws = np.random.default_rng(SEED).integers(0, len(studies), (BOOT, len(studies)))
    # Multiplicities retain all pairs of each selected study, including repeats.
    counts = np.zeros((BOOT, len(studies)), dtype=np.int32)
    np.add.at(counts, (np.arange(BOOT)[:, None], draws), 1)
    nboot = (counts * sizes).sum(axis=1)
    def total(v):
        return np.bincount(ids, weights=v)
    def resample(t):
        return (counts * t).sum(axis=1)
    def bounds(x):
        return np.percentile(x, [2.5, 97.5])
    def conditional(x, mask):
        return x[mask].mean() if mask.any() else np.nan

    # Delta_i(q,c) = slope_i*q - penalty_i(c), in percentage points.
    slope = 100 * (1 - 1 / k) * bL
    sw = total(slope)
    slope_boot = resample(sw)
    def penalty(cost):
        return 100 * ((bH - bL) / k + (1 - 1 / k) * cost)
    def scenario(r, cost):
        delta = slope * r - penalty(cost)
        # Reuse the original yield-per-tonne tie tolerance on the original scale.
        scaled = (bL + (k - 1) * (r * bL - cost) - bH) / q.high.to_numpy(float)
        win, loss = scaled > EPS, scaled < -EPS
        frac = resample(total(win)) / nboot
        study_sums = total(delta)
        avg = resample(study_sums) / nboot
        avg_eq = resample(study_sums / sizes) / len(studies)
        return [int(win.sum()), int(loss.sum()), int((~(win | loss)).sum()),
                win.mean(), *bounds(frac), delta.mean(), *bounds(avg),
                conditional(delta, win), conditional(delta, loss),
                (study_sums / sizes).mean(), *bounds(avg_eq)]

    values = ["mean_pp", "mean_lo", "mean_hi", "mean_win_pp", "mean_loss_pp",
              "equal_study_pp", "equal_study_lo", "equal_study_hi"]
    land = [[i / 100, len(q), *scenario(i / 100, 0.)] for i in range(101)]
    save(pd.DataFrame(land, columns=["q", "pairs", "lower", "higher", "tie", "share", "lo", "hi", *values]), "land")
    costs = (0., .01, .025, .05)
    rows = [[r, c, len(q), *scenario(r, c)] for r in (.25, .5, .6, .75, 1.) for c in costs]
    # The median gives each pair one vote. The zero of the mean is the ratio of
    # the summed penalties and slopes, not the mean of the individual roots.
    roots = []
    for c in costs:
        p = penalty(c)
        individual = p / slope
        if c == 0:
            np.testing.assert_allclose(individual, q.q_break_even.to_numpy(float), rtol=1e-7, atol=1e-8)
        order = np.argsort(individual)
        ordered = individual[order]
        cumulative = np.cumsum(counts[:, ids[order]], axis=1, dtype=np.int32)
        # Average the two middle values when a bootstrap sample has even size.
        left = (cumulative <= ((nboot - 1) // 2)[:, None]).sum(1)
        right = (cumulative <= (nboot // 2)[:, None]).sum(1)
        median_boot = (ordered[left] + ordered[right]) / 2
        t = total(p)
        mean_boot = resample(t) / slope_boot
        eq_boot = resample(t / sizes) / resample(sw / sizes)
        median = np.median(individual)
        root = p.sum() / slope.sum()
        roots.append([c, len(q), len(studies), median, *bounds(median_boot),
                      root, *bounds(mean_boot), root - median, *bounds(mean_boot - median_boot),
                      (t / sizes).sum() / (sw / sizes).sum(), *bounds(eq_boot)])
    save(pd.DataFrame(roots, columns=["cost_fraction", "pairs", "studies",
         "median_q", "median_lo", "median_hi", "mean_zero_q", "mean_zero_lo", "mean_zero_hi",
         "gap_q", "gap_lo", "gap_hi", "equal_study_zero_q", "equal_study_zero_lo",
         "equal_study_zero_hi"]), "balance")
    return save(pd.DataFrame(rows, columns=["response_fraction", "cost_fraction", "pairs", "low", "high",
                "tie", "low_share", "share_lo", "share_hi", *values]), "cost")


def benchmark(df, observed, reps=4000):
    """Share favouring the lower rate if true gains were proportional to the rate, given reported errors.

    One control draw and one draw per rate in each matched setting, followed by the selection rule and the
    pairing used for the observed data. A last case gives every setting the same elasticity of the gain per
    tonne, calibrated to approximate the observed share.
    """
    s = df[(df.CropYield_T > 0) & (df.CropYield_CK > 0) & (df.BiocharAddition > 0) & df.Treatment.eq("B")].copy()
    s["base"] = s.CropYield_CK.round(8)
    for k in ("T", "CK"):
        s["se_" + k] = s[f"CropYield_{k}_SD"] / np.sqrt(s[f"CropYield_{k}_N"]) / s.CropYield_CK
    rate, gain, slope, se, se_c, group, a, b, st = [], [], [], [], [], [], [], [], []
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
        rate += list(r); gain += list(y); slope += [(r @ y) / (r @ r)] * len(r); se += list(m.se_T); se_c.append(m.se_CK.iloc[0])
        group += [g_id] * len(r); n += len(r); g_id += 1
    rate, gain, slope, se, se_c, group, a, b, st = map(np.asarray, (rate, gain, slope, se, se_c, group, a, b, st))
    codes, double = np.unique(st, return_inverse=True)[1], np.isclose(rate[b], 2 * rate[a])

    def simulate(true, scale, reps):
        rng, res = np.random.default_rng(SEED), []
        for _ in range(reps):
            c = 1 + scale * se_c[group] * rng.standard_normal(g_id)[group]
            y = (1 + true + scale * se * rng.standard_normal(n)) / c - 1
            keep = (y[a] > 0) & (y[b] > y[a] + EPS)
            win = y[a] / rate[a] > y[b] / rate[b] + EPS
            cnt = np.bincount(codes[keep], minlength=codes.max() + 1)
            num = np.bincount(codes[keep], win[keep], minlength=codes.max() + 1)
            middle = (y[a] + y[b]) / 2
            part = [win[keep & (v > lo) & (v <= hi)].mean() for v in (y[a], middle) for _, lo, hi in GAIN]
            wide = y[b] > y[a] + EPS  # every pair in which the higher rate gave the larger yield
            ok = y > 1e-3
            size = np.maximum(np.bincount(group[ok], minlength=g_id), 1)
            u, v = np.log(y[ok] / rate[ok]), np.log(rate[ok])
            u = u - (np.bincount(group[ok], u, minlength=g_id) / size)[group[ok]]
            v = v - (np.bincount(group[ok], v, minlength=g_id) / size)[group[ok]]
            res.append([win[keep].mean(), (num[cnt > 0] / cnt[cnt > 0]).mean(), keep.sum(),
                        win[keep & double].mean(), *part, win[wide].mean(), 100 * (2 ** ((u @ v) / (v @ v)) - 1)])
        return np.array(res)

    def power(beta):
        """Gains proportional to rate^(1 + beta), fitted through the observed gains of each setting."""
        z = rate ** (1 + beta)
        return (np.bincount(group, gain * z) / np.bincount(group, z * z))[group] * z

    low, high = -1., 0.
    for _ in range(12):  # the expected share falls as beta rises towards zero
        beta = (low + high) / 2
        if simulate(power(beta), 1, 500)[:, 0].mean() > observed:
            low = beta
        else:
            high = beta
    cases = [(case, true, scale, np.nan) for scale in (1, 2) for case, true in
             [("Gain proportional to rate", slope * rate), ("No yield response", 0 * rate)]]
    cases.append(("Same elasticity in every setting", power(beta), 1, beta))
    rows = []
    for case, true, scale, elasticity in cases:
        res = simulate(true, scale, reps)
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
                         **{f"gain {g[0]} hi": np.nanpercentile(res[:, 4 + i], 97.5) for i, g in enumerate(GAIN)},
                         **{f"mean gain {g[0]}": np.nanmean(res[:, 7 + i]) for i, g in enumerate(GAIN)},
                         elasticity=elasticity))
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
