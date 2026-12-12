"""23_bop_kernel_profile.py -- shrinkage weight profiles of the bounded rate-scaled kernel (BOP).

Refits the BOP kernel exactly as in 21_option_c_analyses.run_t25_t26 (same training folds, same
Mundlak BLUP residuals, same L-BFGS-B starts) and stores, for every endpoint and cross-validation
fold, the five fitted parameters. From these it tabulates lambda(R_t, R_a) on a rate grid for three
anchor rates under the same co-treatment (I = 0), summarised as the median and 10th/90th percentiles
across the 15 folds. Used by Fig. 6a.

Outputs: tables/T25c_bop_kernel_parameters.csv, tables/T25c_bop_kernel_profile.csv
"""
from __future__ import annotations
import importlib.util
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from common import load, RES, TAB  # noqa: E402

_spec = importlib.util.spec_from_file_location("option_c", HERE / "21_option_c_analyses.py")
oc = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(oc)

ANCHOR_RATES = [5.0, 20.0, 40.0]
RATE_GRID = np.round(np.linspace(0.0, 80.0, 161), 3)


def lam(c, tb2, ts2, sig2, ra, rt):
    pa, pt = np.log1p(ra / c), np.log1p(rt / c)
    return np.clip((tb2 + ts2 * pt * pa) / (tb2 + ts2 * pa ** 2 + sig2 + 1e-9), 0.0, 1.5)


def main():
    df = load()
    pars = []
    for e in oc.E6:
        d = df[df[f"y_{e}"].notna()].reset_index(drop=True)
        R = pd.read_csv(RES / f"nested_pairs_{e}.csv").merge(
            pd.read_csv(RES / f"equalised_pairs_{e}.csv"), on=["rep", "fold", "t", "a"], validate="one_to_one")
        R["w"] = 1.0 / R.groupby(["rep", "t"]).y.transform("size")
        R["same_co"] = d.Treatment.values[R.a.values] == d.Treatment.values[R.t.values]
        R["Ra"] = d.BiocharAddition.values[R.a.values]
        R["Rt"] = d.BiocharAddition.values[R.t.values]
        f_map = R.groupby(["rep", "fold", "t"])["mundlak4_zero"].first()
        R["m4_fa"] = R.set_index(["rep", "fold", "a"]).index.map(f_map).values
        R["m4_ft"] = R["mundlak4_zero"].values
        for (rep, fold), _ in R.groupby(["rep", "fold"]):
            tr = R[(R.rep == rep) & (R.fold != fold)]
            th, _fn = oc.fit_bounded_op(tr.ya.values - tr.m4_fa.values, tr.y.values - tr.m4_ft.values,
                                        tr.Ra.values, tr.Rt.values, tr.w.values, tr.same_co.values)
            pars.append(dict(endpoint=e, rep=int(rep), fold=int(fold), c=float(np.exp(th[0])),
                             tau_b2=float(np.exp(th[1])), tau_s2=float(np.exp(th[2])),
                             sigma2=float(np.exp(th[3])), rho=float(1.0 / (1.0 + np.exp(-th[4])))))
    P = pd.DataFrame(pars)
    P.to_csv(TAB / "T25c_bop_kernel_parameters.csv", index=False)

    rows = []
    for e, g in P.groupby("endpoint", sort=False):
        for ra in ANCHOR_RATES:
            L = np.array([lam(r.c, r.tau_b2, r.tau_s2, r.sigma2, ra, RATE_GRID) for r in g.itertuples()])
            for k, rt in enumerate(RATE_GRID):
                rows.append(dict(endpoint=e, anchor_rate=ra, target_rate=float(rt),
                                 lambda_median=float(np.median(L[:, k])),
                                 lambda_q10=float(np.quantile(L[:, k], 0.10)),
                                 lambda_q90=float(np.quantile(L[:, k], 0.90)), n_folds=len(g)))
    T = pd.DataFrame(rows)
    T.to_csv(TAB / "T25c_bop_kernel_profile.csv", index=False)
    s = T[np.isin(T.target_rate, [0.0, 20.0, 80.0])].pivot_table(
        index=["endpoint", "anchor_rate"], columns="target_rate", values="lambda_median").round(2)
    print(s.to_string())


if __name__ == "__main__":
    main()
