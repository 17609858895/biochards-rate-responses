"""Reconstruct the tested-rate comparisons in Fig. 3 from BiocharDS response records."""
from pathlib import Path
import argparse

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
ENDPOINTS = ["CropYield", "SOC", "N2O"]
CONTROLS = [f"{e}_CK" for e in ENDPOINTS]
MATCH = ["StudyID", "ExpID", *CONTROLS, "Treatment", "Type_biochar",
         "PyrolysisTemperature_biochar", "CropType", "TrialDuration", "SoilDepth"]
TOL = 1e-10


def rate_profiles(records=None):
    records = (pd.read_csv(ROOT / "data_clean/biochar_clean.csv", low_memory=False) if records is None
               else records.copy())
    response = [f"lnRR_{e}" for e in ENDPOINTS]
    for e, col in zip(ENDPOINTS, response):
        treated, control = records[f"{e}_T"], records[f"{e}_CK"]
        records[col] = np.log(treated.where(treated > 0) / control.where(control > 0))
    records = records.loc[records.BiocharAddition > 0].dropna(subset=MATCH + response).copy()
    records[CONTROLS] = records[CONTROLS].round(8)
    rates = records.groupby(MATCH + ["BiocharAddition"])[response].median().reset_index()
    rates["n_rates"] = rates.groupby(MATCH)["BiocharAddition"].transform("size")
    rates = rates.loc[rates.n_rates >= 2].copy()
    winners = []
    for e, col in zip(ENDPOINTS, response):
        best = rates.groupby(MATCH)[col].transform("min" if e == "N2O" else "max")
        flag = f"best_{e}"
        rates[flag] = (rates[col] - best).abs() <= TOL
        winners.append(flag)
    rates["joint_best"] = rates[winners].all(axis=1)
    rates["rate_order"] = rates.groupby(MATCH)["BiocharAddition"].rank().astype(int)
    return rates


def paired_changes(rates):
    two = rates.loc[rates.n_rates == 2].set_index(MATCH)
    values = [f"lnRR_{e}" for e in ENDPOINTS]
    delta = two.loc[two.rate_order == 2, values] - two.loc[two.rate_order == 1, values]
    delta.columns = ENDPOINTS
    delta["N2O"] *= -1
    return delta


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "tables/joint_rates/Joint_rate_profiles.csv")
    parser.add_argument("--check-rankings", type=Path, help="Cross-check each group against the archived best-rate flags.")
    args = parser.parse_args()
    rates = rate_profiles()
    actual = rates.groupby(MATCH).joint_best.any().sort_index()
    if args.check_rankings:
        expected = pd.read_csv(args.check_rankings).set_index(MATCH)
        pd.testing.assert_series_equal(actual, expected.has_joint_best.astype(bool).sort_index(),
                                       check_names=False)
    args.output.parent.mkdir(exist_ok=True, parents=True)
    rates.to_csv(args.output, index=False)
    delta = paired_changes(rates)
    print("Groups", len(actual), "joint best", actual.sum(), "strict three-way improvements",
          (delta > TOL).all(axis=1).sum(), "two-rate groups", len(delta))
