"""Check the fixed-supply and treatment-choice calculations after running python ."""
from pathlib import Path

import pandas as pd


def main():
    root = Path(__file__).resolve().parent
    def result(name):
        return pd.read_csv(root / "tables" / ("Allocation_" + name + ".csv"))

    for name in ["checks", "choices", "cost", "land", "loss", "spacing", "spacing_targets",
                 "three_outcomes", "yield_pairs"]:
        assert len(result(name)), name
    data = pd.read_csv(root / "data_clean" / "biochar_clean.csv", low_memory=False)
    assert (len(data), data.StudyID.nunique(), data.ExpKey.nunique()) == (2408, 355, 883)
    pairs = result("yield_pairs")
    positive = pairs[pairs.subset_414]
    assert (len(pairs), len(positive), positive.StudyID.nunique()) == (844, 414, 84)
    assert positive.low_wins_tonne.sum() == 284
    assert (positive["choice_q0.5"] == "low").sum() == 208
    assert (positive["choice_q1"] == "tie").sum() == 2
    groups = result("three_outcomes")
    assert len(groups) == 27
    assert groups.area_joint_best_including_ties.sum() == 9
    assert groups.tonne_joint_best_including_ties.sum() == 5
    loss = result("loss")
    loss = loss[loss.design == "Interior anchor"].set_index("method")
    assert loss.loc["TRACE", "n"] == 145 and loss.loc["TRACE", "studies"] == 59
    assert round(loss.loc["TRACE", "rmse"], 3) == 0.135
    assert round(loss.loc["Covariates", "rmse"], 3) == 0.200
    assert round(loss.loc["TRACE", "mean_loss"], 2) == 1.97
    assert round(loss.loc["Always low", "mean_loss"], 2) == 1.98
    print("Lower rate preferred in 284 of 414 pairs at equal response and 208 at half response.")
    print("Common optimum in 9 of 27 groups per hectare and 5 per tonne.")
    print("Mean loss of 1.97% for TRACE and 1.98% for the lower-rate rule.")


if __name__ == "__main__":
    main()
