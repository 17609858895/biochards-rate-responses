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
    print("All codes: lower rate preferred in 284 of 414 pairs at equal response and 208 at half response.")
    print("Common optimum in 9 of 27 groups per hectare and 5 per tonne.")
    print("Mean loss of 1.97% for TRACE and 1.98% for the lower-rate rule.")
    if not (root / "tables" / "Returns_yield_checks.csv").exists():
        print("Run scripts/25_biochar_only_returns.py for the comparisons with biochar as the only added input.")
        return
    primary = pd.read_csv(root / "tables" / "Returns_yield_checks.csv").iloc[0]
    assert (primary.pairs, primary.studies, primary.lower) == (342, 74, 224)
    expected = pd.read_csv(root / "tables" / "Returns_benchmark.csv").iloc[0]
    assert round(expected.share, 3) == 0.524
    chosen = pd.read_csv(root / "tables" / "Returns_loss.csv")
    chosen = chosen[(chosen["sample"] == "Biochar only") & (chosen.design == "Interior anchor")].set_index("method")
    assert (chosen.loc["TRACE", "series"], chosen.loc["TRACE", "chose_high"]) == (124, 10)
    print("Biochar only: lower rate preferred in 224 of 342 pairs (65.5%), 52.4% expected under proportional gains.")
    print("Biochar only: TRACE changed the choice in 10 of 124 series.")

    for name in ["Returns_land.csv", "Returns_cost.csv", "Returns_balance.csv"]:
        pd.testing.assert_frame_equal(pd.read_csv(root / "tables" / name),
                                      pd.read_csv(root / "supplementary_tables" / name),
                                      check_dtype=False, atol=1e-7, rtol=1e-7)
    land = pd.read_csv(root / "tables" / "Returns_land.csv").set_index("q")
    costs = pd.read_csv(root / "tables" / "Returns_cost.csv")
    roots = pd.read_csv(root / "tables" / "Returns_balance.csv").set_index("cost_fraction")
    pairs = result("yield_pairs")
    pairs = pairs[(pairs.Treatment == "B") & (pairs.bL > 0) & (pairs.bH > pairs.bL + 1e-9)]
    assert len(pairs) == 342 and pairs.StudyID.nunique() == 74
    # Recalculate returns directly as a difference over the whole reachable area.
    ratio = pairs.low / pairs.high
    def gain(response, c):
        return 100 * (ratio * (pairs.bL - pairs.bH) + (1 - ratio) * (response * pairs.bL - c))
    for r, line in land.iterrows():
        d = gain(r, 0)
        assert abs(d.mean() - line.mean_pp) < 1e-7
        assert abs(d.groupby(pairs.StudyID).mean().mean() - line.equal_study_pp) < 1e-7
        assert line.lower + line.higher + line.tie == len(pairs)
    for row in costs.itertuples():
        d = gain(row.response_fraction, row.cost_fraction)
        assert abs(d.mean() - row.mean_pp) < 1e-7
        assert row.low + row.high + row.tie == len(pairs)
        assert abs(row.low * row.mean_win_pp + row.high * row.mean_loss_pp - row.pairs * row.mean_pp) < 1e-4
    for c, line in roots.iterrows():
        assert abs(gain(line.mean_zero_q, c).mean()) < 1e-7
        assert abs(gain(line.equal_study_zero_q, c).groupby(pairs.StudyID).mean().mean()) < 1e-7
    assert land.loc[.6, "lower"] == 175 and land.loc[.6, "higher"] == 167
    assert [round(land.loc[.6, x], 2) for x in ["mean_pp", "mean_lo", "mean_hi"]] == [-.94, -2.69, .58]
    assert [round(land.loc[1, x], 2) for x in ["mean_pp", "mean_lo", "mean_hi"]] == [3.44, 1.25, 5.58]
    assert [round(100 * roots.loc[0, x], 1) for x in ["median_q", "mean_zero_q"]] == [58.6, 68.6]
    assert roots.loc[0, "gap_lo"] < 0 < roots.loc[0, "gap_hi"]
    print("At 60% response, spreading wins 175 of 342 comparisons and the mean difference is -0.94 pp.")
    print("At equal response, the mean yield advantage of spreading is 3.44 pp of reference output.")


if __name__ == "__main__":
    main()
