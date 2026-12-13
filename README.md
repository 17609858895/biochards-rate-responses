# When higher biochar rates increase yield per hectare but return less per tonne

A fixed amount of biochar can raise the application rate on one field or extend treatment to more land. This repository contains the data and code for comparing those choices and testing what a local yield measurement adds to the decision.

## Reproduce the fixed-supply results

Use a fresh Python 3.12 environment. From the repository root run the following commands.

    python -m pip install -r requirements-allocation.txt
    python .
    python check_results.py

The first calculation uses NumPy and pandas and writes nine CSV files under tables. The check reports the yield comparisons for all co-treatment codes, joint outcome counts and treatment selection losses. The calculation uses the included study-held-out predictions. Fitting the prediction models is a separate step.

| Files | Contents |
|---|---|
| [Analytical data](data_clean/biochar_clean.csv) | 2,408 treatment–control observations, 355 study groups and 883 experiment identifiers |
| [Source adjustments](data_corrections/record_corrections.csv) | Article overlap, shared outcome measurements and reported means used in data preparation |
| [Study-held-out predictions](results/) | Predictions for yield, soil organic carbon, pH, total nitrogen, nitrous oxide and global warming potential |
| [Joint rate profiles](tables/joint_rates/) | Matched observations and rate rankings for the three outcomes |
| [Numerical results](supplementary_tables/Supplementary_Tables.xlsx) | Additional numerical results across 72 analysis sheets, including study and pair details |
| [Analysis scripts](scripts/) | Data preparation, prediction, sensitivity analyses and allocation tests |

## Reproduce the returns per tonne of biochar

The primary comparison uses returns per tonne from records in which biochar was the only input added to the control (code B). After the commands above, run

    python -m pip install scipy scikit-learn
    python scripts/25_biochar_only_returns.py
    python check_results.py

This writes the Returns CSV files under tables. They hold the 342 primary yield pairs by subset, the response and cost scenarios, the results expected if yield gains were proportional to the rate or absent, the three-outcome choices and the losses from each rule for choosing a rate. The simulation uses 4,000 replicates per setting of the assumptions. In the common-elasticity scenario, the elasticity was calibrated to approximate the observed overall share favouring the lower rate.

[Yield subgroups](supplementary_tables/Returns_yield_checks.csv) and [simulation results](supplementary_tables/Returns_benchmark.csv) contain the mean-gain groups in Fig. 4c and Tables S18 and S41. Grouping by the mean of the two gains gives lower-rate shares of 63.3%, 66.4% and 65.3%. Grouping by the lower-rate gain uses the same quantity to classify a pair and decide its ranking. A common decline in return per tonne across all settings reproduces much of the gradient under that grouping.

[Choice results](supplementary_tables/Returns_loss.csv) distinguish switches to the higher candidate from all decisions. In the 39 matched series, TRACE made four incorrect switches following a measurement at the highest rate and one following a measurement at the lowest. Both designs also missed ten beneficial switches. The [three-outcome data](supplementary_tables/Returns_three_outcomes.csv) distinguish a change from high to low in 13 groups from a final lower-rate majority in 15 of 17 groups.

## Plot the six panels of Figure 4

After both calculations, install Matplotlib and run the plotting script. It writes a PDF and PNG under figures. Panel b highlights both the proportion of pairs and the mean harvest difference at a relative response of 60%. Panel e expresses losses relative to the better candidate in each series.

    python -m pip install matplotlib
    python scripts/plot_figure_4.py

## How often and by how much does spreading help?

With the same supply, the higher rate H covers one hectare and the lower rate L covers H/L hectares. Additional hectares at L gain a fraction q of the gain on the first hectare. Cost c per additional hectare is expressed as a fraction of the control harvest value on that first hectare. The following quantity compares spreading with concentrating the supply.

    difference_pp = 100 * ((L/H) * (bL - bH) + (1 - L/H) * (q * bL - c))

The reference is control yield on the first hectare multiplied by H/L. With c = 0 the difference is in percentage points of reference output. With costs it is in percentage points of the corresponding harvest value. Each difference uses the control output for its own matched pair. Averaging gives each pair equal weight. The first field supplies observed yields. Responses on the extra land and operating costs are scenarios.

* [Returns_land.csv](supplementary_tables/Returns_land.csv) gives the share of all 342 pairs favouring spreading and the mean signed difference over 101 values of q at zero cost. Ties stay in the denominator. On the 1% grid the pointwise 95% study-bootstrap interval for the mean difference lies below zero through q = 0.54 and above zero from q = 0.87. Positive differences favour spreading. The mean_win_pp and mean_loss_pp columns are signed means conditional on a win or loss.
* [Returns_cost.csv](supplementary_tables/Returns_cost.csv) adds operating costs for selected values of q (Table S21). At q = 0.60 and zero cost, 175 pairs favour spreading, but the other 167 lose more on average. The overall mean difference is −0.94 percentage points with a 95% interval spanning zero.
* [Returns_balance.csv](supplementary_tables/Returns_balance.csv) gives median_q (the median of the pairwise break-even responses), mean_zero_q (the response where the pair-weighted mean difference is zero), their paired difference gap_q and the alternative root with studies weighted equally. The response fractions can exceed one. All intervals use the same 10,000 whole-study draws and are pointwise. The estimated gap at zero cost is uncertain.

## Interpreting the results

The yield comparisons in Allocation_yield_pairs.csv use a common reported control mean, crop and experimental setting. The lower and higher rates are L and H. The columns bL and bH are the yield increments at each rate divided by control yield. The column subset_414 marks pairs in which both increments are positive and the increment at H is larger, for all co-treatment codes. The article's primary comparison is the part of this subset with code B. The original observations determine these increments. The response q and incremental operating cost c on additional hectares are scenario inputs.

Allocation_land.csv and Allocation_cost.csv give the shares favouring wider coverage. Study resampling keeps all comparisons from a sampled study together. Allocation_three_outcomes.csv compares the lowest and highest rates by majority vote. A common optimum considers all observed rates and allows ties.

In the prediction data, a and t are zero-based indices within each endpoint's observed rows in the original order. Each ordered pair occurs in three validation repetitions. The nested predictions supply the observed responses, persistence and TRACE. The equalised predictions supply the Mundlak ensemble before and after calibration. The script checks study membership, fold assignment and the alignment of both files.

Allocation_choices.csv gives the predicted return differences over the area reachable at L. Positive differences favour L. Allocation_loss.csv gives mean loss as a percentage of reference output and differences in percentage points. Allocation_spacing_targets.csv gives the relative target position and squared errors from the two anchors. The paired comparisons use the same interior alternatives.

## Data sources and model fitting

The source is [BiocharDS version 1.0](https://doi.org/10.6084/m9.figshare.c.6622375.v1) by [Li et al.](https://doi.org/10.1038/s41597-023-02867-9). The [original spreadsheet](https://doi.org/10.6084/m9.figshare.24781737.v1) is available under [CC0](https://creativecommons.org/publicdomain/zero/1.0/). It contains 2,438 records from 367 publication entries. To rebuild the analytical file, save the spreadsheet as data_raw/BiocharDS_V1.0.xlsx and run the following commands in the allocation environment.

    python -m pip install openpyxl==3.1.5
    python scripts/01_build_dataset.py
    python scripts/joint_rate_profiles.py --check-rankings tables/joint_rates/Joint_dose_rankings.csv

The cleaned file preserves the original row identifiers. The control group labels in CtrlID are descriptive. The matching procedures use the control means and conditions specified in the article.

For model fitting, install requirements.txt in a separate environment. Run scripts/10_nested_tuning.py for the study-grouped contrasts and scripts/17_equalised_baselines.py for the comparators with the same tuning budget. Refitting replaces the prediction CSVs, so use a separate checkout to compare new predictions with the supplied ones. The covariate-only tuning grid is in tables/Covariate_tuning_grid.csv.

With all six pairs of prediction files available, scripts/21_option_c_analyses.py computes the rate curves, crop interactions and calibration comparisons. The additional sensitivity calculations are in scripts/22_reviewer_rigor_analyses.py and scripts/23_bop_kernel_profile.py. The bounded kernel comparisons are exploratory because the residuals used for fitting can draw on the evaluation fold. The allocation test in scripts/24_allocation_decisions.py uses TRACE and the specified reference methods.
