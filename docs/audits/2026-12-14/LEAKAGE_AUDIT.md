# Leakage audit (peer review, December 2026)

The reviewer asked to "double check other variables/features for signs of
leakage". Read-only audit of the publication pipeline (commit `ceaf9e5`,
store `runs_publication_20260929`), 2026-12-14. Decision D4: audit and report
only; the one fix in the rerun is the activity tier (branch `weekly-tiers`).

Verdicts: **fixed** (changed in the rerun), **none** (no information from
held-out outcomes reaches a model), **disclose** (an assumption or a small
look-ahead that stays, named in the text or reply), **decide** (a real
look-ahead Jan may want to fix before the rerun).

| # | Item | Where | Finding | Verdict |
|---|------|-------|---------|---------|
| 1 | Activity tiers: static covariate, Activity grouping, selector | `data/panel.py` step 4, `regions_activity_cat.json` | Cut on the full 847 days | **fixed**: recomputed at every refit (`+tiers.mode=weekly`) |
| 2 | Tier-0 exclusion of 5 oblasts | `data/panel.py` step 4 | Based on the full window. In the training period the 5 excluded oblasts have 0, 0, 0, 1 and 1 strike days; Rivne, which is modelled, has 2 | **disclose**: the exclusion is a full-window choice; it removes near-zero series and is not tuned on test outcomes |
| 3 | ACLED low-prevalence filter (`acled_other_*`, ratio 0.1) | `data/panel.py` step 5 | Computed on the full window, but on the training data alone it drops the same 20 of 26 columns | **none** (no effect) |
| 4 | Monthly China export totals (`fin_ch_export_*`, 9 series) | master parquet | Each month's total is assigned from day 1 of that month, but such totals are published only in the following month: every day sees its month's total roughly 2-7 weeks early. Selected into the top 100 once per count selection (Belarus; Uzbekistan) and once in a hurdle head (Kyrgyzstan); not in diff | **decide**: small (1 of 100 features, monthly resolution); fix = shift each value to its release date (e.g. one month), cheap, but it changes the panel and the selections |
| 5 | Weather as known future covariates | `data/covariates.py` | Observed weather is used for the forecast days, i.e. a perfect 7-day weather forecast | **disclose** as an assumption (already the design; see the futwin sensitivity, `docs/audits/2026-09-30`) |
| 6 | Neural covariate scaling (flag F1) | `models/adapters.py::_maybe_scale_covs` | Min-max scaler fit on full-length covariates, test included; RNN family only | **disclose** (scale only, no target information); minor |
| 7 | Static encoders (flag Q4) | `data/series.py` | Fit on full-length series: ordinal region code and the tier's min-max code | **none**: label encodings carry no outcome information; under weekly tiers the code is a fixed tier→value map |
| 8 | Feature selection | `data/feature_selection.py`, `data_stage` | Fit on the training split only | **none** (now also with the tiers at the end of training) |
| 9 | Hyperparameter tuning | `tune_stage` (`TUNING_STAGE = "cv"`) | Validation folds only; the CV view ends before the test period | **none** |
| 10 | Hurdle calibrators | `composite_stage._calibrate` | Fit on CV (validation) predictions, applied to the test predictions | **none** |
| 11 | Naive scales for skill scores | `StageConfig.naive_scales` | Training (hurdle test: train + validation) data; evaluation only | **none** |
| 12 | Window features | `SeriesConfig.window` | Trailing rolling/EWM windows on past covariates, then lagged by at least one day | **none** |
| 13 | Release lags of event data (ACLED, GDELT) | master parquet | Day *t* uses events dated up to *t-1*; real releases can lag (ACLED is weekly) | **disclose** as an operational caveat (not leakage of the target) |

## Notes

- Item 4 is the only look-ahead found besides the tiers. Its effect is
  likely small, but it is a genuine look-ahead. Because the rerun has not
  started, fixing it now costs nothing extra; after the rerun it would need
  another one.
- Item 2: the clustering rule itself has no Tier 0 (k = 3 over the modelled
  oblasts), so the exclusion is the only remaining full-window choice in the
  sample definition.

## Suggested reviewer-reply sentences (fill after the decision on item 4)

> We also checked every other preprocessing step for look-ahead. Feature
> selection, hyperparameter tuning and the hurdle calibration use training or
> validation data only, the window features are trailing and lagged, and the
> filter that removes rare ACLED event types selects the same columns when it
> is computed on the training data alone. The exclusion of five near-zero
> oblasts is based on the full sample (they record at most one strike day in
> the training period) and is stated as such. Observed weather is used for the
> forecast days, i.e. we assume a perfect seven-day weather forecast.
> [Item 4: "Monthly Chinese export totals are now aligned to their release
> date." or "Monthly Chinese export totals are aligned to the month they
> describe, which anticipates their release by a few weeks; one of the 100
> selected features is affected."]
