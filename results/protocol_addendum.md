# Protocol addendum: experiments added after Presentation 2

Written on 29 November 2026, before any of these runs started.

## What does not change

The pre-declaration of 14 November 2026 and its results stand: the final settings, the 15%
rule and the test numbers reported at Presentation 2. Nothing below re-opens that verdict.
Everything below is exploratory and is labelled as added afterwards in the report.

## Why

The instructor asked for the validation error behind every hyperparameter choice. The study
also listed open limits: one validation split, parameters that were never searched, a window
still improving at the largest value tried, data size changing together with complexity, a
preprocessing check that was not re-tuned, and only three features for XGBoost.

## Experiments

| id | question | data used for choosing | test set |
|----|----------|------------------------|----------|
| reproduce | Do the final settings retrain to the same numbers on this cluster? | none | scored |
| cv | Does 5-fold engine-grouped cross-validation pick the same settings as the single split? | 5 folds | not touched |
| sensitivity | How much does each fixed parameter move validation error? | the same 5 folds | not touched |
| windows | Does error keep falling past the largest window searched? | the same 5 folds, common scoring from cycle 70 | not touched |
| uniform | With one grid on all four subsets, how does the ranking depend on conditions and fault modes? | hold-out split | once per final model |
| matched_size | Does the ranking on FD002 and FD004 survive cutting the fit engines to 80? | settings from "uniform" | once per final model |
| global_scaling | How large is the gap with global scaling when it is re-tuned? | hold-out split | once per final model |
| rich_features | Does a richer feature set close the gap for XGBoost? | hold-out split | once per final model |

## Rules

* In every search the setting with the lowest validation RMSE wins. Test results are never
  used to choose anything.
* In cross-validation each fold trains on four groups of engines. 15% of those engines are
  held back for early stopping, the fifth group is only scored. Preprocessing statistics come
  from the four training groups.
* Test runs use seeds 42, 43 and 44 and report mean and standard deviation. In "matched_size"
  the seed also draws the 80 fit engines.
* The 15% margin against XGBoost is reported for the new runs too, for comparison only.
* Results are reported as they come, including any that weaken the Presentation 2 reading.

## Amendment, 29 November 2026, before any global-scaling test run

In the global-scaling search several XGBoost settings reached the 3000-tree cap while the
validation error was still falling (FD004, window 50, depth 4, rate 0.03: 25.54 at the cap,
24.47 at 6,850 trees). The cap is meant never to bind, so the XGBoost runs of this experiment
are repeated with up to 20,000 trees. Networks and all other experiments are unchanged. The
Presentation 2 plain-scaling check used the same 3000-tree cap and one fixed setting. The
capped runs stay in the run directory and appear in no table.

## Amendment, 29 November 2026: short test histories

Written after the test results above had been seen, and before any fit of this check.
Breaking the FD004 errors down by engine showed that much of XGBoost's disadvantage sits in
the test engines whose history is shorter than the window and is therefore padded with its
first row. No training, early-stopping or validation window is ever padded, so none of the
searches above could detect this. The check is exploratory and changes XGBoost only.

* Truncated validation set: each validation engine of the hold-out split is cut after L
  cycles, for every L from 20 to W-1, padded like a short test engine and scored against its
  capped true RUL at the cut. The range was set knowing the history lengths (not the labels)
  of the short test engines.
* Variants, all with the final XGBoost settings of FD001 and FD004 and seeds 42 to 44:
  unchanged; features computed over the recorded cycles only; padded windows of the fit
  engines (same cuts) added to training; both changes together. Early stopping uses the
  original validation windows in every variant.
* The variant with the lowest mean RMSE on the truncated set is chosen, separately for each
  subset. Only that variant and the unchanged one are scored on test.
* The error of the saved networks on the truncated set is reported for comparison. The
  networks are not changed.
