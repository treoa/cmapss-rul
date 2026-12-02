# Extra experiments

These were run after the presentation, to answer the question about how each setting was chosen and
to test the limits of the study: one validation split, parameters that were never searched, a
window that was still improving at the largest value tried, data size changing together with
complexity, a scaling check that was not tuned again, and only three features for XGBoost. The
numbers reported at the presentation (final settings, 15% rule, test results) do not change, and
the report says that everything here was added afterwards.

## Experiments

- reproduce: retrain the final settings and score the test set again on the cluster.
- cv: 5-fold cross-validation grouped by engine, to see whether it picks the same settings as the
  single split. The test set is not used.
- sensitivity: change each fixed parameter on its own, on the same folds. The test set is not used.
- windows: windows longer than the largest one searched, on the same folds, all scored from cycle
  70. The test set is not used.
- uniform: one grid on all four subsets with a hold-out split. Each final model is scored once on
  the test set.
- matched_size: the uniform settings with 80 fit engines on FD002 and FD004, scored once on test.
- global_scaling: global instead of per-condition scaling, tuned again with a hold-out split.
- rich_features: eight features per sensor for XGBoost instead of three.

## Rules

- In every search the setting with the lowest validation RMSE wins. Test results are never used to
  choose anything.
- In cross-validation each fold trains on four groups of engines, and 15% of those engines are held
  back for early stopping. The fifth group is only scored. Scaling statistics come from the four
  training groups.
- Test runs use seeds 42, 43 and 44 and report the mean and standard deviation. In matched_size the
  seed also draws the 80 fit engines.
- The 15% margin against XGBoost is also reported for the new runs.

## Tree limit

In the global-scaling search several XGBoost settings reached the 3000-tree limit while the
validation error was still falling (FD004, window 50, depth 4, rate 0.03: 25.54 at the limit, 24.47
at 6,850 trees). The XGBoost runs of that experiment were therefore repeated with up to 20,000
trees, before any test run. Networks and the other experiments are unchanged. The capped runs stay
in the run folder and appear in no table.

## Short test histories

Breaking the FD004 errors down by engine showed that much of XGBoost's disadvantage sits in test
engines whose history is shorter than the window and is therefore padded with its first row. No
training, early-stopping or validation window is ever padded, so none of the searches could notice
this. The check was added after we had seen the test errors, and the rules below were written down
before it was run. It changes XGBoost only.

- Truncated validation set: each validation engine of the hold-out split is cut after L cycles,
  for every L from 20 to W-1, padded like a short test engine and scored against its capped true
  RUL at the cut. The range was set knowing the history lengths (not the labels) of the short test
  engines.
- Variants, all with the final XGBoost settings of FD001 and FD004 and seeds 42 to 44: unchanged;
  features computed over the recorded cycles only; padded windows of the fit engines (same cuts)
  added to training; both changes together. Early stopping uses the original validation windows in
  every variant.
- The variant with the lowest mean RMSE on the truncated set is chosen, separately for each subset.
  Only that variant and the unchanged one are scored on test.
- The error of the saved networks on the truncated set is reported for comparison. The networks are
  not changed.
