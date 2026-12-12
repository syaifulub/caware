# Amendment v12 (post hoc): uncertainty of calibration, model stability, leakage check and P1 effect size

Status: written and fingerprinted before any analysis below was run. Motivation: reviewers of ML and statistics
will ask (i) how uncertain the calibration statements are ("K1+K2 calibrated best"), (ii) how stable the fitted
models are at n = 29, (iii) whether the pipeline leaks outcome information, and (iv) what effect size underlies the
non-significant confirmatory test P1. No new hypothesis is tested and no model, feature, hyperparameter or primary
result changes. Every result is reported whatever its direction; if an interval contradicts a claim in the text,
the text is weakened.

V12-1 Calibration uncertainty (stored predictions only; no refit).
  Development: nested LOPO out-of-fold predictions (results_real/full/oof_predictions.csv) of naive_plain(V3E-like)
  and k1_k2(proposed). External: GSE267097 predictions of the no-TCR sub-model (results_real/amend_v9/
  v9_external_predictions.csv; "naive plain" and "k1 k2").
  Metrics: calibration slope (unpenalized logistic regression of y on logit p), calibration-in-the-large (intercept
  with logit p as offset), Brier score. 95% percentile intervals from 2,000 stratified bootstrap resamples of
  patients (seed 21); paired differences K1+K2 minus naive for slope, |slope - 1| and Brier, with intervals from the
  same resamples. Resamples in which a slope cannot be estimated (perfect separation) are counted and dropped.
V12-2 Prediction stability (Riley & Collins, Biometrical Journal 2023), development cohort.
  200 bootstrap samples of the 29 patients (stratified by outcome, seed 22). In each, the full pipeline (fold C*,
  scaling, tau^2, inner threefold C selection, B = 64 bootstrap variances, as run_real_data.cv_predict) is refitted
  for naive_plain and k1_k2 and predicts all 29 original patients. Reported: per-patient mean absolute difference
  between bootstrap-model and original-model predictions (original model = fitted on all 29), its mean over patients
  (MAPE), and the median width of the per-patient 2.5-97.5% range of bootstrap predictions. Descriptive.
V12-3 Leakage check (stored permutation null; results_real/full/permutation_null.csv): mean and 2.5-97.5% range of
  the 199 label-permuted nested-LOPO AUROCs of K1+K2. A centre near 0.5 indicates no leakage through the pipeline.
V12-4 P1 effect size. Development (seed 120, as pre-specified) and GSE273170 replication (as V10-1): per-patient
  paired difference d = |change plug-in| - |change K1| (SD units, 25% TCR retention); Hodges-Lehmann estimate (median
  of Walsh averages) with a 95% interval from 5,000 bootstrap resamples of patients (seed 23). The p values are not
  recomputed and P1 stays not significant in the development cohort.
