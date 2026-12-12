# Amendment v18 (post hoc): a Proposition-2 QC curve, and why the theory over-predicts the naive model's loss

Written and fingerprinted before `run_v18.py` exists. Both parts are post hoc: they were prompted by v17, which showed
that Proposition 2 predicted the real calibration loss of the conventional K1 model more closely (mean |diff| 0.03)
than the open tool's label-free curve (0.08), and that it over-predicted the naive model's loss (10%: 0.66 vs 0.90).
No new data; no model, feature or primary result changes.

## Part A: Proposition-2 curve, validated where the truth is known (simulation)
Curve: for a batch with model-scale within-patient variances Vu (n x d), coefficients beta and between-patient variances
tau2 (the fitted model's), v0 = column means of Vu, v1 = v0/f, and the relative slope gamma(f)/gamma(1) of the
conventional predictor computed exactly as in v17 (latent b on features with lambda0 >= 0.5; kappa2 = pi/8).
Implemented in `caware_ext/analytic.py` as `prop2_depth_curve` (new function; `caware/` untouched).
Evaluation: the 50 simulation replicates of V13-4 (same cache, same seeds, n_train = 96, K1 and naive features,
f = 0.25 and 0.1), against the observed (outcome-based) relative slopes stored there.
Pre-specified rule: the Proposition-2 curve becomes the QC tool's default for the calibration slope if, for K1
features pooled over both fractions, its median |predicted - observed| is no larger than the current curve's
(0.031, V13-4); otherwise the current curve stays the default and the result is reported. The current curve remains
available either way and still supplies the AUROC curve.
Also reported: on the real development cohort, the new curve for the model fitted on all 29 patients (as the tool
would run), next to the v17 observed values.

## Part B: decomposition of the naive gap (real development cohort, outcome-free)
Same LOPO folds, C selection, seeds (rng = 1630 + 100*seed + i, 20 seeds) and fractions (0.5, 0.25, 0.1) as V16-3/V17.
For the conventional naive and K1 models, the held-out patient's linear predictor eta_i(f, seed) and eta_i(1).
Per fraction, over patients:
- theoretical added noise variance of eta: mean_i sum_j beta_j^2 Vu_ij (1/f - 1);
- empirical within-patient variance: mean_i Var_seed eta_i(f);
- drift: mean_i and SD_i of [mean_seed eta_i(f) - eta_i(1)], and the slope c of mean_seed eta_i(f) on eta_i(1)
  (c < 1: the predictor is compressed toward its mean, which offsets noise);
- empirical outcome-free relative slope: Cov(eta(1), eta(f)) / Var(eta(f)) pooled over patients and seeds,
  divided by its value at f = 1 (that is, 1).
Reported against the v17 observed relative slopes. Interpretation, fixed in advance: if the empirical relative slope is
within 0.10 of the observed one at every fraction, the components above explain the gap; the component with the
largest departure from the theory (noise variance ratio empirical/theoretical, or c) is named as the cause.
Same computation for the K1 model as a control. Reported whatever the direction.
