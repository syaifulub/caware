# Amendment v19: correlated sampling errors (Part A) and penalty-selection sensitivity (Part B)

Written and fingerprinted before `run_v19.py` exists. Both parts are post hoc robustness checks, prompted by a
methods review: Proposition 2 and the v17 test assume independent within-patient errors across features, and v18 found
that the model fitted on all 29 patients chose C = 50 whereas 25 of 29 LOPO models chose C = 5. No new data; no model,
feature or primary result changes.

## Part A: are within-patient errors correlated across features, and does it matter for Proposition 2?
Development cohort, K1 features, conventional fit (k1/plain), same LOPO folds and C selection as V17.
Error covariance: each patient i subsampled to f = 0.25 with 20 seeds (rng = 1630 + 100*seed + i, as V16-3/V17);
raw feature vectors computed with closed-form variances; in each fold, vectors transformed with that fold's
preprocessing; full-depth within-patient error covariance V_i = Cov_seed(U_i(f)) * f / (1 - f) (finite-population
correction of the classical model, as in S43). Vbar = mean of V_i over the fold's training patients.
Reported per fold (median over folds):
- correlation factor r_V = beta' Vbar beta / beta' diag(Vbar) beta (1 = errors effectively independent for the predictor);
- median absolute off-diagonal error correlation;
- Proposition 2 with full covariance. For correlated features the multivariate result keeps the same form,
  gamma(f) = (s0/s1) * beta'(Sigma_x + V0) beta / beta'(Sigma_x + V1) beta, with beta'(Sigma_x + V0) beta = Var of the
  fitted linear predictor over training patients and beta'(V1 - V0) beta = (1/f - 1) beta' Vbar beta. The s0/s1 factor
  is taken from the diagonal computation of V17 (unchanged). Prediction = gamma(f)/gamma(1) at f = 0.5, 0.25, 0.1.
Compared with the V17 diagonal prediction and the V17 observed values.
Pre-specified reading: the independence assumption is adequate for Proposition 2 if |full - diagonal| <= 0.05 at
every fraction; otherwise the full-covariance prediction replaces the diagonal one in the text, whichever is closer
to the observed values, and both are reported.
Robustness (reported, not decisive): V_i estimated at f = 0.5 and 0.1 instead of 0.25.

## Part B: sensitivity to the choice of penalty
Penalties: inner-CV selection (reference, as frozen), C fixed at 5, C fixed at 50, and the one-standard-error rule
(the strongest penalty whose mean inner-CV log-loss is within one standard error of the best; same folds, grid and
seed as `select_C`).
B1. External validation in GSE267097: no-TCR sub-models (naive/plain, k1/plain, k1/k2) trained once on all 29
development patients with closed-form variances (as V16-3 part b), applied unchanged; AUROC with 95% interval
(2,000 stratified bootstrap resamples, rng 1901), calibration slope and calibration-in-the-large.
B2. Development, nested LOPO, full models (naive/plain, k1/k2): AUROC and calibration slope at C = 50 and under the
one-standard-error rule (C = 0.5, 5 and inner CV are in the V16-5 multiverse).
B3. The Proposition-2 QC curve (`prop2_depth_curve`) for the k1 model fitted on all 29 patients under each penalty.
Also reported: the C chosen by the one-standard-error rule for the all-29 model and in each LOPO fold.
Pre-specified reading: external results are robust to the penalty if, for every model, |AUROC - reference| <= 0.05
and the ordering of K1+K2 versus naive is unchanged; otherwise the text states that they depend on the penalty.
Reported whatever the direction.
