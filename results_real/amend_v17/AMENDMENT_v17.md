# Amendment v17: quantitative test of Proposition 2 on the real development cohort

Written and fingerprinted before `run_v17.py` exists. No new data; no model, feature or primary result changes.

## Question
Does Proposition 2 (with Corollary 2, v1 = v0/f) predict, from outcome-free quantities alone, the relative
calibration slopes observed when held-out development samples are subsampled to f = 0.5, 0.25, 0.1?
Observed values for naive and K1+K2 are those of V16-3 (20 seeds, nested LOPO, closed-form variances).

## Models
- `naive/plain` (plug-in features; outside the theory, which does not model depth drift; secondary).
- `k1/plain` (K1 features, conventional fit): the model Proposition 2 addresses (primary). Its observed relative
  slopes are new: same folds, seeds (rng = 1630 + 100*seed + i), C selection and features as V16-3.
- `k1/k2` (K1+K2; same coefficients as k1/plain, error-propagated prediction) (primary).
Sanity check: the rerun must reproduce the stored V16-3 relative slopes of naive and K1+K2 to 1e-8.

## Theory-based prediction (outcome-free; per LOPO fold, then median over the 29 folds)
Model scale (after the fold's preprocessing): coefficients beta_j; tau2_j from the fold's training patients
(`_reliability`); v0_j = mean training within-patient variance; v1_j = v0_j / f; lambda = tau2/(tau2+v); kappa2 = pi/8.
Latent coefficients b_j = beta_j * s0 / lambda0_j for j in S = {lambda0_j >= 0.5}; b_j = 0 otherwise
(noise-dominated features; their number is reported). s0 solves s0^2 = 1 + kappa2 * sum_S b^2 tau2 (1 - lambda0);
s1^2 = 1 + kappa2 * sum_S b^2 tau2 (1 - lambda1). If no positive solution exists, the fold is reported and excluded.
Truth: L = sum_S b_j lambda1_j w_j / s1. Independent features: Var(w_j) = tau2_j + v_j.
- k1/plain and naive/plain: gamma(f) = Cov(eta, L) / Var(eta), eta = sum_j beta_j w_j over all features
  (Proposition 2, multivariate). Prediction = gamma(f) / gamma(1).
- k1/k2: K2 logit = sum_j beta_j r_j w_j / d, r_j = tau2_j/(tau2_j + v1_j), d^2 = 1 + kappa2 * sum_j beta_j^2 r_j v1_j
  (as implemented in `PatientClassifier.predict`). Prediction = gamma_K2(f) / gamma_K2(1), same Cov/Var construction.
Also reported: the attenuation-only term Var(eta at v0)/Var(eta at v1), and the label-free curve of the open
tool (`closed_form_depth_curve`, model fitted on all 29 patients) for k1/plain, to locate any conservativeness.
For naive/plain, the plug-in features' own bootstrap variances are used; drift is ignored by construction.

## Comparison (pre-specified)
Observed: median over 20 seeds of slope(f)/slope(1), with the V16-3 pooled 95% bootstrap interval (200 stratified
patient resamples per seed; same rng = 1631).
- C1: prediction inside the observed 95% interval.
- C2: |prediction - observed median| <= 0.10.
Verdict per model: "quantitative agreement" if C2 holds at all three fractions; "qualitative agreement" if C1 holds
at all three but C2 fails somewhere; "disagreement" if C1 fails anywhere. Reported whatever the direction.
Secondary: mean absolute difference over fractions, theory versus open-tool curve versus observed.

## Not done
GSE267097 (V16-3 intervals spanned zero; uninformative). No re-tuning, no other fractions or thresholds.
