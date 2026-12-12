# Amendment v14: plasmode simulation on real cells (A1) and outcome-free test of the measurement model on real data (A2)

Status: written and fingerprinted before run_v14.py was written. Purpose: bridge the synthetic simulation and the
29-patient real analysis. No new hypothesis about CAR-T biology is tested; the frozen package is unchanged.
Variances use the v13 pipeline (caware_ext/analytic.py; entropy bootstrap with 16 resamples to bound run time).
Every result is reported whatever its direction.

V14-A2 Measurement model on real data (development cohort, 29 patients; outcome-free).
  For each patient, cells and TCR observations are subsampled without replacement to fractions
  f = 0.75, 0.5, 0.25, 0.1 (20 replicates each, seed 1400 + patient index). K1 features are recomputed (40 RNA means,
  3 TCR descriptors, 4 CLR coordinates; global C*).
  (a) Variance scaling: per patient and feature, slope of log{Var_f / (1 - f)} on log(f n) over the four fractions
      (finite-population correction for sampling without replacement); the classical model predicts -1.
      Reported: median and IQR of the slope per feature block.
  (b) Depth invariance of the mean: |mean_f - full-depth value| in units of the between-patient SD, median over
      patients, per block, at f = 0.1 and 0.25.
  (c) Closed-form prediction: ratio of the observed subsample variance to the closed-form variance of the full
      sample scaled by (1 - f) / f, median per block.
V14-A1 Plasmode simulation on real cells.
  Sources: the 29 development samples. True features of a source = its full-depth K1 features. In each of 30
  replicates (seed 1410 + r) the sources are split at random into 20 training and 9 test sources. Pseudo-patients
  are drawn from a source (uniformly) by resampling its cells and TCR observations with replacement to a depth
  g x (source depth), g ~ Uniform(0.5, 1). Training set: 96 pseudo-patients from training sources; test set: 150 from
  test sources, measured at f = 1, 0.25 and 0.1 of their depth (subsampling without replacement, as K3).
  Outcome: logit P(y=1) = a + c b'x_true on the training-source standardized scale. Signal (i) all features: b = the
  coefficients of the K1+K2 model fitted on all 29 real patients; signal (ii) RNA only: b restricted to the 40 RNA
  means (representation-neutral, since RNA means are identical in naive and K1). c scales the linear predictor to SD
  1.2 over the 29 sources; a gives prevalence 0.45. Models: naive plain, naive K2, K1 plain, K1+K2 (L2 logistic, C by
  inner CV as in the frozen pipeline). Reported per signal and coverage: mean AUROC, median calibration slope, mean
  Brier; paired differences K1+K2 minus naive plain with MCSE over replicates.
  Limitations fixed in advance: only 29 distinct biological patients; resampling with replacement creates no new
  clonotypes; the outcome model is linear in the true features.
