# Amendment v16: strengthening the evidence without new data

Status: written and fingerprinted before run_v16.py was written. No new data, no change to any model, feature or
primary result. Variances use the v13 pipeline (closed forms; entropy bootstrap 32 resamples) unless stated.
Every result is reported whatever its direction; a failed replication is reported as such.

V16-1 Measurement model, independent replication (GSE267097, 40 patients, no TCR; outcome-free): as V14-A2 for RNA
  means (all cells, CD8 cells) and CLR composition: variance-scaling slope (expected -1), mean drift at 25/10%,
  observed / closed-form variance. Same seeds scheme (1600 + patient index). Also V14-A2 rerun on all 32
  development samples (adding unlabelled P30-P32; outcome-free).
V16-2 Plasmode, independent replication (GSE267097 cells): as V14-A1 with the RNA signal only. Sources: 40 external
  samples; 30 replicates (seed 1610 + r), 28 training / 12 test sources, 96 training and 150 test pseudo-patients;
  test coverage 100/25/10%. Signal: RNA coefficients of the no-TCR K1+K2 sub-model fitted on all development
  patients (v9), applied to the sources' full-depth RNA means, scaled to linear-predictor SD 1.2, prevalence 0.45.
  Models: naive plain and K1+K2 on the no-TCR sub-model features.
V16-3 Calibration-stability curves on real data. (a) Development, full model: nested LOPO (fold-wise C*, inner CV
  for C) with held-out samples subsampled to f = 0.5, 0.25, 0.1 (20 seeds each, seed 1630 + 100 s); naive plain and
  K1+K2. Relative slope = slope at f / slope at full depth, per seed; 95% interval from 200 stratified patient
  bootstrap resamples per seed pooled over seeds; paired difference (K1+K2 minus naive) of relative slopes and the
  share of resamples in which it is positive. (b) GSE267097, no-TCR sub-model trained once on all development
  patients: same curve with external samples subsampled (20 seeds).
V16-4 Reverse external validation: no-TCR sub-models (naive plain, K1+K2) trained on all 40 GSE267097 patients and
  applied to the 29 development patients: AUROC with 95% stratified bootstrap interval (2,000), calibration slope.
V16-5 Multiverse (development, nested LOPO): C* quantile {1, 5, 10}%, variance method {bootstrap B = 64, closed
  form}, penalty {inner CV (frozen), fixed C = 0.5, fixed C = 5}: 18 specifications; per specification AUROC and
  calibration slope of naive plain and K1+K2. Reported: share of specifications in which K1+K2 has the slope closer
  to 1, and the range of the AUROC difference.
V16-6 Probabilistic summary of the stored development predictions (results_real/full/oof_predictions.csv): from
  2,000 stratified bootstrap resamples (seed 21, as V12-1), P(|slope K1+K2 - 1| < |slope naive - 1|),
  P(AUROC K1+K2 > naive), and the 90% interval of the paired AUROC difference against an equivalence margin of
  +/-0.05 (two one-sided tests).
