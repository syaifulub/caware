# Amendment v10 (post hoc, sensitivity and replication): annotation dependence and replication of P1

Status: written and fingerprinted before any analysis below was run. Motivation: two weaknesses remaining after v9,
(a) dependence of performance on the cell-annotation pipeline, (b) the non-significant confirmatory test P1
(one-sided p = 0.066, 29 patients). Nothing here changes a pre-specified result: P1 remains not significant in the
development cohort whatever V10-1 shows, and the primary models are unchanged. All results are reported whatever
their direction.

V10-1 Replication of P1 in an independent cohort (measurement property, outcome-free).
  Data: GSE273170 TCR files (all time points), contigs with is_cell, high_confidence and productive TRUE, one
  raw_clonotype_id per barcode. One repertoire per patient: the sample with the most TCR cells (any time point; the
  test concerns how descriptors respond to subsampling, not biology); patients with < 50 TCR cells excluded.
  Test: the frozen A0 procedure (run_amendment_v5.a0_gatekeeper; seed 120; 25% retention; plug-in vs unbiased
  Gini-Simpson; one-sided Wilcoxon), with the development C*. Also the 100-seed distribution of p (seeds 1-100),
  as reported for the development cohort.
  Combination (secondary): weighted Stouffer combination of the development and replication one-sided p-values
  (weights sqrt(n)). Reported as combined evidence on the measurement claim; it does not re-label the development
  confirmatory test.
V10-2 Consistent annotation pipeline: development cells re-annotated with the marker rule (as in V8-5) and the
  RNA + composition sub-model (naive, K1, K1+K2) trained on them, applied to GSE267097 (also marker-annotated).
  Compared descriptively with the v9 primary analysis (source-annotated development cells).
V10-3 Annotation-free sub-model: the 20 all-cell gene means only (no cell-type-restricted features, no composition),
  plain and K2; development nested LOPO and external application to GSE267097 (trained once on all 29).
No hyperparameter, threshold, gene list or rule is changed after results are seen.
