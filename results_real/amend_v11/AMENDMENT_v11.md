# Amendment v11 (post hoc, exploratory): biological interpretation of the measurement framework

Status: written and fingerprinted before any analysis below was run. Motivation: the biological hypotheses H1-H5
were not supported and the model weights are descriptive only. This amendment asks (i) which biological quantities
can be measured reliably at the cell numbers of a leukapheresis sample, and (ii) what the paired RNA+TCR data say
about the phenotype of expanded CD8 clones. Nothing here changes a pre-specified result; primary models, P1-P6 and
v4-v10 are unchanged. All results are reported whatever their direction. Gene rules, thresholds, seeds and
denominators below are fixed now and not changed after results are seen.

Data. Development: GSE290722 leukapheresis cells (data/gse290722_cells.csv.gz; source annotation; all 32 patients
for outcome-free analyses, the 29 labelled for outcome analyses; positive class LtR) and TCR files
(data/raw/*_tcr.csv.gz; Cell.id linked to RNA cell_id; clonotype_id). External: GSE267097 cells
(data/ext9/ext9_cells.csv.gz; marker annotation; 40 patients; LtR vs NR_or_R). Detection = UMI count > 0.

Markers (patient-level quantities).
  M1 CD8 share of T cells: CD8 / (CD8 + CD4 [+ T regs in development]).
  M2 Monocyte share of all cells.  M3 B-cell share of all cells.
     All-cell denominator: development all cells except Doublets, Erythrocytes, Platelets; external all except Other.
  M5 Memory/stem-like CD8 fraction: TCF7>0 and (CCR7>0 or IL7R>0), among CD8 T cells.
  M6 Exhaustion-like CD8 fraction: at least 2 of {PDCD1, HAVCR2, LAG3, TIGIT, TOX} > 0, among CD8 T cells.
  M7 Cytotoxic CD8 fraction: GZMB>0 and PRF1>0, among CD8 T cells.
  M8 (development only) unbiased Gini-Simpson index of all TCR cells (clonotype_id).
  (M4 is not used; the lymphocyte-to-monocyte ratio is a ratio of M2-type shares.)

V11-1 Reliability of each marker (outcome-free; both cohorts).
  Within-patient sampling variance v_i: bootstrap over the cells of the marker's denominator population (B = 200,
  seed 11). Per-unit variance sigma2 = median_i(n_i * v_i), n_i = denominator cell count. Between-patient true
  variance tau2 = max(0, var_i(estimate) - mean_i(v_i)). rho = tau2 / sigma2, 95% CI by resampling patients
  (1,000 resamples, seed 12, within-patient variances kept). Patients with n_i < 20 for a marker are excluded for it.
  Reliability at n units: lambda(n) = n rho / (1 + n rho) (Proposition 2: the calibration slope of a model built on
  error-free values and applied at depth n). Reported per marker: rho; units needed for lambda >= 0.8 and 0.9
  (n = lambda / ((1 - lambda) rho)); the same expressed as total cells (divided by the cohort median share of the
  denominator population); median lambda at the observed depth; share of patients with lambda_i >= 0.8.
V11-2 Phenotype of expanded CD8 clones (development only; exploratory).
  CD8 T cells with a TCR; patients with >= 50 such cells. Depth-standardized expansion: subsample m cells per
  patient without replacement, m = max(50, 5th percentile of eligible patients' counts); a clone is expanded if it
  has >= 2 cells in the subsample; 50 subsamples (seeds 1-50), metrics averaged.
  E1 fraction of subsampled cells in expanded clones. For M5, M6, M7: fraction among cells of expanded clones (Ex)
  and of non-expanded clones (NonEx), and Delta = Ex - NonEx.
  (a) Outcome-free: two-sided one-sample Wilcoxon of Delta across eligible patients (3 tests, BH-FDR).
  (b) Outcome: LtR vs non-LtR, Mann-Whitney two-sided for E1, Ex-M5, Ex-M6, Ex-M7 (4 tests, BH-FDR), AUROC with
      2,000 patient-bootstrap 95% CI (seed 13).
  Technical check: median nCount_RNA of expanded versus non-expanded cells per patient (paired Wilcoxon); if expanded
  cells carry more UMIs, detection-based differences are partly technical and this is reported.
V11-3 Cross-cohort direction concordance (RNA markers M1-M3, M5-M7; exploratory).
  Per cohort: AUROC of LtR vs non-LtR for each marker (and Mann-Whitney p). Reported: sign agreement of (AUROC - 0.5)
  across the six markers and the Spearman correlation of the two cohorts' AUROCs. Descriptive only (six markers).
Literature module scores (option 3 of the plan discussion) are represented by the canonical marker rules M5-M7;
no external gene list is added.
