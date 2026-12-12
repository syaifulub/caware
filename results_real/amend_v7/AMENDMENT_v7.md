# Statistical analysis plan, amendment v7 (external cohort GSE273170: deviation and outcome-free replacement)

Status: written and fingerprinted (SHA-256 in amendment_v7_fingerprint.txt) after the GEO archive GSE273170_RAW.tar was
listed and, for the five baseline samples, the number of RNA cells and of productive TRB contigs per file was counted
(inventory only), and BEFORE any feature, annotation, model prediction or QC statistic was computed for these samples.
The frozen code (fingerprint c4a7d0a5c871c7d0), SAP v4 and amendments v5-v6 are unchanged.

## Deviation
The pre-specified external validation (P3-P5 in GSE273170; run_external.py) is not feasible with the public deposit:
it contains 10 patients (CAR116-CAR147), of which only 5 have a baseline (apheresis) RNA sample and only 3 also a
baseline TCR sample; the remaining samples are infusion products and day 7/14 post-infusion blood. The deposit contains
no outcome labels. The source study analysed 50 patients; the full data are not public. Discrimination and calibration
in the external cohort are therefore not estimated. Shared patients with GSE290722 cannot be checked from the deposits;
none of the analyses below uses outcomes of the external samples, so a shared patient would not bias them.

## Inputs (fixed)
Baseline files only: GSM8423380 (CAR122 RNA), GSM8423388/89 (CAR147 RNA/TCR), GSM8423406 (CAR142 RNA),
GSM8423417/18 (CAR138 RNA/TCR), GSM8423435/36 (CAR139 RNA/TCR). RNA: genes x cells counts; nCount_RNA = column sums.
TCR: one clonotype per cell barcode, from contigs with is_cell, high_confidence and productive TRUE, clonotype =
raw_clonotype_id (equivalent to the 10x clonotype_id used for GSE290722).
Cell types (outcome-free, the rule in annotate_markers.py, fixed before seeing any annotation): T if >= 2 of CD3D, CD3E,
TRAC detected, CD8 if CD8A or CD8B detected else CD4; otherwise the argmax lineage score among NK, Mono, B; Other if all
scores are 0. Check (reported, not used): agreement of T/non-T calls with the CD3 CITE-seq antibody (CLR > 0).
The development cohort uses the source study's annotation; the difference is a limitation, not corrected.

## Analyses (all outcome-free with respect to the external samples)
E1 Coverage profile: RNA cells, TCR cells, TCR per RNA cell, TCR per annotated T cell, repertoire coverage C_hat,
   whether C_hat < C* (extrapolation needed), and each value's percentile in the 29 development patients.
E2 QC report: run_qc.py with the 29 development patients (outcomes) and the 3 external samples with TCR (no outcomes):
   per-sample K1+K2 reliability score s, compared with the development LOPO distribution, and the label-free
   depth-performance curve of the batch (reported descriptively; with 3 samples the batch slope is unstable).
E3 External-matched coverage shift (primary replacement analysis): in the development cohort, nested LOPO as in P5,
   held-out patients subsampled to the external coverage: RNA fraction f_R = median external RNA cells / median
   development RNA cells (capped at 1) and TCR fraction f_T = median external TCR cells / median development TCR cells,
   seeds 120, 221, 322. Models: naive plain, K1 plain, K1+K2 (frozen logistic pipeline). Endpoints: calibration slope
   and AUROC relative to full depth (observed, development outcomes), and the label-free predicted relative slope of
   the plain models (least-squares slope of the K2 logit on the plain logit).
   Interpretation rule fixed in advance: the external depth is "outside the deployment specification" for a plain
   model if its predicted relative slope is below 0.9 (gamma* of the depth specification); the prediction is
   "confirmed in direction" if the observed relative slope is also below 1.
No other analysis of GSE273170 will be reported.
