# Amendment v9: external validation of the RNA + composition sub-model in GSE267097

Status: written and fingerprinted (amendment_v9_fingerprint.txt) BEFORE any GSE267097 file (data, metadata, sample
list or outcome table) was downloaded or inspected. Only the public GEO/OmicsDI summary was read (57 DLBCL patients,
pre-treatment peripheral blood and CAR T-cell products, axi-cel or tisa-cel; responders vs non-responders; source
study Gurevich-Shapiro et al., Cancer Research 2025). SAP v4 named GSE267097 as the secondary cohort for the RNA and
composition blocks; this amendment fixes the details. Frozen code (c4a7d0a5c871c7d0) and amendments v5-v8 unchanged.

## Cohort
Pre-treatment (leukapheresis / baseline) peripheral-blood samples only; CAR T-cell products and post-infusion samples
excluded. One sample per patient (the earliest pre-treatment sample). Patients without an outcome label are excluded
from performance analyses but kept for the coverage profile. Overlap with GSE290722 (ZUMA-1, US) is checked from
metadata; overlapping patients would be removed.

## Endpoint (harmonized to long-term response, LtR)
Rule applied in this order, using the first that the deposit or the source publication provides, decided from the
label definitions only (before looking at any model output):
(1) durable / long-term response label (ongoing response at >= 6 months, or the authors' long-term category) = 1,
    otherwise 0;
(2) response status at the latest fixed time point reported (>= 3 months): ongoing response = 1, otherwise 0;
(3) the authors' responder / non-responder label.
The level used is reported; levels (2)-(3) are a documented endpoint mismatch with the development cohort.

## Cell annotation
Deposited per-cell annotation if available, mapped to CD8 T, CD4 T, NK, monocyte, B, other by a mapping table written
before outcomes are merged; otherwise the fixed marker rule (annotate_markers.py), with the known limitation (S30-S31).

## Models (trained once on all 29 development patients, applied unchanged)
Sub-model without the TCR block: 20 all-cell gene means, 20 CD8-cell gene means (genes present in both cohorts) and
composition (4 features). Three versions: naive (plug-in proportions, plain), K1 (CLR composition, plain), K1 + K2
(frozen error propagation; RNA analytic variances, composition bootstrap). Preprocessing and inner-CV C as frozen.
For reference, the same sub-models are evaluated by nested LOPO in the development cohort.

## Endpoints and analysis
Primary: AUROC of K1 + K2 sub-model with stratified bootstrap 95% CI (2,000), Brier score, calibration slope and
calibration-in-the-large. Secondary: the same for naive and K1; paired AUROC difference K1+K2 minus naive with
bootstrap CI; coverage profile (cells per sample vs development). P4 (as planned for the external cohort): external
samples subsampled to 25% of RNA cells (seeds 120, 221, 322), label-free predicted versus observed change in
calibration slope of the plain models. Subgroup (descriptive): axi-cel only.
Interpretation: estimation only, no significance claims beyond the intervals; no model, feature, threshold or
hyperparameter is changed after the data are seen; results are reported whatever their direction.
