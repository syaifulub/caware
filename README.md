# caware — measurement-error model and label-free coverage diagnostic for single-cell CAR-T response predictors

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/syaifulub/caware/blob/main/notebooks/caware_walkthrough.ipynb)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

Code, archived results and a walkthrough notebook for

> Syaiful Anam, Imam Rosadi, Ahmad Zarkasi, Nur Ezlin Zamri. *A Validated Measurement-Error Model and
> Label-Free Coverage Diagnostic for Single-Cell CAR-T Response Predictors.* Submitted to *Network Modeling Analysis
> in Health Informatics and Bioinformatics*.

Every single-cell sample captures a different number of cells and T-cell receptors. A response model trained on
well-covered samples becomes predictably over-confident on poorly covered ones. `caware` provides depth-invariant
descriptors (K1), error-propagated prediction (K2, also for any learner via Monte Carlo, MC-K2), coverage-shift
evaluation (K3), the closed-form depth specification and a label-free quality-control tool (`run_qc.py`).

## Start here: the walkthrough notebook

[`notebooks/caware_walkthrough.ipynb`](notebooks/caware_walkthrough.ipynb) runs in about 3 minutes on two CPU cores
and needs no data download. It shows (1) the theory of calibration under coverage shift and the depth specification,
(2) K1 descriptors, (3) K2 on a simulated cohort, (4) a label-free QC report for a synthetic new batch, (5) the
archived real-data results behind the paper's figures, and (6) the frozen-code fingerprint and checksum checks.
Sections 1–4 use synthetic data only and illustrate the method; they do not reproduce the paper's numbers.

```bash
git clone https://github.com/syaifulub/caware.git && cd caware
pip install -r requirements.txt jupyter
jupyter notebook notebooks/caware_walkthrough.ipynb
```
or click the Colab badge above (the first cell clones the repository).

## Repository layout

| Path | Content |
|---|---|
| `caware/` | core package (frozen at the analysis-plan freeze; fingerprint `c4a7d0a5c871c7d0`) |
| `caware_ext/` | MC-K2 for any learner (amendment v6) |
| `run_*.py`, `make_*.py` | analysis and table/figure scripts, described below |
| `results_sim/` | simulation outputs used in the paper (checksums in `MANIFEST.sha256`) |
| `results_real/` | real-data outputs; one folder per amendment with its plan, fingerprint and run notes |
| `figures/`, `tables/` | exactly the figures and LaTeX tables used in the submitted manuscript and its supplement (nothing from earlier drafts) |
| `notebooks/` | walkthrough notebook |
| `tests/` | unit and smoke tests (`python -m pytest -q tests`) |

The raw data are public and not redistributed here: GEO GSE290722, GSE273170 and GSE267097, and the GSE290722
cell annotations on Zenodo (10.5281/zenodo.15007741).

## Components

| Component | Where | What it does |
|---|---|---|
| K1 | `caware/features.py` | Shannon entropy at common sample coverage C* (Chao & Jost 2012; Chao et al. 2014), unbiased Gini–Simpson, unbiased q=3 dominance; CLR of Dirichlet-smoothed composition; within-patient bootstrap variances (hybrid: assemblage bootstrap for the entropy, observation bootstrap otherwise) |
| K2 | `caware/models.py` (`method="k2"`) | error-propagated prediction (training-derived shrinkage + probit approximation) with ordinary penalized coefficients; returns a per-patient reliability score |
| Theory | `caware/theory.py` | closed-form calibration slope under coverage shift (Prop. 2), corrected-coefficient slope (Cor. 1), depth requirement (Cor. 3), label-free slope diagnostic, model-based AUROC |
| evaluated, not retained | `method="k2_simex"`, `"simex_only"` | heteroscedastic SIMEX coefficients (with / without propagation) |
| K3 | `caware/evaluation.py`, `run_real_data.py` | train at full coverage, test on subsampled held-out patients; risk–coverage curves |
| Biology (P1, P6) | `caware/biology.py` | outcome-free depth check of repertoire descriptors; pre-specified biological hypotheses H1–H4 adjusted for technical coverage (TCR per T cell) |
| Baselines | `models.py` | `plain` (V3E-like), `v3f` (re-implementation of V3F) |

## Quick check (about 1 minute)
```
pip install -r requirements.txt
python -m pytest -q tests -m "not slow"     # 16 fast unit tests (estimators, theory, classifier, MC-K2)
python verify_numbers.py path/to/main.tex   # recompute 187 quoted numbers from the result files and find them in the manuscript source (not included here)
sha256sum -c MANIFEST.sha256                # simulation outputs match the published ones
```
`python -m pytest -q tests` also runs two end-to-end smoke tests of `run_qc.py` and `run_amendment_v5.py` on a
synthetic cohort (about 1 minute more).

## Full reproduction
`./reproduce_all.sh` regenerates every simulation output, table and figure in order (about 45 min on 2 CPU cores),
then runs the tests, `verify_numbers.py` and the checksum comparison. Re-running `run_sample_size.py` and
`run_sim_clinical.py` reproduced their outputs byte for byte. The LaTeX tables in the Overleaf project differ from
`tables/` only in float placement.


## Reproduce the simulation (≈10 min on 2 cores)

```bash
python run_simulation.py --out results_sim        # scenarios A, B, C (pre-specified)
python run_sim_extra.py                           # descriptor drift + post hoc heterogeneous failure
python run_sim_bias_variance.py                   # second round: coefficient bias (SIMEX) + bootstrap-variance calibration
python run_theory_check.py                        # third round: theory vs Gaussian and cell-level simulation
python run_sim_robustness.py                      # third round: five alternative generative models
python run_depth_curve.py                         # third round: label-free depth-performance curves + Corollary 3 grid
python run_design_rigor.py                        # fourth round: precision/power of the real-data plan, random forest, fixed C
python run_design_P1.py                           # fourth round: power of the outcome-free analysis P1
python make_figures_tables.py                     # figures/ and tables/ used by the manuscript
python make_depth_spec.py                         # fifth round: depth specification -> results_sim/depth_spec.csv
python run_sample_size.py                         # sixth round: development sample size (Riley 2020) -> Table S8
python run_sim_clinical.py                        # sixth round: ICI, calibration-in-the-large, net benefit, 7-parameter model (~3 min)
python make_v5_tables.py                          # Tables S8, S10, S12 and Fig. S2
```
Outputs used in the manuscript are in `results_sim/` (`numbers_for_text.json` holds every value quoted).
Tested with Python 3.13, NumPy 2.5.3, SciPy 1.18.1, scikit-learn 1.9.1, pandas 3.0.5, matplotlib 3.11.2.

## GSE290722 directly from the GEO per-sample files (done for analyses without cell annotation)
```
python make_inventory.py --raw GSE290722_RAW/                                       # cells and TCRs per patient
python run_P1_from_geo.py --raw GSE290722_RAW/ --out results_real --patients 1-29   # P1 and confirmatory A0 (no outcomes)
python run_P2_from_geo.py --raw GSE290722_RAW/ --labels results_real/labels_P1_P29.csv --out results_real
python run_real_tcr_extras.py --raw GSE290722_RAW/ --labels results_real/labels_P1_P29.csv --out results_real
                                                   # real-repertoire bootstrap-variance check + exploratory TCR-only models (~30 min)
python make_table1.py                              # Table 1 (29 patients)
python make_real_tables.py                         # Tables S14-S17
```
The per-sample RNA files are genes x cells count matrices (36,601 genes) whose last column ("Gene") holds the gene
symbol; they carry no cell-type labels, which are needed for the remaining analyses below.
`extract_markers.py` and `annotate_markers.py` (outcome-free marker extraction and a rule-based annotation) are
prepared as a fallback if the deposited annotations cannot be obtained; they are not used in the manuscript, and
using them would be a reported deviation from the analysis plan.

## Full GSE290722 analysis with the deposited cell annotations (done)
The per-cell metadata (Major_Alias, nCount_RNA, response) are on Zenodo (10.5281/zenodo.15007741, `metadata.RDS`).
```
python rds_reader.py metadata.RDS metadata.csv.gz          # reads the RDS without R
python extract_markers.py --raw GSE290722_RAW/ --out markers/   # 20-marker counts + nCount per cell
# build cells/tcr/labels inputs (see results_real/README_inputs.txt), then:
python run_real_data.py --cells gse290722_cells.csv.gz --tcr gse290722_tcr.csv.gz --labels gse290722_labels.csv \
    --type-map gse290722_types.json --out results_real/full --n-perm 199 --rskf-repeats 20
python run_amendment_v5.py ... --out results_real/amend_v5
python run_A0_seed_sensitivity.py ... results_real/amend_v5/A0_seed_sensitivity.json
python run_real_labelfree.py ... --out results_real/full
python make_table1.py && python make_real_tables.py
```

## Input format and running `run_real_data.py`

1. Prepare three files (one row per cell / per TCR observation):
   * `cells.csv.gz`: `patient, cell_type, nCount_RNA, CD3D, CD3E, ..., CXCR4` (RAW counts of the 20 markers)
   * `tcr.csv.gz`: `patient, clonotype` (pretreatment leukapheresis only)
   * `labels.csv`: `patient, response` with values `NR`, `R`, `LtR` (long-term responder = positive class).
   Map annotations to `CD8`, `CD4`, `NK`, `Mono` (everything else becomes `Other`) directly or with
   `--type-map map.json` (e.g. `{"CD8 T": "CD8", "CD14 Mono": "Mono"}`).
2. Run
   ```bash
   python run_real_data.py --cells cells.csv.gz --tcr tcr.csv.gz --labels labels.csv \
       --out results_real --n-boot 64 --cstar fold --n-perm 199
   ```
   (fold-specific C* recomputes the K1 repertoire features for every outer fold; expect roughly
   10–40 min on Colab. `--cstar global` is faster and label-free but transductive.)
3. Outputs: `main_metrics.csv` (Table 5), `rskf_metrics_summary.csv` (repeated stratified 4-fold
   sensitivity), `paired_auroc_differences.csv`, `coverage_shift_metrics.csv`, `risk_coverage.csv`,
   `permutation_summary.json`, `coverage_by_patient.csv` (Table 1), `oof_predictions.csv`,
   `P1_descriptor_depth_check.csv`, `P6_biological_associations.csv`, `technical_coverage_by_patient.csv`.
   If B cells are annotated, map them to `B` in the type map (used only by H3).

## Frozen external validation (pre-specified; Supplementary S12)

```bash
python run_external.py --dev-cells gse290722/cells.csv.gz --dev-tcr gse290722/tcr.csv.gz --dev-labels gse290722/labels.csv \
    --ext-cells gse273170/cells.csv.gz --ext-tcr gse273170/tcr.csv.gz --ext-labels gse273170/labels.csv \
    --ext-type-map gse273170_types.json --out results_external
```
Primary external cohort: GSE273170 (apheresis/baseline PB scRNA+scTCR, axi-cel LBCL). Export it with the same
three-file format, using baseline samples only. Code fingerprint at freeze: SHA-256 `c4a7d0a5c871c7d0...` of
`caware/*.py run_real_data.py run_external.py` (`sha256sum caware/*.py run_real_data.py run_external.py | sha256sum`).

## SAP amendment version 5 (Supplementary S21; written before any real-data analysis)
```
python run_amendment_v5.py --cells gse290722/cells.csv.gz --tcr gse290722/tcr.csv.gz --labels gse290722/labels.csv \
    [--type-map gse290722_types.json] --out results_amend_v5
```
A0 confirmatory gatekeeping test for P1; A1 annotation positive control; A2 technical negative-control exposures;
H5 published two-factor rule (Maurer et al. 2024); S1 sensitivity of H1-H4; M8 seven-parameter K1+K2 model.
The amendment code lives outside the fingerprinted files, so the version-4 fingerprint below is unchanged.

## Label-free quality control of new samples (`run_qc.py`; Supplementary S20)
```
python run_qc.py --dev-cells gse290722/cells.csv.gz --dev-tcr gse290722/tcr.csv.gz --dev-labels gse290722/labels.csv \
    --new-cells new_batch/cells.csv.gz --new-tcr new_batch/tcr.csv.gz --out qc_report [--gamma-star 0.9 --auc-loss 0.02]
```
No outcomes are needed for the new samples. Outputs: `qc_per_sample.csv` (cells, TCRs, TCR per T cell, coverage,
extrapolation flag, K1+K2 probability, reliability), `qc_depth_curve.csv` (expected calibration slope and model-based
AUROC at retained fractions 1/0.75/0.5/0.25/0.1), `qc_feature_requirements.csv` (per-feature reliability ratio and
Corollary 3 requirement) and `qc_summary.json` (batch gate: naive model's expected slope at full depth; minimum depth
for the naive model and for K1+K2). About 40 s for 30 development + 40 new samples on two CPU cores.
`run_qc.py` and `make_depth_spec.py` were added after the SAP freeze; they do not change the frozen fingerprint below.

`make_mock_inputs.py` writes a synthetic cohort in the same format; it was used only to test the pipeline.

Note on LOPO: leave-one-out lowers the training prevalence of the held-out class, which can push weak
predictors (e.g. single features) below AUROC 0.5. Report the repeated stratified 4-fold results alongside.

## Learner extension: Monte Carlo error propagation (amendment v6, Section S28)

`caware_ext/mck2.py` (outside the frozen fingerprint) applies K2 to any learner: predictions are averaged over draws
of the true features from the K2 shrinkage posterior (MC-K2). Learners with fixed hyperparameters: L2 logistic,
elastic net, random forest, gradient boosting (scikit-learn histogram implementation of the LightGBM algorithm; LightGBM
itself is not a dependency). For the logistic learner MC-K2 reproduces the closed form
(`tests/test_mck2.py`).

```
python run_sim_learners.py        # simulation benchmark -> results_sim/sim_learners_long.csv (post hoc)
python run_real_learners.py --cells gse290722_cells.csv.gz --tcr gse290722_tcr.csv.gz \
    --labels gse290722_labels.csv --type-map gse290722_types.json --out results_real/amend_v6   # exploratory
python make_learner_tables.py     # Tables S19-S20
```
The real-data run was declared beforehand in `results_real/amend_v6/AMENDMENT_v6.md` (SHA-256 in
`amendment_v6_fingerprint.txt`).

## External cohort GSE273170 (amendment v7, Section S29)

The public deposit holds baseline samples for only 5 of the source study's 50 patients (3 with TCR) and no outcomes,
so the pre-specified external validation was replaced (amendment v7, fingerprinted before analysis) by outcome-free
analyses: coverage profile (E1), the QC report (E2, `run_qc.py`) and an external-matched coverage shift in the
development cohort (E3).
```
python make_external_inputs.py --raw GSE273170_RAW/ --out ext_inputs        # baseline files only
python run_external_v7.py --dev-cells gse290722_cells.csv.gz --dev-tcr gse290722_tcr.csv.gz \
    --dev-labels gse290722_labels.csv --dev-type-map gse290722_types.json \
    --ext-cells ext_inputs/ext_cells.csv.gz --ext-tcr ext_inputs/ext_tcr.csv.gz \
    --ext-type-map ext_inputs/ext_types.json --out results_real/amend_v7     # E1, E3
python run_qc.py --dev-cells ... --new-cells ext_inputs/ext_cells_tcr3.csv.gz --new-tcr ext_inputs/ext_tcr.csv.gz \
    --new-type-map ext_inputs/ext_types.json --out results_real/amend_v7/E2_qc   # E2 (3 samples with TCR)
python make_external_tables.py                                               # Table S21
```

## Post hoc checks of the external-matched result (amendment v8, Section S30)

`run_v8_asymmetric.py` (simulation, asymmetric RNA/TCR shift) and `run_v8_real.py` (bootstrap variances at 17% TCR,
bootstrap interval of the slope drop, covariate-shift check, annotation sensitivity; needs the development inputs,
`data/markers/P*_annot.csv.gz` from `annotate_markers.py`, and the external inputs), then `make_v8_tables.py`.
The amendment was fingerprinted before these runs (`results_real/amend_v8/`).

## Annotation error, fitted model and analysis history (Sections S31-S33)

`run_sim_annotation.py` (random cell-label error in simulation, matched and shifted), `run_model_coefficients.py`
(coefficients of the K1+K2 model fitted to all 29 development patients with bootstrap sign stability; TRIPOD+AI full
model report) and `make_v16_tables.py` (Tables S23-S25, including the analysis history).

## External validation without TCR (amendment v9, Section S34)

GSE267097 (pre-treatment PBMCs, 12 hashtag-multiplexed libraries; outcome labels from github.com/AmitLab/CAR_T,
data_old/cell_type_abundance_by_sample_group_normalized.LTR.csv with sample_names_ids.csv; label columns only):
```
python make_external_v9_inputs.py --libs GSE267097_libs/ --labels results_real/amend_v9/gse267097_labels_raw.csv --out ext9
python run_external_v9.py --dev-cells ... --dev-tcr ... --dev-labels ... --dev-type-map ... \
    --ext-cells ext9/ext9_cells.csv.gz --ext-labels ext9/ext9_labels_text.csv --ext-type-map ext9/ext9_types.json \
    --ext-subgroup ext9/ext9_subgroup.csv --out results_real/amend_v9
python make_v9_tables.py           # Table S26
```

## Replication of P1 and annotation sensitivity (amendment v10, Section S35)

`run_v10.py` (P1 replication on GSE273170 TCR repertoires; annotation-free RNA sub-model), `run_external_v9.py` with
marker-annotated development cells (common annotation pipeline), `make_v10_tables.py` (Table S27).

## Biological interpretation (amendment v11, Section S39; post hoc, exploratory)

Plan `results_real/amend_v11/AMENDMENT_v11.md` (fingerprinted before the script was written; `RUN_NOTES.txt` records
two implementation fixes). `CAWARE_DATA=<data dir> python run_v11.py` needs `gse290722_cells.csv.gz`, the
GSE290722 `raw/*_Leukapheresis_tcr.csv.gz` files, `gse290722_labels.csv` and `ext9/ext9_cells.csv.gz`,
`ext9/ext9_labels_text.csv`. V11-1: reliability rho and lambda(n) of biological markers (outcome-free, both cohorts);
V11-2: phenotype of depth-standardized expanded CD8 clones; V11-3: cross-cohort direction of marker associations.
`make_v11_outputs.py` writes Tables S31-S32 and Supplementary Fig. S4.

## Calibration intervals, stability, leakage check (amendment v12, Section S41; post hoc)

Plan `results_real/amend_v12/AMENDMENT_v12.md` (fingerprinted before the script). `CAWARE_DATA=<data dir> python run_v12.py`
(about 6 min on two cores): bootstrap intervals for calibration slope, calibration-in-the-large and Brier score from
the stored development and GSE267097 predictions; prediction stability over 200 bootstrap refits of the full
pipeline; permutation-null summary; Hodges-Lehmann effect size of P1 (development and GSE273170). `make_v12_tables.py`
writes Table S34.

## Resources for deployment (v25, Section S40; post hoc, descriptive, outcome-free)

`CAWARE_DATA=<data dir> python run_runtime_benchmark.py` times K1 descriptors with K2 bootstrap variances, plain and
MC-K2 prediction (logistic and gradient boosting) and a full `run_qc.py` report (three GSE273170 samples), writing
`results_real/v25_runtime/runtime_summary.json` (wall-clock seconds; machine-dependent). `python run_v25_resources.py`
counts the samples that would fall short of the simulated depth thresholds (`depth_spec_illustration.json`).

## Closed-form computation (amendment v13, Section S42)

Plan `results_real/amend_v13/AMENDMENT_v13.md`, fingerprinted with `caware_ext/analytic.py` before `run_v13.py` was
written; the frozen package `caware/` is unchanged. `caware_ext/analytic.py` provides
`analytic_patient_features` (same feature values as `caware.features.patient_features`; within-patient variances in
closed form: s^2/n for RNA means, multinomial and delta-method variances for composition, exact U-statistic variances
for the unbiased Gini-Simpson and dominance indices; the coverage-standardized entropy, naive evenness and naive
top-clone fraction keep their bootstraps because their closed forms failed the pre-specified criterion) and
`closed_form_depth_curve` (expected label-free slope and AUROCs at retained fractions f without in-silico
subsampling). `python run_v13.py var|sim|curve` (simulation; seconds to about 2 min) and
`CAWARE_DATA=<data dir> python run_v13.py real|time` (development cohort; about 1 min each) write
`results_real/amend_v13/`. Run notes: `results_real/amend_v13/RUN_NOTES.txt`.

## Real-cell checks (amendment v14, Section S43)

Plan `results_real/amend_v14/AMENDMENT_v14.md` (fingerprinted before the script). `CAWARE_DATA=<data dir> python
run_v14.py a2` (outcome-free; seconds): subsample variance scaling, mean drift and closed-form prediction on the 29
development samples. `CAWARE_DATA=<data dir> python run_v14.py a1` (about 3 min on two cores): plasmode simulation
with pseudo-patients resampled from the real cells, source-wise train/test split, outcomes linear in the sources'
full-depth K1 features (all features or RNA only).

## Clonal similarity network (amendment v15, Section S44; post hoc)

Plan `results_real/amend_v15/AMENDMENT_v15.md` (fingerprinted before the script). `CAWARE_DATA=<data dir> python
run_v15.py` (about 25 s): per-patient network of unique TRB CDR3 sequences at Levenshtein distance 1; plug-in and
rarefaction-standardized connectivity and mean degree; depth drift, variance scaling, reliability and an exploratory
single-feature association. `run_v15_sens.py` corrects the within-patient variance (20 rarefactions per bootstrap
resample; see the run notes).

## Checks without new data (amendment v16, Section S46)

Plan `results_real/amend_v16/AMENDMENT_v16.md` (fingerprinted before the script). `CAWARE_DATA=<data dir> python
run_v16.py v1|v2|v3|v4|v5|v6`: measurement-model and plasmode replication in GSE267097 (v1, v2), calibration-stability
curves over 20 subsampling seeds (v3, about 7 min), reverse external validation (v4), multiverse of 18 analytic
specifications (v5, about 4 min) and bootstrap probabilities from the stored predictions (v6).

## Proposition 2 on real samples (amendment v17, Section S47)

Plan `results_real/amend_v17/AMENDMENT_v17.md` (fingerprinted before the script). `CAWARE_DATA=<data dir> python
run_v17.py` computes, per LOPO fold and without outcomes, the relative calibration slopes that Proposition 2 predicts
under subsampling, and compares them with the observed ones (20 seeds, as V16-3) for the conventional K1 model,
K1+K2 and the naive model (`V17_comparison.csv`, `V17_summary.json`).

## Proposition-2 QC curve and the naive gap (amendment v18, post hoc, Section S48)

Plan `results_real/amend_v18/AMENDMENT_v18.md` (fingerprinted before the script). `python run_v18.py a` compares
`caware_ext.analytic.prop2_depth_curve` (relative calibration slope from Proposition 2 alone) with
`closed_form_depth_curve` in the V13-4 simulations and on the real cohort; under the pre-specified rule it is now the
recommended curve for the calibration slope (`closed_form_depth_curve` remains for AUROC). `CAWARE_DATA=<data dir>
python run_v18.py b` decomposes the naive model's calibration under subsampling (noise, drift, empirical slope);
`run_v18_diag.py` records the penalty chosen by the all-29 and LOPO models.

## Correlated errors and penalty sensitivity (amendment v19, Section S49)

Plan `results_real/amend_v19/AMENDMENT_v19.md` (fingerprinted before the script). `CAWARE_DATA=<data dir> python
run_v19.py a` measures within-patient error covariances from subsamples and recomputes Proposition 2 with the full
covariance; `python run_v19.py b` repeats the external validation (GSE267097), development LOPO and the
Proposition-2 QC curve under fixed penalties (C = 5, 50) and the one-standard-error rule.

## Main-text figures

`make_main_figures.py` draws the main-text figures at print width (5.15 in, sn-jnl text width; fonts 6–7.5 pt) from the result files: Fig. 1 framework, Fig. 2 descriptor drift, Fig. 3 theory check, Fig. 4 depth specification (Corollary 3 curves and simulated deployment; tabulated in Supplementary Table S29) and Fig. 6 real-data evidence (development LOPO and GSE267097 discrimination, P1 replication, calibration curves in both cohorts). `make_fig_closed.py` draws Fig. 5 (closed-form computation). Usage: `CAWARE_DATA=<data dir> FIGOUT=<manuscript>/figures python make_main_figures.py`. Fig. 6 recomputes the development LOPO predictions of the no-TCR sub-models only to obtain bootstrap intervals and asserts that the point estimates equal the stored results. Plotted values: `results_real/fig_real_evidence_values.csv`.

## Citation and licence

If you use this code, please cite the article (see `CITATION.cff`). Licence: MIT (`LICENSE`).
