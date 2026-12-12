# Amendment v8 (post hoc): explaining the external-matched result and three reviewer-anticipated checks

Status: written and fingerprinted before any analysis below was run. All analyses are post hoc, motivated by the
amendment-v7 results (K1+K2 lost calibration at the external-matched depth; the label-free diagnostic missed K1's
loss; one external sample had an extreme probability; annotation differed between cohorts). They are reported as
post hoc in Supplementary S30; no primary or confirmatory result and no model is changed.

V8-1 Asymmetric coverage shift in simulation (ground truth). Scenarios B and C, pools and test patients as in the
main simulation (same seeds); test retention (RNA, TCR) = (1, 1), (0.25, 0.25), (0.74, 0.17), (1, 0.17), (0.17, 1);
models naive plain, K1 plain, K1+K2; n = 24 (100 replicates) and 96 (50). Endpoints: median calibration slope ratio
to full depth, AUROC change, and the label-free predicted relative slope of the plain models. Question: does an
asymmetric TCR-heavy loss systematically defeat K2 or the diagnostic?
V8-2 Bootstrap variance of the repertoire descriptors at the external TCR retention (17%), real repertoires,
same method as Section S27 (R = 200 multinomial samples, K = 10 bootstrap replicates, patients with >= 100 TCRs).
V8-3 Precision of the E3 result: E3 recomputed with predictions saved (must reproduce E3_summary.csv); paired patient
bootstrap (2,000 resamples) of the calibration slope change, full minus external-matched, per model; the same for
proportional 25% retention (P5 seeds).
V8-4 Covariate-shift check for the QC report: per sample, the maximum absolute z-score of the K1 features relative
to the development cohort (development mean and SD); threshold = maximum of the development leave-one-out values.
Applied to the three external samples with TCR.
V8-5 Annotation sensitivity: development cells re-annotated with the external marker rule (annotate_markers.py,
files already produced in data/markers before this amendment and never used), main LOPO (naive, K1, K1+K2) and E3
rerun. External CD3 agreement recomputed with a two-component Gaussian mixture threshold on log1p(CD3 ADT).
Interpretation is descriptive; no threshold or model choice will be tuned on these results.
