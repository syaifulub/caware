# Amendment v13 (computing): closed-form within-patient variances and a closed-form label-free QC curve

Status: written and fingerprinted before any analysis below was run. Motivation: make the computational
contribution explicit and testable. No outcome hypothesis is tested; the frozen package `caware/`
(fingerprint c4a7d0a5c871c7d0) is not changed. The new code is caware_ext/analytic.py and run_v13.py.
Every result is reported whatever its direction. A closed form is adopted for a feature only if it passes the
criterion in V13-1; otherwise the frozen bootstrap stays for that feature, and the text says so.

V13-1 Validity against the true sampling variance (simulation). Same design and seeds as the bootstrap-variance
  study (run_sim_bias_variance.variance_study: 40 scenario-B patients, depth 100% and 25%, 60 independent
  measurements per patient give the true variance). Closed-form variance = mean over the first 10 measurements.
  Reported per feature: median ratio closed-form / true, next to the stored bootstrap ratio. Adoption criterion
  (fixed here): median ratio within 0.80-1.25 at both depths. For the K1 entropy, the delta-method candidate is
  evaluated; the assemblage bootstrap is kept unless the candidate passes.
V13-2 Agreement on real data (development cohort, 29 patients, global C* as pre-specified): per feature, median
  ratio closed-form / bootstrap (B = 64) variance; nested LOPO predictions of k1_k2(proposed) with closed-form
  versus bootstrap variances (same splits, C grid and seeds as run_real_data): AUROC, calibration slope, maximum and
  mean absolute difference in predicted probability. Descriptive; not a new test of K1+K2.
V13-3 Downstream equivalence (simulation). Scenario B, the stored patients (run_simulation.build seed), n = 96,
  100 replicates, test coverage 100/50/25/10%. Features recomputed with closed-form variances (entropy as decided
  in V13-1, 32 resamples as in the stored run). Compared with the stored bootstrap run for naive/k2 and k1/k2:
  mean AUROC, median calibration slope and Brier score per coverage; paired differences with MCSE.
V13-4 Closed-form QC curve (simulation). Scenario B, n = 96, the first 50 replicates of V13-3. For each fitted
  naive-plain and K1+K2 model, the closed-form expected relative slope and AUROC change at 50/25/10% from the
  full-coverage test samples are compared with (a) the subsampling label-free estimate (stored test samples
  re-measured at each coverage, as run_depth_curve) and (b) the observed values. Reported: median absolute
  difference. For naive descriptors the closed form omits depth drift; this is reported, not corrected.
V13-5 Computing cost on the session machine: per-patient feature time, closed form versus bootstrap (development
  cohort, B = 64); QC curve for a batch of the 29 development samples (five fractions, three seeds) by subsampling
  versus closed form. Wall-clock, single process.
