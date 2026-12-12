# Statistical analysis plan, amendment v6 (exploratory learner extension)

Status: written and fingerprinted (SHA-256 below, recorded in amendment_v6_fingerprint.txt) BEFORE any learner other
than the frozen logistic models was fitted to GSE290722. The frozen code (fingerprint c4a7d0a5c871c7d0), SAP v4 and
amendment v5 are unchanged; nothing in this amendment alters a confirmatory test or a primary result.

## Motivation
Reviewers of coverage-aware prediction may ask whether the coverage problem, and the remedy, are specific to the
L2 logistic model. The simulation benchmark (run_sim_learners.py, Section S28) addresses this in synthetic cohorts.
This amendment fixes, in advance, the only real-data use of other learners.

## Learners (hyperparameters fixed, caware_ext/mck2.py)
logistic (L2, inner-CV C, as frozen), elastic net (l1_ratio 0.5, inner-CV C on the same grid), random forest
(300 trees, depth 3, min leaf 2), gradient boosting (histogram, depth 2, learning rate 0.05, 100 iterations,
min leaf 3). No other learner and no hyperparameter search will be run or reported.

## Arms per learner
(a) naive descriptors, plain prediction; (b) K1 descriptors, plain prediction; (c) K1 descriptors with Monte Carlo
error propagation (MC-K2, M = 40 draws from the K2 shrinkage posterior, training-only tau^2). For the logistic
learner the frozen analytic K2 is the reference for (c).

## Design
Nested leave-one-patient-out over the 29 labelled patients (fold-specific C*), as the frozen primary analysis.
Coverage shift: held-out patient retains 100%, 50% or 25% of RNA cells and TCR observations, seeds 120, 221, 322
(identical to the frozen coverage-shift analysis). Model seed 0.

## Endpoints (all exploratory, descriptive; no p-values, no claims of superiority)
Primary exploratory endpoint: calibration slope at 25% and 50% retention, averaged over the three seeds, and its
ratio to the same arm's slope at full depth (slope preservation), compared between arms (c) and (b) within each
learner. Secondary: AUROC and Brier score per arm and retention level.
Interpretation rule fixed in advance: "consistent with the simulation" if, for a learner, arm (c) preserves the
full-depth slope better than arm (b) at 25% retention (ratio closer to 1); any other pattern is reported as is.
AUROC differences between learners will not be interpreted (29 patients; forking-paths risk) and no learner will be
promoted to the main model on the basis of these results.
