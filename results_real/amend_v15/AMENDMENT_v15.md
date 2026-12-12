# Amendment v15 (post hoc): a graph-derived repertoire feature, the clonal similarity network

Status: written and fingerprinted before run_v15.py was written. Only TCR counts per patient were inspected
beforehand (no outcomes). Motivation: test whether the coverage-aware framework carries over to a patient feature
derived from a graph estimated from the cells. Outcome analyses are exploratory and labelled post hoc; no model of
the main analysis is changed.

Graph. For each development patient (29 labelled; GEO raw TCR files), nodes = unique TRB CDR3 amino-acid sequences
among the patient's TCR observations; an edge joins two sequences at Levenshtein distance 1 (one substitution,
insertion or deletion), as in repertoire similarity networks. Features: (F1, primary) fraction of nodes with at
least one neighbour ("connectivity"); (F2) mean degree.
Plug-in feature: computed on all observations. Depth-standardized feature (K1 analogue): expectation over 20
rarefactions to a common m* observations, m* = 5th percentile of TRB counts among the 29 patients (no labels);
patients below m* keep the plug-in value and are flagged. Within-patient variance (K2): 32 bootstrap resamples of
observations, each rarefied once to m* (plug-in: computed at full bootstrap size).

V15-1 Depth drift (outcome-free): observations subsampled without replacement to f = 0.75, 0.5, 0.25 (20 replicates;
  seed 1500 + patient index); median |mean_f - full| in between-patient SD for plug-in and standardized F1, F2,
  among patients with f n >= m*; one-sided Wilcoxon signed-rank test of plug-in > standardized drift at f = 0.25.
V15-2 Variance scaling (outcome-free): slope of log{Var_f / (1 - f)} on log(f n) for the plug-in F1 (expected -1
  under the classical model only for depth-invariant features).
V15-3 Reliability (outcome-free): lambda = tau^2 / (tau^2 + v) of the standardized F1 at observed depth (tau^2 =
  between-patient variance minus mean within variance); median over patients.
V15-4 Exploratory association (post hoc): AUROC of standardized and plug-in F1 for LtR versus NR/R (29 patients) with
  95% stratified bootstrap interval (2,000 resamples, seed 1501); single-feature LOPO logistic regression (C = 1)
  plain versus K2, calibration slope at full depth and with held-out samples subsampled to 25% (seed 1502).
