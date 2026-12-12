#!/usr/bin/env bash
# Regenerate every simulation result, table and figure of the manuscript (about 75 min on 2 CPU cores).
# Real-data analyses need the exported GEO files; see README.md.
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p logs
run() { echo ">> $*"; "$@" > "logs/$(basename "$1" .py).log" 2>&1; }
run python run_simulation.py               # scenarios A-C, coverage shift (main simulation)
run python run_sim_extra.py                # descriptor drift, heterogeneous failure
run python run_sim_bias_variance.py        # coefficient bias (SIMEX), bootstrap-variance calibration
run python run_theory_check.py             # Proposition 2 / Corollaries 1-3, label-free diagnostic
run python run_sim_robustness.py           # five alternative generative models
run python run_depth_curve.py              # label-free depth-performance curve
run python run_design_rigor.py             # precision and power of the real-data plan, random forest, fixed C
run python run_design_P1.py                # power of the outcome-free analysis P1
run python run_sample_size.py              # development sample size (Riley 2020)
run python run_sim_clinical.py             # ICI, calibration-in-the-large, net benefit, 7-parameter model
run python run_sim_learners.py             # learner benchmark with MC-K2 (Section S28; about 30 min)
run python make_figures_tables.py          # main and supplementary tables/figures
run python make_depth_spec.py              # depth specification (results_sim/depth_spec.csv)
run python make_v5_tables.py               # Tables S8, S10, S12; Fig. S2
run python make_learner_tables.py          # Tables S19, S20
run python run_v8_asymmetric.py            # amendment v8: asymmetric RNA/TCR shift (Section S30)
run python make_v8_tables.py               # Table S22 (needs results_real/amend_v8 for the real-data rows)
run python run_sim_annotation.py           # random annotation error (Section S31)
run python make_v16_tables.py              # Tables S23-S25 (S24 needs results_real/full/model_coefficients.csv)
FIGOUT="${FIGOUT:-../manuscript/figures}" run python make_main_figures.py   # Figs. 1-4 and 6 at print width
FIGOUT="${FIGOUT:-../manuscript/figures}" run python make_fig_closed.py    # Fig. 5 (closed-form computation)
# Real-data amendment v11 (needs the GEO/Zenodo inputs; see README):
#   CAWARE_DATA=<data dir> python run_v11.py && python make_v11_outputs.py
#   CAWARE_DATA=<data dir> python run_v12.py && python make_v12_tables.py
#   CAWARE_DATA=<data dir> python run_runtime_benchmark.py && python run_v25_resources.py
python -m pytest -q tests                  # unit and smoke tests
python verify_numbers.py "${1:-../manuscript/main.tex}"   # numbers quoted in the manuscript
sha256sum -c MANIFEST.sha256               # outputs identical to the published ones
