"""Integration (smoke) tests on a synthetic cohort: the QC tool and the amendment-v5 analyses run end to end and
write their outputs. Slow (~2 min); skip with -m "not slow"."""
import json
import os
import subprocess
import sys

import pytest

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


@pytest.fixture(scope="module")
def mock(tmp_path_factory):
    d = tmp_path_factory.mktemp("mock")
    subprocess.run([sys.executable, os.path.join(HERE, "make_mock_inputs.py"), str(d)], check=True, cwd=HERE)
    return d


@pytest.mark.slow
def test_run_qc(mock, tmp_path):
    out = tmp_path / "qc"
    subprocess.run([sys.executable, "run_qc.py", "--dev-cells", f"{mock}/cells.csv.gz", "--dev-tcr", f"{mock}/tcr.csv.gz",
                    "--dev-labels", f"{mock}/labels.csv", "--new-cells", f"{mock}/cells.csv.gz", "--new-tcr",
                    f"{mock}/tcr.csv.gz", "--out", str(out), "--n-boot", "8", "--seeds", "1"], check=True, cwd=HERE)
    s = json.load(open(out / "qc_summary.json"))
    assert 0 < s["naive_min_fraction"] <= 1 and 0 < s["K1K2_min_fraction"] <= 1
    for f in ("qc_per_sample.csv", "qc_depth_curve.csv", "qc_feature_requirements.csv"):
        assert (out / f).exists()


@pytest.mark.slow
def test_run_amendment_v5(mock, tmp_path):
    out = tmp_path / "amend"
    subprocess.run([sys.executable, "run_amendment_v5.py", "--cells", f"{mock}/cells.csv.gz", "--tcr", f"{mock}/tcr.csv.gz",
                    "--labels", f"{mock}/labels.csv", "--out", str(out), "--n-boot", "8", "--repeats", "2"], check=True, cwd=HERE)
    s = json.load(open(out / "amendment_v5_summary.json"))
    assert "P1_confirmed" in s["A0_P1_gatekeeper"]
    for f in ("A1_annotation_control.csv", "A2_negative_controls.csv", "S1_biology_sensitivity.csv", "M8_compact_model.csv"):
        assert (out / f).exists()
