"""Write a synthetic cohort in the run_real_data.py input format (pipeline test only; NOT real data)."""
import os, sys
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from caware.simulate import simulate_patient, GENES

EFF = float(os.environ.get("MOCK_EFFECT", "0.6"))


def main(out="mock_inputs", seed=3):
    rng = np.random.default_rng(seed)
    os.makedirs(out, exist_ok=True)
    resp = ["NR"] * 8 + ["R"] * 8 + ["LtR"] * 13
    cells, tcr, lab = [], [], []
    for i, r in enumerate(resp):
        y = int(r == "LtR")
        a, zeta, kap = rng.normal(EFF * y, 1), rng.normal(0.66 * EFF * y, 1), rng.normal(0.66 * EFF * y, 1)
        p = simulate_patient(rng, a, zeta, kap, y, confounded=True)
        pid = f"P{i+1}"
        # convert normalized z back to integer counts with a library size column
        L = np.full(len(p["z"]), 2500.0)
        counts = np.round(np.expm1(p["z"]) * L[:, None] / 1e4).astype(int)
        df = pd.DataFrame(counts, columns=GENES)
        df.insert(0, "nCount_RNA", L)
        df.insert(0, "cell_type", p["cell_types"])
        df.insert(0, "patient", pid)
        cells.append(df)
        tcr.append(pd.DataFrame({"patient": pid, "clonotype": p["clonotypes"]}))
        lab.append({"patient": pid, "response": r})
    lab.append({"patient": "P30", "response": "LtR"})  # labeled but without molecular data
    pd.concat(cells).to_csv(f"{out}/cells.csv.gz", index=False)
    pd.concat(tcr).to_csv(f"{out}/tcr.csv.gz", index=False)
    pd.DataFrame(lab).to_csv(f"{out}/labels.csv", index=False)

if __name__ == "__main__":
    main(*(sys.argv[1:2]))
