"""Exp 18: isolate the effect of the fitted cut efficiency eta.
The product proxy of Table 9 sets eta = 1 AND t_rec = 0 (and drops the range rule). Here only eta is set to 1
(cut_model="eta1"): the fitted reconstruction time of Eq. (5) and the range rule n_sub <= 432 are kept, for both the
simulator and the broker. DAHS and DAHS-NO-CUT, loads 0.5, 1 and 2, test seeds 1-20, same tuned weights.
Compared with the calibrated model (results/exp5_cutting.csv).
    python experiments/exp18_eta_one.py      (~5 min on 2 cores)
      -> results/exp18_eta_one.csv, results/exp18_eta_one.json"""
import json, sys; from pathlib import Path; sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import pandas as pd
from qcs.runner import run_grid, RES
from qcs.stats import paired
LOADS, SEEDS = (0.5, 1.0, 2.0), list(range(1, 21))
if __name__ == "__main__":
    d = run_grid(["DAHS", "DAHS-NO-CUT"], [dict(load=l, cut_model="eta1") for l in LOADS], SEEDS, "exp18_eta_one")
    c = pd.read_csv(RES / "exp5_cutting.csv")
    out = {}
    for l in LOADS:
        u = lambda df, n: df[(df.load == l) & (df.scheduler == n)].set_index("seed").utility.loc[SEEDS]
        s = lambda df: float(df[(df.load == l) & (df.scheduler == "DAHS")].cut_share.mean())
        g1 = paired(u(d, "DAHS"), u(d, "DAHS-NO-CUT")); gc = paired(u(c, "DAHS"), u(c, "DAHS-NO-CUT"))
        dv = paired(u(d, "DAHS"), u(c, "DAHS"))
        out[str(l)] = dict(utility_eta1=float(u(d, "DAHS").mean()), utility_calibrated=float(u(c, "DAHS").mean()),
                           nocut_identical=bool((u(d, "DAHS-NO-CUT") - u(c, "DAHS-NO-CUT")).abs().max() < 1e-12),
                           cut_share_eta1=s(d), cut_share_calibrated=s(c),
                           gain_eta1=dict(zip(("diff", "lo", "hi", "p"), g1)), gain_calibrated=dict(zip(("diff", "lo", "hi", "p"), gc)),
                           eta1_minus_calibrated=dict(zip(("diff", "lo", "hi", "p"), dv)))
    (RES / "exp18_eta_one.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))
