"""Exp 17: sensitivity to the zero-cost region of the reconstruction-time fit.
The fitted line of Eq. (5) has r0 = -0.107 s, so after clipping at zero a cut job with fewer than
about 24,300 processed shots (s_j 9^q) is charged no reconstruction time. Here DAHS is rerun with a
minimum reconstruction time t_rec >= floor, applied to both the simulator and the broker:
floor = 0 (the paper's model), 0.10 s (the shortest measured reconstruction, Section 6.5),
1 s and 10 s (10x and 100x that value, stress settings). DAHS-NO-CUT does not depend on the floor.
Loads 0.5, 1 and 2, test seeds 1-20, same tuned weights (results/theta.json).
    python experiments/exp17_rec_floor.py      (~15 min on 2 cores)
      -> results/exp17_rec_floor.csv, results/exp17_rec_floor.json"""
import json, sys; from pathlib import Path; sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from qcs.runner import run_grid, RES
from qcs.stats import paired
FLOORS, LOADS, SEEDS = (0.0, 0.1, 1.0, 10.0), (0.5, 1.0, 2.0), range(1, 21)
if __name__ == "__main__":
    st = [dict(load=l, rec_floor_s=f) for f in FLOORS for l in LOADS]
    d1 = run_grid(["DAHS"], st, SEEDS, "exp17_rec_floor")
    d0 = run_grid(["DAHS-NO-CUT"], [dict(load=l, rec_floor_s=0.0) for l in LOADS], SEEDS, "exp17_rec_floor_nocut")
    out = {}
    for l in LOADS:
        nc = d0[d0.load == l].set_index("seed").utility.loc[list(SEEDS)]
        base = d1[(d1.load == l) & (d1.rec_floor_s == 0.0)].set_index("seed")
        o = dict(lowshot_share_of_cut_jobs=float(base.cut_lowshot_share.mean()))
        for f in FLOORS:
            x = d1[(d1.load == l) & (d1.rec_floor_s == f)].set_index("seed")
            u = x.utility.loc[list(SEEDS)]
            m, lo, hi, p = paired(u, nc); dm, dlo, dhi, dp = paired(u, base.utility.loc[list(SEEDS)])
            o[str(f)] = dict(utility=float(u.mean()), cut_share=float(x.cut_share.mean()),
                             cut_gain=dict(diff=m, lo=lo, hi=hi, p=p),
                             vs_floor0=dict(diff=dm, lo=dlo, hi=dhi, p=dp))
        out[str(l)] = o
    (RES / "exp17_rec_floor.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))
