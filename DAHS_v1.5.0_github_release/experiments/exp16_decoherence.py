"""Exp 16: sensitivity of the policy ranking to the decoherence term of the ESP model.

The decoherence factor exp(-sum dur/T2) is scaled by dec_scale in {0, 0.5, 1, 2} everywhere
(simulator truth, published estimate and broker): 0 removes it, 2 doubles it. All policies keep
the weights tuned at the default model (dec_scale = 1); nothing is retuned. dec_scale = 1
repeats the default setting of Experiment 1 at load 1 and must reproduce it exactly.
Test seeds 1-20, 48 h, load 1.
    python experiments/exp16_decoherence.py -> results/exp16_decoherence.csv, results/exp16_decoherence.json
"""
import sys, json; from pathlib import Path; sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np, pandas as pd
from qcs.runner import run_grid, RES
from qcs.schedulers import NAMES
from qcs.stats import paired, holm
SEEDS = range(1, 21)
SCALES = (0.0, 0.5, 1.0, 2.0)

if __name__ == "__main__":
    names = NAMES + ["TUNED-UTILITY", "PG-LINEAR", "DAHS-NO-CORRECTION", "DAHS-NO-CUT"]
    df = run_grid(names, [dict(dec_scale=s) for s in SCALES], SEEDS, "exp16_decoherence")
    out = {}
    for s, g in df.groupby("dec_scale"):
        mean = g.groupby("scheduler").utility.mean().sort_values(ascending=False)
        piv = g.pivot(index="seed", columns="scheduler", values="utility")
        others = [n for n in NAMES + ["TUNED-UTILITY", "PG-LINEAR"] if n != "DAHS"]
        pr = {n: paired(piv["DAHS"], piv[n]) for n in others}
        ph = dict(zip(others, holm([pr[n][3] for n in others])))
        best_other = max(others, key=lambda n: mean[n])
        out[f"dec_scale_{s}"] = dict(
            ranking=[n for n in mean.index if n in others + ["DAHS"]],
            utility={n: float(mean[n]) for n in mean.index},
            mean_F={n: float(v) for n, v in g.groupby("scheduler").mean_F.mean().items()},
            mean_T_min={n: float(v) for n, v in g.groupby("scheduler").mean_T_min.mean().items()},
            dahs_minus={n: dict(diff=pr[n][0], lo=pr[n][1], hi=pr[n][2], p=pr[n][3], p_holm=ph[n]) for n in others},
            best_other=best_other,
            staleness_gain=paired(piv["DAHS"], piv["DAHS-NO-CORRECTION"])[:3],
            cutting_gain=paired(piv["DAHS"], piv["DAHS-NO-CUT"])[:3],
            cut_share_dahs=float(g[g.scheduler == "DAHS"].cut_share.mean()))
    (RES / "exp16_decoherence.json").write_text(json.dumps(out, indent=1))
    for k, v in out.items():
        print(k, "ranking:", v["ranking"][:4], "DAHS-best other:", round(v["dahs_minus"][v["best_other"]]["diff"], 4), v["best_other"])
