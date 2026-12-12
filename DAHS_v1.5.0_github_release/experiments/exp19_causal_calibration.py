"""Exp 19: robustness of the results to the handling of calibration data.
All main experiments use the causal rule (Config.causal_cal = True, causal_age = "reset"): the broker uses only
calibration values published at decision time, and when a job's expected start falls after the device's next
recalibration (whose time is known, whose values are not) it carries the current values forward and counts the
age from that recalibration. This experiment reruns the policies that use the expected-start calibration with
  earlier   : causal_cal = False - the values of the next calibration are used (not available to a real broker)
  continue  : causal_cal = True, causal_age = "continue" - the known recalibration is ignored and the age keeps
              growing from the last published calibration
and compares them with the canonical results of Exp. 1 (loads), Exp. 3 (drift) and Exp. 4 (ablation). Seeds 1-20.
    python experiments/exp19_causal_calibration.py      (~40 min on 2 cores)
      -> results/exp19_<variant>_{load,ablation,drift}.csv, results/exp19_causal.json"""
import sys, json; from pathlib import Path; sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import pandas as pd
from qcs.runner import run_grid, RES
from qcs.stats import paired
SEEDS = list(range(1, 21))
VARIANTS = {"earlier": dict(causal_cal=False), "continue": dict(causal_cal=True, causal_age="continue")}


def u(df, n, **k):
    d = df[df.scheduler == n]
    for a, v in k.items():
        d = d[d[a] == v]
    return d.set_index("seed").utility.loc[SEEDS]


if __name__ == "__main__":
    e1, e3, e4 = (pd.read_csv(RES / f) for f in ("exp1_main.csv", "exp3_drift.csv", "exp4_ablation.csv"))
    out = {}
    for v, over in VARIANTS.items():
        L = run_grid(["DAHS", "TUNED-UTILITY"], [dict(load=l, **over) for l in (0.5, 1.0, 2.0)], SEEDS, f"exp19_{v}_load")
        A = run_grid(["DAHS-NO-CORRECTION", "DAHS-NO-CUT"], [dict(**over)], SEEDS, f"exp19_{v}_ablation")
        D = run_grid(["DAHS", "TUNED-UTILITY", "DAHS-NO-CORRECTION", "DAHS-ORACLE-DRIFT"],
                     [dict(kappa_max=k, **over) for k in (0.0, 1.0, 2.0)], SEEDS, f"exp19_{v}_drift")
        r = {"utility_change": {}}
        for l in (0.5, 1.0, 2.0):
            for n in ("DAHS", "TUNED-UTILITY"):
                r["utility_change"][f"load{l}_{n}"] = paired(u(L, n, load=l), u(e1, n, load=l))[0]
            r[f"load{l}_dahs_minus_tuned"] = paired(u(L, "DAHS", load=l), u(L, "TUNED-UTILITY", load=l))[0]
        for n in ("DAHS-NO-CORRECTION", "DAHS-NO-CUT"):
            r["utility_change"][f"ablation_{n}"] = paired(u(A, n), u(e4, n))[0]
        for k in (0.0, 1.0, 2.0):
            for n in ("DAHS", "TUNED-UTILITY", "DAHS-NO-CORRECTION", "DAHS-ORACLE-DRIFT"):
                r["utility_change"][f"kappa{k}_{n}"] = paired(u(D, n, kappa_max=k), u(e3, n, kappa_max=k))[0]
            r[f"kappa{k}_correction_gain"] = paired(u(D, "DAHS", kappa_max=k), u(D, "DAHS-NO-CORRECTION", kappa_max=k))[0]
        r["max_abs_change"] = max(abs(x) for x in r["utility_change"].values())
        out[v] = r
    c = {}
    for k in (0.0, 1.0, 2.0):
        c[f"kappa{k}_correction_gain"] = paired(u(e3, "DAHS", kappa_max=k), u(e3, "DAHS-NO-CORRECTION", kappa_max=k))[0]
    c["lookahead_share_range"] = [float(min(e1[e1.scheduler == "DAHS"].lookahead_share.min(), e3[e3.scheduler == "DAHS"].lookahead_share.min())),
                                  float(max(e1[e1.scheduler == "DAHS"].lookahead_share.max(), e3[e3.scheduler == "DAHS"].lookahead_share.max()))]
    c["lookahead_share_mean_range"] = [float(min(g.mean() for _, g in e1[e1.scheduler == "DAHS"].groupby("load").lookahead_share)),
                                       float(max(g.mean() for _, g in e1[e1.scheduler == "DAHS"].groupby("load").lookahead_share))]
    out["canonical"] = c
    (RES / "exp19_causal.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))
