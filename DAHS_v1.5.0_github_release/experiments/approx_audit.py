"""v1.5 audit (reviewer A1/A2). No result of the paper is changed.
A1: how often the cap of 0.5 on drift-adjusted error probabilities is active, in the predicted ESP of DAHS (Eq. 7)
    and in the true ESP of the simulator, at kappa_max = 1 and 2 (load 1, seeds 1-5, DAHS).
A2: element-level accuracy of ln(1 - mu*eps) ~ mu*ln(1 - eps) (Eq. 9) for the published errors of all eight devices
    (all simulated calibration days), and the share of elements outside eps <= 0.02."""
import sys, json, math; from pathlib import Path; sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
from dataclasses import replace
import qcs.sim as SIM, qcs.schedulers as SCH
from qcs.config import Config
from qcs.runner import load_theta, load_extra, RES

C = {"pred": [0, 0], "true": [0, 0]}          # [elements evaluated, elements capped]
_logs = SIM.esp_logs


def count(kind, fp, pub, mult):
    for key, idx in (("e1", "i1"), ("e2", "i2"), ("ro", "im")):
        ii = fp[idx]
        if not ii.size: continue
        m = mult[key][ii] if isinstance(mult, dict) else mult
        x = pub[key][ii] * m
        C[kind][0] += x.size; C[kind][1] += int((x > 0.5).sum())


def logs_true(fp, pub, tab, mult=1.0):
    if not (isinstance(mult, float) and mult == 1.0): count("true", fp, pub, mult)
    return _logs(fp, pub, tab, mult)


def esp_pred(fp, pub, tab, mult=1.0):
    count("pred", fp, pub, mult)
    g, dec = _logs(fp, pub, tab, mult); return math.exp(g + dec)


SIM.esp_logs = logs_true; SCH.esp_of = esp_pred
out = {"A1": {}, "A2": {}}
lib = SIM.load_library(); th = load_theta(); ex = load_extra()
for k in (1.0, 2.0):
    for c in C.values(): c[0] = c[1] = 0
    for seed in range(1, 6):
        SIM.Sim(replace(Config(), kappa_max=k), seed, SCH.make("DAHS", th, ex)(), lib).run()
    out["A1"][f"kappa{k}"] = {kind: dict(elements=c[0], capped=c[1], share=c[1] / max(c[0], 1)) for kind, c in C.items()}
# A2: published errors of every element on every simulated day (one seed per device draw)
eps = {"e1": [], "e2": [], "ro": []}
for seed in range(1, 6):                          # the calibrations seen in the A1 runs (seeds 1-5)
    for d in SIM.Sim(Config(), seed, SCH.make("DAHS", th, ex)(), lib).devs:
        for p in d.pub:
            for kk in eps: eps[kk].append(p[kk])
eps = {kk: np.concatenate(v) for kk, v in eps.items()}
allv = np.concatenate(list(eps.values()))
out["A2"]["share_above_0.02"] = {kk: float((v > 0.02).mean()) for kk, v in eps.items()} | {"all": float((allv > 0.02).mean())}
out["A2"]["median"] = {kk: float(np.median(v)) for kk, v in eps.items()}
for mu_name, mu in (("e^0.5", math.exp(0.5)), ("e^1", math.e), ("e^2", math.exp(2))):
    x = np.minimum(allv * mu, 0.5)
    exact = np.log1p(-x); approx = mu * np.log1p(-allv)
    rel = np.abs(approx - exact) / np.abs(exact)
    out["A2"][f"rel_err_mu_{mu_name}"] = dict(median=float(np.median(rel)), p95=float(np.percentile(rel, 95)),
                                            share_above_2pct=float((rel > 0.02).mean()))
json.dump(out, open(RES / "approx_audit.json", "w"), indent=1)
print(json.dumps(out, indent=1))
