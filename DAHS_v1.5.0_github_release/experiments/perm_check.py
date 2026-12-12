"""v1.5: compare the Wilcoxon signed-rank p-values used in the paper with a paired sign-flip permutation test of
the mean difference (the estimand of the reported confidence intervals), for every DAHS-vs-baseline comparison of
every experiment and for the DAHS-NO-CUT vs FEEDBACK-UTILITY comparisons, each with Holm's correction in the same
family. Reports how many significance decisions (alpha = 0.05) differ. No simulation is run."""
import sys, json; from pathlib import Path; sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np, pandas as pd
from qcs.runner import RES
from qcs.stats import holm, perm_p
from scipy.stats import wilcoxon
sys.path.insert(0, str(Path(__file__).resolve().parent)); import report as REP

def fam(d, ref, metrics):
    rows = []
    P = d.pivot_table(index="seed", columns="scheduler", values=metrics)
    for m in metrics:
        R = []
        for b in d.scheduler.unique():
            if b == ref or b not in P[m]: continue
            x = (P[m][b] - P[m][ref]).dropna().values
            pw = 1.0 if np.allclose(x, 0) else float(wilcoxon(x).pvalue)
            R.append(dict(baseline=b, metric=m, diff=x.mean(), p_wilcoxon=pw, p_perm=perm_p(x)))
        if not R: continue
        R = pd.DataFrame(R); R["holm_wilcoxon"] = holm(R.p_wilcoxon); R["holm_perm"] = holm(R.p_perm)
        rows.append(R)
    return pd.concat(rows) if rows else pd.DataFrame()

out = []
for name, key in REP.EXPS + [("exp20_drift_mismatch", "grp")]:
    try:
        d = REP.load(name) if name != "exp20_drift_mismatch" else pd.read_csv(RES / f"{name}.csv")
    except FileNotFoundError:
        continue
    if name == "exp20_drift_mismatch":
        d["grp"] = d.drift_shape + "_k" + d.kappa_max.astype(str)
    if "long_wait_share" not in d.columns: d["long_wait_share"] = np.nan
    M = [m for m in REP.M if d[m].notna().any()]
    groups = [(None, d)] if key is None else list(d.groupby(key))
    for g, x in groups:
        for ref, mets in (("DAHS", M), ("FEEDBACK-UTILITY", ["utility"])):
            if ref not in x.scheduler.values: continue
            if ref == "FEEDBACK-UTILITY":            # family of the paper's NO-CUT vs FEEDBACK comparison
                if "DAHS-NO-CUT" not in x.scheduler.values: continue
            R = fam(x, ref, mets)
            if R.empty: continue
            if ref == "FEEDBACK-UTILITY": R = R[R.baseline == "DAHS-NO-CUT"]
            R.insert(0, "experiment", name); R.insert(1, "group", g); R.insert(2, "reference", ref)
            out.append(R)
A = pd.concat(out, ignore_index=True)
A["sig_w"] = A.holm_wilcoxon < 0.05; A["sig_p"] = A.holm_perm < 0.05
A.to_csv(RES / "perm_check.csv", index=False)
dis = A[A.sig_w != A.sig_p]
s = dict(comparisons=int(len(A)), disagreements=int(len(dis)),
         utility_comparisons=int((A.metric == "utility").sum()),
         utility_disagreements=int(((A.metric == "utility") & (A.sig_w != A.sig_p)).sum()),
         disagreeing=dis[["experiment", "group", "reference", "baseline", "metric", "diff", "holm_wilcoxon", "holm_perm"]]
         .astype(str).to_dict("records"))
json.dump(s, open(RES / "perm_check.json", "w"), indent=1)
print({k: v for k, v in s.items() if k != "disagreeing"})
for r in s["disagreeing"]: print(r)
