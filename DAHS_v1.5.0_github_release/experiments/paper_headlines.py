"""Recompute the headline numbers of the paper (release v1.5) from the shipped result files.

Usage:  python experiments/paper_headlines.py            (prints every value)
        python experiments/paper_headlines.py paper.txt  (also checks that each value appears in a text export
                                                          of the manuscript, e.g. pandoc -t plain paper.docx)
Needs only results/*.csv and results/exp19_causal.json; runs in a few seconds.
"""
import os, sys, json
import pandas as pd
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from qcs.stats import paired

R = os.path.join(os.path.dirname(__file__), "..", "results") + os.sep
m4 = lambda x: "0.0000" if abs(x) < 0.00005 else f"{x:.4f}".replace("-", "−")
ci4 = lambda t: f"{m4(t[0])} [{m4(t[1])}, {m4(t[2])}]"
ci3 = lambda t: f"{t[0]:.3f} [{t[1]:.3f}, {t[2]:.3f}]"


def P(df, a, b, **f):
    for k, v in f.items():
        df = df[df[k] == v]
    p = df.pivot_table(index="seed", columns="scheduler", values="utility")
    return paired(p[a], p[b])


e1 = pd.read_csv(R + "exp1_main.csv"); e2 = pd.read_csv(R + "exp2_load.csv")
e3 = pd.read_csv(R + "exp3_drift.csv"); e7 = pd.read_csv(R + "exp7_feedback.csv")
L1 = e1[e1.load == 1.0]; L2 = e1[e1.load == 2.0]; mm = L1.groupby("scheduler").mean(numeric_only=True)
H = []          # (label, value as written in the paper, text check?)
for nm, df, col, n in (("broker load", e1, "load", 11), ("background load", e2, "ext_load", 7)):
    for l, g in df.groupby(col):
        u = g.groupby("scheduler").utility.mean()
        H.append((f"best of {len(u)} policies at {nm} {l:g}", u.idxmax(), False))
H += [
    ("Table 5: DAHS − TUNED-UTILITY, load 1 [95% CI]", ci3(P(L1, "DAHS", "TUNED-UTILITY")), True),
    ("FEEDBACK-UTILITY − TUNED-UTILITY, load 1", m4(P(L1, "FEEDBACK-UTILITY", "TUNED-UTILITY")[0]), True),
    ("DAHS-NO-CUT − FEEDBACK-UTILITY, default", ci4(P(L1, "DAHS-NO-CUT", "FEEDBACK-UTILITY")), True),
    ("cutting contribution DAHS − DAHS-NO-CUT", ci4(P(L1, "DAHS", "DAHS-NO-CUT")), True),
    ("DAHS − FEEDBACK-UTILITY, load 1", ci4(P(L1, "DAHS", "FEEDBACK-UTILITY")), True),
    ("DAHS-NO-CUT − FEEDBACK-UTILITY, kappa_max 2", ci4(P(e3, "DAHS-NO-CUT", "FEEDBACK-UTILITY", kappa_max=2.0)), True),
    ("staleness correction DAHS − NO-CORRECTION, kappa_max 2", ci4(P(e3, "DAHS", "DAHS-NO-CORRECTION", kappa_max=2.0)), True),
]
g_fb = P(e3, "FEEDBACK-UTILITY", "TUNED-UTILITY", kappa_max=2.0)[0]
g_nc = P(e3, "DAHS-NO-CUT", "TUNED-UTILITY", kappa_max=2.0)[0]
sp = e7[(e7.kappa_max == 2.0) & (e7.obs_sigma == 0.05) & (e7.fb_prob == 0.05)]
j = json.load(open(R + "exp19_causal.json"))
H += [
    ("FEEDBACK-UTILITY − TUNED-UTILITY, kappa_max 2", m4(g_fb), True),
    ("feedback share of the no-cut gain, kappa_max 2", f"{100 * g_fb / g_nc:.0f}%", True),
    ("DAHS-NO-CUT − FEEDBACK-UTILITY, load 2", m4(P(L2, "DAHS-NO-CUT", "FEEDBACK-UTILITY")[0]), True),
    ("DAHS-NO-CUT − FEEDBACK-UTILITY, feedback on 5% of jobs", ci4(P(sp, "DAHS-NO-CUT", "FEEDBACK-UTILITY")), True),
    ("DAHS cut share, load 1", f"{100 * mm.loc['DAHS', 'cut_share']:.1f}%", True),
    ("waits > 10 min, DAHS vs GREEDY-UTILITY", f"{100 * mm.loc['DAHS', 'long_wait_share']:.1f}% against "
     f"{100 * mm.loc['GREEDY-UTILITY', 'long_wait_share']:.1f}%", True),
    ("waits > 10 min, BEST-FIDELITY", f"{100 * mm.loc['BEST-FIDELITY', 'long_wait_share']:.0f}% of jobs waiting", True),
    ("mean turnaround BEST-FIDELITY → DAHS", f"from {mm.loc['BEST-FIDELITY', 'mean_T_min']:.1f} to "
     f"{mm.loc['DAHS', 'mean_T_min']:.1f} min", True),
    ("ESP cost vs BEST-FIDELITY", f"{100 * (mm.loc['BEST-FIDELITY', 'mean_F'] - mm.loc['DAHS', 'mean_F']):.1f} percentage points", True),
    ("mean turnaround gain vs GREEDY-UTILITY", f"{mm.loc['GREEDY-UTILITY', 'mean_T_min'] - mm.loc['DAHS', 'mean_T_min']:.2f} min shorter", True),
    ("P95 turnaround gain vs GREEDY-UTILITY", f"{mm.loc['GREEDY-UTILITY', 'p95_T_min'] - mm.loc['DAHS', 'p95_T_min']:.1f} min shorter", True),
    ("Table 5/6 mean utility, FEEDBACK-UTILITY", f"{mm.loc['FEEDBACK-UTILITY', 'utility']:.4f}", True),
    ("Table 5/6 mean utility, DAHS-NO-CUT", f"{mm.loc['DAHS-NO-CUT', 'utility']:.4f}", True),
    ("Exp 19: correction gain at kappa_max 2, causal rule", f"{j['canonical']['kappa2.0_correction_gain']:.5f}", True),
    ("mean decision time of DAHS, load 1", f"{L1[L1.scheduler == 'DAHS'].decision_ms.mean():.2f} ms", True),
]
text = open(sys.argv[1], encoding="utf-8").read() if len(sys.argv) > 1 else None
ok = 0
for label, val, intext in H:
    mark = ""
    if not intext:
        good = val == "DAHS"; mark = "OK  " if good else "FAIL"
    elif text is not None:
        good = val in text; mark = "OK  " if good else "MISS"
    else:
        good = True
    ok += good
    print(f"{mark}{label:58s} {val}")
print(f"\n{ok} of {len(H)} headline values {'matched' if text is not None else 'computed'}")
