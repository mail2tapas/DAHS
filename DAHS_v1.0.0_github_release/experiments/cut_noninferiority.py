"""Non-inferiority of cut execution against whole-circuit execution (reconstruction runs).

Data: results/exp_cut_repeats.csv, 14 circuits x 5 sampling seeds (seeds 11-15).
Effect: d = Q_cut - Q_whole (reconstructed output quality, same circuit, device and sampling seed).
Margin: delta = 0.01 quality units (a loss of at most 1 point of output quality is treated as practically
negligible). It was fixed before this test was computed, but after the per-circuit results
(Table 8) were known, so the test is post hoc (exploratory), not prespecified.
Hypotheses: H0: mean d <= -delta vs H1: mean d > -delta, one-sided, 5% level; decision by the one-sample
t interval on the 14 circuit means; the percentile bootstrap (20,000 resamples) is a check only. Cut execution is non-inferior if the lower bound
of the one-sided 95% confidence interval (= lower limit of the two-sided 90% interval) of the
mean difference over circuits is above -delta.
Unit of analysis: the circuit (14 per-circuit mean differences); the run level (70 runs,
cluster bootstrap over circuits) is reported as a check.
    python experiments/cut_noninferiority.py  -> results/cut_noninferiority.json
"""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd
from scipy import stats
ROOT = Path(__file__).resolve().parents[1]; RES = ROOT / "results"
DELTA = 0.01
d = pd.read_csv(RES / "exp_cut_repeats.csv")
d["diff"] = d.q_cut - d.q_whole
pc = d.groupby(["algo", "width"]).agg(diff=("diff", "mean"), sd=("diff", "std"), n=("diff", "size"),
                                       q_whole=("q_whole", "mean"), q_cut=("q_cut", "mean")).reset_index()
x = pc["diff"].values; n = len(x); m = x.mean(); se = x.std(ddof=1) / np.sqrt(n)
t90 = stats.t.ppf(0.95, n - 1); t95 = stats.t.ppf(0.975, n - 1)
rng = np.random.default_rng(20261127)
boot = np.array([rng.choice(x, n).mean() for _ in range(20000)])
# per-circuit one-sided non-inferiority (5 seeds each)
pc["lo90"] = [r["diff"] - stats.t.ppf(0.95, r["n"] - 1) * r["sd"] / np.sqrt(r["n"]) for _, r in pc.iterrows()]
pc["noninf"] = pc["lo90"] > -DELTA
p_noninf = float(stats.t.sf((m + DELTA) / se, n - 1))           # H0: mean diff <= -delta
out = dict(
    delta=DELTA, n_circuits=n, n_runs=len(d),
    mean_q_whole=float(pc.q_whole.mean()), mean_q_cut=float(pc.q_cut.mean()),
    mean_diff=float(m), sd_diff_circuits=float(x.std(ddof=1)), median_diff=float(np.median(x)),
    ci95_t=[float(m - t95 * se), float(m + t95 * se)], ci90_t=[float(m - t90 * se), float(m + t90 * se)],
    ci95_boot=[float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))],
    lower90_boot=float(np.percentile(boot, 5)),
    p_noninferiority_t=p_noninf,
    noninferior_t=bool(m - t90 * se > -DELTA), noninferior_boot=bool(np.percentile(boot, 5) > -DELTA),
    p_superiority_t_two_sided=float(stats.ttest_1samp(x, 0).pvalue),
    wilcoxon_two_sided_p=float(stats.wilcoxon(x).pvalue),
    worst_circuit=pc.loc[pc["diff"].idxmin(), ["algo", "width", "diff"]].to_dict(),
    n_circuits_lower_bound_below_minus_delta=int((~pc.noninf).sum()),
    per_circuit=pc.round(5).to_dict(orient="records"))
(RES / "cut_noninferiority.json").write_text(json.dumps(out, indent=1, default=float))
print(json.dumps({k: v for k, v in out.items() if k != "per_circuit"}, indent=1, default=float))
print(pc[["algo", "width", "q_whole", "q_cut", "diff", "lo90", "noninf"]].round(4).to_string(index=False))
