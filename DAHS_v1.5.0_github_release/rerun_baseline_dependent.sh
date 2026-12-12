#!/bin/bash
# Reruns the experiments whose tables contain TUNED-UTILITY or PG-LINEAR, with the regenerated
# results/theta_tuned_utility.json and results/pg_weights.json, then the report and the figures.
set -e
cd "$(dirname "$0")"
P=python
for e in exp1_main exp2_load exp3_drift exp6_breakeven exp8_robustness exp10_generalization exp9_scalability; do
  echo "== $e $(date +%T)"; $P experiments/$e.py
done
$P experiments/report.py > results/report.txt
$P make_figures.py
echo BASEDONE $(date +%T)
