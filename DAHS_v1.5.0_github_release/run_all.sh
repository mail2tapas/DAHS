#!/bin/bash
set -e
cd "$(dirname "$0")"
P=python
# Reproduces every scheduler result from the shipped cut model (results/cut_model.json).
# The reconstruction runs that calibrate this model (about 1.5 h) are rerun by run_cut_validation.sh.
# To check a rerun: cp -r results results_reference before running; the last step compares.
$P data/cut_cost.py library          # sub-experiment counts, q and the 9^q shot overhead
$P experiments/exp_cut_validation.py # circuit and device selection
$P experiments/cut_model_cv.py       # cross-validation, held-out runs, Holm tests, training-family model
$P experiments/tune.py --target dahs --gwo-seed 0 --out theta.json
$P experiments/tune.py --target dahs --gwo-seed 1 --out theta_gwo1.json
$P experiments/tune.py --target dahs --gwo-seed 2 --out theta_gwo2.json
$P experiments/tune.py --target tuned_utility --out theta_tuned_utility.json
$P experiments/tune.py --target feedback_utility --out theta_feedback_utility.json   # feedback-only comparator (v1.4)
$P experiments/tune.py --target dahs --w 0.03 --out theta_w0.03.json
$P experiments/tune.py --target dahs --w 0.1 --out theta_w0.1.json
$P experiments/tune.py --target dahs --algo-split train --out theta_algo_train.json
$P experiments/tune.py --target dahs --algo-split train --cut-model cut_model_trainfam.json --out theta_algo_train_strict.json
$P experiments/tune.py --target tuned_utility --algo-split train --out theta_tuned_utility_algo_train.json
$P experiments/train_pg.py
for e in exp1_main exp2_load exp3_drift exp4_ablation exp5_cutting exp6_breakeven exp6b_retuned exp7_feedback exp8_robustness exp10_generalization exp11_lambda exp12_feedback_cost exp13_cut_mismatch exp9_scalability; do
  echo "== $e $(date +%T)"; $P experiments/$e.py
done
$P experiments/exp10_generalization.py strict
$P experiments/exp10d_tuned_family_holdout.py   # TUNED-UTILITY tuned on the same training families
$P experiments/extra_stats.py
$P experiments/exp14_trec_sensitivity.py   # needs results/cut_model_verify.json (verify_cut_repeats.py)
$P experiments/exp17_rec_floor.py        # minimum reconstruction time 0.1, 1, 10 s (zero-cost region of Eq. 5)
$P experiments/exp18_eta_one.py           # eta = 1 with reconstruction time kept (isolates eta)
$P experiments/exp19_causal_calibration.py   # broker uses only calibration published at decision time
$P experiments/exp20_drift_mismatch.py      # v1.5: drift shapes the estimator does not assume (Table S6)
$P experiments/exp21_prediction_decision.py # v1.5: same score, different ESP predictors (Table 12)
$P experiments/exp22_arrival_patterns.py    # v1.5: arrival patterns from published IBM statistics (Table S8)
(cd experiments && $P exp22b_bursts_same_score.py)  # v1.5: same-score pair under bursts (Section 6.10)
$P experiments/exp15_feedback_censoring.py   # feedback censoring, estimator accuracy (Tables 14-15)
$P experiments/exp16_decoherence.py          # decoherence sensitivity (Table 16)
$P experiments/cut_noninferiority.py         # non-inferiority of cut execution (Section 6.5)
$P experiments/report.py > results/report.txt
$P make_figures.py
$P experiments/paper_headlines.py > results/paper_headlines.txt
$P experiments/perm_check.py                 # v1.5: permutation test vs Wilcoxon for every comparison
$P experiments/approx_audit.py               # v1.5: cap of Eq. (7) and small-error step of Eq. (9) (Online Resource 1, S6)
$P experiments/compare_results.py || true
echo ALLDONE
