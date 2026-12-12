#!/bin/bash
# Additional experiments (feedback censoring, estimator accuracy, decoherence sensitivity,
# cutting non-inferiority). Needs results/theta.json, theta_tuned_utility.json and pg_weights.json.
set -e
cd "$(dirname "$0")"
P=python
echo "== exp16 $(date +%T)"; $P experiments/exp16_decoherence.py
echo "== exp15 $(date +%T)"; $P experiments/exp15_feedback_censoring.py
echo "== noninferiority $(date +%T)"; $P experiments/cut_noninferiority.py
echo "EXTRADONE $(date +%T)"
