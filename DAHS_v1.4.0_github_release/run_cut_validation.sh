#!/bin/bash
# Reruns the 70 reconstruction runs that calibrate the cut model (about 1.5 h on 2 cores) and refits it.
set -e
cd "$(dirname "$0")"
P=python
$P data/cut_cost.py library
$P experiments/exp_cut_validation.py
$P experiments/exp_cut_repeats.py
$P data/cut_cost.py fit
$P experiments/cut_model_cv.py
$P experiments/cut_noninferiority.py
echo CUTDONE
