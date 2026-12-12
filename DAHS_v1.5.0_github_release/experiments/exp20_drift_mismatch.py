"""Exp 20 (v1.5): drift-model mismatch. The true drift no longer follows the exponential-in-age form that the
DAHS estimator assumes: "sat" (front-loaded, levels off after a few hours), "step" (no drift, then a jump to the
24-h level at a random hour) and "elem" (only 30% of qubits/couplers drift, at 1/0.3 times the device rate, so the
drift a job sees depends on its gate footprint and the device-level feedback of one job transfers imperfectly to
another). The exponential case is Exp 3 (same seeds). Weights are not retuned."""
import sys; from pathlib import Path; sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from qcs.runner import run_grid
SEEDS = range(1, 21)
if __name__ == "__main__":
    run_grid(["GREEDY-UTILITY", "TUNED-UTILITY", "FEEDBACK-UTILITY", "DAHS-NO-CORRECTION", "DAHS-NO-CUT", "DAHS"],
             [dict(kappa_max=k, drift_shape=s) for s in ("sat", "step", "elem") for k in (1.0, 2.0)], SEEDS,
             "exp20_drift_mismatch")
