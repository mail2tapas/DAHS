"""Exp 21 (v1.5): does better prediction give better decisions? Four policies with the SAME DAHS score and no
cutting differ only in the ESP predictor: published calibration (PRED-PUBLISHED), per-device feedback averaging
(PRED-AVERAGE, decay rate of FEEDBACK-UTILITY), the staleness model (PRED-STALENESS = DAHS-NO-CUT) and the true
drift rate (PRED-ORACLE). For every measured job the predicted ESP of the chosen device is compared with its true ESP
at the actual start (prediction error), and the score of the chosen device is compared, under the true rate, with the
best device at that decision (regret, in utility units, using the broker's wait estimates)."""
import sys; from pathlib import Path; sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from qcs.runner import run_grid
if __name__ == "__main__":
    run_grid(["PRED-PUBLISHED", "PRED-AVERAGE", "PRED-STALENESS", "PRED-ORACLE"],
             [dict(kappa_max=k, fb_prob=p, regret_log=True) for k in (1.0, 2.0) for p in (1.0, 0.05)], range(1, 21),
             "exp21_prediction_decision")
