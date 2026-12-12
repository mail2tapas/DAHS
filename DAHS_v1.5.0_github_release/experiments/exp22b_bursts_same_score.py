"""Exp 22b (v1.5): under the burst patterns of Exp 22, the same-score pair of Exp 21 (PRED-AVERAGE vs PRED-STALENESS)
separates the effect of the ESP predictor from the different weights of FEEDBACK-UTILITY."""
import sys; from pathlib import Path; sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from qcs.runner import run_grid
from exp22_arrival_patterns import P
if __name__ == "__main__":
    run_grid(["PRED-AVERAGE", "PRED-STALENESS"], [dict(pattern=k, regret_log=True, **P[k]) for k in ("bursts", "heavy")],
             range(1, 21), "exp22b_bursts_same_score")
