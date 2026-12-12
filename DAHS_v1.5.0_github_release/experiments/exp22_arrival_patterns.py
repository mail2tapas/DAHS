"""Exp 22 (v1.5): background arrival patterns parameterised from published IBM Quantum statistics (NOT a trace
replay; no public per-job trace exists). "daynight": all devices share one day-night cycle of +/-30%, the range of
platform-wide arrival rates measured by Qonductor (1100-2050 jobs/h around ~1500); "bursts": plus platform-wide burst
episodes at 3x the rate (mean 30 min, every ~3.5 h; mean load preserved); "heavy": plus heavy-tailed background service
(coefficient of variation 3 instead of 1.5), reflecting the long-tailed queueing reported by Ravi et al. Weights are
not retuned."""
import sys; from pathlib import Path; sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from qcs.runner import run_grid
P = {"daynight": dict(ext_common_phase=True, diurnal_amp=0.30),
     "bursts": dict(ext_common_phase=True, diurnal_amp=0.30, burst_factor=3.0),
     "heavy": dict(ext_common_phase=True, diurnal_amp=0.30, burst_factor=3.0, ext_service_cv=3.0)}
if __name__ == "__main__":
    run_grid(["LEAST-BUSY", "BEST-FIDELITY", "GREEDY-UTILITY", "TUNED-UTILITY", "PG-LINEAR", "FEEDBACK-UTILITY",
              "DAHS-NO-CUT", "DAHS"], [dict(pattern=k, **v) for k, v in P.items()], range(1, 21), "exp22_arrival_patterns")
