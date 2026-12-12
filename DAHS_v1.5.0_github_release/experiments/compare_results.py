"""Compare a rerun with the reference results.

    python experiments/compare_results.py [REFERENCE_DIR] [RESULTS_DIR]

Defaults: REFERENCE_DIR = results_reference/ (a copy of the shipped results/ made
before rerunning), RESULTS_DIR = results/. Every CSV and JSON file present in both
folders is compared value by value; rows are matched on their keys (scheduler, seed
and setting), not on file order. Columns and keys that hold wall-clock times
(decision times, tuning and reconstruction seconds) are skipped, because they
depend on the machine. All other values must agree to 1e-9.
"""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path(__file__).resolve().parents[1]
REF = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "results_reference"
NEW = Path(sys.argv[2]) if len(sys.argv) > 2 else ROOT / "results"
TOL = 1e-9
KEYS = ("scheduler", "seed", "load", "ext_load", "kappa_max", "fb_prob", "obs_sigma", "fb_delay_h", "fb_probe_cost",
        "model_err_sigma", "drift_shape", "rw_sigma", "w_t_per_min", "cut_model", "cut_model_file", "cut_eta_z",
        "cut_eff_true_delta", "w", "variant", "lam", "algo", "width", "algos", "exclude_devices", "fleet_factor",
        "dec_scale", "dev", "group", "baseline", "metric", "by", "bin")
TIMING = ("decision_ms", "decision_p99_ms", "seconds", "recon_s", "wall_s", "time_s")


def is_timing(name):
    return any(t in str(name) for t in TIMING)


def flat(o, pre=""):
    if isinstance(o, dict):
        for k, v in o.items():
            yield from flat(v, f"{pre}.{k}" if pre else str(k))
    elif isinstance(o, list):
        for i, v in enumerate(o):
            yield from flat(v, f"{pre}[{i}]")
    else:
        yield pre, o


def cmp_csv(a, b):
    A, B = pd.read_csv(a), pd.read_csv(b)
    if A.shape != B.shape or list(A.columns) != list(B.columns):
        return False, f"shape/columns differ {A.shape} vs {B.shape}", []
    k = [c for c in KEYS if c in A.columns]
    if k:
        A = A.sort_values(k, kind="stable").reset_index(drop=True)
        B = B.sort_values(k, kind="stable").reset_index(drop=True)
    worst, timing = 0.0, []
    for c in A.columns:
        x, y = A[c], B[c]
        if pd.api.types.is_numeric_dtype(x) and pd.api.types.is_numeric_dtype(y):
            if is_timing(c):
                timing.append(c); continue
            diff = np.abs(x.values.astype(float) - y.values.astype(float))
            d = float(np.nanmax(diff)) if len(x) and not np.isnan(diff).all() else 0.0
            if (x.isna() != y.isna()).any():
                d = float("inf")
            worst = max(worst, d)
        elif not (x.equals(y) or (x.astype(object).fillna("<NA>").astype(str) == y.astype(object).fillna("<NA>").astype(str)).all()):
            return False, f"column {c} differs", []
    return worst <= TOL, f"max abs diff {worst:.3g}", timing


def cmp_json(a, b):
    A, B = dict(flat(json.loads(a.read_text()))), dict(flat(json.loads(b.read_text())))
    if A.keys() != B.keys():
        return False, "keys differ", []
    worst, timing = 0.0, []
    for k in A:
        if is_timing(k):
            timing.append(k); continue
        x, y = A[k], B[k]
        if isinstance(x, (int, float)) and isinstance(y, (int, float)) and not isinstance(x, bool):
            if x != x and y != y: continue   # both NaN
            worst = max(worst, abs(float(x) - float(y)))
        elif x != y:
            return False, f"{k}: {x!r} vs {y!r}", []
    return worst <= TOL, f"max abs diff {worst:.3g}", timing


def main():
    if not REF.exists():
        print(f"no reference folder {REF}; copy results/ to results_reference/ before rerunning"); return 0
    files = sorted(p.name for p in REF.iterdir() if p.suffix in (".csv", ".json") and (NEW / p.name).exists())
    bad = 0
    for f in files:
        ok, msg, timing = (cmp_csv if f.endswith(".csv") else cmp_json)(REF / f, NEW / f)
        bad += not ok
        print(f"{'OK  ' if ok else 'DIFF'} {f:45s} {msg}" + (f"  (timing not compared: {len(timing)})" if timing else ""))
    print(f"\n{len(files) - bad} of {len(files)} files identical (timing fields excluded)")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
