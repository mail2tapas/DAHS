"""Exp 10d: symmetric circuit-family hold-out for the tuned baseline.

TUNED-UTILITY is tuned on the same eight training families as DAHS in Exp. 10a
(python experiments/tune.py --target tuned_utility --algo-split train
 --out theta_tuned_utility_algo_train.json) and evaluated on the eight held-out
families, so that both policies see exactly the same family split. Test seeds 1-20.
    python experiments/exp10d_tuned_family_holdout.py
      -> results/exp10d_tuned_family_holdout.csv, results/exp10d_tuned_family_holdout.json
"""
import json, os, sys
from dataclasses import replace
from multiprocessing import Pool
from pathlib import Path
import pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[1])); sys.path.insert(0, str(Path(__file__).resolve().parent))
from qcs.config import Config
from qcs.sim import Sim, load_library
from qcs import schedulers as S
from qcs.runner import RES
from qcs.stats import paired
from experiments_common import ALGO_TEST

SEEDS = range(1, 21)
TH = tuple(json.loads((RES / "theta_tuned_utility_algo_train.json").read_text())["theta"]) + (0.98, 0.0)


def one(seed):
    sch = S.DAHS(TH, correct=False, cut=False)     # same construction as TUNED-UTILITY in qcs/schedulers.py
    r = Sim(replace(Config(), algos=ALGO_TEST), seed, sch, load_library()).run()
    return dict(scheduler="TUNED-UTILITY (training families)", seed=seed,
                **{k: v for k, v in r.items() if not k.startswith("_") and not isinstance(v, (list, dict))})


if __name__ == "__main__":
    with Pool(os.cpu_count() or 2) as p:
        df = pd.DataFrame(p.map(one, SEEDS))
    df.to_csv(RES / "exp10d_tuned_family_holdout.csv", index=False)
    dahs = pd.read_csv(RES / "exp10a_algo_holdout_train.csv").set_index("seed").utility      # DAHS tuned on training families
    allf = pd.read_csv(RES / "exp10a_algo_holdout_all.csv")
    tun = df.set_index("seed").utility
    m, lo, hi, p = paired(dahs.loc[list(SEEDS)], tun.loc[list(SEEDS)])
    out = dict(theta_tuned_utility_train=list(TH[:2]), utility_tuned_train=float(tun.mean()),
               utility_dahs_train=float(dahs.mean()),
               utility_tuned_all=float(allf[allf.scheduler == "TUNED-UTILITY"].utility.mean()),
               dahs_minus_tuned_train=dict(diff=m, lo=lo, hi=hi, p=p))
    (RES / "exp10d_tuned_family_holdout.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))
