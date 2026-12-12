"""Exp 15: censoring of the fidelity feedback and accuracy of the staleness estimator.

The simulator caps each observation F_obs = F * exp(sigma_obs * xi) at 1 (a measured success
rate cannot exceed 1); safeguard (i) requires 0 < F_obs < 1 and safeguard (ii) discards r <= 0.
Both remove observations whose noise is positive, so the retained observations can be biased.
This experiment
  (a) counts the observations removed by each safeguard,
  (b) measures the bias of the retained observations against the true log multiplier, by
      true ESP level and by |g_pub| (circuit depth times error),
  (c) compares the default estimator with a bounded variant (r <= 0 kept at the lower clip,
      DAHS-WINSOR) and a censoring-free variant (weighted least squares on r without logarithm
      or discarding, DAHS-RATIO), with the true rates (DAHS-ORACLE-DRIFT) and no correction,
  (d) records, for F3, the final and time-averaged error of the learned rate per device and the
      error of the ESP prediction of every placed job against calibration age and |g_pub|.
All variants use the tuned DAHS weights (results/theta.json); nothing is retuned.
Settings: kappa_max in {1, 2} x sigma_obs in {0.05, 0.2}; test seeds 1-20; 48 h; load 1.
    python experiments/exp15_feedback_censoring.py
      -> results/exp15_censoring_runs.csv       one row per variant, setting and seed
         results/exp15_censoring_devices.csv    one row per device, variant, setting and seed
         results/exp15_obs_bins.csv             observation-level bias by ESP level and |g_pub| (DAHS)
         results/exp15_pred_bins.csv            ESP prediction error by age and |g_pub| (DAHS, oracle, static)
         results/exp15_censoring.json           summary
"""
import json, math, os, sys, time
from dataclasses import replace
from multiprocessing import Pool
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from qcs.config import Config
from qcs.sim import Sim, load_library
from qcs import schedulers as S
from qcs.runner import load_theta, load_extra, RES
from qcs.stats import paired

SEEDS = range(1, 21)
VARIANTS = ["DAHS", "DAHS-WINSOR", "DAHS-RATIO", "DAHS-ORACLE-DRIFT", "DAHS-NO-CORRECTION"]
SETTINGS = [dict(kappa_max=k, obs_sigma=s) for k in (1.0, 2.0) for s in (0.05, 0.2)]
WARM_H = 6.0   # time-averaged rate error is measured after the first 6 hours


def one(args):
    name, st, seed, th = args
    cfg = replace(Config(), fb_log=True, **st)
    sim = Sim(cfg, seed, S.make(name, th, load_extra())(), load_library())
    r = sim.run()
    fb = pd.DataFrame(sim.fblog, columns=["t", "dev", "age", "g_pub", "dec", "obs", "obs_raw", "f_true",
                                          "log_mult", "status", "k_hat", "kappa"])
    row = dict(scheduler=name, seed=seed, **st, utility=r["utility"], mean_F=r["mean_F"], mean_T_min=r["mean_T_min"],
               n_fb=len(fb))
    for k in ("used", "drop_i", "drop_ii", "clip_iii", "winsor", "unused"):
        row[f"frac_{k}"] = float((fb.status == k).mean()) if len(fb) else 0.0
    row["frac_capped"] = float((fb.obs_raw >= 1).mean()) if len(fb) else 0.0
    devs = []
    kt = np.array([d.kappa for d in sim.devs])
    kh_end = np.array([sim.sched.k_hat(sim, i) for i in range(len(sim.devs))])
    for i, d in enumerate(sim.devs):
        f = fb[(fb.dev == i) & (fb.t >= WARM_H * 3600)]
        devs.append(dict(scheduler=name, seed=seed, **st, dev=d.key, kappa=kt[i], k_hat_end=kh_end[i],
                         err_end=kh_end[i] - kt[i], mae_time=float((f.k_hat - f.kappa).abs().mean()) if len(f) else np.nan,
                         n_fb=int((fb.dev == i).sum()),
                         frac_drop=float(fb[fb.dev == i].status.isin(["drop_i", "drop_ii"]).mean()) if (fb.dev == i).any() else np.nan))
    obs = pred = None
    if name in ("DAHS", "DAHS-ORACLE-DRIFT") and len(fb):
        x = fb.copy()
        x["r"] = (np.log(x.obs) - x.dec) / x.g_pub
        x["y_true"] = x.log_mult
        if name == "DAHS":
            obs = x[["status", "f_true", "g_pub", "dec", "r", "y_true", "obs_raw"]].assign(**st, seed=seed)
        p = pd.DataFrame(sim.predlog, columns=["dev", "age", "g_pub", "dec", "f_true", "f_static", "f_pred",
                                               "log_mult", "k_hat", "kappa"])
        pred = p.assign(scheduler=name, seed=seed, **st)
    return row, devs, obs, pred


def bins_obs(o):
    o = o.copy()
    o["esp_bin"] = pd.cut(o.f_true, [0, 0.5, 0.8, 0.9, 0.95, 0.98, 1.0])
    o["g_bin"] = pd.cut(-o.g_pub, [0, 0.02, 0.05, 0.1, 0.2, 0.5, 1, 100])
    o["kept"] = o.status.isin(["used", "clip_iii"])
    o["y"] = np.where(o.r > 0, np.log(np.clip(o.r, 1e-300, None)), np.nan)
    o["y_clip"] = np.clip(o.y, -1, 3)
    # small-error step of Eq. (9): noiseless ratio r0 = G(mu*eps)/G_pub against the true multiplier mu
    o["approx_err"] = ((np.log(o.f_true) - o.dec) / o.g_pub) / np.exp(o.y_true) - 1.0
    out = []
    for by in ("esp_bin", "g_bin"):
        for (k, s, b), g in o.groupby(["kappa_max", "obs_sigma", by], observed=True):
            kept = g[g.kept]
            out.append(dict(by=by, bin=str(b), kappa_max=k, obs_sigma=s, n=len(g),
                            frac_capped=float((g.obs_raw >= 1).mean()),
                            frac_dropped=float(g.status.isin(["drop_i", "drop_ii"]).mean()),
                            bias_kept=float((kept.y_clip - kept.y_true).mean()) if len(kept) else np.nan,
                            bias_r_all=float((g.r - np.exp(g.y_true)).mean()),
                            approx_err_mean=float(g.approx_err.mean()), approx_err_p95=float(g.approx_err.abs().quantile(0.95))))
    for (k, s), g in o.groupby(["kappa_max", "obs_sigma"]):
        out.append(dict(by="all", bin="all", kappa_max=k, obs_sigma=s, n=len(g),
                        frac_capped=float((g.obs_raw >= 1).mean()),
                        frac_dropped=float(g.status.isin(["drop_i", "drop_ii"]).mean()),
                        bias_kept=float((g[g.kept].y_clip - g[g.kept].y_true).mean()),
                        bias_r_all=float((g.r - np.exp(g.y_true)).mean()),
                        approx_err_mean=float(g.approx_err.mean()), approx_err_p95=float(g.approx_err.abs().quantile(0.95)),
                        approx_err_max=float(g.approx_err.abs().max())))
    return pd.DataFrame(out)


def bins_pred(p):
    p = p.copy()
    p["age_bin"] = pd.cut(p.age, [0, 4, 8, 12, 16, 20, 24.0001])
    p["g_bin"] = pd.cut(-p.g_pub, [0, 0.05, 0.1, 0.2, 0.5, 1, 100])
    rows = []
    for by in ("age_bin", "g_bin"):
        for (sch, k, s, b), g in p.groupby(["scheduler", "kappa_max", "obs_sigma", by], observed=True):
            rows.append(dict(by=by, bin=str(b), scheduler=sch, kappa_max=k, obs_sigma=s, n=len(g),
                             mae_esp_pred=float((g.f_pred - g.f_true).abs().mean()),
                             mae_esp_static=float((g.f_static - g.f_true).abs().mean()),
                             mae_logmult=float((g.k_hat * g.age / 24 - g.log_mult).abs().mean())))
    return pd.DataFrame(rows)


def main():
    th = load_theta()
    tasks = [(n, st, sd, th) for st in SETTINGS for n in VARIANTS for sd in SEEDS]
    t0 = time.time(); rows, devs, obs, pred = [], [], [], []
    with Pool(os.cpu_count() or 2) as pool:
        for i, (r, d, o, p) in enumerate(pool.imap_unordered(one, tasks, chunksize=1)):
            rows.append(r); devs += d
            if o is not None: obs.append(o)
            if p is not None: pred.append(p)
            if (i + 1) % 40 == 0: print(f"  {i+1}/{len(tasks)} runs ({time.time()-t0:.0f}s)", flush=True)
    R = pd.DataFrame(rows).sort_values(["kappa_max", "obs_sigma", "scheduler", "seed"])
    D = pd.DataFrame(devs).sort_values(["kappa_max", "obs_sigma", "scheduler", "seed", "dev"])
    O = bins_obs(pd.concat(obs)); P = bins_pred(pd.concat(pred))
    R.to_csv(RES / "exp15_censoring_runs.csv", index=False); D.to_csv(RES / "exp15_censoring_devices.csv", index=False)
    O.to_csv(RES / "exp15_obs_bins.csv", index=False); P.to_csv(RES / "exp15_pred_bins.csv", index=False)
    summ = {}
    for (k, s), g in R.groupby(["kappa_max", "obs_sigma"]):
        key = f"kappa{k}_sigma{s}"; e = {}
        piv = g.pivot(index="seed", columns="scheduler", values="utility")
        dd = D[(D.kappa_max == k) & (D.obs_sigma == s)]
        for n in VARIANTS:
            gn = g[g.scheduler == n]; dn = dd[dd.scheduler == n]
            e[n] = dict(utility=float(gn.utility.mean()),
                        frac_drop_i=float(gn.frac_drop_i.mean()), frac_drop_ii=float(gn.frac_drop_ii.mean()),
                        frac_capped=float(gn.frac_capped.mean()), frac_clip_iii=float(gn.frac_clip_iii.mean()),
                        frac_winsor=float(gn.frac_winsor.mean()),
                        kappa_bias_end=float(dn.err_end.mean()), kappa_mae_end=float(dn.err_end.abs().mean()),
                        kappa_corr_end=float(np.corrcoef(dn.k_hat_end, dn.kappa)[0, 1]) if dn.k_hat_end.std() > 0 else None,
                        kappa_mae_time=float(dn.mae_time.mean()))
            if n != "DAHS":
                m, lo, hi, p = paired(piv[n], piv["DAHS"]); e[n]["vs_DAHS"] = dict(diff=m, lo=lo, hi=hi, p=p)
        summ[key] = e
    (RES / "exp15_censoring.json").write_text(json.dumps(summ, indent=1))
    print(json.dumps(summ, indent=1)); print(f"done in {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
