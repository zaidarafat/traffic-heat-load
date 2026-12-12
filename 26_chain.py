"""Paper 2, step 7 (RQ4): traffic-to-heat chain. Do defects of synthetic traffic propagate to heat load?

    python 26_chain.py                  # development services
    python 26_chain.py --split 1        # confirmation services

Pre-specified 17 Nov 2026, with the heat generators frozen (HYBRID v3 and REG-fGn):
  traffic    the request traffic of each service on the test day is replaced by synthetic traffic from
             the classical generators of Paper 1, fitted on the service's training traffic (log scale,
             minute-of-day profile from the two training days): T-IID (bootstrap of values), T-SEAS-IID
             (profile + i.i.d. residual), T-SEAS-AR1 (profile + AR(1) residual), T-SEAS-fGn (profile + fGn
             residual with the Hurst exponent of the training residual), and T-REAL (real traffic);
             3 traffic replicates per service; the hour before the test day stays real;
  heat       the frozen heat generators produce one CPU series per traffic replicate;
  tests      traffic adequacy: calibrated test with criteria KS, W1, ACF, H, PEAK and PROF of the traffic
             against the real test-day traffic (null: real days 1 and 2 of every service, leave-one-out);
             heat adequacy: the calibrated test of 24_service_eval.py against the real test-day CPU;
             thermal: share of racks (20 services) that exceed 27 deg C when cooling is sized on the
             chain's heat (idle fraction 0.4) and the real heat is applied.
Output: results/<tag>/chain/summary_chain.txt, chain_by_traffic.csv, rows.csv
"""
import argparse
import copy
import os
import sys
import time
import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from heatgen.data import Services, DAY, WARM
from heatgen.criteria import CRITERIA, describe, errors, pval, _acf, ACF_LAGS
from heatgen import classical
from heatgen.thermal import simulate, rack_heat, LIMIT, RACK
from trafficfid.estimators import hurst_dfa, hill
from trafficfid.generators import fgn

TRAFFIC = ["T-REAL", "T-IID", "T-SEAS-IID", "T-SEAS-AR1", "T-SEAS-fGn"]
HEAT = ["HYBRID", "REG-fGn"]
TCRIT = ["KS", "W1", "ACF", "H", "PEAK", "PROF"]
REPS = 3


def profile(x_train):
    p = x_train.reshape(-1, DAY).mean(0)
    k = np.ones(15) / 15
    return np.convolve(np.r_[p[-7:], p, p[:7]], k, "valid")


def traffic(name, S, i, rng):
    xt = S.x[i, :S.train]
    if name == "T-REAL":
        return S.x[i, S.train:S.train + DAY].copy()
    if name == "T-IID":
        return rng.choice(xt, DAY)
    p = profile(xt)
    e = xt - np.tile(p, S.train // DAY)
    if name == "T-SEAS-IID":
        return p + rng.choice(e, DAY)
    if name == "T-SEAS-AR1":
        phi = float(np.clip(np.corrcoef(e[:-1], e[1:])[0, 1], 0, 0.999))
        g = np.zeros(DAY); g[0] = rng.standard_normal()
        for t in range(1, DAY):
            g[t] = phi * g[t - 1] + np.sqrt(1 - phi ** 2) * rng.standard_normal()
    else:
        g = fgn(DAY, float(np.clip(hurst_dfa(e), 0.5, 0.98)), rng)
    g = (g - g.mean()) / (g.std() + 1e-12)
    return p + np.quantile(e, stats.norm.cdf(g))


def tstats(xday, p, req):
    r = xday - p
    return {"req": req, "acf": _acf(r, ACF_LAGS), "H": hurst_dfa(r), "q999": np.quantile(req, 0.999),
            "prof": xday.reshape(24, 60).mean(1)}


def terrors(c, ref):
    sd = ref["req"].std() + 1e-12
    return {"KS": stats.ks_2samp(c["req"], ref["req"]).statistic,
            "W1": stats.wasserstein_distance(c["req"], ref["req"]) / sd,
            "ACF": float(np.mean(np.abs(c["acf"] - ref["acf"]))), "H": abs(c["H"] - ref["H"]),
            "PEAK": abs(np.log((c["q999"] + 1e-12) / (ref["q999"] + 1e-12))),
            "PROF": float(np.mean(np.abs(c["prof"] - ref["prof"])))}


def calibrated(pool, cand, crits, key="service"):
    nulls = {c: pool[c].to_numpy() for c in crits}
    src = pool[key].to_numpy()

    def pv(row):
        keep = src != row[key]
        return min(pval(row[c], nulls[c][keep]) for c in crits)
    mp = np.array([pv(r) for _, r in pool.iterrows()])
    ok = [t for t in np.unique(mp) if np.mean(mp <= t) <= 0.05]
    thr = float(max(ok)) if ok else 0.0
    return np.array([pv(r) > thr for _, r in cand.iterrows()]), thr, float(np.mean(mp <= thr))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/p2_services.npz")
    ap.add_argument("--split", type=int, default=0)
    ap.add_argument("--mode", choices=["quick", "full"], default="full")
    ap.add_argument("--max_units", type=int, default=0)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--tag", default=None, help="results folder (rolling-origin replication, 17 Nov 2026)")
    a = ap.parse_args()
    tag = a.tag or ("services" + ("_conf" if a.split else "") + ("_quick" if a.mode == "quick" else ""))
    out = os.path.join("results", tag, "chain")
    os.makedirs(out, exist_ok=True)
    S = Services(a.data, a.split, a.max_units)
    import torch
    from heatgen import neural
    dev = ("cuda" if torch.cuda.is_available() else "cpu") if a.device == "auto" else a.device
    t0 = time.time()
    print(f"=== {time.ctime()}  {S.n} services; training the frozen HYBRID networks on {dev}")
    st = neural.STEPS[a.mode]["HYBRID"]
    cov0 = neural.covariates(S)
    A = neural.train_hybrid(S, cov0, st, dev, 0, t_lo=WARM, t_hi=DAY)
    B = neural.train_hybrid(S, cov0, st, dev, 1, t_lo=DAY, t_hi=S.train)

    # synthetic traffic: x of the test day replaced, one service set per (generator, replicate)
    heat = {}
    traf = {}
    for g in TRAFFIC:
        for r in range(REPS if g != "T-REAL" else 1):
            S2 = copy.copy(S); S2.x = S.x.copy()
            for i in range(S.n):
                S2.x[i, S.train:S.train + DAY] = traffic(g, S, i, np.random.default_rng([i, r, TRAFFIC.index(g), 3]))
            traf[(g, r)] = S2.x[:, S.train:S.train + DAY].copy()
            cov = neural.covariates(S2)
            heat[("HYBRID", g, r)] = np.stack([S.to_cpu(y, i) for i, y in enumerate(neural.sample_hybrid((A, B), S2, cov, 1, dev, seed=r)[:, 0])])
            heat[("REG-fGn", g, r)] = np.stack([S.to_cpu(classical.generate("REG-fGn", S2, i, 1, np.random.default_rng([i, r, 5]))[0], i)
                                                for i in range(S.n)])
        print(f"  traffic {g}: done, {(time.time() - t0) / 60:.1f} min", flush=True)

    tpool, tcand, hpool, hcand = [], [], [], []
    for i in range(S.n):
        rng = np.random.default_rng([11, i])
        p = profile(S.x[i, :S.train])
        reqday = lambda x: np.exp(x * S.sx[i, 0] + S.mx[i, 0]) - S.er[i, 0]
        tref = tstats(S.x[i, S.train:S.train + DAY], p, S.R[i, S.train:S.train + DAY])
        href = describe(S.C[i, S.train:S.train + DAY], S.x[i], S.train, S.ec[i, 0])
        for d, s0 in ((1, WARM), (2, DAY)):
            tpool.append({"service": i, **terrors(tstats(S.x[i, s0:s0 + DAY], p, S.R[i, s0:s0 + DAY]), tref)})
            hpool.append({"service": i, **errors(describe(S.C[i, s0:s0 + DAY], S.x[i], s0, S.ec[i, 0]), href, rng)})
        for (g, r), X in traf.items():
            tcand.append({"service": i, "traffic": g, "rep": r, **terrors(tstats(X[i], p, reqday(X[i])), tref)})
            xfull = S.x[i].copy(); xfull[S.train:S.train + DAY] = X[i]
            for h in HEAT:
                y = heat[(h, g, r)][i]
                hcand.append({"service": i, "traffic": g, "rep": r, "heat": h,
                              **errors(describe(y, xfull, S.train, S.ec[i, 0]), href, rng),
                              "q999_ratio": np.quantile(y, 0.999) / np.quantile(S.C[i, S.train:S.train + DAY], 0.999)})
        if i % 100 == 99 or i == S.n - 1:
            print(f"  service {i + 1}/{S.n}, {(time.time() - t0) / 60:.1f} min", flush=True)
    TP, TC, HP, HC = map(pd.DataFrame, (tpool, tcand, hpool, hcand))
    TC["accept_traffic"], tthr, tself = calibrated(TP, TC, TCRIT)
    HC["accept_heat"], hthr, hself = calibrated(HP, HC, CRITERIA)

    # thermal: racks of 20 services, capacity sized on the chain's heat, real heat applied
    mean_cpu = S.C[:, :S.train].mean(1)
    trows = []
    for k in range(S.n // RACK):
        idx = np.arange(k * RACK, (k + 1) * RACK)
        real = rack_heat(S.C[idx, S.train:S.train + DAY], mean_cpu[idx]); sc = real.mean(); real_n = real / sc
        for (h, g, r), Y in heat.items():
            cap = np.quantile(rack_heat(Y[idx], mean_cpu[idx]) / sc, 0.999)
            T = simulate(real_n, cap)
            trows.append({"rack": k, "heat": h, "traffic": g, "rep": r, "overheated": (T > LIMIT).any(),
                          "sizing_ratio": cap / np.quantile(real_n, 0.999)})
    TH = pd.DataFrame(trows)
    pd.concat([TC.assign(kind="traffic"), HC.assign(kind="heat")]).to_csv(os.path.join(out, "rows.csv"), index=False)

    res = HC.groupby(["heat", "traffic"]).agg(accept_heat=("accept_heat", "mean"),
                                              peak_ratio=("q999_ratio", "median"),
                                              peak_under_10pct=("q999_ratio", lambda v: (v < 0.9).mean())).reset_index()
    res = res.merge(TC.groupby("traffic")["accept_traffic"].mean().reset_index(), on="traffic")
    res = res.merge(TH.groupby(["heat", "traffic"]).agg(racks_overheated=("overheated", "mean"),
                                                        sizing_ratio=("sizing_ratio", "median")).reset_index(), on=["heat", "traffic"])
    for c in ["Hr", "COUPLE", "PEAK", "PROF"]:
        thr_c = HC.groupby(["heat", "traffic"]).apply(lambda d, c=c: np.mean([pval(v, HP[c].to_numpy()) > 0.05 for v in d[c]]))
        res = res.merge(thr_c.rename(f"pass_{c}").reset_index(), on=["heat", "traffic"])
    res["traffic"] = pd.Categorical(res["traffic"], TRAFFIC, ordered=True)
    res = res.sort_values(["heat", "traffic"])
    res.to_csv(os.path.join(out, "chain_by_traffic.csv"), index=False)
    with open(os.path.join(out, "summary_chain.txt"), "w", encoding="utf-8") as f:
        pd.set_option("display.width", 220)
        f.write(f"{tag}: {S.n} services, {S.n // RACK} racks; traffic test threshold {tthr:.4f} (pool self-check {tself:.3f}); "
                f"heat test threshold {hthr:.4f} (pool self-check {hself:.3f})\n\n")
        f.write(res.round(3).to_string(index=False) + "\n")
    print(open(os.path.join(out, "summary_chain.txt"), encoding="utf-8").read())
    print(f"finished in {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
