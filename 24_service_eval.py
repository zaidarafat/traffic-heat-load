"""Paper 2, step 5 (RQ2): calibrated adequacy test for traffic-conditioned service CPU.

    python 24_service_eval.py                       # development services, results/services
    python 24_service_eval.py --split 1             # confirmation services (after freezing)
    python 24_service_eval.py --tag services_quick  # pipeline test

Reference: the real CPU of the test day (hours 48-72) of each service. Null pool (pre-specified
16 Nov 2026): for every service of the split, the discrepancies between its real day 1 (minutes
60-1499) and day 2 (1440-2879) and its test day; a candidate is compared with the pool without its
own service (leave-one-source-out). The global threshold on min_i p_i is calibrated on the pool itself
(largest t with at most 5 % of pool members rejected), as in Paper 1. REAL-ctrl is day 2 of the same
service. Output: results/<tag>/eval/acceptance_by_generator.csv, pvalues.csv, summary_eval.txt.
"""
import argparse
import os
import sys
import time
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from heatgen.data import Services, DAY, WARM
from heatgen.criteria import CRITERIA, describe, errors, pval

ORDER = ["REAL-ctrl", "SCHED", "REG", "REG-IID", "REG-fGn", "CDeepAR", "CDDPM", "HYBRID"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/p2_services.npz")
    ap.add_argument("--split", type=int, default=0)
    ap.add_argument("--tag", default=None)
    ap.add_argument("--max_units", type=int, default=0)
    a = ap.parse_args()
    tag = a.tag or ("services" + ("_conf" if a.split else ""))
    root = os.path.join("results", tag)
    out = os.path.join(root, "eval")
    os.makedirs(out, exist_ok=True)
    S = Services(a.data, a.split, a.max_units)
    gens = {}
    for g in ORDER[1:]:
        p = os.path.join(root, "synthetic", f"{g}.npz")
        if os.path.exists(p):
            gens[g] = np.load(p)["Y"][:S.n]
    print(f"=== {time.ctime()}  {S.n} services, generators {list(gens)}")
    t0 = time.time()
    pool, cand = [], []
    for i in range(S.n):
        rng = np.random.default_rng([11, i])
        ec = S.ec[i, 0]
        ref = describe(S.C[i, S.train:S.train + DAY], S.x[i], S.train, ec)
        for d, start in ((1, WARM), (2, DAY)):
            st = describe(S.C[i, start:start + DAY], S.x[i], start, ec)
            e = errors(st, ref, rng)
            pool.append({"service": i, "day": d, **e, "q999_ratio": st["q999"] / ref["q999"]})
            if d == 2:
                cand.append({"service": i, "generator": "REAL-ctrl", "rep": 0, **e, "q999_ratio": st["q999"] / ref["q999"]})
        for g, Y in gens.items():
            for r in range(Y.shape[1]):
                st = describe(Y[i, r], S.x[i], S.train, ec)
                cand.append({"service": i, "generator": g, "rep": r, **errors(st, ref, rng),
                             "q999_ratio": st["q999"] / ref["q999"]})
        if i % 50 == 49 or i == S.n - 1:
            print(f"  service {i + 1}/{S.n}, {(time.time() - t0) / 60:.1f} min", flush=True)
    P, Cd = pd.DataFrame(pool), pd.DataFrame(cand)
    P.to_csv(os.path.join(out, "pool_rows.csv"), index=False); Cd.to_csv(os.path.join(out, "candidate_rows.csv"), index=False)

    nulls = {c: P[c].to_numpy() for c in CRITERIA}
    svc = P["service"].to_numpy()

    def pvals(row):
        keep = svc != row["service"]
        return {c: pval(row[c], nulls[c][keep]) for c in CRITERIA}
    mp = np.array([min(pvals(r).values()) for _, r in P.iterrows()])
    cands = [t for t in np.unique(mp) if np.mean(mp <= t) <= 0.05]
    thr = float(max(cands)) if cands else 0.0
    rows = []
    for _, r in Cd.iterrows():
        ps = pvals(r)
        rows.append({"service": r["service"], "generator": r["generator"], "rep": r["rep"],
                     **{f"p_{c}": v for c, v in ps.items()}, "accept_test": min(ps.values()) > thr,
                     "q999_ratio": r["q999_ratio"]})
    R = pd.DataFrame(rows)
    R.to_csv(os.path.join(out, "pvalues.csv"), index=False)
    acc = R.groupby("generator")[["accept_test"]].mean()
    for c in CRITERIA:
        acc[c] = R.groupby("generator")[f"p_{c}"].apply(lambda v: (v > 0.05).mean())
    acc["peak_ratio_median"] = R.groupby("generator")["q999_ratio"].median()
    acc["peak_under_10pct"] = R.groupby("generator")["q999_ratio"].apply(lambda v: (v < 0.9).mean())
    acc = acc.loc[[g for g in ORDER if g in acc.index]]
    acc.to_csv(os.path.join(out, "acceptance_by_generator.csv"))
    with open(os.path.join(out, "summary_eval.txt"), "w", encoding="utf-8") as f:
        pd.set_option("display.width", 250)
        f.write(f"{tag}: {S.n} services, pool {len(P)} discrepancies, calibrated min-p threshold {thr:.4f}\n")
        f.write(f"pool self-check (leave-one-source-out): share of pool members rejected = {np.mean(mp <= thr):.3f}\n\n")
        f.write("Acceptance (accept_test) and share of p > 0.05 per criterion; peak = 99.9th percentile of CPU / real\n")
        f.write(acc.round(2).to_string() + "\n")
    print(open(os.path.join(out, "summary_eval.txt"), encoding="utf-8").read())
    print(f"finished in {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
