"""Paper 2, revision step (19 Nov 2026): summary of the rolling-origin replication with bootstrap intervals.

    python 29_origins_summary.py

For origins 1-3 and both halves: acceptance, share of services with peak < 90 % of real and share of racks
above 27 deg C (idle 0.4), each with a 95 % cluster-bootstrap interval (2000 resamples of services or racks),
and the paired difference Hybrid minus each other generator. Output: results/robustness/origins.csv, summary_origins.txt
"""
import os
import numpy as np
import pandas as pd

GENS = ["REAL-ctrl", "SCHED", "REG", "REG-IID", "REG-fGn", "CDeepAR", "CDDPM", "HYBRID"]
B = 2000


def boot(piv, rng):
    M = piv[GENS].to_numpy(float)
    idx = rng.integers(0, len(M), (B, len(M)))
    bs = M[idx].mean(1)
    h = GENS.index("HYBRID")
    out = {}
    for j, g in enumerate(GENS):
        out[g] = (M[:, j].mean(), *np.percentile(bs[:, j], [2.5, 97.5]),
                  (M[:, h] - M[:, j]).mean(), *np.percentile(bs[:, h] - bs[:, j], [2.5, 97.5]))
    return out


def main():
    rng = np.random.default_rng(2030)
    rows = []
    for o, suf in ((1, ""), (2, "_o2"), (3, "_o3")):
        for half, base in (("dev", "services"), ("conf", "services_conf")):
            tag = base + suf
            P = pd.read_csv(os.path.join("results", tag, "eval", "pvalues.csv"))
            P["accept"] = P["accept_test"].astype(float); P["under10"] = (P["q999_ratio"] < 0.9).astype(float)
            T = pd.read_csv(os.path.join("results", tag, "thermal", "thermal_racks.csv"))
            T = T[T.idle == 0.4].assign(over=lambda d: (d.min_above_27 > 0).astype(float))
            for metric, df, unit in (("accept", P, "service"), ("under10", P, "service"), ("over", T, "rack")):
                piv = df.groupby([unit, "generator"])[metric].mean().unstack("generator")
                for g, v in boot(piv, rng).items():
                    rows.append({"origin": o, "half": half, "metric": metric, "generator": g, "mean": v[0], "lo": v[1], "hi": v[2],
                                 "diff_hyb": v[3], "diff_lo": v[4], "diff_hi": v[5]})
    R = pd.DataFrame(rows)
    os.makedirs("results/robustness", exist_ok=True)
    R.to_csv("results/robustness/origins.csv", index=False)
    with open("results/robustness/summary_origins.txt", "w", encoding="utf-8") as f:
        pd.set_option("display.width", 250)
        for m in ("accept", "under10", "over"):
            f.write(f"\n== {m}: mean (dev/conf) per origin\n")
            t = R[R.metric == m].assign(v=lambda d: d["mean"].round(2).astype(str))
            f.write(t.pivot_table(index="generator", columns=["origin", "half"], values="mean").loc[GENS].round(2).to_string() + "\n")
            f.write(f"-- Hybrid minus generator: diff [lo, hi]\n")
            t = R[R.metric == m].copy()
            t["d"] = t.apply(lambda r: f"{r.diff_hyb:+.2f} [{r.diff_lo:+.2f},{r.diff_hi:+.2f}]", axis=1)
            f.write(t.pivot(index="generator", columns=["origin", "half"], values="d").loc[GENS].to_string() + "\n")
    print(open("results/robustness/summary_origins.txt", encoding="utf-8").read())


if __name__ == "__main__":
    main()
