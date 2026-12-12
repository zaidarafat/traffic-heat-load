"""Paper 2, revision step (17 Nov 2026): robustness of the thermal result and uncertainty of all rates.

    python 27_robustness.py              # development and confirmation services

Added after the first draft, on reviewer-type concerns; no generator is refitted.
A. Thermal sensitivity (one factor at a time around the main setting Cth = 1, margin 0, PI gains (2, 0.05),
   racks of 20 services in id order, capacity = 99.9th percentile of the generator's heat, idle 0.4):
     Cth in {0.25, 0.5, 2, 4}; safety margin on capacity in {5 %, 10 %}; PI gains (1, 0.02) and (4, 0.1);
     racks of 10 and 40 services; capacity on the 99th percentile; 20 random assignments of services to racks.
B. Uncertainty: 95 % cluster-bootstrap intervals (2000 resamples of services, or of racks for the
   thermal metrics) for acceptance, peak under-estimation and overheating, and for the paired difference
   HYBRID minus each other generator (same services / racks resampled for both).
Output: results/robustness/thermal_sensitivity.csv, bootstrap.csv, summary_robustness.txt
"""
import os
import sys
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from heatgen.data import Services, DAY

GENS = ["REAL-ctrl", "SCHED", "REG", "REG-IID", "REG-fGn", "CDeepAR", "CDDPM", "HYBRID"]
B = 2000
OUT = os.path.join("results", "robustness")


def simulate(q, cap, cth=1.0, kp=2.0, ki=0.05, sp=24.0, warm=120):
    q = np.r_[np.repeat(q[:1], warm), q]
    T, integ = sp, q[0] / ki
    out = np.empty(len(q))
    for t, h in enumerate(q):
        err = T - sp
        u = kp * err + ki * integ
        cool = min(max(u, 0.0), cap)
        if 0.0 < u < cap or (u >= cap and err < 0) or (u <= 0 and err > 0):
            integ += err
        T += (h - cool) / cth
        out[t] = T
    return out[warm:]


def rack_heat(cpu, mean_cpu, idle=0.4):
    return (idle * mean_cpu[:, None] + (1 - idle) * cpu).sum(0)


def thermal(S, gens, racks, cth=1.0, margin=0.0, kp=2.0, ki=0.05, q=0.999):
    mean_cpu = S.C[:, :S.train].mean(1)
    rows = []
    for k, idx in enumerate(racks):
        real = rack_heat(S.C[idx, S.train:S.train + DAY], mean_cpu[idx]); sc = real.mean(); real = real / sc
        cands = [("REAL-ctrl", 0, rack_heat(S.C[idx, DAY:2 * DAY], mean_cpu[idx]) / sc)]
        cands += [(g, r, rack_heat(Y[idx, r], mean_cpu[idx]) / sc) for g, Y in gens.items() for r in range(Y.shape[1])]
        for g, r, h in cands:
            T = simulate(real, np.quantile(h, q) * (1 + margin), cth, kp, ki)
            rows.append({"rack": k, "generator": g, "rep": r, "over": float((T > 27.0).any()),
                         "degmin": float(np.clip(T - 27.0, 0, None).sum())})
    d = pd.DataFrame(rows)
    return d.groupby(["rack", "generator"])[["over", "degmin"]].mean().reset_index()


def boot(df, unit, col, rng):
    """Mean of col per generator with a cluster bootstrap over `unit`, plus HYBRID - other (paired)."""
    piv = df.groupby([unit, "generator"])[col].mean().unstack("generator")
    piv = piv[[g for g in GENS if g in piv]]
    n = len(piv)
    idx = rng.integers(0, n, (B, n))
    M = piv.to_numpy()
    bs = np.nanmean(M[idx], axis=1)                       # B x generators
    out = []
    for j, g in enumerate(piv.columns):
        lo, hi = np.percentile(bs[:, j], [2.5, 97.5])
        row = {"metric": col, "generator": g, "mean": np.nanmean(M[:, j]), "lo": lo, "hi": hi}
        if "HYBRID" in piv and g != "HYBRID":
            h = list(piv.columns).index("HYBRID")
            dif = bs[:, h] - bs[:, j]
            row.update({"diff_HYBRID_minus": np.nanmean(M[:, h] - M[:, j]),
                        "diff_lo": np.percentile(dif, 2.5), "diff_hi": np.percentile(dif, 97.5)})
        out.append(row)
    return out


def main():
    os.makedirs(OUT, exist_ok=True)
    rng = np.random.default_rng(2028)
    sens, bt = [], []
    for split, tag in ((0, "services"), (1, "services_conf")):
        S = Services("data/p2_services.npz", split)
        gens = {g: np.load(os.path.join("results", tag, "synthetic", f"{g}.npz"))["Y"][:S.n] for g in GENS[1:]}
        base = [np.arange(k * 20, (k + 1) * 20) for k in range(S.n // 20)]
        settings = [("main", {}, base)]
        settings += [(f"Cth={c}", {"cth": c}, base) for c in (0.25, 0.5, 2.0, 4.0)]
        settings += [(f"margin={m:.0%}", {"margin": m}, base) for m in (0.05, 0.10)]
        settings += [("PI=(1,0.02)", {"kp": 1.0, "ki": 0.02}, base), ("PI=(4,0.1)", {"kp": 4.0, "ki": 0.1}, base)]
        for size in (10, 40):
            settings.append((f"rack={size}", {}, [np.arange(k * size, (k + 1) * size) for k in range(S.n // size)]))
        settings.append(("capacity=p99", {"q": 0.99}, base))
        for name, kw, racks in settings:
            d = thermal(S, gens, racks, **kw)
            agg = d.groupby("generator")[["over", "degmin"]].mean()
            for g in GENS:
                sens.append({"split": tag, "setting": name, "generator": g, "racks_overheated": agg.loc[g, "over"],
                             "degmin_mean": agg.loc[g, "degmin"]})
            if name == "main":
                bt += [{"split": tag, "unit": "rack", **r} for r in boot(d, "rack", "over", rng)]
            print(f"{tag} {name} done", flush=True)
        # random rack composition
        acc = []
        for b in range(20):
            perm = np.random.default_rng([2029, b]).permutation(S.n)
            d = thermal(S, gens, [perm[k * 20:(k + 1) * 20] for k in range(S.n // 20)])
            acc.append(d.groupby("generator")["over"].mean())
        acc = pd.concat(acc, axis=1)
        for g in GENS:
            sens.append({"split": tag, "setting": "random racks (20 draws, mean)", "generator": g,
                         "racks_overheated": acc.loc[g].mean(), "degmin_mean": np.nan,
                         "range": f"{acc.loc[g].min():.2f}-{acc.loc[g].max():.2f}"})
        # bootstrap of the adequacy test (service clusters)
        P = pd.read_csv(os.path.join("results", tag, "eval", "pvalues.csv"))
        P["accept"] = P["accept_test"].astype(float)
        P["under10"] = (P["q999_ratio"] < 0.9).astype(float)
        for col in ("accept", "under10"):
            bt += [{"split": tag, "unit": "service", **r} for r in boot(P, "service", col, rng)]
    # bootstrap of the chain (RQ4) acceptance rates, service clusters
    ch = []
    for tag in ("services", "services_conf"):
        R = pd.read_csv(os.path.join("results", tag, "chain", "rows.csv"))
        H = R[R.kind == "heat"]
        Tt = R[R.kind == "traffic"]
        for (h, t), d in H.groupby(["heat", "traffic"]):
            v = d.groupby("service")["accept_heat"].mean().to_numpy(float)
            bsm = v[rng.integers(0, len(v), (B, len(v)))].mean(1)
            ch.append({"split": tag, "test": "heat", "heat": h, "traffic": t, "mean": v.mean(),
                       "lo": np.percentile(bsm, 2.5), "hi": np.percentile(bsm, 97.5)})
        for t, d in Tt.groupby("traffic"):
            v = d.groupby("service")["accept_traffic"].mean().to_numpy(float)
            bsm = v[rng.integers(0, len(v), (B, len(v)))].mean(1)
            ch.append({"split": tag, "test": "traffic", "heat": "", "traffic": t, "mean": v.mean(),
                       "lo": np.percentile(bsm, 2.5), "hi": np.percentile(bsm, 97.5)})
    pd.DataFrame(ch).to_csv(os.path.join(OUT, "bootstrap_chain.csv"), index=False)
    pd.DataFrame(sens).to_csv(os.path.join(OUT, "thermal_sensitivity.csv"), index=False)
    pd.DataFrame(bt).to_csv(os.path.join(OUT, "bootstrap.csv"), index=False)
    with open(os.path.join(OUT, "summary_robustness.txt"), "w", encoding="utf-8") as f:
        pd.set_option("display.width", 250)
        T = pd.DataFrame(sens)
        for tag in ("services", "services_conf"):
            f.write(f"\n== {tag}: share of racks overheated\n")
            f.write(T[T.split == tag].pivot_table(index="setting", columns="generator", values="racks_overheated", sort=False)[GENS].round(3).to_string() + "\n")
        f.write("\n== bootstrap (95 % intervals)\n" + pd.DataFrame(bt).round(3).to_string(index=False) + "\n")
        f.write("\n== chain bootstrap (95 % intervals)\n" + pd.DataFrame(ch).round(3).to_string(index=False) + "\n")
    print(open(os.path.join(OUT, "summary_robustness.txt"), encoding="utf-8").read())


if __name__ == "__main__":
    main()
