"""Paper 2, step 6 (RQ3): thermal consequence of heat-load generator errors.

    python 25_thermal.py                   # development services   (results/services)
    python 25_thermal.py --split 1         # confirmation services  (results/services_conf)

Question: if the cooling of a rack is sized on the peak heat load given by a generator, how often does
the REAL load of the test day overheat the rack? Pre-specified 17 Nov 2026, after both halves of the
generator runs were finished and before this script was run on either.

Setup
  racks      the services of a split, in id order, grouped into racks of 20 (the last incomplete rack
             is dropped); rack heat = sum over its services of (IDLE * training mean + (1 - IDLE) * CPU),
             a linear server power model with idle fraction IDLE = 0.4 (sensitivity 0.25 and 0.6);
  thermal    lumped rack zone, dT/dt = (Q_IT - Q_cool) / Cth with T in deg C, heat normalised by the
             rack's mean real heat, Cth = 1 (a full-load cooling deficit heats the zone by 1 deg C per
             minute, the order reported for rooms after a cooling failure); cooling under PI control to a 24 deg C setpoint, bounded by [0, capacity];
  sizing     capacity = 99.9th percentile of the rack heat produced by the generator for the test day
             (no safety margin, to isolate the generator error); REAL-ctrl sizes on real day 2;
  metrics    minutes and degree-minutes above 27 deg C (ASHRAE recommended upper limit) and maximum temperature when the
             real test-day heat is applied; under-sizing ratio = capacity / real 99.9th percentile.
Output: results/<tag>/thermal/thermal_by_generator.csv, thermal_racks.csv, summary_thermal.txt
"""
import argparse
import os
import sys
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from heatgen.data import Services, DAY

ORDER = ["REAL-ctrl", "SCHED", "REG", "REG-IID", "REG-fGn", "CDeepAR", "CDDPM", "HYBRID"]
RACK = 20
CTH, SETPOINT, LIMIT = 1.0, 24.0, 27.0
KP, KI = 2.0, 0.05


def simulate(q_it, capacity, warm=120):
    """Zone temperature (1-minute steps) under PI-controlled cooling; the first `warm` minutes repeat the
    start of the day so that the controller starts in equilibrium."""
    q = np.r_[np.repeat(q_it[:1], warm), q_it]
    T, integ = SETPOINT, q[0] / KI
    out = np.empty(len(q))
    for t, h in enumerate(q):
        err = T - SETPOINT
        u = KP * err + KI * integ
        cool = min(max(u, 0.0), capacity)
        if 0.0 < u < capacity or (u >= capacity and err < 0) or (u <= 0 and err > 0):
            integ += err                       # anti-windup: integrate only when not pushing a saturated limit
        T += (h - cool) / CTH
        out[t] = T
    return out[warm:]


def rack_heat(cpu, mean_cpu, idle):
    return (idle * mean_cpu[:, None] + (1 - idle) * cpu).sum(0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/p2_services.npz")
    ap.add_argument("--split", type=int, default=0)
    ap.add_argument("--tag", default=None)
    ap.add_argument("--max_units", type=int, default=0)
    a = ap.parse_args()
    tag = a.tag or ("services" + ("_conf" if a.split else ""))
    root = os.path.join("results", tag)
    out = os.path.join(root, "thermal")
    os.makedirs(out, exist_ok=True)
    S = Services(a.data, a.split, a.max_units)
    gens = {g: np.load(os.path.join(root, "synthetic", f"{g}.npz"))["Y"][:S.n] for g in ORDER[1:]
            if os.path.exists(os.path.join(root, "synthetic", f"{g}.npz"))}
    mean_cpu = S.C[:, :S.train].mean(1)
    n_racks = S.n // RACK
    rows = []
    for idle in (0.25, 0.4, 0.6):
        for k in range(n_racks):
            idx = np.arange(k * RACK, (k + 1) * RACK)
            real = rack_heat(S.C[idx, S.train:S.train + DAY], mean_cpu[idx], idle)
            scale = real.mean()
            real_n = real / scale
            q999 = np.quantile(real_n, 0.999)
            cands = [("REAL-ctrl", 0, rack_heat(S.C[idx, DAY:2 * DAY], mean_cpu[idx], idle) / scale)]
            for g, Y in gens.items():
                for r in range(Y.shape[1]):
                    cands.append((g, r, rack_heat(Y[idx, r], mean_cpu[idx], idle) / scale))
            for g, r, h in cands:
                cap = np.quantile(h, 0.999)
                T = simulate(real_n, cap)
                rows.append({"idle": idle, "rack": k, "generator": g, "rep": r, "sizing_ratio": cap / q999,
                             "min_above_27": int((T > LIMIT).sum()), "degmin_above_27": float(np.clip(T - LIMIT, 0, None).sum()),
                             "T_max": float(T.max())})
    D = pd.DataFrame(rows)
    D.to_csv(os.path.join(out, "thermal_racks.csv"), index=False)
    agg = D.groupby(["idle", "generator"]).agg(
        sizing_ratio_median=("sizing_ratio", "median"), undersized_share=("sizing_ratio", lambda v: (v < 1).mean()),
        undersized_5pct_share=("sizing_ratio", lambda v: (v < 0.95).mean()),
        racks_overheated=("min_above_27", lambda v: (v > 0).mean()), min_above_27_mean=("min_above_27", "mean"),
        degmin_above_27_mean=("degmin_above_27", "mean"),
        T_max_median=("T_max", "median")).reset_index()
    agg["generator"] = pd.Categorical(agg["generator"], [g for g in ORDER if g in set(agg.generator)], ordered=True)
    agg = agg.sort_values(["idle", "generator"])
    agg.to_csv(os.path.join(out, "thermal_by_generator.csv"), index=False)
    with open(os.path.join(out, "summary_thermal.txt"), "w", encoding="utf-8") as f:
        pd.set_option("display.width", 220)
        f.write(f"{tag}: {n_racks} racks of {RACK} services; cooling sized on the generator's 99.9th percentile, real test-day heat applied\n")
        for idle in (0.4, 0.25, 0.6):
            f.write(f"\nidle fraction {idle}" + (" (main)" if idle == 0.4 else " (sensitivity)") + "\n")
            f.write(agg[agg.idle == idle].drop(columns="idle").round(3).to_string(index=False) + "\n")
    print(open(os.path.join(out, "summary_thermal.txt"), encoding="utf-8").read())


if __name__ == "__main__":
    main()
