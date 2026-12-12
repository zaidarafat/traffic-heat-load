"""Paper 1, Section 5.4: empirical check of Proposition 1 on CESNET.

Pre-specified (8 Nov 2026): for every series, a fluid queue with fixed capacity c = mean(x)/rho
(rho = 0.7) is fed by the whole 40-week trace in disjoint windows of length n in {1, 2, 4, 7, 14,
28, 70} days (each window starts with an empty buffer). For each n, RSE(n) = sd / mean across
windows of (i) the window mean load and (ii) the window mean backlog. The slope of log RSE on
log n estimates h - 1 (Proposition 1); it is compared with -0.5 (short memory) and with H - 1,
H being the Hurst exponent of the deseasonalised log series.
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from trafficfid.dataset_env import set_from_argv, set_from_path
if len(sys.argv) > 1: set_from_path(sys.argv[1])
import numpy as np
import pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from trafficfid.data import load
from trafficfid import series_criteria as sc
from trafficfid.estimators import hurst_consensus
from trafficfid.config import SLOTS_PER_DAY, N_WEEKS, WEEK

DAYS = [1, 2, 4, 7, 14, 28, 70]
DAYS_SHORT = [1 / 24, 1 / 8, 1 / 4, 1 / 2, 1, 2, 3]   # Paper 2: records of a few days (windows from 1 hour)


def backlog(x, c):
    b, s = 0.0, 0.0
    for v in x:
        b = max(0.0, b + v - c)
        s += b
    return s / len(x)


def main():
    path = sys.argv[1] if len(sys.argv) > 1 else "data/cesnet_institutions.npz"
    out = os.path.join("results", os.path.splitext(os.path.basename(path))[0], "horizon")
    os.makedirs(out, exist_ok=True)
    X, names = load(path)
    rows, curves = [], []
    total_days = N_WEEKS * WEEK / SLOTS_PER_DAY
    days = [d for d in (DAYS if total_days >= 28 else DAYS_SHORT) if d * 4 <= total_days]          # at least four windows
    for s, x in enumerate(X):
        c = x.mean() / 0.7
        H = hurst_consensus(sc.deseasonalised_log(x))
        for d in days:
            n = int(round(d * SLOTS_PER_DAY))
            k = len(x) // n
            w = x[:k * n].reshape(k, n)
            m = w.mean(1)
            q = np.array([backlog(v, c) for v in w])
            curves.append({"series": s, "days": d, "n_windows": k,
                           "rse_mean": m.std(ddof=1) / m.mean(), "rse_backlog": q.std(ddof=1) / max(q.mean(), 1e-12)})
        cv = pd.DataFrame([r for r in curves if r["series"] == s])
        fit = lambda col: np.polyfit(np.log(cv.days), np.log(cv[col]), 1)[0]
        rows.append({"series": s, "name": names[s], "H": H, "slope_mean": fit("rse_mean"), "slope_backlog": fit("rse_backlog"),
                     "rse_backlog_longest": float(cv.rse_backlog.iloc[-1]), "rse_backlog_1w": float(cv[cv.days == (7 if total_days >= 28 else 1)].rse_backlog.iloc[0])})
    df, cu = pd.DataFrame(rows), pd.DataFrame(curves)
    df.to_csv(os.path.join(out, "horizon_slopes.csv"), index=False); cu.to_csv(os.path.join(out, "horizon_curves.csv"), index=False)
    with open(os.path.join(out, "summary_horizon.txt"), "w") as f:
        f.write(df[["H", "slope_mean", "slope_backlog", "rse_backlog_1w", "rse_backlog_longest"]].describe(percentiles=[.1, .5, .9]).round(3).to_string() + "\n")
        f.write(f"\nmedian implied h from backlog slope: {1 + df.slope_backlog.median():.3f}; from mean-load slope: {1 + df.slope_mean.median():.3f}\n")
        f.write(f"short-memory slope would be -0.5; median H - 1 = {df.H.median() - 1:.3f}\n")
    print(open(os.path.join(out, "summary_horizon.txt")).read())
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "DejaVu Serif", "font.size": 9})
    fig, axs = plt.subplots(1, 2, figsize=(9, 3.6), sharex=True)
    for ax, col, lab in zip(axs, ["rse_mean", "rse_backlog"], ["window mean load", "window mean backlog (ρ = 0.7)"]):
        for s in range(len(X)):
            v = cu[cu.series == s]; ax.loglog(v.days, v[col], color="0.6", lw=0.6)
        med = cu.groupby("days")[col].median(); ax.loglog(med.index, med.values, "k-o", lw=2, ms=3, label="median over 20 sources")
        D = np.array(days)
        ref = med.iloc[0] * (D / D[0]) ** -0.5
        ax.loglog(D, ref, "b--", lw=1, label="short memory, slope −0.5")
        sl = (df.slope_mean if col == "rse_mean" else df.slope_backlog).median()
        ax.loglog(D, med.iloc[0] * (D / D[0]) ** sl, "r:", lw=1.5, label=f"fitted, slope {sl:.2f}")
        ax.set_title(lab); ax.set_xlabel("window length, days"); ax.grid(alpha=0.3, which="both"); ax.legend(fontsize=7)
    axs[0].set_ylabel("relative standard error across windows")
    fig.tight_layout(); fig.savefig(os.path.join(out, "fig6_horizon_check.png"), dpi=220)


if __name__ == "__main__":
    main()
