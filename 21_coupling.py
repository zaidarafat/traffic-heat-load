"""Paper 2, step 2 (RQ1): how strongly is CPU (heat load) coupled to request traffic, and at which
time scales? Pre-specified 16 Nov 2026, computed on the development halves only.

    python 21_coupling.py                    # development halves
    python 21_coupling.py --split 1          # confirmation halves (run once, after freezing)

A  scale-dependent coupling: correlation of levels and of first differences of m-minute means,
   m = 1 ... 240, per service and per node;
B  daily cycle: amplitude (max - min) / mean of the hour-of-day profile of requests and CPU;
C  variance explained by traffic: ridge regression of log CPU on current and lagged log requests
   (lag 0 and means over lags 1-5, 6-15, 16-60 min, plus hour-of-day terms), fitted on hours 0-48,
   R^2 on hours 48-72 at 1-minute and 60-minute resolution; Hurst exponent (DFA) and tail index
   (Hill, top 2 %) of the test residual;
D  node background: Hurst exponent of the deseasonalised 13-day node CPU (daily profile removed,
   median of DFA and wavelet estimates) and the ratio of its 99.9th percentile to the maximum of
   the hourly schedule (hour-of-day mean profile).
Output: results/coupling[_conf]/summary_coupling.txt, coupling_by_scale.csv, units.csv, two figures.
"""
import argparse
import os
import sys
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from trafficfid.estimators import hurst_dfa, hurst_wavelet, hill

SCALES = [1, 2, 5, 10, 15, 30, 60, 120, 240]
LAG_BANDS = [(1, 5), (6, 15), (16, 60)]


def agg(x, m):
    k = x.shape[-1] // m
    return x[..., :k * m].reshape(*x.shape[:-1], k, m).mean(-1)


def corr(a, b):
    if a.std() == 0 or b.std() == 0:
        return np.nan
    return float(np.corrcoef(a, b)[0, 1])


def coupling_by_scale(R, C):
    rows = []
    for m in SCALES:
        r, c = agg(R, m), agg(C, m)
        lv = np.array([corr(a, b) for a, b in zip(r, c)])
        df = np.array([corr(np.diff(a), np.diff(b)) for a, b in zip(r, c)])
        rows.append({"scale_min": m, "level_med": np.nanmedian(lv), "level_q25": np.nanquantile(lv, .25),
                     "level_q75": np.nanquantile(lv, .75), "diff_med": np.nanmedian(df),
                     "diff_q25": np.nanquantile(df, .25), "diff_q75": np.nanquantile(df, .75)})
    return pd.DataFrame(rows)


def daily_amplitude(x):
    prof = x[: (len(x) // 1440) * 1440].reshape(-1, 24, 60).mean(axis=(0, 2))
    return float((prof.max() - prof.min()) / max(prof.mean(), 1e-12))


def features(lr, t0, t1):
    """Lagged log-request features for minutes t0..t1-1 (needs 60 minutes of history)."""
    cs = np.r_[0.0, np.cumsum(lr)]
    t = np.arange(t0, t1)
    cols = [lr[t]]
    for a, b in LAG_BANDS:
        cols.append((cs[t - a + 1] - cs[t - b]) / (b - a + 1))
    hod = 2 * np.pi * (t % 1440) / 1440
    cols += [np.sin(hod), np.cos(hod), np.sin(2 * hod), np.cos(2 * hod), np.ones(len(t))]
    return np.stack(cols, 1)


def ridge_fit(X, y, lam=1e-3):
    A = X.T @ X + lam * np.eye(X.shape[1])
    return np.linalg.solve(A, X.T @ y)


def r2(y, yhat):
    v = np.var(y)
    return float(1 - np.mean((y - yhat) ** 2) / v) if v > 0 else np.nan


def explained(R, C, train):
    out = []
    eps_r = np.quantile(R[R > 0], 0.01) if (R > 0).any() else 1e-9
    for r, c in zip(R, C):
        lr, lc = np.log(r + eps_r), np.log(c + 1e-4)
        Xtr, Xte = features(lr, 60, train), features(lr, train, len(lr))
        w = ridge_fit(Xtr, lc[60:train])
        yhat = Xte @ w
        y = lc[train:]
        res = y - yhat
        # traffic-only part: the same model without the lagged-request columns
        w0 = ridge_fit(Xtr[:, 4:], lc[60:train])
        out.append({"R2_1min": r2(y, yhat), "R2_60min": r2(agg(y, 60), agg(yhat, 60)),
                    "R2_time_only_1min": r2(y, Xte[:, 4:] @ w0),
                    "R2_time_only_60min": r2(agg(y, 60), agg(Xte[:, 4:] @ w0, 60)),
                    "H_resid": hurst_dfa(res), "alpha_resid": hill(np.exp(res)),
                    "amp_req": daily_amplitude(r), "amp_cpu": daily_amplitude(c)})
    return pd.DataFrame(out)


def background(C13):
    rows = []
    for x in C13:
        k = len(x) // 1440
        x = x[:k * 1440]
        lx = np.log(x + 1e-4)
        prof = lx.reshape(k, 1440).mean(0)
        resid = lx - np.tile(prof, k)
        hourly = x.reshape(k, 24, 60).mean(axis=(0, 2))
        rows.append({"H_deseason": float(np.median([hurst_dfa(resid), hurst_wavelet(resid)])),
                     "p999_over_sched_max": float(np.quantile(x, 0.999) / hourly.max()),
                     "amp_daily": float((hourly.max() - hourly.min()) / hourly.mean())})
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", type=int, default=0, help="0 = development, 1 = confirmation")
    ap.add_argument("--max_units", type=int, default=0, help="for a quick test only")
    a = ap.parse_args()
    out = os.path.join("results", "coupling" + ("_conf" if a.split else ""))
    os.makedirs(out, exist_ok=True)
    S = np.load("data/p2_services.npz")
    N = np.load("data/p2_nodes.npz")
    train = int(S["train_minutes"])
    s_sel = np.where(S["split"] == a.split)[0]
    n_sel = np.where(N["split"] == a.split)[0]
    if a.max_units:
        s_sel, n_sel = s_sel[:a.max_units], n_sel[:a.max_units]
    SR, SC = S["req"][s_sel].astype(float), S["cpu"][s_sel].astype(float)
    NR, NC = N["req"][n_sel].astype(float), N["cpu"][n_sel].astype(float)
    obs13 = N["cpu13_obs"][n_sel]
    C13 = N["cpu13"][n_sel][obs13 >= 0.9].astype(float)
    print(f"{len(s_sel)} services, {len(n_sel)} nodes ({len(C13)} with 13-day CPU)")

    tab = pd.concat([coupling_by_scale(SR, SC).assign(level="service"),
                     coupling_by_scale(NR, NC).assign(level="node")])
    tab.to_csv(os.path.join(out, "coupling_by_scale.csv"), index=False)
    es = explained(SR, SC, train).assign(level="service", id=S["ids"][s_sel])
    en = explained(NR, NC, train).assign(level="node", id=N["ids"][n_sel])
    units = pd.concat([es, en])
    units.to_csv(os.path.join(out, "units.csv"), index=False)
    bg = background(C13)
    bg.to_csv(os.path.join(out, "node_background_13days.csv"), index=False)

    q = lambda s: s.describe(percentiles=[.1, .25, .5, .75, .9]).round(3)
    with open(os.path.join(out, "summary_coupling.txt"), "w", encoding="utf-8") as f:
        f.write(f"split {a.split}: {len(s_sel)} services, {len(n_sel)} nodes, {len(C13)} nodes with 13-day CPU\n\n")
        f.write("A  correlation of m-minute means (levels and first differences), median and IQR\n")
        f.write(tab.round(3).to_string(index=False) + "\n\n")
        cols = ["R2_1min", "R2_60min", "R2_time_only_1min", "R2_time_only_60min", "H_resid", "alpha_resid", "amp_req", "amp_cpu"]
        for lvl, df in (("service", es), ("node", en)):
            f.write(f"B/C  {lvl}: daily amplitude and variance explained on the test day (hours 48-72)\n")
            f.write(q(df[cols]).to_string() + "\n\n")
        f.write("D  node background, 13-day CPU\n" + q(bg).to_string() + "\n")
    print(open(os.path.join(out, "summary_coupling.txt"), encoding="utf-8").read())

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.4), sharey=True)
    for k, lvl in enumerate(["service", "node"]):
        t = tab[tab.level == lvl]
        for col, lab, c in (("level", "levels", "#1f4e79"), ("diff", "changes", "#c55a11")):
            ax[k].plot(t.scale_min, t[col + "_med"], "o-", color=c, label=lab)
            ax[k].fill_between(t.scale_min, t[col + "_q25"], t[col + "_q75"], color=c, alpha=0.15)
        ax[k].set_xscale("log"); ax[k].axhline(0, color="grey", lw=0.6)
        ax[k].set_title(f"({'ab'[k]}) {lvl}s"); ax[k].set_xlabel("time scale m (minutes)")
    ax[0].set_ylabel("correlation of requests and CPU"); ax[0].legend(frameon=False)
    fig.tight_layout(); fig.savefig(os.path.join(out, "fig_coupling_scale.png"), dpi=200)

    fig, ax = plt.subplots(1, 2, figsize=(9, 3.2), sharey=True)
    for k, (R, C, lvl) in enumerate(((SR, SC, "services"), (NR, NC, "nodes"))):
        h = lambda X: (agg(X, 60) / agg(X, 60).mean(1, keepdims=True)).mean(0)
        ax[k].plot(np.arange(72), h(R), color="#1f4e79", label="requests")
        ax[k].plot(np.arange(72), h(C), color="#c55a11", label="CPU")
        ax[k].axvline(48, color="grey", ls=":"); ax[k].set_title(f"({'ab'[k]}) {lvl}, mean of normalised series")
        ax[k].set_xlabel("hour")
    ax[0].set_ylabel("relative level"); ax[0].legend(frameon=False)
    fig.tight_layout(); fig.savefig(os.path.join(out, "fig_daily_profiles.png"), dpi=200)
    print(f"written {out}")


if __name__ == "__main__":
    main()
