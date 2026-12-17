"""Paper 2, external check of the power and thermal assumptions on measured server data (pre-specified 15 Dec 2026,
before any model was fitted).

Data: Ilager, Toosi, Jha, Brandic, Buyya, "A Data-driven Analysis of a Cloud Data Center: Statistical
Characterization of Workload, Energy and Temperature", UCC 2023 (Zenodo 10.5281/zenodo.10069401); files
data/ilager/dataset1_combined.csv (81 hosts, Oct 2018 - Jun 2019) and dataset2_combined.csv (64 hosts,
Feb - Jun 2019), 10-minute means per host.

    python 32_ilager_validation.py --step prepare      # CSV -> data/ilager/ilager_d1.npz, ilager_d2.npz
    python 32_ilager_validation.py --step power        # A, B, E
    python 32_ilager_validation.py --step thermal      # C
    python 32_ilager_validation.py --step memory       # D
    python 32_ilager_validation.py --step summary      # results/ilager/summary_ilager.txt

Only numpy and pandas are used. Every host is analysed on its own; a host enters an analysis when it has at least
2000 complete 10-minute records (about 14 days) for the variables used.

A. Power model of Paper 2 (09_heat_load.py, 25_thermal.py): P = P_idle + (P_max - P_idle) u, idle fraction
   P_idle / P_max = 0.4 (sensitivity 0.25 and 0.6). Per host, least squares P = a + b u (u = CPU_Load / 100) on the
   first 70 % of the records in time, evaluated on the last 30 % (out-of-sample R^2). Implied idle fraction
   f_lin = a / (a + b); R^2 of the model refitted on the test part, ratio of the test and training slopes and mean
   test error (drift of the power-load relation over time); observed dynamic range f_obs = P_q01 / P_q99. Nonlinearity: gain in test R^2 from u^2.
B. Network term: gain in test R^2 from adding log(1 + RX + TX) to the linear CPU model; within-host correlation of
   the power residual with the network term; lead-lag: correlation of first differences of the network term with
   first differences of power at lags -3..+3 steps (positive lag: network leads).
C. Thermal: CPU1 temperature, ARX(1) T_t = c + phi T_{t-1} + k P_t (+ g Inlet_t in dataset 1); time constant
   tau = -10 min / ln(phi); static fit T = c + k P (+ g Inlet). Room level (dataset 1): mean inlet temperature of
   all hosts against the total power of all hosts (correlation of levels and of first differences, lags 0..6),
   and fan speed (mean of the four fans) against CPU1 temperature per host.
D. Long memory carried from load to heat: DFA-1 Hurst exponent (scales 4..512 steps) of the daily-profile-removed
   series of CPU load and of power, per host and for the total power of each dataset; also on short scales only
   (4..72 steps, 40 min to 12 h), where slow drift of the operating point does not dominate.
E. Peaks: ratio of the 99.9th percentile of the linear-CPU predicted power to the measured one on the test part
   (the PEAK criterion of Paper 2 asks whether a model reproduces the upper tail).
"""
import argparse, os
import numpy as np, pandas as pd

ROOT = os.path.dirname(os.path.abspath(__file__))
DDIR = os.path.join(ROOT, "data", "ilager")
ODIR = os.path.join(ROOT, "results", "ilager")
MIN_N = 2000
VARS = ["CPU_Load", "Power", "Network_RX", "Network_TX", "CPU1_Temperature", "CPU2_Temperature",
        "Inlet_Temperature", "Fan_speed1", "Fan_speed2", "Fan_speed3", "Fan_speed4"]


def prepare():
    for k in (1, 2):
        f = os.path.join(DDIR, f"dataset{k}_combined.csv")
        cols = pd.read_csv(f, nrows=0).columns
        use = ["Series", "Time"] + [v for v in VARS if v in cols]
        d = pd.read_csv(f, usecols=use)
        d["Series"] = d["Series"].astype(str).str.strip()
        d["Time"] = pd.to_datetime(d["Time"]).dt.floor("10min")
        d = d.groupby(["Series", "Time"], sort=True).mean().reset_index()
        hosts = np.array(sorted(d.Series.unique()))
        grid = pd.date_range(d.Time.min(), d.Time.max(), freq="10min")
        out = {"hosts": hosts, "time": grid.values.astype("datetime64[m]").astype(np.int64)}
        hi = pd.Index(hosts).get_indexer(d.Series)
        ti = grid.get_indexer(d.Time)
        for v in use[2:]:
            a = np.full((len(hosts), len(grid)), np.nan, np.float32)
            a[hi, ti] = d[v].values
            out[v] = a
        np.savez_compressed(os.path.join(DDIR, f"ilager_d{k}.npz"), **out)
        print(f"dataset{k}: {len(hosts)} hosts, {len(grid)} steps, vars {use[2:]}")


def load(k):
    z = np.load(os.path.join(DDIR, f"ilager_d{k}.npz"))
    return {n: z[n] for n in z.files}


def ols(X, y):
    X1 = np.column_stack([np.ones(len(y))] + list(X))
    b, *_ = np.linalg.lstsq(X1, y, rcond=None)
    return b, X1 @ b


def r2(y, yh):
    return 1.0 - np.sum((y - yh) ** 2) / np.sum((y - y.mean()) ** 2)


def fit_test(Xtr, ytr, Xte, yte):
    b, _ = ols(Xtr, ytr)
    yh = np.column_stack([np.ones(len(yte))] + list(Xte)) @ b
    return b, r2(yte, yh), yh


def corr(a, b):
    m = np.isfinite(a) & np.isfinite(b)
    return np.corrcoef(a[m], b[m])[0, 1] if m.sum() > 10 else np.nan


def lagcorr(x, y, lag):  # corr(x_t, y_{t+lag})
    if lag > 0:
        return corr(x[:-lag], y[lag:])
    if lag < 0:
        return corr(x[-lag:], y[:lag])
    return corr(x, y)


def power_step():
    rows = []
    for k in (1, 2):
        D = load(k)
        for i, h in enumerate(D["hosts"]):
            u = D["CPU_Load"][i] / 100.0; P = D["Power"][i]
            net = np.log1p(D["Network_RX"][i] + D["Network_TX"][i])
            m = np.isfinite(u) & np.isfinite(P) & np.isfinite(net)
            if m.sum() < MIN_N:
                continue
            idx = np.where(m)[0]; cut = idx[int(0.7 * len(idx))]
            tr = idx[idx < cut]; te = idx[idx >= cut]
            b1, r_lin, yh = fit_test([u[tr]], P[tr], [u[te]], P[te])
            _, r_quad, _ = fit_test([u[tr], u[tr] ** 2], P[tr], [u[te], u[te] ** 2], P[te])
            _, r_net, _ = fit_test([u[tr], net[tr]], P[tr], [u[te], net[te]], P[te])
            bte, _ = ols([u[te]], P[te])
            res = P - (b1[0] + b1[1] * u)
            dP = np.diff(np.where(m, P, np.nan)); dn = np.diff(np.where(m, net, np.nan))
            lags = {f"lag{L:+d}": lagcorr(dn, dP, L) for L in range(-3, 4)}
            a, b = b1
            rows.append(dict(dataset=k, host=h, n=int(m.sum()), u_mean=float(np.mean(u[m])), u_q99=float(np.quantile(u[m], .99)),
                             P_mean=float(np.mean(P[m])), a=a, b=b, f_lin=a / (a + b) if a + b > 0 else np.nan,
                             f_obs=float(np.quantile(P[m], .01) / np.quantile(P[m], .99)),
                             r2_lin=r_lin, r2_test_refit=corr(P[te], u[te]) ** 2, b_ratio=bte[1] / b,
                             shift_W=float(np.mean(P[te] - yh)), r2_quad_gain=r_quad - r_lin, r2_net_gain=r_net - r_lin,
                             corr_res_net=corr(res[m], net[m]), corr_P_u=corr(P[m], u[m]),
                             peak_ratio=float(np.quantile(yh, .999) / np.quantile(P[te], .999)), **lags))
    os.makedirs(ODIR, exist_ok=True)
    pd.DataFrame(rows).to_csv(os.path.join(ODIR, "power_by_host.csv"), index=False)
    print(pd.DataFrame(rows).groupby("dataset").median(numeric_only=True).T.round(3).to_string())


def arx(T, P, I=None):
    y = T[1:]; X = [T[:-1], P[1:]] + ([I[1:]] if I is not None else [])
    m = np.isfinite(y)
    for x in X:
        m &= np.isfinite(x)
    if m.sum() < MIN_N:
        return None
    b, yh = ols([x[m] for x in X], y[m])
    Xs = [P[1:][m]] + ([I[1:][m]] if I is not None else [])
    bs, yhs = ols(Xs, y[m])
    return dict(phi=b[1], k_dyn=b[2], g_dyn=b[3] if I is not None else np.nan, r2_arx=r2(y[m], yh),
                k_static=bs[1], g_static=bs[2] if I is not None else np.nan, r2_static=r2(y[m], yhs), n=int(m.sum()))


def thermal_step():
    rows, room = [], []
    for k in (1, 2):
        D = load(k)
        for i, h in enumerate(D["hosts"]):
            T = D["CPU1_Temperature"][i]; P = D["Power"][i]
            I = D["Inlet_Temperature"][i] if "Inlet_Temperature" in D else None
            r = arx(T, P, I)
            if r is None:
                continue
            r.update(dataset=k, host=h, tau_min=-10.0 / np.log(r["phi"]) if 0 < r["phi"] < 1 else np.nan)
            if "Fan_speed1" in D:
                fan = np.nanmean(np.stack([D[f"Fan_speed{j}"][i] for j in range(1, 5)]), 0)
                r.update(corr_fan_T=corr(fan, T), corr_fan_P=corr(fan, P), corr_fan_inlet=corr(fan, I))
                r["corr_inlet_P"] = corr(I, P)
            rows.append(r)
        if "Inlet_Temperature" in D:
            ok = np.isfinite(D["Power"]).mean(1) > 0.8
            Ptot = np.nansum(D["Power"][ok], 0); cnt = np.isfinite(D["Power"][ok]).sum(0)
            Ptot = np.where(cnt >= 0.9 * ok.sum(), Ptot, np.nan)
            Iin = np.nanmean(D["Inlet_Temperature"][ok], 0)
            t = pd.to_datetime(D["time"].astype("datetime64[m]"))
            for L in range(0, 7):
                room.append(dict(dataset=k, lag_steps=L, corr_level=lagcorr(Ptot, Iin, L),
                                 corr_diff=lagcorr(np.diff(Ptot), np.diff(Iin), L)))
            daily = pd.DataFrame({"P": Ptot, "I": Iin}, index=t).resample("1D").mean()
            room.append(dict(dataset=k, lag_steps=-1, corr_level=corr(daily.P.values, daily.I.values), corr_diff=np.nan))
    pd.DataFrame(rows).to_csv(os.path.join(ODIR, "thermal_by_host.csv"), index=False)
    pd.DataFrame(room).to_csv(os.path.join(ODIR, "thermal_room.csv"), index=False)
    print(pd.DataFrame(rows).groupby("dataset").median(numeric_only=True).T.round(3).to_string())
    print(pd.DataFrame(room).round(3).to_string(index=False))


def deseason(x, t):
    tod = ((t // 10) % 144).astype(int)
    prof = pd.Series(x).groupby(tod).transform("mean").values
    return x - prof


def dfa(x, scales=None):
    x = x[np.isfinite(x)]
    if len(x) < 4096:
        return np.nan
    y = np.cumsum(x - x.mean())
    scales = scales or np.unique(np.logspace(np.log10(4), np.log10(512), 16).astype(int))
    F = []
    for s in scales:
        n = len(y) // s
        seg = y[:n * s].reshape(n, s); tt = np.arange(s)
        A = np.vstack([tt, np.ones(s)]).T
        coef, *_ = np.linalg.lstsq(A, seg.T, rcond=None)
        F.append(np.sqrt(np.mean((seg - (A @ coef).T) ** 2)))
    return np.polyfit(np.log(scales), np.log(F), 1)[0]  # scales up to 512 steps (3.6 days)


SHORT = list(np.unique(np.logspace(np.log10(4), np.log10(72), 10).astype(int)))  # 40 min .. 12 h


def longest_run(m):
    best, cur, bs, s = 0, 0, 0, 0
    for i, v in enumerate(m):
        if v:
            if cur == 0:
                s = i
            cur += 1
            if cur > best:
                best, bs = cur, s
        else:
            cur = 0
    return bs, best


def memory_step():
    rows = []
    for k in (1, 2):
        D = load(k); t = D["time"]
        for i, h in enumerate(D["hosts"]):
            u = D["CPU_Load"][i]; P = D["Power"][i]
            s, L = longest_run(np.isfinite(u) & np.isfinite(P))
            if L < 4096:
                continue
            sl = slice(s, s + L)
            du, dp = deseason(u[sl], t[sl]), deseason(P[sl], t[sl])
            rows.append(dict(dataset=k, host=h, n=L, H_cpu=dfa(du), H_power=dfa(dp),
                             H_cpu_s=dfa(du, SHORT), H_power_s=dfa(dp, SHORT)))
        ok = np.isfinite(D["Power"]).mean(1) > 0.8
        cnt = np.isfinite(D["Power"][ok]).sum(0)
        Ptot = np.where(cnt >= 0.9 * ok.sum(), np.nansum(D["Power"][ok], 0), np.nan)
        s, L = longest_run(np.isfinite(Ptot)); sl = slice(s, s + L)
        dp = deseason(Ptot[sl], t[sl])
        rows.append(dict(dataset=k, host="TOTAL", n=L, H_cpu=np.nan, H_power=dfa(dp), H_cpu_s=np.nan, H_power_s=dfa(dp, SHORT)))
    pd.DataFrame(rows).to_csv(os.path.join(ODIR, "memory_by_host.csv"), index=False)
    print(pd.DataFrame(rows).groupby("dataset")[["H_cpu", "H_power", "H_cpu_s", "H_power_s"]].describe().round(3).T.to_string())
    print(pd.DataFrame(rows)[lambda d: d.host == "TOTAL"].round(3).to_string(index=False))


def q(s, p=(0.25, 0.5, 0.75)):
    s = s.dropna()
    return " / ".join(f"{s.quantile(x):.3f}" for x in p) + f"  (n={len(s)})"


def summary():
    Pw = pd.read_csv(os.path.join(ODIR, "power_by_host.csv"))
    Th = pd.read_csv(os.path.join(ODIR, "thermal_by_host.csv"))
    Rm = pd.read_csv(os.path.join(ODIR, "thermal_room.csv"))
    Mm = pd.read_csv(os.path.join(ODIR, "memory_by_host.csv"))
    L = ["External check of Paper 2's power and thermal assumptions on measured server data (Ilager et al., UCC 2023)",
         "values: quartiles over hosts  q25 / median / q75  (n hosts)", ""]
    for k in (1, 2):
        p = Pw[Pw.dataset == k]; th = Th[Th.dataset == k]; mm = Mm[(Mm.dataset == k) & (Mm.host != "TOTAL")]
        L += [f"=== dataset {k}", "A. power model",
              f"  CPU load mean (fraction)         {q(p.u_mean)}", f"  CPU load q99                     {q(p.u_q99)}",
              f"  mean power (W)                   {q(p.P_mean)}",
              f"  idle fraction a/(a+b) (Paper 2: 0.4; 0.25-0.6) {q(p.f_lin)}",
              f"  observed P_q01/P_q99             {q(p.f_obs)}",
              f"  share of hosts with f_lin in [0.25, 0.6]: {np.mean((p.f_lin >= .25) & (p.f_lin <= .6)):.2f}",
              f"  test R2, linear CPU model        {q(p.r2_lin)}",
              f"  R2 of the model refitted on the test part {q(p.r2_test_refit)}",
              f"  slope test / slope train         {q(p.b_ratio)}", f"  mean test error (W, measured - predicted) {q(p.shift_W)}", f"  gain in test R2 from u^2         {q(p.r2_quad_gain)}",
              "B. network term",
              f"  gain in test R2 from log(1+RX+TX) {q(p.r2_net_gain)}", f"  corr(power residual, network)   {q(p.corr_res_net)}",
              "  lead-lag corr(d net_t, d P_t+lag), median over hosts: " +
              ", ".join(f"{c[3:]}: {p[c].median():.3f}" for c in p.columns if c.startswith("lag")),
              "E. peaks", f"  q999 linear prediction / q999 measured (test) {q(p.peak_ratio)}",
              f"  share of hosts under-predicted by > 5 %: {np.mean(p.peak_ratio < 0.95):.2f}",
              "C. thermal (CPU1 temperature)",
              f"  ARX phi                          {q(th.phi)}", f"  time constant (min)              {q(th.tau_min)}",
              f"  ARX R2                           {q(th.r2_arx)}", f"  static R2 (T ~ P [+ inlet])      {q(th.r2_static)}",
              f"  static slope K per 100 W         {q(th.k_static * 100)}"]
        if "corr_fan_T" in th:
            L += [f"  static inlet slope (K/K)         {q(th.g_static)}",
                  f"  corr(fan, CPU temperature)       {q(th.corr_fan_T)}", f"  corr(fan, power)                 {q(th.corr_fan_P)}",
                  f"  corr(inlet, host power)          {q(th.corr_inlet_P)}"]
        rm = Rm[Rm.dataset == k]
        if len(rm):
            L += ["  room: total power vs mean inlet temperature",
                  "    " + "; ".join(f"lag {int(r.lag_steps)}: level {r.corr_level:.3f}, diff {r.corr_diff:.3f}" for r in rm[rm.lag_steps >= 0].itertuples()),
                  f"    daily means: corr {rm[rm.lag_steps == -1].corr_level.iloc[0]:.3f}"]
        tot = Mm[(Mm.dataset == k) & (Mm.host == "TOTAL")]
        L += ["D. long memory (DFA-1, daily profile removed)", f"  H of CPU load                    {q(mm.H_cpu)}",
              f"  H of power                       {q(mm.H_power)}",
              f"  H of CPU load, scales 40 min-12 h {q(mm.H_cpu_s)}", f"  H of power, scales 40 min-12 h    {q(mm.H_power_s)}",
              f"  corr over hosts (H_cpu_s, H_power_s) {mm[['H_cpu_s', 'H_power_s']].corr().iloc[0, 1]:.3f}",
              f"  H of total power, 40 min-12 h    {tot.H_power_s.iloc[0]:.3f}",
              f"  corr over hosts (H_cpu, H_power) {mm[['H_cpu', 'H_power']].corr().iloc[0, 1]:.3f}",
              f"  H of total power                 {tot.H_power.iloc[0]:.3f}  (n = {int(tot.n.iloc[0])} steps)", ""]
    txt = "\n".join(L)
    open(os.path.join(ODIR, "summary_ilager.txt"), "w", encoding="utf-8").write(txt)
    print(txt)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--step", required=True,
                                                    choices=["prepare", "power", "thermal", "memory", "summary", "all"])
    a = ap.parse_args()
    steps = ["prepare", "power", "thermal", "memory", "summary"] if a.step == "all" else [a.step]
    for s in steps:
        {"prepare": prepare, "power": power_step, "thermal": thermal_step, "memory": memory_step, "summary": summary}[s]()
