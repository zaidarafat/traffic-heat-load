"""Paper 2, revision after the review of Paper 1 (pre-specified 10 Dec 2026, before any run).

    python 30_revision_analysis.py --tag services          --data data/p2_services.npz    --split 0
    python 30_revision_analysis.py --tag services_conf     --data data/p2_services.npz    --split 1
    python 30_revision_analysis.py --tag services_o2       --data data/p2_services_o2.npz --split 0   (and _conf_o2, o3, _conf_o3)
    python 30_revision_analysis.py --all                   # combined summary of every tag that has been run

No generator is refitted: the synthetic series in results/<tag>/synthetic/ are reused, and the criteria of the
proposed test are recomputed with the random stream of 24_service_eval.py, so that its decisions are reproduced
exactly (column check: acceptance of every generator equal to results/<tag>/eval/acceptance_by_generator.csv).

A. Baselines under the same null and the same decision rule as the proposed test (pool of the split, leave-one-
   source-out p-values, global threshold calibrated so that at most 5 % of pool members are rejected; a single
   statistic is a test with K = 1, a group of statistics a min-p test):
     P1          the proposed test without the two criteria added in Paper 2 (PEAK, COUPLE), i.e. Paper 1's set
     PEAK        the peak criterion alone
     H_dfa, H_whittle, H_wavelet   |dH| of the within-day residual with one estimator alone ("H only")
     MSMMD       multi-scale MMD: unbiased MMD^2 of 32-point windows of the standardised log CPU aggregated over
                 1, 5 and 15 minutes (min-p over the three scales)
     C2ST_LR, C2ST_GB   classifier two-sample tests: the 24 hours of the reference and of the candidate day,
                 12 five-minute means of the standardised log CPU and the hour of day (sin, cos) as features;
                 5-fold cross-validated accuracy of logistic regression or gradient boosting
B. Estimator sensitivity: the proposed test with Hr estimated by local Whittle (m = n^0.65) or wavelets instead of
   DFA, and with the Hill index of the top 1 % or 5 % instead of 2 %; Spearman correlation of the residual H of
   the reference days under the three estimators.
C. Downstream link (thermal): racks of 20 services in id order, cooling sized on the 99.9th percentile of the
   candidate's rack heat (idle fraction 0.4, as 25_thermal.py), real test-day heat applied; a rack-candidate is
   thermally inadequate if the zone exceeds 27 deg C. For every test, the score of a rack-candidate is the share
   of its services rejected; AUC of this score for overheating, with a 95 % cluster-bootstrap interval over racks
   (2000 resamples). Secondary, service level: AUC of 1 - min-p for a peak more than 10 % below the real one
   (circular for tests that contain PEAK; reported for completeness).
D. Exchangeability diagnostic: the pool holds, for every service, the discrepancy of day 1 (far from the test day)
   and of day 2 (adjacent); for every criterion, the share of services with day-2 discrepancy < day-1 discrepancy
   and the Wilcoxon signed-rank p-value. Exchangeable days give a share near 0.5.
Output: results/<tag>/revision/{rows.parquet|csv, acceptance_all_tests.csv, downstream_auc.csv,
        exchangeability.csv, sensitivity.csv, summary_revision.txt}; results/revision_combined/ with --all.
"""
import argparse
import os
import sys
import time

os.environ.setdefault("OMP_NUM_THREADS", "1")       # one thread per worker process
import multiprocessing as mproc
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from scipy import optimize, stats

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from heatgen.data import Services, DAY, WARM
from heatgen.criteria import CRITERIA, describe, errors
from heatgen.thermal import simulate, rack_heat, RACK, LIMIT
from trafficfid.estimators import hurst_dfa, hurst_wavelet, hill

ORDER = ["REAL-ctrl", "SCHED", "REG", "REG-IID", "REG-fGn", "CDeepAR", "CDDPM", "HYBRID", "CSDI"]   # CSDI: 31_csdi.py, if run
TAGS = ["services", "services_conf", "services_o2", "services_conf_o2", "services_o3", "services_conf_o3"]
MS_SCALES = (1, 5, 15)
B = 2000
IDLE = 0.4


# ---------------------------------------------------------------- extra statistics
def hurst_whittle(x, power=0.65):
    x = np.asarray(x, float) - np.mean(x)
    n = len(x)
    m = int(np.floor(n ** power))
    f = np.fft.rfft(x)[1:m + 1]
    I = (np.abs(f) ** 2) / (2 * np.pi * n)
    lam = 2 * np.pi * np.arange(1, m + 1) / n
    llam = np.log(lam).mean()

    def R(H):
        return np.log(np.mean(lam ** (2 * H - 1) * I)) - (2 * H - 1) * llam
    return float(optimize.minimize_scalar(R, bounds=(0.01, 1.49), method="bounded").x)


def _agg(z, s):
    k = len(z) // s
    return z[:k * s].reshape(k, s).mean(1)


def _win(a, w, m, rng):
    idx = rng.integers(0, len(a) - w, m)
    return np.stack([a[i:i + w] for i in idx])


def _mmd2(X, Y, bw):
    def k(P, Q):
        d = (P ** 2).sum(1)[:, None] + (Q ** 2).sum(1)[None] - 2 * P @ Q.T
        return np.exp(-d / (2 * bw ** 2))
    m, n = len(X), len(Y)
    kxx, kyy, kxy = k(X, X), k(Y, Y), k(X, Y)
    np.fill_diagonal(kxx, 0)
    np.fill_diagonal(kyy, 0)
    return float(kxx.sum() / (m * (m - 1)) + kyy.sum() / (n * (n - 1)) - 2 * kxy.mean())


def _hour_features(ly, mu, sd):
    z = (ly - mu) / sd
    H = z[:DAY].reshape(24, 12, 5).mean(2)
    h = 2 * np.pi * np.arange(24) / 24
    return np.hstack([H, np.sin(h)[:, None], np.cos(h)[:, None]])


def c2st(F_ref, F_c, seed):
    from sklearn.linear_model import LogisticRegression
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.model_selection import StratifiedKFold, cross_val_score
    X = np.vstack([F_ref, F_c])
    y = np.r_[np.ones(len(F_ref)), np.zeros(len(F_c))]
    cv = StratifiedKFold(5, shuffle=True, random_state=seed)
    lr = cross_val_score(LogisticRegression(C=1.0, max_iter=2000), X, y, cv=cv).mean()
    gb = cross_val_score(HistGradientBoostingClassifier(max_iter=50, min_samples_leaf=5, random_state=seed), X, y, cv=cv).mean()
    return float(lr), float(gb)


def ref_extra(st, rng):
    r, ly = st["r"], st["ly"]
    mu, sd = ly.mean(), ly.std() + 1e-12
    out = {"H_dfa": st["H"], "H_whittle": hurst_whittle(r), "H_wavelet": hurst_wavelet(r), "mu": mu, "sd": sd,
           "a1": min(hill(st["cpu"] + 1e-12, frac=0.01), 10.0), "a5": min(hill(st["cpu"] + 1e-12, frac=0.05), 10.0)}
    out["ms"] = {}
    for s in MS_SCALES:
        X = _win(_agg((ly - mu) / sd, s), 32, 200, rng)
        d = np.sqrt(np.maximum(((X[:, None] - X[None]) ** 2).sum(-1), 0))
        out["ms"][s] = (X, float(np.median(d[np.triu_indices(len(X), 1)])) + 1e-12)
    out["hf"] = _hour_features(ly, mu, sd)
    return out


def extra_errors(st, rx, rng, seed):
    r, ly = st["r"], st["ly"]
    out = {"Hr_whittle": abs(hurst_whittle(r) - rx["H_whittle"]), "Hr_wavelet": abs(hurst_wavelet(r) - rx["H_wavelet"])}
    for k, fr in (("a1", 0.01), ("a5", 0.05)):
        a = min(hill(st["cpu"] + 1e-12, frac=fr), 10.0)
        out["TAIL_" + k[1:]] = abs(a - rx[k]) / max(rx[k], 1e-6)
    z = (ly - rx["mu"]) / rx["sd"]
    for s in MS_SCALES:
        Xr, bw = rx["ms"][s]
        out[f"MSMMD_{s}"] = max(_mmd2(Xr, _win(_agg(z, s), 32, 200, rng), bw), 0.0)
    out["C2ST_LR"], out["C2ST_GB"] = c2st(rx["hf"], _hour_features(ly, rx["mu"], rx["sd"]), seed)
    return out


EXTRA = ["Hr_whittle", "Hr_wavelet", "TAIL_1", "TAIL_5"] + [f"MSMMD_{s}" for s in MS_SCALES] + ["C2ST_LR", "C2ST_GB"]

# test name -> statistics combined by min-p (larger statistic = worse)
TESTS = {
    "proposed": CRITERIA,
    "P1_criteria": [c for c in CRITERIA if c not in ("PEAK", "COUPLE")],
    "PEAK_only": ["PEAK"],
    "H_dfa": ["Hr"], "H_whittle": ["Hr_whittle"], "H_wavelet": ["Hr_wavelet"],
    "MSMMD": [f"MSMMD_{s}" for s in MS_SCALES],
    "C2ST_LR": ["C2ST_LR"], "C2ST_GB": ["C2ST_GB"],
    "proposed_Hwhittle": [c if c != "Hr" else "Hr_whittle" for c in CRITERIA],
    "proposed_Hwavelet": [c if c != "Hr" else "Hr_wavelet" for c in CRITERIA],
    "proposed_tail1": [c if c != "TAIL" else "TAIL_1" for c in CRITERIA],
    "proposed_tail5": [c if c != "TAIL" else "TAIL_5" for c in CRITERIA],
}
BASELINES = ["P1_criteria", "PEAK_only", "H_dfa", "H_whittle", "H_wavelet", "MSMMD", "C2ST_LR", "C2ST_GB"]
VARIANTS = ["proposed_Hwhittle", "proposed_Hwavelet", "proposed_tail1", "proposed_tail5"]


# ---------------------------------------------------------------- per-service work (exactly the stream of 24_service_eval.py)
_G = {}


def _init(data, split, max_units, root):
    S = Services(data, split, max_units)
    gens = {}
    for g in ORDER[1:]:
        p = os.path.join(root, "synthetic", f"{g}.npz")
        if os.path.exists(p):
            gens[g] = np.load(p)["Y"][:S.n]
    _G.update(S=S, gens=gens)


def _service(i):
    S, gens = _G["S"], _G["gens"]
    rng = np.random.default_rng([11, i])          # stream of 24_service_eval.py
    rng2 = np.random.default_rng([31, i])         # stream of the new statistics
    ec = S.ec[i, 0]
    ref = describe(S.C[i, S.train:S.train + DAY], S.x[i], S.train, ec)
    rx = ref_extra(ref, rng2)
    rows = []
    for d, start in ((1, WARM), (2, DAY)):
        st = describe(S.C[i, start:start + DAY], S.x[i], start, ec)
        e = errors(st, ref, rng)
        ex = extra_errors(st, rx, rng2, seed=1000 * i + d)
        rows.append({"role": "pool", "service": i, "day": d, "generator": "REAL-ctrl" if d == 2 else "", "rep": 0,
                     **e, **ex, "q999_ratio": st["q999"] / ref["q999"]})
    for g, Y in gens.items():
        for r in range(Y.shape[1]):
            st = describe(Y[i, r], S.x[i], S.train, ec)
            e = errors(st, ref, rng)
            ex = extra_errors(st, rx, rng2, seed=1000 * i + 10 + r)
            rows.append({"role": "cand", "service": i, "day": 0, "generator": g, "rep": r, **e, **ex,
                         "q999_ratio": st["q999"] / ref["q999"]})
    hs = {"service": i, "H_dfa": rx["H_dfa"], "H_whittle": rx["H_whittle"], "H_wavelet": rx["H_wavelet"]}
    return rows, hs


# ---------------------------------------------------------------- calibrated tests
def loso_p(values, pool_vals, pool_svc, svc):
    """Leave-one-source-out p-values of `values` (candidates of services `svc`) against the pool."""
    srt = np.sort(pool_vals)
    n = len(pool_vals)
    ge_all = n - np.searchsorted(srt, values, side="left")
    own = np.zeros(len(values))
    by = pd.Series(pool_vals).groupby(pool_svc)
    own_vals = {k: v.to_numpy() for k, v in by}
    n_own = np.array([len(own_vals.get(s, [])) for s in svc])
    for j, (v, s) in enumerate(zip(values, svc)):
        ov = own_vals.get(s)
        if ov is not None:
            own[j] = np.sum(ov >= v)
    return (1 + ge_all - own) / (n - n_own + 1)


def run_tests(P, C):
    out_c, thr = {}, {}
    for t, stats_ in TESTS.items():
        mp_pool = np.min(np.stack([loso_p(P[s].to_numpy(), P[s].to_numpy(), P["service"].to_numpy(),
                                          P["service"].to_numpy()) for s in stats_]), 0)
        cands = [x for x in np.unique(mp_pool) if np.mean(mp_pool <= x) <= 0.05]
        th = float(max(cands)) if cands else 0.0
        mp_c = np.min(np.stack([loso_p(C[s].to_numpy(), P[s].to_numpy(), P["service"].to_numpy(),
                                       C["service"].to_numpy()) for s in stats_]), 0)
        out_c[t] = mp_c
        thr[t] = (th, float(np.mean(mp_pool <= th)))
    return out_c, thr


def auc(score, y):
    y = np.asarray(y, bool)
    if y.all() or (~y).all():
        return np.nan
    return float(stats.mannwhitneyu(score[y], score[~y]).statistic / (y.sum() * (~y).sum()))


# ---------------------------------------------------------------- thermal outcome per rack-candidate (as 25_thermal.py)
def thermal(S, gens):
    mean_cpu = S.C[:, :S.train].mean(1)
    rows = []
    for k in range(S.n // RACK):
        idx = np.arange(k * RACK, (k + 1) * RACK)
        real = rack_heat(S.C[idx, S.train:S.train + DAY], mean_cpu[idx], IDLE)
        scale = real.mean()
        real_n = real / scale
        cands = [("REAL-ctrl", 0, rack_heat(S.C[idx, DAY:2 * DAY], mean_cpu[idx], IDLE) / scale)]
        for g, Y in gens.items():
            for r in range(Y.shape[1]):
                cands.append((g, r, rack_heat(Y[idx, r], mean_cpu[idx], IDLE) / scale))
        for g, r, h in cands:
            T = simulate(real_n, np.quantile(h, 0.999))
            rows.append({"rack": k, "generator": g, "rep": r, "overheat": bool((T > LIMIT).any())})
    return pd.DataFrame(rows)


def main_tag(a):
    tag = a.tag
    root = os.path.join("results", tag)
    out = os.path.join(root, "revision")
    os.makedirs(out, exist_ok=True)
    rows_path = os.path.join(out, "rows.csv")
    _init(a.data, a.split, a.max_units, root)
    S, gens = _G["S"], _G["gens"]
    t0 = time.time()
    if os.path.exists(rows_path) and not a.recompute:
        R = pd.read_csv(rows_path)
        Hs = pd.read_csv(os.path.join(out, "ref_hurst.csv"))
    else:
        print(f"=== {time.ctime()}  {tag}: {S.n} services, generators {list(gens)}, workers {a.workers}", flush=True)
        rows, hs = [], []
        if a.workers > 1:
            with ProcessPoolExecutor(a.workers, mp_context=mproc.get_context("spawn"), initializer=_init, initargs=(a.data, a.split, a.max_units, root)) as ex:
                for k, (r, h) in enumerate(ex.map(_service, range(S.n), chunksize=4)):
                    rows += r; hs.append(h)
                    if k % 50 == 49:
                        print(f"  service {k + 1}/{S.n}, {(time.time() - t0) / 60:.1f} min", flush=True)
        else:
            for i in range(S.n):
                r, h = _service(i)
                rows += r; hs.append(h)
                if i % 50 == 49:
                    print(f"  service {i + 1}/{S.n}, {(time.time() - t0) / 60:.1f} min", flush=True)
        R, Hs = pd.DataFrame(rows), pd.DataFrame(hs)
        R.to_csv(rows_path, index=False)
        Hs.to_csv(os.path.join(out, "ref_hurst.csv"), index=False)
    P = R[R.role == "pool"].reset_index(drop=True)
    C = pd.concat([P[P.day == 2].assign(role="cand"), R[R.role == "cand"]]).reset_index(drop=True)
    mp, thr = run_tests(P, C)
    for t in TESTS:
        C["mp_" + t] = mp[t]
        C["acc_" + t] = mp[t] > thr[t][0]

    # check: the proposed test reproduces 24_service_eval.py
    chk = ""
    ref_acc = os.path.join(root, "eval", "acceptance_by_generator.csv")
    if os.path.exists(ref_acc) and not a.max_units:
        old = pd.read_csv(ref_acc, index_col=0)["accept_test"]
        new = C.groupby("generator")["acc_proposed"].mean()
        chk = f"max |acceptance - 24_service_eval| = {float((new.reindex(old.index) - old).abs().max()):.4f}"

    # A/B. acceptance of every generator under every test
    acc = C.groupby("generator")[[f"acc_{t}" for t in TESTS]].mean()
    acc.columns = list(TESTS)
    acc = acc.loc[[g for g in ORDER if g in acc.index]]
    acc.loc["pool self-check"] = [thr[t][1] for t in TESTS]
    acc.to_csv(os.path.join(out, "acceptance_all_tests.csv"))

    # C. downstream link
    Th = thermal(S, gens)
    C["rack"] = C["service"] // RACK
    Cr = C[C.rack < S.n // RACK]
    rej = Cr.groupby(["rack", "generator", "rep"])[[f"acc_{t}" for t in TESTS]].mean().reset_index()
    D = Th.merge(rej, on=["rack", "generator", "rep"])
    rng = np.random.default_rng(7)
    racks = D["rack"].unique()
    dl = []
    for t in TESTS:
        score = 1 - D[f"acc_{t}"].to_numpy()
        y = D["overheat"].to_numpy()
        a0 = auc(score, y)
        bs = []
        for _ in range(B):
            pick = rng.choice(racks, len(racks))
            ii = np.concatenate([np.where(D["rack"].to_numpy() == r)[0] for r in pick])
            bs.append(auc(score[ii], y[ii]))
        lo, hi = np.nanpercentile(bs, [2.5, 97.5])
        ys = (C["q999_ratio"] < 0.9).to_numpy()
        dl.append({"test": t, "AUC_rack_overheat": a0, "lo": lo, "hi": hi,
                   "AUC_service_peak_under10": auc(1 - C["mp_" + t].to_numpy(), ys)})
    DL = pd.DataFrame(dl)
    DL.to_csv(os.path.join(out, "downstream_auc.csv"), index=False)
    over = D.groupby("generator")["overheat"].mean().reindex([g for g in ORDER if g in set(D.generator)])
    gs = [g for g in ORDER if g in set(C.generator)]
    GEN = pd.DataFrame({"accepted": C.groupby("generator")["acc_proposed"].mean(),
                        "peak_under10": C.groupby("generator")["q999_ratio"].apply(lambda v: (v < 0.9).mean()),
                        "peak_ratio_median": C.groupby("generator")["q999_ratio"].median(),
                        "racks_overheated": D.groupby("generator")["overheat"].mean()}).reindex(gs)
    GEN.to_csv(os.path.join(out, "generators.csv"))

    # D. exchangeability (near day 2 vs far day 1)
    ex = []
    wide = P.pivot(index="service", columns="day", values=CRITERIA)
    for c in CRITERIA:
        far, near = wide[(c, 1)].to_numpy(), wide[(c, 2)].to_numpy()
        ok = np.isfinite(far) & np.isfinite(near) & (far != near)
        ex.append({"criterion": c, "share_near_smaller": float(np.mean(near[ok] < far[ok])),
                   "wilcoxon_p": float(stats.wilcoxon(near[ok], far[ok]).pvalue) if ok.sum() > 10 else np.nan,
                   "median_near": float(np.median(near[ok])), "median_far": float(np.median(far[ok]))})
    EX = pd.DataFrame(ex)
    EX.to_csv(os.path.join(out, "exchangeability.csv"), index=False)

    # B. estimator agreement on the reference days
    sp = Hs[["H_dfa", "H_whittle", "H_wavelet"]].corr(method="spearman")
    med = Hs[["H_dfa", "H_whittle", "H_wavelet"]].median()
    sp.to_csv(os.path.join(out, "sensitivity.csv"))

    with open(os.path.join(out, "summary_revision.txt"), "w", encoding="utf-8") as f:
        pd.set_option("display.width", 250)
        f.write(f"{tag}: {S.n} services, {S.n // RACK} racks; {chk}\n\n")
        f.write("== A/B. Acceptance under every test (same pool, same calibrated rule); last row: pool self-check\n")
        f.write(acc.round(3).T.to_string() + "\n\n")
        f.write("== C. Downstream link: AUC of the share of a rack's services rejected for rack overheating "
                "(cooling sized on the candidate's p99.9, idle 0.4); service-level AUC for peak < 90 % of real\n")
        f.write(DL.round(3).to_string(index=False) + "\n")
        f.write("\n== Generators under the proposed test (CSDI included if 31_csdi.py was run)\n" + GEN.round(3).to_string() + "\n\n")
        f.write("== D. Exchangeability: day 2 (adjacent to the test day) vs day 1 (far) discrepancies\n")
        f.write(EX.round(4).to_string(index=False) + "\n\n")
        f.write("== B. Residual H of the reference day: medians and Spearman correlation of the estimators\n")
        f.write(med.round(3).to_string() + "\n" + sp.round(3).to_string() + "\n")
    print(open(os.path.join(out, "summary_revision.txt"), encoding="utf-8").read())
    print(f"finished in {(time.time() - t0) / 60:.1f} min")


def main_all():
    out = os.path.join("results", "revision_combined")
    os.makedirs(out, exist_ok=True)
    A, DLs, EXs, GN = [], [], [], []
    for t in TAGS:
        p = os.path.join("results", t, "revision")
        if not os.path.exists(os.path.join(p, "acceptance_all_tests.csv")):
            continue
        A.append(pd.read_csv(os.path.join(p, "acceptance_all_tests.csv"), index_col=0).assign(tag=t))
        DLs.append(pd.read_csv(os.path.join(p, "downstream_auc.csv")).assign(tag=t))
        EXs.append(pd.read_csv(os.path.join(p, "exchangeability.csv")).assign(tag=t))
        GN.append(pd.read_csv(os.path.join(p, "generators.csv"), index_col=0).assign(tag=t))
    A, DL, EX, GN = pd.concat(A), pd.concat(DLs), pd.concat(EXs), pd.concat(GN)
    GN.to_csv(os.path.join(out, "generators.csv"))
    A.to_csv(os.path.join(out, "acceptance_all_tests.csv"))
    DL.to_csv(os.path.join(out, "downstream_auc.csv"), index=False)
    EX.to_csv(os.path.join(out, "exchangeability.csv"), index=False)
    with open(os.path.join(out, "summary_combined.txt"), "w", encoding="utf-8") as f:
        pd.set_option("display.width", 250)
        f.write("== Downstream AUC (rack overheating) by test and tag\n")
        f.write(DL.pivot(index="test", columns="tag", values="AUC_rack_overheat").round(3).to_string() + "\n\n")
        f.write("== Service-level AUC (peak < 90 % of real) by test and tag\n")
        f.write(DL.pivot(index="test", columns="tag", values="AUC_service_peak_under10").round(3).to_string() + "\n\n")
        for g in ORDER + ["pool self-check"]:
            sub = A.loc[A.index == g]
            if len(sub):
                f.write(f"== {g}: acceptance by test and tag\n" + sub.set_index("tag").T.round(3).to_string() + "\n\n")
        for col in ["accepted", "peak_under10", "racks_overheated"]:
            f.write(f"== {col} by generator and tag\n" + GN.reset_index().pivot(index="generator", columns="tag", values=col).round(3).to_string() + "\n\n")
        f.write("== Exchangeability: share of services with near < far discrepancy\n")
        f.write(EX.pivot(index="criterion", columns="tag", values="share_near_smaller").round(3).to_string() + "\n")
    print(open(os.path.join(out, "summary_combined.txt"), encoding="utf-8").read())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/p2_services.npz")
    ap.add_argument("--split", type=int, default=0)
    ap.add_argument("--tag", default="services")
    ap.add_argument("--max_units", type=int, default=0)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--recompute", action="store_true")
    ap.add_argument("--all", action="store_true")
    a = ap.parse_args()
    main_all() if a.all else main_tag(a)
