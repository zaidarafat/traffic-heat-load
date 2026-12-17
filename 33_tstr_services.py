"""Paper 2, revision for the dissertation topic "suitability of synthetic time series for training machine learning
models under limited real data" (pre-specified 17 Dec 2026, before any run): train on generated service CPU, test on
real CPU (TSTR).

    python 33_tstr_services.py --tag services      --data data/p2_services.npz --split 0 --workers 3
    python 33_tstr_services.py --tag services_conf --data data/p2_services.npz --split 1 --workers 3
    python 33_tstr_services.py --all

Question: when a short-term CPU forecaster of a service is trained on a generated day instead of a real one, is it
worse on real CPU than the natural variation between real days allows, and do the decisions of the adequacy test
predict this? Each service has only 48 training hours, so this is training under limited real data.

Design
  * task: 15-minute-ahead forecast of the standardized log CPU of a service (model space of heatgen.data.Services)
    from its current value and its means over the lags 1-5, 6-15 and 16-60 minutes, and from the traffic features of
    heatgen.data.features (current standardized log request rate, its lag-band means, time-of-day harmonics);
  * every model is trained on the first 12 hours of a day series (minutes 60-704 of the day) and tested on the
    second 12 hours of the REAL test day (minutes 720-1424); traffic is always the real traffic of the day used;
  * models: ridge regression (alpha = 1, standardized features) and gradient-boosted trees (scikit-learn
    HistGradientBoostingRegressor, 100 iterations, random_state 0); error E = mean absolute error;
  * utility ratio U = E(trained on the candidate's test day) / E(trained on the real test day); candidates: the
    three samples of every generator in results/<tag>/synthetic/ and the real day 2 (REAL-ctrl, as in 24_service_eval);
  * natural variability: for every service, U of real day 1 and real day 2 (each with its own traffic); a candidate
    is training-inadequate for a model if its U exceeds the 95 % quantile of these ratios over the other services
    (leave-one-service-out), and training-inadequate if this holds for either model;
  * association: AUC, for training inadequacy, of 1 - min p of every test of 30_revision_analysis.py, recomputed from
    results/<tag>/revision/rows.csv with the leave-one-service-out pool of days 1 and 2: the proposed test (ten
    criteria), Paper 1's criteria, PEAK alone, Hr (DFA) alone, MSMMD (min over three scales), C2ST-LR, C2ST-GB.
Output: results/<tag>/tstr/rows.csv, items.csv, summary_tstr.txt; results/tstr_services/summary_tstr_all.txt
"""
import argparse
import os
import sys
import time
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault("OMP_NUM_THREADS", "1")
from heatgen.data import Services, DAY, WARM, features

GENS = ["SCHED", "REG", "REG-IID", "REG-fGn", "CDeepAR", "CDDPM", "CSDI", "HYBRID"]
ORDER = ["REAL-ctrl"] + GENS
H = 15
HALF = DAY // 2
TESTS = {"proposed": ["KS", "W1", "ACFr", "Hr", "VTr", "TAIL", "MMD", "PEAK", "COUPLE", "PROF"],
         "P1_criteria": ["KS", "W1", "ACFr", "Hr", "VTr", "TAIL", "MMD", "PROF"],
         "PEAK_only": ["PEAK"], "Hr_only": ["Hr"], "MSMMD": ["MSMMD_1", "MSMMD_5", "MSMMD_15"],
         "C2ST_LR": ["C2ST_LR"], "C2ST_GB": ["C2ST_GB"]}
_G = {}


def _init(data, split, gen_paths=None):
    _G["S"] = Services(data, split)
    _G["gens"] = {g: np.load(p)["Y"] for g, p in (gen_paths or {}).items()}


def design(ys, x, t0, k0, k1):
    """Rows k0..k1-1 (minutes within a day that starts at absolute minute t0) of a day series ys (model space,
    length DAY) with traffic x (whole record); target ys[k + H]."""
    k = np.arange(k0, k1)
    cs = np.r_[0.0, np.cumsum(ys)]
    cols = [ys[k]] + [(cs[k - a + 1] - cs[k - b]) / (b - a + 1) for a, b in ((1, 5), (6, 15), (16, 60))]
    F = features(x, t0 + k0, t0 + k1)[:, :-1]
    return np.column_stack(cols + [F]), ys[k + H]


def models():
    from sklearn.linear_model import Ridge
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.ensemble import HistGradientBoostingRegressor
    return {"ridge": make_pipeline(StandardScaler(), Ridge(alpha=1.0)),
            "gbt": HistGradientBoostingRegressor(max_iter=100, random_state=0)}


def work(job):
    i = job
    S = _G["S"]
    x = S.x[i]
    to_y = lambda c: (np.log(np.maximum(np.asarray(c, float), 0) + S.ec[i, 0]) - S.my[i, 0]) / S.sy[i, 0]
    t_test = S.train
    y_test = S.y[i, t_test:t_test + DAY]
    Xte, yte = design(y_test, x, t_test, HALF, DAY - H)
    items = [("REAL-test", 0, y_test, t_test), ("DAY1", 0, S.y[i, WARM:WARM + DAY], WARM), ("DAY2", 0, S.y[i, DAY:2 * DAY], DAY)]
    for g, Y in _G["gens"].items():
        items += [(g, r, to_y(Y[i, r]), t_test) for r in range(Y.shape[1])]
    out = []
    for g, r, ys, t0 in items:
        Xtr, ytr = design(np.nan_to_num(ys, nan=0.0, posinf=10.0, neginf=-10.0), x, t0, 60, HALF - H)
        for nm, m in models().items():
            m.fit(Xtr, ytr)
            out.append({"service": i, "generator": g, "rep": r, "model": nm, "E": float(np.mean(np.abs(m.predict(Xte) - yte)))})
    return out


def loso_minp(pool, cand, cols):
    """1 - min p of candidates against the pool rows of the other services (p = (1 + #{pool >= e}) / (B + 1))."""
    Pv, Ps = pool[cols].to_numpy(float), pool.service.to_numpy()
    Cv, Cs = cand[cols].to_numpy(float), cand.service.to_numpy()
    m = len(Pv)
    own_idx = {s: np.where(Ps == s)[0] for s in np.unique(Ps)}
    mp = np.ones(len(Cv))
    for k in range(len(cols)):
        srt = np.sort(Pv[:, k])
        ge = m - np.searchsorted(srt, Cv[:, k], side="left")
        own = np.array([(Pv[own_idx.get(s, []), k] >= e).sum() if s in own_idx else 0 for s, e in zip(Cs, Cv[:, k])])
        nown = np.array([len(own_idx.get(s, [])) for s in Cs])
        mp = np.minimum(mp, (1 + ge - own) / (m - nown + 1))
    return 1 - mp


def auc(score, label):
    score, label = np.asarray(score, float), np.asarray(label, bool)
    ok = np.isfinite(score)
    score, label = score[ok], label[ok]
    if label.all() or (~label).all():
        return np.nan
    r = pd.Series(score).rank().to_numpy()
    n1 = label.sum()
    return float((r[label].sum() - n1 * (n1 + 1) / 2) / (n1 * (~label).sum()))


def analyse(tag):
    root = os.path.join("results", tag)
    R = pd.read_csv(os.path.join(root, "tstr", "rows.csv"))
    E = R.pivot_table(index=["service", "generator", "rep"], columns="model", values="E").reset_index()
    mdl = [m for m in ["ridge", "gbt"] if m in E]
    base = E[E.generator == "REAL-test"].set_index("service")[mdl]
    nat = []
    for d in ("DAY1", "DAY2"):
        Ed = E[E.generator == d].set_index("service")[mdl]
        nat.append((Ed / base.loc[Ed.index]).assign(day=int(d[-1])))
    nat = pd.concat(nat).reset_index()
    C = E[E.generator.isin(GENS)].copy()
    ctrl = E[E.generator == "DAY2"].copy()
    ctrl["generator"] = "REAL-ctrl"
    C = pd.concat([ctrl, C], ignore_index=True)
    for m in mdl:
        C[f"U_{m}"] = C[m].to_numpy() / base.loc[C.service, m].to_numpy()
        q = {s: nat.loc[nat.service != s, m].quantile(0.95) for s in C.service.unique()}
        C[f"inad_{m}"] = C[f"U_{m}"] > C.service.map(q)
    C["inadequate"] = C[[f"inad_{m}" for m in mdl]].any(axis=1)
    rows = pd.read_csv(os.path.join(root, "revision", "rows.csv"))
    pool = rows[rows.role == "pool"]
    cand = rows[rows.role == "cand"].copy()
    for t, cols in TESTS.items():
        cand[t] = loso_minp(pool, cand, cols)
    C = C.merge(cand[["service", "generator", "rep"] + list(TESTS)], on=["service", "generator", "rep"], how="left")
    C.to_csv(os.path.join(root, "tstr", "items.csv"), index=False)
    G = C.groupby("generator").agg(**{f"median_U_{m}": (f"U_{m}", "median") for m in mdl},
                                   **{f"inadequate_{m}": (f"inad_{m}", "mean") for m in mdl},
                                   inadequate=("inadequate", "mean"))
    G = G.loc[[g for g in ORDER if g in G.index]]
    A = pd.DataFrame({t: {"AUC": auc(C[t], C.inadequate)} for t in TESTS}).T
    lines = [f"{tag}: {C.service.nunique()} services; natural ratio (days 1 and 2 / test day), median "
             f"{nat[mdl].median().round(3).to_dict()}, 95 % quantile {nat[mdl].quantile(0.95).round(3).to_dict()}", "",
             "Per generator (U = error when trained on the candidate / error when trained on the real test day)",
             G.round(3).to_string(), "", "AUC of each test (1 - min p) for training inadequacy (either model)", A.round(3).to_string()]
    txt = "\n".join(lines)
    open(os.path.join(root, "tstr", "summary_tstr.txt"), "w", encoding="utf-8").write(txt)
    print(txt)
    return G.assign(tag=tag).reset_index(), A.assign(tag=tag).reset_index().rename(columns={"index": "test"})


def combined():
    Gs, As = [], []
    for t in ["services", "services_conf", "services_o2", "services_conf_o2", "services_o3", "services_conf_o3"]:
        if os.path.exists(os.path.join("results", t, "tstr", "rows.csv")):
            g, a = analyse(t)
            Gs.append(g); As.append(a)
    G, A = pd.concat(Gs), pd.concat(As)
    out = os.path.join("results", "tstr_services")
    os.makedirs(out, exist_ok=True)
    G.to_csv(os.path.join(out, "by_generator_all.csv"), index=False)
    A.to_csv(os.path.join(out, "auc_all.csv"), index=False)
    with open(os.path.join(out, "summary_tstr_all.txt"), "w", encoding="utf-8") as f:
        pd.set_option("display.width", 250)
        f.write("Share of training-inadequate samples by generator\n" + G.pivot(index="generator", columns="tag", values="inadequate").round(3).to_string() + "\n\n")
        for m in ["ridge", "gbt"]:
            f.write(f"Median U ({m})\n" + G.pivot(index="generator", columns="tag", values=f"median_U_{m}").round(3).to_string() + "\n\n")
        f.write("AUC for training inadequacy\n" + A.pivot(index="test", columns="tag", values="AUC").round(3).to_string() + "\n")
    print(open(os.path.join(out, "summary_tstr_all.txt"), encoding="utf-8").read())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/p2_services.npz")
    ap.add_argument("--split", type=int, default=0)
    ap.add_argument("--tag", default="services")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--all", action="store_true")
    a = ap.parse_args()
    if a.all:
        return combined()
    root = os.path.join("results", a.tag)
    out = os.path.join(root, "tstr")
    os.makedirs(out, exist_ok=True)
    os.makedirs("logs", exist_ok=True)
    f_rows = os.path.join(out, "rows.csv")
    done = pd.read_csv(f_rows) if os.path.exists(f_rows) else pd.DataFrame(columns=["service"])
    have = set(done.service.astype(int)) if len(done) else set()
    gen_paths = {g: os.path.join(root, "synthetic", f"{g}.npz") for g in GENS if os.path.exists(os.path.join(root, "synthetic", f"{g}.npz"))}
    _init(a.data, a.split, gen_paths)
    jobs = [i for i in range(_G["S"].n) if i not in have]
    log = open(os.path.join("logs", f"33_tstr_{a.tag}.log"), "a", encoding="utf-8")
    msg = f"=== {time.ctime()}  {a.tag}  {_G['S'].n} services  generators {list(gen_paths)}  jobs {len(jobs)}  workers {a.workers}"
    print(msg); log.write(msg + "\n"); log.flush()
    rows = done.to_dict("records")
    t0 = time.time()
    save = lambda: pd.DataFrame(rows).to_csv(f_rows, index=False)
    if a.workers > 1 and jobs:
        import multiprocessing as mproc
        with mproc.get_context("spawn").Pool(a.workers, initializer=_init, initargs=(a.data, a.split, gen_paths)) as pool:
            for k, res in enumerate(pool.imap_unordered(work, jobs, chunksize=4)):
                rows += res
                if k % 50 == 49 or k == len(jobs) - 1:
                    save()
                    m = f"  {k + 1}/{len(jobs)} services, {(time.time() - t0) / 60:.1f} min"
                    print(m, flush=True); log.write(m + "\n"); log.flush()
    else:
        for k, j in enumerate(jobs):
            rows += work(j)
            if k % 50 == 49 or k == len(jobs) - 1:
                save()
                print(f"  {k + 1}/{len(jobs)} services, {(time.time() - t0) / 60:.1f} min", flush=True)
    save()
    log.write(f"=== finished {time.ctime()}, {(time.time() - t0) / 60:.1f} min\n"); log.close()
    analyse(a.tag)


if __name__ == "__main__":
    main()
