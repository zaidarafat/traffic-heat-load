"""Paper 1, Section 5.2 (Table 7): the calibrated adequacy test on real traffic.

Version 3 (8 Nov 2026), decided on the CESNET development data after version 2 failed its own
validity check (the twin bootstrap accepted held-out real traffic in only 35 % of cases, i.e. a
model-based null underestimates the variability between real periods). It is frozen before any
confirmation run and applied unchanged to every confirmation dataset.

  * null = model-free, pooled over all eligible sources of the same dataset (data/<name>_pool.npz,
    e.g. 201 CESNET institutions): for every pool source, the discrepancies between its own
    reference period and each disjoint training block of the same length (two blocks per source);
    a candidate of source s is compared with the pool without source s (leave-one-source-out);
    the published metrics use the first --pool_pub pool sources (they need a trained network each);
  * per-criterion p-value = (1 + #{pool >= e}) / (B + 1);
  * global decision: calibrated minimum p-value (Westfall-Young type): the threshold is the
    5 % quantile of the minimum p-value of the pool members themselves (each against the pool
    without its own source); this keeps the global level at about 5 % for any dependence between
    criteria and for a small B, where the Bonferroni threshold 0.05 / K cannot be reached;
  * the published metrics get exactly the same null and the same decision rule (single metric:
    accept if p > 0.05);
  * candidates: the real control period (REAL-ctrl) and three series of each generator;
  * REAL-ctrl acceptance is reported as a check; it mixes calibration and genuine non-stationarity
    (the control period lies in a different season than the reference).

    python 12_real_test.py --data data/cesnet_institutions.npz
    python 12_real_test.py --data data/geant.npz --published 0
"""
import argparse
import importlib.util
import os
import sys
import time
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from trafficfid.dataset_env import set_from_argv
set_from_argv()
from trafficfid.config import WEEK, EVAL_WEEKS, ALL_GENERATORS
from trafficfid.data import load, split
from trafficfid import series_criteria as sc

spec = importlib.util.spec_from_file_location("bench", os.path.join(os.path.dirname(os.path.abspath(__file__)), "06_defect_benchmark.py"))
bench = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bench)
CRIT8, our_errors = bench.CRIT8, bench.our_errors
PUB = ["discriminative", "predictive", "context_fid", "precision", "recall", "authenticity"]


def pval(v, null, larger_is_worse=True):
    null = np.asarray(null, float)
    k = (null >= v).sum() if larger_is_worse else (null <= v).sum()
    return (1 + k) / (len(null) + 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--published", type=int, default=1, help="1 = also run the published metrics")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--pool_pub", type=int, default=100)
    a = ap.parse_args()
    tag = os.path.splitext(os.path.basename(a.data))[0]
    root = os.path.join("results", tag)
    out = os.path.join(root, "real_test_v3")
    os.makedirs(out, exist_ok=True)
    sys.stdout = bench.Tee(os.path.join("logs", f"12_real_test_v3_{tag}.log"))
    X, names = load(a.data)
    pool_path = a.data.replace(".npz", "_pool.npz")
    if os.path.exists(pool_path):
        XP, pnames = load(pool_path)
    else:
        print(f"WARNING: {pool_path} not found - the pool is built from the candidate sources only")
        XP, pnames = X, names
    gens = {g: np.load(os.path.join(root, "synthetic", f"{g}.npz"))["Y"] for g in ALL_GENERATORS
            if os.path.exists(os.path.join(root, "synthetic", f"{g}.npz"))}
    n = EVAL_WEEKS * WEEK
    if a.published:
        import torch
        from trafficfid import published_metrics as pm
        dev = ("cuda" if torch.cuda.is_available() else "cpu") if a.device == "auto" else a.device
        PC = pm.SETTINGS["full"]
    print(f"=== {time.ctime()}  {a.data}  {len(X)} sources  generators {list(gens)}  published {bool(a.published)}")
    t0 = time.time()
    f_rows = os.path.join(out, "raw_rows.csv")
    def _key(v):
        try:
            return repr(float(v))
        except (TypeError, ValueError):
            return str(v)
    done = pd.read_csv(f_rows) if os.path.exists(f_rows) else pd.DataFrame()
    if len(done):
        # source names are read back as numbers; compare them in one canonical form and drop rows that an
        # earlier resumed run evaluated twice (14 Nov 2026: the pool was re-evaluated once by mistake)
        k = done["source"].map(_key)
        dup = pd.DataFrame({"r": done["role"], "s": k, "g": done["generator"], "p": done["rep"]}).duplicated()
        if dup.any():
            print(f"removed {int(dup.sum())} duplicated rows from {f_rows}")
            done = done[~dup.values].reset_index(drop=True)
            done.to_csv(f_rows, index=False)
    rows = done.to_dict("records")
    have = set(zip(done["role"], done["source"].map(_key))) if len(done) else set()

    def evaluate(role, source_name, x, cand_items, with_pub, seed):
        rng = np.random.default_rng([17, seed])
        p = split(x)
        ref, train = p["ref"], p["train"]
        rs = sc.reference_stats(ref, rng=rng)
        rs["prof"] = sc.tow_profile(ref)
        vt = sc.vt_curve(ref)
        items = cand_items(p)
        if with_pub:
            lmu, lsd = np.log1p(ref).mean(), np.log1p(ref).std() + 1e-12
            z = lambda v: (np.log1p(np.maximum(v, 0)) - lmu) / lsd
            enc = pm.train_encoder(z(train), PC["enc_steps"], dev, seed=seed)
            w_ref = pm.windows(z(ref), PC["n_win"], rng)
            e_ref = pm.embed(enc, w_ref, dev)
            e_tr = pm.embed(enc, pm.windows(z(train), PC["n_win"], rng), dev)
        out_ = []
        for k, (g, r, y) in enumerate(items):
            y = np.clip(np.nan_to_num(y, nan=0, posinf=100 * ref.max()), 0, 100 * ref.max())
            row = {"role": role, "source": source_name, "generator": g, "rep": r, **our_errors(y, ref, rs, vt, rng)}
            if with_pub:
                w = pm.windows(z(y), PC["n_win"], rng)
                e = pm.embed(enc, w, dev)
                pr, rc = pm.precision_recall(e_ref, e)
                row.update({"discriminative": pm.discriminative(w_ref, w, PC["clf_steps"], dev, k),
                            "predictive": pm.predictive(w_ref, w, PC["clf_steps"], dev, k),
                            "context_fid": pm.frechet(e_ref, e), "precision": pr, "recall": rc,
                            "authenticity": pm.authenticity(e_tr, e)})
            out_.append(row)
        return out_

    blocks = lambda p: [("POOL", b, p["train"][b * n:(b + 1) * n]) for b in range(len(p["train"]) // n)]
    for j, x in enumerate(XP):
        if ("pool", _key(pnames[j])) in have:
            continue
        rows += evaluate("pool", str(pnames[j]), x, blocks, bool(a.published) and j < a.pool_pub, 100000 + j)
        if j % 10 == 9 or j == len(XP) - 1:
            pd.DataFrame(rows).to_csv(f_rows, index=False)
            print(f"  pool source {j + 1}/{len(XP)}, {(time.time() - t0) / 60:.1f} min", flush=True)
    # generators already evaluated per candidate source (new generators, e.g. from 15_published_generators.py,
    # are added to earlier runs without re-evaluating the old ones)
    done_g = {}
    if len(done):
        for (src, g) in set(zip(done.loc[done.role == "cand", "source"].astype(str), done.loc[done.role == "cand", "generator"])):
            done_g.setdefault(_key(src), set()).add(g)
    for s, x in enumerate(X):
        old_g = done_g.get(_key(names[s]), set())
        new_g = [g for g in gens if g not in old_g]
        if ("cand", _key(names[s])) in have and not new_g:
            continue
        with_ctrl = "REAL-ctrl" not in old_g
        ci = lambda p, s=s, new_g=new_g, with_ctrl=with_ctrl: ([("REAL-ctrl", 0, p["ctrl"])] if with_ctrl else []) + \
            [(g, r, gens[g][s, r].astype(float)) for g in new_g for r in range(gens[g].shape[1])]
        rows += evaluate("cand", str(names[s]), x, ci, bool(a.published), s)
        pd.DataFrame(rows).to_csv(f_rows, index=False)
        print(f"  candidate source {s + 1}/{len(X)} ({names[s]}), {(time.time() - t0) / 60:.1f} min", flush=True)

    D = pd.DataFrame(rows)
    D["source"] = D["source"].astype(str)
    pool = D[D.role == "pool"]
    cand = D[D.role == "cand"]
    pub = [m for m in PUB if m in D]
    from trafficfid.published_metrics import HIGHER_IS_BETTER as HIB

    def pvals(row, P):
        ps = {c: pval(row[c], P[c]) for c in CRIT8}
        for m in pub:
            Pm = P[m].dropna()
            ps[m] = pval(row[m], Pm, larger_is_worse=not HIB[m]) if len(Pm) and pd.notna(row.get(m)) else np.nan
        return ps
    # calibrated min-p threshold from the pool itself (leave-one-source-out)
    minp = [min(pvals(r, pool[pool.source != r.source])[c] for c in CRIT8) for _, r in pool.iterrows()]
    # largest threshold whose rejection rate on the pool itself is <= 5 % (conservative with ties)
    mp = np.array(minp)
    cand_t = [t for t in np.unique(mp) if np.mean(mp <= t) <= 0.05]
    thr = float(max(cand_t)) if cand_t else 0.0
    out_rows = []
    for _, r in cand.iterrows():
        ps = pvals(r, pool[pool.source != r.source])
        out_rows.append({"source": r.source, "generator": r.generator, "rep": r.rep, **{f"p_{k}": v for k, v in ps.items()},
                         "accept_test": min(ps[c] for c in CRIT8) > thr,
                         "accept_marginal": min(ps["KS"], ps["W1"]) > 0.025})
    R = pd.DataFrame(out_rows)
    R.to_csv(os.path.join(out, "pvalues.csv"), index=False)
    acc = R.groupby("generator")[["accept_test", "accept_marginal"]].mean()
    for c in ["ACF_err", "H_err", "VT_err", "PROF_err"] + pub:
        acc[c] = R.groupby("generator")[f"p_{c}"].apply(lambda v: (v > 0.05).mean())
    order = [g for g in ALL_GENERATORS if g in acc.index]
    acc = acc.loc[order]
    acc.to_csv(os.path.join(out, "acceptance_by_generator.csv"))
    with open(os.path.join(out, "summary_real_test_v3.txt"), "w", encoding="utf-8") as f:
        pd.set_option("display.width", 220)
        f.write(f"{a.data}: {len(X)} sources, pool {len(pool)} discrepancies from {pool.source.nunique()} sources, calibrated min-p threshold {thr:.4f}\n")
        f.write(f"pool self-check (leave-one-source-out): share of pool members rejected = {np.mean(np.array(minp) <= thr):.3f}\n\n")
        f.write("Acceptance rate by generator (accept_test = proposed test, 8 criteria, calibrated min-p)\n" + acc.round(2).to_string() + "\n")
    print(open(os.path.join(out, "summary_real_test_v3.txt"), encoding="utf-8").read())
    print(f"finished in {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
