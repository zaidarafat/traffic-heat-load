"""Step 6 (Paper 1, contribution c): defect-injection benchmark with graded severities.

For every CESNET series a statistical twin is fitted on the real training weeks (trafficfid/twin.py).
Independent twin samples give the exact null distribution of every metric; each defect is then
injected at severities 0 ... 1 and the detection power of every metric is measured.

    python 06_defect_benchmark.py --data data/cesnet_institutions.npz                 # our criteria, all series
    python 06_defect_benchmark.py --data data/cesnet_institutions.npz --published 10  # + published metrics on 10 series
    python 06_defect_benchmark.py --data data/demo.npz --mode quick --published 2

Pre-specified (7 Nov 2026), before any run:
  * reference = one twin sample of 10 weeks; null = N0 further independent twin samples
    (N0 = 199 for the statistical criteria, 39 for the published metrics, which need a trained network);
  * a metric detects a candidate if its empirical p-value against the null is <= 0.05;
  * Q6 = geometric mean of the six criteria of Chapter 2 with u_i = 95 % null quantile; Q7 adds the
    variance-time criterion; both are tested by their own (leave-one-out) null distribution;
  * Holm: global Holm/Bonferroni test over the seven criterion p-values at level 0.05;
  * type I error = detection rate at severity 0 (independent twin samples not used in the null);
  * R replicates per (defect, severity).
Version 2 (7 Nov 2026, after the first full run; both versions are reported):
  * the twin no longer re-standardises its fGn path per sample, which had removed the slow level
    fluctuations of LRD traffic and made the 'memorise' defect partly a level defect;
  * a time-of-week profile criterion (PROF) is added, because no metric detected the 'phase'
    defect in version 1; Holm8/Q8 include it, Holm7/Q7 keep the pre-specified set.
"""
import argparse
import os
import sys
import time
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from trafficfid.dataset_env import set_from_argv
set_from_argv()
from trafficfid.config import WEEK, EVAL_WEEKS
from trafficfid.data import load, split
from trafficfid import series_criteria as sc
from trafficfid.twin import Twin, DEFECTS, SEVERITIES

CRIT7 = sc.CRITERIA + ["VT_err"]
CRIT8 = CRIT7 + ["PROF_err"]          # v2: time-of-week profile criterion
MODES = {"quick": {"N0": 39, "R": 2, "N0p": 19, "Rp": 1},
         "full": {"N0": 199, "R": 10, "N0p": 39, "Rp": 3}}


class Tee:
    def __init__(self, path):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        self.f = open(path, "a", encoding="utf-8")
        self.o = sys.stdout

    def write(self, s):
        self.o.write(s); self.f.write(s); self.f.flush()

    def flush(self):
        self.o.flush(); self.f.flush()


def our_errors(x, ref, rs, vt_ref, rng):
    e = sc.errors(x, ref, rs, rng=rng)
    e["VT_err"] = sc.vt_err(x, vt_ref)
    e["PROF_err"] = sc.prof_err(x, rs["prof"])
    return e


def pval(value, null, larger_is_worse=True):
    null = np.asarray(null)
    k = (null >= value).sum() if larger_is_worse else (null <= value).sum()
    return (1 + k) / (len(null) + 1)


def qscore(e, u, names):
    return float(np.exp(np.mean([np.log(max(np.exp(-max(0.0, e[c] - u[c]) / u[c]), 1e-12)) for c in names])))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--mode", choices=["quick", "full"], default="full")
    ap.add_argument("--published", type=int, default=0, help="number of series on which published metrics are also run")
    ap.add_argument("--device", default="auto")
    a = ap.parse_args()
    M = MODES[a.mode]
    tag = os.path.splitext(os.path.basename(a.data))[0] + ("_quick" if a.mode == "quick" else "")
    root = os.path.join("results", tag, "benchmark_v2")
    os.makedirs(root, exist_ok=True)
    sys.stdout = Tee(os.path.join("logs", f"06_benchmark_{tag}.log"))
    X, names = load(a.data)
    n = EVAL_WEEKS * WEEK
    dev = None
    if a.published:
        import torch
        from trafficfid import published_metrics as pm
        dev = ("cuda" if torch.cuda.is_available() else "cpu") if a.device == "auto" else a.device
        PC = pm.SETTINGS[a.mode]
    print(f"=== {time.ctime()}  {a.data}  mode {a.mode}  {M}  published on {a.published} series  device {dev}")
    t0 = time.time()

    for s, x in enumerate(X):
        f_rows = os.path.join(root, f"rows_series{s:02d}.csv")
        if os.path.exists(f_rows):
            print(f"  series {s + 1}: exists, skipped"); continue
        rng = np.random.default_rng([11, s])
        tw = Twin(split(x)["train"])
        ttrain = tw.make_train(rng)
        ref = tw.sample(n, rng)
        rs = sc.reference_stats(ref, rng=rng)
        rs["prof"] = sc.tow_profile(ref)
        vt_ref = sc.vt_curve(ref)
        # ---- statistical criteria: null and candidates
        null = [our_errors(tw.sample(n, rng), ref, rs, vt_ref, rng) for _ in range(M["N0"])]
        cands = []
        for d in DEFECTS:
            for sev in SEVERITIES:
                for r in range(M["R"]):
                    y = tw.sample(n, rng, d, sev)
                    cands.append({"defect": d, "severity": sev, "rep": r, "y": y,
                                  "e": our_errors(y, ref, rs, vt_ref, rng)})
        u = {c: max(float(np.quantile([e[c] for e in null], 0.95)), 1e-9) for c in CRIT8}
        nullQ6, nullQ7, nullQ8 = [], [], []
        for i, e in enumerate(null):                     # leave-one-out null of Q
            oth = null[:i] + null[i + 1:]
            ui = {c: max(float(np.quantile([o[c] for o in oth], 0.95)), 1e-9) for c in CRIT8}
            nullQ6.append(qscore(e, ui, sc.CRITERIA)); nullQ7.append(qscore(e, ui, CRIT7)); nullQ8.append(qscore(e, ui, CRIT8))
        rows = []
        for c in cands:
            e = c["e"]
            row = {"series": s, "defect": c["defect"], "severity": c["severity"], "rep": c["rep"]}
            ps = {}
            for k in CRIT8:
                ps[k] = pval(e[k], [o[k] for o in null])
                row[f"p_{k}"] = ps[k]
                row[f"e_{k}"] = e[k]
            q6, q7, q8 = qscore(e, u, sc.CRITERIA), qscore(e, u, CRIT7), qscore(e, u, CRIT8)
            row["Q6"], row["Q7"], row["Q8"] = q6, q7, q8
            row["p_Q6"] = pval(q6, nullQ6, larger_is_worse=False)
            row["p_Q7"] = pval(q7, nullQ7, larger_is_worse=False)
            row["p_Q8"] = pval(q8, nullQ8, larger_is_worse=False)
            row["p_Qmarg"] = min(1.0, 2 * min(ps["KS"], ps["W1"]))       # Bonferroni over the two marginal criteria
            row["p_Holm7"] = min(1.0, len(CRIT7) * min(ps[k] for k in CRIT7))   # global Holm = Bonferroni on the minimum
            row["p_Holm8"] = min(1.0, len(CRIT8) * min(ps.values()))
            rows.append(row)
        # ---- published metrics (subset of series, fewer nulls and replicates)
        if s < a.published:
            lmu, lsd = np.log1p(ref).mean(), np.log1p(ref).std() + 1e-12
            z = lambda v: (np.log1p(np.maximum(v, 0)) - lmu) / lsd
            enc = pm.train_encoder(z(ttrain), PC["enc_steps"], dev, seed=s)
            w_ref = pm.windows(z(ref), PC["n_win"], rng)
            e_ref = pm.embed(enc, w_ref, dev)
            e_tr = pm.embed(enc, pm.windows(z(ttrain), PC["n_win"], rng), dev)

            def pub(y, seed):
                w = pm.windows(z(y), PC["n_win"], rng)
                e = pm.embed(enc, w, dev)
                pr, rc = pm.precision_recall(e_ref, e)
                return {"discriminative": pm.discriminative(w_ref, w, PC["clf_steps"], dev, seed),
                        "predictive": pm.predictive(w_ref, w, PC["clf_steps"], dev, seed),
                        "context_fid": pm.frechet(e_ref, e), "precision": pr, "recall": rc,
                        "authenticity": pm.authenticity(e_tr, e)}
            pnull = [pub(tw.sample(n, rng), 1000 + i) for i in range(M["N0p"])]
            for c, row in zip(cands, rows):
                if c["rep"] >= M["Rp"]:
                    continue
                v = pub(c["y"], c["rep"])
                for m, val in v.items():
                    row[m] = val
                    row[f"p_{m}"] = pval(val, [o[m] for o in pnull], larger_is_worse=not pm.HIGHER_IS_BETTER[m])
        pd.DataFrame(rows).to_csv(f_rows, index=False)
        print(f"  series {s + 1}/{len(X)} ({names[s]}): H_twin {tw.H:.2f}, {len(rows)} candidates, {(time.time() - t0) / 60:.1f} min")

    df = pd.concat([pd.read_csv(os.path.join(root, f)) for f in sorted(os.listdir(root)) if f.startswith("rows_series")])
    df.to_csv(os.path.join(root, "all_benchmark_rows.csv"), index=False)
    tests = ["Q6", "Q7", "Q8", "Holm7", "Holm8", "Qmarg"] + [f"{k}" for k in CRIT8] + \
            [m for m in ["discriminative", "predictive", "context_fid", "precision", "recall", "authenticity"] if f"p_{m}" in df]
    power = []
    for t in tests:
        col = f"p_{t}"
        sub = df[df[col].notna()]
        g = (sub[col] <= 0.05).groupby([sub.defect, sub.severity]).mean().rename(t)
        power.append(g)
    P = pd.concat(power, axis=1)
    P.to_csv(os.path.join(root, "power_by_defect_severity.csv"))
    t1 = P.xs(0.0, level="severity").mean().rename("type_I_error")
    auc_like = P.drop(index=0.0, level="severity").groupby(level="defect").mean()   # mean power over severities > 0
    with open(os.path.join(root, "summary_benchmark.txt"), "w", encoding="utf-8") as f:
        pd.set_option("display.width", 250)
        f.write("Type I error (detection rate at severity 0; nominal 0.05)\n" + t1.round(3).to_string() + "\n\n")
        f.write("Mean detection power over severities 0.1-1, by defect\n" + auc_like.round(2).to_string() + "\n\n")
        f.write("Power at severity 0.3\n" + P.xs(0.3, level="severity").round(2).to_string() + "\n\n")
        f.write("Mean power over all defects and severities > 0\n" + auc_like.mean().round(3).to_string() + "\n")
    print(open(os.path.join(root, "summary_benchmark.txt"), encoding="utf-8").read())
    plot(P, root, tests)
    print(f"finished in {(time.time() - t0) / 60:.1f} min")


def plot(P, root, tests):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    show = [t for t in ["Holm7", "Holm8", "Qmarg", "ACF_err", "discriminative", "predictive", "context_fid", "recall", "authenticity"] if t in tests]
    fig, axs = plt.subplots(2, 4, figsize=(15, 6.5), sharey=True)
    for ax, d in zip(axs.flat, DEFECTS):
        sub = P.xs(d, level="defect")
        for t in show:
            ax.plot(sub.index, sub[t], marker="o", ms=3, lw=2 if t in ("Holm7", "Holm8") else 1, label=t)
        ax.axhline(0.05, color="k", ls=":", lw=0.8)
        ax.set_title(d); ax.set_xlabel("severity"); ax.grid(alpha=0.3); ax.set_ylim(-0.02, 1.02)
    axs[0, 0].set_ylabel("detection power"); axs[1, 0].set_ylabel("detection power")
    axs[0, -1].legend(fontsize=7, loc="lower right")
    fig.tight_layout(); fig.savefig(os.path.join(root, "fig_power_curves.png"), dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    main()
