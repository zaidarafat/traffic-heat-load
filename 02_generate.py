"""Step 2: fit / train all generators on weeks 1-20 of every series and generate REPLICATES synthetic
10-week series per generator and series (aligned with the reference weeks 21-30).

    python 02_generate.py --data data/cesnet_institutions.npz --mode full
    python 02_generate.py --data data/demo.npz --mode quick          # pipeline test, a few minutes on CPU
    python 02_generate.py ... --only DDPM                            # one generator only

Each generator is saved to results/<tag>/synthetic/<name>.npz as soon as it is finished, so the
script can be stopped and restarted: finished generators are skipped (use --force to redo).
"""
import argparse
import os
import sys
import time
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from trafficfid.dataset_env import set_from_argv
set_from_argv()
from trafficfid.config import WEEK, EVAL_WEEKS, REF_WEEKS, REPLICATES, CLASSICAL, NEURAL
from trafficfid.data import load, split
from trafficfid import classical


class Tee:
    def __init__(self, path):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        self.f = open(path, "a", encoding="utf-8")
        self.o = sys.stdout

    def write(self, s):
        self.o.write(s); self.f.write(s); self.f.flush()

    def flush(self):
        self.o.flush(); self.f.flush()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--mode", choices=["quick", "full"], default="full")
    ap.add_argument("--only", nargs="*", default=None)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    tag = os.path.splitext(os.path.basename(a.data))[0] + ("_quick" if a.mode == "quick" else "")
    out = os.path.join("results", tag, "synthetic")
    os.makedirs(out, exist_ok=True)
    sys.stdout = Tee(os.path.join("logs", f"02_generate_{tag}.log"))

    X, names = load(a.data)
    parts = [split(x) for x in X]
    n = EVAL_WEEKS * WEEK
    todo = a.only or (CLASSICAL + NEURAL)
    print(f"=== {time.ctime()}  data {a.data}  series {len(X)}  mode {a.mode}  generators {todo}")

    for g in [g for g in todo if g in CLASSICAL]:
        path = os.path.join(out, f"{g}.npz")
        if os.path.exists(path) and not a.force:
            print(f"{g}: exists, skipped"); continue
        t0 = time.time()
        Y = np.zeros((len(X), REPLICATES, n))
        for s, p in enumerate(parts):
            for r in range(REPLICATES):
                rng = np.random.default_rng([a.seed, s, r, CLASSICAL.index(g)])
                Y[s, r] = classical.generate(g, p["train"], n, rng)
        np.savez_compressed(path, Y=Y.astype(np.float32))
        print(f"{g}: done in {time.time() - t0:.1f} s")

    neural = [g for g in todo if g in NEURAL]
    if not neural:
        return
    import torch
    from trafficfid import neural as nn_gen
    dev = ("cuda" if torch.cuda.is_available() else "cpu") if a.device == "auto" else a.device
    print(f"torch {torch.__version__}, device {dev}" + (f" ({torch.cuda.get_device_name(0)})" if dev == "cuda" else ""))
    prep = nn_gen.Prepared([p["train"] for p in parts])
    print(f"training windows: {len(prep.weeks)} weeks from {prep.n_series} series")
    for g in neural:
        path = os.path.join(out, f"{g}.npz")
        if os.path.exists(path) and not a.force:
            print(f"{g}: exists, skipped"); continue
        t0 = time.time()
        print(f"{g}: training ({nn_gen.STEPS[a.mode][g]} steps)")
        model = nn_gen.train(g, prep, a.mode, dev, a.seed)
        t1 = time.time()
        Y = np.zeros((len(X), REPLICATES, n), dtype=np.float32)
        for s in range(len(X)):
            Y[s] = nn_gen.generate(g, model, prep, s, REPLICATES, EVAL_WEEKS, REF_WEEKS[0] * WEEK, dev)
        lz = np.log1p(Y.astype(float))
        lr = np.log1p(np.stack([p["ref"] for p in parts]))
        print(f"{g}: sanity log1p mean/sd synthetic {lz.mean():.2f}/{lz.std():.2f}  reference {lr.mean():.2f}/{lr.std():.2f}")
        np.savez_compressed(path, Y=Y)
        torch.save(model.state_dict(), os.path.join(out, f"{g}_model.pt"))
        print(f"{g}: trained in {(t1 - t0) / 60:.1f} min, sampled in {(time.time() - t1) / 60:.1f} min")
    print(f"=== finished {time.ctime()}")


if __name__ == "__main__":
    main()
