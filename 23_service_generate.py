"""Paper 2, step 4 (RQ2): traffic-conditioned generation of service CPU for the test day.

    python 23_service_generate.py --mode full                 # development services
    python 23_service_generate.py --mode full --split 1       # confirmation services (after freezing)
    python 23_service_generate.py --mode quick --max_units 40 # pipeline test

Every generator receives the real request traffic of each service and produces REPS = 3 CPU series
for the test day (hours 48-72); models are fitted on hours 0-48 only. Pre-specified 16 Nov 2026.
Output: results/services[_conf][_quick]/synthetic/<generator>.npz with Y (services x 3 x 1440, CPU).
"""
import argparse
import os
import sys
import time
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from heatgen.data import Services, DAY
from heatgen import classical

REPS = 3


class Tee:
    def __init__(self, path):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        self.f = open(path, "a", encoding="utf-8"); self.o = sys.stdout

    def write(self, s):
        self.o.write(s); self.f.write(s); self.f.flush()

    def flush(self):
        self.o.flush(); self.f.flush()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/p2_services.npz")
    ap.add_argument("--split", type=int, default=0)
    ap.add_argument("--mode", choices=["quick", "full"], default="full")
    ap.add_argument("--only", nargs="*", default=None)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--max_units", type=int, default=0)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--tag", default=None, help="results folder (rolling-origin replication, 17 Nov 2026)")
    a = ap.parse_args()
    tag = a.tag or ("services" + ("_conf" if a.split else "") + ("_quick" if a.mode == "quick" else ""))
    out = os.path.join("results", tag, "synthetic")
    os.makedirs(out, exist_ok=True)
    sys.stdout = Tee(os.path.join("logs", f"23_service_generate_{tag}.log"))
    S = Services(a.data, a.split, a.max_units)
    from heatgen.neural import NEURAL
    todo = a.only or (classical.CLASSICAL + NEURAL)
    print(f"=== {time.ctime()}  {S.n} services, split {a.split}, mode {a.mode}, generators {todo}")
    real = S.C[:, S.train:S.train + DAY]
    for g in todo:
        path = os.path.join(out, f"{g}.npz")
        if os.path.exists(path) and not a.force:
            print(f"{g}: exists, skipped"); continue
        t0 = time.time()
        if g in classical.CLASSICAL:
            Ym = np.stack([classical.generate(g, S, i, REPS, np.random.default_rng([i, REPS, len(g)])) for i in range(S.n)])
        else:
            import torch
            from heatgen import neural
            dev = ("cuda" if torch.cuda.is_available() else "cpu") if a.device == "auto" else a.device
            print(f"{g}: training ({neural.STEPS[a.mode][g]} steps) on {dev}")
            Ym = neural.train_and_sample(g, S, a.mode, dev, REPS)
        Y = np.stack([S.to_cpu(Ym[i], i) for i in range(S.n)]).astype(np.float32)
        lz, lr = np.log(Y + 1e-6), np.log(real + 1e-6)
        print(f"{g}: done in {(time.time() - t0) / 60:.1f} min; sanity log CPU mean/sd synthetic "
              f"{lz.mean():.2f}/{lz.std():.2f}, real {lr.mean():.2f}/{lr.std():.2f}, finite {np.isfinite(Y).mean():.3f}")
        np.savez_compressed(path, Y=Y, ids=S.ids)
    print(f"=== finished {time.ctime()}")


if __name__ == "__main__":
    main()
