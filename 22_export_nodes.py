"""Paper 2, step 3: node background heat load in the format of the Paper 1 pipeline.

    python 22_export_nodes.py              # development half  -> data/p2_bg_nodes.npz (+ _pool.npz)
    python 22_export_nodes.py --split 1    # confirmation half -> data/p2_bg_nodes_conf.npz (+ _pool.npz)

Rules fixed 16 Nov 2026, before any generator was trained on node CPU:
  - 13-day CPU of the nodes of data/p2_nodes.npz with >= 90 % observed minutes, averaged to 5 minutes
    (288 intervals per day, 3744 per node), in percent;
  - the seasonal period of the pipeline is one day (period = 288), so the "weeks" of Paper 1 are days:
    13 periods, training days 1-6, reference 7-9, control 10-12 (day 13 unused);
  - test sources: the 20 nodes with the largest mean CPU (the hottest nodes matter most for cooling);
    null pool: all eligible nodes of the same half.
"""
import argparse
import numpy as np

AGG = 5


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", type=int, default=0)
    ap.add_argument("--n", type=int, default=20)
    a = ap.parse_args()
    d = np.load("data/p2_nodes.npz")
    sel = np.where((d["split"] == a.split) & (d["cpu13_obs"] >= 0.9))[0]
    X = d["cpu13"][sel].astype(float)
    k = X.shape[1] // AGG
    X = 100 * X[:, :k * AGG].reshape(len(X), k, AGG).mean(2)
    days = X.shape[1] // 288
    X = X[:, :days * 288]
    names = np.array([str(i) for i in d["ids"][sel]])
    top = np.argsort(-X.mean(1))[:a.n]
    tag = "p2_bg_nodes" + ("_conf" if a.split else "")
    meta = dict(slots_per_day=288, period=288, n_weeks=days, feature="node CPU utilisation (%), 5-min mean")
    np.savez_compressed(f"data/{tag}.npz", X=X[top].astype(np.float32), names=names[top], **meta)
    np.savez_compressed(f"data/{tag}_pool.npz", X=X.astype(np.float32), names=names, **meta)
    print(f"written data/{tag}.npz ({len(top)} test nodes) and data/{tag}_pool.npz ({len(X)} nodes); "
          f"{days} days x 288 intervals; mean CPU of test nodes {X[top].mean():.1f} %, of all {X.mean():.1f} %")


if __name__ == "__main__":
    main()
