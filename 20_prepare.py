"""Paper 2, step 1: paired request traffic and CPU (heat load) of Alibaba v2022 nodes.

    python 20_prepare.py            # reads data/alibaba_ms2022.npz, writes data/p2_nodes.npz

Rules fixed before any modelling (16 Nov 2026):
  - window: the first 72 hours of the trace at 1-minute resolution (minutes 0-4319);
    training = hours 0-48, test = hours 48-72;
  - trace outages (minutes missing for more than half of the nodes; in CPU: minute 0 and hours 22-25)
    are filled with the same minutes 24 hours later and flagged in `outage` (they lie in the training
    period and are excluded from training windows that need real CPU);
  - a node is used if both its request rate and its CPU are observed in >= 98 % of the other minutes;
    remaining gaps are filled by linear interpolation;
  - the 13-day CPU record of the same nodes is kept (filled the same way) for the long time scales;
  - nodes are split at random (seed 2026) into a development half and a confirmation half.
Alibaba normalises request rates and utilisations; all quantities are therefore relative.

Service level (added 16 Nov 2026, after node-level CPU turned out to be almost flat and nearly
uncorrelated with node requests): request rate and mean container CPU per microservice for the same
72 hours; a service is used if both are observed in >= 95 % of the minutes; gaps are interpolated;
services are split at random (seed 2027) into development and confirmation halves.
Output: data/p2_nodes.npz and data/p2_services.npz.
"""
import os
import sys
import numpy as np

MIN72 = 72 * 60


def fill(a):
    """Linear interpolation of NaNs along the last axis (edges: nearest value)."""
    a = a.astype(np.float32).copy()
    t = np.arange(a.shape[1])
    for i in range(len(a)):
        ok = np.isfinite(a[i])
        if ok.all() or not ok.any():
            continue
        a[i, ~ok] = np.interp(t[~ok], t[ok], a[i, ok])
    return a


def on_grid(values, minutes, grid):
    out = np.full((values.shape[0], len(grid)), np.nan, np.float32)
    pos = {m: k for k, m in enumerate(grid)}
    cols = np.array([pos.get(int(m), -1) for m in minutes])
    keep = cols >= 0
    out[:, cols[keep]] = values[:, keep]
    return out


def main():
    src = sys.argv[1] if len(sys.argv) > 1 else "data/alibaba_ms2022.npz"
    d = np.load(src)
    ic, ir = d["node_cpu_ids"], d["node_req_ids"]
    common = np.intersect1d(ic, ir)
    grid72 = np.arange(MIN72)
    C = on_grid(d["node_cpu"][np.searchsorted(ic, common)], d["node_cpu_minutes"], grid72)
    R = on_grid(d["node_req"][np.searchsorted(ir, common)], d["node_req_minutes"], grid72)
    out_c = np.isfinite(C).mean(0) < 0.5
    out_r = np.isfinite(R).mean(0) < 0.5
    outage = out_c | out_r
    print(f"outage minutes (missing for > 50 % of nodes): CPU {out_c.sum()}, requests {out_r.sum()}")
    fc, fr = np.isfinite(C[:, ~outage]).mean(1), np.isfinite(R[:, ~outage]).mean(1)
    good = (fc >= 0.98) & (fr >= 0.98)
    print(f"nodes with both series: {len(common)}; observed >= 98 % in both: {good.sum()}")
    print(f"minutes observed (median over nodes): CPU {np.median(fc):.3f}, requests {np.median(fr):.3f}")
    ids = common[good]
    C, R = C[good], R[good]
    for A, o in ((C, out_c), (R, out_r)):              # outages: same minutes one day later
        idx = np.where(o)[0]
        src_idx = np.where(idx + 1440 < MIN72, idx + 1440, idx - 1440)
        A[:, idx] = A[:, src_idx]
    C, R = fill(C), fill(R)
    m13 = d["node_cpu_minutes"]
    grid13 = np.arange(0, int(m13.max()) + 1)
    C13 = on_grid(d["node_cpu"][np.searchsorted(ic, ids)], m13, grid13)
    f13 = np.isfinite(C13).mean(1)
    print(f"13-day CPU: {len(grid13)} minutes, observed median {np.median(f13):.3f}, nodes >= 90 %: {(f13 >= 0.9).sum()}")
    C13 = fill(C13)
    rng = np.random.default_rng(2026)
    split = np.zeros(len(ids), np.int8)                 # 0 development, 1 confirmation
    split[rng.permutation(len(ids))[len(ids) // 2:]] = 1
    os.makedirs("data", exist_ok=True)
    np.savez_compressed("data/p2_nodes.npz", req=R, cpu=C, ids=ids, split=split, cpu13=C13.astype(np.float32),
                        cpu13_obs=f13.astype(np.float32), train_minutes=48 * 60, outage=outage)
    print(f"written data/p2_nodes.npz: {len(ids)} nodes ({(split == 0).sum()} development, {(split == 1).sum()} confirmation)")

    # ---- service level
    jr, jc = d["ms_req_ids"], d["ms_cpu_ids"]
    cs = np.intersect1d(jr, jc)
    SR = on_grid(d["ms_req"][np.searchsorted(jr, cs)], d["ms_req_minutes"], grid72)
    SC = on_grid(d["ms_cpu"][np.searchsorted(jc, cs)], d["ms_cpu_minutes"], grid72)
    ok = (np.isfinite(SR).mean(1) >= 0.95) & (np.isfinite(SC).mean(1) >= 0.95)
    sids = cs[ok]
    SR, SC = fill(SR[ok]), fill(SC[ok])
    pos = (SR > 0).mean(1) >= 0.99                       # services with traffic in almost every minute
    sids, SR, SC = sids[pos], SR[pos], SC[pos]
    rng = np.random.default_rng(2027)
    ssplit = np.zeros(len(sids), np.int8)
    ssplit[rng.permutation(len(sids))[len(sids) // 2:]] = 1
    np.savez_compressed("data/p2_services.npz", req=SR, cpu=SC, ids=sids, split=ssplit, train_minutes=48 * 60)
    print(f"written data/p2_services.npz: {len(sids)} services with requests and CPU observed >= 95 % "
          f"and traffic in >= 99 % of minutes ({(ssplit == 0).sum()} development, {(ssplit == 1).sum()} confirmation)")


if __name__ == "__main__":
    main()
