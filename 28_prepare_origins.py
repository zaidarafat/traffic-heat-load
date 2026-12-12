"""Paper 2, revision step (17 Nov 2026): rolling-origin replication on two further test days.

    python 28_prepare_origins.py         # reads data/alibaba_ms2022_120h.npz and data/p2_services.npz

Pre-specified before the hours 72-120 of the trace were downloaded:
  origin 2  window hours 24-96:  training hours 24-72, test day hours 72-96
  origin 3  window hours 48-120: training hours 48-96, test day hours 96-120
  (origin 1, the main analysis, is hours 0-72 with test day 48-72.)
The services and their development / confirmation split are those of data/p2_services.npz; a service is
kept in an origin if its requests and CPU are observed in >= 95 % of the window's minutes and it has
traffic in >= 99 % of them (the rules of 20_prepare.py). Minutes missing for more than half of the
services (trace outages) are filled with the same minutes 24 hours later (earlier for the last day);
other gaps are interpolated. All generators, criteria and thresholds are those frozen for origin 1.
Output: data/p2_services_o2.npz, data/p2_services_o3.npz (same format as p2_services.npz).
"""
import numpy as np

DAY = 1440


def fill(a):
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
    pos = {int(m): k for k, m in enumerate(grid)}
    cols = np.array([pos.get(int(m), -1) for m in minutes])
    keep = cols >= 0
    out[:, cols[keep]] = values[:, keep]
    return out


def main():
    d = np.load("data/alibaba_ms2022_120h.npz")
    m = np.load("data/p2_services.npz")
    ids, split = m["ids"], m["split"]
    jr, jc = d["ms_req_ids"], d["ms_cpu_ids"]
    ok_ids = np.isin(ids, jr) & np.isin(ids, jc)
    print(f"services of the main analysis: {len(ids)}; present in the 120-hour file: {ok_ids.sum()}")
    ids, split = ids[ok_ids], split[ok_ids]
    grid = np.arange(120 * 60)
    R = on_grid(d["ms_req"][np.searchsorted(jr, ids)], d["ms_req_minutes"], grid)
    C = on_grid(d["ms_cpu"][np.searchsorted(jc, ids)], d["ms_cpu_minutes"], grid)
    for o, h0 in ((2, 24), (3, 48)):
        w = slice(h0 * 60, (h0 + 72) * 60)
        r, c = R[:, w].copy(), C[:, w].copy()
        T = r.shape[1]
        out_r, out_c = np.isfinite(r).mean(0) < 0.5, np.isfinite(c).mean(0) < 0.5
        print(f"origin {o}: outage minutes requests {out_r.sum()}, CPU {out_c.sum()}")
        for A, ob in ((r, out_r), (c, out_c)):
            idx = np.where(ob)[0]
            src = np.where(idx + DAY < T, idx + DAY, idx - DAY)
            A[:, idx] = A[:, src]
        keep = (np.isfinite(r).mean(1) >= 0.95) & (np.isfinite(c).mean(1) >= 0.95)
        r, c = fill(r), fill(c)
        keep &= (r > 0).mean(1) >= 0.99
        np.savez_compressed(f"data/p2_services_o{o}.npz", req=r[keep], cpu=c[keep], ids=ids[keep], split=split[keep],
                            train_minutes=48 * 60, origin_start_minute=h0 * 60)
        print(f"written data/p2_services_o{o}.npz: {keep.sum()} services "
              f"({(split[keep] == 0).sum()} development, {(split[keep] == 1).sum()} confirmation)")


if __name__ == "__main__":
    main()
