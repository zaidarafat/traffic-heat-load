"""Paper 2, step 4 (option B): request traffic and CPU of Alibaba microservices (trace v2022).

Streams the archives one by one (download -> aggregate -> delete), so only one archive is on disk
at a time. Source: https://github.com/alibaba/clusterdata/tree/master/cluster-trace-microservices-v2022

    python 10_get_ms2022.py                    # node CPU for 13 days + requests/CPU for the first 24 h
    python 10_get_ms2022.py --hours 48         # requests/CPU for the first 48 h
    python 10_get_ms2022.py --hours 72         # Paper 2 main window (decided 15 Nov 2026): 48 h train, 24 h test
    python 10_get_ms2022.py --demo             # synthetic archives, pipeline test

Aggregates (1-minute bins):
  node_cpu   mean CPU utilisation per bare-metal node (NodeMetrics, all 13 days; nodes with id % 20 == 0)
  node_req   sum over the containers of a node of providerrpc_mcr + http_mcr (incoming calls)
  ms_req     the same sum per microservice;  ms_cpu  mean container CPU per microservice (MSMetrics)
Rates and utilisations are max-min normalised by Alibaba; sums are therefore relative quantities.
Resumable: finished archives are listed in alibaba_ms2022/done.txt.
Window fixed before download (7 Nov 2026): the first --hours hours of the trace, default 24.
"""
import argparse
import io
import os
import queue
import sys
import tarfile
import threading
import time
import numpy as np
import pandas as pd

BASE = "https://aliopentrace.oss-cn-beijing.aliyuncs.com/v2022MicroservicesTraces/"
KINDS = {"node": ("NodeMetricsUpdate/NodeMetricsUpdate", 720),
         "ms": ("MSMetricsUpdate/MSMetricsUpdate", 30),
         "mcr": ("MCRRTUpdate/MCRRTUpdate", 3)}
FOLDER = "alibaba_ms2022"
NODE_SUBSAMPLE = 20       # node CPU kept for nodes whose numeric id is divisible by 20 (about 2000 of 40000)


class Tee:
    def __init__(self, path):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        self.f = open(path, "a", encoding="utf-8")
        self.o = sys.stdout

    def write(self, s):
        self.o.write(s); self.f.write(s); self.f.flush()

    def flush(self):
        self.o.flush(); self.f.flush()


class _Reader(io.RawIOBase):
    def __init__(self, f):
        self.f = f

    def readable(self):
        return True

    def seekable(self):
        return False

    def readinto(self, b):
        data = self.f.read(len(b))
        b[:len(data)] = data
        return len(data)


def frames(path, chunksize=3_000_000):
    """Yield DataFrames (lower-case column names) for every CSV in a .tar.gz archive."""
    with tarfile.open(path, "r|gz") as tar:
        for m in tar:
            if not m.isfile() or not m.name.endswith(".csv"):
                continue
            f = io.BufferedReader(_Reader(tar.extractfile(m)), 1 << 22)
            for ch in pd.read_csv(f, chunksize=chunksize):
                ch.columns = [c.strip().lower() for c in ch.columns]
                yield ch


def num_id(s):
    return pd.to_numeric(s.astype(str).str.extract(r"(\d+)$")[0], errors="coerce")


def aggregate(kind, path):
    parts = []
    for ch in frames(path):
        ch["minute"] = (pd.to_numeric(ch["timestamp"], errors="coerce") // 60000).astype("Int64")
        if kind == "node":
            ch["node"] = num_id(ch["nodeid"])
            ch = ch[ch["node"] % NODE_SUBSAMPLE == 0]        # fixed 1-in-20 subset of nodes (memory)
            g = ch.groupby(["node", "minute"])["cpu_utilization"].agg(["sum", "count"])
            parts.append(g)
        elif kind == "ms":
            ch["ms"] = num_id(ch["msname"])
            g = ch.groupby(["ms", "minute"])["cpu_utilization"].agg(["sum", "count"])
            parts.append(g)
        else:
            req = sum(pd.to_numeric(ch[c], errors="coerce").fillna(0) for c in ("providerrpc_mcr", "http_mcr") if c in ch)
            ch["req"] = req
            ch["node"] = num_id(ch["nodeid"])
            ch["ms"] = num_id(ch["msname"])
            parts.append(("node", ch.groupby(["node", "minute"])["req"].sum()))
            parts.append(("ms", ch.groupby(["ms", "minute"])["req"].sum()))
    if kind in ("node", "ms"):
        return {kind + "_cpu": pd.concat(parts).groupby(level=[0, 1]).sum()}
    return {"node_req": pd.concat([p for k, p in parts if k == "node"]).groupby(level=[0, 1]).sum(),
            "ms_req": pd.concat([p for k, p in parts if k == "ms"]).groupby(level=[0, 1]).sum()}


def download(url, path, demo):
    if demo:
        return path
    import requests
    if os.path.exists(path):                        # a complete archive already on disk (e.g. downloaded by hand)
        try:
            import gzip
            with gzip.open(path, "rb") as g:
                while g.read(1 << 24):
                    pass
            return path
        except Exception:
            pass                                    # incomplete: resume it below
    for attempt in range(2000):                     # waits up to about 17 h for the connection to return
        try:
            done = os.path.getsize(path) if os.path.exists(path) else 0
            hdr = {"Range": f"bytes={done}-"} if done else {}
            with requests.get(url, headers=hdr, stream=True, timeout=120) as r:
                if r.status_code == 416:
                    return path
                r.raise_for_status()
                with open(path, "ab") as f:
                    for c in r.iter_content(1 << 20):
                        f.write(c)
            return path
        except Exception as e:
            print(f"    download error ({e}); retry {attempt + 1} in 30 s", flush=True)
            time.sleep(30)
    raise RuntimeError("download failed: " + url)


def make_demo_archive(kind, idx, path, rng):
    span = KINDS[kind][1]
    t0 = idx * span
    rows = []
    for minute in range(t0, t0 + span):
        for node in range(5):
            if kind == "node":
                rows.append({"timestamp": minute * 60000, "nodeid": f"NODE_{node}", "cpu_utilization": rng.random(),
                             "memory_utilization": 0.5})
            else:
                for ms in range(3):
                    if kind == "ms":
                        rows.append({"timestamp": minute * 60000, "msname": f"MS_{ms}", "msinstanceid": f"MS_{ms}_POD_{node}",
                                     "nodeid": f"NODE_{node}", "cpu_utilization": rng.random(), "memory_utilization": 0.4})
                    else:
                        rows.append({"timestamp": minute * 60000, "msname": f"MS_{ms}", "msinstanceid": f"MS_{ms}_POD_{node}",
                                     "nodeid": f"NODE_{node}", "providerrpc_rt": 1.0, "providerrpc_mcr": rng.random(),
                                     "http_mcr": 0.0, "consumerrpc_mcr": 0.1})
    raw = pd.DataFrame(rows).to_csv(index=False).encode()
    with tarfile.open(path, "w:gz") as tar:
        info = tarfile.TarInfo(f"{kind}_{idx}.csv")
        info.size = len(raw)
        tar.addfile(info, io.BytesIO(raw))
    return path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hours", type=int, default=24)
    ap.add_argument("--node_days", type=int, default=13)
    ap.add_argument("--demo", action="store_true")
    ap.add_argument("--top_ms", type=int, default=3000)
    ap.add_argument("--out", default=None, help="output npz (default data/alibaba_ms2022.npz)")
    ap.add_argument("--ids", default=None, help="npz with key 'ids': keep exactly these microservices (rolling-origin extension)")
    a = ap.parse_args()
    folder = FOLDER + ("_demo" if a.demo else "")
    os.makedirs(os.path.join(folder, "parts"), exist_ok=True)
    sys.stdout = Tee(f"logs/10_get_ms2022{'_demo' if a.demo else ''}.log")
    hours = 1 if a.demo else a.hours
    node_days = 1 if a.demo else a.node_days
    jobs = [("node", i) for i in range(node_days * 1440 // 720)]
    jobs += [("ms", i) for i in range(hours * 60 // 30)]
    jobs += [("mcr", i) for i in range(hours * 60 // 3)]
    done_f = os.path.join(folder, "done.txt")
    done = set(open(done_f).read().split()) if os.path.exists(done_f) else set()
    todo = [j for j in jobs if f"{j[0]}_{j[1]}" not in done]
    print(f"=== {time.ctime()}  {len(jobs)} archives, {len(todo)} to do")
    rng = np.random.default_rng(0)

    q = queue.Queue(maxsize=1)                      # prefetch the next archive while one is processed

    def producer():
        try:
            for kind, i in todo:
                path = os.path.join(folder, f"{kind}_{i}.tar.gz")
                if a.demo:
                    make_demo_archive(kind, i, path, rng)
                else:
                    download(BASE + f"{KINDS[kind][0]}_{i}.tar.gz", path, a.demo)
                q.put((kind, i, path))
        except Exception as e:                      # stop cleanly instead of waiting forever
            print(f"STOPPED: {e}. Run the same command again to continue.", flush=True)
            q.put("error")
            return
        q.put(None)

    threading.Thread(target=producer, daemon=True).start()
    t0, k = time.time(), 0
    while True:
        item = q.get()
        if item is None:
            break
        if item == "error":
            sys.exit(1)
        kind, i, path = item
        res = aggregate(kind, path)
        for name, s in res.items():
            (s if isinstance(s, pd.DataFrame) else s.to_frame("value")).to_csv(
                os.path.join(folder, "parts", f"{name}_{kind}_{i}.csv.gz"))
        os.remove(path)
        with open(done_f, "a") as f:
            f.write(f"{kind}_{i}\n")
        k += 1
        el = time.time() - t0
        print(f"  {kind}_{i} done  ({k}/{len(todo)}, {el / 60:.1f} min, eta {el / k * (len(todo) - k) / 3600:.1f} h)", flush=True)

    # ---- combine into dense matrices
    # memory-light (15 Nov 2026, for --hours 72): node requests only for the node-CPU subset (id % 20 == 0),
    # microservices only the --top_ms with the largest total request rate; the window is unchanged
    out = {}
    top_ms = set(np.load(a.ids)["ids"].tolist()) if a.ids else None
    for name in ("node_cpu", "node_req", "ms_req", "ms_cpu"):
        fs = [f for f in os.listdir(os.path.join(folder, "parts")) if f.startswith(name + "_")]
        if not fs:
            continue
        dfs = []
        for f in fs:
            d = pd.read_csv(os.path.join(folder, "parts", f))
            if name == "node_req":
                d = d[d[d.columns[0]] % NODE_SUBSAMPLE == 0]
            if name in ("ms_req", "ms_cpu") and top_ms is not None:
                d = d[d[d.columns[0]].isin(top_ms)]
            dfs.append(d)
        df = pd.concat(dfs)
        key = df.columns[0]
        if name == "ms_req" and not a.ids:
            top_ms = set(df.groupby(key)["value"].sum().nlargest(a.top_ms).index)
            df = df[df[key].isin(top_ms)]
        if "count" in df:
            g = df.groupby([key, "minute"])[["sum", "count"]].sum()
            v = g["sum"] / g["count"]
        else:
            v = df.groupby([key, "minute"])["value"].sum()
        m = v.unstack("minute")
        out[name] = m.to_numpy(np.float32)
        out[name + "_ids"] = m.index.to_numpy()
        out[name + "_minutes"] = m.columns.to_numpy()
        print(f"{name}: {m.shape[0]} ids x {m.shape[1]} minutes, observed {np.isfinite(out[name]).mean():.3f}")
    os.makedirs("data", exist_ok=True)
    dst = "data/alibaba_ms2022_demo.npz" if a.demo else (a.out or "data/alibaba_ms2022.npz")
    np.savez_compressed(dst, **out)
    print(f"written {dst}")


if __name__ == "__main__":
    main()
