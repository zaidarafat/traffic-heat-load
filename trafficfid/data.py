"""Loading the exported real-traffic matrix, the train/reference/control split and a synthetic
demo dataset for testing the pipeline before the real data are downloaded."""
import numpy as np
from .config import WEEK, N_WEEKS, TRAIN_WEEKS, REF_WEEKS, CTRL_WEEKS, EVAL_WEEKS
from .generators import fgn


def load(path):
    d = np.load(path, allow_pickle=True)
    X = d["X"].astype(float)
    names = [str(s) for s in d["names"]]
    n = N_WEEKS * WEEK
    if X.shape[1] < n:
        raise ValueError(f"series have {X.shape[1]} slots, {n} expected (40 weeks of 10-minute data)")
    return X[:, :n], names


def split(x):
    def w(a, b):
        return x[a * WEEK:b * WEEK]
    return {"train": w(*TRAIN_WEEKS), "ref": w(*REF_WEEKS), "ctrl": w(*CTRL_WEEKS)}


def replica_windows(train):
    """All 10-week windows of the training period, shifted by one week (11 windows for 20 weeks).
    Their discrepancies to the reference measure the natural variability of real traffic."""
    k = len(train) // WEEK
    return [train[s * WEEK:(s + EVAL_WEEKS) * WEEK] for s in range(0, k - EVAL_WEEKS + 1)]


def demo_dataset(n_series=6, seed=0):
    """Synthetic stand-in with daily/weekly cycles, LRD residuals and heavy-tailed bursts."""
    rng = np.random.default_rng(seed)
    n = N_WEEKS * WEEK
    t = np.arange(n)
    X = []
    for i in range(n_series):
        day = np.sin(2 * np.pi * (t % 144) / 144 - 1.8)
        week = np.where((t // 144) % 7 >= 5, -0.6, 0.0)
        trend = 0.15 * t / n
        H = rng.uniform(0.7, 0.9)
        resid = 0.35 * fgn(n, H, rng)
        bursts = (rng.pareto(1.6, n) * (rng.random(n) < 0.01)) * 0.5
        y = 20 + i * 0.3 + 0.8 * day + week + trend + resid + np.log1p(bursts)
        X.append(np.expm1(y))
    return np.array(X), [f"demo_{i}" for i in range(n_series)]
