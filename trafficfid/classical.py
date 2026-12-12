"""Classical baseline generators fitted on the training weeks of one series (log1p scale).

IID       - i.i.d. bootstrap of training values: exact marginal, no temporal structure.
SEAS-IID  - time-of-week profile + i.i.d. bootstrap residuals: periodicity, no memory.
SEAS-AR1  - profile + AR(1) residual mapped to the empirical residual distribution: short memory.
SEAS-fGn  - profile + fractional Gaussian noise residual (H estimated) with the same mapping: LRD.
"""
import numpy as np
from scipy import stats
from .config import WEEK
from .estimators import hurst_consensus
from .generators import fgn


def _profile(y):
    k = len(y) // WEEK
    prof = y[:k * WEEK].reshape(k, WEEK).mean(0)
    resid = y[:k * WEEK] - np.tile(prof, k)
    return prof, resid


def _qmap(z, resid):
    """Map a Gaussian series to the empirical residual distribution (keeps its rank structure)."""
    u = stats.norm.cdf((z - z.mean()) / (z.std() + 1e-12))
    return np.quantile(resid, np.clip(u, 1e-6, 1 - 1e-6))


def generate(name, train, n, rng):
    train = np.maximum(np.asarray(train, float), 0)
    if name == "IID":
        return rng.choice(train, n, replace=True)
    y = np.log1p(train)
    prof, resid = _profile(y)
    base = np.tile(prof, int(np.ceil(n / WEEK)))[:n]
    if name == "SEAS-IID":
        r = rng.choice(resid, n, replace=True)
    elif name == "SEAS-AR1":
        phi = float(np.clip(np.corrcoef(resid[:-1], resid[1:])[0, 1], -0.99, 0.99))
        e = rng.standard_normal(n)
        z = np.empty(n)
        z[0] = e[0]
        for t in range(1, n):
            z[t] = phi * z[t - 1] + e[t]
        r = _qmap(z, resid)
    elif name == "SEAS-fGn":
        H = float(np.clip(hurst_consensus(resid), 0.55, 0.95))
        r = _qmap(fgn(n, H, rng), resid)
    else:
        raise ValueError(name)
    return np.maximum(np.expm1(base + r), 0)
