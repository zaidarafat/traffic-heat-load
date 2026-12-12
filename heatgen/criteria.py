"""Adequacy criteria for one day of service CPU given the day's request traffic (Paper 2).

The criteria of Paper 1 are kept and adapted to one-day windows at 1 minute; temporal criteria are
computed on the within-day residual of log CPU after regressing it on the day's own traffic features,
so that they measure the part of the load that traffic does not explain. Two criteria are added:
PEAK (the 99.9th percentile, which sets the cooling peak) and COUPLE (the scale-dependent correlation
of traffic and CPU changes, which a conditional generator must reproduce).
"""
import numpy as np
from scipy import stats
from trafficfid.estimators import hurst_dfa, hill
from .data import DAY, WARM, features, N_TRAFFIC

CRITERIA = ["KS", "W1", "ACFr", "Hr", "VTr", "TAIL", "MMD", "PEAK", "COUPLE", "PROF"]
ACF_LAGS = np.unique(np.logspace(0, np.log10(360), 20).astype(int))
VT_SCALES = np.unique(np.logspace(0, np.log10(360), 12).astype(int))
COUPLE_SCALES = [1, 5, 15, 60]


def _acf(r, lags):
    r = r - r.mean(); v = (r * r).mean() + 1e-12
    return np.array([(r[:-k] * r[k:]).mean() / v for k in lags])


def _vt(r):
    out = []
    for m in VT_SCALES:
        k = len(r) // m
        out.append(np.log(r[:k * m].reshape(k, m).mean(1).var() + 1e-12))
    return np.array(out)


def _agg(x, m):
    k = len(x) // m
    return x[:k * m].reshape(k, m).mean(1)


def _couple(xd, c):
    out = []
    for m in COUPLE_SCALES:
        a, b = np.diff(_agg(xd, m)), np.diff(_agg(c, m))
        out.append(np.corrcoef(a, b)[0, 1] if a.std() > 0 and b.std() > 0 else 0.0)
    return np.array(out)


def describe(cpu, x_full, t0, ec):
    """Statistics of one day of CPU (length DAY) starting at minute t0 of a service whose standardised
    log traffic is x_full (whole record; the hour before t0 is used by the lag features)."""
    cpu = np.maximum(np.asarray(cpu, float), 0)
    ly = np.log(cpu + ec)
    X = features(x_full, t0, t0 + DAY)[:, list(range(N_TRAFFIC)) + [-1]]
    w = np.linalg.lstsq(X, ly, rcond=None)[0]
    r = ly - X @ w
    return {"cpu": cpu, "ly": ly, "r": r, "acf": _acf(r, ACF_LAGS), "H": hurst_dfa(r), "vt": _vt(r),
            "alpha": min(hill(cpu + 1e-12), 10.0), "q999": np.quantile(cpu, 0.999),
            "couple": _couple(x_full[t0:t0 + DAY], cpu), "prof": _agg(ly, 60)}


def _mmd(a, b, mu, sd, rng, w=32, m=200):
    def win(y):
        z = (y - mu) / sd
        i = rng.integers(0, len(z) - w, m)
        return np.stack([z[j:j + w] for j in i])
    A, B = win(a), win(b)
    d = lambda P, Q: ((P[:, None, :] - Q[None, :, :]) ** 2).sum(-1)
    daa, dbb, dab = d(A, A), d(B, B), d(A, B)
    h = np.median(dab) + 1e-12
    k = lambda D: np.exp(-D / h)
    n = len(A)
    return float((k(daa).sum() - n) / (n * (n - 1)) + (k(dbb).sum() - n) / (n * (n - 1)) - 2 * k(dab).mean())


def errors(c, ref, rng):
    """Discrepancies of candidate statistics c to reference statistics ref (both from describe())."""
    sd = ref["cpu"].std() + 1e-12
    return {
        "KS": stats.ks_2samp(c["cpu"], ref["cpu"]).statistic,
        "W1": stats.wasserstein_distance(c["cpu"], ref["cpu"]) / sd,
        "ACFr": float(np.mean(np.abs(c["acf"] - ref["acf"]))),
        "Hr": abs(c["H"] - ref["H"]),
        "VTr": float(np.mean(np.abs(c["vt"] - ref["vt"]))),
        "TAIL": abs(c["alpha"] - ref["alpha"]) / max(ref["alpha"], 1e-6),
        "MMD": _mmd(c["ly"], ref["ly"], ref["ly"].mean(), ref["ly"].std() + 1e-12, rng),
        "PEAK": abs(np.log((c["q999"] + 1e-12) / (ref["q999"] + 1e-12))),
        "COUPLE": float(np.mean(np.abs(c["couple"] - ref["couple"]))),
        "PROF": float(np.mean(np.abs(c["prof"] - ref["prof"]))),
    }


def pval(e, null):
    null = np.asarray(null)
    return (1 + np.sum(null >= e)) / (len(null) + 1)
