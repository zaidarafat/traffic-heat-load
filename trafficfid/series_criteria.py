"""Adequacy criteria for aggregated traffic series (no flow records), the integral score Q and
the trace-driven queue used as the downstream task.

Notation follows Chapter 2: e_i are discrepancies, u_i tolerances (natural variability of real
traffic), q_i = exp(-max(0, e_i - u_i) / u_i) normalised criteria, Q their weighted geometric mean.
"""
import numpy as np
from scipy import stats
from .estimators import hurst_consensus, hill
from .config import WEEK, RHOS

ALPHA_ERR_CAP = 10.0
ACF_LAGS = np.unique(np.logspace(0, np.log10(2 * WEEK), 30).astype(int))   # 1 ... 2016 (two weeks)

CRITERIA = ["KS", "W1", "ACF_err", "H_err", "alpha_err", "MMD_win"]
MARGINAL = ["KS", "W1"]
GROUPS = {"KS": "marginal", "W1": "marginal", "ACF_err": "temporal", "H_err": "temporal",
          "MMD_win": "temporal", "alpha_err": "tail"}


# ---------------------------------------------------------------- building blocks
def acf(x, lags=ACF_LAGS):
    x = np.asarray(x, float) - np.mean(x)
    n = len(x)
    f = np.fft.rfft(x, 2 * n)
    r = np.fft.irfft(f * np.conj(f))[:n]
    r = r / r[0] if r[0] > 0 else np.zeros(n)
    return r[lags]


def deseasonalised_log(x, period=WEEK):
    """log1p(x) minus its own mean time-of-week profile; the Hurst exponent is estimated on this
    residual so that daily and weekly cycles do not produce spurious long memory."""
    y = np.log1p(np.maximum(np.asarray(x, float), 0))
    k = len(y) // period
    prof = y[:k * period].reshape(k, period).mean(0)
    reps = int(np.ceil(len(y) / period))
    return y - np.tile(prof, reps)[:len(y)]


def tail_index(x, frac=0.02):
    a = hill(np.asarray(x, float), frac=frac)
    return a


def _windows(y, w, m, rng):
    idx = rng.integers(0, len(y) - w, m)
    return np.stack([y[i:i + w] for i in idx])


def mmd2_windows(a, b, rs, w=32, m=400, rng=None):
    """Unbiased MMD^2 (RBF kernel) between length-w windows of log1p series, standardised with
    the reference mean and sd; bandwidth by the median heuristic on the reference."""
    rng = rng or np.random.default_rng(0)
    X = (_windows(np.log1p(a), w, m, rng) - rs["lmu"]) / rs["lsd"]
    Y = (_windows(np.log1p(b), w, m, rng) - rs["lmu"]) / rs["lsd"]
    bw = rs["bw"]

    def k(P, Q):
        d = (P ** 2).sum(1)[:, None] + (Q ** 2).sum(1)[None] - 2 * P @ Q.T
        return np.exp(-d / (2 * bw ** 2))

    kxx, kyy, kxy = k(X, X), k(Y, Y), k(X, Y)
    np.fill_diagonal(kxx, 0)
    np.fill_diagonal(kyy, 0)
    return float(kxx.sum() / (m * (m - 1)) + kyy.sum() / (m * (m - 1)) - 2 * kxy.mean())


# ---------------------------------------------------------------- reference statistics
def reference_stats(ref, w=32, rng=None):
    rng = rng or np.random.default_rng(0)
    ref = np.asarray(ref, float)
    ly = np.log1p(ref)
    lmu, lsd = ly.mean(), ly.std() + 1e-12
    X = (_windows(ly, w, 300, rng) - lmu) / lsd
    d = np.sqrt(np.maximum(((X[:, None] - X[None]) ** 2).sum(-1), 0))
    bw = float(np.median(d[np.triu_indices(len(X), 1)])) + 1e-12
    return {"sd": ref.std() + 1e-12, "lmu": lmu, "lsd": lsd, "bw": bw,
            "acf": acf(ref), "H": hurst_consensus(deseasonalised_log(ref)), "alpha": tail_index(ref)}


def errors(x, ref, rs, rng=None):
    """Discrepancies e_i between a candidate series x and the reference series."""
    x = np.maximum(np.asarray(x, float), 0)
    a_x = tail_index(x)
    a_err = ALPHA_ERR_CAP if not np.isfinite(a_x) else min(abs(a_x - rs["alpha"]) / rs["alpha"], ALPHA_ERR_CAP)
    return {
        "KS": float(stats.ks_2samp(x, ref).statistic),
        "W1": float(stats.wasserstein_distance(x, ref) / rs["sd"]),
        "ACF_err": float(np.mean(np.abs(acf(x) - rs["acf"]))),
        "H_err": float(abs(hurst_consensus(deseasonalised_log(x)) - rs["H"])),
        "alpha_err": float(a_err),
        "MMD_win": max(mmd2_windows(x, ref, rs, rng=rng), 0.0),
    }


def tolerances(replica_errors, q=0.95, floor=1e-6):
    return {c: max(float(np.quantile([e[c] for e in replica_errors], q)), floor) for c in CRITERIA}


def scores(err, tol):
    return {c: float(np.exp(-max(0.0, err[c] - tol[c]) / tol[c])) for c in CRITERIA}


def aggregate(q, names, kind="geometric"):
    v = np.array([q[c] for c in names])
    if kind == "geometric":
        return float(np.exp(np.mean(np.log(np.maximum(v, 1e-12)))))
    if kind == "arithmetic":
        return float(v.mean())
    if kind == "minimum":
        return float(v.min())
    raise ValueError(kind)


# ---------------------------------------------------------------- downstream task: trace-driven queue
def queue_metrics(x, capacity):
    """Fluid queue fed by x with constant service `capacity` per slot (Lindley recursion).
    Returns mean backlog and 99th-percentile backlog."""
    x = np.asarray(x, float)
    w = np.empty_like(x)
    b = 0.0
    for t, v in enumerate(x):
        b = max(0.0, b + v - capacity)
        w[t] = b
    return float(w.mean()), float(np.quantile(w, 0.99))


def downstream(x, ref, capacity_from="own"):
    """Queueing statistics of x at the utilisations RHOS.
    capacity_from="own": capacity = mean(x) / rho, i.e. every series is offered to a link at the
        same utilisation, so the queue measures burstiness and correlation, not the mean level
        (utilisation-matched; primary downstream task).
    capacity_from="ref": capacity = mean(reference) / rho, the same link for every series; this
        version is also sensitive to a shift of the mean level between periods."""
    out = {}
    for rho in RHOS:
        c = (np.mean(x) if capacity_from == "own" else np.mean(ref)) / rho
        m, p = queue_metrics(x, c)
        out[f"mean@{rho}"], out[f"p99@{rho}"] = m, p
    return out


def downstream_error(dx, dref, scale):
    """Mean absolute log-ratio of queueing statistics; `scale` (reference mean load) regularises
    near-empty queues."""
    eps = 1e-3 * scale
    return float(np.mean([abs(np.log((dx[k] + eps) / (dref[k] + eps))) for k in dref]))


# ---------------------------------------------------------------- variance-time criterion (added for Paper 1, contribution c)
VT_SCALES = np.unique(np.logspace(0, np.log10(WEEK), 15).astype(int))


def vt_curve(x):
    """log Var of the aggregated deseasonalised log series at the scales VT_SCALES (eq. 1.5)."""
    r = deseasonalised_log(x)
    out = []
    for m in VT_SCALES:
        k = len(r) // m
        out.append(np.log(r[:k * m].reshape(k, m).mean(1).var() + 1e-12))
    return np.array(out)


def vt_err(x, ref_curve):
    return float(np.mean(np.abs(vt_curve(x) - ref_curve)))


# ---------------------------------------------------------------- time-of-week profile criterion (benchmark v2)
def tow_profile(x):
    y = np.log1p(np.maximum(np.asarray(x, float), 0))
    k = len(y) // WEEK
    return y[:k * WEEK].reshape(k, WEEK).mean(0)


def prof_err(x, ref_prof):
    """Mean absolute difference of the time-of-week profiles (log scale), smoothed over one hour.
    Unlike window-based criteria it is sensitive to a misaligned daily/weekly cycle."""
    k = np.ones(6) / 6
    a = np.convolve(np.r_[tow_profile(x)[-3:], tow_profile(x), tow_profile(x)[:2]], k, "valid")
    b = np.convolve(np.r_[ref_prof[-3:], ref_prof, ref_prof[:2]], k, "valid")
    return float(np.mean(np.abs(a - b)))
