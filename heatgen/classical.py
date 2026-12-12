"""Classical conditional baselines for service CPU given its request traffic (per service, numpy)."""
import numpy as np
from scipy import stats
from trafficfid.estimators import hurst_dfa
from trafficfid.generators import fgn
from .data import DAY, WARM, features


def ridge(X, y, lam=1e-3):
    return np.linalg.solve(X.T @ X + lam * np.eye(X.shape[1]), X.T @ y)


def fit_regression(S, i):
    X = features(S.x[i], WARM, S.train)
    w = ridge(X, S.y[i, WARM:S.train])
    resid = S.y[i, WARM:S.train] - X @ w
    return w, resid


def residual_fgn(resid, n, rng, H=None):
    """fGn with the Hurst exponent of the residual (capped to [0.5, 0.98]) mapped to its empirical marginal."""
    if H is None:
        H = float(np.clip(hurst_dfa(resid), 0.5, 0.98))
    g = fgn(n, H, rng)
    g = (g - g.mean()) / (g.std() + 1e-12)
    return np.quantile(resid, np.clip(stats.norm.cdf(g), 0, 1)), H


def generate(name, S, i, reps, rng):
    """Model-space CPU of the test day (reps x DAY) of service i, given its real test-day traffic."""
    t0, t1 = S.train, S.train + DAY
    if name == "SCHED":
        prof = S.y[i, :S.train].reshape(-1, DAY).mean(0)
        k = np.ones(15) / 15
        prof = np.convolve(np.r_[prof[-7:], prof, prof[:7]], k, "valid")
        return np.repeat(prof[None], reps, 0)
    w, resid = fit_regression(S, i)
    mean = features(S.x[i], t0, t1) @ w
    if name == "REG":
        return np.repeat(mean[None], reps, 0)
    if name == "REG-IID":
        return mean[None] + rng.choice(resid, (reps, DAY))
    if name == "REG-fGn":
        return np.stack([mean + residual_fgn(resid, DAY, rng)[0] for _ in range(reps)])
    raise ValueError(name)


CLASSICAL = ["SCHED", "REG", "REG-IID", "REG-fGn"]
