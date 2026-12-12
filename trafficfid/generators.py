"""Reference processes with known statistical properties (Chapter 2, Section 2.6).

All generators take a numpy Generator `rng` so that every experiment is reproducible.
"""
import numpy as np
from scipy.special import gammaln


# ---------------------------------------------------------------- Gaussian LRD processes
def _circulant_gaussian(acov, rng):
    """Exact stationary Gaussian sample with autocovariance `acov` (length n) by circulant
    embedding (Davies-Harte). Returns a series of length n."""
    n = len(acov)
    row = np.concatenate([acov, acov[-2:0:-1]])          # length 2n-2
    lam = np.fft.fft(row).real
    if lam.min() < -1e-8 * lam.max():
        raise ValueError("circulant embedding is not non-negative definite")
    lam = np.clip(lam, 0, None)
    m = len(row)
    w = rng.standard_normal(m) + 1j * rng.standard_normal(m)
    x = np.fft.fft(np.sqrt(lam / m) * w)
    return x.real[:n]


def fgn_acov(n, H, sigma2=1.0):
    k = np.arange(n, dtype=float)
    return 0.5 * sigma2 * (np.abs(k + 1) ** (2 * H) - 2 * k ** (2 * H) + np.abs(k - 1) ** (2 * H))


def fgn(n, H, rng, sigma=1.0):
    """Fractional Gaussian noise with Hurst exponent H (exactly self-similar)."""
    return _circulant_gaussian(fgn_acov(n, H, sigma ** 2), rng)


def farima_acov(n, d):
    """Autocovariance of FARIMA(0,d,0) with unit innovation variance."""
    g0 = np.exp(gammaln(1 - 2 * d) - 2 * gammaln(1 - d))
    k = np.arange(1, n)
    rho = np.concatenate([[1.0], np.cumprod((k - 1 + d) / (k - d))])
    return g0 * rho


def farima(n, d, rng):
    """FARIMA(0,d,0); long-range dependent with H = d + 0.5 for 0 < d < 0.5."""
    return _circulant_gaussian(farima_acov(n, d), rng)


# ---------------------------------------------------------------- heavy tails
def pareto(n, alpha, rng, xm=1.0):
    """Pareto(I) sample: P(Y > y) = (xm / y)^alpha, y >= xm."""
    return xm * (1.0 - rng.random(n)) ** (-1.0 / alpha)


# ---------------------------------------------------------------- flow-level traffic
def mginf_traffic(T, lam, size_sampler, rng, rate=1.0, burnin=None):
    """M/G/infinity flow model: flows arrive as a Poisson process with `lam` flows per slot,
    each flow has a size drawn by `size_sampler(k, rng)` and is transmitted at constant `rate`
    per slot. Returns (aggregate load per slot of length T, array of flow sizes arriving in [0, T)).
    With Pareto sizes of index 1 < alpha < 2 the aggregate is long-range dependent with
    H = (3 - alpha) / 2."""
    if burnin is None:
        burnin = 4 * T
    L = T + burnin
    counts = rng.poisson(lam, L)
    n = counts.sum()
    starts = np.repeat(np.arange(L), counts) + rng.random(n)
    sizes = size_sampler(n, rng)
    dur = sizes / rate
    ends = starts + dur
    # exact fractional occupancy per slot via a difference array of the integrated indicator
    load = np.zeros(L + 1)
    s_i = np.floor(starts).astype(np.int64)
    e_i = np.minimum(np.floor(ends), L).astype(np.int64)
    same = s_i == e_i
    np.add.at(load, s_i[same], (ends[same] - starts[same]) * rate)
    ns = ~same
    np.add.at(load, s_i[ns], (s_i[ns] + 1 - starts[ns]) * rate)
    full = np.zeros(L + 2)
    np.add.at(full, s_i[ns] + 1, rate)
    np.add.at(full, e_i[ns], -rate)
    load[:L + 1] += np.cumsum(full)[:L + 1]
    inside = ns & (e_i < L)
    np.add.at(load, e_i[inside], (ends[inside] - e_i[inside]) * rate)
    agg = load[burnin:L]
    keep = (starts >= burnin)
    return agg, sizes[keep]


def pareto_sizes(alpha, xm=1.0):
    return lambda k, rng: pareto(k, alpha, rng, xm)


def exp_sizes(mean):
    return lambda k, rng: rng.exponential(mean, k)


def truncated_pareto_sizes(alpha, xm, cap):
    """Pareto sizes clipped at `cap`; mimics a generator that under-represents the tail."""
    return lambda k, rng: np.minimum(pareto(k, alpha, rng, xm), cap)


def mmpp_counts(T, rates, Q, rng):
    """Discrete-time Markov-modulated Poisson counts: state chain with transition matrix Q
    (per slot), Poisson counts with the state's rate."""
    S = len(rates)
    s = rng.integers(S)
    states = np.empty(T, dtype=int)
    u = rng.random(T)
    cq = np.cumsum(Q, axis=1)
    for t in range(T):
        states[t] = s
        s = int(np.searchsorted(cq[s], u[t]))
    return rng.poisson(np.asarray(rates)[states]).astype(float)
