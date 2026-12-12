"""Statistical twin of a real traffic series and graded defect injection (Paper 1, contribution c).

Twin (fitted on the training weeks, log1p scale):
    y_t = p(t mod WEEK) + r_t,   r = F_r^{-1}(Phi(g_t)),   g ~ fGn(H_r)
where p is the time-of-week profile, F_r the empirical residual distribution and H_r the Hurst
exponent of the residual. Independent twin samples are exact replicas of the same process, so
the null distribution of every metric is known and the defects below are the only difference.

Defects, severity s in [0, 1] (s = 0 is the twin itself):
    memory     H_s = H_r - s (H_r - 0.5)                 loss of long-range dependence
    whiten     g = sqrt(1-s) fGn(H_r) + sqrt(s) iid      loss of all temporal correlation
    tail       x clipped at its (1 - 0.1 s) quantile     truncated heavy tail / peaks
    flatten    profile amplitude x (1 - s)               weakened daily / weekly cycle
    phase      profile shifted by s x 6 hours            misaligned cycle
    smooth     residual scaled by (1 - 0.7 s)            over-smoothing (typical of VAEs)
    level      x multiplied by (1 + 0.3 s)               marginal (level) error only
    memorise   each week copied from the twin's own training sample with probability s
               (the twin training sample, 20 weeks, plays the role of the generator's training data)
"""
import numpy as np
from scipy import stats
from .config import WEEK, SLOTS_PER_DAY
from .estimators import hurst_consensus
from .generators import fgn

DEFECTS = ["memory", "whiten", "tail", "flatten", "phase", "smooth", "level", "memorise"]
SEVERITIES = [0.0, 0.1, 0.2, 0.3, 0.5, 0.75, 1.0]


class Twin:
    def __init__(self, train):
        y = np.log1p(np.maximum(np.asarray(train, float), 0))
        k = len(y) // WEEK
        self.prof = y[:k * WEEK].reshape(k, WEEK).mean(0)
        self.resid = y[:k * WEEK] - np.tile(self.prof, k)
        self.H = float(np.clip(hurst_consensus(self.resid), 0.55, 0.95))
        self.pmean = self.prof.mean()
        self.ttrain = None

    def make_train(self, rng, weeks=20):
        self.ttrain = self.sample(weeks * WEEK, rng)
        return self.ttrain

    def _qmap(self, g):
        # g has unit variance by construction; it is NOT re-standardised per sample (v2), so the
        # slow level fluctuations of long-range dependent traffic are kept in every sample
        u = stats.norm.cdf(g)
        return np.quantile(self.resid, np.clip(u, 1e-6, 1 - 1e-6))

    def sample(self, n, rng, defect=None, s=0.0):
        H = self.H
        if defect == "memory":
            H = self.H - s * (self.H - 0.5)
        g = fgn(n, max(H, 0.5), rng) if H > 0.5 else rng.standard_normal(n)
        if defect == "whiten":
            g = np.sqrt(1 - s) * g + np.sqrt(s) * rng.standard_normal(n)
        r = self._qmap(g)
        prof = self.prof.copy()
        if defect == "flatten":
            prof = self.pmean + (1 - s) * (prof - self.pmean)
        if defect == "phase":
            prof = np.roll(prof, int(round(s * 6 * SLOTS_PER_DAY / 24)))
        if defect == "smooth":
            r = (1 - 0.7 * s) * r
        base = np.tile(prof, int(np.ceil(n / WEEK)))[:n]
        x = np.maximum(np.expm1(base + r), 0)
        if defect == "tail" and s > 0:
            x = np.minimum(x, np.quantile(x, 1 - 0.1 * s))
        if defect == "level":
            x = x * (1 + 0.3 * s)
        if defect == "memorise" and s > 0:
            kw = len(self.ttrain) // WEEK
            for w in range(n // WEEK):
                if rng.random() < s:
                    j = rng.integers(0, kw)
                    x[w * WEEK:(w + 1) * WEEK] = self.ttrain[j * WEEK:(j + 1) * WEEK]
        return x
