"""Null models for the calibrated adequacy test on real data.

twin   parametric bootstrap from the statistical twin (trafficfid/twin.py)
sbb    seasonal block bootstrap with long-range level modulation: whole training weeks (log scale,
       with their own weekly mean removed) are resampled with replacement, keeping the real
       within-week structure (daily shape, short-range correlation, bursts, marginal shape), and
       the sequence of weekly levels is drawn as fractional Gaussian noise with the Hurst
       exponent of the training residual and the across-week level variance of the training
       weeks, so that the slow level fluctuations of LRD traffic are kept (Hall et al. 1998:
       plain block bootstrap underestimates the variability of means under LRD).
"""
import numpy as np
from .config import WEEK
from .estimators import hurst_consensus
from .generators import fgn


class SBB:
    def __init__(self, train):
        y = np.log1p(np.maximum(np.asarray(train, float), 0))
        k = len(y) // WEEK
        W = y[:k * WEEK].reshape(k, WEEK)
        self.m = W.mean(1)
        self.C = W - self.m[:, None]
        prof = W.mean(0)
        self.H = float(np.clip(hurst_consensus(y[:k * WEEK] - np.tile(prof, k)), 0.55, 0.95))
        # level sd net of a linear trend, so that a drift in the training weeks does not inflate it
        t = np.arange(k)
        self.level_sd = float(np.std(self.m - np.polyval(np.polyfit(t, self.m, 1), t)))
        self.level_mean = float(self.m[-max(2, k // 4):].mean())   # recent level

    def sample(self, n, rng):
        nw = int(np.ceil(n / WEEK))
        idx = rng.integers(0, len(self.C), nw)
        g = fgn(nw, self.H, rng) if nw > 1 else rng.standard_normal(1)
        lev = self.level_mean + self.level_sd * g
        y = (self.C[idx] + lev[:, None]).ravel()[:n]
        return np.maximum(np.expm1(y), 0)
