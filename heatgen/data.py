"""Service-level data: per-service log transform and the lagged-traffic features used by every model."""
import numpy as np

DAY = 1440
LAG_BANDS = [(1, 5), (6, 15), (16, 60)]
WARM = 60                       # minutes of request history needed by the features


class Services:
    """Request rate r and CPU c of services (minutes x services), hours 0-48 train, 48-72 test.
    Model space: x = (log(r + er) - mx) / sx and y = (log(c + ec) - my) / sy, with the offsets and
    scales of the training period of each service."""

    def __init__(self, path, split=0, max_units=0):
        d = np.load(path)
        sel = np.where(d["split"] == split)[0]
        if max_units:
            sel = sel[:max_units]
        self.ids = d["ids"][sel]
        self.R = d["req"][sel].astype(float)
        self.C = d["cpu"][sel].astype(float)
        self.train = int(d["train_minutes"])
        self.n, self.T = self.R.shape
        tr = slice(0, self.train)
        self.er = np.array([max(np.quantile(r[tr][r[tr] > 0], 0.01), 1e-12) for r in self.R])[:, None]
        self.ec = np.array([max(0.01 * np.median(c[tr]), 1e-6) for c in self.C])[:, None]
        lx, ly = np.log(self.R + self.er), np.log(self.C + self.ec)
        self.mx, self.sx = lx[:, tr].mean(1, keepdims=True), lx[:, tr].std(1, keepdims=True) + 1e-9
        self.my, self.sy = ly[:, tr].mean(1, keepdims=True), ly[:, tr].std(1, keepdims=True) + 1e-9
        self.x = (lx - self.mx) / self.sx
        self.y = (ly - self.my) / self.sy

    def to_cpu(self, y, i):
        """Model-space y of service i (any shape) back to CPU."""
        return np.maximum(np.exp(y * self.sy[i, 0] + self.my[i, 0]) - self.ec[i, 0], 0.0)


def features(x, t0, t1):
    """Features of minutes t0..t1-1 from the (standardised log) request series x of one service:
    current value, means over lag bands 1-5, 6-15 and 16-60 minutes, and time-of-day harmonics."""
    cs = np.r_[0.0, np.cumsum(x)]
    t = np.arange(t0, t1)
    cols = [x[t]]
    for a, b in LAG_BANDS:
        cols.append((cs[t - a + 1] - cs[t - b]) / (b - a + 1))
    h = 2 * np.pi * (t % DAY) / DAY
    cols += [np.sin(h), np.cos(h), np.sin(2 * h), np.cos(2 * h), np.ones(len(t))]
    return np.stack(cols, 1)


N_FEAT = 1 + len(LAG_BANDS) + 5
N_TRAFFIC = 1 + len(LAG_BANDS)          # the first columns depend on traffic, the rest on time only
