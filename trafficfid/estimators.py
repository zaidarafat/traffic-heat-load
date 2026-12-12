"""Estimators of the Hurst exponent H and the tail index alpha (Chapter 2, Section 2.2)."""
import numpy as np
import pywt


def _scales(n, smin=8, frac=0.1, num=20):
    smax = max(int(n * frac), smin * 4)
    return np.unique(np.logspace(np.log10(smin), np.log10(smax), num).astype(int))


def hurst_vt(x):
    """Aggregated variance (variance-time) method: Var(X^(m)) ~ m^(2H-2)."""
    x = np.asarray(x, float)
    n = len(x)
    ms, vs = [], []
    for m in _scales(n, 4, 0.1):
        k = n // m
        if k < 8:
            continue
        xm = x[:k * m].reshape(k, m).mean(1)
        ms.append(m)
        vs.append(xm.var())
    b = np.polyfit(np.log(ms), np.log(vs), 1)[0]
    return 1 + b / 2


def hurst_rs(x):
    """Rescaled range (R/S) method: E[R/S](s) ~ s^H."""
    x = np.asarray(x, float)
    n = len(x)
    ss, rs = [], []
    for s in _scales(n, 16, 0.25):
        k = n // s
        if k < 2:
            continue
        seg = x[:k * s].reshape(k, s)
        dev = np.cumsum(seg - seg.mean(1, keepdims=True), 1)
        R = dev.max(1) - dev.min(1)
        S = seg.std(1)
        ok = S > 0
        ss.append(s)
        rs.append(np.mean(R[ok] / S[ok]))
    return np.polyfit(np.log(ss), np.log(rs), 1)[0]


def hurst_dfa(x, order=1):
    """Detrended fluctuation analysis of order `order`: F(s) ~ s^H for stationary increments."""
    x = np.asarray(x, float)
    y = np.cumsum(x - x.mean())
    n = len(y)
    ss, fs = [], []
    for s in _scales(n, 16, 0.1):
        k = n // s
        if k < 4:
            continue
        seg = y[:k * s].reshape(k, s)
        t = np.arange(s)
        V = np.vander(t, order + 1)
        coef, *_ = np.linalg.lstsq(V, seg.T, rcond=None)
        resid = seg.T - V @ coef
        ss.append(s)
        fs.append(np.sqrt(np.mean(resid ** 2)))
    return np.polyfit(np.log(ss), np.log(fs), 1)[0]


def hurst_wavelet(x, wavelet="db3", j1=3, j2=None):
    """Abry-Veitch wavelet estimator: log2 E[d_j^2] ~ (2H - 1) j, weighted regression over octaves."""
    x = np.asarray(x, float)
    J = pywt.dwt_max_level(len(x), pywt.Wavelet(wavelet).dec_len)
    coeffs = pywt.wavedec(x - x.mean(), wavelet, level=J)
    details = coeffs[1:][::-1]          # details[0] = finest octave j = 1
    if j2 is None:
        j2 = J - 2
    js, ys, ws = [], [], []
    for j in range(j1, j2 + 1):
        d = details[j - 1]
        nj = len(d)
        if nj < 8:
            continue
        js.append(j)
        ys.append(np.log2(np.mean(d ** 2)))
        ws.append(nj)
    b = np.polyfit(js, ys, 1, w=np.sqrt(ws))[0]
    return (b + 1) / 2


ESTIMATORS = {"VT": hurst_vt, "R/S": hurst_rs, "DFA": hurst_dfa, "Wavelet": hurst_wavelet}


def hurst_consensus(x):
    """Median of the DFA and wavelet estimates (the two most robust estimators, see E1)."""
    return float(np.median([hurst_dfa(x), hurst_wavelet(x)]))


def hill(y, k=None, frac=0.02):
    """Hill estimator of the tail index alpha from the k largest order statistics."""
    y = np.sort(np.asarray(y, float))[::-1]
    y = y[y > 0]
    if k is None:
        k = max(int(frac * len(y)), 10)
    logs = np.log(y[:k + 1])
    m = np.mean(logs[:k] - logs[k])
    return np.inf if m <= 0 else 1.0 / m   # inf: no tail beyond the k-th order statistic
