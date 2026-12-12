"""Neural traffic-conditioned generators of service CPU (PyTorch), trained jointly on all services of
a split with a learned service embedding. All work in the model space of heatgen.data.Services.

CDeepAR  autoregressive LSTM with Gaussian output; covariates: lagged traffic features and time of day
CDDPM    conditional denoising diffusion model: 1-D U-Net over one day, conditioned on the day's traffic
Development round 3 (17 Nov 2026, before freezing): HYBRID uses cross-fitted residuals; CDDPM clips
x0 to the training range of each service and trains 30 000 steps; CDeepAR trains on 12-hour windows
for 10 000 steps. Earlier versions are reported in the supplement.

HYBRID   proposed: neural conditional mean (dilated temporal convolution over the traffic covariates)
         plus a long-range dependent residual (fGn with the Hurst exponent of the service's training
         residual, mapped to its empirical distribution)
"""
import math
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from .data import DAY, WARM, features, N_FEAT
from .classical import residual_fgn

STEPS = {"quick": {"CDeepAR": 150, "CDDPM": 150, "HYBRID": 150},
         "full": {"CDeepAR": 10000, "CDDPM": 30000, "HYBRID": 4000}}
EMB = 8
NC = N_FEAT - 1                     # covariates without the intercept


def covariates(S):
    """(n, T, NC) covariates for every minute (the first WARM minutes are zero)."""
    out = np.zeros((S.n, S.T, NC), np.float32)
    for i in range(S.n):
        out[i, WARM:] = features(S.x[i], WARM, S.T)[:, :NC]
    return out


def _log(name, it, steps, t0, msg):
    if it % max(steps // 10, 1) == 0 or it == steps:
        el = (time.time() - t0) / 60
        print(f"  [{name}] step {it}/{steps}  {msg}  elapsed {el:.1f} min, eta {el / max(it, 1) * (steps - it):.1f} min", flush=True)


# ------------------------------------------------------------------ CDeepAR
class CDeepAR(nn.Module):
    def __init__(self, n, hidden=64):
        super().__init__()
        self.emb = nn.Embedding(n, EMB)
        self.lstm = nn.LSTM(1 + NC + EMB, hidden, num_layers=2, batch_first=True)
        self.head = nn.Linear(hidden, 2)

    def forward(self, yprev, cov, c, state=None):
        e = self.emb(c)[:, None].expand(-1, yprev.shape[1], -1)
        h, state = self.lstm(torch.cat([yprev[..., None], cov, e], -1), state)
        o = self.head(h)
        return o[..., 0], F.softplus(o[..., 1]) + 1e-3, state


def train_cdeepar(S, cov, steps, dev, seed=0, bs=32, L=720):
    torch.manual_seed(seed); rng = np.random.default_rng(seed)
    m = CDeepAR(S.n).to(dev); opt = torch.optim.Adam(m.parameters(), 1e-3)
    Y = torch.tensor(S.y, dtype=torch.float32); C = torch.tensor(cov)
    t0 = time.time()
    for it in range(1, steps + 1):
        c = rng.integers(0, S.n, bs); s = rng.integers(WARM + 1, S.train - L, bs)
        idx = torch.tensor(s)[:, None] + torch.arange(L)[None]
        cc = torch.tensor(c)
        y = Y[cc[:, None], idx].to(dev); yp = Y[cc[:, None], idx - 1].to(dev); cv = C[cc[:, None], idx].to(dev)
        mu, sd, _ = m(yp, cv, cc.to(dev))
        loss = (torch.log(sd) + 0.5 * ((y - mu) / sd) ** 2).mean()
        opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step()
        _log("CDeepAR", it, steps, t0, f"nll {loss.item():.4f}")
    return m


@torch.no_grad()
def sample_cdeepar(m, S, cov, reps, dev, warm=360):
    m.eval()
    c = torch.arange(S.n).repeat_interleave(reps).to(dev)
    Y = torch.tensor(S.y, dtype=torch.float32, device=dev)[c]
    C = torch.tensor(cov, device=dev)[c]
    t = S.train
    _, _, state = m(Y[:, t - warm - 1:t - 1], C[:, t - warm:t], c)
    yprev = Y[:, t - 1:t]
    out = []
    for k in range(DAY):
        mu, sd, state = m(yprev, C[:, t + k:t + k + 1], c, state)
        yprev = mu + sd * torch.randn_like(mu)
        out.append(yprev)
    return torch.cat(out, 1).view(S.n, reps, DAY).cpu().numpy()


# ------------------------------------------------------------------ CDDPM
def _sinus(t, dim):
    half = dim // 2
    f = torch.exp(-math.log(10000) * torch.arange(half, device=t.device) / half)
    a = t[:, None].float() * f[None]
    return torch.cat([a.sin(), a.cos()], 1)


class Res(nn.Module):
    def __init__(self, ci, co, ed):
        super().__init__()
        self.n1, self.c1 = nn.GroupNorm(8, ci), nn.Conv1d(ci, co, 3, 1, 1)
        self.e = nn.Linear(ed, co)
        self.n2, self.c2 = nn.GroupNorm(8, co), nn.Conv1d(co, co, 3, 1, 1)
        self.s = nn.Conv1d(ci, co, 1) if ci != co else nn.Identity()

    def forward(self, x, e):
        h = self.c1(F.silu(self.n1(x))) + self.e(e)[:, :, None]
        return self.s(x) + self.c2(F.silu(self.n2(h)))


class CondUNet(nn.Module):
    def __init__(self, n, cin=1 + 3, ch=(32, 64, 128), ed=128):
        super().__init__()
        self.ed = ed
        self.temb = nn.Sequential(nn.Linear(ed, ed), nn.SiLU(), nn.Linear(ed, ed))
        self.cemb = nn.Embedding(n, ed)
        self.inp = nn.Conv1d(cin, ch[0], 3, 1, 1)
        self.down, self.pool, c = nn.ModuleList(), nn.ModuleList(), ch[0]
        for co in ch:
            self.down.append(nn.ModuleList([Res(c, co, ed), Res(co, co, ed)])); self.pool.append(nn.Conv1d(co, co, 4, 2, 1)); c = co
        self.mid = nn.ModuleList([Res(c, c, ed), Res(c, c, ed)])
        self.up, self.unpool = nn.ModuleList(), nn.ModuleList()
        for co in reversed(ch):
            self.unpool.append(nn.ConvTranspose1d(c, c, 4, 2, 1)); self.up.append(nn.ModuleList([Res(c + co, co, ed), Res(co, co, ed)])); c = co
        self.out = nn.Sequential(nn.GroupNorm(8, c), nn.SiLU(), nn.Conv1d(c, 1, 3, 1, 1))

    def forward(self, x, cond, t, cl):
        e = self.temb(_sinus(t, self.ed)) + self.cemb(cl)
        h = self.inp(torch.cat([x, cond], 1)); skips = []
        for (r1, r2), p in zip(self.down, self.pool):
            h = r2(r1(h, e), e); skips.append(h); h = p(h)
        for r in self.mid:
            h = r(h, e)
        for u, (r1, r2) in zip(self.unpool, self.up):
            h = u(h); h = r2(r1(torch.cat([h, skips.pop()], 1), e), e)
        return self.out(h)


def _cosine(T=200, s=0.008):
    x = torch.linspace(0, T, T + 1)
    ac = torch.cos(((x / T) + s) / (1 + s) * math.pi / 2) ** 2
    ac = ac / ac[0]
    return torch.clip(1 - ac[1:] / ac[:-1], 1e-5, 0.999)


def _cond(S, rows, starts):
    """(b, 3, DAY) conditioning: the day's standardised log traffic and time-of-day harmonics."""
    idx = starts[:, None] + np.arange(DAY)[None]
    x = S.x[rows[:, None], idx]
    h = 2 * np.pi * (idx % DAY) / DAY
    return torch.tensor(np.stack([x, np.sin(h), np.cos(h)], 1), dtype=torch.float32)


def train_cddpm(S, steps, dev, seed=0, bs=16, T=200):
    torch.manual_seed(seed); rng = np.random.default_rng(seed)
    m = CondUNet(S.n).to(dev); ema = CondUNet(S.n).to(dev); ema.load_state_dict(m.state_dict())
    opt = torch.optim.AdamW(m.parameters(), 2e-4)
    ab = torch.cumprod(1 - _cosine(T), 0).to(dev)
    t0 = time.time()
    for it in range(1, steps + 1):
        rows = rng.integers(0, S.n, bs); st = rng.integers(0, S.train - DAY + 1, bs)
        y0 = torch.tensor(S.y[rows[:, None], st[:, None] + np.arange(DAY)[None]], dtype=torch.float32)[:, None].to(dev)
        cond = _cond(S, rows, st).to(dev)
        tt = torch.randint(0, T, (bs,), device=dev); eps = torch.randn_like(y0)
        a = ab[tt][:, None, None]
        loss = F.mse_loss(m(a.sqrt() * y0 + (1 - a).sqrt() * eps, cond, tt, torch.tensor(rows, device=dev)), eps)
        opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step()
        d = min(0.999, (1 + it) / (10 + it))
        with torch.no_grad():
            for pe, p in zip(ema.parameters(), m.parameters()):
                pe.mul_(d).add_(p, alpha=1 - d)
        _log("CDDPM", it, steps, t0, f"loss {loss.item():.4f}")
    return ema


@torch.no_grad()
def sample_cddpm(m, S, reps, dev, T=200, bs=48, margin=0.5):
    m.eval()
    betas = _cosine(T).to(dev); al = 1 - betas; ab = torch.cumprod(al, 0)
    abp = torch.cat([torch.ones(1, device=dev), ab[:-1]])
    rows_all = np.repeat(np.arange(S.n), reps)
    out = np.zeros((len(rows_all), DAY), np.float32)
    for b0 in range(0, len(rows_all), bs):
        rows = rows_all[b0:b0 + bs]
        cond = _cond(S, rows, np.full(len(rows), S.train)).to(dev)
        cl = torch.tensor(rows, device=dev)
        lo = torch.tensor(S.y[rows, :S.train].min(1) - margin, dtype=torch.float32, device=dev)[:, None, None]
        hi = torch.tensor(S.y[rows, :S.train].max(1) + margin, dtype=torch.float32, device=dev)[:, None, None]
        x = torch.randn(len(rows), 1, DAY, device=dev)
        for t in reversed(range(T)):
            tt = torch.full((len(rows),), t, device=dev, dtype=torch.long)
            eps = m(x, cond, tt, cl)
            x0 = torch.maximum(torch.minimum((x - (1 - ab[t]).sqrt() * eps) / ab[t].sqrt(), hi), lo)
            mean = (betas[t] * abp[t].sqrt() / (1 - ab[t])) * x0 + ((1 - abp[t]) * al[t].sqrt() / (1 - ab[t])) * x
            x = mean + ((betas[t] * (1 - abp[t]) / (1 - ab[t])).sqrt() * torch.randn_like(x) if t > 0 else 0)
        out[b0:b0 + len(rows)] = x[:, 0].cpu().numpy()
    return out.reshape(S.n, reps, DAY)


# ------------------------------------------------------------------ HYBRID (proposed)
class MeanTCN(nn.Module):
    """Causal dilated convolutions over the traffic covariates; predicts the conditional mean of y."""

    def __init__(self, n, ch=64, dil=(1, 2, 4, 8, 16, 32)):
        super().__init__()
        self.emb = nn.Embedding(n, EMB)
        self.inp = nn.Conv1d(NC + EMB, ch, 1)
        self.convs = nn.ModuleList([nn.Conv1d(ch, ch, 2, dilation=d) for d in dil])
        self.dil = dil
        self.out = nn.Conv1d(ch, 1, 1)

    def forward(self, cov, c):                     # cov (b, L, NC)
        e = self.emb(c)[:, :, None].expand(-1, -1, cov.shape[1])
        h = self.inp(torch.cat([cov.transpose(1, 2), e], 1))
        for conv, d in zip(self.convs, self.dil):
            h = h + F.silu(conv(F.pad(h, (d, 0))))
        return self.out(h)[:, 0]


def train_hybrid(S, cov, steps, dev, seed=0, bs=32, L=720, t_lo=WARM, t_hi=None):
    t_hi = S.train if t_hi is None else t_hi
    torch.manual_seed(seed); rng = np.random.default_rng(seed)
    m = MeanTCN(S.n).to(dev); opt = torch.optim.Adam(m.parameters(), 1e-3)
    Y = torch.tensor(S.y, dtype=torch.float32); C = torch.tensor(cov)
    t0 = time.time()
    for it in range(1, steps + 1):
        c = rng.integers(0, S.n, bs); s = rng.integers(t_lo, t_hi - L + 1, bs)
        idx = torch.tensor(s)[:, None] + torch.arange(L)[None]; cc = torch.tensor(c)
        pred = m(C[cc[:, None], idx].to(dev), cc.to(dev))
        loss = F.mse_loss(pred[:, 63:], Y[cc[:, None], idx].to(dev)[:, 63:])     # skip the receptive-field warm-up
        opt.zero_grad(); loss.backward(); opt.step()
        _log("HYBRID", it, steps, t0, f"mse {loss.item():.4f}")
    return m


@torch.no_grad()
def _mu(m, cov, i, dev):
    m.eval()
    return m(torch.tensor(cov[i:i + 1], device=dev), torch.tensor([i], device=dev))[0].cpu().numpy()


def sample_hybrid(models, S, cov, reps, dev, seed=0):
    """v3 (17 Nov 2026): cross-fitted residuals. Network A is trained on training day 1 and network B
    on training day 2; the residual statistics (Hurst exponent and marginal) are taken from
    out-of-sample residuals (day 2 from A, day 1 from B), so that the in-sample fit of a shared network
    does not whiten the residual. The per-service calibration (ridge on [network output, traffic
    features]) is fitted on the same out-of-sample outputs; the test-day mean uses the average of A and B.
    v2 used in-sample residuals and passed the Hurst criterion in 89 % and the coupling criterion in
    80 % of cases."""
    from .classical import ridge
    A, Bm = models
    rng = np.random.default_rng([seed, 7])
    out = np.zeros((S.n, reps, DAY), np.float32)
    w0, half = WARM + 63, DAY
    for i in range(S.n):
        ma, mb = _mu(A, cov, i, dev), _mu(Bm, cov, i, dev)
        oos = np.r_[mb[w0:half], ma[half:S.train]]                 # out-of-sample on the training period
        test = 0.5 * (ma + mb)[S.train:S.train + DAY]
        Ftr, Fte = features(S.x[i], w0, S.train), features(S.x[i], S.train, S.train + DAY)
        w = ridge(np.c_[oos, Ftr], S.y[i, w0:S.train])
        resid = S.y[i, w0:S.train] - np.c_[oos, Ftr] @ w
        mean = np.c_[test, Fte] @ w
        for r in range(reps):
            out[i, r] = mean + residual_fgn(resid, DAY, rng)[0]
    return out


NEURAL = ["CDeepAR", "CDDPM", "HYBRID"]


def train_and_sample(name, S, mode, dev, reps, seed=0):
    st = STEPS[mode][name]
    if name == "CDDPM":
        m = train_cddpm(S, st, dev, seed)
        return sample_cddpm(m, S, reps, dev)
    cov = covariates(S)
    if name == "CDeepAR":
        return sample_cdeepar(train_cdeepar(S, cov, st, dev, seed), S, cov, reps, dev)
    A = train_hybrid(S, cov, st, dev, seed, t_lo=WARM, t_hi=DAY)
    Bm = train_hybrid(S, cov, st, dev, seed + 1, t_lo=DAY, t_hi=S.train)
    return sample_hybrid((A, Bm), S, cov, reps, dev, seed)
