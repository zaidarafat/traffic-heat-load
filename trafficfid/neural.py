"""Neural generators (PyTorch), trained once on all source series with a learned series embedding.

All models work on z = (log1p(x) - mu_s) / sd_s, standardised per source series s with the
statistics of its training weeks.

RGAN    - recurrent WGAN-GP in the style of DoppelGANger: an LSTM emits S=12 slots per step,
          conditioned on the series; generates one week, weeks are generated independently.
TVAE    - convolutional VAE with a Gaussian decoder (TimeVAE-like), one week per sample.
DDPM    - denoising diffusion model with a 1-D U-Net, cosine schedule, T=200, one week per sample.
DeepAR  - autoregressive LSTM with Gaussian output and time-of-day/week covariates; generates
          the whole 10-week horizon continuously after a two-week warm-up.
"""
import math
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from .config import WEEK, SLOTS_PER_DAY
W8 = WEEK // 8          # length after three stride-2 convolutions (126 for 10-minute data)
W16 = WEEK // 16        # after four (63)

EMB = 8


# ================================================================ data preparation
class Prepared:
    def __init__(self, trains):
        ys = [np.log1p(np.maximum(t, 0)) for t in trains]
        self.mu = np.array([y.mean() for y in ys])
        self.sd = np.array([y.std() + 1e-8 for y in ys])
        self.z = [(y - m) / s for y, m, s in zip(ys, self.mu, self.sd)]
        self.n_series = len(trains)
        wins, cls = [], []
        for s, z in enumerate(self.z):
            k = len(z) // WEEK
            for j in range(k):
                wins.append(z[j * WEEK:(j + 1) * WEEK])
                cls.append(s)
        self.weeks = np.array(wins, dtype=np.float32)     # (N, WEEK), aligned to the week start
        self.cls = np.array(cls, dtype=np.int64)

    def to_x(self, z, s):
        z = np.clip(z, -10, 10)
        return np.maximum(np.expm1(z * self.sd[s] + self.mu[s]), 0)


def _batch(prep, bs, rng, device):
    i = rng.integers(0, len(prep.weeks), bs)
    x = torch.from_numpy(prep.weeks[i]).unsqueeze(1).to(device)
    c = torch.from_numpy(prep.cls[i]).to(device)
    return x, c


def _log(name, step, total, t0, msg):
    el = time.time() - t0
    eta = el / max(step, 1) * (total - step)
    print(f"  [{name}] step {step}/{total}  {msg}  elapsed {el/60:.1f} min, eta {eta/60:.1f} min", flush=True)


# ================================================================ TVAE
class TVAE(nn.Module):
    def __init__(self, n_series, latent=32):
        super().__init__()
        self.emb = nn.Embedding(n_series, EMB)
        self.enc = nn.Sequential(
            nn.Conv1d(1 + EMB, 32, 5, 2, 2), nn.SiLU(),
            nn.Conv1d(32, 64, 5, 2, 2), nn.SiLU(),
            nn.Conv1d(64, 128, 5, 2, 2), nn.SiLU())          # 1008 -> 126
        self.to_stats = nn.Linear(128 * W8, 2 * latent)
        self.from_z = nn.Linear(latent + EMB, 128 * W8)
        self.dec = nn.Sequential(
            nn.ConvTranspose1d(128, 64, 4, 2, 1), nn.SiLU(),
            nn.ConvTranspose1d(64, 32, 4, 2, 1), nn.SiLU(),
            nn.ConvTranspose1d(32, 1, 4, 2, 1))
        self.latent = latent

    def decode(self, z, c):
        h = self.from_z(torch.cat([z, self.emb(c)], 1)).view(-1, 128, W8)
        return self.dec(h)

    def forward(self, x, c):
        e = self.emb(c)[:, :, None].expand(-1, -1, x.shape[-1])
        mu, logv = self.to_stats(self.enc(torch.cat([x, e], 1)).flatten(1)).chunk(2, 1)
        z = mu + torch.randn_like(mu) * torch.exp(0.5 * logv)
        return self.decode(z, c), mu, logv


def train_tvae(prep, steps, device, seed=0, bs=32):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    m = TVAE(prep.n_series).to(device)
    opt = torch.optim.Adam(m.parameters(), 1e-3)
    t0 = time.time()
    for it in range(1, steps + 1):
        x, c = _batch(prep, bs, rng, device)
        xh, mu, logv = m(x, c)
        rec = 0.5 * ((x - xh) ** 2).sum((1, 2)).mean()
        kl = -0.5 * (1 + logv - mu ** 2 - logv.exp()).sum(1).mean()
        loss = rec + kl
        opt.zero_grad(); loss.backward(); opt.step()
        if it % max(steps // 10, 1) == 0:
            _log("TVAE", it, steps, t0, f"rec {rec.item():.1f} kl {kl.item():.1f}")
    return m


@torch.no_grad()
def sample_tvae(m, s, n_weeks, device):
    m.eval()
    c = torch.full((n_weeks,), s, dtype=torch.long, device=device)
    z = torch.randn(n_weeks, m.latent, device=device)
    return m.decode(z, c).squeeze(1).cpu().numpy()


# ================================================================ DDPM
def _cosine_schedule(T, s=0.008):
    t = torch.linspace(0, T, T + 1) / T
    f = torch.cos((t + s) / (1 + s) * math.pi / 2) ** 2
    ab = f / f[0]
    betas = (1 - ab[1:] / ab[:-1]).clamp(1e-5, 0.999)
    return betas


def _sinus(t, dim):
    half = dim // 2
    f = torch.exp(-math.log(10000) * torch.arange(half, device=t.device) / half)
    a = t.float()[:, None] * f[None]
    return torch.cat([a.sin(), a.cos()], 1)


class ResBlock(nn.Module):
    def __init__(self, cin, cout, edim):
        super().__init__()
        self.n1, self.c1 = nn.GroupNorm(8, cin), nn.Conv1d(cin, cout, 3, 1, 1)
        self.e = nn.Linear(edim, cout)
        self.n2, self.c2 = nn.GroupNorm(8, cout), nn.Conv1d(cout, cout, 3, 1, 1)
        self.skip = nn.Conv1d(cin, cout, 1) if cin != cout else nn.Identity()

    def forward(self, x, e):
        h = self.c1(F.silu(self.n1(x))) + self.e(e)[:, :, None]
        h = self.c2(F.silu(self.n2(h)))
        return h + self.skip(x)


class UNet1D(nn.Module):
    def __init__(self, n_series, ch=(32, 64, 128), edim=128):
        super().__init__()
        self.edim = edim
        self.temb = nn.Sequential(nn.Linear(edim, edim), nn.SiLU(), nn.Linear(edim, edim))
        self.cemb = nn.Embedding(n_series, edim)
        self.inp = nn.Conv1d(1, ch[0], 3, 1, 1)
        self.down, self.pool = nn.ModuleList(), nn.ModuleList()
        c = ch[0]
        for co in ch:
            self.down.append(nn.ModuleList([ResBlock(c, co, edim), ResBlock(co, co, edim)]))
            self.pool.append(nn.Conv1d(co, co, 4, 2, 1))
            c = co
        self.mid = nn.ModuleList([ResBlock(c, c, edim), ResBlock(c, c, edim)])
        self.up, self.unpool = nn.ModuleList(), nn.ModuleList()
        for co in reversed(ch):
            self.unpool.append(nn.ConvTranspose1d(c, c, 4, 2, 1))
            self.up.append(nn.ModuleList([ResBlock(c + co, co, edim), ResBlock(co, co, edim)]))
            c = co
        self.out = nn.Sequential(nn.GroupNorm(8, c), nn.SiLU(), nn.Conv1d(c, 1, 3, 1, 1))

    def forward(self, x, t, cl):
        e = self.temb(_sinus(t, self.edim)) + self.cemb(cl)
        h = self.inp(x)
        skips = []
        for (r1, r2), p in zip(self.down, self.pool):
            h = r2(r1(h, e), e)
            skips.append(h)
            h = p(h)
        for r in self.mid:
            h = r(h, e)
        for (r1, r2), u in zip(self.up, self.unpool):
            h = u(h)
            h = torch.cat([h, skips.pop()], 1)
            h = r2(r1(h, e), e)
        return self.out(h)


PADDED = 1 << (WEEK - 1).bit_length()          # next power of two (1024 for 10-minute data)
PAD = PADDED - WEEK
X0_CLIP = 10.0      # standardised log scale; real training weeks lie within about [-6, 9]


def _pad(x):
    return F.pad(x, (0, PAD), mode="reflect") if PAD else x


def train_ddpm(prep, steps, device, seed=0, bs=32, T=200):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    m = UNet1D(prep.n_series).to(device)
    ema = UNet1D(prep.n_series).to(device)
    ema.load_state_dict(m.state_dict())
    opt = torch.optim.AdamW(m.parameters(), 2e-4)
    betas = _cosine_schedule(T).to(device)
    ab = torch.cumprod(1 - betas, 0)
    t0 = time.time()
    for it in range(1, steps + 1):
        x, c = _batch(prep, bs, rng, device)
        x = _pad(x)
        t = torch.randint(0, T, (bs,), device=device)
        eps = torch.randn_like(x)
        a = ab[t][:, None, None]
        loss = F.mse_loss(m(a.sqrt() * x + (1 - a).sqrt() * eps, t, c), eps)
        opt.zero_grad(); loss.backward(); opt.step()
        with torch.no_grad():
            d = min(0.999, (1 + it) / (10 + it))       # EMA with warm-up
            for pe, pm in zip(ema.parameters(), m.parameters()):
                pe.mul_(d).add_(pm, alpha=1 - d)
        if it % max(steps // 10, 1) == 0:
            _log("DDPM", it, steps, t0, f"loss {loss.item():.4f}")
    ema.betas = betas
    return ema


@torch.no_grad()
def sample_ddpm(m, s, n_weeks, device, bs=64):
    m.eval()
    betas = m.betas
    T = len(betas)
    alphas = 1 - betas
    ab = torch.cumprod(alphas, 0)
    out = []
    for i in range(0, n_weeks, bs):
        n = min(bs, n_weeks - i)
        c = torch.full((n,), s, dtype=torch.long, device=device)
        x = torch.randn(n, 1, PADDED, device=device)
        for t in reversed(range(T)):
            tt = torch.full((n,), t, dtype=torch.long, device=device)
            eps = m(x, tt, c)
            # predict x0 and clip it, then use the posterior q(x_{t-1} | x_t, x0): the direct
            # eps-form mean divides by sqrt(alpha_t), which explodes at the first steps of the
            # cosine schedule (beta close to 1)
            x0 = ((x - (1 - ab[t]).sqrt() * eps) / ab[t].sqrt()).clamp(-X0_CLIP, X0_CLIP)
            if t > 0:
                ab_prev = ab[t - 1]
                mean = (ab_prev.sqrt() * betas[t] * x0 + alphas[t].sqrt() * (1 - ab_prev) * x) / (1 - ab[t])
                var = betas[t] * (1 - ab_prev) / (1 - ab[t])
                x = mean + var.sqrt() * torch.randn_like(x)
            else:
                x = x0
        out.append(x[:, 0, :WEEK].cpu().numpy())
    return np.concatenate(out)


# ================================================================ RGAN (DoppelGANger-style WGAN-GP)
S_PER_STEP = 12


class Gen(nn.Module):
    def __init__(self, n_series, hidden=128, zdim=16, sdim=8):
        super().__init__()
        self.emb = nn.Embedding(n_series, EMB)
        self.h0 = nn.Linear(zdim + EMB, 2 * hidden)
        self.lstm = nn.LSTM(sdim + EMB, hidden, batch_first=True)
        self.out = nn.Linear(hidden, S_PER_STEP)
        self.zdim, self.sdim, self.hidden = zdim, sdim, hidden

    def forward(self, c):
        n = len(c)
        e = self.emb(c)
        z0 = torch.randn(n, self.zdim, device=c.device)
        h, cc = torch.tanh(self.h0(torch.cat([z0, e], 1))).chunk(2, 1)
        steps = WEEK // S_PER_STEP
        zs = torch.randn(n, steps, self.sdim, device=c.device)
        inp = torch.cat([zs, e[:, None].expand(-1, steps, -1)], 2)
        o, _ = self.lstm(inp, (h[None].contiguous(), cc[None].contiguous()))
        return self.out(o).reshape(n, 1, WEEK)


class Disc(nn.Module):
    def __init__(self, n_series):
        super().__init__()
        self.emb = nn.Embedding(n_series, EMB)
        self.net = nn.Sequential(
            nn.Conv1d(1 + EMB, 32, 5, 2, 2), nn.LeakyReLU(0.2),
            nn.Conv1d(32, 64, 5, 2, 2), nn.LeakyReLU(0.2),
            nn.Conv1d(64, 128, 5, 2, 2), nn.LeakyReLU(0.2),
            nn.Conv1d(128, 128, 5, 2, 2), nn.LeakyReLU(0.2))   # 1008 -> 63
        self.fc = nn.Linear(128 * W16, 1)

    def forward(self, x, c):
        e = self.emb(c)[:, :, None].expand(-1, -1, x.shape[-1])
        return self.fc(self.net(torch.cat([x, e], 1)).flatten(1))


def train_rgan(prep, steps, device, seed=0, bs=32, n_critic=5, gp=10.0):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    G, D = Gen(prep.n_series).to(device), Disc(prep.n_series).to(device)
    og = torch.optim.Adam(G.parameters(), 1e-4, betas=(0.5, 0.9))
    od = torch.optim.Adam(D.parameters(), 1e-4, betas=(0.5, 0.9))
    t0 = time.time()
    for it in range(1, steps + 1):
        for _ in range(n_critic):
            x, c = _batch(prep, bs, rng, device)
            with torch.no_grad():
                xf = G(c)
            a = torch.rand(bs, 1, 1, device=device)
            xi = (a * x + (1 - a) * xf).requires_grad_(True)
            g = torch.autograd.grad(D(xi, c).sum(), xi, create_graph=True)[0]
            lp = ((g.flatten(1).norm(dim=1) - 1) ** 2).mean()
            ld = D(xf, c).mean() - D(x, c).mean() + gp * lp
            od.zero_grad(); ld.backward(); od.step()
        _, c = _batch(prep, bs, rng, device)
        lg = -D(G(c), c).mean()
        og.zero_grad(); lg.backward(); og.step()
        if it % max(steps // 10, 1) == 0:
            _log("RGAN", it, steps, t0, f"D {ld.item():.3f} G {lg.item():.3f}")
    return G


@torch.no_grad()
def sample_rgan(G, s, n_weeks, device):
    G.eval()
    c = torch.full((n_weeks,), s, dtype=torch.long, device=device)
    return G(c).squeeze(1).cpu().numpy()


# ================================================================ DeepAR
def _cov(t0, n, device):
    t = torch.arange(t0, t0 + n, device=device).float()
    return torch.stack([torch.sin(2 * math.pi * t / SLOTS_PER_DAY), torch.cos(2 * math.pi * t / SLOTS_PER_DAY),
                        torch.sin(2 * math.pi * t / WEEK), torch.cos(2 * math.pi * t / WEEK)], -1)


class DeepAR(nn.Module):
    def __init__(self, n_series, hidden=64):
        super().__init__()
        self.emb = nn.Embedding(n_series, EMB)
        self.lstm = nn.LSTM(1 + 4 + EMB, hidden, num_layers=2, batch_first=True)
        self.head = nn.Linear(hidden, 2)

    def step_in(self, zprev, cov, c):
        e = self.emb(c)[:, None].expand(-1, zprev.shape[1], -1)
        return torch.cat([zprev, cov, e], -1)

    def forward(self, zprev, cov, c, state=None):
        o, state = self.lstm(self.step_in(zprev, cov, c), state)
        mu, ls = self.head(o).chunk(2, -1)
        return mu, ls.clamp(-6, 3), state


def train_deepar(prep, steps, device, seed=0, bs=32, L=WEEK):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    m = DeepAR(prep.n_series).to(device)
    opt = torch.optim.Adam(m.parameters(), 1e-3)
    t0 = time.time()
    for it in range(1, steps + 1):
        s = rng.integers(0, prep.n_series, bs)
        zs, covs = [], []
        for si in s:
            z = prep.z[si]
            st = rng.integers(1, len(z) - L)
            zs.append(z[st - 1:st + L])
            covs.append(_cov(st, L, "cpu"))
        zz = torch.tensor(np.array(zs), dtype=torch.float32, device=device)[:, :, None]
        cov = torch.stack(covs).to(device)
        c = torch.from_numpy(s).to(device)
        mu, ls, _ = m(zz[:, :-1], cov, c)
        y = zz[:, 1:]
        loss = (ls + 0.5 * ((y - mu) / ls.exp()) ** 2).mean()
        opt.zero_grad(); loss.backward()
        nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        opt.step()
        if it % max(steps // 10, 1) == 0:
            _log("DeepAR", it, steps, t0, f"nll {loss.item():.4f}")
    return m


@torch.no_grad()
def sample_deepar(m, prep, s, n_paths, horizon, t_start, device, warm=2 * WEEK):
    """Warm up on the last `warm` training slots of series s, then sample `horizon` slots."""
    m.eval()
    z = prep.z[s]
    hist = torch.tensor(z[-warm:], dtype=torch.float32, device=device)[None, :, None].repeat(n_paths, 1, 1)
    c = torch.full((n_paths,), s, dtype=torch.long, device=device)
    cov = _cov(t_start - warm, warm, device)[None].repeat(n_paths, 1, 1)
    _, _, state = m(hist[:, :-1], cov[:, 1:], c)
    prev = hist[:, -1:]
    out = np.empty((n_paths, horizon), dtype=np.float32)
    for k in range(horizon):
        cv = _cov(t_start + k, 1, device)[None].repeat(n_paths, 1, 1)
        mu, ls, state = m(prev, cv, c, state)
        prev = mu + ls.exp() * torch.randn_like(mu)
        prev = prev.clamp(-8, 8)
        out[:, k] = prev[:, 0, 0].cpu().numpy()
    return out


# ================================================================ uniform interface
STEPS = {  # training iterations per mode
    "quick": {"TVAE": 200, "DDPM": 200, "RGAN": 60, "DeepAR": 150},
    "full": {"TVAE": 6000, "DDPM": 30000, "RGAN": 6000, "DeepAR": 8000},
}


def train(name, prep, mode, device, seed=0):
    st = STEPS[mode][name]
    return {"TVAE": train_tvae, "DDPM": train_ddpm, "RGAN": train_rgan, "DeepAR": train_deepar}[name](prep, st, device, seed)


def generate(name, model, prep, s, n_rep, n_weeks, t_start, device):
    """Returns an array (n_rep, n_weeks * WEEK) of synthetic traffic for source series s."""
    if name == "DeepAR":
        z = sample_deepar(model, prep, s, n_rep, n_weeks * WEEK, t_start, device)
    else:
        f = {"TVAE": sample_tvae, "DDPM": sample_ddpm, "RGAN": sample_rgan}[name]
        w = f(model, s, n_rep * n_weeks, device)
        z = w.reshape(n_rep, n_weeks * WEEK)
    return np.stack([prep.to_x(zi, s) for zi in z])
