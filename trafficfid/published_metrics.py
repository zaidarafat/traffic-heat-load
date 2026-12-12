"""Evaluation metrics for synthetic time series that are used in the literature, re-implemented
for comparison with the integral score Q.

discriminative  - post-hoc GRU classifier real vs synthetic; score = |accuracy - 0.5|
                  (Yoon et al., TimeGAN, NeurIPS 2019). Lower is better.
predictive      - GRU trained on synthetic windows for one-step-ahead prediction, MAE on real
                  windows (train-synthetic-test-real; TimeGAN). Lower is better.
context_fid     - Frechet distance between embeddings of a TS2Vec-style encoder trained on real
                  data (Jeha et al., PSA-GAN, ICLR 2022). Lower is better.
precision,
recall          - k-NN manifold precision and recall in the same embedding
                  (Kynkaanniemi et al., NeurIPS 2019). Higher is better.
authenticity    - share of synthetic windows that are not closer to a training window than that
                  window's own nearest real neighbour (Alaa et al., ICML 2022). Higher is better.

All metrics work on windows of z = (log1p(x) - mu_ref) / sd_ref of length L (one day).
"""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy import linalg

from .config import SLOTS_PER_DAY
L = SLOTS_PER_DAY          # one-day windows
SETTINGS = {
    "quick": {"n_win": 96, "clf_steps": 40, "enc_steps": 40},
    "full": {"n_win": 256, "clf_steps": 400, "enc_steps": 600},
}


def windows(z, n, rng, L=L):
    idx = rng.integers(0, len(z) - L, n)
    return np.stack([z[i:i + L] for i in idx]).astype(np.float32)


# ---------------------------------------------------------------- discriminative and predictive scores
class GRUNet(nn.Module):
    def __init__(self, out, hidden=32):
        super().__init__()
        self.gru = nn.GRU(1, hidden, batch_first=True)
        self.fc = nn.Linear(hidden, out)

    def forward(self, x):
        o, h = self.gru(x)
        return o, h[-1]


def discriminative(real, fake, steps, device, seed=0, bs=64):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    X = np.concatenate([real, fake])[:, :, None]
    y = np.concatenate([np.ones(len(real)), np.zeros(len(fake))]).astype(np.float32)
    perm = rng.permutation(len(X))
    ntr = int(0.8 * len(X))
    tr, te = perm[:ntr], perm[ntr:]
    Xt, yt = torch.tensor(X, device=device), torch.tensor(y, device=device)
    m = GRUNet(1).to(device)
    opt = torch.optim.Adam(m.parameters(), 1e-3)
    for _ in range(steps):
        b = torch.tensor(rng.choice(tr, bs), device=device)
        _, h = m(Xt[b])
        loss = F.binary_cross_entropy_with_logits(m.fc(h).squeeze(1), yt[b])
        opt.zero_grad(); loss.backward(); opt.step()
    with torch.no_grad():
        _, h = m(Xt[torch.tensor(te, device=device)])
        acc = ((m.fc(h).squeeze(1) > 0).float() == yt[torch.tensor(te, device=device)]).float().mean().item()
    return abs(acc - 0.5)


def predictive(real, fake, steps, device, seed=0, bs=64):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    Ft = torch.tensor(fake[:, :, None], device=device)
    Rt = torch.tensor(real[:, :, None], device=device)
    m = GRUNet(1).to(device)
    opt = torch.optim.Adam(m.parameters(), 1e-3)
    for _ in range(steps):
        b = torch.tensor(rng.integers(0, len(Ft), bs), device=device)
        o, _ = m(Ft[b, :-1])
        loss = (m.fc(o) - Ft[b, 1:]).abs().mean()
        opt.zero_grad(); loss.backward(); opt.step()
    with torch.no_grad():
        o, _ = m(Rt[:, :-1])
        return (m.fc(o) - Rt[:, 1:]).abs().mean().item()


# ---------------------------------------------------------------- TS2Vec-style encoder for Context-FID
class DilatedBlock(nn.Module):
    def __init__(self, c, d):
        super().__init__()
        self.c1 = nn.Conv1d(c, c, 3, padding=d, dilation=d)
        self.c2 = nn.Conv1d(c, c, 3, padding=d, dilation=d)

    def forward(self, x):
        return x + self.c2(F.gelu(self.c1(F.gelu(x))))


class Encoder(nn.Module):
    def __init__(self, hidden=64, out=128, depth=6):
        super().__init__()
        self.inp = nn.Linear(1, hidden)
        self.blocks = nn.Sequential(*[DilatedBlock(hidden, 2 ** i) for i in range(depth)])
        self.out = nn.Conv1d(hidden, out, 1)

    def forward(self, x, mask=None):            # x (B, T)
        h = self.inp(x[:, :, None])               # (B, T, H)
        if mask is not None:
            h = h * mask[:, :, None]
        return self.out(self.blocks(h.transpose(1, 2))).transpose(1, 2)   # (B, T, out)

    def embed(self, x):
        return self.forward(x).max(1).values


def _inst_loss(z1, z2):
    B = z1.size(0)
    if B == 1:
        return z1.new_tensor(0.0)
    z = torch.cat([z1, z2], 0).transpose(0, 1)            # T x 2B x C
    sim = z @ z.transpose(1, 2)
    logits = torch.tril(sim, -1)[:, :, :-1] + torch.triu(sim, 1)[:, :, 1:]
    logits = -F.log_softmax(logits, -1)
    i = torch.arange(B, device=z1.device)
    return (logits[:, i, B + i - 1].mean() + logits[:, B + i, i].mean()) / 2


def _temp_loss(z1, z2):
    T = z1.size(1)
    if T == 1:
        return z1.new_tensor(0.0)
    z = torch.cat([z1, z2], 1)                             # B x 2T x C
    sim = z @ z.transpose(1, 2)
    logits = torch.tril(sim, -1)[:, :, :-1] + torch.triu(sim, 1)[:, :, 1:]
    logits = -F.log_softmax(logits, -1)
    t = torch.arange(T, device=z1.device)
    return (logits[:, t, T + t - 1].mean() + logits[:, T + t, t].mean()) / 2


def hier_loss(z1, z2):
    loss, d = 0.0, 0
    while z1.size(1) > 1:
        loss = loss + _inst_loss(z1, z2) + _temp_loss(z1, z2)
        d += 1
        z1 = F.max_pool1d(z1.transpose(1, 2), 2).transpose(1, 2)
        z2 = F.max_pool1d(z2.transpose(1, 2), 2).transpose(1, 2)
    return loss / max(d, 1)


def train_encoder(z_train, steps, device, seed=0, bs=16, T=2 * L):
    """TS2Vec training: two overlapping random crops with random timestamp masking,
    hierarchical instance-wise and temporal contrastive loss."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    enc = Encoder().to(device)
    opt = torch.optim.AdamW(enc.parameters(), 1e-3)
    for _ in range(steps):
        x = torch.tensor(windows(z_train, bs, rng, T), device=device)
        cl = int(rng.integers(T // 4, T))
        l1, l2 = sorted(rng.integers(0, T - cl + 1, 2))
        r1, r2 = l1 + cl, l2 + cl                          # crops [l1, r1) and [l2, r2), overlap [l2, r1)
        if r1 - l2 < 2:                                     # overlap too short for the loss
            continue
        m1 = (torch.rand(bs, r1 - l1, device=device) > 0.5).float()
        m2 = (torch.rand(bs, r2 - l2, device=device) > 0.5).float()
        z1 = enc(x[:, l1:r1], m1)[:, l2 - l1:]
        z2 = enc(x[:, l2:r2], m2)[:, :r1 - l2]
        loss = hier_loss(F.normalize(z1, dim=-1), F.normalize(z2, dim=-1))
        opt.zero_grad(); loss.backward(); opt.step()
    enc.eval()
    return enc


@torch.no_grad()
def embed(enc, w, device):
    return enc.embed(torch.tensor(w, device=device)).cpu().numpy().astype(np.float64)


def frechet(a, b):
    mu1, mu2 = a.mean(0), b.mean(0)
    s1, s2 = np.cov(a, rowvar=False), np.cov(b, rowvar=False)
    # tr sqrt(s1 s2) = sum of sqrt eigenvalues of s1^(1/2) s2 s1^(1/2) (symmetric, stable, any scipy version)
    w, V = linalg.eigh(s1)
    r = (V * np.sqrt(np.clip(w, 0, None))) @ V.T
    tr = np.sqrt(np.clip(linalg.eigvalsh(r @ s2 @ r), 0, None)).sum()
    return float(((mu1 - mu2) ** 2).sum() + np.trace(s1) + np.trace(s2) - 2 * tr)


def _knn_radius(A, k):
    d = np.sqrt(((A[:, None] - A[None]) ** 2).sum(-1))
    return np.sort(d, 1)[:, k]                             # column 0 is the point itself


def precision_recall(real_e, fake_e, k=5):
    rr, rf = _knn_radius(real_e, k), _knn_radius(fake_e, k)
    d = np.sqrt(((fake_e[:, None] - real_e[None]) ** 2).sum(-1))      # fake x real
    precision = float((d <= rr[None]).any(1).mean())
    recall = float((d.T <= rf[None]).any(1).mean())
    return precision, recall


def authenticity(train_e, fake_e):
    dtr = np.sqrt(((train_e[:, None] - train_e[None]) ** 2).sum(-1))
    np.fill_diagonal(dtr, np.inf)
    nn_real = dtr.min(1)
    d = np.sqrt(((fake_e[:, None] - train_e[None]) ** 2).sum(-1))
    j = d.argmin(1)
    return float((d[np.arange(len(fake_e)), j] > nn_real[j]).mean())


METRICS = ["discriminative", "predictive", "context_fid", "precision", "recall", "authenticity"]
HIGHER_IS_BETTER = {"discriminative": False, "predictive": False, "context_fid": False,
                    "precision": True, "recall": True, "authenticity": True}
