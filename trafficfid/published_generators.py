"""Published generators run through their original implementations (added after the confirmation runs,
at the request of the authors, 10 Nov 2026; evaluation code and thresholds unchanged):

  DGAN          DoppelGANger [Lin et al., IMC 2020] in the PyTorch implementation of gretel-synthetics
                (timeseries_dgan.DGAN), installed with `pip install gretel-synthetics --no-deps`.
                Attribute = series index (discrete), feature = log1p traffic, one week per example,
                default DGAN architecture, sample_len 12 (as in our RGAN).
  Diffusion-TS  Yuan & Qiao, ICLR 2024, official code (github.com/Y-debug-sys/Diffusion-TS, MIT licence),
                downloaded on first use into third_party/. Unconditional, univariate, one week per
                example, every series min-max scaled to [-1, 1] on its own training weeks (as in the
                original data loader); settings of the long-sequence configuration (solar.yaml):
                4 encoder / 4 decoder layers, d_model 96, 500 diffusion steps, L1 + Fourier loss,
                warm-up to lr 8e-4, plateau decay, EMA 0.995.

Both are trained on the aligned training weeks of all series (as our neural generators) and produce
REPLICATES series of EVAL_WEEKS independent weeks for every series.
"""
import io
import math
import os
import sys
import time
import zipfile
import urllib.request
import numpy as np

from .config import WEEK

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
THIRD = os.path.join(HERE, "third_party")
DTS_URL = "https://codeload.github.com/Y-debug-sys/Diffusion-TS/zip/refs/heads/main"

STEPS = {"quick": {"DGAN": 60, "Diffusion-TS": 60}, "full": {"DGAN": 6000, "Diffusion-TS": 12000}}


def training_weeks(trains):
    """Aligned weeks of the training period: arrays (n_examples, WEEK) of log1p values and series index."""
    L, S = [], []
    for s, tr in enumerate(trains):
        k = len(tr) // WEEK
        L.append(np.log1p(np.maximum(tr[:k * WEEK], 0)).reshape(k, WEEK))
        S += [s] * k
    return np.concatenate(L), np.array(S)


# ------------------------------------------------------------------ DoppelGANger (gretel-synthetics)
def run_dgan(trains, n_weeks, reps, mode, device, seed, log=print):
    import torch
    try:
        from gretel_synthetics.timeseries_dgan.dgan import DGAN
        from gretel_synthetics.timeseries_dgan.config import DGANConfig, OutputType
    except ImportError:
        sys.exit("gretel-synthetics is missing: pip install gretel-synthetics --no-deps category_encoders")
    torch.manual_seed(seed); np.random.seed(seed)
    L, S = training_weeks(trains)
    n_ser = len(trains)
    batch = int(min(100, len(L)))
    steps_per_epoch = math.ceil(len(L) / batch)
    epochs = max(1, STEPS[mode]["DGAN"] // steps_per_epoch)
    sample_len = 12 if WEEK % 12 == 0 else next(d for d in (8, 7, 6, 4, 3, 2, 1) if WEEK % d == 0)
    cfg = DGANConfig(max_sequence_len=WEEK, sample_len=sample_len, batch_size=batch, epochs=epochs,
                     cuda=(device == "cuda"))
    log(f"DGAN: {len(L)} training weeks, batch {batch}, {epochs} epochs ({epochs * steps_per_epoch} steps), "
        f"sample_len {sample_len}")
    model = DGAN(cfg)
    t0 = time.time()
    model.train_numpy(features=L[:, :, None].astype(np.float32), feature_types=[OutputType.CONTINUOUS],
                      attributes=S[:, None].astype(np.float32), attribute_types=[OutputType.DISCRETE])
    log(f"DGAN: trained in {(time.time() - t0) / 60:.1f} min")
    need = n_weeks * reps
    pools = {s: [] for s in range(n_ser)}
    for it in range(200):
        if all(len(v) >= need for v in pools.values()):
            break
        a, f = model.generate_numpy(max(batch, 4 * n_ser * need // 10 + 1))
        f = np.asarray(f, dtype=float).reshape(len(a), WEEK)
        for s_, w in zip(np.asarray(a).reshape(len(a), -1)[:, 0], f):
            s_ = int(round(float(s_)))
            if 0 <= s_ < n_ser and len(pools[s_]) < need:
                pools[s_].append(w)
    short = {s: need - len(v) for s, v in pools.items() if len(v) < need}
    if short:
        log(f"DGAN: attribute never generated for some series, weeks taken from other series: {short}")
    allw = [w for v in pools.values() for w in v]
    rng = np.random.default_rng(seed)
    Y = np.zeros((n_ser, reps, n_weeks * WEEK), dtype=np.float32)
    for s in range(n_ser):
        ws = pools[s] + [allw[i] for i in rng.integers(0, len(allw), need - len(pools[s]))]
        ws = np.array(ws[:need]).reshape(reps, n_weeks * WEEK)
        Y[s] = np.expm1(np.clip(ws, 0, 60))
    return Y, model


# ------------------------------------------------------------------ Diffusion-TS (official code)
def _diffusion_ts_path(log=print):
    root = os.path.join(THIRD, "Diffusion-TS")
    if not os.path.exists(os.path.join(root, "Models", "interpretable_diffusion", "gaussian_diffusion.py")):
        os.makedirs(THIRD, exist_ok=True)
        log(f"downloading Diffusion-TS from {DTS_URL}")
        data = urllib.request.urlopen(DTS_URL, timeout=120).read()
        with zipfile.ZipFile(io.BytesIO(data)) as z:
            z.extractall(THIRD)
        os.rename(os.path.join(THIRD, "Diffusion-TS-main"), root)
    return root


class _EMA:
    def __init__(self, model, decay=0.995, every=10):
        import copy
        self.m = copy.deepcopy(model).eval()
        self.decay, self.every, self.k = decay, every, 0
        for p in self.m.parameters():
            p.requires_grad_(False)

    def update(self, model):
        import torch
        self.k += 1
        if self.k % self.every:
            return
        with torch.no_grad():
            for pe, p in zip(self.m.parameters(), model.parameters()):
                pe.mul_(self.decay).add_(p.detach(), alpha=1 - self.decay)
            for be, b in zip(self.m.buffers(), model.buffers()):
                be.copy_(b)


def run_diffusion_ts(trains, n_weeks, reps, mode, device, seed, log=print, batch=16, accum=2):
    import torch
    root = _diffusion_ts_path(log)
    if root not in sys.path:
        sys.path.insert(0, root)
    try:
        from Models.interpretable_diffusion.gaussian_diffusion import Diffusion_TS
        from engine.lr_sch import ReduceLROnPlateauWithWarmup
    except ImportError as e:
        sys.exit(f"Diffusion-TS import failed ({e}); pip install einops")
    torch.manual_seed(seed); np.random.seed(seed)
    L, S = training_weeks(trains)
    n_ser = len(trains)
    lo = np.array([L[S == s].min() for s in range(n_ser)])
    hi = np.array([L[S == s].max() for s in range(n_ser)]) + 1e-9
    Z = 2 * (L - lo[S, None]) / (hi - lo)[S, None] - 1
    quick = mode == "quick"
    model = Diffusion_TS(seq_length=WEEK, feature_size=1, n_layer_enc=1 if quick else 4, n_layer_dec=1 if quick else 4,
                         d_model=32 if quick else 96, timesteps=20 if quick else 500,
                         sampling_timesteps=20 if quick else 500, loss_type="l1", beta_schedule="cosine", n_heads=4,
                         mlp_hidden_times=4, attn_pd=0.0, resid_pd=0.0, kernel_size=1, padding_size=0).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=1e-5, betas=(0.9, 0.96))
    sch = ReduceLROnPlateauWithWarmup(opt, factor=0.5, patience=2000, min_lr=1e-5, threshold=0.1,
                                      threshold_mode="rel", warmup_lr=8e-4, warmup=500, verbose=False)
    ema = _EMA(model)
    data = torch.tensor(Z[:, :, None], dtype=torch.float32)
    steps = STEPS[mode]["Diffusion-TS"]
    log(f"Diffusion-TS: {len(Z)} training weeks of {WEEK} slots, {steps} steps, batch {batch} x {accum}")
    g = torch.Generator().manual_seed(seed)
    t0 = time.time()
    model.train()
    it = 0
    while it < steps:
        tot = 0.0
        try:
            for _ in range(accum):
                idx = torch.randint(0, len(data), (min(batch, len(data)),), generator=g)
                x = data[idx].to(device)
                loss = model(x, target=x) / accum
                loss.backward()
                tot += loss.item()
        except torch.cuda.OutOfMemoryError:
            opt.zero_grad(set_to_none=True)
            loss = x = None
            torch.cuda.empty_cache()
            if batch == 1:
                raise
            batch, accum = batch // 2, accum * 2
            log(f"  Diffusion-TS: GPU memory full, batch {batch} x {accum} (same effective batch)")
            continue
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step(); sch.step(tot); opt.zero_grad()
        ema.update(model)
        if it % 500 == 0 or it == steps - 1:
            log(f"  Diffusion-TS step {it}/{steps} loss {tot:.4f} lr {opt.param_groups[0]['lr']:.2e} "
                f"{(time.time() - t0) / 60:.1f} min")
        it += 1
    need = n_weeks * reps
    total = need * n_ser
    out, sbatch = [], 32
    ema.m.to(device)
    with torch.no_grad():
        while sum(len(o) for o in out) < total:
            k = min(sbatch, total - sum(len(o) for o in out))
            try:
                out.append(ema.m.generate_mts(batch_size=k).detach().cpu().numpy()[:, :, 0])
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache()
                sbatch = max(1, sbatch // 2)
                log(f"  Diffusion-TS: GPU memory full, sampling batch {sbatch}")
                continue
            log(f"  Diffusion-TS sampled {sum(len(o) for o in out)}/{total}, {(time.time() - t0) / 60:.1f} min")
    W = np.concatenate(out)[:total].reshape(n_ser, reps, n_weeks * WEEK)
    W = np.clip(W, -1.5, 1.5)
    Y = np.zeros_like(W, dtype=np.float32)
    for s in range(n_ser):
        Y[s] = np.expm1(lo[s] + (W[s] + 1) / 2 * (hi[s] - lo[s]))
    return Y, ema.m
