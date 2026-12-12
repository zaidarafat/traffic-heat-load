"""Paper 2, revision (pre-specified 10 Dec 2026, before any run): a published conditional diffusion model with the
settings of its paper, CSDI (Tashiro et al., NeurIPS 2021), as an additional deep conditional generator.

    pip install linear_attention_transformer pyyaml
    python 31_csdi.py --tag services          --data data/p2_services.npz    --split 0
    python 31_csdi.py --tag services_conf     --data data/p2_services.npz    --split 1
    (and services_o2 / services_conf_o2 with data/p2_services_o2.npz, services_o3 / services_conf_o3 with _o3)
    python 31_csdi.py --tag services_quick --max_units 20 --epochs 1      # pipeline test

Implementation: the official code (github.com/ermongroup/CSDI, commit 7f24a43, downloaded into third_party/CSDI on
first use) with its model class CSDI_base unchanged and the configuration of the paper for forecasting with long
sequences, config/base_forecasting.yaml: 4 residual layers, 64 channels, 8 heads, linear attention, diffusion
embedding 128, 50 steps, quadratic schedule beta 1e-4 to 0.5, time embedding 128, feature embedding 16; Adam with
learning rate 1e-3 and weight decay 1e-6, 100 epochs, batch size 8, learning rate divided by 10 at 75 % and 90 % of
the epochs (utils.train of the official code); conditioning by the "test pattern" of CSDI forecasting.
Task: two features per window (K = 2): the standardised log request rate and the standardised log CPU of a service
(model space of heatgen.data.Services); one window is one day (L = 1440 minutes); time points are the minute of the
day. The request rate is observed and the CPU is the target, in training and in generation, so CSDI generates the
CPU of the test day given its traffic, like the other conditional generators. Training windows: hours 0-48 of every
service of the split, starting every 4 hours (7 windows per service); one model per split and origin, trained jointly
on all services (no service embedding: CSDI has none). Three samples per service, as for every generator.
Output: results/<tag>/synthetic/CSDI.npz (Y: services x 3 x 1440, CPU), evaluated by 30_revision_analysis.py.
"""
import argparse
import io
import os
import sys
import time
import urllib.request
import zipfile

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from heatgen.data import Services, DAY

COMMIT = "7f24a436f08d98853a6b43d4f7f04e5a65ecdf27"
SRC = os.path.join("third_party", "CSDI")
REPS = 3
CONFIG = {
    "train": {"epochs": 100, "batch_size": 8, "lr": 1.0e-3},
    "diffusion": {"layers": 4, "channels": 64, "nheads": 8, "diffusion_embedding_dim": 128, "beta_start": 0.0001,
                  "beta_end": 0.5, "num_steps": 50, "schedule": "quad", "is_linear": True},
    "model": {"is_unconditional": 0, "timeemb": 128, "featureemb": 16, "target_strategy": "test"},
}
STRIDE = 240


def fetch():
    if not os.path.exists(os.path.join(SRC, "main_model.py")):
        url = f"https://github.com/ermongroup/CSDI/archive/{COMMIT}.zip"
        print(f"downloading {url}")
        z = zipfile.ZipFile(io.BytesIO(urllib.request.urlopen(url).read()))
        root = z.namelist()[0]
        os.makedirs(SRC, exist_ok=True)
        for n in z.namelist():
            if n.endswith("/"):
                continue
            p = os.path.join(SRC, n[len(root):])
            os.makedirs(os.path.dirname(p), exist_ok=True)
            open(p, "wb").write(z.read(n))
    sys.path.insert(0, SRC)


def build(dev):
    import torch
    from main_model import CSDI_base

    class CSDI_Heat(CSDI_base):
        """CSDI_base of the official code; data handling as CSDI_PM25, conditioning as CSDI_Forecasting."""

        def __init__(self, config, device):
            super().__init__(2, config, device)

        def process_data(self, batch):
            od = batch["observed_data"].to(self.device).float().permute(0, 2, 1)
            om = batch["observed_mask"].to(self.device).float().permute(0, 2, 1)
            tp = batch["timepoints"].to(self.device).float()
            gm = batch["gt_mask"].to(self.device).float().permute(0, 2, 1)
            return od, om, tp, gm, om, torch.zeros(len(od), dtype=torch.long, device=self.device)

        def forward(self, batch, is_train=1):
            od, om, tp, gm, _, _ = self.process_data(batch)
            cond_mask = gm if is_train == 0 else om * gm      # test pattern of CSDI forecasting
            side = self.get_side_info(tp, cond_mask)
            f = self.calc_loss if is_train == 1 else self.calc_loss_valid
            return f(od, cond_mask, om, side, is_train)

    import copy
    return CSDI_Heat(copy.deepcopy(CONFIG), dev).to(dev)


def batch_of(S, rows, starts):
    import torch
    X = np.stack([np.stack([S.x[i, s:s + DAY], S.y[i, s:s + DAY]], 1) for i, s in zip(rows, starts)])
    gm = np.zeros_like(X)
    gm[:, :, 0] = 1.0                                  # traffic observed, CPU target
    tp = np.stack([(np.arange(s, s + DAY) % DAY).astype(float) for s in starts])
    return {"observed_data": torch.tensor(X), "observed_mask": torch.ones(X.shape), "gt_mask": torch.tensor(gm),
            "timepoints": torch.tensor(tp)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/p2_services.npz")
    ap.add_argument("--split", type=int, default=0)
    ap.add_argument("--tag", default="services")
    ap.add_argument("--max_units", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=CONFIG["train"]["epochs"])
    ap.add_argument("--device", default="auto")
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    out = os.path.join("results", a.tag, "synthetic", "CSDI.npz")
    if os.path.exists(out) and not a.force:
        print(f"{out} exists, skipped"); return
    os.makedirs(os.path.dirname(out), exist_ok=True)
    fetch()
    import torch
    dev = ("cuda" if torch.cuda.is_available() else "cpu") if a.device == "auto" else a.device
    torch.manual_seed(0); np.random.seed(0)
    S = Services(a.data, a.split, a.max_units)
    model = build(dev)
    starts = list(range(0, S.train - DAY + 1, STRIDE))
    items = [(i, s) for i in range(S.n) for s in starts]
    bs, ep = CONFIG["train"]["batch_size"], a.epochs
    opt = torch.optim.Adam(model.parameters(), lr=CONFIG["train"]["lr"], weight_decay=1e-6)
    sch = torch.optim.lr_scheduler.MultiStepLR(opt, milestones=[int(0.75 * ep), int(0.9 * ep)], gamma=0.1)
    rng = np.random.default_rng(0)
    t0 = time.time()
    print(f"=== {time.ctime()}  CSDI {a.tag}: {S.n} services, {len(items)} windows, {ep} epochs x "
          f"{int(np.ceil(len(items) / bs))} iterations, device {dev}", flush=True)
    for e in range(ep):
        model.train()
        order = rng.permutation(len(items))
        tot = 0.0
        for k in range(0, len(order), bs):
            sel = [items[j] for j in order[k:k + bs]]
            opt.zero_grad()
            loss = model(batch_of(S, [i for i, _ in sel], [s for _, s in sel]))
            loss.backward()
            opt.step()
            tot += loss.item() * len(sel)
        sch.step()
        el = (time.time() - t0) / 60
        print(f"  epoch {e + 1}/{ep}  loss {tot / len(items):.4f}  elapsed {el:.1f} min, eta {el / (e + 1) * (ep - e - 1):.1f} min",
              flush=True)
    model.eval()
    Y = np.zeros((S.n, REPS, DAY), np.float32)
    with torch.no_grad():
        for k in range(0, S.n, 16):
            rows = list(range(k, min(k + 16, S.n)))
            smp = model.evaluate(batch_of(S, rows, [S.train] * len(rows)), REPS)[0]   # (B, REPS, K, L)
            ys = smp[:, :, 1, :].cpu().numpy()
            for j, i in enumerate(rows):
                Y[i] = S.to_cpu(ys[j], i)
    real = S.C[:, S.train:S.train + DAY]
    lz, lr = np.log(Y + 1e-6), np.log(real + 1e-6)
    print(f"CSDI done in {(time.time() - t0) / 60:.1f} min; log CPU mean/sd synthetic {lz.mean():.2f}/{lz.std():.2f}, "
          f"real {lr.mean():.2f}/{lr.std():.2f}, finite {np.isfinite(Y).mean():.3f}")
    np.savez_compressed(out, Y=Y, ids=S.ids)


if __name__ == "__main__":
    main()
