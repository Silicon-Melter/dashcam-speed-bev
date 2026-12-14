"""Train one speed regressor on stacked flows; predict held-out training fold + Validation (+ Testing images).

PYTHONPATH=src python -u -m speed.train --name e003_base --fold -1
--fold g : hold out drive group g (0..5) of Training as out-of-fold (OOF); -1 = train on all 60 segments.
Outputs: runs/ckpt/<name>.pt, runs/preds/<name>.csv (pred, pred_flip, pred_tta), runs/logs/<name>.metrics.csv
"""
import argparse
import json
import math
import os
import time

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from timm.utils import ModelEmaV3

from speed.data import augment, FOE_ALIGN, loader, make_ds, still
from speed.manifest import ROOT, load_manifest
from speed.metrics import fmt, report
from speed.model import build_model, forward

RUNS = os.path.join(ROOT, "runs")


@torch.inference_mode()
def predict(model, m, rows, a, dev):
    model.eval()
    out = {}
    for flip in (False, True):
        preds = []
        for x, _, _, r in loader(make_ds(m, rows, a), 256, train=False, workers=4):
            x = x.to(dev, non_blocking=True)
            if flip:  # mirror the image, negate every u channel
                x = x.flip(-1) * sign(x.shape[1], a.n_flow, dev)
            p = forward(model, x)[:, 0] * 10
            preds.append(pd.DataFrame({"row": r.numpy(), "p": p.cpu().numpy()}))
        out["pred_flip" if flip else "pred"] = pd.concat(preds).set_index("row").p
    df = m.loc[rows, ["row", "split", "seg", "frame", "placement", "v_ms"]].set_index("row")
    df["pred"], df["pred_flip"] = out["pred"], out["pred_flip"]
    df["pred_tta"] = (df.pred + df.pred_flip) / 2
    for c in ("pred", "pred_flip", "pred_tta"):
        df[c] = df[c].clip(lower=0)
    return df.reset_index()


def sign(c, n_flow, dev):
    s = torch.ones(c, device=dev)
    s[0:n_flow:2] = -1
    return s[None, :, None, None]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--fold", type=int, default=-1)
    ap.add_argument("--strides", default="2,4,8")
    ap.add_argument("--gray", type=int, default=1)
    ap.add_argument("--backbone", default="convnext_tiny.in12k_ft_in1k")
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--bs", type=int, default=64)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--wd", type=float, default=0.05)
    ap.add_argument("--aux", type=float, default=0.0, help="weight of the acc_fd and yaw auxiliary losses")
    ap.add_argument("--flip", type=int, default=1)
    ap.add_argument("--shift", type=int, default=1)
    ap.add_argument("--align", type=int, default=0, help="shift training frames so their vanishing point matches placement B")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--test", type=int, default=0, help="also predict Testing images")
    ap.add_argument("--pool", default="avg", help="avg (timm head) or attn (attention pooling over the feature map)")
    ap.add_argument("--bev", default="", help="BEV road-stack input at these frame offsets, e.g. -2,-1,0,1,2 (replaces flow)")
    ap.add_argument("--bev_ss", type=int, default=1, help="BEV cache variant: 1 = cell centres, k = k x k anti-aliased")
    ap.add_argument("--add_val", default="", help="Validation segments added to training: 'all' or e.g. 371,374; the rest stay held out")
    ap.add_argument("--still", type=float, default=0.0, help="probability of a zero-motion sample (BEV input only)")
    ap.add_argument("--occ", type=float, default=0.0, help="probability of pasting synthetic vehicles into a BEV stack")
    a = ap.parse_args()
    a.strides = [int(s) for s in a.strides.split(",")]
    a.bev = [int(o) for o in a.bev.split(",")] if a.bev else []
    a.n_flow = 0 if a.bev else 2 * len(a.strides)
    a.in_chans = len(a.bev) if a.bev else a.n_flow + a.gray
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    torch.backends.cudnn.benchmark = True
    dev = "cuda"

    m = load_manifest()
    tr = m[(m.split == "Training") & (m.group != a.fold)].row.to_numpy()
    oof = m[(m.split == "Training") & (m.group == a.fold)].row.to_numpy()
    vm = m[m.split == "Validation"]
    add = vm.seg.unique() if a.add_val == "all" else [int(s) for s in a.add_val.split(",") if s]
    tr = np.concatenate([tr, vm[vm.seg.isin(add)].row.to_numpy()])
    val = vm[~vm.seg.isin(add)].row.to_numpy()
    n_flow = a.n_flow
    model = build_model(a.backbone, a.in_chans, 3, pool=a.pool).to(dev).to(memory_format=torch.channels_last)
    ema = ModelEmaV3(model, decay=0.999)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.wd)
    dl = loader(make_ds(m, tr, a), a.bs, train=True)
    steps, warm = a.epochs * len(dl), len(dl)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1, (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(1, s / steps))))
    print(json.dumps(vars(a)), f"train rows {len(tr)}, oof rows {len(oof)}, val rows {len(val)}, steps {steps}", flush=True)

    align = torch.tensor(m.placement.map(FOE_ALIGN).to_numpy()) if a.align else None
    hist, step, t0 = [], 0, time.time()
    for ep in range(a.epochs):
        model.train()
        tot = n = 0
        for x, y, aux, r in dl:
            x, y, aux = x.to(dev, non_blocking=True), y.to(dev, non_blocking=True), aux.to(dev, non_blocking=True)
            if a.still:  # before augment, so that synthetic vehicles can cross a still scene
                x, y, aux = still(x, y, aux, a.still)
            x, aux = augment(x, aux, n_flow, flip=bool(a.flip), shift=(8, 4) if a.shift else None,
                             base_dx=align[r] if a.align else None, occ=a.occ)
            out = forward(model, x)
            loss = F.mse_loss(out[:, 0], y / 10)
            if a.aux:
                loss = loss + a.aux * (F.mse_loss(out[:, 1], aux[:, 0] / 3) + F.mse_loss(out[:, 2], aux[:, 1] / 0.1))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            ema.update(model, step)
            step += 1
            tot, n = tot + loss.item() * len(y), n + len(y)
        rec = {"epoch": ep + 1, "train_loss": tot / n, "train_rmse_ms": 10 * math.sqrt(tot / n), "min": (time.time() - t0) / 60}
        if ((ep + 1) % 2 == 0 or ep + 1 == a.epochs) and len(oof) + len(val):  # monitoring only; checkpoint = last-epoch EMA
            p = predict(ema.module, m, np.concatenate([oof, val]), a, dev)
            for s in ("Validation", "Training"):
                q = p[p.split == s]
                if len(q):
                    rec[f"{s[:3].lower()}_rmse"] = float(np.sqrt(((q.pred - q.v_ms) ** 2).mean()))
        hist.append(rec)
        print(json.dumps(rec), flush=True)

    os.makedirs(f"{RUNS}/ckpt", exist_ok=True)
    os.makedirs(f"{RUNS}/preds", exist_ok=True)
    torch.save({"args": vars(a), "state": ema.module.state_dict()}, f"{RUNS}/ckpt/{a.name}.pt")
    pd.DataFrame(hist).to_csv(f"{RUNS}/logs/{a.name}.metrics.csv", index=False)
    rows = np.concatenate([oof, val] + ([m[m.split == "Testing"].row.to_numpy()] if a.test else []))
    if not len(rows):  # everything labelled was trained on and no --test
        return print(f"done in {(time.time() - t0) / 60:.1f} min (nothing to predict)")
    p = predict(ema.module, m, rows, a, dev)
    p.to_csv(f"{RUNS}/preds/{a.name}.csv", index=False)
    for s in ("Training", "Validation"):
        q = p[p.split == s]
        if len(q):
            for c in ("pred", "pred_tta"):
                print(fmt(report(q, c, f"{a.name} {'OOF' if s == 'Training' else 'VAL'} {c}"), segs=(c == "pred_tta")), flush=True)
    print(f"done in {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
