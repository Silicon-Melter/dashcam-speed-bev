"""RAFT optical flow for centred frame pairs (t - k/2, t + k/2) on the hood-free top crop.

python -m speed.flow --check              fp16-vs-fp32 agreement on 200 random pairs
python -m speed.flow --stride 4           -> cache/flow_s4_224x{CROP_H//2}.f16, shape (N, 2, CROP_H//2, 224)
Flow is stored 2x average-pooled, in pixels of the 448-wide frame; channel 0 = u (x), 1 = v (y).
"""
import argparse
import os
import time

import numpy as np
import torch
import torch.nn.functional as F
from torchvision.models.optical_flow import Raft_Large_Weights, raft_large

from speed.cache_frames import W, open_frames
from speed.manifest import CACHE, N_FRAMES, load_manifest

CROP_H = 240                      # frame rows 0..239 of 336 = full-res rows 0..624; hood starts at ~248 in placements A/C
OUT_H, OUT_W = CROP_H // 2, W // 2


def flow_path(k):
    return os.path.join(CACHE, f"flow_s{k}_{OUT_W}x{OUT_H}.f16")


def open_flow(k, mode="r", n=None):
    if n is None:
        n = os.path.getsize(flow_path(k)) // (2 * OUT_H * OUT_W * 2)
    return np.memmap(flow_path(k), dtype=np.float16, mode=mode, shape=(n, 2, OUT_H, OUT_W))


def centred_pairs(k):
    """Frame indices (i, j) within a segment for each target frame t; window shifted inside at edges."""
    t = np.arange(N_FRAMES)
    i = np.clip(t - k // 2, 0, N_FRAMES - 1 - k)
    return i, i + k


def load_raft(dev):
    # C_T_SKHT_V2: Chairs -> Things -> Sintel+KITTI+HD1K+Things mixture (cached locally; the KITTI-only
    # finetune C_T_SKHT_K_V2 could not be downloaded on 18 Oct: DNS failure)
    return raft_large(weights=Raft_Large_Weights.C_T_SKHT_V2).eval().to(dev)


def _prep(x):  # uint8 (B, H, W, 3) on GPU -> float (B, 3, H, W) in [-1, 1]
    return x.permute(0, 3, 1, 2).float().div_(127.5).sub_(1.0)


@torch.inference_mode()
def raft_flow(model, a, b, fp16=False):
    with torch.autocast("cuda", dtype=torch.float16, enabled=fp16):
        f = model(_prep(a), _prep(b), num_flow_updates=12)[-1]
    return F.avg_pool2d(f.float(), 2)


def check_fp16(dev, n=200, k=4, seed=0):
    frames, m = open_frames(), load_manifest()
    model = load_raft(dev)
    rng = np.random.default_rng(seed)
    # half random rows, half stratified: stopped frames and fast frames from labelled splits
    lab = m[m.v_ms.notna()]
    pick = np.concatenate([rng.choice(m.row, n // 2, replace=False),
                           rng.choice(lab.row[lab.v_ms == 0], n // 4, replace=False),
                           rng.choice(lab.row[lab.v_ms > 28], n // 4, replace=False)])
    i_loc, j_loc = centred_pairs(k)
    epe = []
    for s in range(0, len(pick), 16):
        r = pick[s:s + 16]
        base = r - m.frame.values[r]
        ia, ib = base + i_loc[m.frame.values[r]], base + j_loc[m.frame.values[r]]
        a = torch.from_numpy(frames[ia, :CROP_H]).to(dev)
        b = torch.from_numpy(frames[ib, :CROP_H]).to(dev)
        f32, f16 = raft_flow(model, a, b, fp16=False), raft_flow(model, a, b, fp16=True)
        assert torch.isfinite(f16).all()
        epe.append((f32 - f16).norm(dim=1).flatten(1).mean(1).cpu())
    epe = torch.cat(epe)
    print(f"fp16 vs fp32 over {len(epe)} pairs (k={k}): mean EPE {epe.mean():.4f} px, max per-pair mean EPE {epe.max():.4f} px")
    return epe


def compute(k, dev, batch=16):
    frames, m = open_frames(), load_manifest()
    n = len(m)
    out = open_flow(k, "w+", n)
    model = load_raft(dev)
    i_loc, j_loc = centred_pairs(k)
    np.save(os.path.join(CACHE, f"flow_s{k}_pairs.npy"), np.stack([i_loc, j_loc], 1))
    t0 = time.time()
    starts = m.row[m.frame == 0].to_numpy()
    for si, r0 in enumerate(starts):
        seg = torch.from_numpy(np.ascontiguousarray(frames[r0:r0 + N_FRAMES, :CROP_H])).to(dev)
        res = []
        for s in range(0, N_FRAMES, batch):
            res.append(raft_flow(model, seg[i_loc[s:s + batch]], seg[j_loc[s:s + batch]]).half().cpu())
        out[r0:r0 + N_FRAMES] = torch.cat(res).numpy()
        if si % 4 == 0 or si == len(starts) - 1:
            el = time.time() - t0
            print(f"stride {k}: segment {si + 1}/{len(starts)}, {(si + 1) * N_FRAMES / el:.1f} pairs/s, "
                  f"ETA {el / (si + 1) * (len(starts) - si - 1) / 60:.1f} min", flush=True)
    out.flush()
    print(f"done stride {k} in {(time.time() - t0) / 60:.1f} min -> {flow_path(k)}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--stride", type=int)
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--batch", type=int, default=16)
    a = ap.parse_args()
    dev = "cuda"
    if a.check:
        check_fp16(dev)
    if a.stride:
        compute(a.stride, dev, a.batch)
