"""Bird's-eye view (BEV) of the road ahead from full-resolution frames, per-segment vanishing point.

python -m speed.bev [--ss 5]  ->  cache/bev_240x196[_ss5].u8, shape (N, 196, 240): row 0 = 26 m ahead, row 195 = 6.5 m;
                          columns = lateral -6..+6 m. Ground points move by v*dt metres per frame, uniformly.
--ss k samples every BEV cell on a k x k sub-grid and averages (anti-aliasing: near the car one BEV cell
spans ~2.6 image rows and ~7 columns, which plain bilinear sampling aliases).
Camera: f = 910 px (comma2k19 intrinsics), height 1.22 m (openpilot default; any error is a global scale).
The vanishing point (cx, horizon) of each segment comes from its own flow (images only, same for all splits).
"""
import os
import sys
from multiprocessing import Pool

import cv2
import numpy as np
import pandas as pd

from speed.flow import open_flow
from speed.foe import foe_frame
from speed.manifest import CACHE, N_FRAMES, load_manifest

F_PX, CAM_H = 910.0, 1.22
ZS = np.arange(26.0, 6.45, -0.1)            # 196 rows, 0.1 m
XS = np.arange(-6.0, 6.0, 0.05)             # 240 cols, 0.05 m
BEV_H, BEV_W = len(ZS), len(XS)
BEV = os.path.join(CACHE, f"bev_{BEV_W}x{BEV_H}.u8")
FOE_CSV = os.path.join(CACHE, "foe_per_segment.csv")


def bev_path(ss=1):
    return BEV if ss == 1 else BEV.replace(".u8", f"_ss{ss}.u8")


def open_bev(mode="r", n=None, ss=1):
    path = bev_path(ss)
    if n is None:
        n = os.path.getsize(path) // (BEV_H * BEV_W)
    return np.memmap(path, dtype=np.uint8, mode=mode, shape=(n, BEV_H, BEV_W))


def segment_foe(m):
    """Median FOE per segment over frames whose stride-8 mean |flow| > 3 px (moving; no labels used)."""
    f8, out = open_flow(8), []
    for (split, seg), g in m.groupby(["split", "seg"], sort=False):
        rows = g.row.to_numpy()[::10]
        moving = [r for r in rows if np.hypot(*f8[r].astype(np.float32)).mean() > 3.0]
        xy = np.array([foe_frame(f8[r]) for r in moving[::2]]) if moving else np.full((1, 2), np.nan)
        out.append((split, seg, g.placement.iloc[0], len(moving), np.nanmedian(xy[:, 0]), np.nanmedian(xy[:, 1])))
    return pd.DataFrame(out, columns=["split", "seg", "placement", "n_moving", "cx", "yh"])


def _work(args):
    rows, paths, cx, yh, n, ss = args
    # k x k sub-samples centred on every cell (k = 1: the cell centres themselves)
    zs = (ZS[:, None] + 0.1 * ((ss - 1) / 2 - np.arange(ss)) / ss).ravel()
    xs = (XS[:, None] + 0.05 * (np.arange(ss) - (ss - 1) / 2) / ss).ravel()
    Z, X = np.meshgrid(zs, xs, indexing="ij")
    mx, my = (cx + F_PX * X / Z).astype(np.float32), (yh + F_PX * CAM_H / Z).astype(np.float32)
    mm = open_bev("r+", n, ss)
    for r, p in zip(rows, paths):
        b = cv2.remap(cv2.imread(p, cv2.IMREAD_GRAYSCALE), mx, my, cv2.INTER_LINEAR, borderValue=0)
        mm[r] = b if ss == 1 else cv2.resize(b, (BEV_W, BEV_H), interpolation=cv2.INTER_AREA)
    mm.flush()
    return len(rows)


if __name__ == "__main__":
    ss = int(sys.argv[sys.argv.index("--ss") + 1]) if "--ss" in sys.argv else 1
    m = load_manifest()
    if os.path.exists(FOE_CSV):  # same vanishing points for every BEV variant
        foe = pd.read_csv(FOE_CSV)
    else:
        foe = segment_foe(m)
        # placement median replaces a segment estimate that is missing (no moving frames)
        for c in ("cx", "yh"):
            foe[c] = foe[c].fillna(foe.groupby("placement")[c].transform("median"))
        foe.to_csv(FOE_CSV, index=False)
    print(foe.groupby("split")[["cx", "yh"]].describe().round(1))
    n = len(m)
    open_bev("w+", n, ss).flush()
    jobs = []
    for (split, seg), g in m.groupby(["split", "seg"], sort=False):
        e = foe[(foe.split == split) & (foe.seg == seg)].iloc[0]
        for s in range(0, N_FRAMES, 300):
            jobs.append((g.row.values[s:s + 300], g.path.values[s:s + 300], e.cx, e.yh, n, ss))
    with Pool(16) as pool:
        print("frames", sum(pool.imap_unordered(_work, jobs)), "->", bev_path(ss))
