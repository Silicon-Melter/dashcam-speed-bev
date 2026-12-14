"""Paired segment-bootstrap comparison of two CV prediction files (raw and smoothed), plus worst OOF segments.

PYTHONPATH=src python scripts/compare.py runs/preds/A_cv.csv runs/preds/B_cv.csv [sg_window]
"""
import sys

import numpy as np
import pandas as pd

from speed.post import smooth

a = pd.read_csv(sys.argv[1]).set_index("row")
b = pd.read_csv(sys.argv[2]).set_index("row")
win = int(sys.argv[3]) if len(sys.argv) > 3 else 241
for split in ("Training", "Validation"):
    t = b[b.split == split]
    if not len(t):  # e.g. fold -1 runs have no OOF rows
        continue
    ta = a.loc[t.index]
    for lab, (pa, pb) in {"raw": (ta.pred_tta.to_numpy(), t.pred_tta.to_numpy()),
                          f"sg{win}": (smooth(ta.reset_index(), "pred_tta", "sg", win), smooth(t.reset_index(), "pred_tta", "sg", win))}.items():
        ea, eb = (pa - t.v_ms.to_numpy()) ** 2, (pb - t.v_ms.to_numpy()) ** 2
        seg = t.groupby("seg").ngroup().to_numpy()
        n = seg.max() + 1
        sa, sb, c = np.bincount(seg, ea, n), np.bincount(seg, eb, n), np.bincount(seg, minlength=n)
        idx = np.random.default_rng(0).integers(0, n, (2000, n))
        d = np.sqrt(sb[idx].sum(1) / c[idx].sum(1)) - np.sqrt(sa[idx].sum(1) / c[idx].sum(1))
        ra, rb = np.sqrt(sa.sum() / c.sum()), np.sqrt(sb.sum() / c.sum())
        print(f"{split:10s} {lab:6s} A {ra:.3f}  B {rb:.3f}  diff {rb - ra:+.3f} +- {d.std():.3f} (paired SE)")
    if split == "Training":
        sa_seg = ((ta.pred_tta - t.v_ms) ** 2).groupby(t.seg).mean() ** 0.5
        sb_seg = ((t.pred_tta - t.v_ms) ** 2).groupby(t.seg).mean() ** 0.5
        worst = (sa_seg + sb_seg).sort_values().index[-8:]
        print("  worst OOF segments (A -> B):", ", ".join(f"{s}: {sa_seg[s]:.2f}->{sb_seg[s]:.2f}" for s in worst))
        print(f"  segments < 1 m/s: A {(sa_seg < 1).sum()}, B {(sb_seg < 1).sum()}; B better on {(sb_seg < sa_seg).sum()}/{len(sa_seg)}")
    else:
        sa_seg = ((ta.pred_tta - t.v_ms) ** 2).groupby(t.seg).mean() ** 0.5
        sb_seg = ((t.pred_tta - t.v_ms) ** 2).groupby(t.seg).mean() ** 0.5
        print(f"  val segments where B is better: {(sb_seg < sa_seg).sum()}/{len(sa_seg)}")
