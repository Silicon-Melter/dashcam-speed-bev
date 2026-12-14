"""Does a per-window horizon (FOE y) deviation from the segment horizon explain the window's speed ratio?

PYTHONPATH=src python scripts/diag_horizon.py runs/preds/e009_bev9_all.csv [col]
Windows of W frames; FOE from stride-8 flow on moving frames; ratio = sum(pred)/sum(label) on frames > 5 m/s.
"""
import sys

import numpy as np
import pandas as pd

from speed.bev import FOE_CSV
from speed.flow import open_flow
from speed.foe import foe_frame

W = 200
df = pd.read_csv(sys.argv[1])
col = sys.argv[2] if len(sys.argv) > 2 else "pred_tta"
foe = pd.read_csv(FOE_CSV).set_index(["split", "seg"])
f8 = open_flow(8)
out = []
for (split, seg), g in df[df.v_ms.notna()].groupby(["split", "seg"]):
    g = g.sort_values("frame")
    ys = foe.loc[(split, seg), "yh"]
    for s in range(0, 1200, W):
        w = g[(g.frame >= s) & (g.frame < s + W)]
        mv = w[w.v_ms > 5]
        if len(mv) < W // 2:
            continue
        rows = mv.row.to_numpy()[::4]
        yw = np.nanmedian([foe_frame(f8[r])[1] for r in rows if np.hypot(*f8[r].astype(np.float32)).mean() > 3])
        out.append((split, seg, s, ys, yw, mv[col].sum() / mv.v_ms.sum(), mv.v_ms.mean()))
t = pd.DataFrame(out, columns=["split", "seg", "start", "yh_seg", "yh_win", "ratio", "v"])
t["dy"] = t.yh_win - t.yh_seg
t["lr"] = np.log(t.ratio)
t["lr_c"] = t.lr - t.groupby(["split", "seg"]).lr.transform("mean")   # within-segment part
for split, q in t.groupby("split"):
    b = np.polyfit(q.dy, q.lr_c, 1)[0]
    print(f"{split}: {len(q)} windows; std dy {q.dy.std():.2f} px; std within-seg log ratio {q.lr_c.std():.4f}; "
          f"corr(dy, lr_c) {np.corrcoef(q.dy, q.lr_c)[0, 1]:+.3f}; slope {b:+.4f}/px")
    # between segments: segment log-ratio vs the segment horizon relative to its placement median
print(t.groupby(["split", "seg"]).agg(yh=("yh_seg", "first"), dy_std=("dy", "std"), lr=("lr", "mean")).round(3).to_string())
