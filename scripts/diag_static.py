"""Image-only stillness statistic: robust BEV change between frames t-k and t+k (clamped inside the segment).

PYTHONPATH=src python scripts/diag_static.py  ->  runs/diag/static_k8.csv (row, q25, q50 of |BEV diff| in gray levels)
"""
import os

import numpy as np
import pandas as pd

from speed.bev import open_bev
from speed.manifest import ROOT, load_manifest

K = 8
m = load_manifest()
bv = open_bev()
out = []
for (split, seg), g in m.groupby(["split", "seg"], sort=False):
    rows = g.row.to_numpy()
    x = bv[rows[0]:rows[-1] + 1].astype(np.int16)                 # one segment, 1200 frames
    f = np.arange(len(rows))
    a, b = x[np.clip(f - K, 0, len(f) - 1)], x[np.clip(f + K, 0, len(f) - 1)]
    d = np.abs(a - b).reshape(len(f), -1).astype(np.float32)
    d[(a == 0).reshape(len(f), -1) | (b == 0).reshape(len(f), -1)] = np.nan  # outside the image
    q = np.nanpercentile(d, [25, 50], axis=1)
    out.append(pd.DataFrame({"row": rows, "q25": q[0], "q50": q[1]}))
os.makedirs(f"{ROOT}/runs/diag", exist_ok=True)
pd.concat(out).to_csv(f"{ROOT}/runs/diag/static_k{K}.csv", index=False)
