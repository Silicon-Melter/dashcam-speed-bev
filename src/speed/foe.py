"""Focus of expansion (FOE) per segment from stride-8 flow: where the vanishing point sits per placement.

python -m speed.foe  ->  table of per-segment median FOE (x, y) in full-resolution pixels
For pure forward motion every flow vector points away from the FOE: u*(y - y0) - v*(x - x0) = 0,
i.e. linear in (x0, y0). Solved per frame by least squares over pixels with |flow| > 1 px.
"""
import numpy as np
import pandas as pd

from speed.flow import open_flow
from speed.manifest import load_manifest

SCALE = 1164 / 224  # 224-wide flow grid -> full-resolution pixels


def foe_frame(f):
    u, v = f[0].astype(np.float32), f[1].astype(np.float32)
    H, W = u.shape
    y, x = np.mgrid[0:H, 0:W].astype(np.float32)
    w = np.hypot(u, v) > 1.0
    if w.sum() < 200:
        return np.nan, np.nan
    A = np.stack([-v[w], u[w]], 1)            # coefficients of (x0, y0) in  u*y - v*x = u*y0 - v*x0
    b = u[w] * y[w] - v[w] * x[w]
    sol, *_ = np.linalg.lstsq(A, b, rcond=None)
    return sol[0] * SCALE, sol[1] * SCALE


if __name__ == "__main__":
    m = load_manifest()
    f = open_flow(8)
    rows = []
    for (split, seg), g in m.groupby(["split", "seg"], sort=False):
        pick = g.row.to_numpy()[::20]
        if "v_ms" in g and g.v_ms.notna().all():
            pick = g.row.to_numpy()[(g.v_ms.to_numpy() > 8)][::20]  # moving frames only (labelled splits)
        xy = np.array([foe_frame(f[r]) for r in pick])
        rows.append({"split": split, "seg": seg, "placement": g.placement.iloc[0], "n": len(pick),
                     "foe_x": np.nanmedian(xy[:, 0]), "foe_y": np.nanmedian(xy[:, 1])})
    t = pd.DataFrame(rows)
    print(t.round(1).to_string(index=False))
    print(t.groupby(["split", "placement"])[["foe_x", "foe_y"]].agg(["median", "std"]).round(1))
