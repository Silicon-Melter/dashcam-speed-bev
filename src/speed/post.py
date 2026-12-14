"""Per-segment post-processing of per-frame predictions: centred smoothing, then a stop threshold.

python -m speed.post --preds runs/preds/a.csv [runs/preds/b.csv ...] [--col pred_tta]
Averages the given prediction files (ensemble), sweeps smoothers on the labelled rows, reports RMSE +- SE.
"""
import argparse

import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter1d
from scipy.signal import savgol_filter

from speed.metrics import boot_se, fmt, report, rmse

SG_WINDOWS = (11, 21, 31, 41, 61, 81, 121, 161, 201, 241, 301, 401, 601)
SIGMAS = (2, 4, 8, 12, 16, 24, 32, 48, 64)
TAUS = (0.0, 0.2, 0.3, 0.5, 0.8)


def smooth(df, col, kind, param):
    """kind: 'none' | 'sg' (window, polyorder 2, interp edges) | 'gauss' (sigma, nearest edges). Within segment only."""
    out = df[col].to_numpy().copy()
    for _, ix in df.groupby(["split", "seg"]).indices.items():
        ix = ix[np.argsort(df.frame.to_numpy()[ix])]
        x = out[ix]
        if kind == "sg":
            x = savgol_filter(x, param, 2, mode="interp")
        elif kind == "gauss":
            x = gaussian_filter1d(x, param, mode="nearest")
        out[ix] = x
    return np.clip(out, 0, None)


def apply(df, col, kind, param, tau):
    x = smooth(df, col, kind, param)
    x[x < tau] = 0.0
    return x


def ensemble(paths, col):
    dfs = [pd.read_csv(p) for p in paths]
    base = dfs[0].drop(columns=[c for c in dfs[0] if c.startswith("pred")])
    base[col] = np.mean([d.set_index("row").loc[base.row, col].to_numpy() for d in dfs], 0)
    return base


def sweep(df, col, n_boot=1000, seed=0):
    """RMSE per smoother, plus a paired segment-bootstrap SE of its difference from the best smoother."""
    opts = [("none", 0)] + [("sg", w) for w in SG_WINDOWS] + [("gauss", s) for s in SIGMAS]
    segs = df.groupby(["split", "seg"]).ngroup().to_numpy()
    n_seg = segs.max() + 1
    sse, cnt = [], np.bincount(segs, minlength=n_seg)
    for kind, p in opts:
        sse.append(np.bincount(segs, (smooth(df, col, kind, p) - df.v_ms.to_numpy()) ** 2, minlength=n_seg))
    sse = np.array(sse)                                            # (n_opts, n_seg)
    idx = np.random.default_rng(seed).integers(0, n_seg, (n_boot, n_seg))
    boot = np.sqrt(sse[:, idx].sum(-1) / cnt[idx].sum(-1))        # (n_opts, n_boot)
    rm = np.sqrt(sse.sum(1) / cnt.sum())
    best = rm.argmin()
    return pd.DataFrame({"kind": [o[0] for o in opts], "param": [o[1] for o in opts], "rmse": rm, "se": boot.std(1),
                         "d_best": rm - rm[best], "se_d": (boot - boot[best]).std(1)})


def pick_1se(tab):
    """Least aggressive smoother (in table order, within the best one's kind) not worse than the best by > 1 paired SE."""
    best = tab.loc[tab.rmse.idxmin()]
    ok = tab[(tab.d_best <= tab.se_d) & ((tab.kind == best.kind) | (tab.kind == "none"))]
    return ok.iloc[0]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--preds", nargs="+", required=True)
    ap.add_argument("--col", default="pred_tta")
    a = ap.parse_args()
    df = ensemble(a.preds, a.col)
    for split in ("Training", "Validation"):
        q = df[(df.split == split) & df.v_ms.notna()].reset_index(drop=True)
        if not len(q):
            continue
        tab = sweep(q, a.col)
        print(f"== {split} ({len(q)} frames, {q.seg.nunique()} segments) ==\n{tab.round(4).to_string(index=False)}")
        ch = pick_1se(tab)
        taus = [(t, rmse(apply(q, a.col, ch.kind, int(ch.param), t), q.v_ms)) for t in TAUS]
        print(f"1-SE choice: {ch.kind} {int(ch.param)}; stop threshold tau -> RMSE: " + ", ".join(f"{t}: {r:.4f}" for t, r in taus))
        q["post"] = apply(q, a.col, ch.kind, int(ch.param), 0.0)
        print(fmt(report(q, "post", f"{split} after {ch.kind} {int(ch.param)}")))
