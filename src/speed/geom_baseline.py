"""Candidate D: no deep network. Ridge regression of speed on per-cell mean flow magnitudes.

python -m speed.geom_baseline --strides 4,8
Features: for each stride k, mean |flow|/k over a 6x4 grid of cells (rows x cols) -> 24 per stride,
plus their square roots. Fit on all 60 training segments, predict Validation; report raw and smoothed.
"""
import argparse

import numpy as np
import pandas as pd
from sklearn.linear_model import RidgeCV

from speed.flow import open_flow
from speed.manifest import load_manifest
from speed.metrics import fmt, report
from speed.post import apply


def features(k, chunk=2400):
    f = open_flow(k)
    n, _, H, W = f.shape
    out = np.empty((n, 24), np.float32)
    for s in range(0, n, chunk):
        mag = np.linalg.norm(f[s:s + chunk].astype(np.float32), axis=1) / k  # (B, H, W)
        out[s:s + chunk] = mag.reshape(len(mag), 6, H // 6, 4, W // 4).mean((2, 4)).reshape(len(mag), 24)
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--strides", default="4,8")
    a = ap.parse_args()
    m = load_manifest()
    X = np.concatenate([features(int(k)) for k in a.strides.split(",")], 1)
    X = np.concatenate([X, np.sqrt(X)], 1)
    tr, va = (m.split == "Training").to_numpy(), (m.split == "Validation").to_numpy()
    reg = RidgeCV(alphas=np.logspace(-3, 3, 13)).fit(X[tr], m.v_ms[tr])
    print(f"ridge alpha {reg.alpha_}, train RMSE {np.sqrt(np.mean((reg.predict(X[tr]) - m.v_ms[tr]) ** 2)):.3f}")
    df = m[va][["row", "split", "seg", "frame", "placement", "v_ms"]].reset_index(drop=True)
    df["pred"] = np.clip(reg.predict(X[va]), 0, None)
    print(fmt(report(df, "pred", "D raw")))
    for w in (21, 41, 81):
        df[f"sg{w}"] = apply(df, "pred", "sg", w, 0.0)
        print(fmt(report(df, f"sg{w}", f"D + SG{w}"), segs=False))
