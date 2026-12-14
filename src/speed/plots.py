"""Figures for slide 3 and the log: predicted vs true speed per segment, per-frame error over all frames."""
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def slide_figures(df, pred_col, out_prefix, title):
    """df: one split, columns seg, frame, v_ms, <pred_col>. Writes <out_prefix>_{segments,error,scatter}.png (km/h)."""
    os.makedirs(os.path.dirname(out_prefix), exist_ok=True)
    df = df.sort_values(["seg", "frame"]).reset_index(drop=True)
    t, p = df.v_ms.to_numpy() * 3.6, df[pred_col].to_numpy() * 3.6
    overall = float(np.sqrt(np.mean((p - t) ** 2)))
    segs = df.seg.unique()

    fig, axes = plt.subplots(int(np.ceil(len(segs) / 2)), 2, figsize=(12, 1.9 * np.ceil(len(segs) / 2)), sharex=True)
    for ax, s in zip(axes.flat, segs):
        q = df.seg == s
        r = float(np.sqrt(np.mean((p[q] - t[q]) ** 2)))
        ax.plot(df.frame[q] / 20, t[q], color="0.2", lw=1.2, label="true")
        ax.plot(df.frame[q] / 20, p[q], color="tab:orange", lw=0.9, label="predicted")
        ax.set_title(f"segment {s}: RMSE {r:.2f} km/h ({r / 3.6:.2f} m/s)", fontsize=9)
        ax.set_ylabel("km/h", fontsize=8)
    for ax in axes[-1]:
        ax.set_xlabel("time in segment (s)")
    axes.flat[0].legend(fontsize=8, loc="best")
    fig.suptitle(f"{title}: predicted vs true speed", fontsize=11)
    fig.tight_layout()
    fig.savefig(f"{out_prefix}_segments.png", dpi=130)
    plt.close(fig)

    err = np.abs(p - t)
    roll = np.sqrt(np.convolve((p - t) ** 2, np.ones(100) / 100, mode="same"))
    fig, ax = plt.subplots(figsize=(12, 3.2))
    ax.plot(err, color="tab:blue", lw=0.4, alpha=0.6, label="|error| per frame")
    ax.plot(roll, color="tab:red", lw=1.2, label="rolling RMSE (100 frames)")
    ax.axhline(overall, color="k", ls="--", lw=1, label=f"overall RMSE {overall:.2f} km/h ({overall / 3.6:.3f} m/s)")
    for b in np.flatnonzero(np.diff(df.seg.to_numpy())) + 1:
        ax.axvline(b, color="0.7", lw=0.6)
    ax.set_xlabel(f"frame index over all {len(df)} frames (segments separated by grey lines)")
    ax.set_ylabel("km/h")
    ax.set_title(f"{title}: per-frame error across all frames")
    ax.legend(fontsize=8, loc="upper right")
    fig.tight_layout()
    fig.savefig(f"{out_prefix}_error.png", dpi=130)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(4.5, 4.5))
    ax.scatter(t, p, s=1, alpha=0.3)
    lim = [0, max(t.max(), p.max()) * 1.05]
    ax.plot(lim, lim, "k--", lw=0.8)
    ax.set_xlim(lim), ax.set_ylim(lim)
    ax.set_xlabel("true speed (km/h)"), ax.set_ylabel("predicted speed (km/h)")
    ax.set_title(f"{title}\nRMSE {overall:.2f} km/h", fontsize=9)
    fig.tight_layout()
    fig.savefig(f"{out_prefix}_scatter.png", dpi=130)
    plt.close(fig)
    return overall
