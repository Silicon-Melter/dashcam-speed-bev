"""RMSE reports on per-frame prediction tables (columns: split, seg, frame, v_ms, placement, <pred>)."""
import numpy as np
import pandas as pd


def rmse(a, b):
    return float(np.sqrt(np.mean((np.asarray(a) - np.asarray(b)) ** 2)))


def boot_se(df, col, n=1000, seed=0):
    """Segment-level bootstrap standard error of the pooled RMSE."""
    g = df.assign(se=(df[col] - df.v_ms) ** 2).groupby(["split", "seg"]).se.agg(["sum", "count"]).to_numpy()
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(g), (n, len(g)))
    return float(np.sqrt(g[idx, 0].sum(1) / g[idx, 1].sum(1)).std())


def report(df, col="pred", title=""):
    e = df[col] - df.v_ms
    stop = df.v_ms == 0
    seg = df.assign(e=e).groupby(["split", "seg"]).agg(rmse=("e", lambda x: np.sqrt(np.mean(x ** 2))), bias=("e", "mean"),
                                                        v_mean=("v_ms", "mean"), stop_frac=("v_ms", lambda x: np.mean(x == 0)))
    bins = pd.cut(df.v_ms, [-0.01, 0.0, 5, 15, 25, 50], labels=["0", "0-5", "5-15", "15-25", "25+"])
    out = {
        "title": title, "n": len(df), "rmse": rmse(df[col], df.v_ms), "rmse_kmh": 3.6 * rmse(df[col], df.v_ms),
        "se": boot_se(df, col), "bias": float(e.mean()),
        "rmse_stopped": rmse(df[col][stop], 0) if stop.any() else np.nan,
        "rmse_moving": rmse(df[col][~stop], df.v_ms[~stop]),
        "by_bin": df.assign(e=e).groupby(bins, observed=True).e.apply(lambda x: np.sqrt(np.mean(x ** 2))).round(3).to_dict(),
        "by_placement": df.assign(e=e).groupby("placement").e.apply(lambda x: np.sqrt(np.mean(x ** 2))).round(3).to_dict(),
        "seg": seg,
    }
    return out


def fmt(r, segs=True):
    s = (f"{r['title']}: RMSE {r['rmse']:.3f} m/s ({r['rmse_kmh']:.2f} km/h) +- {r['se']:.3f} SE, bias {r['bias']:+.3f}, "
         f"stopped {r['rmse_stopped']:.3f}, moving {r['rmse_moving']:.3f}, n={r['n']}\n  by speed bin {r['by_bin']}  by placement {r['by_placement']}")
    if segs:
        s += "\n" + r["seg"].round(3).to_string()
    return s
