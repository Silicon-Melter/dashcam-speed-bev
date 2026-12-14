"""Frame manifest built from directory listings; the only reader of annotation files.

python -m speed.manifest  ->  cache/manifest.csv (one row per frame, all splits)
"""
import os
import re

import numpy as np
import pandas as pd

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
RAW = os.path.join(ROOT, "data", "raw")
CACHE = os.path.join(ROOT, "cache")
MANIFEST = os.path.join(CACHE, "manifest.csv")
SPLITS = ("Training", "Validation", "Testing")
N_FRAMES = 1200

# Camera placement (re-mount epoch) from dashboard-vent template matching on static median images.
PLACEMENT_C = {15, 16, 17, 18, 19, 20, 22, 23, 24, 26, 27}
PLACEMENT_B_TRAIN = {30, 40, 64}

# Training drives (boot-clock clusters), merged into 6 leave-one-group-out folds.
DRIVE_GROUP = {}
for g, segs in enumerate([
    range(3, 15),                                                         # G0 placement A, no stops
    [15, 16, 17, 18, 19, 20, 22, 23, 24, 26, 27],                         # G1 placement C
    [28, 29, 32, 33, 34, 35, 36, 39, 55, 56, 57, 58, 59, 60, 61, 62, 63],  # G2 placement A
    [30, 40, 64],                                                         # G3 placement B (shift probe)
    [41, 43, 44, 45, 46, 47, 48, 49, 50, 52],                             # G4 placement A
    [65, 66, 68, 69, 70, 71, 72],                                         # G5 placement A
]):
    for s in segs:
        DRIVE_GROUP[s] = g


def placement(split, seg):
    if split != "Training" or seg in PLACEMENT_B_TRAIN:
        return "B"
    return "C" if seg in PLACEMENT_C else "A"


def seg_dir(split, seg):
    return os.path.join(RAW, split, f"Comma_2k19_{seg}")


def read_labels(split, seg, approved=False):
    """The single chokepoint for annotation files. Testing needs approved=True (final_eval only)."""
    if split == "Testing" and not approved:
        raise PermissionError("Testing labels are locked until the approved final evaluation")
    return pd.read_csv(os.path.join(seg_dir(split, seg), "labels.csv"))


def _central_diff(v, ts, k=5):
    i = np.arange(len(v))
    lo, hi = np.clip(i - k, 0, len(v) - 1), np.clip(i + k, 0, len(v) - 1)
    return (v[hi] - v[lo]) / (ts[hi] - ts[lo])


def build_manifest():
    rows = []
    for split in SPLITS:
        segs = sorted(int(d.rsplit("_", 1)[1]) for d in os.listdir(os.path.join(RAW, split)))
        for seg in segs:
            names = sorted(f for f in os.listdir(seg_dir(split, seg)) if f.endswith(".jpg"))
            idx = [int(re.fullmatch(rf"image{seg}_(\d{{8}})\.jpg", f).group(1)) for f in names]
            assert idx == list(range(1, N_FRAMES + 1)), (split, seg, len(idx))
            df = pd.DataFrame({
                "split": split, "seg": seg, "frame": np.arange(N_FRAMES),
                "path": [os.path.join(seg_dir(split, seg), f) for f in names],
                "placement": placement(split, seg),
                "group": DRIVE_GROUP.get(seg, -1) if split == "Training" else -1,
            })
            if split != "Testing":
                lab = read_labels(split, seg)
                assert (lab["filename"].to_numpy() == np.array(names)).all(), (split, seg)
                ts = lab["timestamp"].to_numpy()
                v = lab["car_speed_km_h"].to_numpy() / 3.6
                df["ts"] = ts
                df["v_ms"] = v
                df["acc_fd"] = _central_diff(v, ts)
                df["yaw"] = lab["gyro_down_rad_s"].to_numpy()
                df["steer"] = lab["steering_angle_rad"].to_numpy()
            rows.append(df)
    m = pd.concat(rows, ignore_index=True)
    m.insert(0, "row", np.arange(len(m)))
    return m


def load_manifest():
    return pd.read_csv(MANIFEST)


if __name__ == "__main__":
    os.makedirs(CACHE, exist_ok=True)
    m = build_manifest()
    m.to_csv(MANIFEST, index=False)
    print(m.groupby(["split", "placement"]).seg.nunique())
    print(m.groupby("split").size())
    print("labels present (non-NaN v_ms) per split:", m.groupby("split").v_ms.count().to_dict())
