"""Decode every JPEG once into a uint8 RGB memmap at 448x336.

python -m speed.cache_frames  ->  cache/frames_448x336.u8, shape (N, 336, 448, 3)
"""
import os
import time
from multiprocessing import Pool

import cv2
import numpy as np

from speed.manifest import CACHE, load_manifest

H, W = 336, 448
FRAMES = os.path.join(CACHE, f"frames_{W}x{H}.u8")


def open_frames(mode="r", n=None):
    if n is None:
        n = os.path.getsize(FRAMES) // (H * W * 3)
    return np.memmap(FRAMES, dtype=np.uint8, mode=mode, shape=(n, H, W, 3))


def _work(args):
    rows, paths, n = args
    cv2.setNumThreads(1)
    mm = open_frames("r+", n)
    for r, p in zip(rows, paths):
        im = cv2.imread(p, cv2.IMREAD_REDUCED_COLOR_2)  # DCT-domain 1/2 decode -> 582x437 BGR
        mm[r] = cv2.resize(im, (W, H), interpolation=cv2.INTER_AREA)[:, :, ::-1]
    mm.flush()
    return len(rows)


GRAY_H, GRAY_W = 120, 224          # frame rows 0..239 (hood-free crop, see flow.CROP_H) at half size
GRAY = os.path.join(CACHE, f"gray_{GRAY_W}x{GRAY_H}.u8")


def open_gray(mode="r", n=None):
    if n is None:
        n = os.path.getsize(GRAY) // (GRAY_H * GRAY_W)
    return np.memmap(GRAY, dtype=np.uint8, mode=mode, shape=(n, GRAY_H, GRAY_W))


def build_gray():
    f = open_frames()
    g = open_gray("w+", len(f))
    for s in range(0, len(f), 1200):
        g[s:s + 1200] = [cv2.resize(cv2.cvtColor(im[:2 * GRAY_H], cv2.COLOR_RGB2GRAY), (GRAY_W, GRAY_H),
                                    interpolation=cv2.INTER_AREA) for im in f[s:s + 1200]]
    g.flush()
    print(f"gray cache {g.shape} -> {GRAY}")


if __name__ == "__main__":
    import sys
    if "--gray" in sys.argv:
        build_gray()
        sys.exit()
    m = load_manifest()
    n = len(m)
    open_frames("w+", n).flush()
    chunks = [(m.row.values[i:i + 600], m.path.values[i:i + 600], n) for i in range(0, n, 600)]
    t0, done = time.time(), 0
    with Pool(24) as pool:
        for k in pool.imap_unordered(_work, chunks):
            done += k
            if done % 12000 < 600:
                print(f"{done}/{n} frames, {done / (time.time() - t0):.0f} img/s", flush=True)
    print(f"done {n} frames in {time.time() - t0:.0f} s -> {FRAMES}")
