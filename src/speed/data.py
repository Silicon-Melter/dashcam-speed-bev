"""Batches of stacked centred-pair flows (+ optional grayscale frame) for speed regression."""
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import BatchSampler, DataLoader, Dataset, RandomSampler, SequentialSampler

from speed.bev import XS, ZS, open_bev
from speed.cache_frames import open_gray
from speed.flow import open_flow

GRAY_MEAN, GRAY_STD = 0.40, 0.20


class FlowBatches(Dataset):
    """Indexed by a list of manifest rows; returns one whole batch (fewer memmap calls)."""

    def __init__(self, m, rows, strides, gray):
        self.rows = np.asarray(rows)
        self.strides, self.gray = strides, gray
        self.y = m.v_ms.to_numpy(np.float32)
        aux = m[["acc_fd", "yaw"]].to_numpy(np.float32) if "acc_fd" in m else np.zeros((len(m), 2), np.float32)
        self.aux = np.nan_to_num(aux)
        self._mm = None

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, ii):
        if self._mm is None:  # open lazily, once per worker
            self._mm = [open_flow(k) for k in self.strides] + ([open_gray()] if self.gray else [])
        r = np.sort(self.rows[np.asarray(ii)])
        parts = [mm[r] for mm in self._mm[:len(self.strides)]]
        x = np.concatenate([p.astype(np.float32) / (2 * k) for p, k in zip(parts, self.strides)], 1)
        if self.gray:
            g = (self._mm[-1][r].astype(np.float32) / 255 - GRAY_MEAN) / GRAY_STD
            x = np.concatenate([x, g[:, None]], 1)
        return torch.from_numpy(x), torch.from_numpy(self.y[r]), torch.from_numpy(self.aux[r]), torch.from_numpy(r)


class BEVBatches(Dataset):
    """Stack of BEV road frames at frame offsets (clamped inside the segment) around each target row."""

    def __init__(self, m, rows, offsets, ss=1):
        self.rows, self.offsets, self.ss = np.asarray(rows), np.asarray(offsets), ss
        self.frame = m.frame.to_numpy()
        self.y = m.v_ms.to_numpy(np.float32)
        self.aux = np.nan_to_num(m[["acc_fd", "yaw"]].to_numpy(np.float32))
        self._mm = None

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, ii):
        if self._mm is None:
            self._mm = open_bev(ss=self.ss)
        r = np.sort(self.rows[np.asarray(ii)])
        f = self.frame[r]
        src = (r - f)[:, None] + np.clip(f[:, None] + self.offsets[None], 0, 1199)
        x = self._mm[src.ravel()].reshape(len(r), len(self.offsets), *self._mm.shape[1:])
        x = (x.astype(np.float32) / 255 - GRAY_MEAN) / GRAY_STD
        return torch.from_numpy(x), torch.from_numpy(self.y[r]), torch.from_numpy(self.aux[r]), torch.from_numpy(r)


def make_ds(m, rows, a):
    if a.bev:
        return BEVBatches(m, rows, a.bev, getattr(a, "bev_ss", 1))  # older checkpoints predate bev_ss
    return FlowBatches(m, rows, a.strides, a.gray)


def loader(ds, bs, train, workers=8):
    sampler = RandomSampler(range(len(ds))) if train else SequentialSampler(range(len(ds)))
    return DataLoader(ds, sampler=BatchSampler(sampler, bs, drop_last=train), batch_size=None,
                      num_workers=workers, pin_memory=True, persistent_workers=train)


# Horizontal offset (224-grid px) that moves each training placement's vanishing point onto placement B's.
# From the stride-8 FOE medians of TRAINING segments only (log 002): A 557, C 566, B 607 full-res px.
FOE_ALIGN = {"A": round((607 - 557) * 224 / 1164), "C": round((607 - 566) * 224 / 1164), "B": 0}


def still(x, y, aux, p, noise=0.02):
    """Zero-motion samples: with probability p a BEV stack becomes its centre frame repeated, plus independent
    per-frame noise of ~1 gray level (0.02 after normalisation), with target speed 0. Real stopped frames differ
    only by sensor noise; without this the network guesses a speed from the appearance of unseen scenes (log 009)."""
    s = torch.rand(x.shape[0], device=x.device) < p
    if s.any():
        c = x[s, x.shape[1] // 2:x.shape[1] // 2 + 1]
        x[s] = c + noise * torch.randn(c.shape[0], x.shape[1], *c.shape[2:], device=x.device)
        y, aux = torch.where(s, 0.0, y), torch.where(s[:, None], 0.0, aux)
    return x, y, aux


def occlude(x, p, static_p=0.3):
    """Paste synthetic vehicles into BEV stacks (B, frames, H, W). A vehicle of width w whose ground contact is at
    (X0, Zc) hides, and its warped body covers, the wedge of road behind it: Z > Zc, |X/Z - X0/Zc| < w/(2 Zc).
    The wedge content comes from another sample of the batch (moves at that sample's speed) or is frozen at that
    sample's centre frame (moves with the ego car). The target is unchanged: speed must come from the visible road."""
    B, C, H, W = x.shape
    Z = torch.tensor(ZS, dtype=torch.float32, device=x.device)[:, None]
    X = torch.tensor(XS, dtype=torch.float32, device=x.device)[None]
    src = x.clone()
    for b in np.flatnonzero(np.random.rand(B) < p):
        for _ in range(np.random.randint(1, 3)):
            zc, x0, w = np.random.uniform(8, 24), np.random.uniform(-6, 6), np.random.uniform(1.6, 2.6)
            mask = (Z > zc) & ((X / Z - x0 / zc).abs() < w / (2 * zc))
            d = src[np.random.randint(B)]
            if np.random.rand() < static_p:
                d = d[C // 2].expand_as(d)
            x[b] = torch.where(mask, d, x[b])
    return x


def augment(x, aux, n_flow, flip=True, shift=(8, 4), base_dx=None, occ=0.0):
    """GPU batch augmentation. Flip mirrors the image and negates every u channel and the yaw target.
    Shift translates by up to (dx, dy) px at the 224x120 scale with replicate padding (simulates re-mounts).
    base_dx (per-sample int tensor) adds a fixed rightward shift first (vanishing-point alignment).
    occ: probability per sample of pasting synthetic vehicles (BEV input only)."""
    B = x.shape[0]
    if flip:
        f = torch.rand(B, device=x.device) < 0.5
        x = torch.where(f[:, None, None, None], x.flip(-1), x)
        sign = torch.ones(x.shape[1], device=x.device)
        sign[0:n_flow:2] = -1
        x = torch.where(f[:, None, None, None], x * sign[None, :, None, None], x)
        aux = aux.clone()
        aux[f, 1] = -aux[f, 1]
    if shift or base_dx is not None:
        jx, jy = shift or (0, 0)
        b0 = base_dx.tolist() if base_dx is not None else [0] * B
        px = jx + max(b0)
        H, W = x.shape[-2:]
        xp = F.pad(x, (px, px, jy, jy), mode="replicate")
        # crop column offset px - base + jitter moves the content right by base - jitter
        ox = [px - b0[b] + j for b, j in enumerate(torch.randint(-jx, jx + 1, (B,)).tolist())]
        oy = torch.randint(0, 2 * jy + 1, (B,)).tolist()
        x = torch.stack([xp[b, :, oy[b]:oy[b] + H, ox[b]:ox[b] + W] for b in range(B)])
    if occ:
        assert n_flow == 0, "occlusion is defined for BEV stacks only"
        x = occlude(x, occ)
    return x, aux
