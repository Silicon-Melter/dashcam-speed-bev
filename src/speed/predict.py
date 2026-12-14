"""Images-only inference: ensemble of checkpoints + flip TTA + per-segment post-processing.

python -m speed.predict --members runs/ckpt/a.pt runs/ckpt/b.pt --split Testing --post runs/post/post.json --out runs/preds/test/final.csv
"""
import argparse
import hashlib
import json
import os
import types

import numpy as np
import pandas as pd
import torch

from speed.manifest import load_manifest
from speed.model import build_model
from speed.post import apply
from speed.train import predict


def load_member(path, dev):
    ck = torch.load(path, map_location="cpu")
    a = types.SimpleNamespace(**ck["args"])
    model = build_model(a.backbone, a.in_chans, 3, pool=getattr(a, "pool", "avg"))
    model.load_state_dict(ck["state"])
    return model.to(dev).to(memory_format=torch.channels_last), a


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--members", nargs="+", required=True)
    ap.add_argument("--split", default="Testing")
    ap.add_argument("--post", required=True, help="json with kind, param, tau")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    post = json.load(open(a.post))
    m = load_manifest()
    rows = m[m.split == a.split].row.to_numpy()
    df = m.loc[rows, ["row", "split", "seg", "frame", "path", "placement"]].reset_index(drop=True)
    for i, path in enumerate(a.members):
        model, margs = load_member(path, "cuda")
        p = predict(model, m, rows, margs, "cuda").set_index("row").loc[df.row]
        df[f"m{i}"] = p.pred_tta.to_numpy()
    df["pred_raw_ms"] = df[[f"m{i}" for i in range(len(a.members))]].mean(1)
    df["pred_ms"] = apply(df, "pred_raw_ms", post["kind"], post["param"], post["tau"])
    df["pred_kmh"] = df.pred_ms * 3.6
    df["filename"] = df.path.map(os.path.basename)
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    df.drop(columns=["path"]).to_csv(a.out, index=False)
    print(f"{len(df)} frames -> {a.out}\nsha256 {hashlib.sha256(open(a.out, 'rb').read()).hexdigest()}")


if __name__ == "__main__":
    main()
