"""The single test evaluation. Refuses to run without --approved and a matching pre-registration.

python -m speed.final_eval --approved --pred runs/preds/test/final.csv
Checks that the prediction file's sha256 appears in a PRE-REGISTRATION entry of docs/RESEARCH_LOG.md,
then (and only then) reads the Testing labels, scores pred_ms against car_speed_km_h / 3.6 over all
Testing frames, and writes runs/final/test_metrics.json plus the slide figures.
"""
import argparse
import hashlib
import json
import os
import sys

import numpy as np
import pandas as pd

from speed.manifest import ROOT, read_labels
from speed.metrics import report
from speed.plots import slide_figures


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--approved", action="store_true", help="the user approved this single evaluation")
    ap.add_argument("--pred", required=True)
    a = ap.parse_args()
    if not a.approved:
        sys.exit("refusing: --approved is required (the user must approve the single test evaluation)")
    digest = hashlib.sha256(open(a.pred, "rb").read()).hexdigest()
    log = open(os.path.join(ROOT, "docs", "RESEARCH_LOG.md")).read()
    entries = [e for e in log.split("\n## ") if "PRE-REGISTRATION" in e.split("\n")[0]]
    if not any(digest in e for e in entries):
        sys.exit(f"refusing: sha256 {digest} of {a.pred} is not in any PRE-REGISTRATION entry")
    os.environ["SPEED_APPROVED_FINAL_EVAL"] = "1"

    p = pd.read_csv(a.pred)
    lab = []
    for seg in sorted(p.seg.unique()):
        d = read_labels("Testing", seg, approved=True)
        lab.append(pd.DataFrame({"seg": seg, "frame": np.arange(len(d)), "filename_lab": d.filename, "v_ms": d.car_speed_km_h / 3.6}))
    lab = pd.concat(lab)
    df = p.merge(lab, on=["seg", "frame"], how="inner", validate="one_to_one")
    assert len(df) == len(p) == len(lab), (len(df), len(p), len(lab))
    assert (df.filename == df.filename_lab).all()
    df["split"] = "Testing"

    out = os.path.join(ROOT, "runs", "final")
    os.makedirs(out, exist_ok=True)
    r = report(df, "pred_ms", "TEST")
    res = {"sha256": digest, "n_frames": len(df), "rmse_ms": r["rmse"], "rmse_kmh": r["rmse_kmh"], "bias_ms": r["bias"],
           "rmse_stopped_ms": r["rmse_stopped"], "rmse_moving_ms": r["rmse_moving"], "by_bin": r["by_bin"],
           "per_segment": {int(k[1]): {"rmse_ms": v.rmse, "bias_ms": v.bias} for k, v in r["seg"].iterrows()}}
    if "pred_raw_ms" in df:
        res["rmse_raw_ms"] = report(df, "pred_raw_ms")["rmse"]
    json.dump(res, open(os.path.join(out, "test_metrics.json"), "w"), indent=2)
    df.to_csv(os.path.join(out, "test_scored.csv"), index=False)
    slide_figures(df, "pred_ms", os.path.join(out, "test"), "Test set")
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
