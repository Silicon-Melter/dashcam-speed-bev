"""Merge the 6 fold runs of one config: OOF predictions on all 60 training segments + fold-mean on Validation.

python -m speed.cv NAME  ->  runs/preds/NAME_cv.csv and a report
"""
import sys

import pandas as pd

from speed.manifest import DRIVE_GROUP
from speed.metrics import fmt, report
from speed.train import RUNS

if __name__ == "__main__":
    name = sys.argv[1]
    folds = [pd.read_csv(f"{RUNS}/preds/{name}_f{f}.csv") for f in range(6)]
    allp = pd.concat(folds)
    cols = ["pred", "pred_flip", "pred_tta"]
    oof = allp[allp.split == "Training"]
    assert oof.row.is_unique and len(oof) == 72000, len(oof)
    val = allp[allp.split == "Validation"].groupby("row", as_index=False).agg({**{c: "first" for c in ["split", "seg", "frame", "placement", "v_ms"]}, **{c: "mean" for c in cols}})
    out = pd.concat([oof, val]).sort_values("row")
    out.to_csv(f"{RUNS}/preds/{name}_cv.csv", index=False)
    print(fmt(report(oof, "pred_tta", f"{name} OOF (60 training segments)")))
    g = oof.assign(group=oof.seg.map(DRIVE_GROUP), e2=(oof.pred_tta - oof.v_ms) ** 2)
    print("OOF RMSE by drive group:", g.groupby("group").e2.mean().pow(0.5).round(3).to_dict())
    print(fmt(report(val, "pred_tta", f"{name} VAL (mean of 6 fold models)")))
