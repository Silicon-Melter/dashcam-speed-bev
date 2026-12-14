"""Ego-speed from front-camera frames.

Importing this package installs a process-wide audit hook that refuses to open any
Testing annotation file unless SPEED_APPROVED_FINAL_EVAL=1 is set (only final_eval.py
sets it, and only with --approved after the pre-registration entry is committed).
"""
import os
import sys


def _is_test_labels(path) -> bool:
    if isinstance(path, int):
        return False
    try:
        p = os.fsdecode(os.fspath(path))
    except TypeError:
        return False
    if os.path.basename(p) != "labels.csv":
        return False
    for q in (p, os.path.realpath(p)):
        if "Testing" in q.replace("\\", "/").split("/"):
            return True
    return False


def _guard(event, args):
    if event == "open" and args and _is_test_labels(args[0]):
        if os.environ.get("SPEED_APPROVED_FINAL_EVAL") != "1":
            raise PermissionError(f"Testing labels are locked until the approved final evaluation: {args[0]}")


sys.addaudithook(_guard)
