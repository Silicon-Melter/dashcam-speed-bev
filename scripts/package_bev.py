"""Pack a finished BEV cache for download by speed_prediction.ipynb (BEV_URL), optionally uploading it to Hugging Face.

python scripts/package_bev.py [--cache PATH] [--out PATH] [--hf_repo USER/NAME [--private]]
--cache defaults to runs/nb/cache/bev_240x196_ss5.u8 (written by the notebook), else cache/bev_240x196_ss5.u8 (the
research pipeline, same frame order: splits Training, Validation, Testing; segments ascending; frames 1..1200).
Writes <out> (gzip) and prints the BEV_URL / BEV_SHA256 lines to paste into the notebook's first code cell.
--hf_repo uploads <out> to that Hugging Face dataset repo (created if missing; needs `huggingface-cli login`).
"""
import argparse
import gzip
import hashlib
import os
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
NAME = "bev_240x196_ss5.u8"
FRAME_BYTES = 196 * 240
N_EXPECTED = 76 * 1200  # 60 Training + 8 Validation + 8 Testing segments


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache")
    ap.add_argument("--out", default=os.path.join(ROOT, "runs", "nb", NAME + ".gz"))
    ap.add_argument("--hf_repo", help="Hugging Face dataset repo, e.g. myname/dl5-bev-cache")
    ap.add_argument("--private", action="store_true")
    a = ap.parse_args()
    cache = a.cache or next((p for p in (os.path.join(ROOT, "runs", "nb", "cache", NAME), os.path.join(ROOT, "cache", NAME))
                             if os.path.exists(p)), None)
    if not cache:
        raise SystemExit(f"no {NAME} found in runs/nb/cache/ or cache/; pass --cache")
    size = os.path.getsize(cache)
    assert size % FRAME_BYTES == 0, f"{cache}: {size} bytes is not a whole number of 196 x 240 frames"
    n = size // FRAME_BYTES
    if n != N_EXPECTED:
        print(f"warning: {n} frames, expected {N_EXPECTED}")
    if a.cache is None and not cache.startswith(os.path.join(ROOT, "runs", "nb")) and not os.path.exists(os.path.join(ROOT, "cache", "manifest.csv")):
        print("warning: cache/manifest.csv missing; cannot confirm the research cache's frame order")

    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    h, t0 = hashlib.sha256(), time.time()
    with open(cache, "rb") as f, gzip.open(a.out + ".part", "wb", compresslevel=6) as g:
        while chunk := f.read(64 << 20):
            h.update(chunk)
            g.write(chunk)
    os.replace(a.out + ".part", a.out)
    digest = h.hexdigest()
    open(a.out + ".sha256", "w").write(f"{digest}  {NAME}\n")
    print(f"{cache}: {n} frames, {size / 1e9:.2f} GB -> {a.out}: {os.path.getsize(a.out) / 1e9:.2f} GB "
          f"in {(time.time() - t0) / 60:.1f} min")

    url = None
    if a.hf_repo:
        from huggingface_hub import HfApi
        api = HfApi()
        api.create_repo(a.hf_repo, repo_type="dataset", private=a.private, exist_ok=True)
        api.upload_file(path_or_fileobj=a.out, path_in_repo=NAME + ".gz", repo_id=a.hf_repo, repo_type="dataset")
        url = f"hf://{a.hf_repo}"
        print(f"uploaded to https://huggingface.co/datasets/{a.hf_repo}")
    print("\nPaste into the first code cell of speed_prediction.ipynb:")
    print(f'BEV_URL = "{url or "<link to " + os.path.basename(a.out) + ">"}"')
    print(f'BEV_SHA256 = "{digest}"')


if __name__ == "__main__":
    main()
