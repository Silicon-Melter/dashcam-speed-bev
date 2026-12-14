# Ego-vehicle speed from a dashcam: bird's-eye-view road stack → ConvNeXt

Predict how fast the car is driving, frame by frame, from its front camera alone.

**Result: test RMSE 0.316 m/s (1.14 km/h) over all 9,600 held-out test frames.** The test labels were read once, for a single evaluation whose prediction file was registered (by sha256) before the labels were opened. The estimate made beforehand was ≈ 0.30 m/s, with a plausible range of 0.25–0.45.

![Predicted vs real speed over all 9,600 test frames](assets/test_full.png)

| | RMSE (m/s) | RMSE (km/h) |
|---|---|---|
| Predicting the training mean speed | 11.5 | 41.4 |
| Ridge regression on optical-flow statistics (baseline) | 4.66 | 16.8 |
| Best published comma2k19 ego-speed result we found (different split) | 3.12 | 11.2 |
| **This model, test set, final** | **0.316** | **1.14** |

---

## Contents
1. [Task and data](#1-task-and-data)
2. [Why this is hard, and the key idea](#2-why-this-is-hard-and-the-key-idea)
3. [Pipeline and architecture](#3-pipeline-and-architecture)
4. [Research journey](#4-research-journey)
5. [Evaluation protocol](#5-evaluation-protocol)
6. [Test results](#6-test-results)
7. [Error analysis and limitations](#7-error-analysis-and-limitations)
8. [Reproduce](#8-reproduce)
9. [Repository layout](#9-repository-layout)
10. [References](#10-references)

---

## 1. Task and data

This was the final assignment of a university deep-learning course. The task is to predict the ego vehicle's speed from front-camera images, scored by the overall RMSE over every test frame.

The data is a 76-segment subset of [comma2k19](https://github.com/commaai/comma2k19) (MIT license) prepared for the course:

| Split | Segments | Frames | Notes |
|---|---|---|---|
| Training | 60 (ids 3–72) | 72,000 | ≈ 11 drives; 3 camera mounts |
| Validation | 8 (ids 371–385) | 9,600 | 6 highway, 2 urban stop-and-go |
| Testing | 8 (ids 398–414) | 9,600 | labels locked until the final evaluation |

- **Frames:** 1164 × 874 RGB JPEGs at 20 fps, 60 s and 1,200 frames per segment, all from one Honda Civic.
- **Label:** the 5th column of `labels.csv`, `car_speed_km_h`, the mean of the four wheel speeds. It agrees with the GPS/pose-derived speed to within 0.8 % in every segment.
- **Units:** the model works in m/s, and results are reported in both units.

**The main domain shift is the camera mount.** Template-matching the dashboard shows the camera was re-mounted three times. Only 3 of the 60 training segments share the mount used for all of validation and test.

## 2. Why this is hard, and the key idea

**Intuition.** A single image holds no speed at all: a parked car and one at 30 m/s can produce the same frame. Speed only appears in how the scene moves between frames. Image motion alone is also ambiguous. Optical-flow magnitude is roughly

$$\lVert \text{flow} \rVert \propto \frac{v}{Z},$$

so a fast car passing distant trees looks like a slow car passing a near wall. A network fed raw flow therefore has to guess depth from appearance, and that guess fails on unseen roads. Our first flow-based model was off by ±3 m/s per segment for exactly this reason.

**The fix is to use the one surface whose depth is known: the road.** With a fixed camera at height $h$ and focal length $f$, the road point $(X, Z)$ ($X$ lateral, $Z$ ahead, in metres) appears at

$$u = c_x + f\frac{X}{Z}, \qquad v = y_h + f\frac{h}{Z},$$

where $(c_x, y_h)$ is the vanishing point. Each frame is resampled onto a metric ground grid: a **bird's-eye view (BEV)**, 6.5–26 m ahead × ±6 m, with 196 × 240 cells of 0.1 m × 0.05 m.

- In this view every road mark moves by exactly $v \cdot \Delta t$ metres per frame, wherever it is. Measuring speed becomes measuring a displacement in metres.
- The parameters are f = 910 px (comma2k19 intrinsics) and h = 1.22 m.
- The vanishing point is estimated per segment from RAFT optical flow (least-squares focus of expansion, using images only). The same procedure runs on test images, and it also absorbs the camera re-mounts.

![Camera frame → BEV road warp → 9-frame stack](assets/bev_input.png)

The CNN then sees 9 BEV frames at offsets −8, −4, −2, −1, 0, +1, +2, +4, +8 (±0.4 s) as 9 input channels. Short offsets resolve fast motion, and long offsets give precision at low speed.

## 3. Pipeline and architecture

```mermaid
flowchart LR
    A[Camera frames<br/>1164×874 @ 20 fps] --> B[RAFT optical flow<br/>stride 8, frozen]
    B --> C[Vanishing point per segment<br/>least-squares FOE]
    A --> D[BEV road warp<br/>196×240, 5×5 anti-aliased]
    C --> D
    D --> E[9-frame stack<br/>offsets −8…+8]
    E --> F[ConvNeXt-Tiny ×5 seeds<br/>+ horizontal-flip TTA]
    F --> G[Mean of members]
    G --> H[Per-segment Savitzky–Golay<br/>window 241, order 2]
    H --> I[Speed per frame, m/s]
```

![Architecture with tensor shapes](assets/architecture.png)

| Layer | Output tensor (C × H × W) | Notes |
|---|---|---|
| Input: 9 BEV frames | 9 × 196 × 240 | grayscale, 26 m × 12 m of road |
| Stem: conv 4×4 stride 4 + LayerNorm | 96 × 49 × 60 | TSN init: the mean RGB filter replicated over 9 channels |
| Stage 1: 3 ConvNeXt blocks | 96 × 49 × 60 | 7×7 depthwise conv, LN, MLP ×4, GELU |
| Downsample + stage 2: 3 blocks | 192 × 24 × 30 | |
| Downsample + stage 3: 9 blocks | 384 × 12 × 15 | |
| Downsample + stage 4: 3 blocks | 768 × 6 × 7 | |
| Global average pool + LN | 768 | |
| Linear | 1 | predicts speed / 10 (m/s) |

The model has 27.8 M parameters. The backbone is `convnext_tiny.in12k_ft_in1k` from timm, ImageNet-pretrained. The backbone runs in bf16; the head runs in fp32, because a bf16 output layer quantises speed into ≈ 0.16 m/s steps.

**Training recipe** (frozen in log entry 017):

| Item | Setting |
|---|---|
| Loss | MSE on speed / 10 |
| Optimiser | AdamW, lr 3e-4, weight decay 0.05, cosine with 1 warm-up epoch, 8 epochs, batch 64 |
| Weights used | last-epoch EMA (decay 0.999); never the best validation epoch |
| Augmentation | horizontal flip; random shift ±8 / ±4 px |
| Synthetic vehicles (p = 0.5) | 1–2 vehicle-shaped wedges pasted into the BEV stack. Each moves with another sample or is frozen with the ego car; the target is unchanged. |
| Zero-motion samples (p = 0.05) | the centre frame repeated 9× plus ~1 grey level of noise, target 0 |
| Final ensemble | 5 seeds, each trained on all 68 labelled segments (train + val), ≈ 28 min per member on one RTX 3070 (8 GB) |
| Post-processing | flip TTA → mean of members → per-segment Savitzky–Golay (241 frames = 12 s, order 2) → clip ≥ 0 |

## 4. Research journey

Every decision was made on **out-of-fold (OOF)** predictions from 6 drive-grouped folds over the 60 training segments. Validation served as a second check on the test camera mount. A change was adopted only if it beat the current reference by more than one paired-bootstrap standard error.

![RMSE of each adopted change](assets/journey.png)

| Step | Change | OOF raw (m/s) | Val raw (m/s) | Verdict |
|---|---|---|---|---|
| D | Ridge on optical-flow statistics | — | 4.66 | Flow carries the signal, but linear statistics can't separate speed from depth |
| A | RAFT flow (strides 4, 8) + grey frame → ConvNeXt-Tiny | — | 2.46–2.76 | **Dropped.** Per-segment bias ±3 m/s: RAFT recovers no motion on textureless asphalt, so the metric cue is missing |
| e005 | **BEV road stack, 5 frames** | — | **0.714** | **Breakthrough:** 3.4× lower than flow |
| e007 → e011 | Wider stack, 5 → 9 frames | 3.02 → 2.36 | 0.80 → 0.54 | Adopted. CV shows that vehicles covering the BEV are the main failure |
| e012 | Attention pooling instead of average | 2.94 | 0.58 | Worse; not adopted |
| e013 | + synthetic vehicles pasted into the BEV | 1.60 | 0.53 | Adopted; 51 of 60 segments better |
| e015 | Zero-motion samples alone (on e011) | 1.60 | 0.50 | Fixes stop-and-go: OOF on stopped frames 5.4 → 0.17 m/s. Unseen still scenes had been getting a "speed" from their appearance |
| e016 | Synthetic vehicles + zero-motion samples | **1.21** | 0.53 | Adopted; the two fix disjoint failures (traffic vs stops) |
| — | Horizon diagnostic | — | — | Negative: the per-segment vanishing point is accurate enough |
| e018 | Anti-aliased BEV (5×5 sub-sampling) | 1.165 | 0.52 | Adopted (marginal) |
| e020 | 8 epochs instead of 4 | **1.025** | **0.466** | Adopted (4 SE on OOF); recipe frozen |
| e021 | 12 epochs | 1.040 | 0.448 | No gain on OOF; not adopted |
| — | + SG-241 smoothing | 0.810 | 0.337 | Window chosen by a 1-SE rule on OOF and validation together |
| **final** | 5 seeds on train + val, scored once on test | — | — | **0.316 test** |

The full record has 24 dated entries, each with its numbers, failures and decision rules. It is in [`docs/RESEARCH_LOG.md`](docs/RESEARCH_LOG.md). The literature sweep that shaped the first design is in [`docs/research/`](docs/research/).

## 5. Evaluation protocol

With 8 validation segments, tuning on validation over and over quietly overfits it. The protocol was built to make the test number trustworthy:

- **Drive-grouped CV.** The 60 training segments come from ≈ 11 drives (clustered by boot-clock timestamps), merged into 6 leave-one-group-out folds. Random-frame splits leak badly, since neighbouring frames are near-duplicates.
- **Fixed schedule, last-epoch weights.** The best validation epoch is never picked.
- **Paired bootstrap over segments** (`scripts/compare.py`) for every comparison, with the adoption rule stated before each run.
- **Test labels locked in code.** Importing `speed` installs a Python audit hook (`sys.addaudithook`) that raises `PermissionError` on any `open()` of `Testing/*/labels.csv`, unless `SPEED_APPROVED_FINAL_EVAL=1`. Only `speed.final_eval` sets that variable.
- **Pre-registration.** Before the labels were read, log entry 018 recorded:
  - the sha256 of the prediction file;
  - the checkpoints;
  - the metric;
  - the expected result.

  `final_eval` refuses to score a file whose hash is not in such an entry.
- **One test evaluation.** Validation was evaluated 18 times during development; the test set once.

| | Pre-registered expectation | Actual |
|---|---|---|
| Test RMSE after smoothing | ≈ 0.30 m/s (range 0.25–0.45) | **0.316 m/s** |
| Test RMSE before smoothing | ≈ 0.45 m/s | 0.458 m/s |

## 6. Test results

All 9,600 test frames, final predictions, m/s (km/h in brackets):

| Metric | Value |
|---|---|
| **RMSE** | **0.316 (1.14)** |
| RMSE before smoothing | 0.458 (1.65) |
| Mean bias | −0.008 |
| RMSE on stopped frames / moving frames | 0.195 / 0.322 |

**By true speed:**

| Speed bin (m/s) | 0 | 0–5 | 5–15 | 15–25 | 25+ |
|---|---|---|---|---|---|
| RMSE (m/s) | 0.195 | 0.301 | 0.473 | 0.391 | 0.278 |

**Per segment:**

| Segment | 398 (urban) | 400 | 408 | 409 | 410 | 411 | 413 | 414 (urban) |
|---|---|---|---|---|---|---|---|---|
| RMSE (m/s) | 0.41 | 0.32 | 0.43 | 0.21 | 0.14 | 0.18 | 0.41 | 0.28 |
| Bias (m/s) | −0.20 | +0.11 | −0.32 | −0.11 | +0.04 | +0.01 | +0.36 | +0.05 |

![Per-segment predicted vs true speed](assets/test_segments.png)

![Per-frame absolute error over all test frames](assets/test_error.png)

<p align="center"><img src="assets/test_scatter.png" width="380" alt="Predicted vs true speed scatter"></p>

The metrics file is [`results/test_metrics.json`](results/test_metrics.json).

## 7. Error analysis and limitations

- **The remaining error is mostly per-segment offset, not noise.** The two worst segments, 408 and 413, are highway drives with a nearly constant bias (−0.32 and +0.36 m/s). The overall bias is ≈ 0, so the offsets are per segment, not one global scale error. No augmentation removed them. A plausible cause, not verified here, is a small error in the per-segment horizon or in camera pitch relative to the road: either one rescales the BEV.
- **Stops are handled.** Stopped frames score 0.195 m/s, thanks to the zero-motion samples. The hardest band is 5–15 m/s (0.473), where urban traffic fills the BEV.
- **Assumptions:**
  - one car and one camera, with known focal length and mounting height (comma2k19 is a single Honda Civic);
  - a locally flat road.

  On another vehicle, the camera height and intrinsics have to be set; an error there is a global scale.
- **Offline smoothing.** The Savitzky–Golay window is centred (±6 s), so the final numbers use future frames. A real-time system would need a causal filter. The raw per-frame RMSE (0.458 m/s) is the fairer number for online use.
- **Small test set.** 8 segments from one recording session; the per-segment spread above (0.14–0.43) shows how much any single number can move.

## 8. Reproduce

**Environment** (Python 3.11; developed on 2 × RTX 3070, 8 GB each):

```bash
pip install -r requirements.txt     # torch 2.8 + CUDA, torchvision 0.23, timm, opencv, numpy, pandas, scipy, matplotlib
```

**Data.** Put the frames under `data/raw/` (git-ignored):

```
data/raw/{Training,Validation,Testing}/Comma_2k19_<seg>/image<seg>_00000001.jpg … image<seg>_00001200.jpg
                                                         labels.csv   # 5th column: car_speed_km_h
```

**Option 1: the notebook.** [`speed_prediction.ipynb`](speed_prediction.ipynb) runs the whole pipeline in one place:

1. manifest;
2. vanishing points;
3. BEV cache;
4. validation run;
5. 5-seed final ensemble;
6. the test evaluation.

Set `DATA` and *Run All*. A full run is ≈ 3 GPU-hours on one RTX 3070, and building the BEV cache is CPU-bound. `scripts/package_bev.py` can pack a finished cache so later runs download it (`BEV_URL`). The stored outputs in the notebook come from a run that reused the research checkpoints (set `SPEED_RESEARCH_DIR` to do the same). A fresh run trains new members, so expect a number close to 0.316, not identical.

**Option 2: the research scripts** (everything in `docs/RESEARCH_LOG.md` was produced this way):

```bash
export PYTHONPATH=src
mkdir -p runs/logs runs/post runs/preds/test
echo '{"kind": "sg", "param": 241, "tau": 0.0}' > runs/post/post.json   # the frozen post-processing
python -m speed.manifest                  # frame table, placements, drive groups
python -m speed.cache_frames              # decode JPEGs once
python -m speed.flow --stride 8           # RAFT flow (for the vanishing points)
python -m speed.bev --ss 5                # anti-aliased BEV cache
scripts/cv.sh e020 0 --bev=-8,-4,-2,-1,0,1,2,4,8 --epochs 8 --occ 0.5 --still 0.05 --bev_ss 5   # 6-fold CV on GPU 0
python -m speed.train --name final_s0 --fold -1 --add_val all --test 1 --bev=-8,-4,-2,-1,0,1,2,4,8 \
       --epochs 8 --occ 0.5 --still 0.05 --bev_ss 5 --seed 0                                    # one final member (seeds 0-4)
python -m speed.predict --members runs/ckpt/final_s{0..4}.pt --split Testing --post runs/post/post.json --out runs/preds/test/final.csv
python -m speed.final_eval --approved --pred runs/preds/test/final.csv   # only after a PRE-REGISTRATION entry
```

Trained checkpoints and caches are not included in this repository.

## 9. Repository layout

```
speed_prediction.ipynb     end-to-end notebook (with stored outputs and figures)
src/speed/
  manifest.py              frame table; the only reader of labels.csv
  cache_frames.py          JPEG → uint8 memmap
  flow.py, foe.py          RAFT optical flow; focus of expansion (vanishing point)
  bev.py                   bird's-eye-view road warp (per-segment vanishing point, anti-aliased)
  data.py                  datasets, augmentation, synthetic vehicles, zero-motion samples
  model.py                 timm backbone with TSN stem; optional attention head
  train.py, cv.py          one training run; merge of the 6 CV folds
  post.py, predict.py      smoothing sweep; images-only ensemble inference
  final_eval.py            the single locked test evaluation
  geom_baseline.py         ridge baseline on flow statistics
  metrics.py, plots.py     RMSE reports and result figures
scripts/                   cv.sh (6-fold CV), compare.py (paired bootstrap), diagnostics, slides, BEV packaging
docs/RESEARCH_LOG.md       the dated research log (24 entries)
docs/research/             literature notes and the research report behind the first design
docs/slides.pptx           3-slide summary
results/test_metrics.json  the test metrics
assets/                    figures used in this README
```

## 10. References

- H. Schafer, E. Santana, A. Haden, R. Biasini. *A Commute in Data: The comma2k19 Dataset*, 2018. [github.com/commaai/comma2k19](https://github.com/commaai/comma2k19)
- Z. Teed, J. Deng. *RAFT: Recurrent All-Pairs Field Transforms for Optical Flow*, ECCV 2020.
- Z. Liu et al. *A ConvNet for the 2020s* (ConvNeXt), CVPR 2022.
- L. Wang et al. *Temporal Segment Networks* (cross-modality initialisation), ECCV 2016.
- A. Savitzky, M. Golay. *Smoothing and Differentiation of Data by Simplified Least Squares Procedures*, Analytical Chemistry, 1964.

## License

MIT, see [LICENSE](LICENSE). The comma2k19 data is distributed separately under its own license.
