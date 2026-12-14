# Research log

Append-only. One timestamped entry per decision or experiment, failures included.

_Lightly edited for publication: local paths and references to the private repository and to other jobs on the shared machine were made neutral. Numbers and conclusions are unchanged. The scripts that only packaged the course submission (`build_deliverables.sh`, `export_docs.py`, entries 021-022) are not included in this repository._

## 001 | 2026-10-18 17:45 +07 | Data inspection, research sweep, candidate approaches, choice

**Why.** Before modelling, establish what the data really is (units, frame rate, splits, domain
shift) and what prior work says is achievable, then pick an approach with a cost and a kill
criterion.

**What.** Read-only inspection of `data/raw` (Training and Validation labels; Testing *images*
only, Testing labels never opened). Six-angle web research sweep (prior art, ego-motion literature,
implementation, temporal post-processing, methodology pitfalls, comma2k19 facts), a critic pass
with two gap follow-ups, and a synthesis. Notes: `docs/research/research_notes/Ego speed from
dashcam video/*.md`; report: `docs/research/reports/Ego speed from dashcam video.md`.

**Data facts (verified).**
- Layout: `Comma_2k19_N/` with `image{N}_{00000001..00001200}.jpg` (1164×874 RGB), `labels.csv`
  (1200 rows), `video/video{N}.hevc` (same 1200 frames). Training 60 segments (ids 3–72, 72,000
  frames), Validation 8 (371–385, 9,600), Testing 8 (398–414, 9,600).
- 24 CSV columns. The 5th, `car_speed_km_h`, is the target and is in **km/h**. It equals the mean of
  the four wheel speeds exactly (max difference 0). The 0.5 m/s goal is therefore 1.8 km/h. I train
  in m/s and report both units.
- Frame rate: timestamp step 0.050 s (0.0487–0.0513; one 0.10 s gap in val 377) → 20 fps, 60 s
  per segment. Speed from ECEF position differences / label = 0.9918 ± 0.001 in every segment
  (residual 0.02–0.08 m/s), so labels are clean and frames are truly consecutive.
- That ratio matches comma2k19's Honda Civic (0.989–0.994), not its RAV4 (1.009–1.012): **all
  segments are the same car**.
- Speed distribution (m/s):

  | split | mean | std | max | frames exactly 0 | frames < 5 m/s |
  |---|---|---|---|---|---|
  | Training | 22.2 | 9.9 | 42.1 | 6.8 % | — |
  | Validation | 21.3 | 11.5 | 30.9 | 15.8 % (1,519) | 19.6 % |

  Validation = 6 highway segments (within-segment std 0.5–4 m/s) + 2 urban stop-and-go segments
  (371: 71 % stopped, 385: 56 %). Only 12 of 60 training segments contain stops.
- Smoothness: per-frame |Δv| median 0.016 m/s (p99 0.12); per-second median 0.19 (p99 2.2).
  Stops are exactly 0.0; the wheel-speed dead zone is ≈ 0.3 m/s (first non-zero value after a stop:
  median 0.29, max 0.57).
- Drives: boot-clock timestamps cluster training into ≈ 11 drives; validation (270k–282k s) is a
  different session from all training (≤ 59k s); test ids adjoin validation → same session.
- **Camera placement (main domain shift).** Template-matching the dashboard vent on per-segment
  median images gives three mount epochs: A (vent x≈680) 46 training segments; C (vent ≈750, the
  dark sunny drive 15–27) 11; **B (vent ≈788) only training 30, 40, 64 — but all 8 validation and
  all 8 test segments.** About 5 % of training frames share the test placement. Same car, so the
  camera height is unchanged; the shift is a horizon/yaw shift of tens of pixels.
- All daytime (mean luminance 37–116 / 255). The hood/dash occupies the bottom ≈ 22 % of the frame.
- Motion signal: at 13.7 m/s full-res RAFT measures ≈ 2.5 px/frame on roadside structure and ≈ 0 on
  the textureless near road → multi-frame baselines and roadside structure carry the signal.

**Reference numbers.**

| predictor | val RMSE (m/s) | val RMSE (km/h) |
|---|---|---|
| training mean | 11.5 | 41.4 |
| each val segment's own true mean (oracle) | 2.47 | 8.9 |
| goal | 0.5 | 1.8 |

**Research findings that shape the plan.**
- Honest held-out ego-speed results are 0.6–3.3 m/s. The only published comma2k19 result is
  3.12 m/s (Farneback flow + grayscale, held-out chunks). Random-frame splits leak badly; split by
  whole segment and drive.
- Optical flow beats raw RGB in every same-camera comparison found. A trailing pair (t−k, t)
  labelled v(t) has a lag bias a·k·dt/2 (0.3 m/s at k = 4, a = 3 m/s²), so use **centred** pairs
  (t−k/2, t+k/2); future frames are allowed offline.
- Smoothing removes only the white part of the error; bias needs model-level fixes. Stopped ego
  with crossing traffic is a documented failure mode.

**Candidates.**

| | approach | expected val RMSE (m/s, raw → post-processed; uncertain) | cost | continue / abandon |
|---|---|---|---|---|
| D | flow-magnitude regression (ridge on per-band flow statistics) | 1.5–3 → 1.2–2.5 | CPU minutes | diagnostic only: must be far below 11.5 and flow sign/scale sane |
| **A** | **centred multi-stride RAFT flow (+ grayscale) → pretrained 2D CNN → per-segment smoothing** | 0.7–1.2 → 0.55–0.9 (ensemble 0.45–0.8) | flow ≈ 2 GPU-h once; run ≈ 20 min | continue if val ≤ 1.5 m/s and clearly better than D |
| B | RGB frame stack (t−2, t, t+2) → same CNN | 1.0–2.0 → 0.8–1.6 | run ≈ 25 min | keep as ensemble member only if within 1.5× of A |
| C | R(2+1)D-18 clips (Kinetics weights cached) | 0.7–1.5 → 0.6–1.2 | ≈ 1.5 GPU-h per run | only if A plateaus near target |

**Decision.** Go with A, with D as a day-1 pipeline check and B/C as later diversity members. A
strips scene appearance (the shortcut that sinks RGB models), uses a strong pretrained flow
estimator, and once the flow is precomputed each training run takes minutes, so many grouped-CV
ablations fit the 11 days.

**Protocol.** Decisions are made on out-of-fold predictions from 6 drive-grouped folds over the 60
training segments (fold G3 = placement-B segments 30/40/64), with Validation as confirmation and
as the placement-B probe. The checkpoint is always the last-epoch EMA of a fixed schedule; I never
pick the best validation epoch. A change is adopted only if it beats the previous best by more than
one segment-bootstrap standard error. Validation evaluations are counted in each entry.

**Test-label guard.** `speed/__init__.py` installs a `sys.addaudithook` that raises
`PermissionError` on any open of `Testing/*/labels.csv` (raw path or realpath) unless
`SPEED_APPROVED_FINAL_EVAL=1`; `manifest.read_labels` is the only code that names `labels.csv`.
Verified: `pd.read_csv`, `open(realpath)` and `read_labels('Testing', 398)` all raise; Validation
still reads; `grep labels.csv src/` → one line.

**Validation evaluations so far: 0.**

## 002 | 2026-10-18 18:40 +07 | Caches, flow decisions, label-lag audit, vanishing point, baseline D

**Why.** Build the inputs for approach A and check them before training anything: crop, flow
precision, label timing, and how large the placement shift really is. Baseline D (no deep network)
validates the pipeline end to end and gives a floor.

**What.**
- Frame cache: all 91,200 JPEGs → `cache/frames_448x336.u8` (uint8 RGB, 41 GB) in 31 s on 24
  processes; 20 random frames match a fresh decode exactly. Grayscale cache of the crop at 224×120.
- **Crop: frame rows 0–239 of 336 (full-res rows 0–624).** Median images per placement show the hood
  starting at about row 248–252 (A, C), so the planned 0–255 crop would have leaked a few hood rows.
- **RAFT weights: `C_T_SKHT_V2`** (Chairs → Things → Sintel+KITTI+HD1K+Things), cached locally. The
  KITTI-only finetune could not be downloaded: DNS resolution fails since about 17:30 (internet down).
- **Flow in fp32, not fp16.** fp16 vs fp32 on 200 stratified pairs (stride 4): mean EPE 0.046 px,
  median 0.007, but p99 0.73 and max 1.71 px, concentrated at > 28 m/s where flow is 25–45 px (≈ 3 %
  disagreement, above the 1.2 % speed precision the goal needs). bf16 was worse (mean 0.22, max
  4.96). fp32 is deterministic (repeat EPE 0.00000) and costs 44 instead of 63 pairs/s.
- Flow caches: centred pairs (t − k/2, t + k/2), window shifted inside the segment at the edges, 2×
  average-pooled to 224×120, float16, 9.8 GB per stride. Strides 4 and 8 took 35 min each (one per
  GPU, both idle); stride 2 is running.
- Sanity: stopped frames have median |flow| 0.03 (k = 4) / 0.04 px (k = 8); no NaN/inf in 2,000
  sampled rows; flow grows with speed but not proportionally (slow urban scenes have near buildings:
  frame-mean |flow| at k = 4 is 3.9 px at 1–5 m/s vs 4.4 px at 10–15 m/s), so depth context matters.
- Precision bug found and fixed before any run: under bf16 autocast the output layer emits bfloat16,
  which quantised predictions to ≈ 0.16 m/s steps. The head now runs in fp32.

**Label-lag audit.** For the 54 segments with speed variation, compare the label with a centred
pose speed from `frame_positions_ecef` (positions t ± 2) over lags of ±10 frames. Best lag: −1 frame
in 35 segments, 0 in 13, −2 in 4, ±1–2 in 2; residual RMSE at the best lag 0.02–0.10 m/s; pose/label
scale 0.9913. A 1-frame (50 ms) lag costs ≈ a·0.05 s ≈ 0.03 m/s RMS at typical accelerations.
**Conclusion:** negligible against 0.5 m/s; no correction.

**Vanishing point.** Focus of expansion from stride-8 flow (least squares on the radial constraint,
moving frames), median per segment, full-res px:

| split / placement | foe_x median (std) | foe_y median (std) |
|---|---|---|
| Training A (46 segs) | 557 (27) | 396 (7) |
| Training C (11) | 566 (30) | 395 (4) |
| Training B (3) | 607 (31) | 386 (3) |
| Validation B (8) | 604 (30) | 401 (10) |
| Testing B (8, images only) | 601 (16) | 388 (7) |

Placement B's vanishing point sits ≈ 47 px right of A's (≈ 9.5 px on the 224-wide flow grid). The
default shift augmentation (±8 px) barely spans it. **Next if the learned model shows a placement
bias:** shift training frames so that their vanishing point matches B's (offsets from training
segments only).

**Baseline D** (ridge on mean |flow|/k over a 6×4 grid of cells, strides 4 and 8, + square roots;
fit on all 60 training segments):

| | val RMSE m/s | km/h | stopped | moving |
|---|---|---|---|---|
| D raw | 4.66 ± 0.36 | 16.8 | 0.96 | 5.06 |
| D + SG 81 frames | 4.19 ± 0.39 | 15.1 | 0.81 | 4.56 |

Per segment it underestimates every highway segment (bias −0.9 to −4.1 m/s) and overestimates the
two stop-and-go segments (+1.7, +3.6). **Conclusion:** the flow carries the speed signal (11.5 →
4.7 m/s) and the pipeline is consistent, but linear flow statistics cannot separate speed from scene
depth; comparable to the published comma2k19 RGB models (4.4 m/s). This is the floor for A.

**Validation evaluations so far: 1** (D).

## 003 | 2026-10-18 19:00 +07 | Learned baseline A: flow (k = 4, 8) + grayscale → ConvNeXt-Tiny; diagnosis

**Why.** First end-to-end learned model, trained on all 60 training segments, scored on Validation.

**What.** `python -m speed.train --name e003_s48g_all --fold -1 --strides 4,8 --gray 1 --epochs 10`.
Input (5, 120, 224): centred-pair flow for strides 4 and 8 (each divided by 2k) + grayscale frame t.
Backbone `convnext_tiny.in12k_ft_in1k` (the only ImageNet backbone cached locally; no network),
stem TSN-initialised, head in fp32, MSE on v/10, AdamW 3e-4, cosine, batch 64, EMA 0.999, flip +
shift (±8 × ±4 px) augmentation. 18 min on one RTX 3070.

**Numbers.**

| epoch | 2 | 4 | 6 | 8 | 10 |
|---|---|---|---|---|---|
| train RMSE (augmented, m/s) | 1.22 | 0.95 | 0.53 | 0.48 | 0.45 |
| val RMSE (EMA, m/s, monitoring only) | 2.56 | 2.58 | 2.75 | 2.79 | 2.79 |

Final (last-epoch EMA): **val 2.79 m/s raw, 2.76 with flip TTA (9.9 km/h) ± 0.35 SE**; stopped frames
0.33, moving 3.00. Per segment (TTA):

| seg | 371 | 374 | 375 | 376 | 377 | 378 | 379 | 385 |
|---|---|---|---|---|---|---|---|---|
| RMSE | 0.54 | 3.73 | 3.85 | 3.05 | 3.52 | 1.90 | 2.12 | 1.36 |
| bias | +0.13 | +2.59 | +3.46 | −0.44 | −2.61 | +0.13 | +0.61 | +1.03 |

Error decomposition of the val MSE (7.59): **per-segment bias 45 %, slow drift (> 5 s) 36 %, fast
(< 5 s) 13 %.** Within highway segments the prediction barely tracks the truth (correlation 0.23–0.81).

**Diagnosis.**
1. The model generalises poorly across sessions: train 0.45 vs val 2.79 m/s, and val is best at
   epoch 2. Smoothing can remove at most the 13 % fast part; the bias must be fixed in the model.
2. The biases have both signs, so this is not a single scale error from the camera placement. It is
   depth ambiguity: flow is speed / depth, and roadside depth differs between scenes.
3. **RAFT does not recover the road plane.** On the centre road columns the measured vertical flow
   is 0–2 px where the ground-plane geometry (f = 910, h = 1.22 m, horizon from the FOE) predicts
   7–380 px. The asphalt is too textureless (and JPEG/HEVC-compressed) for the flow network. The only
   metric cue in the image, the road surface at a known camera height, is therefore missing from the
   input.
4. Classical check of that cue: warp full-res frames to a bird's-eye view (BEV, 6.5–26 m ahead,
   0.05 m grid) and phase-correlate consecutive BEVs. **Failed:** the correlation locks on static
   content (first: out-of-image borders; after restricting to ±3.5 m and removing the per-segment
   static mean: lane lines that are invariant along the road and smeared far-field texture). Only val
   374 gave a ratio near 1 (0.89). Not pursued as a classical estimator.

**Conclusion.** The flow representation discards the metric information. Next: (a) 4 epochs instead
of 10 (cheap check of the overfitting), (b) a CNN on a stack of BEV road frames (t − 2 … t + 2) so it
can learn the metric displacement of dashes and road texture directly (the warp also normalises the
camera placement, since it is anchored on each segment's own vanishing point), (c) stride 2.

**Validation evaluations so far: 2.**

## 004 | 2026-10-18 19:15 +07 | Fewer epochs, stride 2, and the BEV road stack (breakthrough)

**Why.** Entry 003 showed overfitting after epoch 2 and per-segment biases of ±3 m/s caused by
depth ambiguity, with the road plane (the only metric cue) missing from the flow.

**What.** Three single runs, each trained on all 60 training segments and scored on Validation.
- e004: as e003 but 4 epochs (one change).
- e006: as e004 with strides 2, 4, 8 (one change: + stride 2).
- e005: **new input.** A bird's-eye view (BEV) of the road (`speed/bev.py`): each full-res frame is
  warped onto a ground grid 6.5–26 m ahead (0.1 m rows) × ±6 m (0.05 m columns), 196 × 240, using
  f = 910 px, camera height 1.22 m and the segment's own vanishing point (median FOE from its stride-8
  flow over moving frames, chosen by flow magnitude, no labels; identical procedure for Testing).
  Input = 5 BEV frames at offsets −2, −1, 0, +1, +2 around t; same ConvNeXt-Tiny, TSN stem, flip and
  shift augmentation, 5 epochs. Ground texture and lane dashes move by v·dt metres per frame,
  uniformly, so the network can measure metric displacement instead of guessing depth.

**Numbers (val, flip TTA, m/s).**

| run | input | epochs | val RMSE | ± SE | stopped | moving |
|---|---|---|---|---|---|---|
| e003 | flow 4, 8 + gray | 10 | 2.76 | 0.35 | 0.32 | 3.00 |
| e004 | flow 4, 8 + gray | 4 | 2.46 | 0.31 | 1.21 | 2.63 |
| e006 | flow 2, 4, 8 + gray | 4 | 2.68 | 0.38 | 0.53 | 2.91 |
| **e005** | **BEV × 5 frames** | 5 | **0.714** (2.57 km/h) | **0.037** | 0.32 | 0.77 |

e005 per segment (RMSE / bias): 371 0.61/+0.51, 374 0.83/−0.01, 375 0.77/+0.33, 376 0.69/+0.30,
377 0.53/−0.23, 378 0.69/+0.40, 379 0.86/+0.66, 385 (stop-and-go) 0.71/+0.27. EMA monitoring:
epoch 2 0.84, epoch 4 0.68, epoch 5 0.72.

Post-processing on e005 (val, exploratory; to be tuned on OOF):

| smoother | none | SG 21 | SG 41 | SG 81 | SG 121 | Gauss σ 8 | Gauss σ 16 |
|---|---|---|---|---|---|---|---|
| val RMSE | 0.714 | 0.638 | 0.613 | 0.587 | 0.577 | 0.599 | 0.579 |

Stop threshold after SG 41: τ = 0.5 → 0.604, τ = 0.8 → 0.603 (from 0.613). Error decomposition of
the e005 val MSE (0.510): per-segment bias 30 %, slow drift 28 %, fast 39 % (lag-1 autocorrelation of
the fast part 0.69, lag-20 ≈ 0). A consistent **+0.24 m/s over-prediction in every speed band**
(stopped frames +0.22).

**Conclusions.**
- Fewer epochs help the flow model slightly (2.76 → 2.46, within 1 SE); stride 2 does not (2.68).
  The flow representation is abandoned as the main input.
- **The BEV road stack cuts val RMSE 3.4× (2.46 → 0.71 m/s)** and the per-segment biases from ±3 to
  ±0.7 m/s: the metric road-plane cue was the missing information. This becomes the main approach.
- Remaining error is about half bias/drift, half noise. Next: 6-fold OOF for this config (decisions
  and smoothing tuned on 60 segments, not 8), a 7-frame stack (−4 … +4), the source of the +0.24 m/s
  offset (camera height / horizon per placement), ensembles.

**Validation evaluations so far: 5.**

## 005 | 2026-10-19 00:10 +07 | Wider BEV stacks; first cross-validation exposes vehicle failures

**Why.** e005 (5 BEV frames) left half its error as noise and per-segment drift; a wider temporal
baseline should measure the ground displacement more precisely. In parallel, a 6-fold
drive-grouped CV of the 5-frame config (e007) to get out-of-fold (OOF) numbers on all 60 training
segments, so that decisions do not rest on 8 validation segments.

**What.** Single runs on all 60 training segments, 4 epochs, only the BEV frame offsets changed:
e008 = offsets −4, −2, −1, 0, 1, 2, 4 (7 frames); e009 = −8, −4, −2, −1, 0, 1, 2, 4, 8 (9 frames).
CV: `scripts/cv.sh e007_bev5 1 --bev=-2,-1,0,1,2 --epochs 4` (folds = drive groups G0–G5).

**Numbers (val, flip TTA, m/s).**

| run | frames | val raw | ± SE | stopped | moving | val + SG 41 | val + SG 121 |
|---|---|---|---|---|---|---|---|
| e005 | 5 (±2) | 0.714 | 0.037 | 0.32 | 0.77 | 0.613 | 0.577 |
| e008 | 7 (±4) | 0.597 | 0.047 | 0.11 | 0.65 | 0.489 | 0.445 |
| **e009** | 9 (±8) | **0.508** (1.83 km/h) | 0.026 | 0.17 | 0.55 | — | — |

e009 per segment (RMSE / bias): 371 0.57/+0.24, 374 0.64/−0.08, 375 0.51/−0.22, 376 0.39/−0.20,
377 0.54/−0.34, 378 0.46/+0.23, 379 0.51/+0.28; overall bias −0.01.

**CV of the 5-frame config (e007).** OOF on 60 training segments: **3.02 m/s** (± 0.30); by drive
group G0 3.01, G1 2.82, G2 3.59, G3 (placement B) 1.75, G4 3.33, G5 1.34. Validation (mean of the 6
fold models): 0.80. 33 of 60 segments are below 2 m/s (their pooled OOF 1.30); a few are
catastrophic: 26 (82 % stopped at an intersection, bias +7.3), 55 (+7.3), 56 (+5.8), 58 (+4.4),
59 (+3.5), 41 (−6.4). Inspecting their frames and BEVs: **other vehicles in the BEV** — crossing
traffic while stopped (26), a lead car filling the centre of the BEV and moving with the ego car
(41: looks static → underestimate), slow dense traffic with cars close ahead (55, 56). Validation's
highway segments mostly have an open road ahead, which is why val looks far better than OOF.

OOF smoothing (e007): none 3.02 → SG 41 2.95 → SG 121 2.89; on the 33 good segments 1.30 → 1.20 →
1.14. Longer windows help monotonically but only by ≈ 4–12 %, because the OOF error is bias from
vehicles, not noise. The 1-SE rule as implemented compares unpaired bootstrap SEs (0.30), which is
far too conservative for a paired comparison; it must use a paired bootstrap of the difference.

**Conclusions.**
- Wider temporal stacks keep helping on val: 0.714 → 0.597 → 0.508 m/s raw (each > 2 SE).
- The dominant failure mode on unseen training drives is vehicles occupying the BEV. Next model
  change: replace global average pooling with learned attention pooling over the BEV feature map so
  that regions covered by vehicles can be down-weighted; and CV of the 9-frame config.
- Val (same session as test) is the closest proxy for test, but OOF shows the failure modes test
  could contain; both are reported for every adopted change.

**Validation evaluations so far: 8.**

**GPU note.** Since about 23:40 other jobs on the shared machine occupy both GPUs (5–7 GB each, ~100 %); per the
rules no new GPU job is launched until one is idle.

## 006 | 2026-10-19 01:20 +07 | Error anatomy on validation; horizon diagnostic (negative); synthetic-vehicle augmentation

**Correction to 005.** Entry 005 is stamped 00:10 on 19 Oct; it was written at about 23:50 on 18 Oct.
From here on every stamp comes from `date`.

**GPU.** At 01:05 GPU 1 was reserved for this project; the other jobs
stay on GPU 0. Queued on GPU 1, one after another: e011 = 6-fold CV of the 9-frame config (e009,
average pooling); e012 = the same with attention pooling; e013 = e011 + synthetic vehicles (below).

**Why.** Before the next model change, find out where the remaining validation error of the best
single model (e009, 0.508 raw, 0.387 after SG 121) comes from.

**Numbers (e009, val, SG 121, m/s).**

| speed bin | n | bias | RMSE |
|---|---|---|---|
| stopped | 1519 | +0.05 | 0.13 |
| 0–5 | 358 | −0.01 | 0.39 |
| 5–15 | 523 | **+0.51** | **0.85** |
| 15–25 | 636 | +0.23 | 0.53 |
| 25+ | 6564 | −0.08 | 0.35 |

Per-segment bias: 371 +0.24, 374 −0.09, 375 −0.22, 376 −0.20, 377 −0.34, 378 +0.23, 379 +0.28,
385 +0.04. **Constant per-segment bias accounts for 33 % of the smoothed MSE**; the rest is slow drift
(tens of seconds) and the urban acceleration phases (371 frames 950–1200: over by 1–1.5 m/s).

**Horizon diagnostic** (`scripts/diag_horizon.py`). Hypothesis: the per-segment bias comes from the
BEV horizon. If the true horizon is δ px above the one used for the warp, ground motion at depth Z is
scaled by ≈ (1 + δZ/(f h))², i.e. ≈ 2 % per px at Z = 12 m, so a 2 px error alone would be a 1 m/s
bias at highway speed. Test: re-estimate the FOE y in 200-frame windows and regress the window's
log(Σpred/Σlabel), centred per segment, on the window's horizon deviation from the segment value.

| predictions | windows | std of window horizon deviation | slope (per px) | corr |
|---|---|---|---|---|
| e009, val | 39 | 8.8 px | −0.0002 | −0.15 |
| e007, OOF train | 330 | 11.6 px | +0.0006 | +0.09 |

The geometry predicts about −0.02 per px if those deviations were real pitch changes; the observed
slope is about 40× smaller. Between segments, val 377 has the lowest horizon estimate (388 vs.
398–405 for the other B segments) but only −1 % bias. **Conclusion: window-level FOE variation is
estimation noise, the per-segment horizon is good enough, and the network is not sensitive to it. A
time-varying horizon or horizon-jitter augmentation is dropped.**

**Synthetic-vehicle augmentation (implemented; tested in e013).** The OOF failures (005) are other
vehicles in the BEV. A vehicle with ground contact at (X0, Zc) and width w hides, and its warped body
covers, the wedge of road behind it: Z > Zc, |X/Z − X0/Zc| < w/(2 Zc). `data.occlude` pastes one or
two such wedges (Zc ~ U(8, 24) m, X0 ~ U(−6, 6) m, w ~ U(1.6, 2.6) m) into a BEV stack with
probability `--occ`. The wedge content is taken from another sample of the batch, so it moves at that
sample's speed (a vehicle with a different speed, including 0 = moving with the ego car), or with
probability 0.3 it is frozen at that sample's centre frame (a lead car at exactly the ego speed). The
target is unchanged, so the network has to read speed from the visible road. Checked: occ = 0 leaves
the batch bit-identical, and rendered samples show radial wedges like the real lead cars of segments
41 and 48 (but with road texture instead of dark car bodies).

**Next.** Compare e011, e012, e013 on OOF (primary; vehicle failures) and val. The 5–15 m/s urban
bias is the second target once vehicles are handled.

**Validation evaluations so far: 8** (this analysis re-uses e009's predictions; no new model).

## 007 | 2026-10-19 02:24 +07 | Cross-validation of the 9-frame BEV stack (e011)

**Why.** e009 (9 BEV frames at offsets −8 … +8) was the best single model on validation (0.508 raw).
Validation has open highways; OOF over 60 training segments shows the vehicle failure modes (005).
Check that the wider stack also helps there before building on it.

**What.** `scripts/cv.sh e011_bev9 1 --bev=-8,-4,-2,-1,0,1,2,4,8 --epochs 4` (GPU 1, 6 folds,
≈ 12 min per fold). Same recipe as e007 except the offsets.

**Numbers (flip TTA, raw; m/s).**

| | e007 (5 frames) | **e011 (9 frames)** |
|---|---|---|
| OOF, 60 segments | 3.02 ± 0.30 | **2.36 ± 0.29** |
| OOF without segment 26 | 2.89 | 2.13 |
| OOF segments < 1 / < 2 / > 4 m/s | 11 / 33 / 8 | **25 / 45 / 6** |
| OOF by drive group G0–G5 | 3.01, 2.82, 3.59, 1.75, 3.33, 1.34 | 2.12, 3.16, 2.20, 1.90, 2.67, 0.94 |
| Val (mean of the 6 fold models) | 0.80 ± 0.04 | **0.537 ± 0.035** (1.93 km/h) |

Remaining OOF failures (RMSE > 4): 26 (+7.7; stopped with crossing traffic, 82 % stopped), 55 (+4.1,
slow dense traffic), 41 (−2.9, lead car), 20 (−2.2), 29, 50 (urban stop-and-go). 26 alone is
0.23 m/s of the pooled OOF RMSE.

Val per segment (fold mean, RMSE/bias): 371 0.63/+0.26, 374 0.70/−0.11, 375 0.47/−0.21,
376 0.46/−0.26, 377 0.64/−0.49, 378 0.42/+0.10, 379 0.51/+0.22, 385 0.41/+0.08. The fold-mean
ensemble is a little worse on val than e009 trained on all 60 segments (0.508): each fold model
sees 5/6 of the data, and the same per-segment bias pattern appears (006).

**Smoothing** (`speed.post`; grid extended to SG 301/401/601 and Gaussian σ 48/64 because the
optimum was at the old grid edge). OOF: none 2.360 → SG 121 2.222 → SG 241 2.175 → **SG 301 2.165**
→ SG 401 2.166 → SG 601 2.228. Val: none 0.537 → SG 121 0.424 → **SG 241 0.405** → SG 301 0.416 →
SG 401 0.457; paired 1-SE choice on val SG 201 (0.410). Stop threshold τ changes nothing (≤ 0.001).
Optimal windows of 10–15 s mean the residual is mostly slow (seconds to tens of seconds), not
frame noise.

**Conclusion.** The 9-frame stack is adopted. Paired segment bootstrap (2,000 resamples) of
e011 − e007: OOF −0.66 ± 0.20 m/s (3.3 SE), val −0.26 ± 0.06 (4.4 SE). It is the reference for e012 (attention pooling), e013 (synthetic
vehicles) and e014 (anti-aliased BEV), each a single change against it.

**Validation evaluations so far: 9.**

## 008 | 2026-10-19 03:39 +07 | Attention pooling (e012): worse, not adopted

**Why.** Hypothesis from 005: with global average pooling every BEV cell votes, including cells
covered by vehicles; a learned softmax attention over the 6 × 7 feature map (`--pool attn`,
`model.AttnHead`) could down-weight them.

**What.** `scripts/cv.sh e012_bev9attn 1 --bev=-8,-4,-2,-1,0,1,2,4,8 --epochs 4 --pool attn`;
otherwise identical to e011.

**Numbers (flip TTA, m/s; paired segment bootstrap of e012 − e011).**

| | e011 avg pool | e012 attention | diff ± paired SE |
|---|---|---|---|
| OOF raw | 2.360 | 2.941 | +0.58 ± 0.43 |
| OOF SG 241 | 2.175 | 2.774 | +0.60 ± 0.42 |
| OOF stopped / moving | 5.43 / 2.04 | 9.48 / 1.97 | |
| OOF by group G0–G5 | 2.12, 3.16, 2.20, 1.90, 2.67, 0.94 | 1.84, **5.10**, 2.55, 1.28, 2.67, 0.84 | |
| Val raw (fold mean) | 0.537 | 0.583 | +0.045 ± 0.043 |
| Val SG 241 | 0.405 | 0.456 | +0.051 ± 0.053 |

Segment 26 (stopped at an intersection with crossing traffic) goes from 8.2 to **15.4** m/s RMSE and
27 from 3.7 to 5.1: the attention concentrates on the moving cars instead of ignoring them. On
moving frames it is slightly better (OOF 25+ m/s bin 1.40 vs. 1.59; G0 and G3 better), but not by
more than the noise, and validation is worse on 5 of 8 segments. Averaging e011 and e012: OOF 2.57,
val 0.541, both worse than e011 alone.

**Conclusion.** Not adopted. Learned spatial selection without a signal for *which* cells are
road makes the stopped-with-traffic failure worse. Average pooling stays. Synthetic vehicles (e013,
running) attack the same failure through the data instead.

**Validation evaluations so far: 10.**

## 009 | 2026-10-19 03:42 +07 | Segment 26 is not a traffic failure: unseen still scenes get a speed from appearance

**Why.** Segment 26 (drive G1, placement C, 82 % stopped) is the largest OOF error in every CV
(e007 +7.3, e011 +7.7, e012 +15.4 m/s bias). 005 attributed it to crossing traffic.

**What.** Rendered camera frames and the BEV stack (offsets −8, 0, +8) at frames 100, 400, 700, 1000
with the e011 OOF prediction. Then an image-only stillness statistic
(`scripts/diag_static.py`: percentiles of |BEV(t+8) − BEV(t−8)| over valid pixels, all 91,200 frames).

**Numbers.** e011 OOF prediction in segment 26 while the label is exactly 0 (frames 300–1199):
3.8 – 10.3 m/s, mostly 8–10. At frames 700 and 1000 the BEV stack contains **no vehicle at all** and
is visibly identical across the 16-frame span; the scene is a sunny intersection with a stop line
and a static shadow edge. Stillness statistic: median |diff| is 1 gray level for stopped frames
(95th percentile 4) **and also for moving frames** (0.1–5th percentile = 1): most of the road is too
smooth for a pixel-difference rule, so a hand-made stop detector is not viable.

**Conclusion.** The network does not output 0 for a still stack it has not seen; when the motion
evidence is weak it falls back to a guess from scene appearance (G1 is the only sunny placement-C
drive and is held out in its fold). Fix through the data: **zero-motion samples**
(`data.still`, `--still p`): with probability p a stack becomes its centre frame repeated plus
independent per-frame noise of ≈ 1 gray level, target 0. Applied before flip/shift/occlusion, so with
`--occ` it also produces "still road + moving vehicle → 0", the actual crossing-traffic case.
Unit-checked: p = 0 leaves batches bit-identical; untouched samples unchanged; still samples keep the
centre frame (mean |Δ| 0.005) with frame-to-frame spread 0.019.

Queued as e015 (`--still 0.05`, otherwise e011) ahead of e014 (anti-aliased BEV), because the
evidence for it is direct and the anti-aliasing evidence is weak (006: near-range BEV changes by
only ≈ 0.3 gray levels).

**Validation evaluations so far: 10** (no new evaluation).

## 010 | 2026-10-19 04:55 +07 | Synthetic vehicles (e013): OOF 2.36 → 1.60 m/s; adopted

**Why.** Vehicles in the BEV are the main OOF failure (005, 007); attention pooling did not help
(008). Test the data-side fix from 006: `--occ 0.5` (one or two radial wedges per sample with
probability 0.5, content from another sample of the batch or frozen; target unchanged).

**What.** `scripts/cv.sh e013_bev9occ 1 --bev=-8,-4,-2,-1,0,1,2,4,8 --epochs 4 --occ 0.5`;
otherwise identical to e011. Comparison: `scripts/compare.py` (paired segment bootstrap, 2,000
resamples; new script).

**Numbers (flip TTA, m/s; e013 − e011 ± paired SE).**

| | e011 | **e013 (+ synthetic vehicles)** | diff |
|---|---|---|---|
| OOF raw | 2.360 | **1.601** (5.76 km/h) | −0.76 ± 0.25 |
| OOF SG 241 | 2.175 | **1.336** | −0.84 ± 0.27 |
| OOF stopped / moving | 5.43 / 2.04 | 3.19 / 1.45 | |
| OOF by group G0–G5 | 2.12, 3.16, 2.20, 1.90, 2.67, 0.94 | 1.47, 1.37, 2.01, 1.32, 1.72, 0.72 | |
| OOF segments < 1 m/s; better | 25 | 33; better on 51 of 60 | |
| Val raw (fold mean) | 0.537 | 0.530 | −0.007 ± 0.012 |
| Val SG 241 | 0.405 | **0.362** (1.30 km/h) | −0.043 ± 0.026 |
| Val stopped (raw) | 0.133 | 0.048 | |

Worst OOF segments e011 → e013: 26 8.22 → **1.28**, 55 5.24 → 3.83, 41 4.93 → 3.53, 20 4.72 → 2.95,
27 3.72 → 2.28, 12 3.60 → 2.55, 9 3.59 → 2.29; only 29 got worse (5.64 → 6.14, urban stop-and-go).
Every drive group improves.

Smoothing (paired 1-SE rule): OOF and val both choose **SG 241** (12 s); OOF 1.336, val 0.362.
Val after SG 241 by speed: stopped 0.10, 0–5 0.53, 5–15 0.73, 15–25 0.40, 25+ 0.34. τ: no effect.

**Conclusion.** Adopted: the largest single gain since the BEV itself. It also fixes segment 26,
whose failure (009) was a still scene: frozen wedges ("content that does not move") with a speed
target taught the network that static content is not evidence of zero or any speed, so it relies on
the road. e013 is the new reference. Queue: e015 (e011 + zero-motion samples, running), then
e016 (e013 + zero-motion samples) and e017 (e013 + anti-aliased BEV); the earlier e014 (anti-
aliasing without occlusion) is dropped in favour of e017 so that it is tested on the new reference.

**Validation evaluations so far: 11.**

## 011 | 2026-10-19 05:28 +07 | Decision: final models train on Training + Validation; first backup push

**User decisions (19 Oct).** (1) "You can always use validation set; the default should be yes":
the final members are trained on all 68 labelled segments (Training + Validation). (2) The work
was pushed to a private GitHub repository as a backup.

**Consequences for the protocol.**
- Experiment comparisons keep the current protocol (6-fold drive-grouped OOF on the 60 training
  segments, Validation as the held-out placement-B probe), so all numbers since 003 stay comparable.
- The expected test RMSE for the pre-registration comes from held-out estimates (val predicted by
  models that did not train on it), which should be pessimistic for Train + Val members.
- New `train.py --add_val all | <segments>` adds Validation segments to training; the rest stay
  held out (row selection checked: fold −1 + all → 81,600 training rows, nothing held out;
  + 371,374,375,376 → 76,800 training rows, 377/378/379/385 held out).
- Planned check of what in-domain placement-B data is worth: two runs with the final recipe,
  Training + {371, 374, 375, 376} → predict {377, 378, 379, 385} and vice versa (each half has one
  urban segment), against one Training-only run on the same segments; paired per segment.

**Note on 010.** The explanation given there for segment 26 (frozen wedges teach the network to
ignore static content) is a hypothesis, not a tested mechanism.

**Validation evaluations so far: 11.**

## 012 | 2026-10-19 06:15 +07 | e015: zero-motion samples fix the stop-and-go segments (OOF stopped 5.4 -> 0.17 m/s)

**Why.** Segment 26 (009) showed that the network guesses a speed from the appearance of an unseen
still scene. `--still 0.05`: with probability 0.05 a sample becomes its centre BEV frame repeated
nine times plus ~1 gray level of noise, target 0 (`data.still`, applied before `augment`).

**What.** `scripts/cv.sh e015_bev9still 1 --bev=-8,-4,-2,-1,0,1,2,4,8 --epochs 4 --still 0.05`;
otherwise identical to e011 (no occlusion), so this isolates the effect of the zero-motion samples.
Comparisons with `scripts/compare.py` (paired segment bootstrap).

**Numbers (flip TTA, m/s; diff = e015 − reference ± paired SE).**

| | e011 | e013 (occ) | **e015 (still)** | vs e011 | vs e013 |
|---|---|---|---|---|---|
| OOF raw | 2.360 | 1.601 | **1.604** (5.78 km/h) | −0.76 ± 0.26 | +0.00 ± 0.20 |
| OOF SG 241 | 2.175 | 1.336 | 1.332 | −0.84 ± 0.28 | −0.00 ± 0.22 |
| OOF stopped / moving | 5.43 / 2.04 | 3.19 / 1.45 | **0.17** / 1.65 | | |
| OOF by group G0–G5 | 2.12, 3.16, 2.20, 1.90, 2.67, 0.94 | 1.47, 1.37, 2.01, 1.32, 1.72, 0.72 | 1.80, 1.47, 1.27, 1.53, 2.31, 0.80 | | |
| OOF segments < 1 m/s; better | 25 | 33 | 31; better than e011 on 47/60, than e013 on 26/60 | | |
| Val raw (fold mean) | 0.537 | 0.530 | **0.503** (1.81 km/h) | −0.034 ± 0.020 | **−0.027 ± 0.009** |
| Val SG 241 | 0.405 | 0.362 | **0.348** (1.25 km/h) | −0.056 ± 0.032 | −0.013 ± 0.016 |
| Val stopped (raw) | 0.133 | 0.048 | 0.117 | | |

Worst OOF segments e013 → e015: 29 6.14 → **1.21**, 55 3.83 → 2.45, 26 1.28 → **0.64**; but
43 2.01 → 3.12, 44 2.34 → 3.26, 13 2.18 → 3.20, 12 2.55 → 3.17, 20 2.95 → 3.71, 41 3.53 → 4.25.
The two augmentations fix different segments: zero-motion samples fix the urban stop-and-go
segments (26, 29; OOF stopped-frame RMSE 5.43 → 0.17), synthetic vehicles fix the highway segments
with traffic (12, 13, 20, 41, 43, 44). Val per segment (raw bias): 377 −0.35, 379 +0.37, 378 +0.21,
371 +0.17, 376 −0.16 — the same systematic pattern as every earlier model (006).

Smoothing (paired 1-SE rule): OOF chooses SG 301 (1.321), val SG 201 (0.352); SG 241 is within
1 SE of both (OOF 1.332, val 0.348). Val after SG 201 by speed: stopped 0.12, 0–5 0.34, 5–15 0.74,
15–25 0.48, 25+ 0.33. τ: no effect (0.352 at every value).

**Conclusion.** Zero-motion samples are a clear win on OOF stopped frames and on val raw (3 SE vs
e013), neutral on pooled OOF because they trade the stop-and-go segments for the traffic
segments that occlusion fixes. Not adopted on its own: the decision is made by e016 (occlusion +
zero-motion, running since 06:08), which should keep both gains if the two effects are additive.
If e016 beats e013 on OOF by > 1 SE and is not worse on val, it becomes the reference; e017
(e013 + anti-aliased BEV) follows and is compared with the better of e013 / e016.

**Validation evaluations so far: 12.**

## 013 | 2026-10-19 09:08 +07 | e016: occlusion + zero-motion samples, OOF 1.60 -> 1.21 m/s; new reference

**Why.** 010 and 012 fixed disjoint sets of segments (traffic vs stop-and-go). Test whether the two
augmentations add up. Decision rule stated in 012: e016 becomes the reference if it beats e013 on
OOF by > 1 SE and is not worse on val.

**What.** `scripts/cv.sh e016_bev9occstill 1 --bev=-8,-4,-2,-1,0,1,2,4,8 --epochs 4 --occ 0.5 --still 0.05`.

**Numbers (flip TTA, m/s; diff = e016 − reference ± paired SE).**

| | e013 (occ) | e015 (still) | **e016 (occ + still)** | vs e013 | vs e015 |
|---|---|---|---|---|---|
| OOF raw | 1.601 | 1.604 | **1.207** (4.35 km/h) | **−0.39 ± 0.19** | **−0.40 ± 0.08** |
| OOF SG 241 | 1.336 | 1.332 | **0.924** (3.33 km/h) | −0.41 ± 0.20 | −0.41 ± 0.07 |
| OOF stopped / moving | 3.19 / 1.45 | 0.17 / 1.65 | **0.16 / 1.24** | | |
| OOF by group G0–G5 | 1.47, 1.37, 2.01, 1.32, 1.72, 0.72 | 1.80, 1.47, 1.27, 1.53, 2.31, 0.80 | 1.19, 1.38, 1.02, 1.30, 1.52, 0.74 | | |
| OOF segments < 1 m/s; better | 33 | 31 | 40; better on 42/60 vs either | | |
| Val raw (fold mean) | 0.530 | 0.503 | 0.526 (1.89 km/h) | −0.004 ± 0.009 | +0.023 ± 0.009 |
| Val SG 241 | 0.362 | 0.348 | 0.355 (1.28 km/h) | −0.007 ± 0.015 | +0.006 ± 0.018 |
| Val stopped (raw) | 0.048 | 0.117 | 0.076 | | |

Worst OOF segments now: 20 2.97, 41 2.79, 27 2.48, 12 2.29, 50 1.99, 44 1.94, 13 1.90, 43 1.85,
55 1.84; segment 29 1.25 (was 6.14 in e013), 26 well below 1. Both fixes survive the combination:
the stop-and-go segments keep the e015 numbers and the traffic segments keep the e013 numbers.

Smoothing (paired 1-SE rule): OOF and val both choose **SG 241**; OOF 0.924, val 0.355. Val after
SG 241 by speed: stopped 0.11, 0–5 0.48, 5–15 0.73, 15–25 0.40, 25+ 0.33; bias +0.00. τ: no effect.

**Conclusion.** Adopted as the reference by the pre-stated rule: OOF −0.39 m/s (2 SE against
e013, 5 SE against e015), val not worse than e013. Caveat, recorded honestly: on val raw e016 is
worse than e015 by 0.023 ± 0.009 (2.5 SE), although equal after smoothing (+0.006 ± 0.018); with 8
val segments and 14 evaluations so far I do not pick the recipe on that, since OOF (60 segments)
says the opposite by a much larger margin. The pooled OOF improvement (1.60 → 1.21) is driven by
the stopped frames and by the traffic segments, i.e. by the hard cases that matter if the test
set is more urban than val.

**Validation evaluations so far: 13.**

## 014 | 2026-10-19 09:08 +07 | e017: anti-aliased BEV (5 x 5 sub-sampling) helps on the e013 base; retested on e016 as e018

**Why.** The BEV cache samples one image pixel per cell (bilinear); near the car one 0.1 m x 0.05 m
cell spans ~2.6 x 7 image pixels, so fine road texture aliases and the per-frame motion signal
is noisier than it needs to be. `cache/bev_240x196_ss5.u8` averages a 5 x 5 sub-grid per cell
(`bev.py --ss 5`; ss 1 reproduces the old cache exactly).

**What.** `scripts/cv.sh e017_bev9occaa 1 --bev=-8,-4,-2,-1,0,1,2,4,8 --epochs 4 --occ 0.5 --bev_ss 5`
(base e013, queued before 013 was decided, so it has no zero-motion samples).

**Numbers (flip TTA, m/s; diff ± paired SE).**

| | e013 (base) | **e017 (+ anti-aliasing)** | vs e013 | vs e016 |
|---|---|---|---|---|
| OOF raw | 1.601 | **1.413** (5.09 km/h) | **−0.19 ± 0.08** | +0.21 ± 0.11 |
| OOF SG 241 | 1.336 | 1.142 | −0.19 ± 0.08 | +0.22 ± 0.13 |
| OOF stopped / moving | 3.19 / 1.45 | 2.35 / 1.34 | | (e016: 0.16 / 1.24) |
| OOF by group G0–G5 | 1.47, 1.37, 2.01, 1.32, 1.72, 0.72 | 1.38, 1.29, 1.61, 1.25, 1.63, 0.68 | | |
| OOF segments < 1 m/s; better | 33 | 35; better on 41/60 | | |
| Val raw (fold mean) | 0.530 | 0.523 | −0.007 ± 0.013 | −0.003 ± 0.018 |
| Val SG 241 | 0.362 | 0.358 | −0.004 ± 0.015 | +0.003 ± 0.026 |
| Val bias / stopped (raw) | −0.04 / 0.048 | −0.08 / 0.042 | | |

Every drive group improves; 1-SE smoothing choice SG 241 on both OOF (1.142) and val (0.358).

**Conclusion.** Anti-aliasing is a > 2 SE OOF gain on its base and neutral on val. It is not the
reference (e016 is 0.21 better, on a different base), so it is retested on the reference:
**e018 = e016 + `--bev_ss 5`**, running since 09:06. Rule: e018 replaces e016 if OOF improves by
> 1 SE and val is not worse. Note: GPU 1 sat idle 08:40–09:06 between e017 and e018.

**Plan after e018.** (1) Value of placement-B data (011): with the chosen recipe, Training + {371,
374, 375, 376} → {377, 378, 379, 385} and vice versa, against one Training-only run (3 runs,
≈ 45 min). (2) Epochs 4 → 8 on the chosen recipe (6-fold, ≈ 2.5 GPU-h; the 4-epoch choice dates
from the flow models and has not been revisited since the augmentations were added). (3) Freeze,
train the Train + Val members (several seeds), test inference, pre-registration.

**Validation evaluations so far: 14.**

## 015 | 2026-10-19 10:32 +07 | e018: anti-aliased BEV on the reference, OOF 1.207 -> 1.165 m/s; adopted (marginal)

**Why.** Rule from 014: e018 = e016 + `--bev_ss 5` replaces e016 if OOF improves by > 1 SE and
val is not worse.

**What.** `scripts/cv.sh e018_bev9occstillaa 1 --bev=-8,-4,-2,-1,0,1,2,4,8 --epochs 4 --occ 0.5 --still 0.05 --bev_ss 5`.

**Numbers (flip TTA, m/s; diff = e018 − e016 ± paired SE).**

| | e016 | **e018 (+ anti-aliasing)** | diff |
|---|---|---|---|
| OOF raw | 1.207 | **1.165** (4.19 km/h) ± 0.087 | −0.043 ± 0.031 (1.4 SE) |
| OOF SG 241 | 0.924 | 0.907 (3.27 km/h) | −0.017 ± 0.028 (0.6 SE) |
| OOF stopped / moving | 0.16 / 1.24 | 0.13 / 1.20 | |
| OOF bias | −0.09 | −0.15 | |
| OOF by group G0–G5 | 1.19, 1.38, 1.02, 1.30, 1.52, 0.74 | 1.16, 1.30, 1.01, 1.23, 1.48, 0.67 | |
| OOF segments < 1 m/s; better | 40 | 39; better on 37/60 | |
| Val raw (fold mean) | 0.526 | 0.518 (1.86 km/h) | −0.008 ± 0.009 |
| Val SG 241 | 0.355 | **0.345** (1.24 km/h) | −0.010 ± 0.012 |
| Val stopped / bias (raw) | 0.076 / +0.00 | 0.068 / −0.03 | 4/8 segments better |

Worst OOF segments: 20 2.82, 44 2.27, 27 2.25, 41 2.22, 12 2.14, 13 1.91, 50 1.83, 43 1.74.
Smoothing: OOF 1-SE picks Gaussian σ 24 (0.907; SG 241 is equal at 0.907), val picks SG 201
(0.353; SG 241 is the best at 0.345). SG 241 stays the working choice: within 1 SE of the best on
both sets, and chosen by every run since 010. Val after SG 201 by speed: stopped 0.08, 0–5 0.41,
5–15 0.77, 15–25 0.39, 25+ 0.33. τ: no effect.

**Conclusion.** Adopted by the rule (OOF −0.043 m/s = 1.4 SE, val not worse), but it is the
smallest adopted change so far and the smoothed OOF gain (0.6 SE) would not pass on its own; the
physical argument (less sampling noise per frame) is what tips it. Noted: the OOF bias has grown
to −0.15 m/s (under-prediction on placements A/C out of fold; on val, placement B, −0.03). Recipe
from here: 9-frame BEV (ss 5), ConvNeXt-Tiny, occ 0.5, still 0.05, 4 epochs, flip TTA, SG 241.

**Running now (GPU 1).** e019, value of placement-B data (011): three fold −1 runs with this
recipe, `--add_val 371,374,375,376` (predicts 377/378/379/385), `--add_val 377,378,379,385`
(predicts the others) and Training only (predicts all 8); compared per segment. Queued behind
it: e020, the same recipe with 8 epochs, 6-fold (≈ 2.5 GPU-h).

**Validation evaluations so far: 15.**

## 016 | 2026-10-19 11:12 +07 | e019: what placement-B (Validation) data is worth: −0.03 m/s raw, −0.02 smoothed, per 4 segments

**Why.** The final members will train on Training + Validation (011). Before relying on that,
measure what in-domain placement-B segments buy, with the 015 recipe. (Timestamp correction:
015 was written at 10:25, not 10:32.)

**What.** Three `--fold -1` runs (single models, seed 0, 4 epochs, occ 0.5, still 0.05, ss 5):
`e019_valA --add_val 371,374,375,376` (predicts 377, 378, 379, 385), `e019_valB --add_val
377,378,379,385` (predicts 371, 374, 375, 376), `e019_train` (Training only, predicts all 8).
The two held-out halves are concatenated (`runs/preds/e019_valAB.csv`, all 9,600 val rows,
each predicted by a model that did not see its segment) and compared with `e019_train` on the
same rows, paired per segment (`scripts/compare.py`, which now skips empty splits).

**Numbers (flip TTA, m/s).**

| | Training only (60 segments) | + 4 Validation segments (64) | diff ± paired SE |
|---|---|---|---|
| Val raw | 0.516 | **0.486** | −0.030 ± 0.015 |
| Val SG 241 | 0.334 | **0.315** (1.13 km/h) | −0.019 ± 0.014 |
| Val stopped (raw) | 0.118 | 0.001 / 0.079 (halves) | |

Per segment (raw RMSE / bias, Training only → + 4 val segments):
371 0.45/+0.09 → 0.36/+0.10; 374 0.64/−0.08 → 0.59/−0.09; 375 0.49/−0.05 → 0.50/−0.14;
376 0.41/−0.06 → 0.38/−0.07; 377 0.54/−0.13 → 0.59/−0.16; 378 0.55/+0.30 → 0.49/+0.18;
379 0.58/+0.45 → 0.52/+0.34; 385 0.40/+0.02 → 0.41/−0.01. Better on 5/8.

Two side results. (a) A single model trained on all 60 training segments (0.516 raw / 0.334 SG)
beats the mean of the six fold models (0.518 / 0.345), which each saw 50: more segments beat
a 6-model average of weaker models. (b) The systematic per-segment biases (377 negative, 378 and
379 positive, 006) shrink by about a third with 4 in-domain segments but do not vanish, so they
are not purely a mount-shift effect; what remains (±0.15–0.35 m/s) is the main residual on val.

**Conclusion.** Four placement-B segments are worth about 0.03 m/s raw and 0.02 m/s smoothed
on held-out placement-B segments (2 SE and 1.4 SE). All eight should be worth somewhat more.
Decision stands: the final members train on all 68 segments. Held-out expectation for a single
final member on unseen placement-B segments: ≈ 0.31 m/s after SG 241 (1.1 km/h); a seed
ensemble should sit a little lower. This is the basis of the pre-registered expectation.

**Running.** e020 (8 epochs, 6-fold) started at 11:08 behind e019; ≈ 2.5 GPU-h.

**Validation evaluations so far: 16** (the three e019 runs count as one comparison).

## 017 | 2026-10-19 13:34 +07 | e020: 8 epochs, OOF 1.165 -> 1.025 m/s, val raw 0.518 -> 0.466; recipe frozen, final members started

**Why.** The 4-epoch setting dates from the flow models (004) and had not been revisited since the
BEV input and the two augmentations arrived; with heavy augmentation the network may need longer.

**What.** `scripts/cv.sh e020_bev9occstillaa_ep8 1 --bev=-8,-4,-2,-1,0,1,2,4,8 --epochs 8 --occ 0.5 --still 0.05 --bev_ss 5`
(e018 with 8 epochs; cosine schedule stretched accordingly, so the late epochs are at low lr).

**Numbers (flip TTA, m/s; diff = e020 − e018 ± paired SE).**

| | e018 (4 ep) | **e020 (8 ep)** | diff |
|---|---|---|---|
| OOF raw | 1.165 | **1.025** (3.69 km/h) ± 0.084 | **−0.140 ± 0.032** (4 SE) |
| OOF SG 241 | 0.907 | **0.810** (2.92 km/h) | −0.098 ± 0.028 |
| OOF stopped / moving / bias | 0.13 / 1.20 / −0.15 | 0.17 / 1.05 / −0.02 | |
| OOF by group G0–G5 | 1.16, 1.30, 1.01, 1.23, 1.48, 0.67 | 1.04, 1.24, 0.86, 1.06, 1.19, 0.67 | |
| OOF segments < 1 m/s; better | 39 | 40; better on 51/60 | |
| Val raw (fold mean) | 0.518 | **0.466** (1.68 km/h) | **−0.052 ± 0.025** |
| Val SG 241 | 0.345 | **0.337** (1.21 km/h) | −0.007 ± 0.030 |
| Val stopped / bias (raw) | 0.068 / −0.03 | 0.090 / +0.12 | 5/8 segments better |

Worst OOF segments: 20 2.90, 12 2.02, 41 1.99, 27 1.98, 50 1.72, 13 1.54, 28 1.39, 44 1.35.
The OOF under-prediction bias of 015 (−0.15) is gone (−0.02); on val the bias moved from −0.03 to
+0.12, which is now about 12 % of the val MSE after smoothing. Smoothing (1-SE rule): SG 201 on
both OOF (0.807) and val (0.342); SG 241 gives 0.810 / 0.337, within 1 SE on both. Val after
SG 201 by speed: stopped 0.13, 0–5 0.46, 5–15 0.79, 15–25 0.44, 25+ 0.30. τ: no effect.

**Conclusion.** Adopted (4 SE on OOF, 2 SE on val raw, smoothed val equal). **Recipe frozen:**
9-frame BEV stack (offsets −8…8, 5 x 5 anti-aliased cache), ConvNeXt-Tiny (in12k_ft_in1k, TSN
stem init), MSE on v/10, AdamW 3e-4, wd 0.05, cosine with 1 warm-up epoch, 8 epochs, batch 64,
EMA 0.999, bf16; flip + shift augmentation, synthetic vehicles p 0.5, zero-motion samples p 0.05;
last-epoch EMA weights; flip TTA; per-segment SG 241 (order 2), τ 0, clip ≥ 0 → `runs/post/post.json`
= `{"kind": "sg", "param": 241, "tau": 0.0}` (SG 241 rather than 201: equal within 1 SE on both
sets, best on val for e018 and e020, and the choice of every run since 010).

**Final members (started now, GPU 1, ≈ 35 min each).** Five seeds (0–4), `--fold -1 --add_val
all --test 1` with the frozen recipe: 81,600 training rows (all 68 labelled segments), nothing
held out, Testing images predicted by `speed.predict` (mean of the five members' flip-TTA
outputs, then SG 241). Before them, a plumbing check: `speed.predict` with the single `e019_train`
checkpoint on Validation must reproduce its `train.py` numbers (raw 0.516, SG 241 0.334).

**Expectation (held out).** The frozen recipe's fold-mean val after SG 241 is 0.337 m/s; a single
model on all 60 segments beat the fold mean by ≈ 0.01 (016 a) and 4 in-domain segments were
worth ≈ 0.02 (016). A single Train + Val member on unseen placement-B segments is therefore
expected near 0.30–0.31 m/s after smoothing, the 5-seed mean a little lower. The pre-registration
entry will state the number scored and this expectation.

**Open.** 12 epochs would cost ≈ 3.6 GPU-h of CV (near the 4 h limit): to be put to the user.

**Validation evaluations so far: 17.**

## 018 | 2026-10-19 15:58 +07 | PRE-REGISTRATION of the single test evaluation

**Status.** The Testing labels have not been read by anyone in this project: the only reader in
`src/` is `manifest.read_labels` (refuses Testing without `approved=True`), the audit hook in
`speed/__init__.py` blocks any `open` of `Testing/*/labels.csv` without `SPEED_APPROVED_FINAL_EVAL=1`,
and `final_eval.py` sets that variable only after `--approved` and only if the prediction file's
sha256 appears in an entry headed PRE-REGISTRATION (this one). Testing *images* were used for
inference only. The user has not yet approved the evaluation; this entry is committed first.

**What will be scored.**
- File `runs/preds/test/final_ep8_5seeds.csv`, sha256
  `6e4a4e6ef08b16be70790226a4beba3eeee9994bfebc2cf4903c2418df9621d0`, 9,600 rows (segments 398,
  400, 408, 409, 410, 411, 413, 414; frames 0–1199 each), column **`pred_ms`** (`pred_kmh` =
  `pred_ms` × 3.6). Produced by
  `python -m speed.predict --members runs/ckpt/final_ep8_s{0..4}.pt --split Testing --post runs/post/post.json --out runs/preds/test/final_ep8_5seeds.csv`.
- Members: five ConvNeXt-Tiny models with the 017 recipe (9-frame BEV stack, ss 5; occ 0.5,
  still 0.05; 8 epochs; last-epoch EMA), seeds 0–4, each trained on all 68 labelled segments
  (`--fold -1 --add_val all`), 27–28 min each. Checkpoint sha256: s0 `6c8538b5…acc223`,
  s1 `a3ba37c4…a1218`, s2 `ce1f7f28…a84417`, s3 `6ba099a3…4d077`, s4 `37de34b6…c5190a`
  (full hashes: `sha256sum runs/ckpt/final_ep8_s?.pt`).
- Inference: flip TTA per member, mean of the five members (`pred_raw_ms`), then per segment
  Savitzky–Golay window 241 / order 2 / interp edges, τ 0, clip ≥ 0 (`runs/post/post.json`, sha256
  `3b7a6fe6…a9177`) → `pred_ms`.
- Checks done on the file (images only): no NaN; 0 ≤ pred_ms ≤ 32.4 m/s; per-member outputs agree
  with the training script's own test inference within 0.013 m/s; mean per-frame std between the
  five seeds 0.14 m/s; mean |raw − smoothed| 0.25 m/s. Predicted profile: six highway segments
  (means 25–31 m/s) and two urban ones (398: 18 % of frames < 0.5 m/s; 414: 30 %); overall 5.9 %
  of frames predicted < 0.5 m/s (Validation has 15.8 % exactly 0), so the test set looks less
  stop-heavy than Validation.

**Metric.** Primary: RMSE of `pred_ms` against `car_speed_km_h / 3.6` over all 9,600 Testing frames,
reported in m/s and km/h (RMSE_kmh = 3.6 × RMSE_ms). Secondary, for the slides and the log:
per-segment RMSE and bias, stopped-frame and moving-frame RMSE, RMSE by speed bin, and the RMSE
of `pred_raw_ms` (before smoothing). Nothing is tuned after seeing the labels.

**Expected result.** Held-out evidence for the frozen recipe: fold-mean Validation after SG 241
0.337 m/s (017); a single model on all 60 training segments beat the fold mean by ≈ 0.01 (016 a);
4 in-domain segments were worth ≈ 0.02 (016). Expectation for the 5-seed ensemble on the test
segments: **≈ 0.30 m/s (1.1 km/h) after smoothing**, plausible range 0.25–0.45 m/s; raw (before
smoothing) ≈ 0.45 m/s. The user's target is 0.5 m/s (1.8 km/h). Risks: the two urban test segments
(stop-and-go is where OOF errors are largest) and the per-segment biases of ±0.1–0.35 m/s seen on
Validation.

**Command (to be run once, after the user's approval).**
`PYTHONPATH=src python -m speed.final_eval --approved --pred runs/preds/test/final_ep8_5seeds.csv`
It writes `runs/final/test_metrics.json`, `runs/final/test_scored.csv` and the slide figures.
**This is the single test evaluation.** The result will be reported as it comes out. If the user
later asks for another model to be scored (e.g. after a 12-epoch ablation), that would be a second
evaluation, pre-registered separately and reported as such; the first result is never replaced.

**Validation evaluations so far: 17.**

## 019 | 2026-10-19 16:01 +07 | User decisions: test evaluation waits for the 12-epoch ablation; pushes standing-approved

The user chose to **defer the test evaluation** until e021 (12 epochs, 6-fold, started 16:00 on
GPU 1, ≈ 3.6 GPU-h) is in. Rule, fixed now: e021 replaces the 8-epoch recipe only if it beats
e020 on OOF by > 1 SE and is not worse on val (same rule as 014/015). If it does, five Train + Val
members are retrained at 12 epochs and the new file is pre-registered in a new entry; the 018 file
is then never scored. If it does not, 018 is scored as written. Either way there is one test
evaluation. Backup pushes are now standing-approved after each log entry.

**Validation evaluations so far: 17.**

## 020 | 2026-10-19 19:32 +07 | e021: 12 epochs is not better than 8 on OOF; not adopted, the 018 file stands

**What.** `scripts/cv.sh e021_bev9occstillaa_ep12 1 --bev=-8,-4,-2,-1,0,1,2,4,8 --epochs 12 --occ 0.5 --still 0.05 --bev_ss 5`
(e020 with 12 epochs; 6 folds, 3.7 GPU-h).

**Numbers (flip TTA, m/s; diff = e021 − e020 ± paired SE).**

| | e020 (8 ep) | e021 (12 ep) | diff |
|---|---|---|---|
| OOF raw | 1.025 | 1.040 (3.75 km/h) ± 0.094 | +0.016 ± 0.025 |
| OOF SG 241 | 0.810 | 0.795 | −0.015 ± 0.020 |
| OOF stopped / moving / bias | 0.17 / 1.05 / −0.02 | 0.22 / 1.07 / −0.01 | |
| OOF by group G0–G5 | 1.04, 1.24, 0.86, 1.06, 1.19, 0.67 | 1.01, 1.31, 0.87, 0.99, 1.25, 0.60 | |
| OOF segments < 1 m/s; better | 40 | 41; better on 35/60 | |
| Val raw (fold mean) | 0.466 | 0.448 (1.61 km/h) | −0.018 ± 0.009 |
| Val SG 241 | 0.337 | 0.338 | +0.000 ± 0.011 |
| Val stopped / bias (raw) | 0.090 / +0.12 | 0.088 / +0.13 | 7/8 segments better (raw) |

Smoothing (1-SE): OOF SG 201 (0.791), val SG 161 (0.344); SG 241 0.795 / 0.338.

**Conclusion.** Not adopted under the rule of 019 (OOF raw +0.016 ± 0.025: no gain; smoothed OOF
and val equal within noise). The 4 → 8 gain (0.14 m/s OOF) is not continued by 8 → 12; the raw val
gain of 0.018 (2 SE) does not survive smoothing, so it is per-frame noise that the smoother
removes anyway. The frozen recipe stays at 8 epochs and the pre-registered file of 018
(`final_ep8_5seeds.csv`, sha256 6e4a4e6e…) is the one to score, pending the user's approval.
GPU budget used by the project so far: ≈ 28 GPU-h on GPU 1.

**Validation evaluations so far: 18.**

## 021 | 2026-10-19 19:39 +07 | TEST RESULT (the single evaluation): RMSE 0.316 m/s = 1.14 km/h over all 9,600 test frames

**What.** The user approved the evaluation at 19:37 (after 020). Run exactly as pre-registered in
018: `python -m speed.final_eval --approved --pred runs/preds/test/final_ep8_5seeds.csv`; the
script verified sha256 `6e4a4e6e…21d0` against entry 018 before reading the Testing labels (first
and only time they were read). Outputs in `runs/final/`: `test_metrics.json`, `test_scored.csv`,
`test_segments.png`, `test_error.png`, `test_scatter.png`.

**Numbers (m/s unless stated).**

| | test (9,600 frames) | pre-registered expectation |
|---|---|---|
| **RMSE, final (`pred_ms`)** | **0.3156 m/s = 1.136 km/h** | ≈ 0.30, range 0.25–0.45 |
| RMSE before smoothing (`pred_raw_ms`) | 0.458 (1.65 km/h) | ≈ 0.45 |
| bias | −0.008 | |
| stopped frames / moving frames | 0.195 / 0.322 | |
| by true speed: 0, 0–5, 5–15, 15–25, 25+ | 0.195, 0.301, 0.473, 0.391, 0.278 | |

Per segment (RMSE / bias): 398 0.41 / −0.20 (urban), 400 0.32 / +0.11, 408 0.43 / −0.32,
409 0.21 / −0.11, 410 0.14 / +0.04, 411 0.18 / +0.01, 413 0.41 / +0.36, 414 0.28 / +0.05 (urban).

**Reading.** Inside the pre-registered range and close to the point expectation (0.316 vs ≈ 0.30);
the raw number matches too (0.458 vs ≈ 0.45). The user's target (< 0.5 m/s = 1.8 km/h) is met with
margin. Consistent with 016: the held-out val estimate for models that had not seen placement B
was 0.337, and members trained on all 68 segments score 0.316 on the same camera mount. The
residual is what 006/016 predicted: the two worst segments are highway segments with a nearly
constant offset (408 −0.32, 413 +0.36 m/s), i.e. the per-segment bias that no augmentation
removed; the stops are handled (0.195 on stopped frames); the urban segments sit at 0.28–0.41.
Overall bias is zero, so the offsets are per segment, not global.

**No second evaluation.** This number is final for the project; the deck, the log PDF and the code
transcript are built from `runs/final/` next (`scripts/make_slides.py`, `scripts/export_docs.py`).

**Validation evaluations: 18. Test evaluations: 1.**

## 022 | 2026-10-26 14:42 +07 | Submission packaging: the whole pipeline in one notebook; deliverable builders

**Why.** The submission's code transcript (3.1) should be one self-contained file that runs from the
raw dataset to the test RMSE. Until now the pipeline was spread over `src/speed/*.py` modules,
CLI runs and caches.

**What.** `speed_prediction.ipynb` (repository root) re-implements the frozen recipe of 017/018 end
to end:
- manifest;
- per-segment vanishing point from RAFT stride-8 flow on every 10th frame. This is the same frame
  set and threshold as `bev.segment_foe`, computed directly from the JPEGs instead of the full flow
  caches;
- 5 x 5 anti-aliased BEV cache;
- a validation model trained on the 60 Training segments and scored on Validation;
- five members trained on Training + Validation, then flip TTA, the mean of the members and SG 241;
- test evaluation and the slide figures.

Pretrained networks are downloaded in one cell: RAFT `C_T_SKHT_V2` (torchvision) and ConvNeXt-Tiny
`in12k_ft_in1k` (timm). The speed regressor itself is trained from scratch in the notebook. Changes
from the research code:
- the head has 1 output instead of 3. The two auxiliary outputs had loss weight 0 and never affected
  output 0;
- the unused flow-CNN, CV and attention-pooling code paths are dropped.

The notebook writes to `runs/nb/` and reuses its checkpoints and caches when re-run. The Testing labels
are read only in its last section, after the test predictions are written and hashed.

**Status.** Not yet executed: it was written in a cloud session that has neither the dataset nor a GPU.
It was checked statically only (it parses, and no name is undefined). The first full run (≈ 3 GPU-h)
is the real test.

**Test evaluations.** Running the notebook's last section scores freshly trained members of the same
recipe (new GPU non-determinism and loader order). That number is a reproduction run of the
pre-registered recipe, not a new model chosen on test. The project's result stays 021 (0.316 m/s);
a reproduction is reported next to it, never in its place.

**Deliverables.** `scripts/build_deliverables.sh` writes into `deliverables/`:
- the 3-slide deck (`make_slides.py`);
- the code transcript PDF: the executed notebook with its outputs (`export_docs.py`);
- the notebook itself;
- this log as PDF.

Without `runs/nb/final` the deck takes its numbers from `deliverables/test_metrics_log021.json`
(the numbers of 021) and shows labelled placeholders for the three data figures.

**Validation evaluations: 18. Test evaluations: 1.**

## 023 | 2026-10-27 14:33 +07 | Notebook: the BEV cache can be downloaded instead of built

**Why.** Building the BEV cache inside the notebook was too slow in practice. It decodes 91,200
full-resolution JPEGs and samples 25 points per cell, and the RAFT vanishing points run before it.

**What.** The notebook's section 4 now takes the cache from the first source that applies:
1. a finished cache in `runs/nb/cache/`;
2. `BEV_URL`. This can be a Hugging Face dataset repo (`hf://user/repo`), a Google Drive link
   (needs gdown), a direct URL, or a local `.u8` / `.u8.gz`. The notebook downloads, unpacks and
   checks the size (frames x 196 x 240) and, if `BEV_SHA256` is set, the sha256;
3. otherwise the build as in 022.

RAFT is downloaded and run only in case 3. `scripts/package_bev.py` gzips a finished cache and
prints its sha256. It takes the research cache `cache/bev_240x196_ss5.u8` by default if the
notebook has not built one; its frame order is the same. It can also upload the packed file to a
Hugging Face dataset repo. The downloaded cache is the same input the members of 018 were trained
on, so nothing in the recipe changes.

**Checks (no dataset here).** On a 10-frame random file, pack → fetch reproduced it byte for byte
for every source tested:
- an HTTP URL (local server);
- a local `.gz`;
- a local `.u8` (linked, not copied).

A wrong sha256 and a wrong frame count were both rejected. The Hugging Face and Google Drive
branches are untested: there is no account or package in this session.

**Validation evaluations: 18. Test evaluations: 1.**

## 024 | 2026-10-27 16:30 +07 | Notebook executed with the research models (inference only): test RMSE 0.3156 m/s reproduced

**What.** New cell 1b links the research BEV cache and converts the trained research checkpoints to the
notebook's 1-output head (output 0 = speed; outputs 1-2 had loss weight 0): `final_ep8_s{0..4}` (018) as
`final_s{0..4}`, and `e019_train` (016, Training only, 4 epochs) as the validation model. Nothing was trained.
The cache's frame order was checked against the research manifest (91,200 rows, same split/segment/frame order).
Run: `jupyter nbconvert --execute --inplace speed_prediction.ipynb` on GPU 1.

**Numbers.** Validation (e019_train): raw 0.516, SG 241 0.334 m/s, as in 016. Test: **0.3156 m/s = 1.136 km/h**,
raw 0.458, bias −0.008, every per-segment RMSE within 0.001 of 021. The prediction file's sha256 differs from 018
(`efbeea76…` vs `6e4a4e6e…`) because the notebook writes different columns; the predictions are the same models'.

**Conclusion.** The notebook reproduces 021 from the pre-registered members. This is the same evaluation re-read,
not a new model chosen on test. The code transcript (3.1) now shows the core sections' code with their outputs;
the deck (3.2) uses this run's figures.

**Validation evaluations: 18. Test evaluations: 1 (021; this run re-scores the same members).**
