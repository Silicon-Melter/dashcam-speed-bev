# Direct prior art on comma2k19 ego-speed: saethrej/ego-speed-estimation report and the Bandari & Nair baseline

Research angle `gap-0`. Collected 18 Oct 2026 during the literature sweep; confidence per finding as stated.

## Findings

- **The saethrej/ego-speed-estimation report (Raffl, Saethre, Schläpfer, ETH Zurich 3D Vision course project, 2022) is a real ego-speed regression benchmark on comma2k19. Its best model, a Dual-CNN-LSTM fed Farneback optical flow plus a grayscale frame, reaches test RMSE 3.12 m/s (11.2 km/h). The baseline (a re-implementation of Bandari & Nair's CNN-LSTM) gets 5.09 m/s.**
  - Evidence: Table 1 of report.pdf, read in full via pdftotext. Abstract: 'Our proposed Dual-CNN-LSTM model improves on previous work by reducing the RMSE by 38.7% on the comma2k19 dataset'. Section 5.4: 'yields our best result with a RMSE of 3.12 m/s'.
  - Source: https://raw.githubusercontent.com/saethrej/ego-speed-estimation/main/deliverables/report.pdf
  - Confidence: high
- **The saethrej split is by comma2k19 chunk: train = chunks 1-6, val = chunks 7-8, test = chunks 9-10. The report calls this '60:20:20'. Per the comma2k19 README, chunks 1-2 are the RAV4 and chunks 3-10 the Civic. So training mixes RAV4 and Civic, while val and test are Civic only. This is a held-out segment/chunk split, not a random-frame split. Whether chunks are ordered by date (truly time-separated) could not be verified.**
  - Evidence: config/dataset_config/commai-ai.yaml (WebFetch summary): train chunks 1-6, val 7-8, test 9-10, sample_length 60, video_length 1200, day_only false. comma2k19 README: 'Chunks 1-2 of the dataset are of the RAV4 and the rest is the civic.' Report 4.2.1: 'We use a 60:20:20 split for training, validation and testing data'.
  - Source: https://github.com/saethrej/ego-speed-estimation/blob/main/config/dataset_config/commai-ai.yaml ; https://github.com/commaai/comma2k19
  - Confidence: high
- **Evaluation protocol: the test RMSE is NOT computed over all frames of the test segments. In both training and testing, each 1200-frame segment yields one random window of 60 consecutive frames. test_loop computes a sample-weighted mean MSE over the dataloader. The RMSE in the report is presumably the square root of that. The offset is drawn with np.random.randint and does not depend on mode; a global seed of 12345678 is set in default.yaml.**
  - Evidence: Report 4.2.1: 'we randomly sample 60 consecutive frames from every 1 minute video segment (1200 frames)'. commaAI.py: offset = np.random.randint(0, 48 - ceil(sample_length/25) - 1), speeds sliced [offset*25 : offset*25+sample_length], one dataset item per video directory. test_loop.py logs 'TEST LOSS (MSE)' with no sqrt in the code.
  - Source: https://raw.githubusercontent.com/saethrej/ego-speed-estimation/main/src/data_loader/datasets/commaAI.py ; https://raw.githubusercontent.com/saethrej/ego-speed-estimation/main/src/test_loop.py
  - Confidence: high
- **saethrej preprocessing: hevc is converted to mp4 with plain ffmpeg (no -r flag), so the container probably says 25 fps, but no frames are dropped. The code still treats 1200 frames as 48 s x 25. Crop is 'crop=iw:ih-400' (centre crop of 1164x874 to 1164x474, removing 200 px at top and bottom), then 'scale=290:-2' (about 290x118), crf 5. Labels come from processed_log CAN/speed (m/s), matched by nearest neighbour to np.linspace(0, 59.95, 1200), with no interpolation and without global_pose/frame_times.**
  - Evidence: scripts/convert_video.py: ffmpeg -i video.hevc video.mp4. scripts/compress_video.py: -vf 'crop=iw:ih-400,scale=290:-2' -crf 5. scripts/extract_velocities.py: nearest-neighbour match of CAN/speed to linspace(0, 59.95, 1200). Report 4.1.1: 'frames of size 290 x 118 pixels'.
  - Source: https://raw.githubusercontent.com/saethrej/ego-speed-estimation/main/scripts/compress_video.py ; https://raw.githubusercontent.com/saethrej/ego-speed-estimation/main/scripts/extract_velocities.py ; https://raw.githubusercontent.com/saethrej/ego-speed-estimation/main/scripts/convert_video.py
  - Confidence: high
- **Optical flow in saethrej is OpenCV Farneback on consecutive grayscale frames: cv.calcOpticalFlowFarneback(prvs, next, None, 0.5, 3, 15, 3, 5, 1.2, 0). The raw (dx, dy) 2-channel field is stacked with the grayscale frame, giving 3 channels; the depth variant adds a MiDaS-small depth channel, giving 4. There is no magnitude/angle conversion, although the report and a code comment claim one. Frame 0's flow is copied from frame 1. No input normalisation.**
  - Evidence: src/preprocessing/optical_flow.py, read via WebFetch. Report 3.2.1 cites Farneback [8] and OpenCV. Report 3.2.2 says the smallest MiDaS model was used, and the largest 'did not improve'.
  - Source: https://raw.githubusercontent.com/saethrej/ego-speed-estimation/main/src/preprocessing/optical_flow.py
  - Confidence: high
- **saethrej models are small CNNs trained from scratch with no pretrained backbone (limited by an 11 GB GPU). Bandari baseline: Conv5x5(16) + BN + AvgPool + ReLU, flattened to 130,416 features, a unidirectional LSTM(256), then FC 256 -> 256 -> 1. Improved CNN: 3 conv layers (k=5) with avg-pool, BN and ReLU. Dual-CNN-LSTM: shared Conv k=12 (16 channels), then a local branch (2x conv k=12) and a global branch (2x conv k=24), concatenated to 16,128 features, a unidirectional LSTM(64), then FC 64 -> 128 -> 1 with a final ReLU. 'Temporal smoothing' is a learned 1D convolution with kernel size 5 over the per-frame predictions. Loss is MSE with Adam (lr 0.0005), batch size 16, 60 epochs, at most about 6 GPU-hours per run.**
  - Evidence: src/models/dual_cnn_lstm.py and bandari_baseline.py (WebFetch summaries); config/default.yaml (seed 12345678, Dual CNN + LSTM, opticalflow_gray, 60 epochs, batch 16, Adam lr 0.0005); report sections 3.1, 3.4 and 4.2.1.
  - Source: https://raw.githubusercontent.com/saethrej/ego-speed-estimation/main/src/models/dual_cnn_lstm.py ; https://raw.githubusercontent.com/saethrej/ego-speed-estimation/main/src/models/bandari_baseline.py ; https://raw.githubusercontent.com/saethrej/ego-speed-estimation/main/config/default.yaml
  - Confidence: high
- **Input ablation on comma2k19 (saethrej): optical flow + grayscale beats RGB, and adding MiDaS depth always hurt. Flow alone without the image diverged (RMSE above 20 m/s). Improved CNN + 1D smoothing: RGB 4.50; flow+depth+gray 4.09; flow+gray 3.48 m/s. With an LSTM: flow+depth+gray 3.70 and flow+gray 3.27 m/s. Dual-CNN-LSTM: RGB 4.38, flow+depth+gray 3.44, flow+gray 3.12 m/s. The LSTM beat 1D-conv smoothing by 6.0-9.5%.**
  - Evidence: Report Table 1 rows 2-10 and section 5.2: 'the model performs better if the depth estimation is not included (4.09 vs 3.48). Contrary to our expectation, this is the case for every architecture.'
  - Source: https://raw.githubusercontent.com/saethrej/ego-speed-estimation/main/deliverables/report.pdf
  - Confidence: high
- **The saethrej results are weak calibration for a strong model. All models are tiny, trained from scratch on about 290x118 grayscale frames with classical Farneback flow, causal unidirectional LSTMs, and 60-frame windows. There is no bidirectional or full-segment smoothing and no pretrained backbone. The best 3.12 m/s is about 6x the 0.5 m/s goal. So these results neither show 0.5 m/s is unreachable nor that it is reachable.**
  - Evidence: Inference from architecture and protocol details above. Report 3.1: 'We did therefore not use pre-trained CNNs such as ResNet, VGG, or Xception.'
  - Source: https://raw.githubusercontent.com/saethrej/ego-speed-estimation/main/deliverables/report.pdf
  - Confidence: medium
- **Bandari & Nair 2021 (IPRECON, DOI 10.1109/IPRECON52453.2021.9640927, pp. 1-8, Kollam, India, 24 Sep 2021) does NOT use comma2k19. Per a later paper, it evaluates three CNN-LSTM variants on DBNet and the comma.ai speedchallenge dataset (the single 17-min train.mp4 at 20 fps, whose test labels are not public). Its abstract gives no numbers. The full text is closed access, and no RMSE/MSE values or split details could be retrieved, so its split cannot be classified as time-separated or random-frame. saethrej also says Bandari et al. implemented the Dual-CNN 'incorrectly'.**
  - Evidence: Crossref and Semantic Scholar metadata (openAccessPdf status CLOSED; abstract: three LSTM+CNN models, two benchmark datasets, 'good accuracy', no numbers). arXiv 2212.05432 section 2.1: 'The work performs evaluation on DBNet[8] and comma.ai speed challenge dataset[9]'; section 4.1 says neither dataset's test set is public. Direct IEEE Xplore fetches returned empty pages.
  - Source: https://ieeexplore.ieee.org/document/9640927/ ; https://api.semanticscholar.org/graph/v1/paper/DOI:10.1109/iprecon52453.2021.9640927 ; https://arxiv.org/pdf/2212.05432
  - Confidence: medium
- **Adjacent prior art (not comma2k19): Mathew & Khalid 2022, 3DCMA (3D-CNN with masked attention). They criticise prior work for missing splits and publish an explicit sequence-level KITTI split; nuImages uses its official split. RMSE/MAE are reported without explicit units, almost certainly m/s ('available only up to 20m/s'). These are low-speed urban datasets, so not directly comparable to highway speeds.**
  - Evidence: arXiv 2212.05432: Table 2 (nuImages): ViViT 1.782/1.326, 3DCMA 1.297/0.974. Table 3 (KITTI): ViViT 5.024/4.324, 3DCMA 3.290/2.528. Tables 4-5: 3D-CNN without masked attention 1.698/1.315 (nuImages) and 4.437/3.617 (KITTI). Table 6: nuImages-trained models tested on KITTI: ViViT 7.420/5.957, 3DCMA 5.880/4.694.
  - Source: https://arxiv.org/pdf/2212.05432
  - Confidence: high

## Numbers

| What | Value | Source |
|---|---|---|
| saethrej #1 Baseline CNN (Bandari) + LSTM, RGB, comma2k19 test (chunks 9-10) | RMSE 5.09 m/s = 18.32 km/h (MSE 25.9 (m/s)^2) | report.pdf Table 1 |
| saethrej #2 Dual-CNN + LSTM, RGB | RMSE 4.38 m/s = 15.77 km/h (MSE 19.2 (m/s)^2) | report.pdf Table 1 |
| saethrej #3 Improved CNN + 1D temporal smoothing, RGB | RMSE 4.50 m/s = 16.20 km/h | report.pdf Table 1 |
| saethrej #4 Improved CNN + smoothing, flow + MiDaS depth + gray | RMSE 4.09 m/s = 14.72 km/h | report.pdf Table 1 |
| saethrej #5 Improved CNN + smoothing, flow + gray | RMSE 3.48 m/s = 12.53 km/h | report.pdf Table 1 |
| saethrej #6 Improved CNN + smoothing, flow only | RMSE > 20 m/s = > 72 km/h | report.pdf Table 1 |
| saethrej #7 Improved CNN + LSTM, flow + depth + gray | RMSE 3.70 m/s = 13.32 km/h | report.pdf Table 1 |
| saethrej #8 Improved CNN + LSTM, flow + gray | RMSE 3.27 m/s = 11.77 km/h | report.pdf Table 1 |
| saethrej #9 Dual-CNN + LSTM, flow + depth + gray | RMSE 3.44 m/s = 12.38 km/h | report.pdf Table 1 |
| saethrej #10 Dual-CNN + LSTM, flow + gray (best) | RMSE 3.12 m/s = 11.23 km/h (MSE 9.73 (m/s)^2) | report.pdf Table 1 |
| saethrej relative gains | best vs baseline -38.7%; dual vs baseline CNN-LSTM -13.9%; LSTM vs smoothing -9.5% (with depth) and -6.0% (without depth); Dual-CNN vs Improved CNN -7.0% (with depth) and -4.5% (without depth) | report.pdf sections 5.1, 5.3, 5.4 |
| saethrej split | train chunks 1-6 (RAV4 1-2 + Civic 3-6), val 7-8 (Civic), test 9-10 (Civic); about 200 segments per chunk, so roughly 1200/400/400 segments (approximate, exact counts not verified) | config/dataset_config/commai-ai.yaml; comma2k19 README ('10 chunks of each about 200 minutes', 2019 segments total) |
| saethrej sampling | one random window of 60 consecutive frames (3 s at 20 fps) per 1200-frame segment, for both training and test | report.pdf 4.2.1; commaAI.py |
| saethrej input resolution | 1164x874 centre-cropped to 1164x474, resized to 290x118 px | scripts/compress_video.py; report 4.1.1 |
| saethrej Farneback parameters | pyr_scale 0.5, levels 3, winsize 15, iterations 3, poly_n 5, poly_sigma 1.2, flags 0 | src/preprocessing/optical_flow.py |
| saethrej training hyperparameters | Adam lr 5e-4, batch size 16, 60 epochs, MSE loss, at most about 6 GPU-hours per run, GPU at most 11 GB, seed 12345678 | config/default.yaml; report 4.2.1 |
| comma2k19 speed range stated by saethrej | 0 to 35 m/s (0 to 126 km/h) | report.pdf 4.1 |
| Gap between the assignment goal and saethrej's best | goal 0.5 m/s (1.8 km/h) vs 3.12 m/s (11.2 km/h): about 6.2x lower RMSE needed | derived |
| 3DCMA (Mathew & Khalid 2022) RMSE/MAE, units presumably m/s | nuImages 1.297/0.974 (= 4.67/3.51 km/h); KITTI 3.290/2.528 (= 11.84/9.10 km/h); ViViT on KITTI 5.024/4.324; cross-dataset (nuImages to KITTI) 3DCMA 5.880/4.694 | arXiv 2212.05432 Tables 2-6 |
| Bandari & Nair 2021 metrics | not retrievable (closed access; abstract has no numbers); datasets DBNet and comma.ai speedchallenge, not comma2k19 | https://ieeexplore.ieee.org/document/9640927/ ; arXiv 2212.05432 section 2.1 |

## Recommendations

- Treat 3.12 m/s (11.2 km/h) as the only published held-out-segment number on comma2k19. It comes from tiny from-scratch CNNs on 290x118 grayscale with Farneback flow and causal 60-frame LSTMs. It is a weak lower bar, not evidence that 0.5 m/s is unreachable.
- Direct evidence on input type from the same camera and route: give motion explicitly (flow + image beats RGB alone by about 1 m/s). Do not use flow alone without the image (it diverged). Monocular MiDaS depth hurt in every configuration, so drop depth as an input channel.
- Temporal context helped consistently (LSTM beat 1D smoothing by 6-9.5%). saethrej used only causal, unidirectional, 3-s windows. Because test inference is offline, use bidirectional or full-segment temporal models and non-causal smoothing over all 1200 frames, which saethrej never tried.
- saethrej crops 200 px off the top and bottom and downsizes 4x, losing road texture needed for fine flow. Higher input resolution, a pretrained backbone and learned flow (RAFT/PWC-style) are the obvious untested levers on this data.
- Report RMSE over ALL test frames per the assignment. saethrej scored one random 60-frame window per segment, so their number is not strictly comparable.
- Do not cite Bandari & Nair 2021 as a comma2k19 benchmark. It used DBNet and the comma.ai speedchallenge, with no numbers or splits retrievable.

## Open questions

- Are comma2k19 chunks 1-10 ordered by date? If yes, saethrej's 1-6 / 7-8 / 9-10 split is time-separated; this could not be verified.
- Exact number of segments in saethrej's train, val and test chunks (about 1200/400/400 assumed from 'about 200 minutes per chunk').
- Is the 3.12 m/s an RMSE on test chunks 9-10 or on validation? The report says 'testing' but the code only logs MSE, so the sqrt step and the split behind Table 1 are not visible in code.
- Bandari & Nair 2021 RMSE/MSE on DBNet and comma.ai speedchallenge, and their split. The paper is closed access and IEEE Xplore returned empty pages.
- Whether the assignment's 60/8/8-segment split from comma2k19 matches any chunk boundary used by saethrej (e.g. RAV4 vs Civic in train vs test).

## Sources

- https://raw.githubusercontent.com/saethrej/ego-speed-estimation/main/deliverables/report.pdf
- https://github.com/saethrej/ego-speed-estimation
- https://raw.githubusercontent.com/saethrej/ego-speed-estimation/main/config/default.yaml
- https://raw.githubusercontent.com/saethrej/ego-speed-estimation/main/config/dataset_config/commai-ai.yaml
- https://raw.githubusercontent.com/saethrej/ego-speed-estimation/main/src/data_loader/datasets/commaAI.py
- https://raw.githubusercontent.com/saethrej/ego-speed-estimation/main/src/test_loop.py
- https://raw.githubusercontent.com/saethrej/ego-speed-estimation/main/src/preprocessing/optical_flow.py
- https://raw.githubusercontent.com/saethrej/ego-speed-estimation/main/src/models/dual_cnn_lstm.py
- https://raw.githubusercontent.com/saethrej/ego-speed-estimation/main/src/models/bandari_baseline.py
- https://raw.githubusercontent.com/saethrej/ego-speed-estimation/main/scripts/convert_video.py
- https://raw.githubusercontent.com/saethrej/ego-speed-estimation/main/scripts/compress_video.py
- https://raw.githubusercontent.com/saethrej/ego-speed-estimation/main/scripts/extract_velocities.py
- https://github.com/commaai/comma2k19
- https://ieeexplore.ieee.org/document/9640927/
- https://api.crossref.org/works?query.bibliographic=An+End+to+End+Learning+based+Ego+Vehicle+Speed+Estimation+System&rows=2
- https://api.semanticscholar.org/graph/v1/paper/DOI:10.1109/iprecon52453.2021.9640927
- https://arxiv.org/pdf/2212.05432
