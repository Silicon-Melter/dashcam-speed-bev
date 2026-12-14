# Prior art: the comma.ai speed challenge and speed prediction on comma2k19

Research angle `prior-art-comma`. Collected 18 Oct 2026 during the literature sweep; confidence per finding as stated.

## Findings

- **The official comma.ai speed challenge gives a 20,400-frame train video and a 10,798-frame test video, both at 20 fps, scored by MSE. Thresholds: MSE <10 'good', <5 'better', <3 'heart'. The repo is deprecated and publishes no baseline, leaderboard or test labels. Its issues page has no thread with scores. The README itself does not state resolution or label units (third-party repos and the CS229 report say 640x480 and m/s).**
  - Evidence: Fetched the README: 'MSE <10 is good. <5 is better. <3 is heart.' 20,400 train frames and 10,798 test frames at 20 fps. Deliverable is test.txt emailed to comma. The 7 closed issues are about units, licence and broken files.
  - Source: https://github.com/commaai/speedchallenge
  - Confidence: high
- **No official comma-scored hidden-test result could be found. Test labels were never published, and repos that report 'test' MSE do not say how it was computed. The often-repeated claim that comma's own model scored about 4 MSE is secondhand and could not be verified (the Medium page returned 403).**
  - Evidence: rey-allan says test MSE cannot be reported because test speeds are not available. leoadberg reports test MSE 13 and trillhause test MSE 3.5, but neither says who scored them. A search snippet of the UCLA DataRes Medium post says comma achieved about 4 MSE.
  - Source: https://github.com/rey-allan/commaai-speed-challenge ; https://github.com/leoadberg/speedchallenge ; https://github.com/trillhause/deeps ; https://ucladatares.medium.com/predicting-speed-from-video-frames-dissecting-the-comma-ai-challenge-5da697b55886
  - Confidence: medium
- **The most common approach is dense Farneback optical flow between consecutive frames, encoded as HSV to RGB or as 2-channel (dx,dy), fed to a small CNN or an NVIDIA PilotNet-style CNN (e.g. a 66x220 input) and regressed with MSE loss. Several authors report that raw RGB frames or frame differences work worse than flow.**
  - Evidence: JonathanCMitchell: Farneback flow converted HSV to RGB, 66x220x3 input, NVIDIA CNN with ELU, MSE about 5.6 (the 5-channel angle+magnitude variant stayed near 20), and 'raw RGB difference too noisy'. ryanchesler: an extra raw-image branch hurt, so flow only was kept. MahimanaGIT: a 2D CNN on flow beat a 3D CNN on raw frames. CS231n KITTI report: flow and flow+object-mask inputs had much lower validation MSE than RGB-only.
  - Source: https://github.com/JonathanCMitchell/speedChallenge ; https://github.com/ryanchesler/comma-speed-challenge ; https://github.com/MahimanaGIT/SpeedPrediction_Comma.AI ; https://cs231n.stanford.edu/reports/2017/pdfs/625.pdf
  - Confidence: medium
- **The very low validation MSEs reported on the comma challenge (0.18 to 1.4) mostly come from random or unspecified splits of a single 17-minute video, so they almost certainly leak through temporally adjacent frames. They are not comparable to held-out results.**
  - Evidence: MahimanaGIT val MSE 0.18 with an unspecified split (flipped copies may also straddle the split). satyenrajpal 90/10 split, val 1.089 vs train 4.4575 (val below train is a leakage signature). SatyamGaba 70/30 split, val about 0.45 vs train about 2.5. CS229 Stanford project shuffled frame pairs randomly before an 80/20 split and got 91% accuracy with 4-mph buckets.
  - Source: https://github.com/MahimanaGIT/SpeedPrediction_Comma.AI ; https://github.com/satyenrajpal/speed-prediction-challenge ; https://github.com/SatyamGaba/speed_estimate_optflow_cnn ; https://cs229.stanford.edu/proj2017/final-reports/5244226.pdf
  - Confidence: high
- **There is direct experimental evidence that shuffling before splitting inflates validation scores. In the CS231n KITTI project, shuffled splits gave validation loss far below training loss, while direct (unshuffled, per-video) splits put validation at or above training. The authors call shuffling 'an incorrect sampling approach'.**
  - Evidence: Fig. 13 and Section 5.5: 'majority of red dots [shuffle before split] are below the y = x line... higher chance of validation data coming from the same video... This is thus an incorrect sampling approach'.
  - Source: https://cs231n.stanford.edu/reports/2017/pdfs/625.pdf
  - Confidence: high
- **Results on honest, time-separated splits of the comma challenge are much worse than leaky ones: MSE roughly 5 to 9 (m/s)^2, i.e. RMSE about 2.2 to 3 m/s. One self-reported out-of-video test result (classical CV) was MSE 13.**
  - Evidence: ryanchesler explicitly rejected shuffled splits. An unshuffled 80/20 split gave a misleading 1.56 because the last 20% is slow driving. Final unshuffled K-fold gave MSE 5.06 on comma data and 8.25 on his custom data. ttrine used 10 contiguous held-out regions and got best val MSE 9.15. diggs1711 used a chronological 80/20 split with Xception+LSTM and got about 8 to 9. leoadberg reports train MSE 1 (no validation set) and test 13.
  - Source: https://github.com/ryanchesler/comma-speed-challenge ; https://github.com/ttrine/speed ; https://github.com/diggs1711/comma-ai-speed-challenge ; https://github.com/leoadberg/speedchallenge
  - Confidence: medium
- **The best credible blocked-CV result found is BelixRogner: an R(2+1)D-18 video model (r2plus1d_18) on cropped 96x96 clips, with 5 clip-blocked train/val splits (50 clips, every 5th clip held out). Average val MSE was about 0.3 (m/s)^2, i.e. RMSE about 0.55 m/s, per model without ensembling. For test they averaged 5 models and applied a 100-frame moving average. The author also hard-set test frames 1130 to 1618 to 0 because the model could not handle cross traffic while stopped (a manual test-time hack).**
  - Evidence: README: crop rows 260 to 360 x 640, resize 96x96, normalise. Augmentations: use every 2nd frame with doubled velocity target, horizontal flip, repeat one frame n times with target 0. Validation: 'about 0.3 MSE on average'. Edge case: sideways traffic while stationary not learned.
  - Source: https://github.com/BelixRogner/SpeedChallenge
  - Confidence: medium
- **3D-CNN and recurrent approaches have been tried. C3D pretrained on Sports-1M with a 16-frame window reached val MSE 3.1 mph^2 (RMSE about 0.79 m/s; split unspecified) on comma data, but 23.28 mph^2 (RMSE about 2.16 m/s) cross-dataset on Udacity, with errors concentrated at turns and around moving vehicles. Separately, an AlexNet+LSTM ensemble over time-shifted datasets was used (no score given), while a MiniC3D plateaued at val loss about 20.**
  - Evidence: experiencor README: 'final mean squared error on validation set is 3.1 (mile/hour)^2' and Udacity 23.28. 'Moving objects such as vehicles confuses the speed prediction.' sailfish009/keon speed: 200x66 crop, imgaug brightness augmentation, SGD generalised better than Adam.
  - Source: https://github.com/experiencor/speed-prediction ; https://github.com/sailfish009/speed
  - Confidence: medium
- **Preprocessing that mattered in prior work:
- Crop out sky and hood or dashboard (e.g. rows 260 to 360 of 480, or a 100x440 crop).
- Resize small (66x200/66x220, 96x96, 100x100).
- Use brightness or saturation augmentation applied identically to both frames of a pair.
- Use horizontal flips with an unchanged target. MahimanaGIT says flipping 'played significant role' in lowering val loss.
- Smooth predictions temporally (rolling mean).**
  - Evidence: Voof: crop most of the sky and hood, scale saturation of both frames by the same random factor because illumination changes 'severely' hurt performance. diggs1711: 480x640 cropped to 100x440. BelixRogner: crop plus flip plus 100-frame moving average. ryanchesler: rolling-mean smoothing.
  - Source: https://github.com/antoninodimaggio/Voof ; https://github.com/diggs1711/comma-ai-speed-challenge ; https://github.com/BelixRogner/SpeedChallenge ; https://github.com/MahimanaGIT/SpeedPrediction_Comma.AI ; https://github.com/ryanchesler/comma-speed-challenge
  - Confidence: medium
- **Typical failure modes:
- Stopped ego vehicle with cross traffic: predicts non-zero speed (MHI approach; BelixRogner; leoadberg; diggs1711 predicts about 4 to 6 instead of 0 at stops).
- Moving vehicles and lead cars confuse flow-based speed.
- Turns and sharp curves are under-represented in training.
- Lighting and illumination changes.
- Domain or distribution shift between train and test videos: the comma train video goes highway then residential, and the test has scenes absent from training.
- Imbalance: few acceleration or deceleration examples.
- BatchNorm instabilities (erratic spikes, predictions in the thousands or negative).**
  - Evidence: rey-allan: MHI has no direction, so a stopped car with crossing traffic gives wrong speeds. leoadberg: turns and cross traffic while stopped. experiencor: turns and moving objects. ryanchesler: BN spikes and imbalance. sailfish009: test has roads without clear lanes. Voof: 'does not generalize well' to a second comma video.
  - Source: https://github.com/rey-allan/commaai-speed-challenge ; https://github.com/leoadberg/speedchallenge ; https://github.com/experiencor/speed-prediction ; https://github.com/ryanchesler/comma-speed-challenge ; https://github.com/antoninodimaggio/Voof
  - Confidence: medium
- **A saliency analysis showed a frame-pair CNN attending to lane markings and also to the hood, dashboard and top of the windshield. The authors attribute this to camera shake growing with speed. Vibration is a speed cue that may not transfer across cars or mounts.**
  - Evidence: CS229 report Section VI: network 'learned to focus on the white lines... also focuses on the hood of the car, the dashboard, and the top of the windshield... the car itself shakes more at higher speeds'. Its 91% bucket accuracy came from a randomly shuffled split, so it is leaky.
  - Source: https://cs229.stanford.edu/proj2017/final-reports/5244226.pdf
  - Confidence: high
- **Geometric baseline on KITTI: speed is proportional to mean optical-flow magnitude over mean disparity, with one global scale factor and a 25-frame smoothing window. Best RMSE was 0.977 m/s (PWC-Net + MonoDepth, full frame, with turn compensation). Flow-only RMSE was 2.472 m/s with PWC-Net and 2.921 m/s with FlowNet2. Adding depth helps and smaller crops hurt. Moving traffic causes over- or underestimation.**
  - Evidence: ar5iv Tables 6 and 7: flow only PWC 2.472, FlowNet2 2.921. PWC+MonoDepth 1.178 full frame, 0.977 with turn compensation. 15 KITTI 2011_09_26 drives where the car is mostly moving. The scale factor was fitted across recordings (no learned regressor and no held-out drive split described).
  - Source: https://ar5iv.labs.arxiv.org/html/1907.06989
  - Confidence: high
- **3D CNN with masked attention (3DCMA; grayscale 64x64 frames plus a YOLOP lane-mask channel) gave test RMSE 1.297 on nuImages (13 frames at 2 Hz) and 3.290 on KITTI (10 frames at 10 Hz). A 3D-CNN without the mask gave 1.698 and 4.437, and ViViT gave 1.782 and 5.024. Cross-dataset (train nuImages, test KITTI) RMSE was 5.880. Units are not stated, likely m/s. Data only go up to about 20 m/s. A search snippet quoted different numbers (nuImages RMSE 1.1358, KITTI 1.9542), possibly from a later version; that could not be verified.**
  - Evidence: arXiv HTML v1 results table. The paper notes the domain gap and that the data reach only about 20 m/s, a limitation for highway driving.
  - Source: https://arxiv.org/html/2212.05432v1
  - Confidence: medium
- **A CS231n KITTI project compared Farneback flow, object masks and RGB inputs with baseline CNN, AlexNet and ResNet-17, using per-video splits (16 train, 7 val, 1 test video). Best test MSE for forward speed was 6.832 (m/s)^2, i.e. RMSE 2.61 m/s, about 13% error. Overall val MSE was 3.536 and test MSE 7.21 (sum of three targets). The large ResNet overfit, and downsampling the flow (100x300 averaging) regularised it.**
  - Evidence: Table 1: train 4.596, val 3.536, test 7.21. Table 2: forward speed 6.832. 'A test MSE of 6.832 for forward speed translates to an average difference of 2.61 m/s.'
  - Source: https://cs231n.stanford.edu/reports/2017/pdfs/625.pdf
  - Confidence: high
- **No paper or repo was found that reports ego-speed RMSE on comma2k19. comma2k19 has been used for trajectory prediction (OP-Deepdive / openpilot Supercombo reimplementation, 80/20 split, trajectory errors in metres) and for steering-angle uncertainty (arXiv 2110.01050), but not for speed benchmarks.**
  - Evidence: OP-Deepdive: comma2k19 '80% as the training set, and the rest 20% as the validation set'. Inputs are two consecutive frames, perspective-warped to 128x256 (Supercombo uses 2x6-channel YUV, 12x128x256). It predicts the trajectory only, not speed. 2110.01050 predicts steering only. Several targeted searches for 'comma2k19 speed RMSE' returned nothing.
  - Source: https://ar5iv.labs.arxiv.org/html/2206.08176 ; https://arxiv.org/abs/2110.01050 ; https://arxiv.org/abs/1812.05752
  - Confidence: medium
- **comma2k19 details relevant to the assignment:
- 33 h of driving on CA-280 in 2019 one-minute segments.
- Two vehicles: chunks 1 to 2 are a RAV4 (dongle b0c9d2329ad1606b), chunks 3 to 10 a Civic (dongle 99c94dc769b5d96e).
- car_speed is from CAN in m/s. Wheel speeds and radar are also available.
- global_pos includes frame_velocities (ECEF, m/s) and orientations from a tightly coupled INS/GNSS/Vision fusion.
If the assignment's val/test segments come from a different vehicle than most training segments, camera height, mount, hood visibility and vibration all change. That is a domain shift for any learned scale.**
  - Evidence: comma2k19 README: chunk to vehicle mapping, field units, frame_velocities in ECEF.
  - Source: https://github.com/commaai/comma2k19
  - Confidence: high
- **torchvision ships pretrained RAFT (raft_large: 5.26M params, 211 GFLOPs, min input 128x128). Weights include C_T_SKHT_K_V2, fine-tuned on KittiFlow (KITTI Fl-all 5.19 test). It is usable as a frozen flow front-end without extra installs. The Mehrab-Kalantari repo used RAFT plus ResNet18/EfficientNet on the comma challenge but reports no numbers. Voof used PWC-Net (Sintel-pretrained) vs Farneback with no numeric results given.**
  - Evidence: torchvision raft_large docs weight table. Mehrab-Kalantari README. Voof README.
  - Source: https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.optical_flow.raft_large.html ; https://github.com/Mehrab-Kalantari/Vehicle-Speed-Estimation ; https://github.com/antoninodimaggio/Voof
  - Confidence: high
- **Drive360 (ICCV 2019 Learning to Drive challenge) is a related speed-prediction benchmark, but it is not comparable. It predicts speed 1 s into the future at 10 Hz, test chapters are sampled randomly, and canSpeed units are not stated. The winning ensemble's speed MSE was 4.543 (units unknown).**
  - Evidence: Winning paper Table 3: ensemble speed MSE 4.543, single models 5.3 to 6.7. Input is the current frame plus the frame 0.4 s earlier, with a ResNet + map + LSTM. The AIcrowd page says targets are shifted 1 s ahead.
  - Source: https://ar5iv.labs.arxiv.org/html/1910.10318 ; https://www.aicrowd.com/challenges/iccv-2019-learning-to-drive-challenge
  - Confidence: medium
- **The ISPRS 2020 'Accurate vehicle speed estimation from monocular camera footage' paper (0.625 m/s RMSE), which search engines surface for dashcam speed, is a fixed roadside DSLR traffic-monitoring method (YOLOv2+SORT+homography). It is not ego-speed from a dashcam and is irrelevant to this task.**
  - Evidence: Read the paper: 'vehicle speeds are estimated semi-automatically via fixed DSLR camera'. Average RMSE 0.625 m/s over 4 slow urban passes (0.4 to 5 m/s).
  - Source: https://pdfs.semanticscholar.org/b765/2ef46c06fa4d88a65f3dcd7b5459a11357fc.pdf
  - Confidence: high

## Numbers

| What | Value | Source |
|---|---|---|
| comma speed challenge train video length | 20,400 frames at 20 fps (17 min) | https://github.com/commaai/speedchallenge |
| comma speed challenge test video length | 10,798 frames at 20 fps (about 9 min) | https://github.com/commaai/speedchallenge |
| comma challenge thresholds (good / better / heart) | MSE <10 / <5 / <3 (m/s)^2 = RMSE <3.16 / <2.24 / <1.73 m/s | https://github.com/commaai/speedchallenge |
| Assignment goal expressed as MSE | RMSE 0.5 m/s = MSE 0.25 (m/s)^2 (1.8 km/h); 12x lower MSE than comma's 'heart' threshold | derived from the task statement and https://github.com/commaai/speedchallenge |
| comma's own model score (claimed) | about 4 MSE (m/s)^2, about 2.0 m/s RMSE (unverified, secondhand) | https://ucladatares.medium.com/predicting-speed-from-video-frames-dissecting-the-comma-ai-challenge-5da697b55886 |
| ryanchesler unshuffled K-fold MSE, comma data | 5.06 (m/s)^2, RMSE 2.25 m/s | https://github.com/ryanchesler/comma-speed-challenge |
| ryanchesler unshuffled K-fold MSE, custom data | 8.25 (m/s)^2, RMSE 2.87 m/s | https://github.com/ryanchesler/comma-speed-challenge |
| ryanchesler unshuffled 80/20 MSE (biased by slow final 20%) | 1.56 (m/s)^2, RMSE 1.25 m/s | https://github.com/ryanchesler/comma-speed-challenge |
| ttrine best val MSE (10 contiguous held-out regions) | 9.15 (m/s)^2, RMSE 3.02 m/s | https://github.com/ttrine/speed |
| diggs1711 Xception+TimeDistributed+LSTM MSE (chronological split for baseline) | about 8 to 9 (m/s)^2, RMSE about 2.9 m/s | https://github.com/diggs1711/comma-ai-speed-challenge |
| BelixRogner R(2+1)D-18 blocked 5-fold val MSE (per model) | about 0.3 (m/s)^2, RMSE about 0.55 m/s | https://github.com/BelixRogner/SpeedChallenge |
| BelixRogner test-time smoothing window | moving average of 100 frames (5 s), 5-model ensemble | https://github.com/BelixRogner/SpeedChallenge |
| MahimanaGIT 2D CNN on Farneback flow val / train MSE (split unspecified) | 0.18 / 0.05 (m/s)^2, RMSE 0.42 / 0.22 m/s | https://github.com/MahimanaGIT/SpeedPrediction_Comma.AI |
| satyenrajpal 90/10 split val / train MSE | 1.089 / 4.4575 (m/s)^2, RMSE 1.04 / 2.11 m/s | https://github.com/satyenrajpal/speed-prediction-challenge |
| SatyamGaba 70/30 split val / train MSE | about 0.45 / about 2.5 (m/s)^2, RMSE about 0.67 / about 1.58 m/s | https://github.com/SatyamGaba/speed_estimate_optflow_cnn |
| trillhause/deeps train / val / test MSE (test scorer unknown) | 3.48 / 1.4 / 3.5 (m/s)^2, RMSE 1.87 / 1.18 / 1.87 m/s | https://github.com/trillhause/deeps |
| JonathanCMitchell NVIDIA CNN on HSV-flow MSE (best weights / earlier / 5-channel variant) | about 5.6 / about 10 / about 20 (m/s)^2, RMSE 2.37 / 3.16 / 4.47 m/s | https://github.com/JonathanCMitchell/speedChallenge |
| rey-allan Motion History Image + ResNet-18 dev MSE (random split) | about 5.22 (m/s)^2, RMSE 2.28 m/s | https://github.com/rey-allan/commaai-speed-challenge |
| leoadberg classical CV (Sobel + correlation sweep) train / test MSE | 1 / 13 (m/s)^2, RMSE 1.0 / 3.61 m/s | https://github.com/leoadberg/speedchallenge |
| experiencor C3D val MSE (comma) / cross-dataset Udacity MSE | 3.1 mph^2 (RMSE 1.76 mph = 0.79 m/s) / 23.28 (RMSE 4.82 mph = 2.16 m/s, units assumed mph^2) | https://github.com/experiencor/speed-prediction |
| Omar Husain NVIDIA CNN on flow MSE (split unknown) | <2.0 after 4 epochs, RMSE <1.41 m/s; simple CNN on background subtraction 19.37 | https://www.linkedin.com/pulse/computer-vision-speed-challenge-omar-husain |
| CS229 bucketed classification accuracy (random shuffled 80/20, leaky) | 91% with 4 mph buckets, 15 classes, 224x224 input | https://cs229.stanford.edu/proj2017/final-reports/5244226.pdf |
| CS231n KITTI forward-speed test MSE (held-out video) | 6.832 (m/s)^2, RMSE 2.61 m/s (about 13% error) | https://cs231n.stanford.edu/reports/2017/pdfs/625.pdf |
| KITTI flow+depth geometric speed RMSE (best: PWC-Net + MonoDepth + turn compensation) | 0.977 m/s | https://ar5iv.labs.arxiv.org/html/1907.06989 |
| KITTI flow-only speed RMSE (PWC-Net / FlowNet2, cropG) | 2.472 / 2.921 m/s | https://ar5iv.labs.arxiv.org/html/1907.06989 |
| 3DCMA test RMSE nuImages / KITTI (v1, units likely m/s) | 1.297 / 3.290 (MAE 0.974 / 2.528) | https://arxiv.org/html/2212.05432v1 |
| 3DCMA cross-dataset RMSE (train nuImages, test KITTI) | 5.880 (ViViT 7.420) | https://arxiv.org/html/2212.05432v1 |
| OP-Deepdive on comma2k19 trajectory error, 0 to 10 m range | 0.451 m (Supercombo 0.4396 m) | https://ar5iv.labs.arxiv.org/html/2206.08176 |
| comma2k19 size | over 33 h, 2019 one-minute segments, about 100 GB, 10 chunks; RAV4 = chunks 1 to 2, Civic = chunks 3 to 10 | https://github.com/commaai/comma2k19 |
| torchvision RAFT-large | 5,257,536 params; 211.01 GFLOPs; min input 128x128; C_T_SKHT_K_V2 KITTI Fl-all 5.19 (test) | https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.optical_flow.raft_large.html |
| Drive360 winning ensemble speed MSE (1 s-ahead prediction, units unstated) | 4.543 | https://ar5iv.labs.arxiv.org/html/1910.10318 |

## Recommendations

- Validate only at segment level. The given 8 val segments, from a different drive, are the right proxy. Never report random-frame splits. Prior art shows they inflate scores 5 to 20x in MSE (e.g. 0.18 to 1.4 leaky vs 5 to 9 blocked on the comma challenge). For CV inside train, use blocked K-fold by whole 60 s segment, ideally grouped by route.
- Calibrate expectations. Honest held-out results in prior art are about 1 to 3 m/s RMSE. The best credible blocked-CV figure is about 0.55 m/s (BelixRogner, video CNN plus heavy smoothing). The 0.5 m/s target is ambitious. It probably needs the advantages this dataset has over the speedchallenge: 3.5x more frames, a single highway route, and offline access to whole segments.
- Exploit offline evaluation with strong temporal smoothing. Speed is physically smooth: |a| is usually <3 m/s^2, i.e. <0.15 m/s per frame at 20 fps. Apply a bidirectional filter, Kalman/RTS smoother or 1D temporal conv/GRU over the per-frame predictions of the whole 1200-frame segment. Prior art used 100-frame moving averages and ensembles; a smoother tied to an acceleration prior should beat a plain moving average and preserve braking events.
- Use motion inputs, not single frames: frame pairs or stacks at several temporal gaps (e.g. t-1, t-2, t-4), or a frozen pretrained flow front-end. torchvision raft_small/raft_large with KITTI-finetuned weights is available without modifying the env. Feed flow (dx, dy, optionally magnitude) on a road-region crop to a small CNN or a pretrained backbone with modified input stem. As an alternative, try a video model such as R(2+1)D-18 on cropped, downsized clips. It gave the best credible blocked result.
- Preprocessing:
- Crop out sky and hood or dashboard. The hood can leak vibration cues that may not transfer across vehicles.
- Downscale; prior art used about 66 to 128 px tall road crops. Keep enough vertical resolution for lane-dash motion, since high speed is the regime here, with mean 80 km/h and max 152 km/h.
- Augmentations:
- Horizontal flip with the target unchanged.
- Brightness, contrast and saturation jitter applied identically to all frames in a sample.
- Temporal-stride augmentation: sample frames k apart and multiply the target by k, which synthesises higher apparent speeds. Clamp to a plausible range.
- Duplicated-frame samples with target 0 for stopped states.
- Use the auxiliary CSV columns as multi-task targets during training only. Candidates: wheel speeds, acceleration_forward, gyro, and speed derived from frame_positions_ecef differences. Also consider predicting per-frame displacement or acceleration so the temporal smoother has a consistent derivative signal.
- Check whether val/test segments come from a different vehicle (comma2k19 has a RAV4 in chunks 1 to 2 and a Civic in chunks 3 to 10) or a different camera mount. If so, the learned flow-to-speed scale (camera height, pitch, focal) may shift. Mitigate with:
- crop and perspective normalisation (e.g. a warp to a road-plane or bird's-eye view, as in leoadberg and OP-Deepdive);
- avoiding hood and vibration features;
- per-segment diagnostics of bias vs speed.
- Test the known failure modes explicitly on val:
- stops with cross traffic or moving lead cars (masking vehicles or lane-focused attention helped 3DCMA by 23 to 25%);
- lead car filling the view;
- curves;
- lighting changes and shadows;
- the 0 km/h regime.
Consider a stop classifier or a minimum-speed clamp plus the smoother for stationary stretches.
- Avoid BatchNorm pitfalls reported in prior art (erratic spikes when fine-tuning on small, correlated batches). Use frozen BN or GroupNorm/LayerNorm, or make sure batches mix many segments.
- Ensembles of models trained on different folds or time shifts consistently helped in prior art (BelixRogner 5 models, sailfish009 3 time-shifted AlexLSTM models, Drive360 winner: ensemble 4.543 vs best single 5.316).

## Open questions

- No official comma-scored hidden-test MSE was found for any speedchallenge entry, and comma's own score (~4 MSE) is unverified. Did comma ever publish a leaderboard or baseline?
- How were the test MSEs reported by trillhause (3.5) and leoadberg (13) computed, given that test labels were never released? Voof claims to have 'acquired' a second labelled comma video.
- Are the assignment's val/test segments from the Civic or the RAV4, and is the camera mount or calibration the same as in the training segments? This determines how much flow-to-speed scale transfer matters.
- 3DCMA numbers conflict between arXiv v1 (nuImages RMSE 1.297, KITTI 3.290) and a search-engine snippet (1.1358, 1.9542). A later journal version may exist; not verified.
- No published speed RMSE on comma2k19 exists, so there is no direct external benchmark for the 0.5 m/s goal on this data.
- BelixRogner's ~0.3 MSE comes from blocked splits with only 50 clips. Boundary leakage between adjacent clips is not ruled out, and no gap was described.
- The Voof blog post with numeric Farneback vs PWC-Net results (antoninodimaggio.com) returned 404; the archive was not reachable.
- The UCLA DataRes Medium write-up and the selfouly Medium EfficientNet write-up returned 403, so their numbers and methods are unverified.

## Sources

- https://github.com/commaai/speedchallenge
- https://github.com/commaai/speedchallenge/issues?q=is%3Aissue
- https://github.com/commaai/comma2k19
- https://arxiv.org/abs/1812.05752
- https://github.com/ryanchesler/comma-speed-challenge
- https://github.com/JonathanCMitchell/speedChallenge
- https://github.com/MahimanaGIT/SpeedPrediction_Comma.AI
- https://github.com/djnugent/SpeedNet
- https://github.com/trillhause/deeps
- https://github.com/satyenrajpal/speed-prediction-challenge
- https://github.com/SatyamGaba/speed_estimate_optflow_cnn
- https://github.com/rey-allan/commaai-speed-challenge
- https://github.com/BelixRogner/SpeedChallenge
- https://github.com/leoadberg/speedchallenge
- https://github.com/diggs1711/comma-ai-speed-challenge
- https://github.com/ttrine/speed
- https://github.com/sailfish009/speed
- https://github.com/Tloru/CommaSpeedChallenge
- https://github.com/experiencor/speed-prediction
- https://github.com/antoninodimaggio/Voof
- https://github.com/jizzel/speed-prediction
- https://github.com/Mehrab-Kalantari/Vehicle-Speed-Estimation
- https://github.com/dlpbc/comma.ai-speed-challenge
- https://github.com/naveenrc/SpeedChallenge
- https://github.com/hmku/comma-ai
- https://www.linkedin.com/pulse/computer-vision-speed-challenge-omar-husain
- https://ucladatares.medium.com/predicting-speed-from-video-frames-dissecting-the-comma-ai-challenge-5da697b55886
- https://cs229.stanford.edu/proj2017/final-reports/5244226.pdf
- https://cs231n.stanford.edu/reports/2017/pdfs/625.pdf
- https://arxiv.org/html/2212.05432v1
- https://ar5iv.labs.arxiv.org/html/1907.06989
- https://arxiv.org/abs/2005.01632
- https://ar5iv.labs.arxiv.org/html/2206.08176
- https://arxiv.org/abs/2110.01050
- https://ar5iv.labs.arxiv.org/html/1910.10318
- https://www.aicrowd.com/challenges/iccv-2019-learning-to-drive-challenge
- https://pdfs.semanticscholar.org/b765/2ef46c06fa4d88a65f3dcd7b5459a11357fc.pdf
- https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.optical_flow.raft_large.html
