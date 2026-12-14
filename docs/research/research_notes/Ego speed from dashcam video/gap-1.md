# What setups actually achieved held-out ego-speed RMSE at or below 0.5 m/s, and what limits precision (sub-pixel flow accuracy on low-texture, JPEG-compressed highway road)

Research angle `gap-1`. Collected 18 Oct 2026 during the literature sweep; confidence per finding as stated.

## Findings

- **The Chalmers MSc thesis (Deng & Peng, 2023, done with Volvo Group/Volvo Trucks) reports 0.751 km/h RMSE (0.209 m/s) and 0.526 km/h MAE (0.146 m/s) for forward velocity. This is on a sunny-day 'basic test' video from a confidential Volvo Truck dataset, NOT a highway car dashcam. The test speed range is only about 0-40 km/h (0-11 m/s).**
  - Evidence: Table 5.2 (p.35): Depth-Projector forward MAE 0.526 km/h and RMSE 0.751 km/h; leftward MAE 0.171 km/h and RMSE 0.250 km/h. Sec 4.4.2 (p.24): the dataset is about 1500 h of truck video at 30 fps from a fisheye camera. The authors 'randomly chose nine videos as the training dataset, and another one video as the basic test dataset'. Train 871,187 frames, val 8,799, test 55,646 (about 31 min at 30 fps). Ground truth comes from a high-performance IMU (velocity x/y). In Fig 5.6 the ground-truth forward speed spans about 0 to about 40 km/h. Sec 5.2.2 states 'the max value of forward velocity is about 40 km/h' for that test set.
  - Source: https://odr.chalmers.se/bitstreams/2e3447c3-6fa0-46a1-8538-df52c78771be/download
  - Confidence: high
- **The Chalmers split holds out a whole video, but the thesis does not say whether that video is from a different day, route or vehicle. Validation (8,799 frames) appears to be carved from the training videos. No temporal filtering or smoothing is described. Each prediction uses one pair of consecutive frames.**
  - Evidence: Sec 4.4.2 says only 'another one video as the basic test dataset'. Sec 4.5.2 says the input is 'a pair of consecutive images'. No smoothing is mentioned in the methods or results. The extra test sets (night, rainy day, rainy night, snowy) are separate recordings.
  - Source: https://odr.chalmers.se/bitstreams/2e3447c3-6fa0-46a1-8538-df52c78771be/download
  - Confidence: high
- **The Chalmers best model is NOT flow-based. 'Depth-Projector' runs a frozen Monodepth2 depth network on two sequential frames and feeds the result to a ResNet-18 projector that regresses (v_forward, v_left). Frames are fisheye, undistorted with a hand-made double-longitude correction. The RAFT-based variant (frozen RAFT flow into a ResNet-18) failed badly.**
  - Evidence: Sec 4.1-4.2 and Fig 4.1: pretrained RAFT / PoseNet / Monodepth2, then a ResNet-18 projector with the FC layer changed to 2 outputs, trained with MSE loss. Table 5.2: Raft-Projector forward RMSE 26.361 km/h (7.32 m/s), MAE 16.664 km/h. Pose-Projector RMSE 13.076 km/h. The input resolution after undistortion is not stated.
  - Source: https://odr.chalmers.se/bitstreams/2e3447c3-6fa0-46a1-8538-df52c78771be/download
  - Confidence: high
- **The same Chalmers model is much worse under other conditions and on KITTI: 1.85-2.99 km/h RMSE (0.51-0.83 m/s) on other Volvo recordings, and 3.906 km/h (1.085 m/s) on KITTI. The 0.21 m/s headline is a best case: low speed, sunny, same truck fleet.**
  - Evidence: Table 5.3 forward RMSE: Night 2.994, Rainy day 1.847, Rainy night 2.482, Snowy 2.010 km/h (MAE 2.043/1.233/1.751/1.759). Table 5.1 KITTI: Depth-Projector RMSE 3.906 km/h, MAE 3.60 km/h (KITTI split: train 46,731, val 472, test 729 frames). Appendix Fig A.1 shows speeds up to about 70-80 km/h in the extra test sets.
  - Source: https://odr.chalmers.se/bitstreams/2e3447c3-6fa0-46a1-8538-df52c78771be/download
  - Confidence: high
- **A purely geometric method (Honda Research, Hayakawa & Dariush 2020) reports 1.18 km/h RMSE (0.33 m/s) for ego speed, but only over about 100 s of urban driving at 0-35 km/h. It projects PWC-Net flow from a small road patch near the car onto a ground plane.**
  - Evidence: Sec III.A: a fixed 320x30 px road rectangle near the ego vehicle. Its 2D flow is projected to 3D using the ground plane, which is corrected in real time from monocular depth at 9 road points. Camera is 1280x800 at 30 fps. PWC-Net is pretrained on KITTI. Table 3: ego MAE 0.56 km/h, RMSE 1.18 km/h vs CAN bus. Fig 8 shows 0-35 km/h over 100 s in Palo Alto. Only the depth-to-distance coefficient k = 0.13 is fitted; there is no train/test split as such.
  - Source: https://arxiv.org/pdf/2005.01632
  - Confidence: high
- **Rill 2019 (KITTI) reaches 0.977 m/s RMSE only with in-sample calibration and 25-frame smoothing. It combines mean PWC-Net flow magnitude with MonoDepth disparity, fits one global scale factor on the same 15 drives it evaluates, smooths with a 1D boxcar of 25 frames, and adds a turn-compensation hack. Speeds are about 0-12 m/s. Using larger image regions helps: full frame beats crops.**
  - Evidence: Sec 3.4: 1D convolution of size 25 with equal weights. The scale factor is fitted over multiple videos with no separate test set. Table 7, PWC-Net & MonoDepth: cropB 1.735, cropG 1.467, cropR 1.505, full frame 1.178, turn-compensated 0.977 m/s. Table 6: flow alone (PWC-Net) 2.472 m/s vs 1.467 m/s with depth (cropG). Running networks only on crops degrades RMSE to 2.967 m/s.
  - Source: https://arxiv.org/pdf/1907.06989
  - Confidence: high
- **No held-out highway result (about 80-150 km/h) at or below 0.5 m/s RMSE from monocular forward video was found. Every sub-0.5 m/s result found is at low speed (40 km/h or less) and/or a short or in-sample evaluation. The '0.617 m/s best published learned result' could not be traced to a source.**
  - Evidence: Chalmers: 0.21 m/s at 0-40 km/h. Honda: 0.33 m/s at 0-35 km/h over 100 s. Rill: 0.98 m/s at 0-12 m/s, in-sample scale. SpeedNet model card: motorway clip (100-135 km/h) RMSE 5.87 m/s, and its Farneback flow at 128x72 'saturates around 110 km/h'. A search for '0.617 m/s' returned nothing.
  - Source: https://huggingface.co/x2q/speednet
  - Confidence: medium
- **Small-motion flow accuracy on the Spring benchmark (synthetic, 1920x1080; test set): for pixels moving 0-10 px/frame, SEA-RAFT has a 1px-outlier rate of 1.241% vs 3.134% for RAFT. Overall EPE is 0.363 px for SEA-RAFT vs 1.476 px for RAFT. The best current methods reach 0.854%.**
  - Evidence: Spring flow leaderboard, '1px s0-10' column: RoCo-23-SPEAR-L-K1 0.854, SEA-RAFT 1.241, MS-RAFT+ 2.055, RAFT 3.134, FlowFormer 3.381, GMA 3.645 (%). '1px low-detail': SEA-RAFT 3.322, RAFT 6.426. EPE: SEA-RAFT 0.363, RAFT 1.476, top 0.268 px. Fl: SEA-RAFT 1.347, RAFT 3.198. These are outlier rates and averages, not signed bias.
  - Source: https://spring-benchmark.org/opticalflow
  - Confidence: high
- **On Sintel Final (test set), mean EPE on slow pixels (s0-10, under 10 px/frame) is about 0.25-0.63 px for modern networks. That is far above the about 0.02-0.3 px per-point precision a 1.2% speed error needs, but it is average absolute error, not bias. Random errors shrink when averaged over thousands of road pixels; a systematic scale bias does not.**
  - Evidence: Sintel results page, Final pass, s0-10 EPE: FreeFlow-L 0.255, FlowFormer 0.459, SEA-RAFT-L 0.506, SEA-RAFT-M 0.545, GMA 0.566, RAFT 0.634 px. EPE all: RAFT 2.855, SEA-RAFT-M 2.865, SEA-RAFT-L 2.601 px.
  - Source: http://sintel.is.tue.mpg.de/results
  - Confidence: high
- **No published quantitative measurement of signed sub-pixel bias for RAFT, SEA-RAFT or NeuFlow on real road surfaces was found. The only direct statement: an applied paper (2025) says RAFT is accurate at whole-pixel level but weaker at sub-pixel level than KLT, and combines RAFT for the integer part with KLT for the sub-pixel part. Classical theory (Fermüller et al. 2001) shows noise biases gradient, energy and correlation flow estimators toward underestimating flow length, which would act directly as a speed-scale bias.**
  - Evidence: ScienceDirect S0888327025012397, abstract only: 'RAFT optical flow excels at pixel-level accuracy but is less effective at sub-pixel accuracy, whereas KLT optical flow exhibits the opposite behavior' (full text was a 403). Fermüller, Shulman, Aloimonos, CVIU 82:1-32 (2001): noise causes 'consistent underestimation of length' and a directional bias toward the dominant gradient orientation.
  - Source: https://www.sciencedirect.com/science/article/abs/pii/S0888327025012397 ; https://www.umiacs.umd.edu/publications/statistics-optical-flow
  - Confidence: medium
- **H.264 compression hurts RAFT flow mostly in low-texture regions such as the road. On one Cityscapes clip (512x512 crops, stride 3), RAFT-large's EPE against its own uncompressed output is 0.2 px at QP 0, 1.6 px at QP 20, 14.9 px at QP 35 and 20.0 px at QP 50. RAFT-small and SMURF (unsupervised, heavy augmentation) are more robust than RAFT-large.**
  - Evidence: arXiv 2404.12330: performance is stable below QP 15, then 'deteriorates linearly'. At QP 35 flow deteriorates 'especially in low-texture regions, such as the road', while car and cyclist motion stays accurate. SMURF is more robust than RAFT-large for QP 15-40. No JPEG flow experiment.
  - Source: https://arxiv.org/html/2404.12330
  - Confidence: high
- **RobustSpring (ICLR 2026) includes JPEG corruption, but only at an extreme quality (q=6, SSIM 0.70). There, RAFT's flow changes by 3.19 px EPE against its own clean prediction (clean GT EPE is 1.48 px). Results for SEA-RAFT under JPEG were not in the fetched content.**
  - Evidence: JPEG R_EPE^c: RAFT 3.19, GMA 1.92, MS-RAFT+ 2.09, FlowFormer 2.89, FlowNet2 2.56, PWCNet 2.88, GMFlow 3.32 px. R_1px^c for RAFT is 37.72%. The metric is clean-vs-corrupted prediction distance, not error against ground truth.
  - Source: https://arxiv.org/html/2505.09368v1
  - Confidence: high
- **No ego-speed paper was found that compares flow on an inverse-perspective (bird's-eye) warped image against perspective flow with a speed-error metric. Learned BEV visual odometry (BEV-ODOM2) uses a coarse 0.8 m/cell grid. On KITTI 09-10 its relative translation error is 2.42%, worse than the perspective-view DF-VO at 2.11%, and both are above the 1.2% target.**
  - Evidence: BEV-ODOM2 Table III (KITTI, train 00-08 / test 09-10, held out): RTE 2.42% (BEV-ODOM2), 2.67% (BEV-ODOM), 2.11% (DF-VO, perspective). BEV grid is 128x128 at 0.8 m/cell. There is no PV-only vs BEV-flow ablation and no per-frame speed error. The classic BEV-style work is Ke & Kanade, CVPR 2003 ('virtual downward-looking camera'). Honda 2020 projects perspective flow onto the ground plane instead of warping the image.
  - Source: https://arxiv.org/html/2509.14636v1
  - Confidence: high
- **The comma2k19 paper says the video is 20 Hz and compressed with H.264. The README names the file video.hevc, so the codec claim is inconsistent. The paper notes the highway has 'less good features to track'. Pose orientation RMSE is about 0.20° roll/pitch and 0.25° yaw.**
  - Evidence: ar5iv 1812.05752: 'Video is captured at 20Hz and compressed with H.264'. Sony IMX298 sensor. Conclusion: 'highways with sparse features to track'. Table I position RMSE: RAV4 0.6/0.6/0.9 m (N/E/D), Civic 1.3/1.3/2 m. Poses come from an MSCKF fusing raw GNSS and ORB features. README: 'video.hevc'.
  - Source: https://ar5iv.labs.arxiv.org/html/1812.05752 ; https://github.com/commaai/comma2k19
  - Confidence: high
- **The EON road camera's focal length is about 910 px at 1164x874. With an assumed camera height of about 1.2 m, a ground point's per-frame vertical image motion at 30 m/s and 20 fps (1.5 m/frame) is about f·h·ΔZ/Z². That gives about 25.6 px at Z = 8 m, 7.3 px at 15 m and 1.8 px at 30 m. So 1.2% speed accuracy needs a per-point bias under about 0.3 px near the car and about 0.02 px at 30 m. Near-road pixels carry most of the scale information.**
  - Evidence: openpilot common/transformations/camera.py (fork snapshot): CameraConfig(1164, 874, 910.0). The geometry is my own derivation; camera height is assumed, not verified.
  - Source: https://gitea.com/mouxan/openpilot/src/branch/fp/common/transformations/camera.py
  - Confidence: low
- **The comma.ai speedchallenge (20 fps, train 20,400 frames, test 10,798 frames from a different video) set the bar at 'MSE <10 good, <5 better, <3 heart'. If the units are (m/s)², that is RMSE of 3.16, 2.24 and 1.73 m/s, i.e. the community bar was far above 0.5 m/s.**
  - Evidence: README of commaai/speedchallenge. The README does not state units in the fetched text; m/s is assumed.
  - Source: https://github.com/commaai/speedchallenge
  - Confidence: medium
- **Accuracy on NeuFlow v2 is only available as standard averages, not small-displacement breakdowns. It scores Sintel clean/final EPE 1.24/2.67 px and KITTI-15 EPE 4.33 px (F1 15.3%), trained on FlyingThings. It is not on the Sintel or Spring leaderboards, so no s0-10 or 1px-by-speed data exists. SEA-RAFT(M) zero-shot KITTI Fl-epe is 4.29 px vs RAFT 5.04 px.**
  - Evidence: NeuFlow v2 comparison table; SEA-RAFT Table 2 zero-shot (C+T): RAFT Sintel 1.43/2.71, KITTI Fl-epe 5.04, Fl-all 17.4%; SEA-RAFT(M) 1.21/4.04, 4.29, 14.2%; SEA-RAFT(L) KITTI Fl-epe 3.62 px. Latency on RTX 3090 at 540x960: SEA-RAFT(M) 70.96 ms, RAFT 140.7 ms.
  - Source: https://arxiv.org/pdf/2408.10161 ; https://arxiv.org/html/2405.14793v1
  - Confidence: high

## Numbers

| What | Value | Source |
|---|---|---|
| Chalmers thesis forward RMSE, basic Volvo truck test video (sunny, about 0-40 km/h) | 0.751 km/h = 0.209 m/s | https://odr.chalmers.se/bitstreams/2e3447c3-6fa0-46a1-8538-df52c78771be/download (Table 5.2) |
| Chalmers thesis forward MAE, basic test | 0.526 km/h = 0.146 m/s | Chalmers thesis Table 5.2 |
| Chalmers thesis leftward RMSE / MAE | 0.250 km/h / 0.171 km/h | Chalmers thesis Table 5.2 |
| Chalmers forward RMSE in other conditions (night / rainy day / rainy night / snowy) | 2.994 / 1.847 / 2.482 / 2.010 km/h = 0.832 / 0.513 / 0.689 / 0.558 m/s | Chalmers thesis Table 5.3 |
| Chalmers forward RMSE on KITTI (Depth-Projector) | 3.906 km/h = 1.085 m/s (MAE 3.60 km/h) | Chalmers thesis Table 5.1 |
| Chalmers Raft-Projector forward RMSE on Volvo | 26.361 km/h = 7.32 m/s | Chalmers thesis Table 5.2 |
| Chalmers dataset sizes (train / val / test frames), fps | 871,187 / 8,799 / 55,646 frames at 30 fps; 9 train videos, 1 test video | Chalmers thesis Sec 4.4.2 |
| Honda ground-plane road-patch flow ego-speed RMSE / MAE (0-35 km/h, 100 s) | 1.18 km/h = 0.328 m/s / 0.56 km/h = 0.156 m/s | https://arxiv.org/pdf/2005.01632 (Table 3) |
| Rill 2019 KITTI ego-speed RMSE, PWC-Net+MonoDepth (cropG / full frame / turn-compensated) | 1.467 / 1.178 / 0.977 m/s | https://arxiv.org/pdf/1907.06989 (Tables 6-7) |
| Rill 2019 flow-only RMSE (PWC-Net, cropG) | 2.472 m/s | https://arxiv.org/pdf/1907.06989 Table 6 |
| Rill 2019 temporal smoothing window | 25 frames, equal-weight boxcar (about 2.5 s at 10 fps KITTI) | https://arxiv.org/pdf/1907.06989 Sec 3.4 |
| SpeedNet v4 motorway clip RMSE (100-135 km/h, Farneback flow at 128x72) | 5.87 m/s streaming, 6.50 m/s short; flow saturates around 110 km/h | https://huggingface.co/x2q/speednet |
| Spring 1px outlier rate, s0-10 (pixels moving 0-10 px): SEA-RAFT / RAFT / MS-RAFT+ / best | 1.241% / 3.134% / 2.055% / 0.854% | https://spring-benchmark.org/opticalflow |
| Spring EPE: SEA-RAFT / RAFT / best | 0.363 px / 1.476 px / 0.268 px | https://spring-benchmark.org/opticalflow |
| Sintel Final s0-10 EPE: RAFT / SEA-RAFT-M / SEA-RAFT-L / FlowFormer / FreeFlow-L | 0.634 / 0.545 / 0.506 / 0.459 / 0.255 px | http://sintel.is.tue.mpg.de/results |
| KITTI-15 zero-shot Fl-epe: RAFT / SEA-RAFT(M) / SEA-RAFT(L) / NeuFlow v2 | 5.04 / 4.29 / 3.62 / 4.33 px | https://arxiv.org/html/2405.14793v1 ; https://arxiv.org/pdf/2408.10161 |
| KITTI-15 test Fl-bg (fine-tuned): RAFT / SEA-RAFT(M) / SEA-RAFT(L) | 4.74% / 4.47% / 4.08% | https://arxiv.org/html/2405.14793v1 Table 3 |
| RAFT-large EPE against its uncompressed prediction under H.264 (QP 0 / 20 / 35 / 50), one Cityscapes clip | 0.2 / 1.6 / 14.9 / 20.0 px | https://arxiv.org/html/2404.12330 (Fig 8) |
| RobustSpring JPEG q=6 corruption robustness R_EPE (RAFT / GMA / MS-RAFT+) | 3.19 / 1.92 / 2.09 px | https://arxiv.org/html/2505.09368v1 |
| BEV-ODOM2 vs DF-VO (perspective) KITTI 09-10 relative translation error | 2.42% vs 2.11%; BEV grid 0.8 m/cell | https://arxiv.org/html/2509.14636v1 |
| comma2k19 orientation RMSE (roll / pitch / yaw) | 0.20 / 0.20 / 0.25 deg | https://ar5iv.labs.arxiv.org/html/1812.05752 Table I |
| EON road camera focal length at 1164x874 | 910 px | openpilot camera.py (fork snapshot) |
| Derived per-frame ground-point vertical flow at 30 m/s, 20 fps, h ≈ 1.2 m (assumed), f = 910 px, at Z = 8 / 15 / 30 m | about 25.6 / 7.3 / 1.8 px (1.2% of these: about 0.31 / 0.09 / 0.02 px) | own derivation (low confidence) |
| comma speedchallenge thresholds | MSE <10 good, <5 better, <3 heart (RMSE 3.16 / 2.24 / 1.73 if units are (m/s)^2, unverified) | https://github.com/commaai/speedchallenge |

## Recommendations

- Do not cite the Chalmers 0.21 m/s as evidence that 0.5 m/s is reachable on comma2k19 highway data. It is a 30 fps truck at about 0-40 km/h, on a held-out video of unknown day and route. In other weather it degrades to 0.51-0.83 m/s, and on KITTI it is 1.09 m/s. As a fraction of range it is about 1.9% (0.75/40 km/h), worse than the 1.2% target.
- Its useful lesson: the frozen-RAFT-flow + ResNet-18 head failed (7.3 m/s RMSE), while frozen monocular-depth features + ResNet-18 worked. Consider giving the regressor depth or scene-geometry cues, or learned features, rather than raw flow alone.
- Do not precompute flow at 1/4 resolution as the only input. Spring and Sintel show modern networks still have 0.25-0.6 px mean EPE on slow pixels. SpeedNet's 128x72 Farneback flow saturated at about 110 km/h with 5.9 m/s motorway RMSE. Rill found larger image regions and running networks on the full frame beat crops. Prefer full or 1/2 resolution SEA-RAFT (about 2x faster than RAFT, about 2.5x fewer s0-10 1px outliers on Spring), cached to disk.
- Use multi-stride flow (for example strides 1, 2, 4) so far-road displacements grow while absolute error stays roughly constant. Check that near-road points do not leave the frame or hit the hood at 42 m/s and stride 4 (8.4 m per pair).
- Treat flow bias, not variance, as the precision limit. Measure it directly on train/val: for straight, flat segments, compare RAFT/SEA-RAFT flow on road pixels with the ground-plane flow predicted from GT speed and calibration. Fit the residual ratio against image row, texture, speed and stride. A learned head can correct a stable bias but not one that varies with JPEG/H.264 artifacts.
- Compression: check the JPEG quality of the provided frames (they sit on top of the source H.264/HEVC). At QP 35 and above, RAFT flow collapses on road regions. If artifacts are strong, prefer models trained with heavy augmentation (SMURF-style) or RAFT-small, and train the downstream regressor on flow from the same compressed frames, never on clean data.
- Exploit offline evaluation: apply bidirectional temporal smoothing or sequence models over the whole 60 s segment. Rill used a 25-frame boxcar, and Honda's road-patch result is per-frame geometry. Physical acceleration limits (about ±3 m/s²) bound frame-to-frame changes.
- A BEV/IPM warp is unproven for precise speed. No paper found compares IPM flow with perspective flow for ego-speed error, and learned BEV VO at 0.8 m/cell has 2.4% translation error. If tried, use a fine metric grid (for example 2-5 cm/px near the car) and compare against projecting perspective flow onto the ground plane (the Honda approach), which avoids warping and interpolation blur.
- Pitch matters: comma2k19 orientation RMSE is about 0.2°. Small pitch changes alter ground-plane geometry and therefore the flow-to-speed scale. Use the gyro/orientation columns as auxiliary training targets so the model can learn pitch compensation from images.

## Open questions

- Source of the '0.617 m/s best published learned result' could not be found or verified.
- Chalmers thesis: was the test video recorded on a different day, route or truck than the 9 training videos? The thesis does not say. The exact speed distribution and the input resolution after undistortion are also not stated (the 0-40 km/h range is read from Fig 5.6 and the text 'max ... about 40 km/h').
- No quantitative signed sub-pixel bias (for example a peak-locking histogram, or a flow-magnitude scale ratio) was found for RAFT, SEA-RAFT or NeuFlow on real road imagery. The 2025 RAFT+KLT paper's numbers were behind a 403.
- No SEA-RAFT or NeuFlow results under JPEG or H.264 at realistic quality (for example JPEG q 75-95, QP 20-30) were found. The RobustSpring JPEG test is q=6 only.
- comma2k19 codec conflict: the paper says H.264 while the README names the file video.hevc. The JPEG quality of the assignment's derived frames is unknown.
- Units of the comma speedchallenge MSE thresholds ((m/s)^2 assumed) were not confirmed from the README text.
- Whether car_speed_km_h in the assignment CSV comes from CAN wheel speed or GNSS/INS pose velocity is unknown. Label noise sets a floor on achievable RMSE; comma2k19 does not publish a velocity accuracy.

## Sources

- https://odr.chalmers.se/items/f6540973-2c6f-4718-9fab-a706b2d698b0/full
- https://odr.chalmers.se/bitstreams/2e3447c3-6fa0-46a1-8538-df52c78771be/download
- https://arxiv.org/pdf/2005.01632
- https://arxiv.org/pdf/1907.06989
- https://huggingface.co/x2q/speednet
- https://spring-benchmark.org/opticalflow
- http://sintel.is.tue.mpg.de/results
- https://arxiv.org/html/2405.14793v1
- https://arxiv.org/pdf/2408.10161
- https://arxiv.org/html/2404.12330
- https://arxiv.org/html/2505.09368v1
- https://arxiv.org/html/2509.14636v1
- https://ar5iv.labs.arxiv.org/html/1812.05752
- https://github.com/commaai/comma2k19
- https://github.com/commaai/speedchallenge
- https://gitea.com/mouxan/openpilot/src/branch/fp/common/transformations/camera.py
- https://www.sciencedirect.com/science/article/abs/pii/S0888327025012397
- https://www.umiacs.umd.edu/publications/statistics-optical-flow
