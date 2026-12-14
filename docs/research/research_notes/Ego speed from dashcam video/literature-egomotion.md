# Literature: metric ego-speed / translational velocity from a monocular camera

Research angle `literature-egomotion`. Collected 18 Oct 2026 during the literature sweep; confidence per finding as stated.

## Findings

- **Geometry: the metric scale of monocular ego-motion is unobservable in general. With a fixed camera at a known height above a locally flat road, ground-plane flow fixes the scale, so speed can be recovered in metres.**
  - Evidence: Plane-geometry scale recovery computes the camera height h from image features and scales the translation by s_t = h*/h, using a median plus a moving-average filter over time. With no similarity alignment to ground truth it reaches 1.72% average KITTI t_err (seq 00 and 02-10). Wagstaff & Kelly turn the known camera height into a training loss that yields metric depth and egomotion. TartanVO (Sec 3.3) says that because a KITTI camera sits at a fixed height and orientation, 'a model can learn to remember the scale in this particular setup', and that this breaks when the height changes.
  - Source: https://arxiv.org/abs/2101.05995 ; https://arxiv.org/abs/2009.03787 ; https://arxiv.org/abs/2011.00359
  - Confidence: high
- **Closed-form ground-plane relation (my derivation; no paper quoted for it). A road point at depth Z appears y = f*h/Z pixels below the horizon. Forward speed v gives a vertical flow of about dy/dt = y^2 * v / (f*h), so v = f*h*(dy/dt)/y^2. Speed error therefore scales directly with flow error and with any error in h. A different vehicle or mount height changes the scale by a factor of h_new/h_old.**
  - Evidence: Standard pinhole and planar-road geometry, consistent with the camera-height scale recovery in 2101.05995. For comma EON, openpilot uses f = 910 px on a 1164x874 frame and a default road height of 1.22 m (get_M(h=1.22)). Worked example at 80 km/h and 20 fps (1.11 m per frame): a ground point at Z = 10 m sits at y = 111 px and moves about 13.7 px per frame. At Z = 20 m it sits at y = 55.5 px and moves about 3.2 px per frame. Hitting 1.2% speed accuracy from one point at 10 m needs about 0.16 px flow accuracy at full resolution, or about 0.04 px at 1/4 resolution, so many points must be averaged.
  - Source: https://raw.githubusercontent.com/commaai/openpilot/v0.7/common/transformations/camera.py
  - Confidence: low
- **comma2k19 was recorded on two vehicles: a 2016 Honda Civic and a 2017 Toyota RAV4. Chunks 1-2 are the RAV4 and the rest are the Civic. Mount height, and therefore metric scale, may differ between them. car_speed (m/s in the raw data) comes from CAN. The paper and README do not say how it is derived and give no accuracy figure for it.**
  - Evidence: The comma2k19 paper lists both vehicles; the RAV4 GNSS antenna is on the roof and the Civic's is under the windshield. Pose RMSE is 0.6-0.9 m (RAV4) and 1.3-2 m (Civic) in position, and 0.2-0.25 deg in orientation. The README's processed_log has car_speed (m/s) and wheel_speeds (m/s), and frame_velocities are ECEF velocities in m/s from an INS/GNSS/Vision optimizer.
  - Source: https://arxiv.org/abs/1812.05752 ; https://github.com/commaai/comma2k19
  - Confidence: high
- **PackNet-SfM's velocity-supervision loss makes self-supervised pose and depth metric using only training-time speed: L_v = | ||t_hat|| - |v|*dT |, weight lambda2 = 0.05. Pose accuracy without any ground-truth scaling at test time is close to the scaled version.**
  - Evidence: KITTI ATE on 5-frame snippets: M+v with no GT scaling gives 0.014 +/- 0.007 m (seq 09) and 0.012 +/- 0.008 m (seq 10). The GT-scaled numbers are 0.010 and 0.009 m. Metric M+v depth at 640x192 on KITTI: AbsRel 0.111, RMSE 4.788 m, against 0.111 and 4.601 m for the median-scaled M model.
  - Source: https://arxiv.org/abs/1905.02693
  - Confidence: high
- **DF-VO (deep flow + deep depth + geometric pose) has the best per-frame metric translation accuracy of the learned VO I found: about 0.027 m relative pose error per frame at KITTI's 10 Hz. That is about 0.27 m/s instantaneous speed error, but it is computed after 6-DoF alignment.**
  - Evidence: Average RPE is 0.027 m with stereo-trained depth (metric) and 0.038 m with Mono-SC (up-to-scale; 7-DoF aligned). ORB-SLAM2 is 0.264 m and SfMLearner 0.158 m. KITTI t_err is 1.652% (stereo-trained), 1.848% (mono), and 3.247% for ORB-SLAM2 with loop closure. Input is 640x192, and the paper says full resolution helps on some sequences. Mono models are 7-DoF aligned; stereo-depth models are 6-DoF aligned only, with no scale fit. The m/s conversion is my inference.
  - Source: https://arxiv.org/abs/2103.00933
  - Confidence: high
- **TartanVO uses frame pairs, PWC-Net flow plus an intrinsics layer, and an up-to-scale loss. It only reports KITTI results after aligning the scale to ground truth, so it says nothing about metric speed.**
  - Evidence: KITTI with no finetuning: average t_rel 5.48% and r_rel 3.05 deg/100 m (seqs 06, 07, 09, 10). Input is 640x448 to PWC-Net, and the pose network runs on 1/4-resolution flow. Translation is aligned with ground truth to recover scale.
  - Source: https://arxiv.org/abs/2011.00359
  - Confidence: high
- **End-to-end supervised VO (DeepVO, video-transformer VO) learns metric scale from a fixed rig but is much less accurate than geometry-hybrid methods. TSformer-VO, a TimeSformer with 2-4 frames at 192x640, gets te_err 5.7-37% even with 7-DoF alignment.**
  - Evidence: TSformer-VO te_err (%) on seqs 01/03/04/05/06/07/10: 33.4-37.3 / 12.9-14.7 / 5.7-8.2 / 9.6-12.6 / 17.7-29.0 / 17.0-23.2 / 13.7-16.1. The unofficial DeepVO reimplementation gets 18.8-114%. The paper notes that both estimate translation well without alignment but reports no unaligned numbers. ImageNet pretraining did not help.
  - Source: https://arxiv.org/abs/2305.06121
  - Confidence: high
- **Camera-height self-supervision (Wagstaff & Kelly) gives metric egomotion with no test-time scaling, but its KITTI error is far above 2%.**
  - Evidence: Without test-time scaling: t_err 5.93% (seq 09) and 10.54% (seq 10). With ground-truth orientation: 3.63% and 6.14%.
  - Source: https://arxiv.org/abs/2009.03787
  - Confidence: high
- **Classical deep flow + monocular depth ego-speed on KITTI raw gets RMSE 0.977 m/s at best. It needs a 25-frame temporal smoothing and a single global scale factor fitted across the evaluated recordings, which is calibration on the evaluated data.**
  - Evidence: Speed is mean(flow magnitude)/mean(disparity). PWC-Net + MonoDepth on the full frame with turn compensation gives 0.977 m/s RMSE; without turn compensation it is 1.178 m/s. Using crops instead of the full frame is worse (1.467-3.18 m/s). Turn compensation uses the difference between left and right horizontal flow. Errors grow during turns and around moving traffic.
  - Source: https://arxiv.org/abs/1907.06989
  - Confidence: high
- **Dedicated deep ego-speed papers report RMSE of about 0.6-3.3 m/s and none come near 0.5 m/s. 3DCMA uses a 3D CNN on 64x64 grayscale + lane-mask clips. FlexiNet and EgoSpeed-SmartROI use 13-frame clips of grayscale + RAFT flow at 48x86.**
  - Evidence: 3DCMA: nuImages (13 frames at 2 Hz) RMSE 1.297 / MAE 0.974; KITTI (10 frames at 10 Hz, drive-level split) RMSE 3.290 / MAE 2.528; ViViT baseline 1.782 and 5.024. Units are not stated, presumably m/s. FlexiNet: nuImages RMSE 1.136 m/s, KITTI RMSE 1.954 m/s. EgoSpeed-SmartROI: KITTI->KITTI RMSE 1.111 m/s, nuImages->nuImages RMSE 0.617 m/s, nuImages->KITTI RMSE 1.980 m/s. Leave-one-vehicle-out over 5 vehicles: RMSE 1.819 m/s (FlexiNet 2.365, 3DCMA 3.250), with ground truth restricted to 0.5-20 m/s.
  - Source: https://arxiv.org/abs/2212.05432 ; https://github.com/JeongHyeon2/Vehicle-Invariant-Ego-Speed-Estimation ; https://api.openalex.org/works/doi:10.1109%2FACCESS.2025.3562229
  - Confidence: high
- **A 20-frame image-only CNN on the Honda HDD dataset reaches 6.085 km/h RMSE (1.69 m/s). Its sub-1 km/h results also feed past speeds into the model, which our hard rule forbids.**
  - Evidence: Input is 300x300 from 1280x720 at 30 Hz, with 7 trips held out. V1 (image only): R2 0.825, MAE 4.334 km/h, RMSE 6.085 km/h. V2 (image + 20 speeds): RMSE 2.66 km/h. V3 (CNN+LSTM + speeds): RMSE 0.76 km/h. On a different dataset, V1's RMSE rises to 19.17 km/h.
  - Source: https://www.scitepress.org/publishedPapers/2023/121638/pdf/index.html
  - Confidence: high
- **comma.ai speed challenge (20 fps EON video, a different test drive): comma's own thresholds were MSE <10 good, <5 better, <3 'heart'. If labels are m/s, that is RMSE 3.16 / 2.24 / 1.73 m/s. Honest held-out community results are around MSE 5, and random-split numbers leak.**
  - Evidence: The README gives 20,400 train frames and 10,798 test frames at 20 fps, scored by MSE. Ryan Chesler: a shuffled split 'was leaking information', and an unshuffled 80/20 split is biased because the tail is slow driving. With k-fold, his MSE is 5.06 on comma data (RMSE 2.25 m/s if m/s) and 8.25 on his own data. He says the often-quoted ~1.1 MSE is probably optimistic. Voof (Farneback or PWC-Net flow + NVIDIA CNN) 'do not generalize very well' to the second comma video. Label units are not stated; they appear to be m/s.
  - Source: https://github.com/commaai/speedchallenge ; https://github.com/ryanchesler/comma-speed-challenge ; https://github.com/antoninodimaggio/Voof
  - Confidence: medium
- **DROID-SLAM and DPVO are monocular up-to-scale systems with large KITTI scale drift, so they are unsuitable as direct metric speed estimators.**
  - Evidence: Secondary tables after Sim(3) alignment: DROID-SLAM KITTI average ATE about 50.77 m (Scalix); DPV-SLAM++ about 10.63 m. Removing Sim(3) alignment worsens ATE from about 69.7 to 88.7 m (Scal3R). These numbers come from later papers' tables and conflict between papers.
  - Source: https://arxiv.org/abs/2608.17553 ; https://arxiv.org/abs/2609.04201 ; https://arxiv.org/abs/2601.09665
  - Confidence: medium
- **No published monocular, image-only method shows <2% relative instantaneous speed error on a held-out split. Results at or below 2% are segment-level KITTI t_err from geometry-hybrid VO: plane/camera-height scale recovery at 1.72% with no alignment, and DF-VO with stereo-trained metric depth at 1.65% with 6-DoF alignment. These come from flow or features between consecutive frames at 640x192 or full resolution, plus temporal integration over 100-800 m.**
  - Evidence: Synthesis of the 2101.05995, 2103.00933 and 1907.06989 findings. KITTI t_err averages relative distance error over 100-800 m subsequences, which averages out per-frame noise. Direct end-to-end speed regressors (3DCMA, FlexiNet, SmartROI, HDD-CNN) all report 0.6-3.3 m/s RMSE.
  - Source: https://arxiv.org/abs/2101.05995 ; https://arxiv.org/abs/2103.00933 ; https://arxiv.org/abs/2212.05432
  - Confidence: medium
- **Video backbones (X3D, SlowFast, VideoMAE) have not been benchmarked for ego-speed regression. The only video-transformer VO I found is TSformer-VO (TimeSformer, trained from scratch), and its accuracy is modest.**
  - Evidence: Searches returned no X3D, SlowFast or VideoMAE ego-speed papers. TSformer-VO found ImageNet init worse (ATE 186.25 m vs 171.48 m in its tiny-ViT ablation). The ViViT baseline in 3DCMA was worse than the 3D CNN (KITTI RMSE 5.024 vs 3.290).
  - Source: https://arxiv.org/abs/2305.06121 ; https://arxiv.org/abs/2212.05432
  - Confidence: medium
- **Bell et al. (ISPRS 2020, 0.625 m/s RMSE, 20.9% MAPE) estimate other vehicles' speed from a fixed camera with YOLOv2 + SORT + homography. This is a traffic-camera task, off topic, and must not be cited as an ego-speed benchmark. Kampelmühler et al. (arXiv 1802.07094, 1.12 m/s) estimate other vehicles' velocity, not ego speed.**
  - Evidence: ISPRS Annals V-2-2020 abstract; 1802.07094 abstract summary from search results.
  - Source: https://isprs-annals.copernicus.org/articles/V-2-2020/419/2020/ ; https://arxiv.org/abs/1802.07094
  - Confidence: medium

## Numbers

| What | Value | Source |
|---|---|---|
| comma EON focal length (openpilot constant) | 910 px for a 1164x874 full frame; principal point at (W/2, H/2) | https://raw.githubusercontent.com/commaai/openpilot/v0.7/common/transformations/camera.py |
| openpilot default camera height above road | 1.22 m (get_M(h=1.22)) | https://raw.githubusercontent.com/commaai/openpilot/v0.7/common/transformations/camera.py |
| Per-frame travel at 20 fps | 0.69 m at 50 km/h, 1.11 m at 80 km/h, 2.11 m at 152 km/h (arithmetic) | derived |
| Ground-point vertical flow at 80 km/h, 20 fps, f=910, h=1.22 (derived) | about 13.7 px/frame at Z=10 m (y=111 px); about 3.2 px/frame at Z=20 m (y=55.5 px) | derived from pinhole/planar geometry + openpilot constants |
| comma2k19 pose RMSE (RAV4 / Civic) | position 0.6-0.9 m / 1.3-2 m; orientation 0.20-0.25 deg | https://arxiv.org/abs/1812.05752 |
| PackNet-SfM velocity loss weight | lambda2 = 0.05 | https://arxiv.org/abs/1905.02693 |
| PackNet-SfM M+v KITTI ATE (5-frame snippets, no GT scaling) | 0.014 +/- 0.007 m (seq09), 0.012 +/- 0.008 m (seq10) | https://arxiv.org/abs/1905.02693 |
| DF-VO KITTI average t_err / RPE per frame (10 Hz) | 1.652% / 0.027 m (stereo-trained, about 0.27 m/s equivalent); mono 1.848% / 0.038 m | https://arxiv.org/abs/2103.00933 |
| Plane-geometry scale recovery KITTI average t_err, no alignment | 1.72% | https://arxiv.org/abs/2101.05995 |
| Wagstaff & Kelly camera-height loss KITTI t_err, no scaling | 5.93% (seq09), 10.54% (seq10) | https://arxiv.org/abs/2009.03787 |
| TartanVO KITTI average (scale aligned) | t_rel 5.48%, r_rel 3.05 deg/100m | https://arxiv.org/abs/2011.00359 |
| TSformer-VO KITTI te_err (7-DoF aligned) | 5.66% (seq04, best) to 37.3% (seq01) | https://arxiv.org/abs/2305.06121 |
| Rill (flow + mono depth) KITTI ego-speed RMSE | 0.977 m/s best (with turn compensation, 25-frame smoothing, fitted global scale); 1.178 m/s without turn compensation | https://arxiv.org/abs/1907.06989 |
| 3DCMA ego-speed RMSE / MAE | nuImages 1.297 / 0.974; KITTI 3.290 / 2.528 (presumably m/s); 64x64 input, 10-13 frames | https://arxiv.org/abs/2212.05432 |
| FlexiNet ego-speed RMSE | nuImages 1.136 m/s; KITTI 1.954 m/s | https://api.openalex.org/works/doi:10.1109%2FACCESS.2025.3562229 |
| EgoSpeed-SmartROI RMSE | KITTI 1.111 m/s; nuImages 0.617 m/s; leave-one-vehicle-out 1.819 +/- 0.041 m/s; 13 frames at 48x86 (gray + RAFT flow) | https://github.com/JeongHyeon2/Vehicle-Invariant-Ego-Speed-Estimation |
| Honda HDD image-only 20-frame CNN RMSE | 6.085 km/h (1.69 m/s); cross-dataset 19.17 km/h (5.33 m/s) | https://www.scitepress.org/publishedPapers/2023/121638/pdf/index.html |
| comma speed challenge MSE thresholds | <10 good, <5 better, <3 best; RMSE 3.16 / 2.24 / 1.73 m/s if labels are m/s | https://github.com/commaai/speedchallenge |
| Chesler comma speed challenge k-fold MSE | 5.06 (RMSE about 2.25 m/s) | https://github.com/ryanchesler/comma-speed-challenge |
| Assignment goal relative to literature | 0.5 m/s RMSE target vs best published learned monocular ego-speed RMSE of 0.617 m/s (nuImages, in-domain, speeds <20 m/s) | comparison |

## Recommendations

- Treat 0.5 m/s RMSE as beyond published monocular ego-speed results: the best learned in-domain result is 0.617 m/s and cross-vehicle results are about 1.8 m/s. Reaching it depends on exploiting the fixed camera and car, 20 fps, and full-segment offline smoothing.
- Use motion features, not single-frame appearance. Feed consecutive-frame pairs or short clips at 20 fps, ideally with explicit dense optical flow from a pretrained RAFT or PWC-Net (torchvision ships RAFT models; not checked in this session). Every successful ego-speed or VO method here is flow-based or flow-hybrid. Single-frame and appearance-heavy inputs overfit (Chesler, Voof).
- Keep resolution high enough for sub-pixel flow on the road. 1.2% speed accuracy needs about 0.16 px flow accuracy per ground point at full resolution, so average over the whole road region and many frames. Flow at about 1/2 to 1/4 of 1164x874 is a reasonable trade-off. Cropping to the road and lower image helps, but full-frame flow beat crops in Rill (0.977-1.178 vs 1.467+ m/s RMSE).
- Add a geometric prior or feature: v ≈ f*h*(dy/dt)/y^2 on the road plane, with f = 910 px and h ≈ 1.22 m (openpilot default). Use it as a baseline or extra input channel, and fit h (or one global scale) on training or validation data, as Rill and the camera-height papers do.
- Use auxiliary training targets that match the geometry: per-frame displacement from frame_positions_ecef (PackNet-style |t|=v*dT), gyro yaw rate (turn compensation cut Rill's RMSE from 1.178 to 0.977 m/s), and forward acceleration for temporal consistency. Do not feed any of them at inference.
- Exploit offline evaluation. Predict per frame, then smooth bidirectionally over the 1200-frame segment, for example with a temporal conv or GRU head or a Savitzky-Golay or Kalman smoother bounded by physical acceleration limits. Rill used 25-frame smoothing, and segment-level averaging is why VO t_err reaches below 2%.
- Validate only on held-out segments separated in time or drive. Random-frame splits leak, and an unshuffled tail split can be speed-biased. The provided val split, from a different drive, is the right proxy.
- Check whether validation/test segments come from the RAV4 (chunks 1-2) or the Civic. A different mount height or vehicle changes the metric scale. The leave-one-vehicle-out RMSE of 1.82 m/s vs 0.62 m/s in-domain shows how large this gap can be. If it applies, consider calibrating a global scale on validation.

## Open questions

- Do the assignment's validation/test segments come from the same vehicle and camera mount as most training segments (Civic vs RAV4 in comma2k19)? If not, there may be a camera-height scale shift.
- Is car_speed_km_h derived from CAN wheel speed or the vehicle speedometer, and does it carry a systematic bias or quantization relative to true speed (and GNSS frame velocities)? This sets the irreducible error floor and was not documented in the sources.
- Units of the 3DCMA RMSE/MAE are not stated in the paper (presumably m/s).
- The comma speedchallenge label units (assumed m/s) and the actual winning test MSE could not be verified from a primary source.
- DeepVO's original per-sequence KITTI numbers could not be retrieved (the ar5iv render was missing). Only an unofficial reimplementation's numbers were found, from TSformer-VO.
- No paper found evaluates X3D, SlowFast or VideoMAE for ego-speed regression, so whether pretrained video backbones beat flow + 2D/1D CNN on this task is open.
- The Monodepth2 and SfMLearner input specs (frame pairs or 3-frame snippets at 640x192, and 3/5-frame snippets at 416x128) were not re-verified this session.
- The IEEE paper 'An End to End Learning based Ego Vehicle Speed Estimation System' (ieeexplore 9640927, said to use CNN/LSTM, possibly on comma2k19) could not be accessed. Its numbers are unknown.

## Sources

- https://arxiv.org/abs/1905.02693
- https://ar5iv.labs.arxiv.org/html/1905.02693
- https://arxiv.org/abs/2212.05432
- https://ar5iv.labs.arxiv.org/html/2212.05432
- https://arxiv.org/abs/1907.06989
- https://ar5iv.labs.arxiv.org/html/1907.06989
- https://arxiv.org/abs/2103.00933
- https://ar5iv.labs.arxiv.org/html/2103.00933
- https://arxiv.org/abs/2011.00359
- https://ar5iv.labs.arxiv.org/html/2011.00359
- https://arxiv.org/abs/2305.06121
- https://arxiv.org/abs/2101.05995
- https://arxiv.org/abs/2009.03787
- https://arxiv.org/abs/1709.08429
- https://arxiv.org/abs/1812.05752
- https://github.com/commaai/comma2k19
- https://raw.githubusercontent.com/commaai/openpilot/v0.7/common/transformations/camera.py
- https://github.com/commaai/speedchallenge
- https://github.com/ryanchesler/comma-speed-challenge
- https://github.com/antoninodimaggio/Voof
- https://github.com/JeongHyeon2/Vehicle-Invariant-Ego-Speed-Estimation
- https://api.openalex.org/works/doi:10.1109%2FACCESS.2025.3562229
- https://www.scitepress.org/publishedPapers/2023/121638/pdf/index.html
- https://isprs-annals.copernicus.org/articles/V-2-2020/419/2020/
- https://arxiv.org/abs/1802.07094
- https://arxiv.org/abs/2608.17553
- https://arxiv.org/abs/2609.04201
- https://arxiv.org/abs/2601.09665
- https://ieeexplore.ieee.org/document/9640927/
