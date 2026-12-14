# Pitfalls: small-data regression methodology, loss choices, auxiliary targets, and hard visual conditions

Research angle `pitfalls-smalldata`. Collected 18 Oct 2026 during the literature sweep; confidence per finding as stated.

## Findings

- **In comma2k19, chunks 1-2 were recorded with a 2017 Toyota RAV4 and the remaining chunks with a 2016 Honda Civic. The two cars differ in camera/hood geometry and in their CAN speed sources. If the validation/test segments come from a different car than most training segments, that is a major domain shift, not just a different drive.**
  - Evidence: The comma2k19 README says chunks 1-2 come from dongle b0c9d2329ad1606b (RAV4) and the remaining chunks from dongle 99c94dc769b5d96e (Civic). The paper lists both vehicles and notes different antenna placement, with the RAV4 antenna on the roof giving about 15 dB stronger signal.
  - Source: https://github.com/commaai/comma2k19 ; https://ar5iv.arxiv.org/html/1812.05752
  - Confidence: high
- **In the comma2k19 processed_log, CAN car_speed and wheel_speeds are stored in m/s, each with its own timestamp array in seconds since device boot. Video frame_times are in the same boot-time clock. So per-frame speed labels must have been resampled or interpolated from the CAN timestamps onto the frame times. Neither the README nor the paper documents how this is done or what latency compensation is applied.**
  - Evidence: README: car_speed (m/s), steering_angle (deg), wheel_speeds [fl,fr,rl,rr] (m/s), each with a timestamp array in boot time; global_pose frame_times also in boot time. Neither the README nor the paper describes interpolation or latency handling. A third-party comma2k19 project notes that 'the vehicle's speed data has a higher temporal resolution than the camera's frame rate'.
  - Source: https://github.com/commaai/comma2k19 ; https://github.com/saethrej/ego-speed-estimation
  - Confidence: high
- **CAN speed resolution is 0.01 km/h on both cars. This quantization is negligible (about 0.0028 m/s) compared with the 0.5 m/s goal.**
  - Evidence: Honda DBC: WHEEL_SPEED_FL '(0.01,0) kph' (15 bit); ENGINE_DATA XMISSION_SPEED '(0.01,0) kph'; CAR_SPEED '(0.01,0) kph'. Toyota DBC: WHEEL_SPEED_* '(0.01,-67.67) km/h' (15 bit); SPEED (BO_ 180) '(0.01,0) km/h'.
  - Source: https://raw.githubusercontent.com/commaai/opendbc/master/opendbc/dbc/generator/honda/_honda_common.dbc ; https://raw.githubusercontent.com/commaai/opendbc/master/opendbc/dbc/generator/toyota/_toyota_2017.dbc
  - Confidence: high
- **CAN speed messages arrive at 50-100 Hz, much faster than the 20 fps camera. Interpolating them to frame times should add little error, as long as no large fixed latency exists. Which CAN signal the dataset's car_speed comes from is not documented.**
  - Evidence: openpilot v0.5.13 Honda CAN checks: ENGINE_DATA 100 Hz, WHEEL_SPEEDS 50 Hz, STEERING_SENSORS 100 Hz. Toyota: WHEEL_SPEEDS 80 Hz, STEER_ANGLE_SENSOR 80 Hz. The Hz meaning is inferred from the CANParser convention.
  - Source: https://raw.githubusercontent.com/commaai/openpilot/v0.5.13/selfdrive/car/honda/carstate.py ; https://raw.githubusercontent.com/commaai/openpilot/v0.5.13/selfdrive/car/toyota/carstate.py
  - Confidence: medium
- **Wheel-speed-based speed is unreliable near standstill. openpilot (Honda) blends transmission speed below about 6 m/s and uses XMISSION_SPEED < 1e-5 for standstill. Labels in the 0-2 m/s band may therefore be noisier or step-like.**
  - Evidence: v_weight is interpolated over v_wheel from 1 to 6 m/s (weights 0 to 1), and transmission speed is used at low speed. Code comment: 'STANDSTILL->WHEELS_MOVING bit can be noisy around zero, so use XMISSION_SPEED'.
  - Source: https://raw.githubusercontent.com/commaai/opendbc/master/opendbc/car/honda/carstate.py
  - Confidence: high
- **CAN speed is a vehicle-reported speed (wheel or transmission based, with a tire scale factor), not true ground speed. It can differ from true speed by a few percent. Within one car this is a consistent mapping a network can learn. Across cars (RAV4 vs Civic) the scale may differ.**
  - Evidence: openpilot multiplies wheel speeds by a per-car SPEED_FACTOR / wheelSpeedFactor. Toyota code sets vEgoCluster = vEgo * 1.015 ('minimum of all the cars'). That figure is about the dashboard display, not true speed.
  - Source: https://raw.githubusercontent.com/commaai/openpilot/v0.5.13/selfdrive/car/honda/carstate.py ; https://raw.githubusercontent.com/commaai/opendbc/master/opendbc/car/toyota/carstate.py
  - Confidence: medium
- **comma2k19 global poses come from a GNSS/INS/Vision optimizer (MSCKF with ORB features) and are aligned to video frames. Pose-derived speed (differences of frame_positions) is therefore an independent, frame-synchronous check on the CAN labels, usable to estimate label lag and scale. Absolute position error is around 1 m, so the differences need smoothing over many frames.**
  - Evidence: Table I estimated RMSE: RAV4 N/E/D 0.6/0.6/0.9 m; Civic 1.3/1.3/2 m; roll/pitch/yaw 0.20/0.20/0.25 deg. Poses come from tightly coupled GNSS/INS/Vision (Laika + ORB features + MSCKF). The release also includes frame_velocities (ECEF m/s).
  - Source: https://ar5iv.arxiv.org/html/1812.05752 ; https://github.com/commaai/comma2k19
  - Confidence: high
- **Sensor rates in comma2k19: camera 20 Hz (H.264), IMU (LSM6DS3 gyro and accelerometer) 100 Hz, u-blox GNSS 10 Hz, magnetometer 10 Hz, EON's integrated GNSS 1 Hz.**
  - Evidence: Stated in the paper's sensor section.
  - Source: https://ar5iv.arxiv.org/html/1812.05752
  - Confidence: high
- **Validation on shuffled frames leaks through neighbouring frames. Practitioners on the comma speed challenge found that honest temporal or K-fold validation gives much worse MSE than shuffled splits.**
  - Evidence: ryanchesler: 'I deemed a shuffled train-test split invalid because it was leaking information'. Prior work reported 'as low as 1.1 MSE' (believed optimistic). The author's unshuffled K-fold model got MSE 5.06 on comma data and 8.25 on custom data. He also notes that the final 20% chronological split is mostly slow driving, which artificially depresses loss. The sqrt of these MSEs gives RMSE of about 1.05 vs 2.25 (comma data) in label units.
  - Source: https://github.com/ryanchesler/comma-speed-challenge
  - Confidence: medium
- **Further anecdotes show large gaps between validation and test on the comma speed challenge. One validation MSE was lower than its training MSE, which suggests easy or leaky validation splits.**
  - Evidence: trillhause/deeps: train MSE 3.48, validation 1.4, test 3.5 (split method not stated). satyenrajpal: 90/10 split, train 4.4575, val 1.089. rey-allan: random frame split, dev MSE 5.22, no test score. shellordie: test MSE 37.41 (MAE 4.78), method not stated.
  - Source: https://github.com/trillhause/deeps ; https://github.com/satyenrajpal/speed-prediction-challenge ; https://github.com/rey-allan/commaai-speed-challenge ; https://github.com/shellordie/commaai_speed_challenge
  - Confidence: low
- **Block or group cross-validation is nearly always more appropriate than random CV for predicting new data with dependence structure. Random CV seriously underestimates predictive error.**
  - Evidence: Roberts et al. 2017 (Ecography 40:913-929): ignoring dependence leads to serious underestimation of predictive error; block CV is 'nearly universally more appropriate than random cross-validation if the goal is predicting to new data'. Blocking can force extrapolation, so blocks should mimic the real train-test gap.
  - Source: https://www.biometrie.uni-freiburg.de/mitarbeiter/dormann/roberts-et-al-2017-ecography.pdf
  - Confidence: high
- **Repeatedly selecting on a finite validation set causes selection bias that can be 'surprisingly large'. Variance of the selection criterion matters as much as bias. This applies to any criterion evaluated on a finite sample.**
  - Evidence: Cawley & Talbot, JMLR 11:2079-2107 (2010), abstract.
  - Source: https://www.jmlr.org/papers/v11/cawley10a.html
  - Confidence: high
- **Theory: adaptively reusing a holdout of n independent samples k times can cause leaderboard error of order sqrt(k/n), via the boosting attack. Robust mechanisms such as the Ladder bound this at O(log^(1/3)(kn)/n^(1/3)). With 8 highly correlated segments, the effective n is small, so even tens of decisions can overfit.**
  - Evidence: Blum & Hardt 2015: Corollary 5.2 gives a leaderboard error lower bound of Omega(sqrt(k/n)) for the Kaggle-style mechanism under attack. Theorem 3.1 gives the Ladder bound O(log^(1/3)(kn)/n^(1/3)). Applying this to 8 segments is an inference.
  - Source: https://arxiv.org/abs/1502.04585
  - Confidence: medium
- **In practice, adaptive overfitting to a large holdout is usually small. The bigger generalisation drops come from distribution shift, which here is the different drive/session (and possibly a different car) of the val/test segments.**
  - Evidence: Roelofs et al. NeurIPS 2019 analysed more than 100 Kaggle competitions and found little evidence of substantial overfitting. Recht et al. 2019 found accuracy drops of 3-15% (CIFAR-10) and 11-14% (ImageNet) on new test sets, attributed to distribution shift rather than adaptive overfitting.
  - Source: https://papers.nips.cc/paper/9117-a-meta-analysis-of-overfitting-in-machine-learning ; https://arxiv.org/abs/1902.10811
  - Confidence: high
- **Held-out ego-speed benchmarks from published work: the best results on proper splits are about 0.6-1.3 m/s RMSE within one dataset and 1.8-6 m/s across vehicles or datasets. The 0.5 m/s goal is beyond what is published, though comma2k19 offers a single route, 20 fps and offline smoothing.**
  - Evidence: 3DCMA (arXiv 2212.05432): nuImages RMSE 1.297 / MAE 0.974; KITTI RMSE 3.290 / MAE 2.528; nuImages-to-KITTI RMSE 5.880 (units m/s, inferred). Removing the lane-mask channel raised RMSE 1.297 to 1.698 (nuImages) and 3.290 to 4.437 (KITTI). EgoSpeed-SmartROI: leave-one-vehicle-out RMSE 1.819 +/- 0.041 m/s vs FlexiNet 2.365; KITTI to KITTI 1.111; nuImages to nuImages 0.617; nuImages to KITTI 1.980 m/s. Uses SmoothL1 loss and 13-frame clips. KITTI flow+depth (arXiv 1907.06989): RMSE < 1 m/s.
  - Source: https://arxiv.org/html/2212.05432 ; https://github.com/JeongHyeon2/Vehicle-Invariant-Ego-Speed-Estimation ; https://arxiv.org/abs/1907.06989
  - Confidence: medium
- **A known failure mode is the ego vehicle stopped while other traffic crosses or moves. Motion-based inputs then produce false non-zero speed.**
  - Evidence: BelixRogner (r2plus1d_18): predictions for frames 1130-1618 were hard-set to 0.0 because 'the model failed to learn that edge case (traffic moving sideways while the car is stopped)'. That hack is not allowed here. rey-allan: with motion history images, when the car is stopped and other vehicles cross in front, the model predicts incorrect speeds.
  - Source: https://github.com/BelixRogner/SpeedChallenge ; https://github.com/rey-allan/commaai-speed-challenge
  - Confidence: medium
- **Common mitigations: crop the sky and hood; restrict input to a road band; use clip-based temporal models; ensemble over folds; and smooth predictions temporally. Smoothing reduces MSE substantially, but causal smoothing lags during acceleration. Since future frames are allowed here, centred or bidirectional smoothing avoids the lag.**
  - Evidence: voof: 'The majority of the sky and car hood are then cropped' and an 80/20 unshuffled split. BelixRogner: crop rows 260:360 of a 480-row frame, resize to 96x96, 5-fold clip CV (50 clips, every 5th held out), validation MSE about 0.3, fold ensemble plus a 100-frame moving average, augmentations of frame skipping with doubled target, horizontal flip, and repeated frames with 0 target. jancervenka: a Kalman filter cut validation MSE from 11.98 to 7.42 but 'fails when the vehicle starts to accelerate'. ryanchesler: a rolling mean improved loss but delayed predictions.
  - Source: https://github.com/antoninodimaggio/voof ; https://github.com/BelixRogner/SpeedChallenge ; https://github.com/jancervenka/speed-challenge ; https://github.com/ryanchesler/comma-speed-challenge
  - Confidence: medium
- **Background clutter and non-cohesive motion (other vehicles) confuse ego-speed networks. An attention mask on the road or lane region reduced RMSE by about 24-26%.**
  - Evidence: 3DCMA discussion: background clutter and non-cohesive motion 'often confused the model'. Lane-mask ablation shown in the numbers above. Scarce high-speed data limits highway use.
  - Source: https://arxiv.org/html/2212.05432
  - Confidence: medium
- **MSE is the loss consistent with the RMSE metric, since the conditional mean minimises expected squared error. L1 targets the median and Huber something between the two. Robust losses help only when large residuals are label noise rather than real hard cases. Published ego-speed work uses both L2 (3DCMA) and SmoothL1 (EgoSpeed-SmartROI) without an MSE vs Huber ablation on RMSE.**
  - Evidence: Standard decision theory (squared loss is minimised by the conditional mean). 3DCMA states an L2 loss. EgoSpeed-SmartROI states SmoothL1. No head-to-head ablation was found.
  - Source: https://arxiv.org/html/2212.05432 ; https://github.com/JeongHyeon2/Vehicle-Invariant-Ego-Speed-Estimation
  - Confidence: medium
- **If speed-dependent heteroscedastic noise is modelled with a Gaussian NLL head, naive NLL training can give 'very poor but stable' mean estimates. beta-NLL (loss weighted by predicted variance^beta) improves RMSE and log-likelihood. For an RMSE metric, the safest choice is an MSE mean head, with any variance head trained via beta-NLL or detached.**
  - Evidence: Seitzer et al. ICLR 2022 abstract: beta-NLL 'improves both RMSE and log-likelihood' across domains and is more robust to hyperparameters.
  - Source: https://arxiv.org/abs/2203.09168
  - Confidence: high
- **Evidence that auxiliary targets help is generic, not specific to speed. No paper was found with a clean ablation showing that auxiliary acceleration, yaw-rate, steering or wheel-speed heads improve monocular speed RMSE. Badly weighted or unrelated auxiliary tasks can hurt the main task.**
  - Evidence: Kendall et al. CVPR 2018: uncertainty-weighted multi-task learning outperforms separate single-task models (depth/segmentation). VLocNet (arXiv 1803.03642): visual-odometry auxiliary task improves localisation; alternating optimisation gave 28.99% / 18.47% lower translation/rotation error than joint optimisation. Liebel & Koerner 2018: auxiliary tasks 'can indeed boost network performance' (qualitative). XVO (arXiv 2309.16772): auxiliary tasks help VO, but 'unrelated or noisy supervision can... result in a detrimental effect'. Yang et al. 2018 (arXiv 1801.06734): joint speed and steering prediction improved steering accuracy.
  - Source: https://arxiv.org/abs/1705.07115 ; https://arxiv.org/pdf/1803.03642 ; https://arxiv.org/abs/1805.06334 ; https://arxiv.org/pdf/2309.16772 ; https://arxiv.org/pdf/1801.06734
  - Confidence: medium
- **The comma speed challenge's informal thresholds were MSE < 10 good, < 5 better, < 3 'heart', on a separate test video. Even 'heart' corresponds to RMSE of about 1.7 label units, far above 0.5 m/s. Its single 20,400-frame training video is a much smaller and less diverse set than 60 comma2k19 segments.**
  - Evidence: README: train.mp4 has 20400 frames at 20 fps; test.mp4 is a different video of 10798 frames; evaluated by MSE; '<10 is good. <5 is better. <3 is heart.' The README does not state label units, commonly assumed to be m/s (unverified).
  - Source: https://github.com/commaai/speedchallenge
  - Confidence: high
- **Camera-to-CAN timestamp latency for comma EON logs could not be verified from any primary source. Lag can be estimated empirically by cross-correlating CAN speed with pose-derived speed or with model predictions.**
  - Evidence: Searches of the comma2k19 README, the paper and the openpilot docs found no statement on camera/CAN latency or interpolation.
  - Source: https://github.com/commaai/comma2k19
  - Confidence: low

## Numbers

| What | Value | Source |
|---|---|---|
| comma2k19 camera rate | 20 Hz (H.264) | https://ar5iv.arxiv.org/html/1812.05752 |
| comma2k19 IMU (gyro and accelerometer) rate | 100 Hz | https://ar5iv.arxiv.org/html/1812.05752 |
| comma2k19 u-blox GNSS rate | 10 Hz | https://ar5iv.arxiv.org/html/1812.05752 |
| comma2k19 size | 2019 one-minute segments, >33 h, 20 km of CA-280 | https://ar5iv.arxiv.org/html/1812.05752 |
| comma2k19 pose RMSE, RAV4 (N/E/D) | 0.6 / 0.6 / 0.9 m; roll/pitch/yaw 0.20/0.20/0.25 deg | https://ar5iv.arxiv.org/html/1812.05752 |
| comma2k19 pose RMSE, Civic (N/E/D) | 1.3 / 1.3 / 2 m; roll/pitch/yaw 0.20/0.20/0.25 deg | https://ar5iv.arxiv.org/html/1812.05752 |
| Vehicle split in comma2k19 | Chunks 1-2 RAV4 (dongle b0c9d2329ad1606b); chunks 3-10 Civic (dongle 99c94dc769b5d96e) | https://github.com/commaai/comma2k19 |
| Honda CAN speed resolution (WHEEL_SPEEDS, XMISSION_SPEED, CAR_SPEED) | 0.01 km/h (= 0.0028 m/s) | https://raw.githubusercontent.com/commaai/opendbc/master/opendbc/dbc/generator/honda/_honda_common.dbc |
| Toyota CAN speed resolution (WHEEL_SPEEDS offset -67.67 km/h; SPEED) | 0.01 km/h | https://raw.githubusercontent.com/commaai/opendbc/master/opendbc/dbc/generator/toyota/_toyota_2017.dbc |
| Honda CAN message rates (openpilot v0.5.13) | ENGINE_DATA 100 Hz, WHEEL_SPEEDS 50 Hz, STEERING_SENSORS 100 Hz, VSA_STATUS 50 Hz | https://raw.githubusercontent.com/commaai/openpilot/v0.5.13/selfdrive/car/honda/carstate.py |
| Toyota CAN message rates (openpilot v0.5.13) | WHEEL_SPEEDS 80 Hz, STEER_ANGLE_SENSOR 80 Hz | https://raw.githubusercontent.com/commaai/openpilot/v0.5.13/selfdrive/car/toyota/carstate.py |
| openpilot Honda low-speed blend band (transmission vs wheel speed) | 1 to 6 m/s | https://raw.githubusercontent.com/commaai/openpilot/v0.5.13/selfdrive/car/honda/carstate.py |
| openpilot speed Kalman filter step and gain | dt = 0.01 s; K = [0.1229, 0.2967] | https://raw.githubusercontent.com/commaai/openpilot/v0.5.13/selfdrive/car/honda/carstate.py |
| Comma speed challenge: shuffled-split MSE reported by prior work vs honest K-fold | ~1.1 MSE (RMSE ~1.05) vs 5.06 MSE (RMSE ~2.25) on comma data, 8.25 MSE (RMSE ~2.87) on custom data; units probably (m/s)^2, unverified | https://github.com/ryanchesler/comma-speed-challenge |
| Comma speed challenge train/val/test MSE (deeps) | 3.48 / 1.4 / 3.5 (RMSE 1.87 / 1.18 / 1.87) | https://github.com/trillhause/deeps |
| Comma speed challenge: 5-fold clip CV validation MSE (r2plus1d_18) | ~0.3 (RMSE ~0.55), validation only, no test score | https://github.com/BelixRogner/SpeedChallenge |
| Kalman smoothing effect on validation MSE | 11.98 to 7.42 (RMSE 3.46 to 2.72) | https://github.com/jancervenka/speed-challenge |
| Comma speed challenge thresholds | MSE <10 good, <5 better, <3 heart (RMSE <3.16, <2.24, <1.73) | https://github.com/commaai/speedchallenge |
| Comma speed challenge data size | train 20,400 frames, test 10,798 frames, 20 fps | https://github.com/commaai/speedchallenge |
| 3DCMA ego-speed RMSE / MAE (likely m/s), nuImages test | 1.297 / 0.974 (ViViT 1.782 / 1.326) | https://arxiv.org/html/2212.05432 |
| 3DCMA ego-speed RMSE / MAE, KITTI drive-split test | 3.290 / 2.528 | https://arxiv.org/html/2212.05432 |
| 3DCMA cross-dataset (nuImages train, KITTI test) RMSE | 5.880 | https://arxiv.org/html/2212.05432 |
| 3DCMA lane-mask attention ablation, RMSE without vs with | nuImages 1.698 vs 1.297; KITTI 4.437 vs 3.290 (about -24% / -26%) | https://arxiv.org/html/2212.05432 |
| EgoSpeed-SmartROI leave-one-vehicle-out RMSE / MAE | 1.819 +/- 0.041 / 1.300 +/- 0.024 m/s (FlexiNet 2.365 / 1.781; 3DCMA 3.250 / 2.617) | https://github.com/JeongHyeon2/Vehicle-Invariant-Ego-Speed-Estimation |
| EgoSpeed-SmartROI public-dataset RMSE | KITTI to KITTI 1.111 m/s; nuImages to nuImages 0.617 m/s; nuImages to KITTI 1.980 m/s | https://github.com/JeongHyeon2/Vehicle-Invariant-Ego-Speed-Estimation |
| KITTI flow+depth ego-speed RMSE | < 1 m/s | https://arxiv.org/abs/1907.06989 |
| VLocNet alternating vs joint multi-task optimisation | 28.99% lower translation error, 18.47% lower rotation error | https://arxiv.org/pdf/1803.03642 |
| Adaptive holdout reuse lower bound (boosting attack) | Omega(sqrt(k/n)) leaderboard error; Ladder O(log^(1/3)(kn)/n^(1/3)) | https://arxiv.org/abs/1502.04585 |
| Accuracy drop on new test sets (distribution shift) | CIFAR-10 3-15%; ImageNet 11-14% | https://arxiv.org/abs/1902.10811 |
| Label lag error, inferred (not sourced) | error ~ a*tau; tau = 0.05-0.1 s at a_rms ~0.3-0.5 m/s^2 gives ~0.015-0.05 m/s RMS, negligible vs 0.5 m/s if labels are interpolated from 50-100 Hz CAN | inference from https://ar5iv.arxiv.org/html/1812.05752 and openpilot carstate rates |
| Goal in label units | 0.5 m/s = 1.8 km/h RMSE; about 4.5-5% of the speed std (36-41 km/h) | task setting (arithmetic) |

## Recommendations

- Splitting: never split by frame. Treat each 1-minute segment as the atomic group, and group further by drive/session (consecutive segments of the same route and time share lighting and traffic). Use GroupKFold, e.g. 5 folds of 12 segments each, ideally with whole drives kept together, on the 60 training segments for most model and hyperparameter choices. Report the mean and the per-segment spread of fold RMSE.
- Check the vehicle and dongle identity of the train, val and test segments (comma2k19 chunks 1-2 are RAV4, the rest Civic; segment names include the dongle ID). If val/test are RAV4 and training is mostly Civic, or the reverse, this is the main risk. Make sure the matching-car training segments carry weight in training, and build CV folds that hold out the minority car or drive to simulate the shift.
- Validation protocol: 8 segments are really about 8 roughly independent units, not 9,600 samples. Use the official validation set for a handful of decisions only (say 5-10 comparisons). Pre-register a fixed rule for the final checkpoint (e.g. last epoch of a fixed schedule, or EMA weights) instead of picking the best epoch on val. Decide most choices with training-fold CV. Report per-segment val RMSE and a segment-level bootstrap confidence interval; treat differences under about 0.1-0.2 m/s as noise unless they hold up across CV folds.
- After choosing hyperparameters, retrain on train+val (68 segments) with the fixed recipe and epoch count. Since CV can only reflect, not reduce, val/test shift, prefer recipes that are stable across folds over ones that are best on average.
- Loss: use plain MSE on a standardised target, e.g. (v - mean)/std in m/s, to match the RMSE metric. If outliers or label glitches hurt early training, use Huber/SmoothL1 with a delta of about 1-2 std of the residual for warm-up, then fine-tune with MSE. Avoid L1 as the final objective. If you add a variance head, train it with beta-NLL (beta about 0.5) or keep it separate, so the mean prediction stays MSE-optimal.
- Report errors by speed bin (0-2, 2-10, 10-25, 25-42 m/s) and on stop-and-go and transition frames. RMSE is dominated by rare large errors (standstill with crossing traffic, accelerating from rest), so check whether a few segments dominate.
- Prediction in m/s or km/h does not matter for MSE beyond scale; standardise the target for optimisation. Convert back to the column the grader uses (car_speed_km_h) and verify the units exactly. Clamp predictions to at least 0.
- Auxiliary targets: add cheap heads for forward acceleration (or d(speed)/dt computed from labels, which is gravity-free and cleaner than the IMU accelerometer), yaw rate (gyro), steering angle and mean wheel speed. Weight them with learned uncertainty (Kendall) or small fixed weights, and confirm with CV that they help. Evidence for speed-specific gains is absent, so treat them as a tested hypothesis, not a default. Also consider a pose-derived speed from frame_positions as a frame-synchronous auxiliary target or sanity check.
- Label audit: compute speed from frame_positions differences (smoothed over about 0.5-1 s) and cross-correlate with car_speed per segment to estimate lag (in frames) and scale. Also compare car_speed with the mean wheel speed. If a consistent lag over 1 frame appears, shift the labels for training, or let the model use future frames. Quantify the label noise floor this way before chasing 0.5 m/s.
- Hard conditions: crop the sky and hood (fixed crop to the road band), or add a lane/road attention mask, which gave a 24-26% RMSE reduction in 3DCMA. Use multi-frame clips (about 0.5-1 s) and segment-level offline smoothing that is centred and bidirectional (e.g. a Savitzky-Golay or RTS smoother, or a bidirectional GRU over per-frame embeddings across the whole segment), since future frames are allowed. Include standstill-specific augmentation (repeated frames with target 0) and a check for frames where the ego vehicle is stopped while other traffic moves.
- Augmentation consistent with physics: temporal stride augmentation (skip k frames and multiply the target by k) extends coverage of high speeds. Horizontal flip is valid for speed. Brightness and colour jitter and simulated blur cover night and rain domain gaps. Avoid spatial scaling or cropping jitter that changes the pixels-per-metre geometry, unless that is intended.
- The 0.5 m/s goal exceeds published held-out monocular results (about 0.6-1.3 m/s RMSE within one dataset, 1.8-6 m/s cross-domain). Plan on segment-level temporal integration and fold or seed ensembling to get there, and set a realistic fallback target of about 1 m/s.

## Open questions

- Which CAN signal does comma2k19 'car_speed' come from (Honda XMISSION_SPEED, CAR_SPEED or the wheel-speed mean; Toyota SPEED message), and how was it resampled to frame times in the local CSV (nearest, linear, or with latency compensation)? Not documented in the README or paper.
- What is the timestamp latency between EON camera frame_times (start or end of exposure) and CAN receive timestamps? Unverified; estimate empirically from pose-derived speed.
- Are the local val/test segments from the RAV4 (chunks 1-2) or the Civic, and do they include night, rain or traffic jams that are rare in training? This needs checking by the coordinator from segment and dongle IDs and image statistics.
- What is the precision of frame_positions_ecef in the local CSV (stored in km)? If rounded, pose-derived speed may be too noisy to use as an audit or auxiliary target.
- Are the comma speed challenge label units m/s or mph, and were the test labels ever released? Third-party 'test MSE' numbers cannot be verified.
- No primary source was found that ablates auxiliary acceleration, yaw-rate or steering heads for monocular speed regression. Their benefit must be tested via CV.
- No head-to-head study was found of MSE vs Huber vs L1 on RMSE for ego-speed regression.

## Sources

- https://arxiv.org/pdf/1812.05752
- https://ar5iv.arxiv.org/html/1812.05752
- https://github.com/commaai/comma2k19
- https://raw.githubusercontent.com/commaai/opendbc/master/opendbc/dbc/generator/honda/_honda_common.dbc
- https://raw.githubusercontent.com/commaai/opendbc/master/opendbc/dbc/generator/toyota/_toyota_2017.dbc
- https://raw.githubusercontent.com/commaai/opendbc/master/opendbc/car/honda/carstate.py
- https://raw.githubusercontent.com/commaai/opendbc/master/opendbc/car/toyota/carstate.py
- https://raw.githubusercontent.com/commaai/openpilot/v0.5.13/selfdrive/car/honda/carstate.py
- https://raw.githubusercontent.com/commaai/openpilot/v0.5.13/selfdrive/car/toyota/carstate.py
- https://github.com/commaai/speedchallenge
- https://github.com/ryanchesler/comma-speed-challenge
- https://github.com/jancervenka/speed-challenge
- https://github.com/trillhause/deeps
- https://github.com/BelixRogner/SpeedChallenge
- https://github.com/rey-allan/commaai-speed-challenge
- https://github.com/satyenrajpal/speed-prediction-challenge
- https://github.com/shellordie/commaai_speed_challenge
- https://github.com/antoninodimaggio/voof
- https://github.com/saethrej/ego-speed-estimation
- https://github.com/JeongHyeon2/Vehicle-Invariant-Ego-Speed-Estimation
- https://arxiv.org/html/2212.05432
- https://arxiv.org/abs/1907.06989
- https://www.biometrie.uni-freiburg.de/mitarbeiter/dormann/roberts-et-al-2017-ecography.pdf
- https://www.jmlr.org/papers/v11/cawley10a.html
- https://arxiv.org/abs/1502.04585
- https://papers.nips.cc/paper/9117-a-meta-analysis-of-overfitting-in-machine-learning
- https://arxiv.org/abs/1902.10811
- https://arxiv.org/abs/2203.09168
- https://arxiv.org/abs/1705.07115
- https://arxiv.org/pdf/1803.03642
- https://arxiv.org/abs/1805.06334
- https://arxiv.org/pdf/2309.16772
- https://arxiv.org/pdf/1801.06734
