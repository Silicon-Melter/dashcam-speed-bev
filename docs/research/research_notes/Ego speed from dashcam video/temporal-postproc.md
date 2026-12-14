# Temporal modelling, smoothing, TTA and ensembling for per-frame speed regression

Research angle `temporal-postproc`. Collected 18 Oct 2026 during the literature sweep; confidence per finding as stated.

## Findings

- **No primary source reports clean before/after RMSE numbers for smoothing on the comma.ai speed challenge. The evidence is qualitative or comes from setups without a held-out split. The best-documented solution (R(2+1)D, ensemble of 5, moving average of 100 frames) reports validation MSE only without averaging, and no test score.**
  - Evidence: BelixRogner README: r2plus1d_18 on a 100x640 crop resized to 96x96; training samples 'every 2nd frame and take double the velocity'; horizontal flip; 'about 0.3 mse on average without averaging' on 5 interleaved 80/20 clip splits; test pipeline = 'average of the 5 models' + 'moving average of length 100'; also hard-set frames 1130-1618 to 0.0 for a stopped-with-cross-traffic case. Chesler: rolling mean 'showed significant boost in terms of validation loss' but 'delayed predictions ... for a few frames'; no window or numbers given.
  - Source: https://github.com/BelixRogner/SpeedChallenge ; https://github.com/ryanchesler/comma-speed-challenge
  - Confidence: high
- **Comma speed-challenge numbers in public repos are mostly not comparable. They use shuffled or same-drive splits that leak. The few truly held-out numbers (the comma test video) are much worse than validation numbers.**
  - Evidence: leoadberg: train MSE ~1 vs comma test MSE 13 (m/s)^2. Chesler rejected shuffled splits as leaking; he found unshuffled 80/20 split optimistic because the last 20% is slow driving, so used K-fold; final 5.06 MSE on comma data. Stanford CS229 report randomly shuffled frame pairs 80/20 and got 91% bucket accuracy, a leaky protocol. Its saliency maps showed the net used hood/dashboard shake as a speed cue, a shortcut that may not transfer across cars or drives.
  - Source: https://github.com/leoadberg/speedchallenge ; https://github.com/ryanchesler/comma-speed-challenge ; https://cs229.stanford.edu/proj2017/final-reports/5244226.pdf
  - Confidence: high
- **On KITTI with held-out drives, an optical-flow + depth pipeline reached <1 m/s RMSE after a final temporal box filter of 25 frames (2.5 s at 10 Hz). Smoothing applied at the pixel level (before speed regression) gave only marginal gains and sometimes hurt.**
  - Evidence: Rill 2019: 'aggregated vectors are temporally smoothed using a 1D convolution of size 25 with equal weights'. Table 6 (cropG), pixel-level smoothing E3 vs base: PWC+MonoDepth 1.467 -> 1.865 m/s (worse); PWC+MegaDepth 1.915 -> 1.908; FlowNet2 2.921 -> 2.919. Best full frame 1.178 m/s; with turn compensation 0.977 m/s. Caveats: 15 KITTI drives; one global scale factor fitted on the same recordings (in-sample); no ablation of the final 25-tap smoother.
  - Source: https://arxiv.org/abs/1907.06989
  - Confidence: high
- **In video regression where per-frame errors are mostly low-frequency (bias-like), classical smoothing removes jitter but barely lowers the position error. A learned temporal refiner does somewhat better. This is the main warning against expecting large RMSE gains from smoothing alone.**
  - Evidence: SmoothNet supp. Table 3 (Human3.6M, FCN estimator), MPJPE (mm) / Accel error: input 54.55 / 19.17; One-Euro 55.20 / 3.80 (worse); Savitzky-Golay 53.48 / 1.34 (-2.0%); Gaussian1d 53.67 / 2.43 (-1.6%); SmoothNet 52.72 / 1.03 (-3.4%). Main paper: SmoothNet cuts VIBE Accel by 86.88% but MPJPE by only 8.82% on AIST++ (VIBE input Accel 31.65, MPJPE 107.41).
  - Source: https://ar5iv.labs.arxiv.org/html/2112.13715 ; https://arxiv.org/abs/2112.13715
  - Confidence: high
- **A learned temporal model (dilated 1D temporal convolution) over per-frame inputs beats a single-frame model by about 10% in mean error. A causal model gets about half that gain. Velocity (jitter) error falls by 76%. This was on a large dataset; with few training sequences the gain is unverified.**
  - Evidence: VideoPose3D Table 1 (Protocol 1, Human3.6M): single-frame 51.8 mm; 243 frames causal 49.0 mm; 243 frames full (bidirectional) conv 46.8 mm. Table 2: velocity error 11.6 -> 2.8 mm/frame. Table 5: receptive field 27f 40.6, 81f 38.7, 243f 37.8 mm (GT 2D inputs).
  - Source: https://arxiv.org/abs/1811.11742
  - Confidence: high
- **Bidirectional/non-causal context is worth about twice the gain of causal context. Evaluation is offline here, so centered (non-causal) temporal models and smoothers should be used.**
  - Evidence: VideoPose3D: causal 49.0 mm vs full 46.8 mm vs single-frame 51.8 mm. Chesler notes a trailing rolling mean causes lag ('delayed predictions ... for a few frames').
  - Source: https://arxiv.org/abs/1811.11742 ; https://github.com/ryanchesler/comma-speed-challenge
  - Confidence: high
- **CNN-LSTM over raw frames and longer frame histories did not help in the comma challenge for one careful practitioner. Most of the temporal information came from optical-flow pairs.**
  - Evidence: Chesler: CNN-LSTM on full frames gave 'lackluster performance'; history tested from 16 down to 1 frames: 'the benefit of increased frame history was not worth the additional computation cost'; final model 'did not exploit any temporal aspect ... beyond what was captured by the optical flow'.
  - Source: https://github.com/ryanchesler/comma-speed-challenge
  - Confidence: medium
- **Horizontal-flip TTA in a dense geometric regression task (self-supervised depth, held-out Eigen test split) gives a consistent but small RMSE reduction of about 1.3-2.2%.**
  - Evidence: Monodepth2 supp. Table 10, RMSE in m. M 640x192: 4.863 -> 4.754 (-2.2%). M 1024x320: 4.701 -> 4.607 (-2.0%). S: 4.960 -> 4.891 (-1.4%). MS: 4.750 -> 4.687 (-1.3%). M w/o pretraining: 5.142 -> 5.072 (-1.4%).
  - Source: https://arxiv.org/abs/1806.01260
  - Confidence: high
- **Ensembling does not automatically lower RMSE. In the deep-ensembles paper, a 5-network ensemble had no better RMSE than a single network on small UCI regression sets. Gains depend on member diversity (error covariance).**
  - Evidence: Lakshminarayanan et al. 2017 Table 2, RMSE ML-1 (single) vs ML-5 (ensemble): Boston 3.17 vs 3.28; Concrete 6.08 vs 6.03; Energy 2.11 vs 2.09; Protein 4.64 vs 4.71; Yacht 1.43 vs 1.58. Error bars overlap. Brown et al. 2005: ensemble MSE decomposes into bias^2 + var/M + (1-1/M)*covariance, so correlated members limit the gain.
  - Source: https://arxiv.org/abs/1612.01474 ; https://www.jmlr.org/papers/volume6/brown05a/brown05a.pdf
  - Confidence: high
- **The statistical expectation for averaging is a factor of 1/sqrt(n) only for independent errors. With equicorrelated errors (correlation rho) the averaged MSE is sigma^2*(rho + (1-rho)/n). For AR(1)-autocorrelated per-frame errors, a window of n frames acts like only n_eff = n(1-rho)/(1+rho) independent samples.**
  - Evidence: AR(1) effective sample size n(1-rho)/(1+rho), finite-n exact form {n(1-rho)+2rho}/(1+rho) (arXiv 2112.09840 Prop. 1). Equicorrelated-average formula is standard and consistent with the Brown et al. bias-variance-covariance decomposition.
  - Source: https://arxiv.org/pdf/2112.09840 ; https://arxiv.org/pdf/0808.3004 ; https://www.jmlr.org/papers/volume6/brown05a/brown05a.pdf
  - Confidence: high
- **For white noise, an m-point moving average reduces noise std to sqrt(1/m)*sigma. A quadratic/cubic Savitzky-Golay filter reduces it to sqrt(3(3m^2-7)/(4m(m^2-4)))*sigma: less noise reduction, but less distortion of curvature (accel/decel transitions).**
  - Evidence: Wikipedia SG article formulas. Schafer 2011 (IEEE SPM 28(4):111-117) is the primary reference. MathWorks: longer windows improve noise suppression but cause ringing near transients.
  - Source: https://en.wikipedia.org/wiki/Savitzky%E2%80%93Golay_filter ; https://www.mathworks.com/help/signal/ref/sgolayfilt.html
  - Confidence: medium
- **A centered moving average is exactly unbiased for constant acceleration (speed linear in time). Bias appears only through jerk: bias = j*dt^2*s(s+1)/6 for a window of 2s+1 samples. At 20 Hz a 2.05 s window (s=20) gives bias about 0.175*j m/s per m/s^3 of jerk. A trailing (causal) window of length L instead lags by L/2, giving bias a*L/2 (0.6 m/s at a = 3 m/s^2 with L = 0.4 s).**
  - Evidence: Derived analytically: mean of k^2 over k=-s..s equals s(s+1)/3. Not taken from a published speed-estimation paper.
  - Source: derivation (no external source)
  - Confidence: low
- **A frame pair (t-k, t) measures the average speed over [t-k, t], centered at t-k/2. Labelling it with v(t) builds in a lag error of about a*k*dt/2. At |a| = 3 m/s^2 this is 0.075 m/s for k=1, 0.3 m/s for k=4 and 0.6 m/s for k=8: large relative to a 0.5 m/s RMSE goal. Centered pairs or stacks (t-k/2 ... t+k/2) avoid it, and they are allowed because future frames may be used.**
  - Evidence: Kinematic derivation. BelixRogner used stride-2 sampling with doubled target as augmentation, which shows stride/target coupling matters.
  - Source: derivation; https://github.com/BelixRogner/SpeedChallenge
  - Confidence: low
- **Image motion spans about two orders of magnitude over the 0-42 m/s range. This supports multi-stride inputs: large strides give measurable displacement at low speed, small strides avoid huge displacements and occlusion at high speed.**
  - Evidence: comma EON intrinsics: focal 910 px, frame 1164x874. A ground point 10 m ahead with camera height ~1.2 m (assumed) sits ~109 px below the horizon; its vertical flow is about f*h*d/(Z(Z-d)). At 1 m/s, stride 1 (d = 0.05 m) gives ~0.55 px at full resolution (~0.27 px at half resolution). At 40 m/s, stride 1 (d = 2 m) gives ~27 px. Classical VO literature: points with low 2D motion dominate pose error (Fanfani et al. 2016 keyframe selection by temporal disparity).
  - Source: https://raw.githubusercontent.com/commaai/openpilot/v0.6/common/transformations/camera.py ; https://flore.unifi.it/bitstream/2158/1071663/5/MVA2016.pdf
  - Confidence: medium
- **An RTS (fixed-interval) Kalman smoother uses future data and suits offline estimation. comma.ai's own Kalman library runs the filter backwards with an RTS smoother to make offline Kalman estimates competitive with global optimizers. Noise covariances can be learned from the noisy prediction sequence itself via EM (pykalman kf.em(measurements)), so no test labels are needed.**
  - Evidence: commaai/rednose README: 'to make our kalman filter competitive with global optimizers we can run the filter backwards using an RTS smoother'. pykalman README: 'kf = kf.em(measurements, n_iter=5)', '(smoothed_state_means, smoothed_state_covariances) = kf.smooth(measurements)'.
  - Source: https://github.com/commaai/rednose ; https://github.com/pykalman/pykalman
  - Confidence: high
- **scipy savgol_filter with mode='interp' (the default) fits a polynomial to the last window_length samples at each edge rather than padding. This matters for 1200-frame segments, where a 41-tap window affects the first and last 20 frames (3.3% of frames).**
  - Evidence: scipy docs: 'When the interp mode is selected (the default), no extension is used. Instead, a degree polyorder polynomial is fit to the last window_length values of the edges'.
  - Source: https://docs.scipy.org/doc/scipy/reference/generated/scipy.signal.savgol_filter.html
  - Confidence: high
- **Published held-out monocular ego-speed results are around 1-3 m/s RMSE. The 0.5 m/s target is ambitious. Per-frame noise reduction from smoothing, TTA and ensembling will not reach it if bias dominates (scale, domain shift).**
  - Evidence: 3DCMA (arXiv 2212.05432), held-out drives, RMSE (speed axis in m/s): nuImages 1.297 (ViViT 1.782; 3D-CNN w/o masked attention 1.698); KITTI 3.290 (ViViT 5.024). Cross-dataset nuImages->KITTI 5.880. Rill KITTI 0.977-1.178 m/s (in-sample scale). Chalmers thesis (Volvo truck, separate test video, 871k training frames, consecutive-frame pairs, speeds up to ~40 km/h): forward 0.751 km/h RMSE; on KITTI 3.906 km/h.
  - Source: https://arxiv.org/abs/2212.05432 ; https://arxiv.org/abs/1907.06989 ; https://odr.chalmers.se/items/f6540973-2c6f-4718-9fab-a706b2d698b0/full
  - Confidence: medium
- **Stopped-vehicle frames with moving cross traffic are a known failure mode. Flow-based models predict nonzero speed there, and smoothing cannot fix it. One comma solution hard-coded zeros by hand, which is not allowed here.**
  - Evidence: BelixRogner: 'predictions from frame 1130 to 1618 set to 0.0, because the model wasn't able to learn the edge case ... (traffic moving sideways while car stands still)'. leoadberg: cross traffic creates outliers above true speed.
  - Source: https://github.com/BelixRogner/SpeedChallenge ; https://github.com/leoadberg/speedchallenge
  - Confidence: high

## Numbers

| What | Value | Source |
|---|---|---|
| comma speed challenge grading thresholds (MSE on test video, speed in m/s) | <10 good, <5 better, <3 'heart' (m/s)^2 = RMSE <3.16, <2.24, <1.73 m/s | https://github.com/commaai/speedchallenge |
| comma speed challenge data | train 20,400 frames, test 10,798 frames, 20 fps | https://github.com/commaai/speedchallenge |
| BelixRogner R(2+1)D validation MSE without averaging (clip-interleaved 80/20, same drive) | ~0.3 (m/s)^2 = RMSE ~0.55 m/s; test pipeline: 5-model ensemble + 100-frame (5 s) moving average; no test score reported | https://github.com/BelixRogner/SpeedChallenge |
| Chesler best MSE, 80/20 unshuffled split, custom data, single-frame history, 'some smoothing' | 1.56 (m/s)^2 = RMSE 1.25 m/s | https://github.com/ryanchesler/comma-speed-challenge |
| Chesler final K-fold model | 5.06 (m/s)^2 on comma data (RMSE 2.25 m/s); 8.25 (m/s)^2 on custom data (RMSE 2.87 m/s) | https://github.com/ryanchesler/comma-speed-challenge |
| leoadberg classical CV + Butterworth low-pass, comma test | train MSE ~1 (m/s)^2 vs test MSE 13 (m/s)^2 (RMSE 3.61 m/s) | https://github.com/leoadberg/speedchallenge |
| ArtyZiff35 optical flow CNN validation MSE (15% split, flow list shuffled: likely leaky) | 0.6025 (m/s)^2 = RMSE 0.776 m/s | https://github.com/ArtyZiff35/CNN_Dashcam_Speed_Detector |
| Rill 2019 KITTI final temporal smoothing kernel | 25-tap equal-weight 1D conv = 2.5 s at 10 Hz | https://arxiv.org/abs/1907.06989 |
| Rill 2019 KITTI RMSE, PWC-Net+MonoDepth | cropG 1.467 m/s; full frame 1.178 m/s; + turn compensation 0.977 m/s; pixel-level smoothing on cropG 1.865 m/s (worse) | https://arxiv.org/abs/1907.06989 |
| 3DCMA held-out RMSE (speed in m/s) | nuImages 1.297 (MAE 0.974) vs ViViT 1.782; KITTI 3.290 vs ViViT 5.024; 3D-CNN w/o masked attention 1.698 (nuImages), 4.437 (KITTI) | https://arxiv.org/abs/2212.05432 |
| 3DCMA temporal window | KITTI 10 frames at 10 Hz (1 s); nuImages 13 frames at 2 Hz (6 s), centered on the labelled frame | https://arxiv.org/abs/2212.05432 |
| SmoothNet H36M FCN: MPJPE change from classical filters | SG -2.0% (54.55->53.48 mm), Gaussian -1.6% (53.67), One-Euro +1.2% (55.20), learned SmoothNet -3.4% (52.72); Accel error 19.17 -> 1.34 (SG), 1.03 (SmoothNet) | https://ar5iv.labs.arxiv.org/html/2112.13715 |
| SmoothNet filter settings used | Savitzky-Golay window 257 (polyorder 2) or 31; Gaussian1d window 129 or 31 (sigma 4 or 3); One-Euro cutoff 1e-4 or 0.04 | https://ar5iv.labs.arxiv.org/html/2112.13715 |
| VideoPose3D single-frame vs temporal conv (Human3.6M Protocol 1) | 51.8 mm single-frame; 49.0 mm causal 243f (-5.4%); 46.8 mm bidirectional 243f (-9.7%); velocity error 11.6 -> 2.8 (-76%) | https://arxiv.org/abs/1811.11742 |
| VideoPose3D receptive field vs MPJPE (GT 2D inputs) | 27f 40.6 mm; 81f 38.7 mm; 243f 37.8 mm | https://arxiv.org/abs/1811.11742 |
| Monodepth2 flip TTA ('pp') RMSE change, KITTI Eigen test | 4.863->4.754 m (-2.2%); 4.701->4.607 (-2.0%); 4.960->4.891 (-1.4%); 4.750->4.687 (-1.3%) | https://arxiv.org/abs/1806.01260 |
| Deep ensembles UCI RMSE, single (ML-1) vs 5-member (ML-5) | Boston 3.17 vs 3.28; Concrete 6.08 vs 6.03; Energy 2.11 vs 2.09; Protein 4.64 vs 4.71; Yacht 1.43 vs 1.58 (no consistent gain) | https://arxiv.org/abs/1612.01474 |
| Moving-average noise std factor for white noise at 20 Hz | m=21 (1.05 s): 0.218; m=41 (2.05 s): 0.156 (i.e. 1/sqrt(m)) | https://en.wikipedia.org/wiki/Savitzky%E2%80%93Golay_filter (formula; values computed) |
| Savitzky-Golay (order 2/3) noise std factor for white noise at 20 Hz | m=21: 0.328; m=41: 0.234 | https://en.wikipedia.org/wiki/Savitzky%E2%80%93Golay_filter (formula; values computed) |
| AR(1) effective sample size of an n-frame window | n(1-rho)/(1+rho); e.g. rho=0.9, n=41 -> ~2.2 effective samples (std factor ~0.68 instead of 0.156) | https://arxiv.org/pdf/2112.09840 (formula; example computed) |
| Centered MA jerk bias at 20 Hz, window 2s+1 | bias = j*dt^2*s(s+1)/6; s=10 (1.05 s): 0.046*j m/s; s=20 (2.05 s): 0.175*j m/s; s=40 (4.05 s): 0.683*j m/s (j in m/s^3) | derivation (no external source) |
| Lag error of a trailing pair (t-k, t) labelled v(t) at |a| = 3 m/s^2, 20 fps | k=1: 0.075 m/s; k=2: 0.15; k=4: 0.3; k=8: 0.6 m/s | derivation (no external source) |
| comma EON camera intrinsics | focal length 910 px; frame 1164x874 px; principal point at image center | https://raw.githubusercontent.com/commaai/openpilot/v0.6/common/transformations/camera.py |
| Estimated ground-point flow at Z=10 m ahead, camera height ~1.2 m (assumed), full resolution | 1 m/s stride 1: ~0.55 px; 1 m/s stride 8: ~4.4 px; 40 m/s stride 1: ~27 px | derivation using openpilot intrinsics |
| Chalmers thesis vision ego-velocity (Volvo truck test video, ~0-40 km/h) | forward RMSE 0.751 km/h (0.21 m/s), MAE 0.526 km/h; KITTI forward RMSE 3.906 km/h (1.085 m/s) | https://odr.chalmers.se/items/f6540973-2c6f-4718-9fab-a706b2d698b0/full |

## Recommendations

- Diagnose before choosing a post-processor. Produce out-of-fold per-frame predictions on all 60 training segments (segment-grouped K-fold) plus the 8 validation segments. Compute (a) the per-segment mean error (bias) and (b) the autocorrelation/PSD of the within-segment residual. Smoothing can only remove the high-frequency part. If residual variance = bias^2 + slow + white, expected RMSE after smoothing ~ sqrt(bias^2 + slow + white/n_eff). In pose estimation, filters cut jitter by over 90% but MPJPE by only ~2% (SmoothNet), so do not plan on large gains unless the residual is mostly white.
- Use only centered (non-causal), within-segment post-processing, and clip predictions at >= 0 km/h. Treat each 60 s segment separately unless test segment contiguity is verified. Handle edges with savgol mode='interp' or an RTS smoother, which handles edges naturally.
- Default smoother: Savitzky-Golay polyorder 2 or a Gaussian, with a window of 1-3 s (21-61 frames at 20 Hz). A centered window is unbiased under constant acceleration. Jerk bias is about 0.05*j m/s at 1 s and 0.18*j m/s at 2 s, which is physically safe. Compare against an RTS smoother with a constant-acceleration state [v, a] (or a 3-state [v, a, jerk] model): set R from validation residual variance, and set Q from training-label jerk statistics or fit both by EM on the prediction sequence itself (pykalman). Avoid windows above ~4 s; the 5 s (100-frame) moving average used on the comma test is risky near stops and braking.
- Choose the window on many segments, not 8. Tune on out-of-fold predictions from the 60 training segments plus validation, with segment-level resampling (bootstrap over segments) to get a confidence band. Then pick the shortest window within one standard error of the minimum (a 1-SE rule). The RMSE-vs-window curve is usually flat near the optimum, so a physically motivated 1-2 s window is a safe prior. Report the curve, not only its argmin.
- Learned temporal head: train a small dilated 1D TCN or a BiGRU (~10^4-10^5 params) over frozen per-frame embeddings and/or per-frame speed predictions. Use out-of-fold features from the 60 training segments (in-fold features are overconfident and would teach the head to trust them), random 5-20 s crops, and dropout/noise on inputs. Keep it only if it beats the tuned SG/RTS baseline under segment-grouped CV. Expected gain beyond classical smoothing is a few percent (SmoothNet -3.4% vs SG -2.0% MPJPE). A temporal model over raw inputs vs single-frame gave ~10% (VideoPose3D), but on far more data. With 60 sequences, overfitting risk is high.
- Fix label/time alignment. A pair (t-k, t) measures speed at t-k/2, which gives 0.3-0.6 m/s error at 3 m/s^2 for k=4-8. Use symmetric inputs centered on t (e.g. frames t-k/2 and t+k/2, or a stack t-8..t+8), since future frames are allowed. Separately, check for a constant CAN-label-vs-frame lag by cross-correlating predicted and labelled speed derivatives on validation.
- Multi-stride inputs: feed several temporal baselines (e.g. offsets ±1, ±2, ±4, ±8 frames around t, or flow at multiple strides) so the network gets a few-pixel displacement at low speed (~0.5 px per frame at 1 m/s at full res) and avoids large displacement or occlusion at high speed (~27 px per frame at 40 m/s for near-road points). Per-pair noise in speed units scales roughly as displacement_error/(k*dt), so larger k reduces noise until matching fails.
- TTA: horizontal flip is label-preserving and cheap; expect ~1-2% RMSE reduction (Monodepth2 analogue). Multi-stride or multi-crop TTA gives more views but their errors are correlated, because frames are shared. Measure the inter-view error correlation on validation before counting on gains.
- Ensembling: prefer diverse members (different backbones, input resolutions, stride sets, flow-based vs RGB-based) over pure seed ensembles. Expected RMSE factor ~ sqrt(rho + (1-rho)/M) of the variance part only. For example, M=5 with rho=0.8 gives ~0.92 (-8%), and rho=0.5 gives ~0.77 (-23%); shared bias is untouched. Deep ensembles on UCI showed no RMSE gain from 5 members, so verify on validation. Optionally weight members by validation-fitted stacking, done with segment-grouped CV to avoid overfitting 8 segments.
- If the network outputs a per-frame variance (Gaussian NLL head), use it as heteroscedastic R in the RTS smoother. Hard frames (stopped with crossing traffic, occlusion) are then down-weighted instead of averaged in at full weight.
- Order of operations and budget: (1) per-frame model with centered multi-stride input; (2) flip TTA; (3) small ensemble average of per-frame predictions; (4) a single SG/RTS smoother on the ensemble output; (5) optionally a learned temporal head, only if CV shows a gain. Smoothing is applied once at the end, because applying it per member before averaging is equivalent for linear filters.

## Open questions

- Are the 8 test segments contiguous in time, i.e. could smoothing span segment boundaries? Unknown; assume not.
- What is the residual autocorrelation structure of this task's per-frame errors (white vs slowly varying bias)? It must be measured locally, and it decides how much smoothing can help.
- Is there a constant time offset between the CAN car_speed label and frame timestamps in the processed CSV? If so, a lag-shift calibration could matter at |a| up to 3 m/s^2.
- Could not verify any quantified before/after smoothing gain on the comma speed challenge test set; no public test leaderboard exists, and the challenge repo is deprecated.
- Could not access the Bandari & Nair 2021 CNN-LSTM ego-speed paper (IPRECON) for its comma.ai results.
- No primary source found quantifying seed-ensemble or multi-stride-TTA RMSE reductions specifically for ego-speed regression; the estimates above are statistical expectations.
- Do validation/test drives contain stopped-with-cross-traffic frames? These produce large errors that smoothing cannot fix and that may dominate RMSE.
- Typical jerk distribution in the training labels (to set the RTS Q and the window bias bound) must be computed locally.

## Sources

- https://github.com/commaai/speedchallenge
- https://github.com/BelixRogner/SpeedChallenge
- https://github.com/ryanchesler/comma-speed-challenge
- https://github.com/leoadberg/speedchallenge
- https://github.com/ArtyZiff35/CNN_Dashcam_Speed_Detector
- https://github.com/dlpbc/comma.ai-speed-challenge/blob/master/README.md
- https://github.com/djnugent/SpeedNet
- https://github.com/antoninodimaggio/voof
- https://github.com/Mehrab-Kalantari/Vehicle-Speed-Estimation
- https://github.com/saethrej/ego-speed-estimation
- https://www.linkedin.com/pulse/computer-vision-speed-challenge-omar-husain
- https://cs229.stanford.edu/proj2017/final-reports/5244226.pdf
- https://arxiv.org/abs/1907.06989
- https://arxiv.org/abs/2212.05432
- https://arxiv.org/abs/2112.13715
- https://ar5iv.labs.arxiv.org/html/2112.13715
- https://arxiv.org/abs/1811.11742
- https://arxiv.org/abs/1806.01260
- https://arxiv.org/abs/1612.01474
- https://www.jmlr.org/papers/volume6/brown05a/brown05a.pdf
- https://arxiv.org/pdf/2112.09840
- https://arxiv.org/pdf/0808.3004
- https://en.wikipedia.org/wiki/Savitzky%E2%80%93Golay_filter
- https://www.mathworks.com/help/signal/ref/sgolayfilt.html
- https://docs.scipy.org/doc/scipy/reference/generated/scipy.signal.savgol_filter.html
- https://github.com/commaai/rednose
- https://github.com/pykalman/pykalman
- https://raw.githubusercontent.com/commaai/openpilot/v0.6/common/transformations/camera.py
- https://github.com/commaai/comma2k19
- https://odr.chalmers.se/items/f6540973-2c6f-4718-9fab-a706b2d698b0/full
- https://flore.unifi.it/bitstream/2158/1071663/5/MVA2016.pdf
- https://ar5iv.arxiv.org/html/2003.06917
