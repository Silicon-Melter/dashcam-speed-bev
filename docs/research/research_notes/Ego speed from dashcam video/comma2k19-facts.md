# Facts about the comma2k19 dataset and its road camera

Research angle `comma2k19-facts`. Collected 18 Oct 2026 during the literature sweep; confidence per finding as stated.

## Findings

- **comma2k19 has over 33 hours of commute driving split into 2019 one-minute segments, all on a roughly 20 km stretch of California highway 280 between San Jose and San Francisco. It was recorded with comma EON devices plus a comma grey panda.**
  - Evidence: Paper abstract: 'over 33 hours of commute in California's 280 highway. This means 2019 segments, 1 minute long each, on a 20km section of highway driving between California's San Jose and San Francisco.' The README says the same.
  - Source: https://arxiv.org/pdf/1812.05752 ; https://github.com/commaai/comma2k19
  - Confidence: high
- **Two vehicles were used: a 2016 Honda Civic Touring and a 2017 Toyota RAV4 Platinum. Chunks 1-2 are the RAV4 (dongle b0c9d2329ad1606b) and Chunks 3-10 are the Civic (dongle 99c94dc769b5d96e). So no chunk mixes the two cars.**
  - Evidence: Paper Sec IV.A: 'A 2016 Honda Civic Touring and a 2017 Toyota RAV4 Platinum.' README: 'Chunk 1 and 2 ... RAV4 ... rest Civic' with the dongle IDs above.
  - Source: https://arxiv.org/pdf/1812.05752 ; https://github.com/commaai/comma2k19
  - Confidence: high
- **The RAV4 part has 378 segments of 1200 frames each, about 6.3 h. That leaves about 1641 Civic segments, about 27 h.**
  - Evidence: position_benchmark.ipynb loads 'frame_positions_rav4' ('all the frame positions of every segment of the rav4') and prints '378 (1200, 3)'. The Civic count is 2019 - 378 (my arithmetic).
  - Source: https://raw.githubusercontent.com/commaai/comma2k19/master/notebooks/position_benchmark.ipynb
  - Confidence: medium
- **The road camera is a Sony IMX298 sensor in the EON, logged at 20 Hz. The paper says the video is compressed with H.264, but the released files are named video.hevc. The paper and the release disagree on the codec.**
  - Evidence: Paper Sec IV.C: 'The road-facing camera data was logged with a Sony IMX298 camera sensor. Video is captured at 20Hz and compressed with H.264.' README segment layout: 'video.hevc', read with openpilot-tools FrameReader.
  - Source: https://arxiv.org/pdf/1812.05752 ; https://github.com/commaai/comma2k19
  - Confidence: high
- **The official comma2k19 intrinsics are fx = fy = 910 px with principal point (582, 437), the exact image centre of 1164x874. No distortion coefficients are given.**
  - Evidence: notebooks/camera_intrinsics.txt contains [[910,0,582],[0,910,437],[0,0,1]]. utils/camera.py: FULL_FRAME_SIZE = (1164, 874); eon_focal_length = FOCAL = 910.0; eon_intrinsics = [[FOCAL,0,W/2],[0,FOCAL,H/2],[0,0,1]].
  - Source: https://raw.githubusercontent.com/commaai/comma2k19/master/notebooks/camera_intrinsics.txt ; https://raw.githubusercontent.com/commaai/comma2k19/master/utils/camera.py
  - Confidence: high
- **openpilot uses the same EON/NEO road-camera config (1164x874, 910 px) and defines the frames as follows. Device frame: x forward, y right, z down. View frame: x right, y down, z forward. Road frame: x forward, y left, z up. device_frame_from_view_frame = [[0,0,1],[1,0,0],[0,1,0]].**
  - Evidence: openpilot master camera.py: '_neo_config = DeviceCameraConfig(CameraConfig(1164, 874, 910.0), CameraConfig(816, 612, 650.0), ...)' with comments '# device/mesh : x->forward, y-> right, z->down', '# view : x->right, y->down, z->forward', 'road : x->forward, y -> left, z->up'.
  - Source: https://raw.githubusercontent.com/commaai/openpilot/master/openpilot/common/transformations/camera.py ; https://raw.githubusercontent.com/commaai/openpilot/v0.7/common/transformations/camera.py
  - Confidence: high
- **openpilot's default camera height above the road is 1.22 m. This is a generic model constant, not a measured value for the comma2k19 Civic or RAV4. Pitch and yaw come per device from online calibration (vanishing point), and roll is set to 0.**
  - Evidence: v0.7 camera.py: 'def get_M(h=1.22)', 'get_view_frame_from_road_frame(0, 0, 0, 1.22)', 'pitch_calib = -np.arctan(vp_norm[1]*np.cos(yaw_calib))'. v0.7 model.py: 'model_height = 1.22'. comma2k19 utils/camera.py get_calib_from_vp sets roll to 0.
  - Source: https://raw.githubusercontent.com/commaai/openpilot/v0.7/common/transformations/camera.py ; https://raw.githubusercontent.com/commaai/openpilot/v0.7/common/transformations/model.py ; https://raw.githubusercontent.com/commaai/comma2k19/master/utils/camera.py
  - Confidence: high
- **Neither the paper nor the README gives a measured per-vehicle mount height, pitch or distortion for comma2k19. The RAV4 (an SUV) very likely has a higher camera than the Civic (a sedan), so ground-plane geometry differs between the two cars.**
  - Evidence: No height or pitch is reported in the paper or README. The camera height difference is my inference from the vehicle types.
  - Source: https://arxiv.org/pdf/1812.05752
  - Confidence: low
- **Per segment, the global_pose folder holds frame_times (boot time, s), frame_gps_times (GPS week and time of week, s), frame_positions (ECEF, m), frame_velocities (ECEF, m/s) and frame_orientations. frame_orientations is a quaternion rotating ECEF into the camera/device frame (forward, right, down), Hamilton convention, scalar first. The README calls the folder 'global_pos', but the code and notebooks use 'global_pose'.**
  - Evidence: README field list. utils/dataset.py loads 'global_pose/frame_gps_times', 'frame_orientations', 'frame_positions', 'frame_times', 'frame_velocities'. utils/orientation.py uses quaternions [q0,q1,q2,q3] with q0 >= 0. Positions are in metres in the original release; the assignment CSV's '_km' columns must have been converted by the course.
  - Source: https://github.com/commaai/comma2k19 ; https://raw.githubusercontent.com/commaai/comma2k19/master/utils/dataset.py ; https://raw.githubusercontent.com/commaai/comma2k19/master/utils/orientation.py
  - Confidence: high
- **The per-frame poses come from comma's internal, unpublished tool Mesh3D. It is a tightly coupled GNSS/INS/Vision optimizer: raw GNSS (processed by Laika) and ORB features go into a Multi-State Constraint Kalman Filter (MSCKF). It is not described as Rednose; that name does not appear in the paper.**
  - Evidence: Paper Sec VI: 'calculated by Mesh3D, comma.ai's internal post-processing infrastructure that relies on data processed by Laika... raw GNSS measurements and ORB features were fed into a Multi-State Constraint Kalman Filter (MSCKF)'. Issue #2: a maintainer says the method was not published or open-sourced.
  - Source: https://arxiv.org/pdf/1812.05752 ; https://github.com/commaai/comma2k19/issues/2
  - Confidence: high
- **Estimated pose RMSE: RAV4 position 0.6 m north, 0.6 m east, 0.9 m down; Civic 1.3 m north, 1.3 m east, 2 m down. Orientation RMSE for both is 0.20 deg roll, 0.20 deg pitch, 0.25 deg yaw. The orientation figures are upper bounds.**
  - Evidence: Paper Table I, 'Estimated RMSE of provided global poses'. The text says the reprojection-based orientation estimate is an upper bound on true errors.
  - Source: https://arxiv.org/pdf/1812.05752
  - Confidence: high
- **Laika is about 40% more accurate than the u-blox M8 live fix, judged by altitude consistency over 5 m x 5 m road patches. The RAV4 GNSS antenna was on the roof and the Civic's was under the windshield, giving the RAV4 a signal about 15 dB stronger.**
  - Evidence: Paper Sec IV.D and V: 'On the Civic the antenna was mounted inside the car under the windshield, on the RAV4 the antenna was mounted on the roof, resulting in a signal about 15dB stronger.' 'Overall the positioning error was reduced by 40%.'
  - Source: https://arxiv.org/pdf/1812.05752
  - Confidence: high
- **Car speed comes from the vehicle CAN bus through the grey panda and is stored as processed_log/CAN/speed/{t,value} in m/s, timestamped in boot time on a clock separate from the camera's frame_times. The official notebook only overlays it against frame_times and never resamples it, so any per-frame CAN speed (like the assignment's car_speed_km_h) was produced by the course's own alignment, probably interpolation or nearest-neighbour.**
  - Evidence: processed_readers.ipynb plots np.load('processed_log/CAN/speed/t') vs '.../value' as 'CAN', next to the norm of global_pose/frame_velocities against frame_times, with ylabel 'speed (m/s)'. The README lists CAN car_speed in m/s. utils/dataset.py does no interpolation. Issues #15 and #17 (CAN-to-frame alignment) were closed with no maintainer answer.
  - Source: https://raw.githubusercontent.com/commaai/comma2k19/master/notebooks/processed_readers.ipynb ; https://raw.githubusercontent.com/commaai/comma2k19/master/utils/dataset.py ; https://github.com/commaai/comma2k19/issues/15 ; https://github.com/commaai/comma2k19/issues/17
  - Confidence: high
- **Which CAN message feeds 'CAN/speed' is not documented. In openpilot of that era, the Honda Civic speed came from WHEEL_SPEEDS (0x1D0 = 464, expected 50 Hz, 0.01 kph per bit) and ENGINE_DATA.XMISSION_SPEED (0x158 = 344, 100 Hz, 0.01 kph). The Toyota RAV4 has WHEEL_SPEEDS (0xAA = 170, 80 Hz, 0.01 kph, offset -67.67) and SPEED (0xB4 = 180, 0.01 kph). openpilot's own carState.vEgo was the mean wheel speed passed through a 1-D Kalman filter at 100 Hz.**
  - Evidence: openpilot v0.5 honda/carstate.py checks: ('ENGINE_DATA', 100), ('WHEEL_SPEEDS', 50). The speed blends XMISSION_SPEED below 1-6 m/s with the wheel average, then KF1D with dt = 0.01. toyota/carstate.py: ('WHEEL_SPEEDS', 80), with v_ego from the 4-wheel mean through KF1D. DBC lines: 'BO_ 464 WHEEL_SPEEDS ... (0.01,0) [0|250] "kph"', 'BO_ 344 ENGINE_DATA: XMISSION_SPEED (0.01,0) kph', 'BO_ 170 WHEEL_SPEEDS ... (0.01,-67.67) kph', 'BO_ 180 SPEED: SPEED : 47|16@0+ (0.01,0) kph'.
  - Source: https://raw.githubusercontent.com/commaai/openpilot/v0.5/selfdrive/car/honda/carstate.py ; https://raw.githubusercontent.com/commaai/openpilot/v0.5/selfdrive/car/toyota/carstate.py ; https://raw.githubusercontent.com/commaai/openpilot/v0.5/opendbc/honda_civic_touring_2016_can_generated.dbc ; https://raw.githubusercontent.com/commaai/openpilot/v0.5/opendbc/toyota_rav4_2017_pt_generated.dbc
  - Confidence: medium
- **CAN signals are sampled much faster than the 20 fps video. A user saw about 6000 speed readings against about 1100-1200 frames per minute (roughly 100 Hz) and matched them by downsampling 6x. Another saw 4974 steering_angle samples per 1200-frame segment (about 83 Hz, consistent with Toyota STEER_ANGLE_SENSOR at 80 Hz).**
  - Evidence: Issue #3: 'about 1100 frames and about 6000 speed readings... frames and logs match when frames are converted to 20fps and the speed readings are downsampled 6x'. Issue #15: 'the video contains 1200 frames, but ... processed_log/CAN/steering_angle/value contains 4974 values'.
  - Source: https://github.com/commaai/comma2k19/issues/3 ; https://github.com/commaai/comma2k19/issues/15
  - Confidence: medium
- **The dataset gives an independent speed reference: the norm of global_pose/frame_velocities (ECEF, m/s) at every frame time, from the GNSS/INS/vision fusion. It can show CAN wheel-speed scale bias, which depends on tyre diameter and differs per car.**
  - Evidence: The official notebook plots 'post-processed poses' speed = np.linalg.norm(frame_velocities, axis=1) against frame_times, alongside the CAN, qcom and u-blox speeds. The idea that wheel-speed scale differs from true speed by tyre size is general knowledge, not measured here.
  - Source: https://raw.githubusercontent.com/commaai/comma2k19/master/notebooks/processed_readers.ipynb
  - Confidence: medium
- **Other sensors: IMU LSM6DS3 at 100 Hz, magnetometer AK09911 at 10 Hz, u-blox M8 raw GNSS and fix at 10 Hz (Tallysman TW4721 antenna), and the EON's built-in WGR7640 GNSS at 1 Hz (much lower quality). The IMU, gyro and acceleration frame is forward, right, down. The README lists acceleration in 'm^2/s', which is a typo for m/s^2.**
  - Evidence: Paper Sec IV.D-E. README processed_log section.
  - Source: https://arxiv.org/pdf/1812.05752 ; https://github.com/commaai/comma2k19
  - Confidence: high
- **Folder structure is Chunk_N / '<dongle_id>|<YYYY-MM-DD--HH-MM-SS>' / <segment number>. Each segment holds preview.png, raw_log.bz2, video.hevc, processed_log/ and global_pose/. The '|' in route names breaks exFAT and NTFS; utils/unzip_msft_fs.py replaces it with '_'.**
  - Evidence: README; processed_readers.ipynb lists ['processed_log','global_pose','raw_log.bz2','video.hevc','preview.png'] as 'all the files present for every minute of driving'. Example: 'b0c9d2329ad1606b|2018-08-02--08-34-47/40/'.
  - Source: https://github.com/commaai/comma2k19 ; https://raw.githubusercontent.com/commaai/comma2k19/master/notebooks/processed_readers.ipynb
  - Confidence: high
- **Recordings date from summer 2018 and cover several times of day. RAV4 route start times seen include 2018-07-27 06:03 and 06:50, 2018-07-29 11:17, 12:02 and 16:37, and 2018-08-02 08:34. A Civic example is 2018-08-08 11:11. The timezone (probably local Pacific time) is not documented. The paper lists no weather or lighting statistics. It notes the highway has few 'good features to track', which makes vision harder.**
  - Evidence: Hugging Face demo rows segment_id, e.g. 'b0c9d2329ad1606b|2018-07-27--06-03-57/10'. Issue #25 segment '99c94dc769b5d96e--2018-08-08--11-11-16/29/'. Paper Sec III: 'there are less good features to track in the video.'
  - Source: https://huggingface.co/datasets/commaai/comma2k19 ; https://github.com/commaai/comma2k19/issues/25 ; https://arxiv.org/pdf/1812.05752
  - Confidence: medium
- **Known synchronization problems: users repeatedly report trouble aligning CAN and video, and none of these threads got a documented maintainer answer (#3, #9, #15, #17). One open issue (#25) reports that ground-truth yaw rate disagrees with the video in segment 99c94dc769b5d96e--2018-08-08--11-11-16/29. A possible time offset between CAN labels and frames therefore cannot be ruled out.**
  - Evidence: GitHub issues #3, #9, #15 and #17 were closed without explanation; #25 is open with no replies.
  - Source: https://github.com/commaai/comma2k19/issues/25 ; https://github.com/commaai/comma2k19/issues/3
  - Confidence: medium
- **The intrinsics give a horizontal FOV of about 65.2 deg and a vertical FOV of about 51.3 deg for the 1164x874 frame. 1164x874 is exactly a quarter of the IMX298's 4656x3496 array, which suggests 4x downscaling. 910 px x 4 x 1.12 um gives a lens focal length of about 4.08 mm.**
  - Evidence: FOV = 2*atan(582/910) and 2*atan(437/910). The IMX298 has 1.12 um pixels and 16 MP (4640x3480 quoted by press). The 4x-binning interpretation is my inference, not stated by comma.
  - Source: https://raw.githubusercontent.com/commaai/comma2k19/master/notebooks/camera_intrinsics.txt ; https://at-web1.www.anandtech.com/show/10411/the-oneplus-3-review/5
  - Confidence: low
- **I found no published result for ego-speed regression on comma2k19 video. The well-known speed-prediction benchmark is the separate comma.ai speedchallenge (20,400 training frames at 20 fps, a different camera), so its numbers do not transfer directly.**
  - Evidence: Web searches for comma2k19 speed-estimation RMSE found nothing. Speed-challenge repos describe a 20,400-frame, 20 fps video.
  - Source: https://github.com/mayankmalik01/Self-driving-car/blob/master/README.md
  - Confidence: medium

## Numbers

| What | Value | Source |
|---|---|---|
| Total driving duration | >33 h (2019 segments x 1 min) | https://arxiv.org/pdf/1812.05752 |
| Road length covered | about 20 km of CA-280 (San Jose to San Francisco) | https://arxiv.org/pdf/1812.05752 |
| Number of chunks | 10 chunks, about 200 min each, about 10 GB each (94.62 GB total on Academic Torrents; Chunk_1 8.73 GB to Chunk_10 9.90 GB) | https://academictorrents.com/details/65a2fbc964078aff62076ff4e103f18b951c5ddb |
| RAV4 segments | 378 segments x 1200 frames (about 6.3 h); Chunks 1-2 | https://raw.githubusercontent.com/commaai/comma2k19/master/notebooks/position_benchmark.ipynb |
| Civic segments (derived) | about 1641 segments (2019 - 378), about 27 h; Chunks 3-10 | derived from https://arxiv.org/pdf/1812.05752 and position_benchmark.ipynb |
| Video frame rate | 20 Hz (1200 frames per 60 s segment) | https://arxiv.org/pdf/1812.05752 |
| Image resolution | 1164 x 874 px | https://raw.githubusercontent.com/commaai/comma2k19/master/utils/camera.py |
| Focal length | fx = fy = 910 px | https://raw.githubusercontent.com/commaai/comma2k19/master/notebooks/camera_intrinsics.txt |
| Principal point | (cx, cy) = (582, 437) px | https://raw.githubusercontent.com/commaai/comma2k19/master/notebooks/camera_intrinsics.txt |
| Horizontal / vertical FOV (derived) | about 65.2 deg / about 51.3 deg | derived from 910 px focal length and 1164x874 frame |
| openpilot assumed camera height | 1.22 m | https://raw.githubusercontent.com/commaai/openpilot/v0.7/common/transformations/model.py |
| Camera sensor | Sony IMX298 (1/2.8 in, 1.12 um pixels, 16 MP) | https://arxiv.org/pdf/1812.05752 ; https://at-web1.www.anandtech.com/show/10411/the-oneplus-3-review/5 |
| Position RMSE, RAV4 | N 0.6 m, E 0.6 m, D 0.9 m | https://arxiv.org/pdf/1812.05752 (Table I) |
| Position RMSE, Civic | N 1.3 m, E 1.3 m, D 2 m | https://arxiv.org/pdf/1812.05752 (Table I) |
| Orientation RMSE (both cars, upper bound) | roll 0.20 deg, pitch 0.20 deg, yaw 0.25 deg | https://arxiv.org/pdf/1812.05752 (Table I) |
| Laika improvement over u-blox live fix | 40% lower positioning error | https://arxiv.org/pdf/1812.05752 |
| GNSS antenna signal difference (RAV4 roof vs Civic windshield) | about 15 dB stronger on RAV4 | https://arxiv.org/pdf/1812.05752 |
| IMU / magnetometer / u-blox / WGR7640 rates | 100 Hz / 10 Hz / 10 Hz / 1 Hz | https://arxiv.org/pdf/1812.05752 |
| Honda CAN wheel speed resolution and rate | 0.01 km/h per bit; WHEEL_SPEEDS 50 Hz; ENGINE_DATA.XMISSION_SPEED 100 Hz | https://raw.githubusercontent.com/commaai/openpilot/v0.5/opendbc/honda_civic_touring_2016_can_generated.dbc ; https://raw.githubusercontent.com/commaai/openpilot/v0.5/selfdrive/car/honda/carstate.py |
| Toyota CAN wheel speed resolution and rate | 0.01 km/h per bit, offset -67.67 km/h; WHEEL_SPEEDS 80 Hz; SPEED (0xB4) 0.01 km/h | https://raw.githubusercontent.com/commaai/openpilot/v0.5/opendbc/toyota_rav4_2017_pt_generated.dbc ; https://raw.githubusercontent.com/commaai/openpilot/v0.5/selfdrive/car/toyota/carstate.py |
| Observed CAN speed sample count per minute | about 6000 (about 100 Hz) vs about 1100-1200 frames | https://github.com/commaai/comma2k19/issues/3 |
| Observed steering_angle samples per segment | 4974 per 1200 frames (about 83 Hz) | https://github.com/commaai/comma2k19/issues/15 |
| Distance travelled per frame at top speed (derived) | 42.2 m/s / 20 fps = 2.11 m per frame; 22.2 m/s (80 km/h) gives 1.11 m per frame | derived |
| Target RMSE relative to CAN resolution | 1.8 km/h target vs 0.01 km/h CAN quantization (quantization is negligible) | derived |

## Recommendations

- Check which vehicle each split uses. Dongle b0c9d2329ad1606b in a route name means RAV4 (Chunks 1-2); 99c94dc769b5d96e means Civic. If val/test are from one car and most of training from the other, expect a domain shift in mount height, pitch, hood visibility and CAN speed scale. Then, if possible, balance or weight training toward the test car, and report validation RMSE per car.
- Use camera geometry as an inductive bias: K = [[910,0,582],[0,910,437],[0,0,1]], about 65 deg horizontal FOV. For a flat road and a camera at height h with no pitch, a ground point at image row y (pixels below the horizon) is at distance Z = f*h/y, and its forward motion produces vertical flow dy/dt = y^2 * v / (f*h). So v = f*h*(dy/dt)/y^2, which is scale-ambiguous unless h is known. openpilot's default h is 1.22 m, but the true value differs per car and must be learned or calibrated on train data.
- Do not resize away the useful lower-image flow carelessly: at 80 km/h the car moves 1.1 m per frame. Use frame pairs or stacks (t, t+1 and longer strides such as t+2 or t+4) and include the road region below the horizon (cy = 437 px, but find the real horizon per car from vanishing points, since pitch differs).
- Use the training-only auxiliary targets that comma2k19 provides: wheel speeds, acceleration_forward (for temporal smoothness), gyro (to separate rotation flow from translation flow), and frame_velocities or frame_positions (a pose-derived speed). Per-frame position differences of about 1 m at 20 Hz give a pose speed that is noisy frame to frame but unbiased over time.
- Exploit offline evaluation. Speed changes slowly (acceleration is usually under 3 m/s^2, i.e. under 0.54 km/h per frame), so smooth predictions over time within each 1200-frame test segment (Kalman, RTS or Savitzky-Golay smoother, or a bidirectional temporal model). This could cut per-frame noise substantially and is legal because it uses images only.
- Look for a label-to-video time lag. CAN speed (about 50-100 Hz, boot clock) was resampled to frame times by the course, and alignment issues are reported upstream (#3, #15, #25). Cross-correlate predicted against label speed on validation over lags of plus or minus a few frames and correct any constant offset.
- Watch CAN scale bias between cars. Wheel-speed CAN depends on tyre circumference, so the same visual speed can map to labels that differ by an estimated 1-3% between Civic and RAV4. At 80 km/h that is about 0.8-2.4 km/h, the same size as the 1.8 km/h target. Compare the norm of pose speed with CAN speed per car on training data, and consider a per-car or per-segment scale calibration term learned on validation if allowed.
- Stopped frames (0 km/h): at standstill the Honda speed blends to XMISSION_SPEED below 1-6 m/s. Low-speed labels may be less smooth, so give near-zero speeds special handling (for example a classifier head for standstill).

## Open questions

- Exactly which CAN message or signal comma used to fill processed_log/CAN/speed (raw wheel average, XMISSION_SPEED, Toyota SPEED 0xB4, or the Kalman-filtered carState.vEgo). This is undocumented, so filtering lag and noise level are unknown.
- How the course resampled CAN speed (about 50-100 Hz, boot time) to frame_times: linear interpolation, nearest neighbour, or something else, and whether any time offset exists.
- The real camera mount height and pitch for the Civic and the RAV4 in comma2k19. Not published; openpilot's 1.22 m is a generic default.
- Lens distortion of the EON road camera. The official intrinsics have no distortion coefficients.
- Which vehicle(s) the assignment's train, val and test segments come from. Check the dongle ID in the filenames or source routes if available, without breaking the isolation rule.
- Whether frame_times in comma2k19 has dropped frames or gaps of more than 50 ms. Not documented; the assignment data reportedly has exactly 1200 frames per segment.
- The timezone of route timestamps (probably local Pacific time) and the weather and lighting mix. No official statistics exist.
- The size of the CAN speed scale bias against the pose-derived speed for each car. Not reported in any source found.

## Sources

- https://github.com/commaai/comma2k19
- https://raw.githubusercontent.com/commaai/comma2k19/master/README.md
- https://arxiv.org/abs/1812.05752
- https://arxiv.org/pdf/1812.05752
- https://raw.githubusercontent.com/commaai/comma2k19/master/notebooks/camera_intrinsics.txt
- https://raw.githubusercontent.com/commaai/comma2k19/master/utils/camera.py
- https://raw.githubusercontent.com/commaai/comma2k19/master/utils/dataset.py
- https://raw.githubusercontent.com/commaai/comma2k19/master/utils/orientation.py
- https://raw.githubusercontent.com/commaai/comma2k19/master/notebooks/processed_readers.ipynb
- https://raw.githubusercontent.com/commaai/comma2k19/master/notebooks/raw_readers.ipynb
- https://raw.githubusercontent.com/commaai/comma2k19/master/notebooks/position_benchmark.ipynb
- https://github.com/commaai/comma2k19/issues/2
- https://github.com/commaai/comma2k19/issues/3
- https://github.com/commaai/comma2k19/issues/9
- https://github.com/commaai/comma2k19/issues/15
- https://github.com/commaai/comma2k19/issues/17
- https://github.com/commaai/comma2k19/issues/25
- https://raw.githubusercontent.com/commaai/openpilot/master/openpilot/common/transformations/camera.py
- https://raw.githubusercontent.com/commaai/openpilot/v0.7/common/transformations/camera.py
- https://raw.githubusercontent.com/commaai/openpilot/v0.7/common/transformations/model.py
- https://raw.githubusercontent.com/commaai/openpilot/v0.5/selfdrive/car/honda/carstate.py
- https://raw.githubusercontent.com/commaai/openpilot/v0.5/selfdrive/car/toyota/carstate.py
- https://raw.githubusercontent.com/commaai/openpilot/v0.5/opendbc/honda_civic_touring_2016_can_generated.dbc
- https://raw.githubusercontent.com/commaai/openpilot/v0.5/opendbc/toyota_rav4_2017_pt_generated.dbc
- https://academictorrents.com/details/65a2fbc964078aff62076ff4e103f18b951c5ddb
- https://huggingface.co/datasets/commaai/comma2k19
- https://at-web1.www.anandtech.com/show/10411/the-oneplus-3-review/5
- https://github.com/mayankmalik01/Self-driving-car/blob/master/README.md
