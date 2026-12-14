# Implementation: optical-flow estimators, timm backbones, and data pipeline on 8 GB GPUs

Research angle `implementation`. Collected 18 Oct 2026 during the literature sweep; confidence per finding as stated.

## Findings

- **torchvision 0.23 RAFT API: torchvision.models.optical_flow.raft_large(weights=Raft_Large_Weights.X) and raft_small(weights=Raft_Small_Weights.DEFAULT). forward(image1, image2, num_flow_updates=12) returns a Python list with one full-resolution flow (N,2,H,W) per iteration, in pixel units; use the last element. H and W must be divisible by 8 (ValueError otherwise). Minimum input is 128x128. weights.transforms() rescales to [-1,1]. The official example resizes with antialias=False because the models were trained that way.**
  - Evidence: From the raft.py source: 'input image H and W should be divisible by 8', and num_flow_updates: int = 12. The docs list min_size (128,128). The optical-flow example uses F.resize(size=[520,960], antialias=False), then list_of_flows[-1].
  - Source: https://raw.githubusercontent.com/pytorch/vision/main/torchvision/models/optical_flow/raft.py ; https://docs.pytorch.org/vision/stable/auto_examples/others/plot_optical_flow.html
  - Confidence: high
- **torchvision RAFT weights. raft_large has 5.26M params and 211 GFLOPS, 20.1 MB, with 6 weight sets including KITTI-finetuned C_T_SKHT_K_V1/V2. raft_small has 0.99M params and 47.7 GFLOPS, with C_T only (no KITTI/Sintel finetune). For dashcam/driving, the KITTI-finetuned raft_large weights are the closest domain match.**
  - Evidence: C_T_V2: Sintel-train clean 1.38 / final 2.72 EPE, KITTI-train per-image EPE 4.51, Fl-all 16.07%. C_T_SKHT_K_V2: KITTI-test Fl-all 5.19%. raft_small C_T_V2: Sintel clean 1.99 / final 3.28, KITTI-train EPE 7.60, Fl-all 25.2%.
  - Source: https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.optical_flow.raft_large.html ; https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.optical_flow.raft_small.html
  - Confidence: high
- **Measured speed and memory of flow models on one RTX 3090 at 500x1000 input, batch 1 (ptlflow benchmark, PyTorch 2.2.2, CUDA 12.1). Fastest: rapidflow and neuflow/neuflow2. Mid: sea_raft_s/m, gmflow, raft_small. Slow: raft, gmflow_refine. Very slow and memory-heavy: flowformer/flowformer++. Every model except FlowFormer uses at most 1.6 GB in fp16 at this size, so all fit easily on an 8 GB 3070.**
  - Evidence: fp16 ms / fp16 GB: raft 85.0/0.87, raft_small 35.0/0.72, sea_raft_s 27.8/0.78, sea_raft_m 40.0/0.81, sea_raft_l 61.1/0.81, neuflow 7.0/0.71, neuflow2 12.1/0.78, gmflow 28.2/0.93, gmflow_refine 72.8/1.57, unimatch 28.5/0.97, flowformer 182/3.48, flowformer_pp 184/2.71, rapidflow_it3 7.0/0.71, rapidflow_it6 9.2/0.71. fp32 for raft is 139 ms / 1.24 GB.
  - Source: https://ptlflow.readthedocs.io/en/latest/results/model_benchmark.html
  - Confidence: high
- **NeuFlow v2 (9 iterations) is both more accurate zero-shot (C+T) than RAFT-32iter on Sintel and KITTI and about 8x faster in half precision. GMFlow is fast but weak on KITTI (driving), with Fl-all about 30%.**
  - Evidence: Table I. RAFT: Sintel clean/final 1.43/2.71 EPE, KITTI EPE 5.04, Fl 17.4%, 0.125 s on RTX 2080. GMFlow: 1.50/2.96, KITTI 10.3 / 33.6%, 0.046 s. NeuFlow v1: 1.66/3.13, 12.4 / 32.5%, 0.009 s. NeuFlow v2: 1.24/2.67, KITTI 4.33 / 15.3%, 0.015 s. Timing is at Sintel 1024x436, fp16, RTX 2080.
  - Source: https://arxiv.org/html/2408.10161v1
  - Confidence: high
- **SEA-RAFT (ECCV 2024) is about 2x faster than RAFT and more accurate on zero-shot KITTI. S and M use 4 iterations; L uses 12. Its speed comes from directly regressing the initial flow plus fewer iterations. BSD-3 license. Checkpoints are on Google Drive and on HF as MemorySlices/Tartan-C-T-TSKH-spring540x960-M. The repo targets PyTorch 2.2 but has plain pip requirements.**
  - Evidence: Zero-shot (C+T) KITTI Fl-all: RAFT 17.4%, SEA-RAFT S 15.8%, M 14.2%, L 12.9%. Latency on RTX3090 at 540x960, bs1: RAFT 140.7 ms / 938 GMACs, SEA-RAFT M 70.96 ms / 487 GMACs, L 108 ms / 655 GMACs. Authors claim 21 fps at 1080p for the smallest model.
  - Source: https://arxiv.org/html/2405.14793v1 ; https://github.com/princeton-vl/SEA-RAFT
  - Confidence: high
- **ptlflow (pip package, v0.4.3) bundles RAFT, SEA-RAFT, NeuFlow/NeuFlow2, GMFlow/UniMatch, RAPIDFlow, FlowFormer and others behind a single API with pretrained checkpoints. Its dependencies do not pin torch/torchvision, and it needs timm<1.1 (compatible with 1.0.25), lightning>=2.1,<2.7 and opencv-python<4.14. Installing it into a cloned conda env should not replace torch 2.8, but this was not tested.**
  - Evidence: pyproject.toml lists einops, h5py, kaleido, lightning[pytorch-extra]>=2.1,<2.7, opencv-python<4.14, timm<1.1, and so on, with no torch pin; requires-python >=3.10,<3.15.
  - Source: https://raw.githubusercontent.com/hmorimitsu/ptlflow/main/pyproject.toml
  - Confidence: medium
- **NeuFlow v2 official repo: Apache-2.0 license, requires PyTorch >=2.0. Checkpoints neuflow_mixed.pth, neuflow_sintel.pth and neuflow_things.pth ship in the repo. Run infer.py, or infer_hf.py to load from HuggingFace.**
  - Evidence: README of neufieldrobotics/NeuFlow_v2.
  - Source: https://github.com/neufieldrobotics/NeuFlow_v2
  - Confidence: high
- **UniMatch/GMFlow official code was developed on PyTorch 1.9 / CUDA 10.2 and the README says newer versions should work. Install is via conda_environment.yml or pip_install.sh, so it is more friction than torchvision or ptlflow. Zero-shot KITTI accuracy is poor (Fl-all 28.7 to 33.6%) compared with RAFT-family models.**
  - Evidence: unimatch README; KITTI numbers from the SEA-RAFT and NeuFlow v2 tables.
  - Source: https://github.com/autonomousvision/unimatch ; https://arxiv.org/html/2405.14793v1
  - Confidence: high
- **OpenCV pip wheels (opencv-python / opencv-contrib-python) are CPU-only. cv2.cuda.NvidiaOpticalFlow_2_0 (NVIDIA hardware optical-flow engine, Turing and later, so the RTX 3070 has it) requires building OpenCV with CUDA from source. That makes it impractical without modifying the environment. CPU DIS (cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_FAST/MEDIUM/ULTRAFAST)) and Farneback (cv2.calcOpticalFlowFarneback) are in the main module of the pip wheels.**
  - Evidence: PyPI: 'Pre-built CPU-only OpenCV packages for Python'; CUDA requires a manual build. OpenCV docs: the NVIDIA HW optical-flow accelerator exists 'starting with Turing'.
  - Source: https://pypi.org/project/opencv-python/ ; https://docs.opencv.org/4.9.0/d5/d26/classcv_1_1cuda_1_1NvidiaHWOpticalFlow.html
  - Confidence: high
- **NVIDIA Optical Flow SDK hardware engine is very fast but low accuracy. On an RTX 3090 at 1080p, KITTI 2015 Fl-all on non-occluded pixels is 18-25% and frame rates are high. The output is a grid (1x1, 2x2 or 4x4) at quarter-pixel precision.**
  - Evidence: 4x4 grid: SLOW 200 fps (Fl-all NOC 18.65%), MEDIUM 405 fps, FAST 613 fps. 1x1 grid: SLOW 29 fps, FAST 85 fps. My reading of a flattened table.
  - Source: https://docs.nvidia.com/video-technologies/optical-flow-sdk/nvofa-application-note
  - Confidence: medium
- **DIS (Kroeger et al. ECCV 2016) runs at 300-600 Hz on a single CPU core at its fastest operating points (reported for Sintel 1024x436). Accuracy is far below learned flow; an aggregator lists Sintel final test EPE at about 10.1, versus about 4-5 for RAFT-class models. With 32 cores, CPU DIS at 320x240 could process 86k pairs in minutes.**
  - Evidence: Abstract: 'runs at 300Hz up to 600Hz on a single CPU core'. Figure 1 operating points: about 0.66 px EPE at 10 Hz, 1.52 at 300 Hz, 1.89 at 600 Hz (dataset not confirmed). The Sintel figure comes from a third-party aggregator and could not be verified.
  - Source: https://arxiv.org/abs/1603.03590
  - Confidence: medium
- **RAFT at low resolution: the all-pairs correlation has 4 pyramid levels at 1/8 resolution, with lookup radius 4 (large) or 3 (small). The coarsest level spans up to about 4*8*8 = 256 px, so large displacements are not the problem when downscaling a highway dashcam. The real risk at 320x240 is that the 1/8 feature grid is only 40x30, and far-field and near-horizon flow becomes sub-pixel. Speed resolution then depends on RAFT's sub-pixel precision (EPE of 1-3 px on benchmarks), and bilinear resizing smooths the flow. This is my inference; I found no primary source documenting a specific RAFT low-resolution failure.**
  - Evidence: corr_block num_levels=4, radius=4 (large) or 3 (small) in raft.py. MathWorks RAFT docs warn that downscaling/upscaling 'can introduce numerical inaccuracies and overly-smoothed results'.
  - Source: https://raw.githubusercontent.com/pytorch/vision/main/torchvision/models/optical_flow/raft.py ; https://www.mathworks.com/help/vision/ref/opticalflowraft.html
  - Confidence: low
- **RAFT under fp16: the reference RAFT code runs the encoders under autocast but casts features to float32 before the correlation volume. ptlflow measured RAFT running in fp16 at 0.61x the fp32 time. I did not find documentation that torchvision's raft_large is autocast-safe; grid_sample can give NaN/inf under mixed precision if coordinates blow up. Validate fp16 or bf16 flow against fp32 on a few hundred pairs.**
  - Evidence: PyTorch forum thread on grid_sample NaNs under AMP; grid_sampler is on the autocast promote list (PR #58618); ptlflow shows raft at 85 ms fp16 vs 139 ms fp32.
  - Source: https://discuss.pytorch.org/t/nans-in-torch-nn-functional-grid-sample-with-mixed-precision/110450 ; https://ptlflow.readthedocs.io/en/latest/results/model_benchmark.html
  - Confidence: medium
- **timm in_chans adaptation (timm.models._manipulate.adapt_input_conv, called from load_pretrained for the pretrained_cfg 'first_conv'). With in_chans=1 the RGB filters are summed. Otherwise the 3-channel filters are tiled ceil(in_chans/3) times, truncated to in_chans, and scaled by 3/in_chans. For in_chans=6 this gives [R,G,B,R,G,B]*0.5, a natural fit for two stacked RGB frames. For in_chans=2 it keeps only the R and G filters scaled by 1.5, which is arbitrary for (u,v) flow. If adaptation raises NotImplementedError, the stem is randomly initialized and strict=False.**
  - Evidence: Code: repeat = int(math.ceil(in_chans / base_chans)); conv_weight = conv_weight.repeat(1, repeat, 1, 1)[:, :in_chans]; conv_weight *= base_chans / float(in_chans). _builder.py deletes the weight on NotImplementedError ('using random init for this layer'). A num_classes mismatch drops the classifier.
  - Source: https://raw.githubusercontent.com/huggingface/pytorch-image-models/main/timm/models/_manipulate.py ; https://raw.githubusercontent.com/huggingface/pytorch-image-models/main/timm/models/_builder.py
  - Confidence: high
- **ImageNet pretraining helps flow-input CNNs when the first layer is adapted by averaging the RGB filters and replicating them across flow channels (TSN 'cross-modality pre-training'). On UCF101 split 1, the temporal (flow) ConvNet improved from 81.7% from scratch to 86.6%. This is action recognition with flow mapped linearly to 0-255, not regression, so transfer to speed regression is plausible but unverified.**
  - Evidence: TSN Table 1: From Scratch 81.7%; + Cross modality pre-training 86.6%; + Partial BN with dropout 87.2%.
  - Source: https://ar5iv.labs.arxiv.org/html/1608.00859
  - Confidence: high
- **timm official training throughput on one RTX 3090 (AMP fp16, NCHW, PyTorch 1.12). The batch size each benchmark used is the largest that fit in 24 GB after the script's OOM-retry decay. That gives a rough per-sample memory bound: a 24 GB batch-size-B run implies under about 24/B GB per sample, including weights and optimizer.**
  - Evidence: train samples/s @ batch, img size: resnet18 2764 @512,224; resnet34 1622 @512; resnet50 826 @512; efficientnet_b0 1459 @384; b1 1030 @256; b2 800 @256,256px; b3 457 @128,288px; tf_efficientnetv2_s 389 @128,300px; convnext_nano 1234 @512; convnext_tiny 813 @256; regnety_008 1499 @512; regnety_016 954 @512; regnety_032 697 @384; vit_small_patch16_224 1053 @384; mobilenetv3_large_100 2167 @512.
  - Source: https://raw.githubusercontent.com/huggingface/pytorch-image-models/main/results/benchmark-train-amp-nchw-pt112-cu113-rtx3090.csv
  - Confidence: high
- **timm inference throughput on RTX 3090 (AMP, PyTorch 2.4) and activation counts (MACTs, millions), useful for scaling to 288-384 px. DINOv2 ViT-S/14 is costly at its native 518 px (46.8 GMACs, 199M activations) and should be run at about 224 px (a multiple of 14), or with dynamic_img_size=True.**
  - Evidence: samples/s, GMACs, M activations: resnet18@224 9260, 1.82, 2.48. resnet50@224 3219, 4.11, 11.1. efficientnet_b0@224 6925, 0.40, 6.75. efficientnet_b3@320 1852, 2.01, 26.5. tf_efficientnetv2_s@384 1069, 8.44, 35.8. convnext_nano@288 2652, 4.06, 13.8. convnext_tiny@224 3090, 4.47, 13.4. convnext_tiny@384 1087, 13.1, 39.5. regnety_032@288 1721, 5.29, 18.6. vit_small_patch16_224 4585, 4.61, 12.0. vit_small_patch14_dinov2@518 488, 46.8, 198.8.
  - Source: https://raw.githubusercontent.com/huggingface/pytorch-image-models/main/results/benchmark-infer-amp-nchw-pt240-cu124-rtx3090.csv
  - Confidence: high
- **RTX 3070 vs RTX 3090: 5,888 vs 10,496 CUDA cores (0.56x) and 8 vs 24 GB VRAM. Expect a 3070 to reach roughly 0.5-0.6x of the 3090 throughputs above. That ratio is my inference from core counts and memory bandwidth (448 vs 936 GB/s, a widely published spec not re-verified here). The GPUs are also shared with another user.**
  - Evidence: Lambda deep-dive spec table.
  - Source: https://lambda.ai/blog/deep-learning-hardware-deep-dive-rtx-30xx
  - Confidence: medium
- **JPEG decoding throughput. On single-threaded libjpeg-turbo-class decoders (ImageNet val, about 500x400 typical, including disk I/O, Apple M4 Max), kornia-rs, OpenCV and torchvision run at about 1000 img/s and Pillow at about 775 img/s. Linux x86 tiers: jpeg4py leading; kornia-rs and OpenCV high; torchvision and Pillow-SIMD mid; plain Pillow lower (no x86 numbers extracted). Scaling by pixel count to 1164x874 (1.02 MP, about 5x) suggests about 150-200 full decodes/s per core (my inference).**
  - Evidence: Section 3.1.1 of 'Need for Speed' (arXiv 2501.13131): kornia-rs 1034, OpenCV 1016, torchvision 992, imageio 777, Pillow 775, skimage 766, TF 664 img/s.
  - Source: https://arxiv.org/html/2501.13131v1
  - Confidence: medium
- **JPEG DCT-domain downscaled decoding avoids most decode cost when building small caches. OpenCV: cv2.imread(path, cv2.IMREAD_REDUCED_COLOR_2, _4 or _8) (also GRAYSCALE variants). Pillow: Image.draft('RGB', (w,h)) before load(), JPEG/MPO only; thumbnail() uses draft internally. For 1164x874, scale 1/2 gives about 582x437 and 1/4 gives about 291x219. torchvision.io.decode_jpeg has no scale option.**
  - Evidence: imgcodecs.hpp: IMREAD_REDUCED_COLOR_2 = 17 '... image size reduced 1/2' (4 -> 33, 8 -> 65). Pillow docs: draft() is 'implemented only for JPEG and MPO images'.
  - Source: https://raw.githubusercontent.com/opencv/opencv/4.x/modules/imgcodecs/include/opencv2/imgcodecs.hpp ; https://pillow.readthedocs.io/en/stable/reference/Image.html
  - Confidence: high
- **torchvision 0.23 GPU decoding: torchvision.io.decode_jpeg(input: Tensor | list[Tensor], mode=ImageReadMode.RGB, device='cuda') uses nvJPEG. Input bytes come from torchvision.io.read_file and must be on CPU. A list input is more efficient on CUDA, while on CPU it is the same as single calls. The device parameter is Beta. nvJPEG leaks memory on CUDA <11.6, which does not affect CUDA 12.8. The RTX 3070 has no hardware JPEG engine (that is A100/H100), so nvJPEG runs as hybrid CUDA. No published torchvision GPU decode throughput was found.**
  - Evidence: decode_jpeg docs for 0.23.
  - Source: https://docs.pytorch.org/vision/0.23/generated/torchvision.io.decode_jpeg.html ; https://developer.nvidia.com/blog/loading-data-fast-with-dali-and-new-jpeg-decoder-in-a100
  - Confidence: medium
- **DALI is pip-installable into a cloned env without conda changes: pip install --extra-index-url https://pypi.nvidia.com --upgrade nvidia-dali-cuda120 (driver >=525.60). The decoder is nvidia.dali.fn.decoders.image(device='mixed') on nvImageCodec, and GPU decoding covers JPEG and JPEG2000. For a fixed 91k-frame dataset decoded once into a memmap cache, DALI is unnecessary overhead.**
  - Evidence: DALI installation docs and fn.decoders.image docs.
  - Source: https://docs.nvidia.com/deeplearning/dali/user-guide/docs/installation.html ; https://docs.nvidia.com/deeplearning/dali/user-guide/docs/operations/nvidia.dali.fn.decoders.image.html
  - Confidence: high
- **Prior comma.ai speedchallenge flow+CNN repos give little quantitative guidance. voof (Farneback or PWC-Net flow into an NVIDIA PilotNet-style CNN, 80/20 non-shuffled split) reports no MSE numbers and says the models 'generalize poorly' to the separate test video. Another repo reports MSE ~3.0 train and ~4.0 validation, i.e. RMSE ~1.7 and 2.0 (units presumably mph^2, unverified). These are not comparable to this task's held-out-drive split.**
  - Evidence: READMEs.
  - Source: https://github.com/antoninodimaggio/voof ; https://github.com/mayankmalik01/Self-driving-car/blob/master/README.md
  - Confidence: low

## Numbers

| What | Value | Source |
|---|---|---|
| torchvision raft_large params / GFLOPS / file size | 5,257,536 params; 211.01 GFLOPS; 20.1 MB | https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.optical_flow.raft_large.html |
| torchvision raft_small params / GFLOPS / file size | 990,162 params; 47.66 GFLOPS; 3.8 MB | https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.optical_flow.raft_small.html |
| raft_large C_T_SKHT_K_V2 KITTI-test Fl-all | 5.19 % | https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.optical_flow.raft_large.html |
| raft_large C_T_V2 KITTI-train per-image EPE / Fl-all | 4.51 px / 16.07 % | https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.optical_flow.raft_large.html |
| raft_small C_T_V2 KITTI-train per-image EPE / Fl-all | 7.60 px / 25.24 % | https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.optical_flow.raft_small.html |
| RAFT default num_flow_updates; input divisibility; min size | 12 iterations; H,W divisible by 8; min 128x128 px | https://raw.githubusercontent.com/pytorch/vision/main/torchvision/models/optical_flow/raft.py |
| RAFT (large) time/memory, RTX 3090, 500x1000, bs1 | 85.0 ms fp16 / 0.87 GB; 139.3 ms fp32 / 1.24 GB | https://ptlflow.readthedocs.io/en/latest/results/model_benchmark.html |
| raft_small time/memory, RTX 3090, 500x1000 | 35.0 ms fp16 / 0.72 GB; 53.5 ms fp32 | https://ptlflow.readthedocs.io/en/latest/results/model_benchmark.html |
| SEA-RAFT S/M/L fp16 time, RTX 3090, 500x1000 | 27.8 / 40.0 / 61.1 ms (about 0.78-0.81 GB) | https://ptlflow.readthedocs.io/en/latest/results/model_benchmark.html |
| NeuFlow v1 / v2 fp16 time, RTX 3090, 500x1000 | 7.0 ms / 12.1 ms (0.71 / 0.78 GB) | https://ptlflow.readthedocs.io/en/latest/results/model_benchmark.html |
| GMFlow / UniMatch / GMFlow-refine fp16 time, RTX 3090, 500x1000 | 28.2 / 28.5 / 72.8 ms | https://ptlflow.readthedocs.io/en/latest/results/model_benchmark.html |
| FlowFormer / FlowFormer++ fp16 time and memory, RTX 3090, 500x1000 | 182 ms / 3.48 GB; 184 ms / 2.71 GB (fp32 about 394-411 ms, 4.8-6.1 GB) | https://ptlflow.readthedocs.io/en/latest/results/model_benchmark.html |
| RAPIDFlow it3 / it6 fp16 time, RTX 3090, 500x1000 | 7.0 / 9.2 ms | https://ptlflow.readthedocs.io/en/latest/results/model_benchmark.html |
| SEA-RAFT M / L / RAFT latency, RTX 3090, 540x960, bs1 | 70.96 ms / 108.0 ms / 140.7 ms (487 / 655 / 938 GMACs) | https://arxiv.org/html/2405.14793v1 |
| Zero-shot (C+T) KITTI Fl-all: RAFT / SEA-RAFT S / M / L | 17.4 / 15.8 / 14.2 / 12.9 % | https://arxiv.org/html/2405.14793v1 |
| NeuFlow v2 (9 it) zero-shot Sintel clean/final EPE, KITTI EPE/Fl-all, RTX 2080 fp16 time at 1024x436 | 1.24 / 2.67 px; 4.33 px / 15.3 %; 0.015 s | https://arxiv.org/html/2408.10161v1 |
| RAFT 32-iter zero-shot KITTI EPE/Fl-all and RTX 2080 time at 1024x436 | 5.04 px / 17.4 %; 0.125 s | https://arxiv.org/html/2408.10161v1 |
| GMFlow zero-shot KITTI EPE / Fl-all | 10.3 px / 33.6 % | https://arxiv.org/html/2408.10161v1 |
| NVIDIA HW optical flow, RTX 3090, 1080p, 4x4 grid SLOW / MEDIUM / FAST | 200 / 405 / 613 fps; KITTI NOC Fl-all 18.65 / 22.23 / 25.44 % | https://docs.nvidia.com/video-technologies/optical-flow-sdk/nvofa-application-note |
| NVIDIA HW optical flow, RTX 3090, 1080p, 1x1 grid SLOW / FAST | 29 / 85 fps | https://docs.nvidia.com/video-technologies/optical-flow-sdk/nvofa-application-note |
| DIS optical flow single-core speed | 300-600 Hz (fast operating points); about 42-46 Hz including preprocessing at 1024x436 for a slower point | https://arxiv.org/abs/1603.03590 |
| Estimated 3070 time to precompute RAFT-large flow (12 iters, fp16) for 86,400 pairs at 320x240 / 448x320 / 640x480 | about 0.5 / 1.0 / 2.1 GPU-hours (scaling 85 ms at 0.5 MP on a 3090 linearly by pixels, x1.7 for 3070; batching may halve this). Inference, low confidence. | derived from https://ptlflow.readthedocs.io/en/latest/results/model_benchmark.html |
| Estimated 3070 time for NeuFlow v2 / SEA-RAFT-M flow for 86,400 pairs at 448x320 | about 0.15 / 0.5 GPU-hours (same scaling). Inference, low confidence. | derived from https://ptlflow.readthedocs.io/en/latest/results/model_benchmark.html |
| Estimated total for RAFT-large at 3 resolutions (320x240 + 448x320 + 640x480), 86,400 pairs each | about 3.6 GPU-hours on one 3070 (about 1.8 h wall-clock on 2 GPUs); about 1.5 GPU-hours with raft_small or SEA-RAFT-M. Inference, low confidence. | derived |
| Consecutive frame pairs actually available (76 segments x 1199) | 91,124 pairs (91,200 frames total over train+val+test) | arithmetic from task setting |
| uint8 RGB memmap size for 86,400 frames at 256x192 / 320x240 / 448x336 | 12.74 GB / 19.91 GB / 39.02 GB (147,456 / 230,400 / 451,584 bytes per frame); grayscale is 1/3 of this | arithmetic |
| uint8 RGB memmap size for all 91,200 frames at 256x192 / 320x240 / 448x336 | 13.45 GB / 21.01 GB / 41.18 GB | arithmetic |
| fp16 2-channel flow cache, 86,400 pairs at 160x120 / 320x240 / 448x320 | 6.6 GB / 26.5 GB / 49.5 GB (76,800 / 307,200 / 573,440 bytes per pair) | arithmetic |
| Single-thread JPEG decode throughput (about 500x400 ImageNet, M4 Max): kornia-rs / OpenCV / torchvision / Pillow | 1034 / 1016 / 992 / 775 img/s | https://arxiv.org/html/2501.13131v1 |
| Estimated full-res 1164x874 decode per core | about 150-200 img/s/core, so about 3,000-5,000 img/s with 24-30 workers; full 91,200-frame cache build in about 0.5-2 min of CPU plus disk I/O. Inference, low confidence. | derived from https://arxiv.org/html/2501.13131v1 |
| timm train throughput, RTX 3090 AMP fp16 (samples/s @ batch, px) | resnet18 2764@512,224; resnet34 1622@512; resnet50 826@512; effnet_b0 1459@384; b2 800@256,256; b3 457@128,288; tf_effnetv2_s 389@128,300; convnext_nano 1234@512; convnext_tiny 813@256; regnety_016 954@512; regnety_032 697@384; vit_small_patch16_224 1053@384 | https://raw.githubusercontent.com/huggingface/pytorch-image-models/main/results/benchmark-train-amp-nchw-pt112-cu113-rtx3090.csv |
| Implied per-sample training memory upper bound (24 GB / benchmark batch) | resnet50 <=47 MB, convnext_nano <=47 MB, convnext_tiny <=94 MB, effnet_b0 <=63 MB, vit_s16 <=63 MB, effnet_b3@288 <=188 MB, tf_effnetv2_s@300 <=188 MB. At batch 32 that is about <=1.5, <=3, <=2, <=6 GB respectively. Inference, low-medium confidence. | derived from https://raw.githubusercontent.com/huggingface/pytorch-image-models/main/results/benchmark-train-amp-nchw-pt112-cu113-rtx3090.csv |
| timm activations (millions) per image: convnext_tiny@224/288/384; resnet50@224; effnet_b0@224; vit_s16@224 | 13.4 / 22.2 / 39.5; 11.1; 6.75; 12.0 M activations | https://raw.githubusercontent.com/huggingface/pytorch-image-models/main/results/benchmark-infer-amp-nchw-pt240-cu124-rtx3090.csv |
| vit_small_patch14_dinov2 at native 518 px | 22.06 M params, 46.76 GMACs, 198.8 M activations, 488 img/s inference on 3090 | https://raw.githubusercontent.com/huggingface/pytorch-image-models/main/results/benchmark-infer-amp-nchw-pt240-cu124-rtx3090.csv |
| TSN flow-stream UCF101 split 1 accuracy: from scratch vs cross-modality ImageNet init | 81.7 % vs 86.6 % (+4.9 points) | https://ar5iv.labs.arxiv.org/html/1608.00859 |
| RTX 3070 vs 3090 CUDA cores / VRAM / board power | 5,888 vs 10,496; 8 vs 24 GB; 220 vs 350 W | https://lambda.ai/blog/deep-learning-hardware-deep-dive-rtx-30xx |

## Recommendations

- Build the data cache once on CPU. Decode every JPEG with cv2.imread(p, cv2.IMREAD_REDUCED_COLOR_2) (or PIL Image.draft) to about 582x437, resize to the target size(s), and write uint8 np.memmap arrays of shape (N,H,W,3), for example 320x240 (about 21 GB for 91,200 frames) and optionally 448x336 (about 41 GB). Use multiprocessing over 24-30 cores. 320x240 fits entirely in the 62 GB page cache, so a training DataLoader just indexes the memmap and needs no JPEG decoding or DALI.
- Choose flow sizes that are multiples of 8 for RAFT (e.g. 320x240, 448x320 or 448x336, 640x480), and keep the 4:3 aspect (1164x874 is about 4:3). Store flow as float16 (N,2,H,W) memmaps; 320x240 flow is about 26.5 GB.
- Flow estimator: start with torchvision raft_large(weights=Raft_Large_Weights.C_T_SKHT_K_V2) (KITTI-finetuned, driving domain), since it needs no install. Run it under torch.inference_mode() with batch 16-32 and num_flow_updates=12 at 448x320. Validate fp16 against fp32 on about 200 pairs before using autocast. Expect at most about 1 GPU-hour per resolution for 86-91k pairs on one 3070. If more speed or accuracy is needed, pip install ptlflow into a cloned env and use sea_raft_m (about 2x faster than RAFT, better KITTI zero-shot) or neuflow2 (about 7x faster, comparable accuracy).
- Avoid GMFlow/UniMatch: KITTI Fl-all is about 30%, poor on driving scenes. Avoid FlowFormer: about 2x slower than RAFT and 3.5 GB. Avoid NVIDIA HW optical flow: it requires a CUDA OpenCV build. Use CPU DIS (cv2.DISOpticalFlow_create, PRESET_MEDIUM) only as a cheap baseline or a sanity cross-check on all 32 cores.
- Consider flow at stride 1 and also stride 2 (t, t+2) so slow, stopped, and highway regimes all give well-conditioned pixel displacements. At 320x240 far-field flow is sub-pixel, and speed precision of about 1% needs either higher resolution or longer baselines plus temporal smoothing over many frames.
- Backbone: on 8 GB shared VRAM with bf16 autocast, use timm.create_model(name, pretrained=True, in_chans=C, num_classes=1). Good choices are resnet34/resnet50, efficientnet_b0-b2, convnext_nano, regnety_016/032, or convnext_tiny at 224-288 px. All fit at batch 32 by the timm-benchmark memory bounds (about 1.5-3 GB). efficientnet_b3/tf_efficientnetv2_s at 288-300+ px and convnext_tiny at 384 approach about 6 GB at batch 32; use model.set_grad_checkpointing() or batch 16. Use channels_last.
- Input channels: for two stacked RGB frames use in_chans=6; timm tiles and halves the weights automatically, which is sensible. For 2-channel (u,v) flow, either pass in_chans=2, which keeps only the R and G filters x1.5 (arbitrary), or overwrite the stem with the TSN cross-modality init (mean over RGB, replicated per channel). Alternatively feed 3 channels (u, v, |flow|) to keep the pretrained stem intact. TSN evidence (+4.9 points on UCF101) suggests ImageNet init still helps on flow inputs.
- DINOv2 ViT-S/14: use vit_small_patch14_dinov2.lvd142m with img_size=224 (a multiple of 14) or dynamic_img_size=True. At native 518 px it costs 46.8 GMACs and 199M activations per image, too heavy for 8 GB training at batch 32.
- Budget estimate: flow precompute for 3 resolutions is about 1.5-3.6 GPU-hours total (split across 2 GPUs, each run under the 4 GPU-hour approval threshold). One training epoch over 72k samples with a resnet34/convnext_nano-class model at 224 px should take only a few minutes on a 3070 (about 0.5x the 3090 rates of 1,200-1,600 samples/s), so many ablations fit within 11 days.

## Open questions

- No published measurement of torchvision raft_large/raft_small throughput at 320x240 or 448x320 on an RTX 3070 with batching. The GPU-hour figures are extrapolated from 3090 results at 500x1000, batch 1. A 5-minute micro-benchmark is needed.
- Whether torchvision RAFT is numerically stable under torch.autocast fp16 or bf16 (correlation and grid_sample path) is undocumented. ptlflow's RAFT runs in fp16, but its code path differs.
- Whether ptlflow (lightning<2.7, opencv-python<4.14) installs cleanly into a clone of the torch 2.8 / CUDA 12.8 env without pulling a different torch is untested.
- No primary-source benchmark of torchvision.io.decode_jpeg on GPU (nvJPEG on a 3070) or of pillow-simd on x86 Linux for about 1 MP JPEGs was found. CPU numbers are extrapolated from about 0.2 MP ImageNet images on Apple M4.
- Exact training peak memory at batch 32 for each timm model under bf16 was not found. The upper bounds come from timm's 24 GB benchmark batch sizes and need verification with torch.cuda.max_memory_allocated.
- How much flow-estimator quality (RAFT vs SEA-RAFT vs NeuFlow2 vs DIS) actually matters for downstream speed RMSE on comma2k19 is unknown. No source compares flow estimators for ego-speed regression on a held-out drive.
- Whether ImageNet pretraining helps for flow-to-speed regression (as opposed to action recognition) is not directly verified.
- Whether the comma2k19 frames contain the ego hood or static overlays that should be cropped before flow; that is data-specific and could not be checked from the web.

## Sources

- https://docs.pytorch.org/vision/stable/models/raft.html
- https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.optical_flow.raft_large.html
- https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.optical_flow.raft_small.html
- https://raw.githubusercontent.com/pytorch/vision/main/torchvision/models/optical_flow/raft.py
- https://docs.pytorch.org/vision/stable/auto_examples/others/plot_optical_flow.html
- https://ptlflow.readthedocs.io/en/latest/results/model_benchmark.html
- https://raw.githubusercontent.com/hmorimitsu/ptlflow/main/pyproject.toml
- https://arxiv.org/html/2405.14793v1
- https://github.com/princeton-vl/SEA-RAFT
- https://arxiv.org/html/2408.10161v1
- https://github.com/neufieldrobotics/NeuFlow_v2
- https://github.com/autonomousvision/unimatch
- https://arxiv.org/abs/1603.03590
- https://pypi.org/project/opencv-python/
- https://docs.opencv.org/4.9.0/d5/d26/classcv_1_1cuda_1_1NvidiaHWOpticalFlow.html
- https://docs.nvidia.com/video-technologies/optical-flow-sdk/nvofa-application-note
- https://www.mathworks.com/help/vision/ref/opticalflowraft.html
- https://discuss.pytorch.org/t/nans-in-torch-nn-functional-grid-sample-with-mixed-precision/110450
- https://raw.githubusercontent.com/huggingface/pytorch-image-models/main/timm/models/_manipulate.py
- https://raw.githubusercontent.com/huggingface/pytorch-image-models/main/timm/models/_builder.py
- https://raw.githubusercontent.com/huggingface/pytorch-image-models/main/benchmark.py
- https://github.com/huggingface/pytorch-image-models/tree/main/results
- https://raw.githubusercontent.com/huggingface/pytorch-image-models/main/results/benchmark-train-amp-nchw-pt112-cu113-rtx3090.csv
- https://raw.githubusercontent.com/huggingface/pytorch-image-models/main/results/benchmark-infer-amp-nchw-pt240-cu124-rtx3090.csv
- https://ar5iv.labs.arxiv.org/html/1608.00859
- https://lambda.ai/blog/deep-learning-hardware-deep-dive-rtx-30xx
- https://arxiv.org/html/2501.13131v1
- https://github.com/ternaus/imread_benchmark
- https://raw.githubusercontent.com/opencv/opencv/4.x/modules/imgcodecs/include/opencv2/imgcodecs.hpp
- https://pillow.readthedocs.io/en/stable/reference/Image.html
- https://docs.pytorch.org/vision/0.23/generated/torchvision.io.decode_jpeg.html
- https://developer.nvidia.com/blog/loading-data-fast-with-dali-and-new-jpeg-decoder-in-a100
- https://docs.nvidia.com/deeplearning/dali/user-guide/docs/installation.html
- https://docs.nvidia.com/deeplearning/dali/user-guide/docs/operations/nvidia.dali.fn.decoders.image.html
- https://github.com/antoninodimaggio/voof
- https://github.com/mayankmalik01/Self-driving-car/blob/master/README.md
