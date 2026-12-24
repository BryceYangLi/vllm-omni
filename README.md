# MAGI-2 Preview on eight Ascend 910B3 cards

Evidence for [vLLM-Omni #11122](https://github.com/vllm-project/vllm-omni/pull/11122) · 24 December 2026

**One 540p image-to-video request per arm.** Switching on packed MoE projections and fused SwiGLU7 reduced client latency from 1,438.82 s to 902.45 s (1.594×). The generated picture and sound changed. Fusion is opt-in. Both arms use the same 16,384-token chunking.

[Input image](input/sample_000.jpeg) · [Prompt](input/sample_000.txt) · [Fusion off MP4](off/output.mp4) · [Fusion on MP4](on/output.mp4) · [Machine-readable results](results.json) · [Reproduction](REPRODUCE.md)

## What ran

The same candidate tree `e43c5d36566388014051d4f9454609338c2efc90` supplied [seven pinned files](files.sha256) to both runs. This tree merges PR head `93d9303e` with main `e75b12fd` and includes the review fixes. The tests used a compatibility runtime based on upstream `7134ebc5` because vLLM 0.32.0 cannot import the full newer package. The results cover the overlaid implementation. Full updated-main integration remains unverified.

Each arm used a fresh server, zero warmup requests and one measured request after readiness, off first. Server startup is excluded. For this single observation P50 and P100 coincide. Only MAGI2_FUSED_SWIGLU7 changed from 0 to 1 among the model settings. Input, 896×512 pixels, 125 frames, 12.5 fps, seed 42 and 100 steps were fixed. The model used BF16 resident weights, TP1 and Ulysses 8. The comparison cannot isolate the respective contributions of packing and fusion.

## Timing and memory

Seconds unless indicated. Rows overlap. The engine contains the pipeline, and the cache clear is part of decoding. The last HTTP timing row is a residual using rounded engine times. The peak is the largest per-worker PyTorch NPU allocation during the pipeline call across eight ranks, including weights. It excludes other processes and driver overhead.

| Measurement | Off | On | Off minus on |
| --- | ---: | ---: | ---: |
| HTTP total | 1,438.825 | 902.449 | +536.375 |
| Engine (stage 0) | 1,437.170 | 900.770 | +536.400 |
| Model pipeline | 1,435.896 | 899.607 | +536.289 |
| Encode reference image | 19.986 | 17.921 | +2.065 |
| Encode prompts | 65.171 | 33.978 | +31.194 |
| Pool figure token | 0.080 | 0.075 | +0.005 |
| Denoising loop | 1,296.594 | 761.467 | +535.127 |
| Decode video latents | 8.584 | 10.762 | -2.178 |
| Decode audio latents | 14.021 | 14.647 | -0.626 |
| Predecode cache clear | 0.720 | 0.600 | +0.120 |
| MP4 response encoding | 1.467 | 1.506 | -0.039 |
| HTTP less engine and MP4 encoding | 0.188 | 0.174 | +0.014 |
| Peak allocated (GiB) | 53.667 | 51.491 | +2.176 |

Rank 0 denoising accounts for 535.13 s of the 536.38 s HTTP difference (1.703× in the loop). Each [off](off/) and [on](on/) directory includes raw per-rank events and allocator records. Both requests used a single output-worker predecode cache clear. There is no second serving stage or connector handoff.

## Output comparison

- Relative to the off arm, video PSNR was 29.913 dB, SSIM 0.929393 and stereo PCM SNR 12.587 dB.
- Both MP4s decoded fully. Both streams start together. The audio decoded endpoint minus the video endpoint was 7.80 / 7.80 ms (off / on), within one 80 ms frame. Both containers report 10 seconds of 44.1 kHz stereo AAC and H.264 video. No gap or overlap above 0.01 ms was found within either stream.
- This is a paired sample, without perceptual evaluation or an equivalence claim. The December off output also differs from an earlier November revision at the same seed. No cross-revision byte identity is claimed. The November outputs were excluded from the timing and quality calculations here.

## Separate operator checks

A single-card [synthetic probe](scripts/probe.py) used 121,010 tokens, two heads, 256 experts per head, top-6 routing, width 256 and expert width 1,280. The [allocator log](checks/probe.log) shows 43.32 GiB unchunked and 6.88 GiB with the default chunk, with equal BF16 results. The reference was copied to CPU before the second call. These are single observations including inputs and weights. The full model was not served unchunked in this pair.

[All nine selected A2 tests passed](checks/a2.log). An [eight-rank synthetic check](checks/ep8.log) exercised six ranks with experts and two padding ranks. It covers one layer. See [reproduction details](REPRODUCE.md) for scope and source hashes.
