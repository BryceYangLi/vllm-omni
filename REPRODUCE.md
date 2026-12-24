# Reproduction notes

## Check the archived outputs

Run from the root of the evidence branch with Python 3, NumPy, ffmpeg and ffprobe available. The analysis used FFmpeg 4.4.2 and NumPy 2.5.4. Different FFmpeg versions may trim AAC padding differently.

```sh
sha256sum -c SHA256SUMS
python3 scripts/verify.py
```

Each directory contains the original MP4 including its AAC track, a SHA-256 digest from the run, HTTP and server timing excerpts, the eight worker timelines, per-worker allocator peaks, and a cache-clear record. Request identifiers, machine paths and process IDs were omitted. Each timeline contains 100 device-event intervals. FFmpeg compares corresponding frames in native pixel format using average PSNR and all-plane SSIM. SNR uses the sum of squared off samples divided by the sum of squared on-minus-off samples, in dB, on decoded interleaved float PCM, without time shifts or gain matching. The alignment check compares decoded timestamps, gaps and endpoints. It cannot assess semantic synchrony.

## Rebuild the test environment

Use eight idle Ascend 910B3 devices with 64 GiB each. Both arms used the same image `quay.io/ascend/vllm-omni:nightly-20261104-7134ebc`, CANN 9.1.0, driver reported by npu-smi 25.5.1, PyTorch 2.10.0+cpu with torch-npu 2.10.0.post4 and vLLM 0.32.0+empty. Mount [MAGI-2 Preview](https://huggingface.co/sand-ai/MAGI-2-preview/tree/2dea51b64db47ee5b4402d36fd90829a0c58913b) at `/ckpt`. The checkpoint revision is from the download metadata. The input is [SandAI sample_000](https://github.com/SandAI-org/MAGI-2-preview/tree/073c84f2102ec3c9287623113a103c14402770ad/assets), copied byte for byte. The client uses shell command substitution for the prompt, which removes any terminal newlines.

The new upstream package imports compute_mm_prefix_ranges, unavailable in this image. The measured compatibility checkout was built from 68c8740d424e136cf9228f32b1d278b6769047c3 with the seven files in files.sha256 overlaid from the reviewed candidate. For public reproducibility prepare.sh starts from upstream 7134ebc55f1a9939d2a2c060d0f812db657bf527, applies the legacy inventory metadata entry and copies the seven pinned files. We compared its entire vllm_omni directory with the measured directory and found identical contents. Unrelated tests, docs and Buildkite files can differ. The two Git identifiers in this paragraph describe the old runtime, not the new PR head. The candidate must be available locally and match files.sha256. Until that revision is pushed, the archived output analysis can be reproduced independently.

```sh
bash scripts/prepare.sh /path/to/candidate /tmp/magi2-runtime
export PYTHONPATH=/tmp/magi2-runtime:$PYTHONPATH
ASCEND_RT_VISIBLE_DEVICES=0 python3 scripts/probe.py
python3 -m torch.distributed.run --standalone --nproc-per-node=8 scripts/ep8.py
```

Run one arm at a time. Use a fresh server and wait for /health before running the request in another terminal. Stop the first server and wait for its workers to exit before starting the second. Set the same image environment in both terminals. The scripts reproduce the active hooks and launch options, without host-specific reservation management.

```sh
mkdir -p /tmp/replay
bash scripts/serve.sh /tmp/magi2-runtime 0 /tmp/replay/off
bash scripts/request.sh /tmp/replay/off
bash scripts/serve.sh /tmp/magi2-runtime 1 /tmp/replay/on
bash scripts/request.sh /tmp/replay/on
python3 scripts/verify.py /tmp/replay
```

Both runs use eager BF16, TP1, Ulysses 8, resident weights, deterministic mode, the default 16,384-token chunk and native dense attention with mindiesd hidden. The external hook synchronizes and empties the output worker allocator cache before video decode, once in each arm. The device profiler is disabled. The default chunk size is a Python function default in this implementation. The legacy chunk environment variable is recorded for completeness.

## Operator checks

The A2 selection used the two MAGI-2 NPU test modules with `-m 'core_model and npu and A2' --run-level core_model`. The operator probe and the synthetic EP8 check used the same compatibility layout before a comment-only cleanup. Their file hashes are in checks/operator-files.sha256. The Python AST remained identical. The final A2 selection was rerun after cleanup. Synthetic checks and end-to-end measurements have distinct scopes. The EP8 script uses randomly initialized weights and a local smoke-test bound, not a calibrated quality threshold.
