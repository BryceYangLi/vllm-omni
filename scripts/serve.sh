#!/usr/bin/env bash
set -euo pipefail
root=$(cd "$(dirname "$0")/.." && pwd)
repo=$(realpath "${1:?compatibility checkout}")
export MAGI2_FUSED_SWIGLU7=${2:?0 or 1}
[[ "$MAGI2_FUSED_SWIGLU7" =~ ^[01]$ ]]
out=$(realpath -m "${3:?new output directory}")
mkdir "$out"
mkdir "$out/timeline"
cd "$repo"
sha256sum -c "$root/files.sha256"
export PYTHONPATH="$root/scripts/hooks:$repo:${PYTHONPATH:-}"
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 VLLM_TARGET_DEVICE=npu
export VLLM_WORKER_MULTIPROC_METHOD=spawn VLLM_USE_BREAKABLE_CUDAGRAPH=0
export LD_PRELOAD=/lib/aarch64-linux-gnu/libjemalloc.so.2 PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export MAGI2_DETERMINISTIC=1 MAGI2_BLOCK_MINDIESD=1 MAGI2_MOE_TOKEN_CHUNK=16384
export MAGI2_FULL_TIMELINE="$out/timeline" MAGI2_FULL_DEVICE_TRACE=0 MAGI2_FULL_MEMORY_PEAKS=1
export MAGI2_PREDECODE_CLEAR=1 MAGI2_PREDECODE_CACHE_LOG="$out/predecode-cache.jsonl"
export VLLM_OMNI_VIDEO_SYNC_TIMEOUT=21600 VLLM_OMNI_DLO_DP_WAVE_TIMEOUT=21600
export VLLM_OMNI_ASYNC_OUTPUT_TIMEOUT=21600 VLLM_OMNI_INPUT_WAIT_TIMEOUT_S=21600
exec vllm serve /ckpt --omni --model-class-name Magi2Pipeline --num-gpus 8 \
  --tensor-parallel-size 1 --ulysses-degree 8 --enforce-eager --host 127.0.0.1 \
  --port 18493 --stage-init-timeout 3600 --init-timeout 3600 \
  --stage-overrides '{"0":{"pin_cpu_memory":false}}' >"$out/server.log" 2>&1
