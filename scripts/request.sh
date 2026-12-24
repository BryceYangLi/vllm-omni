#!/usr/bin/env bash
set -euo pipefail
root=$(cd "$(dirname "$0")/.." && pwd)
out=${1:?same output directory as serve.sh}
[[ -d "$out" && ! -e "$out/output.mp4" ]]
curl --noproxy '*' --fail-with-body -sS --max-time 3600 \
  --write-out 'HTTP=%{http_code}\nTIME_TOTAL=%{time_total}\nSIZE_DOWNLOAD=%{size_download}\n' \
  http://127.0.0.1:18493/v1/videos/sync -H 'Accept: video/mp4' \
  --form-string "prompt=$(cat "$root/input/sample_000.txt")" \
  -F seconds=10 -F size=896x512 -F num_frames=125 -F fps=12.5 \
  -F num_inference_steps=100 -F seed=42 --form-string 'extra_params={"resolution":"540p"}' \
  -F "input_reference=@$root/input/sample_000.jpeg" -o "$out/output.mp4" >"$out/http.txt"
(cd "$out" && sha256sum output.mp4 > output.sha256 && cp timeline/*rank*.json .)
