#!/usr/bin/env bash
# Run with a local clone containing both the candidate and the original image base.
set -euo pipefail
root=$(cd "$(dirname "$0")/.." && pwd)
candidate=$(realpath "${1:?path to the tested candidate checkout}")
dest=${2:?new compatibility checkout path}
base=7134ebc55f1a9939d2a2c060d0f812db657bf527
(cd "$candidate" && sha256sum -c "$root/files.sha256")
mkdir "$dest"
git -C "$candidate" archive "$base" | tar -x -C "$dest"
while read -r digest file; do
    cp "$candidate/$file" "$dest/$file"
done < "$root/files.sha256"
# The earlier checkout classified this private switch as internal. The registry
# is metadata only. Reproduce that older classification in the image overlay.
sed -i '/"MAGI2_ALLOW_UNSUPPORTED_TOPOLOGY",/a\    "MAGI2_FUSED_SWIGLU7",' "$dest/vllm_omni/config/environment_variable_inventory.py"
(cd "$dest" && sha256sum -c "$root/files.sha256")
