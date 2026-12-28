#!/usr/bin/env bash
# Existing splits are reusable only when the manifest, file set and schema match.
set -euo pipefail
out=${1:-data/baseline}
collect() {
    local dir="$out/$1" start="$2" count="$3"
    shift 3
    if [[ -e "$dir" ]]; then
        python - "$dir" "$start" "$count" "$@" <<'PY'
import json
from pathlib import Path
import sys
import numpy as np
from wam.config import load

folder, start, count, *kinds = sys.argv[1:]
folder = Path(folder)
start, count = int(start), int(count)
manifest = json.loads((folder/"manifest.json").read_text())
args = manifest["arguments"]
expected = {f"{i:06d}-{k}.npz" for i in range(start, start+count) for k in kinds}
if (not (folder/"summary.json").exists() or manifest["config"] != load()
    or (args["start"], args["count"], args["kinds"]) != (start, count, kinds)
    or {p.name for p in folder.glob("*.npz")} != expected):
    sys.exit(f"Incomplete or different collection. Move {folder} aside and retry.")
for filename in sorted(expected):
    with np.load(folder / filename) as sample:
        if (not {"contact", "pixel", "rgb", "fovy"} <= set(sample.files)
                or filename != f"{int(sample['seed']):06d}-{sample['kind']}.npz"
                or sample["rgb"].shape != (manifest["config"]["task"]["horizon"] + 1, 64, 64, 3)):
            sys.exit(f"Invalid demonstration {folder / filename}. Use a fresh directory.")
print("Reusing", folder)
PY
    else
        python -m wam.collect --out "$dir" --start "$start" --count "$count" --kinds "$@"
    fi
}
collect train/clean 1000 400 clean
collect train/corrections 2000 200 correction
collect train/exploration 3000 100 explore
collect validation 4000 100 clean
collect test 5000 100 clean occlusion
