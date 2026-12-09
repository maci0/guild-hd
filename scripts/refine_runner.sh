#!/bin/bash
# On a Spark, in ~/guild-hd-work: wait for the ComfyUI queue to empty, adopt refine outputs a
# stopped client of this input dir left in comfyui/output/3d, then refine everything in IN (32³).
# Usage: scripts/refine_runner.sh [IN [OUT]]   (default refine-in refine-out)
set -u
in=${1:-refine-in}
out=${2:-refine-out}
cd ~/guild-hd-work
until curl -s 127.0.0.1:8188/queue | grep -q '"queue_running": \[\]'; do sleep 60; done
mkdir -p "$out"
for g in comfyui/output/3d/refine_"$in"_p*_*.glb; do
  [ -e "$g" ] || continue
  rest=$(basename "$g")
  rest=${rest#refine_"$in"_}
  id=${rest%%_*}
  if [ -e "$in/$id.vox.png" ] && [ ! -e "$out/$id.done" ]; then
    cp "$g" "$out/$id.glb" && touch "$out/$id.done" && echo "adopted $id"
  fi
done
python3 scripts/refine3d.py remote --inputs "$in" --out "$out" --object-info object_info_refine.json --res 32
echo "exit=$?"
