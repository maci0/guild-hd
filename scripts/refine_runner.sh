#!/bin/bash
# On a Spark, in ~/guild-hd-work: wait for the ComfyUI queue to empty, adopt refine outputs a
# stopped client left in comfyui/output/3d, then refine everything in refine-in/ (32³).
set -u
cd ~/guild-hd-work
until curl -s 127.0.0.1:8188/queue | grep -q '"queue_running": \[\]'; do sleep 60; done
mkdir -p refine-out
for g in comfyui/output/3d/refine_p*_*.glb; do
  [ -e "$g" ] || continue
  id=$(basename "$g" | cut -d_ -f2)
  if [ -e "refine-in/$id.vox.png" ] && [ ! -e "refine-out/$id.done" ]; then
    cp "$g" "refine-out/$id.glb" && touch "refine-out/$id.done" && echo "adopted $id"
  fi
done
python3 scripts/refine3d.py remote --inputs refine-in --out refine-out --object-info object_info_refine.json --res 32
echo "exit=$?"
