#!/usr/bin/env bash
# Launch workers gh-NN with the Sortie blender profile. Usage: launch.sh NN...
# Each worker owns 24 of the final picture's 1200 tiles. Run from a clean, pushed clone (see CLONE).
set -uo pipefail
root=$(cd "$(dirname "$0")/../.." && pwd)
clone=${CLONE:-$HOME/.cache/guild-hd-farm}
work=$root/.scratch/photoreal
export root work
one() {
  n=$((10#$1))
  sortie run --backend=grok --rendezvous=boot --keep -d --name="gh-$1" \
    --label=project=guild-hd --label=role=render \
    --setup="$root/scripts/photoreal/worker_setup.sh" --upload="$work/farm/stub.blend:/tmp/stub.blend" \
    blender /srv/farm/final.blend /srv/farm/final $(((n - 1) * 24 + 1)) $((n * 24)) \
    >"$work/logs/launch-$1.log" 2>&1 </dev/null
  echo "gh-$1 exit $?"
}
export -f one
cd "$clone" || exit 1
printf '%s\n' "$@" | xargs -P 12 -I{} bash -c 'one {}'
