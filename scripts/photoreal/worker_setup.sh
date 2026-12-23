#!/usr/bin/env bash
# Install the pinned Blender build on a fresh worker before the Sortie blender profile starts.
set -euo pipefail
version=5.3.1
sum=32949925325bb85ee4273ea4c05841aa7abad81c5549c1543409f6824bc182fe
name=blender-$version-linux-x64
sudo=$([[ $(id -u) == 0 ]] || echo sudo)
if ! command -v blender >/dev/null; then
  archive=$(mktemp)
  curl -fsSL --retry 5 -o "$archive" "https://download.blender.org/release/Blender${version%.*}/$name.tar.xz"
  echo "$sum  $archive" | sha256sum -c -
  $sudo mkdir -p /opt
  $sudo tar -xJf "$archive" -C /opt
  rm -- "$archive"
  $sudo ln -s "/opt/$name/blender" /usr/local/bin/blender
fi
export DEBIAN_FRONTEND=noninteractive
$sudo apt-get update -qq
$sudo apt-get install -y -qq --no-install-recommends \
  libx11-6 libxi6 libxxf86vm1 libxfixes3 libxrender1 libxkbcommon0 libsm6 libice6 libgl1 libegl1 rsync >/dev/null
$sudo mkdir -p /srv/farm
$sudo chown "$(id -u):$(id -g)" /srv/farm
blender --background --version
# The profile's scene path. The launch renders this stub; farm.py replaces it and restarts the profile.
mv -- /tmp/stub.blend /srv/farm/final.blend
