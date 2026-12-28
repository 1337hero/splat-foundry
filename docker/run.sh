#!/usr/bin/env bash
# docker/run.sh <command...> : run a command in the training container, with the repo mounted at /work
set -euo pipefail
groups=(); for g in render video; do id=$(getent group $g | cut -d: -f3); [ -n "$id" ] && groups+=(--group-add "$id"); done
exec docker run --rm --user "$(id -u):$(id -g)" -e HOME=/tmp --device=/dev/kfd --device=/dev/dri "${groups[@]}" --shm-size=8g \
  -e HIP_VISIBLE_DEVICES="${GPU:-0}" -v "$(cd "$(dirname "$0")/.." && pwd)":/work "${SPLAT_IMAGE:-splat-foundry:rocm10.2}" "$@"
