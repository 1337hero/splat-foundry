#!/usr/bin/env bash
# docker/build.sh : build the splat training container for AMD cards (gsplat pinned to the version used here)
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd); rev=e2f33197d14e7835b85ae98d0feb028da3607b8f; src=${GSPLAT_SRC:-$here/gsplat}
[ -d "$src" ] || git clone --recursive https://github.com/Painter3000/amd-gsplat-rocm72-gfx1201.git "$src"
git -C "$src" checkout --quiet $rev && git -C "$src" submodule update --init --recursive
docker build --build-context uvbin="$(dirname "$(command -v uv)")" --build-arg GSPLAT_REV=${rev:0:7} -f "$here/Dockerfile" -t splat-foundry:rocm10.2 "$src"
