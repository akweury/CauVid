#!/usr/bin/env bash
# (2027-01-01) highway-env for the closed-loop highway presets (*_hw): not in the cauvid-pipeline image. Installed once
# (no deps: the image's numpy / matplotlib / pandas stay) into $ROOT/CauVid_pylib/hw, which the closed-loop scripts put
# on PYTHONPATH. Sourced by scripts/closed_loop_*.sh; sets HWENV (docker -e flag).
HWLIB=$ROOT/CauVid_pylib/hw
if [ ! -d "$HWLIB/highway_env" ]; then
  echo "[hw] installing highway-env into $HWLIB"
  mkdir -p "$HWLIB"
  docker run --rm -v "$ROOT":"$ROOT" cauvid-pipeline pip install -q --no-deps --target "$HWLIB" \
    highway-env==1.12.2 gymnasium==1.0.0 farama-notifications cloudpickle pygame-ce || echo "[hw] install FAILED"
fi
HWENV="-e PYTHONPATH=$HWLIB"
