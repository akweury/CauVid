#!/bin/bash
# (2026-12-14) Check a machine before running on it (the user has many DGX machines; a new one lacks the local caches).
#   bash scripts/preflight.sh <exp> [<exp> ...]        e.g. sumo_confg_100 sumo_confg_100_flip
# 1. the storage root is mounted;
# 2. the docker image exists with the current requirements / Dockerfile hash; built here once if not (parallel
#    jobs would otherwise all start the same build);
# 3. per experiment the atoms (the only machine-local cache: <exp>/step_dataset_output/atoms is a symlink into the
#    builder's ~/cauvid_local_cache): readable -> ok; a dangling symlink with a shared copy -> pulled here
#    (scripts/atoms_share.sh pull); a dangling symlink without one -> error (push it on the machine that has them);
#    no atoms folder yet -> "not built" (rc 2; int_chain waits for it). Truth / search caches live on the storage and
#    are rebuilt by the runs when missing.
# Exit code: 0 all ok, 1 an error, 2 some experiment not built yet.
cd "$(dirname "$0")/.." || exit 1
mkdir -p logs
source scripts/storage_env.sh
OUT_ROOT=$CAUVID_STORAGE/CauVid_output/roadpp
SHARE=$CAUVID_STORAGE/CauVid_output/atoms_share
say() { echo "[preflight $(hostname -s)] $*"; }
rc=0

[ -d "$OUT_ROOT" ] || { say "storage root missing: $OUT_ROOT (CAUVID_STORAGE=$CAUVID_STORAGE)"; exit 1; }
say "storage $CAUVID_STORAGE ok"

IMAGE_NAME=cauvid-pipeline
DEPS_HASH="$(cat requirements.txt Dockerfile | sha256sum | cut -d' ' -f1)"
HAVE="$(docker image inspect -f '{{ index .Config.Labels "cauvid.deps_hash" }}' "$IMAGE_NAME" 2>/dev/null || true)"
if [ "$HAVE" = "$DEPS_HASH" ]; then
  say "docker image $IMAGE_NAME ok"
else
  say "docker image $IMAGE_NAME $([ -z "$HAVE" ] && echo missing || echo outdated): building once"
  docker build -t "$IMAGE_NAME" --label "cauvid.deps_hash=$DEPS_HASH" -f Dockerfile . > logs/preflight_build.log 2>&1 \
    || { say "docker build FAILED (logs/preflight_build.log)"; exit 1; }
  say "docker image built"
fi

readable() { [ -f "$1/split.json" ] && [ -f "$1/unique_atoms.json" ]; }
for exp in "$@"; do
  link=$OUT_ROOT/$exp/step_dataset_output/atoms
  if readable "$link"; then
    say "$exp: atoms ok"
  elif [ -L "$link" ]; then
    if readable "$SHARE/$exp/atoms"; then
      say "$exp: atoms not on this machine ($(readlink "$link")); pulling the shared copy"
      bash scripts/atoms_share.sh pull "$exp" > "logs/preflight_pull_$exp.log" 2>&1
      readable "$link" && say "$exp: atoms pulled" || { say "$exp: pull FAILED (logs/preflight_pull_$exp.log)"; rc=1; }
    else
      say "$exp: atoms not on this machine and not shared: on the machine that built them run" \
          "'bash scripts/atoms_share.sh push $exp', then rerun"
      rc=1
    fi
  else
    say "$exp: no atoms yet (dataset not built)"
    [ $rc -eq 0 ] && rc=2
  fi
done
exit $rc
