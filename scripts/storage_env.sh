#!/bin/bash
# Storage root of the host-side scripts (2026-12-12: /storage-01 hung on both DGX machines; every result is now kept on
# /storage-01 and /storage-02 - scripts/storage_mirror.sh copies one to the other). Source it:
#   source "$(dirname "$0")/storage_env.sh"        (scripts/)       source scripts/storage_env.sh   (repo root)
# CAUVID_STORAGE: the root with CauVid_Data/ and CauVid_output/ (default /storage-01/ml-jsha). Unset, and /storage-01
# does not answer within 10 s: /storage-02/ml-jsha (a warning on stderr; CAUVID_STORAGE_NO_FAILOVER=1 turns it off).
# Inside the containers the paths stay /storage-01/ml-jsha/... (run_roadpp_docker.sh mounts the chosen root there), so
# the Python code and its printed paths do not change; host_path maps such a printed path to the host.
CAUVID_STORAGE_PRIMARY=/storage-01/ml-jsha
CAUVID_STORAGE_SECONDARY=/storage-02/ml-jsha
CAUVID_STORAGE_CT=/storage-01/ml-jsha             # the root as the containers see it

storage_alive() {   # storage_alive <dir>: answers within 10 s (a hung NFS mount blocks ls forever)
  timeout 10 ls "$1" > /dev/null 2>&1
}

if [ -z "${CAUVID_STORAGE:-}" ]; then
  CAUVID_STORAGE=$CAUVID_STORAGE_PRIMARY
  if [ -z "${CAUVID_STORAGE_NO_FAILOVER:-}" ] && ! storage_alive "$CAUVID_STORAGE_PRIMARY"; then
    if storage_alive "$CAUVID_STORAGE_SECONDARY"; then
      echo "[storage] $CAUVID_STORAGE_PRIMARY does not answer: using $CAUVID_STORAGE_SECONDARY (mirror back later:" \
           "bash scripts/storage_mirror.sh once --from $CAUVID_STORAGE_SECONDARY --to $CAUVID_STORAGE_PRIMARY)" >&2
      CAUVID_STORAGE=$CAUVID_STORAGE_SECONDARY
    else
      echo "[storage] neither $CAUVID_STORAGE_PRIMARY nor $CAUVID_STORAGE_SECONDARY answers" >&2
    fi
  fi
fi
export CAUVID_STORAGE

host_path() {       # host_path <path as a container prints it>: the same file on the host's chosen root
  local p=$1
  echo "${p/#$CAUVID_STORAGE_CT/$CAUVID_STORAGE}"
}

ct_path() {         # ct_path <host path>: where the containers see it (paths outside the root stay as they are)
  local p=$1
  echo "${p/#$CAUVID_STORAGE/$CAUVID_STORAGE_CT}"
}
