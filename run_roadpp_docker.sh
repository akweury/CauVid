#!/bin/bash
# Build (if needed) and run the exp_roadpp pipeline in Docker on this machine.
#
# This targets the `args.machine == "dgx"` branch in src/exp_roadpp/config.py,
# which hardcodes the dataset_path/output_dir for the dgx docker setup. To keep
# that code path working unchanged, the dataset is bind-mounted at the exact
# same absolute path inside the container as on the dgx host.
#
# Usage:
#   ./run_roadpp_docker.sh [--gpu 0|all|none] [--rebuild] [-- <extra args for main.py>]
#   Add --tune_05 to the extra args to run step05_tune.py (step 05
#   hyperparameter sweep, needs the step 04 outputs) instead of main.py.
#   Add --timing_diag to run step05_timing_diag.py (which signals precede an
#   onset by ~2 s rather than ~10 s; needs the step_dataset outputs only).
#   Add --ablation to run the whole experiment (src/exp_roadpp/ablation.py): the
#   main model and every ablation variant, one run each, then the paper tables;
#   resumable with --suite <id>, a subset with --variants a,b, --list to list them.
#
# The image is rebuilt automatically whenever requirements.txt or the
# Dockerfile changes (tracked via a content-hash label on the image).
# Use --rebuild to force a rebuild regardless.
#
# Examples:
#   ./run_roadpp_docker.sh
#   ./run_roadpp_docker.sh --gpu 0 -- --exp medium --learning True
#   ./run_roadpp_docker.sh --gpu none -- --device cpu --machine jst
#   ./run_roadpp_docker.sh --gpu 4 -- --exp medium --tune_05
#   ./run_roadpp_docker.sh --gpu 0 -- --exp full --num_epochs 50
#   ./run_roadpp_docker.sh --gpu 6 --exp medium --ablation
#   ./run_roadpp_docker.sh --gpu 6 --exp full --ablation --suite 20261114-0900
#
# Environment variables (set before running, or export in your shell profile):
#   CAUVID_ROADPP_DATA_HOST   Host path to the ROAD-Waymo dataset on dgx
#                             (default: /storage-01/ml-jsha/CauVid_Data/roadpp,
#                             matching config.py's "dgx" dataset_path)
#   CAUVID_ROADPP_OUTPUT_HOST Host path for pipeline outputs on dgx
#                             (default: /storage-01/ml-jsha/CauVid_output,
#                             matching config.py's "dgx" output_dir)
#   CAUVID_TORCH_CACHE_HOST   Host path to cache downloaded model weights
#                             (default: /storage-02/ml-jsha/.cache/torch)
#   CAUVID_ROADPP_DEVICE      Device string passed to main.py
#                             (default: cuda:0, overridden by --gpu none -> cpu)
#   CAUVID_ROADPP_MACHINE     --machine value passed to main.py (default: dgx)
#   WANDB_API_KEY             W&B API key forwarded into the container; if unset,
#                             read from CAUVID_WANDB_KEY_FILE (default
#                             ~/.config/wandb/api_key, chmod 600, never committed)

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

IMAGE_NAME="cauvid-pipeline"
GPU_ARG="0"
FORCE_REBUILD=0
EXTRA_ARGS=()

# --- Parse arguments ---
while [[ $# -gt 0 ]]; do
    case "$1" in
        --gpu)
            GPU_ARG="$2"
            shift 2
            ;;
        --rebuild)
            FORCE_REBUILD=1
            shift
            ;;
        --)
            shift
            EXTRA_ARGS+=("$@")
            break
            ;;
        *)
            EXTRA_ARGS+=("$1")
            shift
            ;;
    esac
done

# --tune_05 (allowed before or after --) runs the step 05 hyperparameter sweep
# instead of the pipeline; it is not an argument of main.py, so strip it.
ENTRY_MODULE="src.exp_roadpp.main"
PY_ARGS=()
for arg in "${EXTRA_ARGS[@]}"; do
    if [[ "$arg" == "--tune_05" ]]; then
        ENTRY_MODULE="src.exp_roadpp.step05_tune"
    elif [[ "$arg" == "--timing_diag" ]]; then
        ENTRY_MODULE="src.exp_roadpp.step05_timing_diag"
    elif [[ "$arg" == "--seq" ]]; then
        ENTRY_MODULE="src.exp_roadpp.step_seq"
    elif [[ "$arg" == "--flow_diag" ]]; then
        ENTRY_MODULE="src.exp_roadpp.ego_flow_diag"
    elif [[ "$arg" == "--duration_check" ]]; then
        ENTRY_MODULE="src.exp_roadpp.duration_check"
    elif [[ "$arg" == "--box_stats" ]]; then
        ENTRY_MODULE="src.exp_roadpp.box_stats"
    elif [[ "$arg" == "--transfer" ]]; then
        ENTRY_MODULE="src.exp_roadpp.transfer"
    elif [[ "$arg" == "--label_stats" ]]; then
        ENTRY_MODULE="src.exp_roadpp.label_stats"
    elif [[ "$arg" == "--sumo_gen" ]]; then
        ENTRY_MODULE="src.exp_roadpp.synth.sumo.run"
    elif [[ "$arg" == "--sumo_check" ]]; then
        ENTRY_MODULE="src.exp_roadpp.synth.sumo.check_rules"
    elif [[ "$arg" == "--sumo_render" ]]; then
        ENTRY_MODULE="src.exp_roadpp.synth.sumo.render"
    elif [[ "$arg" == "--cf_variants" ]]; then
        ENTRY_MODULE="src.exp_roadpp.synth.sumo.cf_variants"
    elif [[ "$arg" == "--lead_contrast" ]]; then
        ENTRY_MODULE="src.exp_roadpp.lead_contrast"
    elif [[ "$arg" == "--late_diag" ]]; then
        ENTRY_MODULE="src.exp_roadpp.late_diag"
    elif [[ "$arg" == "--sumo_photo" ]]; then
        ENTRY_MODULE="src.exp_roadpp.synth.sumo.photo"
    elif [[ "$arg" == "--predict_check" ]]; then
        ENTRY_MODULE="src.exp_roadpp.predict_check"
    elif [[ "$arg" == "--rule_events" ]]; then
        ENTRY_MODULE="src.exp_roadpp.rule_events"
    elif [[ "$arg" == "--oracle_turns" ]]; then
        ENTRY_MODULE="src.exp_roadpp.oracle_turns"
    elif [[ "$arg" == "--oracle_junction" ]]; then
        ENTRY_MODULE="src.exp_roadpp.oracle_junction"
    elif [[ "$arg" == "--residual_clips" ]]; then
        ENTRY_MODULE="src.exp_roadpp.residual_clips"
    elif [[ "$arg" == "--brake_factors" ]]; then
        ENTRY_MODULE="src.exp_roadpp.brake_factors"
    elif [[ "$arg" == "--mine_sweep" ]]; then
        ENTRY_MODULE="src.exp_roadpp.mine_sweep"
    elif [[ "$arg" == "--rule_lab" ]]; then
        ENTRY_MODULE="src.exp_roadpp.rule_lab"
    elif [[ "$arg" == "--lane_clips" ]]; then
        ENTRY_MODULE="src.exp_roadpp.lane_clips"
    elif [[ "$arg" == "--box_angles" ]]; then
        ENTRY_MODULE="src.exp_roadpp.box_angles"
    elif [[ "$arg" == "--gestalt_viz" ]]; then
        ENTRY_MODULE="src.exp_roadpp.gestalt_viz"
    elif [[ "$arg" == "--gestalt_fail_clips" ]]; then
        ENTRY_MODULE="src.exp_roadpp.gestalt_fail_clips"
    elif [[ "$arg" == "--compare_clips" ]]; then
        ENTRY_MODULE="src.exp_roadpp.compare_clips"
    elif [[ "$arg" == "--rule_paper" ]]; then
        ENTRY_MODULE="src.exp_roadpp.rule_paper"
    elif [[ "$arg" == "--former_probe" ]]; then
        ENTRY_MODULE="src.exp_roadpp.former_probe"
    elif [[ "$arg" == "--failure_clips" ]]; then
        ENTRY_MODULE="src.exp_roadpp.failure_clips"
    elif [[ "$arg" == "--alarm_eval" ]]; then
        ENTRY_MODULE="src.exp_roadpp.alarm_eval"
    elif [[ "$arg" == "--sparse_rules" ]]; then
        ENTRY_MODULE="src.exp_roadpp.sparse_rules"
    elif [[ "$arg" == "--generalize" ]]; then
        ENTRY_MODULE="src.exp_roadpp.generalize"
    elif [[ "$arg" == "--box_invent" ]]; then
        ENTRY_MODULE="src.exp_roadpp.box_invent"
    elif [[ "$arg" == "--brake_random" ]]; then
        ENTRY_MODULE="src.exp_roadpp.brake_random"
    elif [[ "$arg" == "--approach_profile" ]]; then
        ENTRY_MODULE="src.exp_roadpp.approach_profile"
    elif [[ "$arg" == "--prim_rules" ]]; then
        ENTRY_MODULE="src.exp_roadpp.prim_rules"
    elif [[ "$arg" == "--concept_lag" ]]; then
        ENTRY_MODULE="src.exp_roadpp.concept_lag"
    elif [[ "$arg" == "--concept_loop" ]]; then
        ENTRY_MODULE="src.exp_roadpp.concept_loop"
    elif [[ "$arg" == "--fail_viz" ]]; then
        ENTRY_MODULE="src.exp_roadpp.fail_viz"
    elif [[ "$arg" == "--agent_concepts" ]]; then
        ENTRY_MODULE="src.exp_roadpp.agent_concepts"
    elif [[ "$arg" == "--brake_causes" ]]; then
        ENTRY_MODULE="src.exp_roadpp.brake_causes"
    elif [[ "$arg" == "--why_eval" ]]; then
        ENTRY_MODULE="src.exp_roadpp.why_eval"
    elif [[ "$arg" == "--counterfactual" ]]; then
        ENTRY_MODULE="src.exp_roadpp.counterfactual"
    elif [[ "$arg" == "--cascade" ]]; then
        ENTRY_MODULE="src.exp_roadpp.cascade"
    elif [[ "$arg" == "--pred_invent" ]]; then
        ENTRY_MODULE="src.exp_roadpp.pred_invent"
    elif [[ "$arg" == "--former_errors" ]]; then
        ENTRY_MODULE="src.exp_roadpp.former_errors"
    elif [[ "$arg" == "--former_clips" ]]; then
        ENTRY_MODULE="src.exp_roadpp.former_clips"
    elif [[ "$arg" == "--event_whatif" ]]; then
        ENTRY_MODULE="src.exp_roadpp.event_whatif"
    elif [[ "$arg" == "--event_rules" ]]; then
        ENTRY_MODULE="src.exp_roadpp.event_rules"
    elif [[ "$arg" == "--rule_direct" ]]; then
        ENTRY_MODULE="src.exp_roadpp.rule_direct"
    elif [[ "$arg" == "--pair_table" ]]; then
        ENTRY_MODULE="src.exp_roadpp.pair_table"
    elif [[ "$arg" == "--hand_rules" ]]; then
        ENTRY_MODULE="src.exp_roadpp.hand_rules"
    elif [[ "$arg" == "--jun_search" ]]; then
        ENTRY_MODULE="src.exp_roadpp.jun_search"
    elif [[ "$arg" == "--jun_first_rules" ]]; then
        ENTRY_MODULE="src.exp_roadpp.jun_first_rules"
    elif [[ "$arg" == "--jun_keyframes" ]]; then
        ENTRY_MODULE="src.exp_roadpp.jun_keyframes"
    elif [[ "$arg" == "--jun_visible" ]]; then
        ENTRY_MODULE="src.exp_roadpp.jun_visible"
    elif [[ "$arg" == "--dir_model" ]]; then
        ENTRY_MODULE="src.exp_roadpp.dir_model"
    elif [[ "$arg" == "--arm_check" ]]; then
        ENTRY_MODULE="src.exp_roadpp.arm_check"
    elif [[ "$arg" == "--arm_label" ]]; then
        ENTRY_MODULE="src.exp_roadpp.arm_label"
    elif [[ "$arg" == "--pred_check" ]]; then
        ENTRY_MODULE="src.exp_roadpp.pred_check"
    elif [[ "$arg" == "--onset_audit" ]]; then
        ENTRY_MODULE="src.exp_roadpp.onset_audit"
    elif [[ "$arg" == "--geo3d" ]]; then
        ENTRY_MODULE="src.exp_roadpp.geo3d"
    elif [[ "$arg" == "--arm_former" ]]; then
        ENTRY_MODULE="src.exp_roadpp.arm_former"
    elif [[ "$arg" == "--head_clips" ]]; then
        ENTRY_MODULE="src.exp_roadpp.head_clips"
    elif [[ "$arg" == "--turn_fail_clips" ]]; then
        ENTRY_MODULE="src.exp_roadpp.turn_fail_clips"
    elif [[ "$arg" == "--turn_probe" ]]; then
        ENTRY_MODULE="src.exp_roadpp.turn_probe"
    elif [[ "$arg" == "--atom_probe" ]]; then
        ENTRY_MODULE="src.exp_roadpp.atom_probe"
    elif [[ "$arg" == "--rule_tree" ]]; then
        ENTRY_MODULE="src.exp_roadpp.rule_tree"
    elif [[ "$arg" == "--onset_cue_diag" ]]; then
        ENTRY_MODULE="src.exp_roadpp.onset_cue_diag"
    elif [[ "$arg" == "--anchor_support" ]]; then
        ENTRY_MODULE="src.exp_roadpp.anchor_support"
    elif [[ "$arg" == "--ablation" ]]; then
        ENTRY_MODULE="src.exp_roadpp.ablation"
    else
        PY_ARGS+=("$arg")
    fi
done
EXTRA_ARGS=("${PY_ARGS[@]}")

# (2026-12-12) the storage root: /storage-01/ml-jsha, or /storage-02/ml-jsha when 01 hangs / CAUVID_STORAGE says so
# (scripts/storage_env.sh); mounted at the /storage-01 paths inside the container, so the code does not change
source "$SCRIPT_DIR/scripts/storage_env.sh"
if [[ "$CAUVID_STORAGE" != "$CAUVID_STORAGE_PRIMARY" ]]; then
    # (2026-12-12) host paths from the shell's environment (e.g. set_cauvid_data_root.sh in .bashrc) that still point
    # at the primary storage would block on it (mkdir -p hung in state D): moved to the chosen root; the torch cache to
    # its usual place on /storage-02
    for _v in CAUVID_ROADPP_DATA_HOST CAUVID_ROADPP_OUTPUT_HOST CAUVID_SYNTH_DATA_HOST CAUVID_TORCH_CACHE_HOST; do
        if [[ "${!_v:-}" == "$CAUVID_STORAGE_PRIMARY"* ]]; then
            if [[ "$_v" == CAUVID_TORCH_CACHE_HOST ]]; then _new=/storage-02/ml-jsha/.cache/torch
            else _new="$CAUVID_STORAGE${!_v#$CAUVID_STORAGE_PRIMARY}"; fi
            echo "[run_roadpp_docker] $_v=${!_v} is on $CAUVID_STORAGE_PRIMARY: using $_new"
            export "$_v=$_new"
        fi
    done
fi
ROADPP_DATA_HOST="${CAUVID_ROADPP_DATA_HOST:-$CAUVID_STORAGE/CauVid_Data/roadpp}"
ROADPP_OUTPUT_HOST="${CAUVID_ROADPP_OUTPUT_HOST:-$CAUVID_STORAGE/CauVid_output}"
# synthetic datasets (exps with "dataset_name", src/exp_roadpp/synth): next to roadpp, as config.py expects
SYNTH_DATA_HOST="${CAUVID_SYNTH_DATA_HOST:-$(dirname "$ROADPP_DATA_HOST")/synthetic}"
TORCH_CACHE_HOST="${CAUVID_TORCH_CACHE_HOST:-/storage-02/ml-jsha/.cache/torch}"
MACHINE="${CAUVID_ROADPP_MACHINE:-dgx-jing}"

# Local-disk copies of the large prepared-data files (step05.load_data, 2026-11-26: /storage-01 is NFS, the 9.6 GB
# training data of sumo_maps_v8 took minutes per process); empty CAUVID_LOCAL_CACHE="" turns it off.
LOCAL_CACHE_HOST="${CAUVID_LOCAL_CACHE-$HOME/cauvid_local_cache}"
LOCAL_CACHE_ARGS=()
if [[ -n "$LOCAL_CACHE_HOST" ]]; then
    mkdir -p "$LOCAL_CACHE_HOST"
    LOCAL_CACHE_ARGS=(-v "$LOCAL_CACHE_HOST:$LOCAL_CACHE_HOST" -e "CAUVID_LOCAL_CACHE=$LOCAL_CACHE_HOST")
fi
mkdir -p "$TORCH_CACHE_HOST" "$ROADPP_OUTPUT_HOST" "$SYNTH_DATA_HOST"

# W&B key: the container is removed after each run (--rm, HOME=/tmp), so a key
# typed at the login prompt is lost; forward it from the host instead.
WANDB_KEY_FILE="${CAUVID_WANDB_KEY_FILE:-$HOME/.config/wandb/api_key}"
if [[ -z "${WANDB_API_KEY:-}" && -f "$WANDB_KEY_FILE" ]]; then
    WANDB_API_KEY="$(tr -d '[:space:]' < "$WANDB_KEY_FILE")"
fi
export WANDB_API_KEY="${WANDB_API_KEY:-}"

if [[ "$GPU_ARG" == "none" ]]; then
    GPU_DOCKER_ARGS=()
    DEVICE="${CAUVID_ROADPP_DEVICE:-cpu}"
elif [[ "$GPU_ARG" == "all" ]]; then
    GPU_DOCKER_ARGS=(--gpus all)
    DEVICE="${CAUVID_ROADPP_DEVICE:-cuda:0}"
else
    # Pin to a specific physical GPU index. Docker then exposes only that
    # GPU inside the container, where it always shows up as cuda:0 (NOT
    # cuda:$GPU_ARG) -- so the --device passed to main.py must be cuda:0.
    GPU_DOCKER_ARGS=(--gpus "device=$GPU_ARG")
    DEVICE="${CAUVID_ROADPP_DEVICE:-cuda:0}"
fi

echo "[run_roadpp_docker] Image:           $IMAGE_NAME"
echo "[run_roadpp_docker] Storage root:    $CAUVID_STORAGE (in the container: $CAUVID_STORAGE_CT)"
echo "[run_roadpp_docker] Dataset path:    $ROADPP_DATA_HOST"
echo "[run_roadpp_docker] Output host path:$ROADPP_OUTPUT_HOST"
echo "[run_roadpp_docker] Torch cache:     $TORCH_CACHE_HOST"
echo "[run_roadpp_docker] Machine:         $MACHINE"
echo "[run_roadpp_docker] GPU:             $GPU_ARG"
echo "[run_roadpp_docker] Device arg:      $DEVICE"
echo "[run_roadpp_docker] Entry module:    $ENTRY_MODULE"
echo "[run_roadpp_docker] Extra args:      ${EXTRA_ARGS[*]:-<none>}"
echo "[run_roadpp_docker] W&B key:         $([[ -n "$WANDB_API_KEY" ]] && echo set || echo "not set (login prompt)")"

# --- Build image if missing or if its dependencies changed ---
# Hash requirements.txt + Dockerfile and store it as an image label; rebuild
# when the hash differs so newly added packages get installed. Docker's layer
# cache keeps the apt layer, so only the pip install and later layers rerun.
DEPS_HASH="$(cat requirements.txt Dockerfile | sha256sum | cut -d' ' -f1)"
IMAGE_DEPS_HASH="$(docker image inspect -f '{{ index .Config.Labels "cauvid.deps_hash" }}' "$IMAGE_NAME" 2>/dev/null || true)"

if [[ "$FORCE_REBUILD" == "1" ]]; then
    echo "[run_roadpp_docker] --rebuild given, rebuilding image..."
    NEED_BUILD=1
elif [[ -z "$IMAGE_DEPS_HASH" ]]; then
    echo "[run_roadpp_docker] Image '$IMAGE_NAME' not found (or unlabeled), building..."
    NEED_BUILD=1
elif [[ "$IMAGE_DEPS_HASH" != "$DEPS_HASH" ]]; then
    echo "[run_roadpp_docker] requirements.txt/Dockerfile changed, rebuilding image..."
    NEED_BUILD=1
else
    NEED_BUILD=0
fi

if [[ "$NEED_BUILD" == "1" ]]; then
    docker build -t "$IMAGE_NAME" --label "cauvid.deps_hash=$DEPS_HASH" -f Dockerfile .
fi

# --- Run the pipeline ---
# -it only with a terminal (2026-12-01: in the background, e.g. screen with the output redirected to a log,
# docker failed with "the input device is not a TTY")
if [[ -t 0 && -t 1 ]]; then TTY_ARGS=(-it); else TTY_ARGS=(); fi

# The dataset and output dirs are mounted at the *same* absolute paths as on
# the dgx host so config.py's hardcoded "dgx" dataset_path/output_dir resolve
# correctly inside the container without any code changes.
# --init (2026-12-14): tini as PID 1 forwards signals and reaps the worker processes; without it a killed run left
# zombie containers that `docker stop` cannot remove (felis, V1 fban)
docker run --rm --init "${TTY_ARGS[@]}" \
    "${GPU_DOCKER_ARGS[@]}" \
    -v "$SCRIPT_DIR/src:/app/src" \
    -v "$SCRIPT_DIR/configs:/app/configs" \
    -v "$ROADPP_DATA_HOST:$(ct_path "$ROADPP_DATA_HOST")" \
    -v "$SYNTH_DATA_HOST:$(ct_path "$SYNTH_DATA_HOST")" \
    -v "$ROADPP_OUTPUT_HOST:$(ct_path "$ROADPP_OUTPUT_HOST")" \
    -v "$TORCH_CACHE_HOST:/.cache/torch" \
    "${LOCAL_CACHE_ARGS[@]}" \
    -e PYTHONPATH=/app \
    -e MPLBACKEND=Agg \
    -e TORCH_HOME=/.cache/torch \
    -e WANDB_API_KEY \
    "$IMAGE_NAME" \
    python -m "$ENTRY_MODULE" --device "$DEVICE" --machine "$MACHINE" "${EXTRA_ARGS[@]}"

# --- Report where the outputs were written ---
EXP_NAME="debug"
for ((i = 0; i < ${#EXTRA_ARGS[@]}; i++)); do
    if [[ "${EXTRA_ARGS[$i]}" == "--exp" ]]; then
        EXP_NAME="${EXTRA_ARGS[$((i + 1))]}"
        break
    fi
done
echo "[run_roadpp_docker] Output folder:   $ROADPP_OUTPUT_HOST/roadpp/$EXP_NAME"
