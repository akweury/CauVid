import json 
import os
import secrets
import shutil
import socket
import subprocess
import sys
import time
from pathlib import Path

from src.exp_roadpp import ego_flow

# -------------- Settings --------------
ALLOW_MODEL_DOWNLOAD = True

# -------------- Path Settings --------------
root = Path(__file__).parents[0]
print(f"\n##### Root path: {root}\n")


exp_config_path = root/ "exp_config"
os.makedirs(exp_config_path, exist_ok=True)


# -------------- Pipeline Settings --------------


# -------------- Inputs --------------
def step_0_setup(args):
    return setup_run(machine_setup(args))


def roadpp_dataset_path(machine):
    """The roadpp dataset folder of a machine."""
    paths = {"ml-pulsar": Path('/home/sha/mnt/remote/dgx-g/storage-01/CauVid_Data/roadpp'),
             "dgx-flo": Path('/workspaces/CauVid/data/roadpp'),
             "dgx-jing": Path('/storage-01/ml-jsha/CauVid_Data/roadpp'),
             "macbook-pro": root / 'data' / 'roadpp',
             "jst": root / 'data' / 'roadpp'}
    if machine not in paths:
        raise ValueError(f"Add your own machine settings in config.py to setup device, output_dir, and dataset_path. "
                         f"Current machine: {machine}")
    return paths[machine]


def synthetic_dataset_path(machine, name):
    """A synthetic dataset (`synth/sumo/run.py`): <roadpp folder>/../synthetic/<name>, with gt/label.json and
    gt/{vid}_gt.json as roadpp."""
    return roadpp_dataset_path(machine).parent / "synthetic" / name


def sync_dir(args, name):
    """A new folder <output_dir>/sync/<date-time>_<name>/ for the results of one diagnostic run (2026-11-29, the user:
    only what is read locally goes to sync/, which `sync_results.sh` pulls; models and data stay outside; the time first,
    so the folders sort by time)."""
    import time
    base = args.output_dir / "sync" / f"{time.strftime('%Y%m%d-%H%M%S')}_{name}"
    base.parent.mkdir(parents=True, exist_ok=True)
    for k in range(1000):       # a new folder per run (2026-12-09: two runs ending in the same second wrote one folder)
        out = base if k == 0 else base.with_name(f"{base.name}_{k + 1}")
        try:
            out.mkdir()
            return out
        except FileExistsError:
            continue
    raise RuntimeError(f"sync_dir: no free folder name for {base}")


def machine_setup(args):
    """args.device, args.dataset_path and args.output_dir of args.machine and args.exp (no run folder;
    `step_0_setup` adds it). Diagnostics that only read the shared step outputs use this alone."""
    # get the dataset phyiscal path
    # ml-pulsar
    if args.machine == "ml-pulsar":
        print("\n##### Running on ml-pulsar #####\n")
        args.device = "cuda:0"
        args.dataset_path = roadpp_dataset_path(args.machine)
        args.output_dir = root / 'output'/ 'roadpp' / args.exp
    # dgx
    elif args.machine == "dgx-flo":
        args.device = "cuda:0"
        args.dataset_path = roadpp_dataset_path(args.machine)
        args.output_dir = root / 'output'/ 'roadpp' / args.exp
    elif args.machine == "dgx-jing":
        print("\n##### Running on DGX #####\n")
        args.dataset_path = roadpp_dataset_path(args.machine)
        args.output_dir = Path(f'/storage-01/ml-jsha/CauVid_output/roadpp/{args.exp}')
        args.device = f'{args.device}'
        print(f"\n##### Output directory: {args.output_dir} #####\n")
        os.makedirs(args.output_dir, exist_ok=True)
    
    # macbook pro
    elif args.machine == "macbook-pro":
        print("\n##### Running on MacBook Pro #####\n")
        args.device = "cpu"
        args.dataset_path = roadpp_dataset_path(args.machine)
        args.output_dir = root / 'output' / 'roadpp' / args.exp
        os.makedirs(args.output_dir, exist_ok=True)
        os.makedirs(args.dataset_path, exist_ok=True)

    # JST
    elif args.machine == "jst":
        print("\n##### Running on JST #####\n")
        args.device = "cuda:0"
        args.dataset_path = roadpp_dataset_path(args.machine)
        args.output_dir = root / 'output' / 'roadpp' / args.exp
        os.makedirs(root / 'output', exist_ok=True)
        os.makedirs(root / 'output' / 'roadpp', exist_ok=True)
        os.makedirs(args.output_dir, exist_ok=True)
    else:
        raise ValueError(f"Add your own machine settings in config.py to setup device, output_dir, and dataset_path. "
                         f"Current machine: {args.machine}")


    # a synthetic dataset instead of roadpp: exp_config "dataset_name" (exps synthetic_*)
    if getattr(args, "dataset_name", None):
        args.dataset_path = synthetic_dataset_path(args.machine, args.dataset_name)

    # test the dataset path
    if os.path.exists(args.dataset_path):
        print(f"\n##### Dataset path exists: {args.dataset_path} #####\n")

    return args


# -------------- Runs --------------
# Steps 01-04 and step_dataset are deterministic preprocessing, shared by every run of an
# experiment (args.output_dir/stepXX_output, computed once, then only read). Steps 05 and 06
# (and their sub-steps: layered net, causal pruning, motif net, episode alarms) write into a
# folder of their own per run, args.output_dir/runs/<run_id>/, so runs on several machines
# (or with other settings) never overwrite each other.
def _git(*cmd):
    try:
        return subprocess.run(["git", "-C", str(root), *cmd], capture_output=True, text=True,
                              timeout=20).stdout.strip() or None
    except (OSError, subprocess.SubprocessError):
        return None


def setup_run(args):
    """args.run_id (new unless --run_id names an existing run to resume) and args.run_dir.
    A new run folder is created exclusively (never shared), with run_info.json (machine,
    command, start time, git commit and whether the code had uncommitted changes) and a
    snapshot of the pipeline code (the step settings live in the code)."""
    resume = bool(getattr(args, "run_id", None))
    runs = args.output_dir / "runs"
    os.makedirs(runs, exist_ok=True)
    if resume:
        args.run_dir = runs / args.run_id
        os.makedirs(args.run_dir, exist_ok=True)
    else:
        while True:
            args.run_id = f"{time.strftime('%Y%m%d-%H%M%S')}_{args.machine}_{secrets.token_hex(3)}"
            args.run_dir = runs / args.run_id
            try:
                os.makedirs(args.run_dir)                   # exclusive: fails if another run took the name
                break
            except FileExistsError:
                continue
    info = {"run_id": args.run_id, "machine": args.machine, "host": socket.gethostname(), "exp": args.exp,
            "command": " ".join(sys.argv), "started": time.strftime("%Y-%m-%d %H:%M:%S"),
            "git_commit": _git("rev-parse", "HEAD"), "git_dirty": bool(_git("status", "--porcelain")),
            "device": str(getattr(args, "device", None)), "num_epochs": getattr(args, "num_epochs", None)}
    name = "run_info.json" if not resume else f"run_info_resume_{time.strftime('%Y%m%d-%H%M%S')}.json"
    with open(args.run_dir / name, "w") as f:
        json.dump(info, f, indent=2)
    snapshot = args.run_dir / ("code" if not resume else f"code_resume_{time.strftime('%Y%m%d-%H%M%S')}")
    shutil.copytree(root, snapshot, ignore=shutil.ignore_patterns("output", "data", "external_roadpp_repo",
                                                                  "__pycache__", "weights", "wandb", "*.pt", "*.pdf"),
                    dirs_exist_ok=True)
    print(f"\n##### Run {args.run_id}{' (resumed)' if resume else ''}: {args.run_dir} #####\n")
    return args




def get_step_01_input(args):

    data_num = args.data_num
    if args.dataset == "bdd100k":
        video_dir = args.dataset_path / "videos"
        frame_dir = args.dataset_path / "frames"
        depth_dir = args.dataset_path / "depth_maps"
        flow_dir = args.dataset_path / "flows"
        os.makedirs(frame_dir, exist_ok=True)
        os.makedirs(depth_dir, exist_ok=True)
        os.makedirs(flow_dir, exist_ok=True)
            
        all_video_paths = [os.path.join(video_dir, f) for f in os.listdir(video_dir) if f.endswith(('.mp4', '.avi', '.mov'))]
        all_frame_paths = [os.path.join(frame_dir, os.path.splitext(os.path.basename(f))[0]) for f in all_video_paths]
        all_depth_paths = [os.path.join(depth_dir, os.path.splitext(os.path.basename(f))[0]) for f in all_video_paths]
        all_video_ids = [os.path.splitext(os.path.basename(f))[0] for f in all_video_paths]
        all_flow_paths = [os.path.join(flow_dir, os.path.splitext(os.path.basename(f))[0]) for f in all_video_paths]

        if data_num != "all":
            data_num = int(data_num)
            all_video_paths = all_video_paths[:data_num]
            all_depth_paths = all_depth_paths[:data_num]
            all_frame_paths = all_frame_paths[:data_num]
            all_video_ids = all_video_ids[:data_num]
            all_flow_paths = all_flow_paths[:data_num]

            output_dir = args.output_dir / "step01_output"
            os.makedirs(output_dir, exist_ok=True)
            input_data = {
                "allow_model_download": ALLOW_MODEL_DOWNLOAD,
                "output_dir": output_dir,
                "device": args.device,
                "video_path": all_video_paths,
                "frame_path": all_frame_paths,
                "depth_path": all_depth_paths,
                "flow_path": all_flow_paths,
                "video_ids": all_video_ids,
                # bdd100k dataset
                "bdd100k_frame_rate": args.bdd100k_frame_rate,
                # yolov8 world
                "od_model_path": root / args.driving_mini_od_model,
                "classes": args.driving_mini_obj_classes,
                "frame_rate":  args.bdd100k_frame_rate,
                "primary_confidence": args.primary_confidence,
                "candidate_confidence": args.candidate_confidence,
                "nms_iou": args.nms_iou,
                "inference_size": args.inference_size,
                # sam2
                "mask_model_path": root / args.sam2_model,
                "sam_prompt_candidates": args.sam_prompt_candidates,
                # semantic segmentation
                "semseg_enabled": getattr(args, "semseg_enabled", False),
                "semseg_model_path": getattr(
                    args,
                    "semseg_model_path",
                    "nvidia/segformer-b5-finetuned-ade-640-640",
                ),
                "semseg_target_labels": getattr(
                    args,
                    "semseg_target_labels",
                    ["sky", "road", "sidewalk", "terrain", "building", "vegetation", "wall", "fence"],
                ),
                "mask_label_top_k": getattr(args, "mask_label_top_k", 3),
                # Depth Anything v3
                "depth_model": args.depth_model,
                "depth_process_resolution": args.depth_process_resolution,
                # Flow model
                "flow_consistency_threshold_px": args.flow_consistency_threshold_px,
                
            }
    elif args.dataset == "roadpp":
        video_dir = args.dataset_path / "videos"
        test_video_dir = args.dataset_path / "test_videos"
        frame_dir = args.dataset_path / "frames"
        depth_dir = args.dataset_path / "depth_maps"
        flow_dir = args.dataset_path / "flows"
        gt_json_file = args.dataset_path / "road_waymo_trainval_v1.0.json"
        os.makedirs(frame_dir, exist_ok=True)
        os.makedirs(depth_dir, exist_ok=True)
        os.makedirs(flow_dir, exist_ok=True)
        
        all_video_paths = [os.path.join(video_dir, f) for f in os.listdir(video_dir) if f.endswith(('.mp4', '.avi', '.mov'))]
        all_test_video_paths = [os.path.join(test_video_dir, f) for f in os.listdir(test_video_dir) if f.endswith(('.mp4', '.avi', '.mov'))]
        all_frame_paths = [os.path.join(frame_dir, os.path.splitext(os.path.basename(f))[0]) for f in all_video_paths]
        all_depth_paths = [os.path.join(depth_dir, os.path.splitext(os.path.basename(f))[0]) for f in all_video_paths]
        all_video_ids = [os.path.splitext(os.path.basename(f))[0] for f in all_video_paths]
        all_test_video_ids = [os.path.splitext(os.path.basename(f))[0] for f in all_test_video_paths]
        all_flow_paths = [os.path.join(flow_dir, os.path.splitext(os.path.basename(f))[0]) for f in all_video_paths]

        output_dir = args.output_dir / "step01_output"
        os.makedirs(output_dir, exist_ok=True)

        input_data = {
                        "dataset_path": args.dataset_path,
                        "use_gt":args.use_gt,
                        "gt_json_file": gt_json_file,
                        "allow_model_download": ALLOW_MODEL_DOWNLOAD,
                        "video_ids": all_video_ids,
                        "video_path": all_video_paths,
                        "frame_path": all_frame_paths,
                        "depth_path": all_depth_paths,
                        "flow_path": all_flow_paths,
                        "test_video_path": all_test_video_paths,
                        "test_video_ids": all_test_video_ids,
                        "output_dir": output_dir,
                        "frame_rate":  args.frame_rate,
                        "device": args.device,
                        "primary_confidence": args.primary_confidence,
                        "nms_iou": args.nms_iou,
                        "mask_label_top_k": getattr(args, "mask_label_top_k", 3),
                        "data_num": args.data_num,
                        # Flow model
                        "flow_consistency_threshold_px": args.flow_consistency_threshold_px,                        
        }

    else:
        raise ValueError(f"Unsupported dataset: {args.dataset}")
    
    

    return input_data


def get_step_02_input(args):
    output_dir = args.output_dir / "step02_output"
    os.makedirs(output_dir, exist_ok=True)
    input_data = {
        'use_gt': args.use_gt,
        "output_dir": output_dir,
        "device": args.device,
        "step01_output_dir": args.output_dir / "step01_output",
        "mask_iou_th": args.mask_iou_th,
        "top_k": args.tracker_top_k,
        "window_size": args.tracker_window_size,
        "frame_rate": args.frame_rate,
    }
    
    return input_data



def get_step_03_input(args):
    output_dir = args.output_dir / "step03_output"
    os.makedirs(output_dir, exist_ok=True)        
    with open(args.dataset_path/"gt"/"label.json", 'r') as f:
        dataset_labels = json.load(f)

    train_atom_file = args.output_dir / 'step_dataset_output' / "atoms" / "train_atoms_compressed.json"
    unique_atoms_file = args.output_dir / 'step_dataset_output' / "atoms" / "unique_atoms.json"
    if not unique_atoms_file.exists():
        raise FileNotFoundError(f"Unique atoms file {unique_atoms_file} does not exist.")
    if not train_atom_file.exists():
        raise FileNotFoundError(f"Train atom file {train_atom_file} does not exist.")
    
    input_data = {
        "train_atom_file": train_atom_file,
        "dataset_labels": dataset_labels,
        'learning': args.learning,
        'data_num': args.data_num,
        "use_gt": args.use_gt,
        "dataset_path": args.dataset_path,
        "output_dir": output_dir,
        "prune_args": args.prune_args,
        "device": args.device,
        "use_causal_filter": args.use_causal_filter,
        "min_support_features": args.min_support_features,
        "cd_method": args.cd_method,
        "cd_stat": args.cd_stat,
        "cd_alpha": args.cd_alpha,
        "cd_depth": args.cd_depth,
        "graph_strategy": args.graph_strategy,
        "exp": args.exp,
        "unique_atoms_file": unique_atoms_file,
    }
    return input_data


def get_step_04_input(args):
    output_dir = args.output_dir / "step04_output"
    os.makedirs(output_dir, exist_ok=True)
    input_data = {
        "output_dir": output_dir,
        "anchor_clause_file": args.output_dir / "step03_output" / "anchor_clauses.json",
        "train_atom_file": args.output_dir / "step_dataset_output" / "atoms" / "train_atoms_compressed.json",
        "dataset_labels_file": args.dataset_path / "gt" / "label.json",
        "device": args.device,
        "cd_method": args.cd_method,
        "cd_stat": args.cd_stat,
        "cd_alpha": args.cd_alpha,
        "cd_depth": args.cd_depth,
        "graph_strategy": args.graph_strategy,
        "min_support_features": args.min_support_features,
        "exp": args.exp,
    }
    return input_data


def get_step_05_input(args):
    output_dir = args.run_dir / "step05_output"                 # per run (`setup_run`)
    os.makedirs(output_dir, exist_ok=True)
    input_data = {
        "output_dir": output_dir,
        "device": args.device,
        "num_epochs": args.num_epochs,
        "mlp_hidden_size": getattr(args, "mlp_hidden_size", None),
        "mlp_dropout": getattr(args, "mlp_dropout", None),
        "causal_anchor_clause_file": args.output_dir / "step04_output" / "causal_clauses.json",
        "anchor_clause_file": args.output_dir / "step03_output" / "anchor_clauses.json",
        'dataset_label_file':  args.dataset_path/"gt"/"label.json",
        'train_atom_file': args.output_dir / "step_dataset_output" / "atoms" / "train_atoms_compressed.json",
        # The dataset's own val split: model selection and all thresholds.
        'val_atom_file': args.output_dir / "step_dataset_output" / "atoms" / "val_atoms_compressed.json",
        # Per-frame agent boxes of each split (step_dataset), for the agent roles of step 05.
        'train_box_file': args.output_dir / "step_dataset_output" / "atoms" / "train_boxes.pt",
        'val_box_file': args.output_dir / "step_dataset_output" / "atoms" / "val_boxes.pt",
        "delay_windows": args.delay_windows,
        "past_windows": getattr(args, "past_windows", [3, 5, 10]),
        "unique_atoms_file": args.output_dir / "step_dataset_output" / "atoms" / "unique_atoms.json",
        "events_file": args.output_dir / "step_dataset_output" / "train_events.pt",
        # Step 05 model settings from the command line (default True): the grid atoms, the self gate
        # and the motion atoms.
        "grid": str(getattr(args, "grid", "True")) == "True",
        "require_self": str(getattr(args, "require_self", "True")) == "True",
        "motion": str(getattr(args, "motion", "False")) == "True",
        "ego_motion": str(getattr(args, "ego_motion", "True")) == "True",
        # Ego flow atoms (`ego_flow.py`): the raw flow per video is cached once for every exp
        # (<output root>/roadpp/ego_flow_cache/<version>), decoded from the camera videos.
        "ego_flow": str(getattr(args, "ego_flow", "False")) == "True",
        # Slot ranges of the rule bodies (`TemporalRuleNet` ranges): a body holds somewhere in slots a..b.
        "slot_ranges": str(getattr(args, "slot_ranges", "False")) == "True",
        "predict": str(getattr(args, "predict", "False")) == "True",
        # Shape-phase atoms (`shape.py`): the own box's moves and width / height changes, and their order.
        "shape": str(getattr(args, "shape_phases", "False")) == "True",
        # Gestalt atoms (`gestalt.py`): proximity, similar size and common fate of the boxes around the agent.
        "gestalt": str(getattr(args, "gestalt", "False")) == "True",
        # World predicate atoms (`world_preds.py`): invented predicates from the SUMO world states (truth).
        # "nav" (2026-12-06, w3): only the ego's navigation / traffic-law background knowledge (= prim_rules bk:).
        "world_preds": ("nav" if str(getattr(args, "world_preds", "False")) == "nav"
                        else str(getattr(args, "world_preds", "False")) == "True"),
        "world_dir": args.dataset_path / "meta" / "world",
        # Box predicate atoms (`box_preds.py`): a box_invent predicates.json; empty: off.
        "box_preds": str(getattr(args, "box_preds", "") or ""),
        "box_pred_onsets": str(getattr(args, "box_pred_onsets", "False")) == "True",
        # Duration atoms (`duration.py`): how long a label has held (log-scale age bins and their unions).
        "durations": str(getattr(args, "durations", "False")) == "True",
        "duration_labels": str(getattr(args, "duration_labels", "") or ""),
        "ego_flow_cache_dir": args.output_dir.parent / "ego_flow_cache" / ego_flow.VERSION,
        "ego_flow_workers": int(getattr(args, "ego_flow_workers", 16)),
        "frame_dir": args.dataset_path / "frames",
        "video_dir": args.dataset_path / "videos",
        "frame_rate": args.frame_rate,
        # Prepared datasets (training_data / test_data), shared by the runs of this exp with the same
        # data settings instead of one copy per run (`step05.shared_data_file`).
        "data_cache_dir": args.output_dir / "data_cache",
        # Ablation settings (`ablation.py`); the defaults are the main model.
        "anchor_source": getattr(args, "anchor_source", "mined"),
        "negation": str(getattr(args, "negation", "True")) == "True",
        "literal_groups": str(getattr(args, "literal_groups", "True")) == "True",
        "clause_slots": int(getattr(args, "clause_slots", 2)),
        "videos_per_batch": getattr(args, "videos_per_batch", None),
        "mine_min_lift": getattr(args, "mine_min_lift", None),
        "mine_max_rules": getattr(args, "mine_max_rules", None),
        "mine_roots": getattr(args, "mine_roots", None),
        "mine_min_events": getattr(args, "mine_min_events", None),
        "mine_val_lift": getattr(args, "mine_val_lift", None),
        "mine_prior": getattr(args, "mine_prior", None),
        "anchor_subset_seed": int(getattr(args, "anchor_subset_seed", 0)),
        "train_fraction": float(getattr(args, "train_fraction", 1.0)),
        "train_subset_seed": int(getattr(args, "train_subset_seed", 0)),
        "toy": str(getattr(args, "toy", "") or ""),
        "toy_heads": str(getattr(args, "toy_heads", "") or ""),
        "toy_seed": int(getattr(args, "toy_seed", 0) or 0),
        "truncate_prob": float(getattr(args, "truncate_prob", 0.5)),
        "num_slots": int(getattr(args, "num_slots", 3)),
        "num_free_rules": getattr(args, "num_free_rules", None),
        "per_head_rules": str(getattr(args, "per_head_rules", "False")) == "True",
        "rule_copies": int(getattr(args, "rule_copies", 2)),
        "free_rules_per_head": int(getattr(args, "free_rules_per_head", 4)),
        "copy_input_share": float(getattr(args, "copy_input_share", 0.5)),
        "rule_lr": getattr(args, "rule_lr", None),
        "l0_lambda": getattr(args, "l0_lambda", None),
        "init_log_alpha": getattr(args, "init_log_alpha", None),
        "train_seed": int(getattr(args, "train_seed", 0) or 0),
        "roles": tuple(r for r in str(getattr(args, "roles", "ahead") or "").split(",") if r),
        "geometry": str(getattr(args, "geometry", "False")) == "True",
        "type_balance": str(getattr(args, "type_balance", "False")) == "True",
    }
    return input_data

def get_step_06_input(args):
    output_dir = args.run_dir / "step06_output"                 # per run (`setup_run`)
    os.makedirs(output_dir, exist_ok=True)
    input_data = {
        "output_dir": output_dir,
        "device": args.device,
        "test_atoms_file": args.output_dir / "step_dataset_output" / "atoms" / "test_atoms_compressed.json",
        "test_box_file": args.output_dir / "step_dataset_output" / "atoms" / "test_boxes.pt",
        "unique_atoms_file": args.output_dir / "step_dataset_output" / "atoms" / "unique_atoms.json",
        "frame_rate": args.frame_rate,
        # Camera frames of the review videos (`step06_review`): <frame_dir>/<video>/%05d.jpg, else <video_dir>/<video>.mp4.
        "frame_dir": args.dataset_path / "frames",
        "video_dir": args.dataset_path / "videos",
        # Step 06 loads the step 05 model and clauses with the step 05 settings.
        "step05_input": get_step_05_input(args),
        # Score from this frame on at least (0: the model's memory), so variants with other memories
        # are evaluated on the same frames and events (`ablation.py`).
        "eval_min_context": int(getattr(args, "eval_min_context", 0) or 0),
        "review_videos": str(getattr(args, "review_videos", "False")) == "True",
        # Boosted rule heads (`step06_boost`): the heads, and the fitted rules / scores shared by every run.
        "boost_heads": str(getattr(args, "boost_heads", "") or ""),
        "boost_dir": args.output_dir / "boost",
    }
    return input_data

def get_step_dataset_input(args):
    output_dir = args.output_dir / "step_dataset_output"
    os.makedirs(output_dir, exist_ok=True)
    input_data = {
        "output_dir": output_dir,
        "dataset_path": args.dataset_path,
        "device": args.device,
        "data_num": args.data_num,
        "delay_windows": args.delay_windows,
        # random: the old 70 / 15 / 15 split of the videos; stratified: by the onsets of every head
        # (`step_dataset.stratified_split`). Set per exp (exp_config/<exp>.json "split").
        "split": getattr(args, "split", "random"),
        # Far vehicles dropped (`step_dataset.near_tubes`): boxes below this share of the frame height
        # (0: keep all); and the video split of another exp (e.g. "full_s"). Set per exp (exps *_sn).
        "min_vehicle_height": float(getattr(args, "min_vehicle_height", 0.0) or 0.0),
        "split_from": getattr(args, "split_from", None) or None,
    }
    return input_data