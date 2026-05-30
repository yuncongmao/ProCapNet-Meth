"""Launch MethylBPNet training jobs on SLURM.

Edit the constants below, then run:

    python launch/launch_methylation.py --dry-run --skip-data-check
    python launch/launch_methylation.py

The launcher writes one YAML config per run, then submits train_methylation.py
with that config. The methylation branch already owns W&B logging and metric
computation, so this file only handles config generation and Slurm submission.
"""

from __future__ import annotations

import argparse
import shlex
import sys
from datetime import datetime
from itertools import product
from pathlib import Path

import yaml


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
TRAIN_DIR = REPO_ROOT / "src/2_train_models"
if str(TRAIN_DIR) not in sys.path:
    sys.path.insert(0, str(TRAIN_DIR))

from slurm_launch import launch_job
from methylation_user_paths import apply_user_paths, get_user_paths


# Base methylation config from the upstream methylation branch.
BASE_CONFIG = REPO_ROOT / "src/2_train_models/config/methylation_paths.yaml"


# User-specific paths live in src/2_train_models/methylation_user_paths.py.
USER_PATHS = get_user_paths() or {}
CONFIG_OUT_DIR = Path(
    USER_PATHS.get("configs_dir", REPO_ROOT / "configs/methylation_runs")
)


# Hparams written into each generated YAML config.
N_FILTERS = 512
N_LAYERS = 8
BATCH_SIZE = 32
MAX_EPOCHS = 1
EARLY_STOP_EPOCHS = 10
SEED = 42
MAX_STEPS_PER_EPOCH = None
TRAIN_MAX_JITTER = 0
TRAIN_REVERSE_COMPLEMENT = False
VALID_MAX_JITTER = 0
TRAIN_LOG_EVERY_STEPS = 1000
VALID_LOG_EVERY_STEPS = 1000
TARGET_METRIC_SAMPLE_SIZE = 200000
CHECKPOINT_EVERY_STEPS = 1000
NUM_WORKERS = 2
PREFETCH_FACTOR = 2
DOWNSTREAM_EVAL_MAX_ANCHORS = 20000
DOWNSTREAM_EVAL_BATCH_SIZE = 128
DOWNSTREAM_EVAL_NUM_WORKERS = 2
DOWNSTREAM_EVAL_EVERY_EPOCHS = 1
DOWNSTREAM_EVAL_PROGRESS_EVERY = 20
TRAIN_METHYLATION_BALANCE = True
TRAIN_LOW_METHYLATION_THRESHOLD = 0.9
TRAIN_LOW_METHYLATION_WEIGHT = 10.0
TRAIN_VERY_LOW_METHYLATION_THRESHOLD = 0.5
TRAIN_VERY_LOW_METHYLATION_WEIGHT = 25.0


# Product sweep. This creates len(SWEEP_LEARNING_RATES) jobs by default.
SWEEP_LEARNING_RATES = [0.00003, 0.0001, 0.0003]


# W&B settings. Leave WANDB_ENTITY as None to use the config/env default.
WANDB_PROJECT = "methylbpnet"
WANDB_ENTITY = None
WANDB_GROUP = "methylbpnet-lr-sweep"


# Training options.
REQUIRE_SMOKE_PASS = False
RESUME_FROM = None  # Set to "auto" to resume each run from its last.pt/model.pt.
MAX_TRAIN_ANCHORS = None
MAX_VALID_ANCHORS = 200000


# Slurm settings.
QUEUE = "sphinx"
GPUS = 2
CPUS = 8
MEM_GB = 64
TIME_LIMIT = "72:00:00"
DRY_RUN = False


# Fail before submitting if config inputs are missing.
CHECK_INPUTS = True


def _format_lr(lr: float) -> str:
    return f"{lr:.0e}".replace("e-0", "e-").replace("e+0", "e+")


def _load_base_config() -> dict:
    with open(BASE_CONFIG) as handle:
        return yaml.safe_load(handle)


def _resolve_data_path(cfg: dict, key: str) -> Path:
    path = Path(cfg[key])
    if path.is_absolute():
        return path
    return Path(cfg["data_root"]) / path


def _run_name(learning_rate: float) -> str:
    name = (
        f"methylbpnet-lr{_format_lr(learning_rate)}"
        f"-nf{N_FILTERS}-nl{N_LAYERS}-bs{BATCH_SIZE}"
    )
    if GPUS > 1:
        name += f"-gpus{GPUS}"
    if TRAIN_METHYLATION_BALANCE:
        name += "-mbal"
    if MAX_STEPS_PER_EPOCH is not None:
        name += f"-steps{MAX_STEPS_PER_EPOCH}"
    return name


def _job_name(learning_rate: float) -> str:
    name = f"meth-lr{_format_lr(learning_rate)}"
    if GPUS > 1:
        name += f"-g{GPUS}"
    if TRAIN_METHYLATION_BALANCE:
        name += "-mbal"
    if MAX_STEPS_PER_EPOCH is not None:
        name += f"-s{MAX_STEPS_PER_EPOCH}"
    return name


def _generated_config(learning_rate: float, run_name: str) -> dict:
    cfg = _load_base_config()
    cfg = apply_user_paths(cfg, run_name=run_name)

    cfg["n_filters"] = N_FILTERS
    cfg["n_layers"] = N_LAYERS
    cfg["batch_size"] = BATCH_SIZE
    cfg["max_epochs"] = MAX_EPOCHS
    cfg["early_stop_epochs"] = EARLY_STOP_EPOCHS
    cfg["learning_rate"] = learning_rate
    cfg["seed"] = SEED
    cfg["train_max_jitter"] = TRAIN_MAX_JITTER
    cfg["train_reverse_complement"] = TRAIN_REVERSE_COMPLEMENT
    cfg["valid_max_jitter"] = VALID_MAX_JITTER
    cfg["train_log_every_steps"] = TRAIN_LOG_EVERY_STEPS
    cfg["valid_log_every_steps"] = VALID_LOG_EVERY_STEPS
    cfg["target_metric_sample_size"] = TARGET_METRIC_SAMPLE_SIZE
    cfg["checkpoint_every_steps"] = CHECKPOINT_EVERY_STEPS
    cfg["num_workers"] = NUM_WORKERS
    cfg["prefetch_factor"] = PREFETCH_FACTOR
    cfg["downstream_eval_chrom"] = "chr8"
    cfg["downstream_eval_max_anchors"] = DOWNSTREAM_EVAL_MAX_ANCHORS
    cfg["downstream_eval_batch_size"] = DOWNSTREAM_EVAL_BATCH_SIZE
    cfg["downstream_eval_num_workers"] = DOWNSTREAM_EVAL_NUM_WORKERS
    cfg["downstream_eval_every_epochs"] = DOWNSTREAM_EVAL_EVERY_EPOCHS
    cfg["downstream_eval_sample_seed"] = SEED
    cfg["downstream_eval_progress_every"] = DOWNSTREAM_EVAL_PROGRESS_EVERY
    cfg["train_methylation_balance"] = TRAIN_METHYLATION_BALANCE
    cfg["train_low_methylation_threshold"] = TRAIN_LOW_METHYLATION_THRESHOLD
    cfg["train_low_methylation_weight"] = TRAIN_LOW_METHYLATION_WEIGHT
    cfg["train_very_low_methylation_threshold"] = TRAIN_VERY_LOW_METHYLATION_THRESHOLD
    cfg["train_very_low_methylation_weight"] = TRAIN_VERY_LOW_METHYLATION_WEIGHT
    if MAX_VALID_ANCHORS is None:
        cfg.pop("max_valid_anchors", None)
    else:
        cfg["max_valid_anchors"] = MAX_VALID_ANCHORS

    if MAX_STEPS_PER_EPOCH is None:
        cfg.pop("max_steps_per_epoch", None)
    else:
        cfg["max_steps_per_epoch"] = MAX_STEPS_PER_EPOCH

    wb_cfg = cfg.setdefault("wandb", {})
    wb_cfg["use_wandb"] = True
    wb_cfg["project"] = WANDB_PROJECT
    wb_cfg["group"] = WANDB_GROUP
    wb_cfg["run_name"] = run_name
    if WANDB_ENTITY is not None:
        wb_cfg["entity"] = WANDB_ENTITY
    else:
        wb_cfg.pop("entity", None)

    return cfg


def _write_config(cfg: dict, run_name: str, launch_stamp: str) -> Path:
    CONFIG_OUT_DIR.mkdir(parents=True, exist_ok=True)
    path = CONFIG_OUT_DIR / f"{launch_stamp}_{run_name}.yaml"
    with open(path, "w") as handle:
        yaml.safe_dump(cfg, handle, sort_keys=False)
    return path


def _check_inputs(cfg: dict) -> None:
    required = [
        "genome",
        "chrom_sizes",
        "k_bw",
        "n_bw",
        "mask_bw",
        "anchors_train",
        "anchors_valid",
        "anchors_test",
    ]
    missing = []
    for key in required:
        path = (
            Path(cfg[key])
            if key in {"genome", "chrom_sizes"}
            else _resolve_data_path(cfg, key)
        )
        if not path.exists():
            missing.append(f"{key}: {path}")

    if missing:
        preview = "\n".join(f"  {entry}" for entry in missing[:20])
        extra = "" if len(missing) <= 20 else f"\n  ... and {len(missing) - 20} more"
        raise FileNotFoundError(
            "Methylation inputs are missing. Check the current user's paths in "
            "src/2_train_models/methylation_user_paths.py, wait for the download "
            f"to finish, or rerun with --skip-data-check.\nMissing:\n{preview}{extra}"
        )


def _train_command(config_path: Path, run_name: str) -> str:
    train_args = [
        "-u",
        "src/2_train_models/train_methylation.py",
        "--config",
        str(config_path),
        "--wandb",
        "--wandb-project",
        WANDB_PROJECT,
        "--wandb-run-name",
        run_name,
        "--wandb-group",
        WANDB_GROUP,
    ]
    if WANDB_ENTITY is not None:
        train_args.extend(["--wandb-entity", WANDB_ENTITY])
    if REQUIRE_SMOKE_PASS:
        train_args.append("--require-smoke-pass")
    if RESUME_FROM is not None:
        train_args.extend(["--resume-from", RESUME_FROM])
    if MAX_TRAIN_ANCHORS is not None:
        train_args.extend(["--max-train-anchors", str(MAX_TRAIN_ANCHORS)])
    if GPUS > 1:
        torchrun_args = [
            "python",
            "-u",
            "-m",
            "torch.distributed.run",
            "--nproc_per_node",
            str(GPUS),
            "--master_addr",
            "127.0.0.1",
        ]
        return (
            f"{shlex.join(torchrun_args)} "
            '--master_port "${MASTER_PORT:-29500}" '
            f"{shlex.join(train_args[1:])}"
        )
    return shlex.join(["python", *train_args])


def build_commands(check_inputs: bool) -> list[tuple[str, str, str]]:
    launch_stamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    commands = []
    for (learning_rate,) in product(SWEEP_LEARNING_RATES):
        run_name = _run_name(learning_rate)
        cfg = _generated_config(learning_rate, run_name)
        if check_inputs:
            _check_inputs(cfg)
        config_path = _write_config(cfg, run_name, launch_stamp)
        command = _train_command(config_path, run_name)
        commands.append((_job_name(learning_rate), run_name, command))
    return commands


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true",
                        help="Write configs/Slurm scripts without submitting.")
    parser.add_argument("--skip-data-check", action="store_true",
                        help="Submit even if generated config inputs are missing.")
    return parser.parse_args()


def main():
    args = parse_args()
    dry_run = DRY_RUN or args.dry_run
    check_inputs = CHECK_INPUTS and not args.skip_data_check

    try:
        commands = build_commands(check_inputs=check_inputs)
    except FileNotFoundError as exc:
        print(f"error: {exc}", file=sys.stderr)
        sys.exit(1)

    print(f"launching {len(commands)} job(s)")
    if dry_run:
        print("(dry-run: writing configs/scripts but not submitting)")

    for job_name, run_name, command in commands:
        path = launch_job(
            command,
            queue=QUEUE,
            gpus=GPUS,
            cpus=CPUS,
            mem_gb=MEM_GB,
            time_limit=TIME_LIMIT,
            job_name=job_name,
            dry_run=dry_run,
        )
        print(f"  {'wrote' if dry_run else 'sbatch'} {path} <- {run_name}")


if __name__ == "__main__":
    main()
