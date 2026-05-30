from __future__ import annotations

import os
import subprocess
from datetime import datetime
from pathlib import Path


REPO_DIR = Path(__file__).resolve().parent

DEFAULT_CONFIG = {
    "repo_dir": str(REPO_DIR),
    "conda_env": "procapnet",
    "conda_setup": "/nlp/scr/kotha/miniconda3/etc/profile.d/conda.sh",
    "output_dir": "/nlp/scr/kotha/slurmjobs",
    "scripts_dir": str(REPO_DIR / "slurmjobs"),
    "exclude": "jagupard[19-20,26-31]",
}


def queue_info(queue: str) -> tuple[str, str]:
    if queue == "sphinx":
        return "nlp", "sphinx"
    if queue == "jag":
        return "nlp", "jag-standard"
    if queue == "miso":
        return "miso", "miso,miso-lo"
    if queue == "aal":
        return "aal", "aal"
    if queue == "sherlock":
        return "btrippe", "btrippe,owners,stat,hns,gpu"
    raise ValueError(f"Invalid queue: {queue}")


def _script_name(prefix: str) -> str:
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]
    safe_prefix = "".join(c for c in prefix if c.isalnum() or c in "_-")[:40]
    return f"{timestamp}_{safe_prefix}.slurm"


def _build_slurm_script(
    command: str,
    *,
    account: str,
    partition: str,
    gpus: int,
    cpus: int,
    mem_gb: int,
    time_limit: str,
    job_name: str,
    output_dir: str,
    exclude: str,
    conda_setup: str,
    conda_env: str,
    repo_dir: str,
) -> str:
    exclude_line = f"#SBATCH --exclude={exclude}\n" if exclude else ""
    return f"""#!/bin/bash

#SBATCH --job-name={job_name}
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --account={account}
#SBATCH --partition={partition}
#SBATCH --gpus-per-task={gpus}
#SBATCH --cpus-per-task={cpus}
#SBATCH --mem={mem_gb}G
#SBATCH --time={time_limit}
#SBATCH --output={output_dir}/%j.out
{exclude_line}#SBATCH --open-mode=append

set -euo pipefail
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS="${{OMP_NUM_THREADS:-1}}"
if [[ -n "${{SLURM_JOB_ID:-}}" ]]; then
  export MASTER_PORT="${{MASTER_PORT:-$((15000 + SLURM_JOB_ID % 45000))}}"
else
  export MASTER_PORT="${{MASTER_PORT:-29500}}"
fi
export MASTER_ADDR="${{MASTER_ADDR:-127.0.0.1}}"

source ~/.bashrc || true
if [[ -f "{conda_setup}" ]]; then
  source "{conda_setup}"
elif command -v conda >/dev/null 2>&1; then
  source "$(conda info --base)/etc/profile.d/conda.sh"
else
  echo "[slurm] could not find conda; set DEFAULT_CONFIG['conda_setup'] in slurm_launch.py" >&2
  exit 1
fi
conda activate {conda_env}

cd "{repo_dir}"
mkdir -p "{output_dir}"

echo "[slurm] job=${{SLURM_JOB_ID}} host=$(hostname)"
echo "[slurm] master_addr=${{MASTER_ADDR}} master_port=${{MASTER_PORT}}"
echo "Running command: {command}"

{command} &
TRAIN_PID=$!
set +e

forward_signal() {{
  echo "[slurm] forwarding $1 to PID $TRAIN_PID"
  kill -$1 $TRAIN_PID 2>/dev/null || true
}}
trap 'forward_signal TERM' TERM
trap 'forward_signal INT' INT

wait $TRAIN_PID
rc=$?
echo "[slurm] trainer exit code: $rc"
exit $rc
"""


def launch_job(
    command: str,
    *,
    queue: str,
    gpus: int,
    cpus: int = 16,
    mem_gb: int | None = None,
    time_limit: str = "72:00:00",
    job_name: str | None = None,
    dry_run: bool = False,
) -> str:
    cfg = DEFAULT_CONFIG
    account, partition = queue_info(queue)
    mem_gb = mem_gb if mem_gb is not None else 64 * gpus
    job_name = job_name or "methylbpnet_job"

    output_dir = cfg["output_dir"]
    os.makedirs(output_dir, exist_ok=True)

    script_body = _build_slurm_script(
        command,
        account=account,
        partition=partition,
        gpus=gpus,
        cpus=cpus,
        mem_gb=mem_gb,
        time_limit=time_limit,
        job_name=job_name,
        output_dir=output_dir,
        exclude=cfg["exclude"],
        conda_setup=cfg["conda_setup"],
        conda_env=cfg["conda_env"],
        repo_dir=cfg["repo_dir"],
    )

    script_dir = Path(cfg["scripts_dir"])
    script_dir.mkdir(parents=True, exist_ok=True)
    script_path = script_dir / _script_name(job_name)
    script_path.write_text(script_body)

    if dry_run:
        return str(script_path)

    subprocess.run(["sbatch", str(script_path)], check=True)
    return str(script_path)
