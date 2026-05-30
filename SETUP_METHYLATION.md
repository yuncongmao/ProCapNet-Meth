# Methylation Setup Notes

This repo has user-specific path handling and a Slurm launcher for MethylBPNet
methylation runs. This file is intended for future agents or users who need to
set the project up on a new account or cluster.

## Main Files To Edit

- `src/2_train_models/methylation_user_paths.py`
  - Add or update a `USER_PATHS` entry for the target Unix username.
  - This controls methylation data paths, genome paths, anchor paths, result
    paths, config output paths, and W&B local storage.
  - Set `METHYLBPNET_PATH_USER=<username>` to force a profile that differs from
    the current Unix user.

- `launch/launch_methylation.py`
  - Edit hyperparameters and sweep values at the top of the file.
  - Important knobs: `SWEEP_LEARNING_RATES`, `MAX_EPOCHS`, `GPUS`,
    `TRAIN_METHYLATION_BALANCE`, `TRAIN_LOW_METHYLATION_WEIGHT`,
    `TRAIN_VERY_LOW_METHYLATION_WEIGHT`, `DOWNSTREAM_EVAL_MAX_ANCHORS`.
  - Generated YAML configs are written to the profile's `configs_dir`.

- `slurm_launch.py`
  - Edit cluster-specific Slurm settings here.
  - Important knobs: `DEFAULT_CONFIG["conda_env"]`,
    `DEFAULT_CONFIG["conda_setup"]`, `DEFAULT_CONFIG["output_dir"]`,
    `DEFAULT_CONFIG["exclude"]`, and `queue_info()`.
  - Slurm stdout logs currently go to `DEFAULT_CONFIG["output_dir"]`.

## Expected Data Layout

For a new user, fill these fields in `methylation_user_paths.py`:

```python
"newuser": {
    "work_root": "/scratch/newuser/procapnet/meth",
    "data_root": "/scratch/newuser/procapnet/methylation",
    "reference_dir": "/scratch/newuser/procapnet/genomes",
    "genome": "/scratch/newuser/procapnet/genomes/hg38.fasta",
    "chrom_sizes": "/scratch/newuser/procapnet/methylation/_/hg38.chrom.sizes",
    "k_bw": "/scratch/newuser/procapnet/methylation/bigwig/methylation_merged_methylated_counts.bw",
    "n_bw": "/scratch/newuser/procapnet/methylation/bigwig/methylation_merged_coverage.bw",
    "mask_cov10_bw": "/scratch/newuser/procapnet/methylation/masks/callable_cov10.bw",
    "mask_cov5_bw": "/scratch/newuser/procapnet/methylation/masks/callable_cov5.bw",
    "cpg_bed": "/scratch/newuser/procapnet/methylation/annotations/cpg_intervals.bed",
    "splits_json": "/scratch/newuser/procapnet/methylation/_/chrom_splits_fold0.json",
    "anchors_dir": "/scratch/newuser/procapnet/methylation/anchors",
    "results_root": "/scratch/newuser/procapnet/meth/results",
    "configs_dir": "/scratch/newuser/procapnet/meth/configs/methylation_runs",
    "wandb_dir": "/scratch/newuser/procapnet/meth/wandb",
}
```

The training code expects these anchor files:

```text
<anchors_dir>/train_callable_cpg.bed.gz
<anchors_dir>/valid_callable_cpg.bed.gz
<anchors_dir>/test_callable_cpg.bed.gz
```

## Downloading Shared Files

If data or checkpoints are shared through Google Drive, install `gdown` and
download directly to the scratch-backed data directory.

```bash
pip install --user gdown

gdown "GOOGLE_DRIVE_SHARED_LINK" -O output_file
```

Prefer downloading into the final scratch location, for example:

```bash
mkdir -p /scratch/newuser/procapnet/methylation/bigwig
gdown "GOOGLE_DRIVE_SHARED_LINK" \
  -O /scratch/newuser/procapnet/methylation/bigwig/methylation_merged_coverage.bw
```

## Conda Environment

Use a standard named conda environment. The Slurm helper activates the env named
in `slurm_launch.py`.

```bash
conda create -n procapnet python=3.9
conda activate procapnet
pip install -r requirements.txt  # if present for the branch
```

If the branch does not have a requirements file, install the packages imported
by the methylation scripts in the usual way for the cluster environment:
PyTorch, NumPy, pandas, scipy, pyBigWig, pyfaidx, PyYAML, tqdm, wandb.

Update this line in `slurm_launch.py` if conda is somewhere else:

```python
"conda_setup": "/path/to/miniconda3/etc/profile.d/conda.sh"
```

## Building Callable Anchors

After data paths are correct, build the anchor BEDs:

```bash
conda activate procapnet
python src/2_train_models/build_callable_anchors.py
```

Useful options:

```bash
python src/2_train_models/build_callable_anchors.py --only-split train
python src/2_train_models/build_callable_anchors.py --progress-every 100000
python src/2_train_models/build_callable_anchors.py --no-count-total
```

The script uses the current user's profile from `methylation_user_paths.py`.

## Launching Training

Dry-run first:

```bash
python launch/launch_methylation.py --dry-run
```

Then submit:

```bash
python launch/launch_methylation.py
```

The launcher writes one YAML config per run, then submits a Slurm job. It uses a
per-job torchrun port derived from `SLURM_JOB_ID`, so multiple DDP jobs can share
a node without fighting over the default rendezvous port.

## Evaluation

Training runs can run downstream chr8 eval at epoch end and log the metrics to
W&B. Standalone eval can be run with:

```bash
python src/2_train_models/predict_chr8.py \
  --config /path/to/generated_config.yaml \
  --checkpoint /path/to/model.pt \
  --out-dir /scratch/newuser/procapnet/meth/results/predictions/run_name_chr8 \
  --batch-size 128 \
  --num-workers 2 \
  --progress-every 20 \
  --max-anchors 20000 \
  --sample-seed 42
```

Probability-shape correlations compare predicted methylation probability to
observed methylation fraction. Count correlations compare
`predicted_probability * coverage` to methylated count.

## Included Checkpoint

The best checkpoint from the current sweep is tracked at:

```text
checkpoints/methylbpnet-lr1e-4-nf512-nl8-bs32-gpus2-mbal.pt
```

It corresponds to the `1e-4` learning-rate run with methylation rebalancing
enabled.
