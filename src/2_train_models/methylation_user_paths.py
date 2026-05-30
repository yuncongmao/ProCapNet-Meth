"""User-specific filesystem paths for MethylBPNet.

The upstream methylation branch was developed under ymao17's Sherlock paths.
Keep those defaults here, and override them only for users with a known local
layout. Set METHYLBPNET_PATH_USER to force a profile.
"""

from __future__ import annotations

import getpass
import os
from copy import deepcopy
from pathlib import Path


USER_PATHS = {
    "ymao17": {
        "work_root": "/scratch/ctc/ymao17/meth",
        "data_root": "/scratch/ctc/ymao17/meth/methylation",
        "reference_dir": "/scratch/ctc/ymao17/meth/reference",
        "genome": "/scratch/ctc/ymao17/meth/reference/hg38.fa",
        "chrom_sizes": "/scratch/ctc/ymao17/meth/reference/hg38.chrom.sizes",
        "k_bw": "/scratch/ctc/ymao17/meth/methylation/bigwig/methylation_merged_methylated_counts.bw",
        "n_bw": "/scratch/ctc/ymao17/meth/methylation/bigwig/methylation_merged_coverage.bw",
        "mask_cov10_bw": "/scratch/ctc/ymao17/meth/methylation/masks/loss_mask_cov10_strict.bw",
        "mask_cov5_bw": "/scratch/ctc/ymao17/meth/methylation/masks/loss_mask_cov5_strict.bw",
        "cpg_bed": "/scratch/ctc/ymao17/meth/methylation/annotations/cpg_intervals.bed",
        "cpg_island_bed": "/scratch/ctc/ymao17/meth/methylation/annotations/cpg_islands.bed",
        "cpg_shore_bed": "/scratch/ctc/ymao17/meth/methylation/annotations/cpg_shores.bed",
        "cpg_shelf_bed": "/scratch/ctc/ymao17/meth/methylation/annotations/cpg_shelves.bed",
        "cpg_opensea_bed": "/scratch/ctc/ymao17/meth/methylation/annotations/cpg_opensea.bed",
        "splits_json": "/scratch/ctc/ymao17/meth/methylation/chrom_splits_fold0.json",
        "anchors_dir": "/scratch/ctc/ymao17/meth/methylation/anchors",
        "results_root": "/scratch/ctc/ymao17/meth/results",
        "configs_dir": "/scratch/ctc/ymao17/meth/configs/methylation_runs",
        "wandb_dir": "/scratch/ctc/ymao17/meth/wandb",
    },
    "joccean": {
        "work_root": "/oak/stanford/groups/wjg/joccean/bpnet_proj/meth",
        "data_root": "/oak/stanford/groups/wjg/joccean/bpnet_proj/methylation",
        "reference_dir": "/oak/stanford/groups/wjg/joccean/bpnet_proj/reference",
        "genome": "/oak/stanford/groups/wjg/joccean/bpnet_proj/reference/hg38.fa",
        "chrom_sizes": "/oak/stanford/groups/wjg/joccean/bpnet_proj/methylation/_/hg38.chrom.sizes",
        "k_bw": "/oak/stanford/groups/wjg/joccean/bpnet_proj/methylation/bigwig/methylation_merged_methylated_counts.bw",
        "n_bw": "/oak/stanford/groups/wjg/joccean/bpnet_proj/methylation/bigwig/methylation_merged_coverage.bw",
        "mask_cov10_bw": "/oak/stanford/groups/wjg/joccean/bpnet_proj/methylation/masks/callable_cov10.bw",
        "mask_cov5_bw": "/oak/stanford/groups/wjg/joccean/bpnet_proj/methylation/masks/callable_cov5.bw",
        "cpg_bed": "/oak/stanford/groups/wjg/joccean/bpnet_proj/methylation/annotations/cpg_intervals.bed",
        "cpg_island_bed": "/oak/stanford/groups/wjg/joccean/bpnet_proj/methylation/annotations/cpg_islands.bed",
        "cpg_shore_bed": "/oak/stanford/groups/wjg/joccean/bpnet_proj/methylation/annotations/cpg_shores.bed",
        "cpg_shelf_bed": "/oak/stanford/groups/wjg/joccean/bpnet_proj/methylation/annotations/cpg_shelves.bed",
        "cpg_opensea_bed": "/oak/stanford/groups/wjg/joccean/bpnet_proj/methylation/annotations/cpg_opensea.bed",
        "splits_json": "/oak/stanford/groups/wjg/joccean/bpnet_proj/methylation/_/chrom_splits_fold0.json",
        "anchors_dir": "/oak/stanford/groups/wjg/joccean/bpnet_proj/methylation/anchors",
        "results_root": "/oak/stanford/groups/wjg/joccean/bpnet_proj/meth/results",
        "configs_dir": "/oak/stanford/groups/wjg/joccean/bpnet_proj/meth/configs/methylation_runs",
        "wandb_dir": "/oak/stanford/groups/wjg/joccean/bpnet_proj/meth/wandb",
    },
    "kotha": {
        "work_root": "/nlp/scr/kotha/procapnet/meth",
        "data_root": "/nlp/scr/kotha/procapnet/methylation",
        "reference_dir": "/nlp/scr/kotha/procapnet/genomes",
        "genome": "/nlp/scr/kotha/procapnet/genomes/hg38.fasta",
        "chrom_sizes": "/nlp/scr/kotha/procapnet/methylation/_/hg38.chrom.sizes",
        "k_bw": "/nlp/scr/kotha/procapnet/methylation/bigwig/methylation_merged_methylated_counts.bw",
        "n_bw": "/nlp/scr/kotha/procapnet/methylation/bigwig/methylation_merged_coverage.bw",
        "mask_cov10_bw": "/nlp/scr/kotha/procapnet/methylation/masks/callable_cov10.bw",
        "mask_cov5_bw": "/nlp/scr/kotha/procapnet/methylation/masks/callable_cov5.bw",
        "cpg_bed": "/nlp/scr/kotha/procapnet/methylation/annotations/cpg_intervals.bed",
        "cpg_island_bed": "/nlp/scr/kotha/procapnet/methylation/annotations/cpg_islands.bed",
        "cpg_shore_bed": "/nlp/scr/kotha/procapnet/methylation/annotations/cpg_shores.bed",
        "cpg_shelf_bed": "/nlp/scr/kotha/procapnet/methylation/annotations/cpg_shelves.bed",
        "cpg_opensea_bed": "/nlp/scr/kotha/procapnet/methylation/annotations/cpg_opensea.bed",
        "splits_json": "/nlp/scr/kotha/procapnet/methylation/_/chrom_splits_fold0.json",
        "anchors_dir": "/nlp/scr/kotha/procapnet/methylation/anchors",
        "results_root": "/nlp/scr/kotha/procapnet/meth/results",
        "configs_dir": "/nlp/scr/kotha/procapnet/meth/configs/methylation_runs",
        "wandb_dir": "/nlp/scr/kotha/procapnet/meth/wandb",
    },
}


def current_username() -> str:
    return os.environ.get("METHYLBPNET_PATH_USER") or getpass.getuser()


def known_username(username: str | None = None) -> str | None:
    username = username or current_username()
    return username if username in USER_PATHS else None


def get_user_paths(username: str | None = None) -> dict | None:
    username = known_username(username)
    if username is None:
        return None
    return deepcopy(USER_PATHS[username])


def _result_leaf(cfg: dict) -> str:
    results_dir = cfg.get("results_dir")
    if not results_dir:
        return "sparse_no_bg"
    return Path(results_dir).name


def _mask_path_for_value(mask_value: str | None, paths: dict) -> str:
    basename = Path(mask_value or "").name
    if "cov5" in basename:
        return paths["mask_cov5_bw"]
    return paths["mask_cov10_bw"]


def apply_user_paths(cfg: dict, username: str | None = None, run_name: str | None = None) -> dict:
    """Return cfg with known-user absolute paths applied.

    Unknown users are left untouched, so custom external configs still work.
    Set use_user_paths: false in a YAML config to opt out.
    """
    if cfg.get("use_user_paths") is False:
        return cfg

    paths = get_user_paths(username)
    if paths is None:
        return cfg

    cfg = deepcopy(cfg)
    anchors_dir = Path(paths["anchors_dir"])
    results_leaf = run_name or _result_leaf(cfg)

    cfg["data_root"] = paths["data_root"]
    cfg["genome"] = paths["genome"]
    cfg["chrom_sizes"] = paths["chrom_sizes"]
    cfg["k_bw"] = paths["k_bw"]
    cfg["n_bw"] = paths["n_bw"]
    cfg["mask_bw"] = _mask_path_for_value(cfg.get("mask_bw"), paths)
    cfg["anchors_train"] = str(anchors_dir / "train_callable_cpg.bed.gz")
    cfg["anchors_valid"] = str(anchors_dir / "valid_callable_cpg.bed.gz")
    cfg["anchors_test"] = str(anchors_dir / "test_callable_cpg.bed.gz")
    cfg["cpg_bed"] = paths["cpg_bed"]
    for _ctx_key in ("cpg_island_bed", "cpg_shore_bed", "cpg_shelf_bed", "cpg_opensea_bed"):
        if _ctx_key in paths:
            cfg[_ctx_key] = paths[_ctx_key]
    cfg["splits_json"] = paths["splits_json"]
    cfg["results_dir"] = str(Path(paths["results_root"]) / "models" / results_leaf)
    cfg.setdefault("wandb", {})["dir"] = paths["wandb_dir"]
    return cfg


def resolve_mask_path(mask_value: str, data_root: str | None = None, username: str | None = None) -> str:
    paths = get_user_paths(username)
    if paths is not None:
        return _mask_path_for_value(mask_value, paths)

    mask = Path(mask_value)
    if mask.is_absolute():
        return str(mask)
    if data_root is None:
        return str(mask)
    return str(Path(data_root) / mask)
