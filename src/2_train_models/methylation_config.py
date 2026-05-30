"""Load methylation YAML configs and resolve paths."""

import os

import yaml

from methylation_user_paths import apply_user_paths


def load_config(path):
    with open(path) as f:
        cfg = yaml.safe_load(f)
    cfg = apply_user_paths(cfg)
    root = cfg.get("data_root", "")
    for key in (
        "k_bw", "n_bw", "mask_bw",
        "anchors_train", "anchors_valid", "anchors_test",
        "cpg_island_bed", "cpg_shore_bed", "cpg_shelf_bed", "cpg_opensea_bed",
    ):
        if key in cfg and cfg[key] and not os.path.isabs(cfg[key]):
            cfg[key] = os.path.join(root, cfg[key])
    return cfg
