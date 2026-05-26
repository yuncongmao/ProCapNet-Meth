"""Load methylation YAML configs and resolve paths."""

import os

import yaml


def load_config(path):
    with open(path) as f:
        cfg = yaml.safe_load(f)
    root = cfg.get("data_root", "")
    for key in ("k_bw", "n_bw", "mask_bw", "anchors_train", "anchors_valid", "anchors_test"):
        if key in cfg and cfg[key] and not os.path.isabs(cfg[key]):
            cfg[key] = os.path.join(root, cfg[key])
    return cfg
