#!/usr/bin/env python3
"""Micro smoke test for MethylBPNet wiring (tiny model, capped steps)."""

import argparse
import os
import subprocess
import sys

import torch
from torch.utils.data import DataLoader

from losses import methylation_binomial_loss
from methylation_config import load_config
from methylation_data import MethylationDataset, collate_methylation, load_anchors_bed
from methylation_metrics import evaluate_loader
from methylation_model import MethylationModel


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="config/smoke_subset.yaml")
    p.add_argument("--results-dir", default=None)
    p.add_argument("--build-anchors", action="store_true")
    p.add_argument("--skip-train", action="store_true")
    return p.parse_args()


def write_report(path, lines):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        f.write("\n".join(lines) + "\n")


def main():
    args = parse_args()
    cfg = load_config(args.config)
    results_dir = args.results_dir or cfg["results_dir"]
    os.makedirs(results_dir, exist_ok=True)
    report_path = os.path.join(
        "/scratch/ctc/ymao17/meth/results/smoke_test", "SMOKE_REPORT.md"
    )

    lines = ["# MethylBPNet smoke report", "", "## Step 0: Micro smoke", ""]
    passed = True

    if args.build_anchors:
        script = os.path.join(os.path.dirname(__file__), "build_callable_anchors.py")
        subprocess.check_call(
            [
                sys.executable,
                script,
                "--smoke",
                "--mask",
                "masks/loss_mask_cov5_strict.bw",
                "--data-root",
                cfg["data_root"],
            ]
        )

    if not os.path.isfile(cfg["genome"]):
        lines.append(f"- FAIL: genome missing at {cfg['genome']}")
        lines.append("status: FAIL")
        write_report(report_path, lines)
        raise SystemExit("Genome FASTA not found; wait for hg38.fa download")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda":
        try:
            torch.zeros(1).cuda()
        except Exception:
            device = "cpu"
    lines.append(f"- device: {device}")

    train_df = load_anchors_bed(cfg["anchors_train"])
    valid_df = load_anchors_bed(cfg["anchors_valid"])
    lines.append(f"- train anchors: {len(train_df)} ({cfg['anchors_train']})")
    lines.append(f"- valid anchors: {len(valid_df)} ({cfg['anchors_valid']})")

    if len(train_df) == 0 or len(valid_df) == 0:
        lines.append("- FAIL: empty anchor BED")
        passed = False

    if args.skip_train:
        lines.append("- skipped training (--skip-train)")
        lines.append(f"status: {'PASS' if passed else 'FAIL'}")
        write_report(report_path, lines)
        return

    train_ds = MethylationDataset(
        train_df,
        cfg["genome"],
        cfg["k_bw"],
        cfg["n_bw"],
        cfg["mask_bw"],
        reverse_complement=True,
        random_state=cfg.get("seed", 42),
    )
    valid_ds = MethylationDataset(
        valid_df,
        cfg["genome"],
        cfg["k_bw"],
        cfg["n_bw"],
        cfg["mask_bw"],
        reverse_complement=False,
    )

    batch_size = int(cfg.get("batch_size", 8))
    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        collate_fn=collate_methylation,
    )
    valid_loader = DataLoader(
        valid_ds,
        batch_size=batch_size,
        shuffle=False,
        collate_fn=collate_methylation,
    )

    model = MethylationModel(
        n_filters=int(cfg.get("n_filters", 64)),
        n_layers=int(cfg.get("n_layers", 2)),
    ).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=float(cfg.get("learning_rate", 5e-4)))

    max_epochs = int(cfg.get("max_epochs", 3))
    max_steps = int(cfg.get("max_steps_per_epoch", 50))
    any_mask = False
    final_train = final_val = None

    for epoch in range(max_epochs):
        model.train()
        epoch_loss = 0.0
        n_steps = 0
        for step, (seq, y_true, mask) in enumerate(train_loader):
            if step >= max_steps:
                break
            if mask.sum() > 0:
                any_mask = True
            seq = seq.to(device)
            y_true = y_true.to(device)
            mask = mask.to(device)
            optimizer.zero_grad()
            logits = model(seq)
            loss = methylation_binomial_loss(logits, y_true, mask)
            if not torch.isfinite(loss):
                lines.append(f"- FAIL: NaN loss epoch {epoch} step {step}")
                passed = False
                break
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item()
            n_steps += 1
        final_train = epoch_loss / max(n_steps, 1)
        final_val, mask_frac = evaluate_loader(model, valid_loader, device)
        lines.append(
            f"- epoch {epoch}: train_loss={final_train:.6f} val_nll={final_val:.6f} mask_frac={mask_frac:.4f}"
        )

    if not any_mask:
        lines.append("- FAIL: no batch had mask.sum() > 0")
        passed = False

    ckpt_path = os.path.join(results_dir, "model.pt")
    torch.save(
        {"model_state_dict": model.state_dict(), "config": cfg},
        ckpt_path,
    )
    if os.path.isfile(ckpt_path):
        lines.append(f"- checkpoint: {ckpt_path}")
    else:
        lines.append("- FAIL: checkpoint not written")
        passed = False

    lines.append("")
    lines.append(f"status: {'PASS' if passed else 'FAIL'}")
    write_report(report_path, lines)
    train_ds.close()
    valid_ds.close()

    if not passed:
        raise SystemExit("Micro smoke test failed")
    print(f"Micro smoke PASSED. Report: {report_path}")


if __name__ == "__main__":
    main()
