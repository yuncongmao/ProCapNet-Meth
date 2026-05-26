#!/usr/bin/env python3
"""Train MethylBPNet Phase 1 with early stopping on chr1 validation NLL."""

import argparse
import json
import os
import time

import torch
from torch.utils.data import DataLoader

from losses import methylation_binomial_loss
from methylation_config import load_config
from methylation_data import MethylationDataset, collate_methylation, load_anchors_bed
from methylation_metrics import evaluate_loader
from methylation_model import MethylationModel


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True)
    p.add_argument("--results-dir", default=None)
    p.add_argument("--require-smoke-pass", action="store_true")
    p.add_argument("--device", default="cuda")
    p.add_argument("--max-epochs", type=int, default=None)
    p.add_argument("--max-train-anchors", type=int, default=None)
    p.add_argument("--wandb", action="store_true", help="Enable Weights & Biases logging")
    p.add_argument("--no-wandb", action="store_true", help="Disable Weights & Biases logging")
    p.add_argument("--wandb-project", default=None)
    p.add_argument("--wandb-entity", default=None)
    p.add_argument("--wandb-run-name", default=None)
    p.add_argument("--wandb-group", default=None)
    p.add_argument(
        "--resume-from",
        default=None,
        help="Checkpoint to resume (last.pt or model.pt). Loads weights, optimizer, "
        "epoch, best_val, and patience when present.",
    )
    return p.parse_args()


def init_wandb(args, cfg, results_dir, resumed=False):
    wb_cfg = cfg.get("wandb", {}) or {}
    if args.no_wandb:
        return None
    use_wandb = args.wandb or wb_cfg.get("use_wandb", False)
    if not use_wandb:
        return None

    import wandb

    init_kwargs = dict(
        project=args.wandb_project
        or wb_cfg.get("project")
        or os.environ.get("WANDB_PROJECT", "methylbpnet"),
        entity=args.wandb_entity
        or wb_cfg.get("entity")
        or os.environ.get("WANDB_ENTITY"),
        name=args.wandb_run_name
        or wb_cfg.get("run_name")
        or os.environ.get("WANDB_RUN_NAME"),
        group=args.wandb_group or wb_cfg.get("group"),
        dir=wb_cfg.get("dir", "/scratch/ctc/ymao17/meth/wandb"),
        config={**cfg, "results_dir": results_dir},
        resume="allow",
    )
    run_id = os.environ.get("WANDB_RUN_ID")
    if resumed and run_id:
        init_kwargs["id"] = run_id
        init_kwargs["resume"] = "must"
    run = wandb.init(**init_kwargs)
    return run


def load_checkpoint(path, device):
    if not os.path.isfile(path):
        raise FileNotFoundError(f"Resume checkpoint not found: {path}")
    ckpt = torch.load(path, map_location=device, weights_only=False)
    if not isinstance(ckpt, dict) or "model_state_dict" not in ckpt:
        raise ValueError(f"Invalid checkpoint format: {path}")
    return ckpt


def patience_from_metrics(metrics_path, best_val):
    if not os.path.isfile(metrics_path):
        return 0
    patience = 0
    with open(metrics_path) as mf:
        next(mf, None)  # header
        for line in mf:
            parts = line.strip().split("\t")
            if len(parts) < 3:
                continue
            val_nll = float(parts[2])
            if val_nll <= best_val + 1e-9:
                patience = 0
            else:
                patience += 1
    return patience


def last_epoch_from_metrics(metrics_path):
    if not os.path.isfile(metrics_path):
        return None
    last_epoch = None
    with open(metrics_path) as mf:
        next(mf, None)
        for line in mf:
            parts = line.strip().split("\t")
            if parts:
                last_epoch = int(parts[0])
    return last_epoch


def save_training_state(path, model, optimizer, cfg, epoch, best_val, patience):
    state = {
        "model_state_dict": model.state_dict(),
        "config": cfg,
        "epoch": epoch,
        "val_nll": best_val,
        "best_val": best_val,
        "patience": patience,
    }
    if optimizer is not None:
        state["optimizer_state_dict"] = optimizer.state_dict()
    torch.save(state, path)


def check_smoke_gate():
    report = "/scratch/ctc/ymao17/meth/results/smoke_test/SMOKE_REPORT.md"
    sentinel = "/scratch/ctc/ymao17/meth/results/smoke_test/APPROVED_FOR_FULL_TRAIN"
    if os.path.isfile(sentinel):
        return
    if os.path.isfile(report):
        with open(report) as f:
            text = f.read()
        if "status: PASS" in text:
            return
    raise SystemExit(
        "Smoke gate: create APPROVED_FOR_FULL_TRAIN or ensure SMOKE_REPORT.md contains 'status: PASS'"
    )


def train_epoch(model, loader, optimizer, device, max_steps=None):
    model.train()
    total_loss = 0.0
    n = 0
    for step, (seq, y_true, mask) in enumerate(loader):
        if max_steps is not None and step >= max_steps:
            break
        seq = seq.to(device)
        y_true = y_true.to(device)
        mask = mask.to(device)
        optimizer.zero_grad()
        logits = model(seq)
        loss = methylation_binomial_loss(logits, y_true, mask)
        if not torch.isfinite(loss):
            raise RuntimeError(f"Non-finite loss at step {step}")
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
        n += 1
    return total_loss / max(n, 1)


def main():
    args = parse_args()
    if args.require_smoke_pass:
        check_smoke_gate()

    cfg = load_config(args.config)
    results_dir = args.results_dir or cfg["results_dir"]
    os.makedirs(results_dir, exist_ok=True)

    device = args.device
    if device == "cuda" and not torch.cuda.is_available():
        device = "cpu"

    train_df = load_anchors_bed(cfg["anchors_train"])
    valid_df = load_anchors_bed(cfg["anchors_valid"])
    if args.max_train_anchors and len(train_df) > args.max_train_anchors:
        train_df = train_df.sample(
            n=args.max_train_anchors, random_state=cfg.get("seed", 42)
        ).reset_index(drop=True)
    print(f"Train anchors: {len(train_df)}, valid: {len(valid_df)}")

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
        random_state=cfg.get("seed", 42) + 1,
    )

    batch_size = int(cfg.get("batch_size", 32))
    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=0,
        collate_fn=collate_methylation,
    )
    valid_loader = DataLoader(
        valid_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        collate_fn=collate_methylation,
    )

    model = MethylationModel(
        n_filters=int(cfg.get("n_filters", 512)),
        n_layers=int(cfg.get("n_layers", 8)),
    ).to(device)

    optimizer = torch.optim.Adam(
        model.parameters(), lr=float(cfg.get("learning_rate", 5e-4))
    )

    max_epochs = args.max_epochs if args.max_epochs is not None else int(
        cfg.get("max_epochs", 500)
    )
    max_steps = cfg.get("max_steps_per_epoch")
    if max_steps is not None:
        max_steps = int(max_steps)
    early_stop = int(cfg.get("early_stop_epochs", 10))

    metrics_path = os.path.join(results_dir, "metrics.tsv")
    ckpt_path = os.path.join(results_dir, "model.pt")
    last_path = os.path.join(results_dir, "last.pt")

    start_epoch = 0
    best_val = float("inf")
    patience = 0
    resumed = False

    if args.resume_from:
        resume_path = args.resume_from
        if resume_path == "auto":
            resume_path = last_path if os.path.isfile(last_path) else ckpt_path
        ckpt = load_checkpoint(resume_path, device)
        model.load_state_dict(ckpt["model_state_dict"])
        best_val = float(ckpt.get("best_val", ckpt.get("val_nll", float("inf"))))
        if "optimizer_state_dict" in ckpt:
            optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        if "patience" in ckpt:
            patience = int(ckpt["patience"])
        elif os.path.isfile(metrics_path):
            patience = patience_from_metrics(metrics_path, best_val)
        if "epoch" in ckpt and resume_path == last_path:
            start_epoch = int(ckpt["epoch"]) + 1
        elif os.path.isfile(metrics_path):
            last_done = last_epoch_from_metrics(metrics_path)
            start_epoch = (last_done + 1) if last_done is not None else int(ckpt.get("epoch", -1)) + 1
        else:
            start_epoch = int(ckpt.get("epoch", -1)) + 1
        resumed = True
        print(
            f"Resumed from {resume_path}: start_epoch={start_epoch}, "
            f"best_val={best_val:.6f}, patience={patience}/{early_stop}"
        )

    wb_run = init_wandb(args, cfg, results_dir, resumed=resumed)

    if resumed and os.path.isfile(metrics_path):
        pass  # keep existing metrics; append new epochs below
    else:
        with open(metrics_path, "w") as mf:
            mf.write("epoch\ttrain_loss\tval_nll\tseconds\n")

    if start_epoch >= max_epochs:
        print(f"Already completed {start_epoch} epochs (max_epochs={max_epochs}). Nothing to do.")
        if wb_run is not None:
            import wandb

            wandb.finish()
        return

    for epoch in range(start_epoch, max_epochs):
        t0 = time.time()
        train_loss = train_epoch(
            model, train_loader, optimizer, device, max_steps=max_steps
        )
        val_nll, mask_frac = evaluate_loader(model, valid_loader, device)
        elapsed = time.time() - t0
        line = f"{epoch}\t{train_loss:.6f}\t{val_nll:.6f}\t{elapsed:.1f}\n"
        print(f"Epoch {epoch}: train={train_loss:.4f} val_nll={val_nll:.4f} mask_frac={mask_frac:.4f}")
        with open(metrics_path, "a") as mf:
            mf.write(line)
        if wb_run is not None:
            import wandb

            wandb.log(
                {
                    "epoch": epoch,
                    "train/loss": train_loss,
                    "val/nll": val_nll,
                    "val/mask_frac": mask_frac,
                    "epoch_seconds": elapsed,
                    "lr": optimizer.param_groups[0]["lr"],
                },
                step=epoch,
            )

        if val_nll < best_val:
            best_val = val_nll
            patience = 0
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "config": cfg,
                    "epoch": epoch,
                    "val_nll": val_nll,
                    "best_val": best_val,
                    "patience": patience,
                },
                ckpt_path,
            )
            if wb_run is not None:
                import wandb

                wandb.log({"val/best_nll": best_val}, step=epoch)
                wandb.save(ckpt_path)
        else:
            patience += 1
            if early_stop > 0 and patience >= early_stop:
                print(f"Early stop at epoch {epoch}")
                break

        save_training_state(
            last_path, model, optimizer, cfg, epoch, best_val, patience
        )

    ckpt_path = os.path.join(results_dir, "model.pt")
    if not os.path.isfile(ckpt_path):
        torch.save(
            {
                "model_state_dict": model.state_dict(),
                "config": cfg,
                "epoch": max_epochs - 1,
                "val_nll": best_val,
            },
            ckpt_path,
        )

    cfg_save = dict(cfg)
    cfg_save["best_val_nll"] = best_val
    with open(os.path.join(results_dir, "config.yaml"), "w") as f:
        json.dump(cfg_save, f, indent=2)

    train_ds.close()
    valid_ds.close()
    if wb_run is not None:
        import wandb

        wandb.summary["best_val_nll"] = best_val
        wandb.finish()
    print(f"Done. Best val NLL={best_val:.6f} -> {ckpt_path}")


if __name__ == "__main__":
    main()
