#!/usr/bin/env python3
"""One-shot chr8 prediction export for MethylBPNet Phase 1."""

import argparse
import os
import time

import numpy as np
import pyBigWig
import torch
from torch.utils.data import DataLoader

from methylation_config import load_config
from methylation_data import MethylationDataset, collate_methylation, load_anchors_bed
from methylation_metrics import (
    binomial_nll,
    compute_prediction_metrics,
    format_metrics_tsv_row,
)
from methylation_model import MethylationModel


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="config/methylation_paths.yaml")
    p.add_argument(
        "--checkpoint",
        default="/scratch/ctc/ymao17/meth/results/models/sparse_no_bg/model.pt",
    )
    p.add_argument(
        "--out-dir",
        default="/scratch/ctc/ymao17/meth/results/predictions/sparse_no_bg",
    )
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--num-workers", type=int, default=0)
    p.add_argument("--progress-every", type=int, default=1000)
    p.add_argument(
        "--max-anchors",
        type=int,
        default=None,
        help="Evaluate at most this many chr8 anchors for quick checks.",
    )
    p.add_argument(
        "--sample-seed",
        type=int,
        default=42,
        help="Seed used when --max-anchors samples a subset.",
    )
    return p.parse_args()


def _format_duration(seconds):
    if seconds is None or not np.isfinite(seconds):
        return "?"
    seconds = max(0, int(seconds))
    hours, rem = divmod(seconds, 3600)
    minutes, seconds = divmod(rem, 60)
    if hours:
        return f"{hours}h{minutes:02d}m"
    if minutes:
        return f"{minutes}m{seconds:02d}s"
    return f"{seconds}s"


def _progress_text(done, total, elapsed, width=28):
    frac = min(max(done / max(total, 1), 0.0), 1.0)
    filled = int(round(frac * width))
    bar = "#" * filled + "-" * (width - filled)
    rate = done / max(elapsed, 1e-8)
    remaining = (total - done) / rate if rate > 0 else None
    return (
        f"[{bar}] {100.0 * frac:5.1f}% "
        f"elapsed={_format_duration(elapsed)} "
        f"eta={_format_duration(remaining)} "
        f"anchors/s={rate:.1f}"
    )


def main():
    args = parse_args()
    cfg = load_config(args.config)
    os.makedirs(args.out_dir, exist_ok=True)
    run_name = os.path.basename(args.out_dir.rstrip("/"))
    metrics_dir = os.path.join(
        os.path.dirname(os.path.dirname(args.out_dir)), "metrics", run_name
    )
    os.makedirs(metrics_dir, exist_ok=True)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    ckpt = torch.load(args.checkpoint, map_location=device)
    model_cfg = ckpt.get("config", cfg)
    model = MethylationModel(
        n_filters=int(model_cfg.get("n_filters", 512)),
        n_layers=int(model_cfg.get("n_layers", 8)),
    )
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(device)
    model.eval()

    test_path = model_cfg.get("anchors_test") or cfg.get("anchors_test")
    if not test_path or not os.path.isfile(test_path):
        test_path = os.path.join(cfg["data_root"], "anchors", "test_callable_cpg.bed.gz")

    test_df = load_anchors_bed(test_path)
    test_df = test_df[test_df["chrom"] == "chr8"].reset_index(drop=True)
    print(f"chr8 test anchors: {len(test_df)}")
    if args.max_anchors is not None and len(test_df) > args.max_anchors:
        full_count = len(test_df)
        test_df = (
            test_df.sample(n=args.max_anchors, random_state=args.sample_seed)
            .sort_values(["chrom", "start", "end"])
            .reset_index(drop=True)
        )
        print(
            f"Sampled chr8 anchors: {len(test_df):,} / {full_count:,} "
            f"(seed={args.sample_seed})",
            flush=True,
        )

    ds = MethylationDataset(
        test_df,
        cfg["genome"],
        cfg["k_bw"],
        cfg["n_bw"],
        cfg["mask_bw"],
        max_jitter=0,
        reverse_complement=False,
        random_state=args.sample_seed,
    )
    loader = DataLoader(
        ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=(device == "cuda"),
        collate_fn=collate_methylation,
    )

    # Collect predictions at anchor midpoints for BigWig
    chrom_sizes = {}
    with open(cfg["chrom_sizes"]) as f:
        for line in f:
            parts = line.split()
            if len(parts) >= 2:
                chrom_sizes[parts[0]] = int(parts[1])

    entries = []
    total_nll = 0.0
    n_batches = 0
    pred_chunks = []
    target_chunks = []
    weight_chunks = []

    offset = 0
    t0 = time.time()
    with torch.no_grad():
        for batch_idx, (seq, y_true, mask) in enumerate(loader, start=1):
            seq = seq.to(device)
            y_true = y_true.to(device)
            mask = mask.to(device)
            logits = model(seq)
            probs = torch.sigmoid(logits)
            total_nll += binomial_nll(logits, y_true, mask)
            n_batches += 1

            k = y_true[:, 0, :]
            n = y_true[:, 1, :]
            eval_mask = mask.bool() & (n > 0)
            if eval_mask.any():
                target_frac = torch.where(
                    n > 0, k / n.clamp_min(1), torch.zeros_like(k)
                )
                pred_chunks.append(probs[eval_mask].detach().cpu().numpy())
                target_chunks.append(target_frac[eval_mask].detach().cpu().numpy())
                weight_chunks.append(n[eval_mask].detach().cpu().numpy())

            probs_np = probs.cpu().numpy()
            for i in range(probs_np.shape[0]):
                row = test_df.iloc[offset + i]
                mid = int(row["summit"])
                # Use center probability from output window
                p_center = float(probs_np[i, ds.out_window // 2])
                entries.append((row["chrom"], mid, mid + 2, p_center))
            offset += probs_np.shape[0]
            if (
                args.progress_every > 0
                and (
                    batch_idx == 1
                    or batch_idx % args.progress_every == 0
                    or batch_idx == len(loader)
                )
            ):
                elapsed = max(time.time() - t0, 1e-8)
                print(
                    f"chr8 eval {batch_idx:,}/{len(loader):,} "
                    f"anchors={offset:,}/{len(test_df):,} "
                    f"{_progress_text(offset, len(test_df), elapsed)}",
                    flush=True,
                )

    avg_nll = total_nll / max(n_batches, 1)
    pred_all = (
        np.concatenate(pred_chunks) if pred_chunks else np.array([], dtype=np.float64)
    )
    target_all = (
        np.concatenate(target_chunks)
        if target_chunks
        else np.array([], dtype=np.float64)
    )
    weight_all = (
        np.concatenate(weight_chunks)
        if weight_chunks
        else np.array([], dtype=np.float64)
    )
    metrics = compute_prediction_metrics(pred_all, target_all, weights=weight_all)
    # Training-style batch-averaged NLL (matches historical heldout_nll.tsv)
    metrics["binomial_nll"] = avg_nll

    header, row = format_metrics_tsv_row("chr8", metrics)
    metrics_path = os.path.join(metrics_dir, "chr8_prediction_metrics.tsv")
    with open(metrics_path, "w") as f:
        f.write(header + "\n")
        f.write(row + "\n")

    # Backward-compatible single-metric file
    nll_path = os.path.join(metrics_dir, "heldout_nll.tsv")
    with open(nll_path, "w") as f:
        f.write("chrom\theldout_binomial_nll\n")
        f.write(f"chr8\t{avg_nll:.8f}\n")

    print(f"chr8 prediction metrics ({metrics['n_positions']} masked positions):")
    for key, val in (
        ("heldout_binomial_nll", avg_nll),
        ("pearson_r", metrics.get("pearson_r")),
        ("spearman_r", metrics.get("spearman_r")),
        ("mse", metrics.get("mse")),
        ("mae", metrics.get("mae")),
        ("accuracy_at_0.5", metrics.get("accuracy_at_0.5")),
        ("count_pearson_r", metrics.get("count_pearson_r")),
        ("count_spearman_r", metrics.get("count_spearman_r")),
        ("coverage_weighted_pearson_r", metrics.get("coverage_weighted_pearson_r")),
    ):
        print(f"  {key}: {val:.6f}")
    print(f"Wrote {metrics_path}")
    print(f"heldout_nll: {avg_nll:.6f} -> {nll_path}")

    bw_path = os.path.join(args.out_dir, "chr8_prediction_probability.bw")
    bw = pyBigWig.open(bw_path, "w")
    bw.addHeader(list(chrom_sizes.items()))
    by_chrom = {}
    for chrom, start, end, val in entries:
        by_chrom.setdefault(chrom, ([], [], []))
        by_chrom[chrom][0].append(start)
        by_chrom[chrom][1].append(end)
        by_chrom[chrom][2].append(val)
    for chrom, (starts, ends, vals) in by_chrom.items():
        if not starts:
            continue
        order = np.argsort(starts)
        starts = [starts[i] for i in order]
        ends = [ends[i] for i in order]
        vals = [float(vals[i]) for i in order]
        bw.addEntries([chrom] * len(starts), starts, ends=ends, values=vals)
    bw.close()
    print(f"Wrote {bw_path} ({len(entries)} CpG sites)")

    ds.close()


if __name__ == "__main__":
    main()
