#!/usr/bin/env python3
"""One-shot chr8 prediction export for MethylBPNet Phase 1."""

import argparse
import os
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pyBigWig
import torch
from torch.utils.data import DataLoader

from methylation_config import load_config
from methylation_data import MethylationDataset, collate_methylation, load_anchors_bed
from methylation_metrics import (
    assign_cpg_contexts_from_beds,
    binomial_nll,
    compute_calibration_bins,
    compute_coverage_calibration,
    compute_per_context_metrics,
    compute_prediction_metrics,
    format_calibration_bins_tsv,
    format_coverage_calibration_tsv,
    format_metrics_tsv_row,
    format_per_context_metrics_tsv,
    load_cpg_islands,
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

    chrom_sizes = {}
    with open(cfg["chrom_sizes"]) as f:
        for line in f:
            parts = line.split()
            if len(parts) >= 2:
                chrom_sizes[parts[0]] = int(parts[1])

    # pos -> list of predicted probabilities (averaged across overlapping windows)
    pos_probs = {}
    total_nll = 0.0
    n_batches = 0
    pred_chunks = []
    target_chunks = []
    weight_chunks = []
    pos_chunks = []  # genomic positions, populated only when --cpg-island-bed is set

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
            mask_np = mask.cpu().numpy()
            _batch_n = probs_np.shape[0]
            _out_w = ds.out_window
            _half = _out_w // 2
            _mids = np.array(
                [int(test_df.iloc[offset + i]["summit"]) for i in range(_batch_n)],
                dtype=np.int64,
            )

            if eval_mask.any():
                _eval_np = eval_mask.cpu().numpy()
                _offsets = np.arange(_out_w, dtype=np.int64) - _half
                _pos_2d = _mids[:, None] + _offsets[None, :]
                pos_chunks.append(_pos_2d[_eval_np])

            for i in range(_batch_n):
                mid = int(_mids[i])
                for j in range(_out_w):
                    if mask_np[i, j] > 0:
                        pos = mid - _half + j
                        pos_probs.setdefault(pos, []).append(float(probs_np[i, j]))

            offset += _batch_n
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

    if pred_all.size > 0:
        _rng = np.random.default_rng(42)
        _n_scatter = min(50_000, pred_all.size)
        _idx = _rng.choice(pred_all.size, size=_n_scatter, replace=False)
        _px, _tx = pred_all[_idx], target_all[_idx]

        _spearman = metrics.get("spearman_r", float("nan"))
        _model_nll = metrics.get("binomial_nll", float("nan"))
        _base_nll = metrics.get("mean_meth_baseline_nll", float("nan"))

        fig, (ax_scatter, ax_hex) = plt.subplots(1, 2, figsize=(12, 5))
        fig.suptitle(run_name)

        ax_scatter.scatter(_tx, _px, s=1, alpha=0.3, linewidths=0, rasterized=True)
        ax_scatter.plot([0, 1], [0, 1], color="red", linewidth=0.8)
        ax_scatter.text(
            0.03, 0.97,
            f"Spearman r = {_spearman:.4f}\nModel NLL = {_model_nll:.4f}\nBaseline NLL = {_base_nll:.4f}",
            transform=ax_scatter.transAxes,
            va="top", fontsize=8,
        )
        ax_scatter.set_xlim(0, 1)
        ax_scatter.set_ylim(0, 1)
        ax_scatter.set_xlabel("Observed methylation fraction")
        ax_scatter.set_ylabel("Predicted probability")

        hb = ax_hex.hexbin(
            target_all, pred_all, gridsize=100, bins="log",
            extent=(0, 1, 0, 1), mincnt=1,
        )
        ax_hex.plot([0, 1], [0, 1], color="red", linewidth=0.8)
        fig.colorbar(hb, ax=ax_hex, label="log10(count)")
        ax_hex.set_xlim(0, 1)
        ax_hex.set_ylim(0, 1)
        ax_hex.set_xlabel("Observed methylation fraction")
        ax_hex.set_ylabel("Predicted probability")

        fig.tight_layout()
        plot_path = os.path.join(metrics_dir, "chr8_pred_vs_obs.png")
        fig.savefig(plot_path, dpi=150)
        plt.close(fig)
        print(f"Saved scatter/hexbin plot -> {plot_path}")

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

    # Calibration: reliability diagram and coverage-stratified
    cal_bins = compute_calibration_bins(pred_all, target_all)
    cal_bins_path = os.path.join(metrics_dir, "chr8_calibration_bins.tsv")
    with open(cal_bins_path, "w") as f:
        cal_header, cal_rows = format_calibration_bins_tsv("chr8", cal_bins)
        f.write(cal_header + "\n")
        for cal_row in cal_rows:
            f.write(cal_row + "\n")

    if weight_all.size > 0:
        cov_cal = compute_coverage_calibration(pred_all, target_all, weight_all)
        cov_cal_path = os.path.join(metrics_dir, "chr8_coverage_calibration.tsv")
        with open(cov_cal_path, "w") as f:
            cov_header, cov_rows = format_coverage_calibration_tsv("chr8", cov_cal)
            f.write(cov_header + "\n")
            for cov_row in cov_rows:
                f.write(cov_row + "\n")
        print(f"Coverage calibration -> {cov_cal_path}")
        print("  (miscalibration at low coverage expected; high coverage miscalibration = model issue)")
        for row in cov_cal:
            mae = row["mae"]
            pr  = row["pearson_r"]
            mae_s = f"{mae:.4f}" if np.isfinite(mae) else "nan"
            pr_s  = f"{pr:.4f}"  if np.isfinite(pr)  else "nan"
            print(f"  cov {row['coverage_bin']:>6}: n={row['n_positions']:>8,}  mae={mae_s}  pearson_r={pr_s}")

    print(f"chr8 prediction metrics ({metrics['n_positions']} masked positions):")
    for key, val in (
        ("heldout_binomial_nll", avg_nll),
        ("pearson_r", metrics.get("pearson_r")),
        ("spearman_r", metrics.get("spearman_r")),
        ("mse", metrics.get("mse")),
        ("mae", metrics.get("mae")),
        ("accuracy_at_0.5", metrics.get("accuracy_at_0.5")),
        ("coverage_weighted_pearson_r", metrics.get("coverage_weighted_pearson_r")),
        ("spearman_r_low (<0.3)",   metrics.get("spearman_r_low")),
        ("spearman_r_mid (0.3-0.7)", metrics.get("spearman_r_mid")),
        ("spearman_r_high (>0.7)",  metrics.get("spearman_r_high")),
        ("ece",                      metrics.get("ece")),
    ):
        print(f"  {key}: {val:.6f}")
    print(f"Wrote {metrics_path}")
    print(f"heldout_nll: {avg_nll:.6f} -> {nll_path}")

    bw_path = os.path.join(args.out_dir, "chr8_prediction_probability.bw")
    bw = pyBigWig.open(bw_path, "w")
    bw.addHeader(list(chrom_sizes.items()))
    if pos_probs:
        sorted_pos = sorted(pos_probs.keys())
        avg_vals = [float(np.mean(pos_probs[p])) for p in sorted_pos]
        bw.addEntries(
            ["chr8"] * len(sorted_pos),
            sorted_pos,
            ends=[p + 1 for p in sorted_pos],
            values=avg_vals,
        )
    bw.close()
    print(f"Wrote {bw_path} ({len(pos_probs)} CpG sites)")

    _ctx_bed_keys = {
        "island": "cpg_island_bed",
        "shore":  "cpg_shore_bed",
        "shelf":  "cpg_shelf_bed",
        "open_sea": "cpg_opensea_bed",
    }
    _ctx_beds_present = {
        ctx: cfg[key] for ctx, key in _ctx_bed_keys.items()
        if cfg.get(key) and os.path.isfile(cfg[key])
    }
    if _ctx_beds_present:
        pos_all = np.concatenate(pos_chunks) if pos_chunks else np.array([], dtype=np.int64)
        context_intervals = {
            ctx: load_cpg_islands(path, "chr8")
            for ctx, path in _ctx_beds_present.items()
        }
        contexts = assign_cpg_contexts_from_beds(pos_all, context_intervals)
        per_ctx = compute_per_context_metrics(pred_all, target_all, contexts, weights=weight_all)
        ctx_path = os.path.join(metrics_dir, "chr8_per_context_metrics.tsv")
        with open(ctx_path, "w") as f:
            ctx_header, ctx_rows = format_per_context_metrics_tsv("chr8", per_ctx)
            f.write(ctx_header + "\n")
            for ctx_row in ctx_rows:
                f.write(ctx_row + "\n")
        print(f"Per-context metrics -> {ctx_path}")
        for ctx in ("island", "shore", "shelf", "open_sea"):
            m = per_ctx.get(ctx, {})
            n_ctx = m.get("n_positions", 0)
            nll_ctx = m.get("binomial_nll", float("nan"))
            base_ctx = m.get("mean_meth_baseline_nll", float("nan"))
            pr_ctx = m.get("pearson_r", float("nan"))
            present = "(no bed)" if ctx not in _ctx_beds_present else ""
            print(
                f"  {ctx:10s}: n={n_ctx:>8,}  nll={nll_ctx:.6f}  "
                f"baseline_nll={base_ctx:.6f}  pearson_r={pr_ctx:.6f}  {present}"
            )

    ds.close()


if __name__ == "__main__":
    main()
