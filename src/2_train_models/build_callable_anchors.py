#!/usr/bin/env python3
"""Build callable CpG anchor BEDs intersected with loss mask."""

import argparse
import gzip
import json
import os
import random

import numpy as np
import pyBigWig

from methylation_user_paths import get_user_paths, resolve_mask_path


USER_PATHS = get_user_paths() or {}


def parse_args():
    p = argparse.ArgumentParser(description="Build callable CpG anchor BED files")
    p.add_argument(
        "--data-root",
        default=USER_PATHS.get("data_root", "/scratch/ctc/ymao17/meth/methylation"),
    )
    p.add_argument(
        "--mask",
        default=USER_PATHS.get("mask_cov5_bw", "masks/loss_mask_cov5_strict.bw"),
        help="Loss mask BigWig relative to data-root",
    )
    p.add_argument(
        "--splits-json",
        default=None,
        help="chrom_splits JSON (default: data-root/．/chrom_splits_fold0.json)",
    )
    p.add_argument("--smoke", action="store_true", help="Micro smoke subset (chr21 + chr1:0-5Mb)")
    p.add_argument(
        "--smoke-medium",
        action="store_true",
        help="Medium smoke: train chr2-7 subsample + chr1 val subsample",
    )
    p.add_argument("--max-train", type=int, default=None, help="Cap train anchors (reservoir)")
    p.add_argument("--max-val", type=int, default=None, help="Cap valid anchors (reservoir)")
    p.add_argument("--max-test", type=int, default=None, help="Cap test anchors (reservoir)")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out-dir", default=None)
    p.add_argument(
        "--progress-every",
        type=int,
        default=1_000_000,
        help="Print progress after scanning this many CpG BED rows; set 0 to disable.",
    )
    p.add_argument(
        "--no-count-total",
        action="store_true",
        help="Skip the upfront CpG BED row count used for progress percentages.",
    )
    p.add_argument(
        "--only-split",
        choices=["train", "valid", "test"],
        default=None,
        help="Build only one split (full mode)",
    )
    return p.parse_args()


def splits_path(data_root, splits_json):
    if splits_json:
        return splits_json
    underscore = os.path.join(data_root, "_", "chrom_splits_fold0.json")
    if os.path.isfile(underscore):
        return underscore
    dot = os.path.join(data_root, "\uFF0E", "chrom_splits_fold0.json")
    if os.path.isfile(dot):
        return dot
    return os.path.join(data_root, "chrom_splits_fold0.json")


def mask_at_midpoint(bw, chrom, start, end):
    mid = (start + end) // 2
    if mid >= end:
        mid = end - 1
    vals = bw.values(chrom, mid, mid + 1)
    if vals is None or len(vals) == 0:
        return False
    v = vals[0]
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return False
    return float(v) > 0


def count_rows(path):
    total = 0
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            total += block.count(b"\n")
    return total


def progress_text(label, scanned, total_rows, n_seen, kept_count):
    if total_rows:
        pct = 100.0 * scanned / total_rows
        remaining = max(total_rows - scanned, 0)
        return (
            f"[anchors] {label}: scanned={scanned:,}/{total_rows:,} "
            f"({pct:.1f}%, remaining={remaining:,}) "
            f"callable={n_seen:,} kept={kept_count:,}"
        )
    return (
        f"[anchors] {label}: scanned={scanned:,} "
        f"callable={n_seen:,} kept={kept_count:,}"
    )


def stream_callable(
    cpg_bed,
    mask_bw,
    chrom_filter,
    region_filter=None,
    max_anchors=None,
    seed=42,
    reservoir=None,
    label="anchors",
    progress_every=1_000_000,
    total_rows=None,
):
    """Yield or collect callable CpG lines."""
    rng = random.Random(seed)
    kept = []
    scanned = 0
    n_seen = 0
    print(f"[anchors] scanning {label}: {cpg_bed}", flush=True)
    with open(cpg_bed, "r") as f:
        for line in f:
            scanned += 1
            if progress_every and scanned % progress_every == 0:
                kept_count = n_seen if max_anchors is None else len(kept)
                print(
                    progress_text(label, scanned, total_rows, n_seen, kept_count),
                    flush=True,
                )
            if not line.strip() or line.startswith("#"):
                continue
            parts = line.split("\t")
            chrom, start, end = parts[0], int(parts[1]), int(parts[2])
            if chrom_filter and chrom not in chrom_filter:
                continue
            if region_filter is not None:
                rchrom, rstart, rend = region_filter
                if chrom != rchrom or end <= rstart or start >= rend:
                    continue
            if not mask_at_midpoint(mask_bw, chrom, start, end):
                continue
            n_seen += 1
            row = f"{chrom}\t{start}\t{end}\n"
            if max_anchors is None:
                yield row
            else:
                if len(kept) < max_anchors:
                    kept.append(row)
                else:
                    j = rng.randint(0, n_seen - 1)
                    if j < max_anchors:
                        kept[j] = row
    if max_anchors is not None:
        for row in kept:
            yield row
    kept_count = n_seen if max_anchors is None else len(kept)
    final_text = progress_text(label, scanned, total_rows, n_seen, kept_count)
    print(final_text.replace(f"[anchors] {label}:", f"[anchors] finished {label}:", 1), flush=True)


def write_bed(path, rows):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    opener = gzip.open if path.endswith(".gz") else open
    mode = "wt" if path.endswith(".gz") else "w"
    n_written = 0
    with opener(path, mode) as out:
        for row in rows:
            out.write(row)
            n_written += 1
    print(f"[anchors] wrote {n_written:,} rows: {path}", flush=True)


def main():
    args = parse_args()
    data_root = args.data_root
    cpg_bed = os.path.join(data_root, "annotations", "cpg_intervals.bed")
    mask_path = resolve_mask_path(args.mask, data_root=data_root)
    total_rows = None
    if not args.no_count_total:
        print(f"[anchors] counting CpG BED rows: {cpg_bed}", flush=True)
        total_rows = count_rows(cpg_bed)
        print(f"[anchors] total CpG BED rows: {total_rows:,}", flush=True)
    with open(splits_path(data_root, args.splits_json)) as f:
        splits = json.load(f)

    if args.out_dir:
        out_dir = args.out_dir
    elif args.smoke:
        out_dir = os.path.join(data_root, "anchors", "smoke")
    elif args.smoke_medium:
        out_dir = os.path.join(data_root, "anchors", "smoke_medium")
    else:
        out_dir = os.path.join(data_root, "anchors")

    mask_bw = pyBigWig.open(mask_path)

    if args.smoke:
        train_rows = list(
            stream_callable(
                cpg_bed,
                mask_bw,
                {"chr21"},
                max_anchors=2000,
                seed=args.seed,
                label="smoke/train",
                progress_every=args.progress_every,
                total_rows=total_rows,
            )
        )
        write_bed(os.path.join(out_dir, "train_callable_cpg.bed.gz"), train_rows)
        val_rows = list(
            stream_callable(
                cpg_bed,
                mask_bw,
                {"chr1"},
                region_filter=("chr1", 0, 5_000_000),
                max_anchors=500,
                seed=args.seed,
                label="smoke/valid",
                progress_every=args.progress_every,
                total_rows=total_rows,
            )
        )
        write_bed(os.path.join(out_dir, "valid_callable_cpg.bed.gz"), val_rows)
        mask_bw.close()
        return

    if args.smoke_medium:
        train_chroms = set(splits["train"]) & {f"chr{i}" for i in range(2, 8)}
        max_train = args.max_train or 10000
        max_val = args.max_val or 2000
        train_rows = list(
            stream_callable(
                cpg_bed,
                mask_bw,
                train_chroms,
                max_anchors=max_train,
                seed=args.seed,
                label="smoke_medium/train",
                progress_every=args.progress_every,
                total_rows=total_rows,
            )
        )
        write_bed(os.path.join(out_dir, "train_callable_cpg.bed.gz"), train_rows)
        val_rows = list(
            stream_callable(
                cpg_bed,
                mask_bw,
                set(splits["valid"]),
                max_anchors=max_val,
                seed=args.seed + 1,
                label="smoke_medium/valid",
                progress_every=args.progress_every,
                total_rows=total_rows,
            )
        )
        write_bed(os.path.join(out_dir, "valid_callable_cpg.bed.gz"), val_rows)
        mask_bw.close()
        return

    split_jobs = [
        ("train", splits["train"]),
        ("valid", splits["valid"]),
        ("test", splits["test"]),
    ]
    if args.only_split:
        split_jobs = [x for x in split_jobs if x[0] == args.only_split]

    for split_name, chroms in split_jobs:
        chrom_set = set(chroms)
        max_a = None
        if split_name == "train" and args.max_train:
            max_a = args.max_train
        elif split_name == "valid" and args.max_val:
            max_a = args.max_val
        elif split_name == "test" and args.max_test:
            max_a = args.max_test
        rows = list(
            stream_callable(
                cpg_bed,
                mask_bw,
                chrom_set,
                max_anchors=max_a,
                seed=args.seed,
                label=split_name,
                progress_every=args.progress_every,
                total_rows=total_rows,
            )
        )
        write_bed(
            os.path.join(out_dir, f"{split_name}_callable_cpg.bed.gz"),
            rows,
        )

    mask_bw.close()


if __name__ == "__main__":
    main()
