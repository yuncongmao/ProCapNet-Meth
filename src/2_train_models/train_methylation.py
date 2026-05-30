#!/usr/bin/env python3
"""Train MethylBPNet Phase 1 with early stopping on chr1 validation NLL."""

import argparse
import json
import math
import os
import time

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader, DistributedSampler

from losses import methylation_binomial_loss
from methylation_config import load_config
from methylation_data import MethylationDataset, collate_methylation, load_anchors_bed
from methylation_metrics import compute_prediction_metrics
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


def setup_distributed(requested_device):
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    distributed = world_size > 1

    if distributed:
        use_cuda = requested_device.startswith("cuda") and torch.cuda.is_available()
        if use_cuda:
            torch.cuda.set_device(local_rank)
            device = torch.device("cuda", local_rank)
            backend = "nccl"
        else:
            device = torch.device("cpu")
            backend = "gloo"
        dist.init_process_group(backend=backend)
    else:
        if requested_device.startswith("cuda") and not torch.cuda.is_available():
            device = torch.device("cpu")
        else:
            device = torch.device(requested_device)

    return {
        "distributed": distributed,
        "rank": rank,
        "local_rank": local_rank,
        "world_size": world_size,
        "is_main": rank == 0,
        "device": device,
    }


def cleanup_distributed(distributed):
    if distributed and dist.is_available() and dist.is_initialized():
        dist.destroy_process_group()


def print_main(is_main, *args, **kwargs):
    if is_main:
        print(*args, **kwargs)


def distributed_sum(values, device, distributed):
    tensor = torch.tensor(values, dtype=torch.float64, device=device)
    if distributed:
        dist.all_reduce(tensor, op=dist.ReduceOp.SUM)
    return tensor.tolist()


def model_state_dict(model):
    if isinstance(model, DistributedDataParallel):
        return model.module.state_dict()
    return model.state_dict()


def load_model_state(model, state_dict):
    try:
        model.load_state_dict(state_dict)
    except RuntimeError:
        if not any(key.startswith("module.") for key in state_dict):
            raise
        stripped = {
            key.removeprefix("module."): value for key, value in state_dict.items()
        }
        model.load_state_dict(stripped)


def seed_worker(worker_id):
    worker_info = torch.utils.data.get_worker_info()
    if worker_info is None:
        return
    seed = torch.initial_seed() % 2**32
    np.random.seed(seed)
    if hasattr(worker_info.dataset, "set_random_seed"):
        worker_info.dataset.set_random_seed(seed)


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
    run.define_metric("global_step")
    run.define_metric("epoch")
    run.define_metric("*", step_metric="global_step")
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


def save_training_state(
    path,
    model,
    optimizer,
    cfg,
    epoch,
    best_val,
    patience,
    step_in_epoch=None,
    global_step=None,
    partial_epoch=False,
):
    state = {
        "model_state_dict": model_state_dict(model),
        "config": cfg,
        "epoch": epoch,
        "val_nll": best_val,
        "best_val": best_val,
        "patience": patience,
        "partial_epoch": partial_epoch,
    }
    if step_in_epoch is not None:
        state["step_in_epoch"] = step_in_epoch
    if global_step is not None:
        state["global_step"] = global_step
    if optimizer is not None:
        state["optimizer_state_dict"] = optimizer.state_dict()
    tmp_path = f"{path}.tmp"
    torch.save(state, tmp_path)
    os.replace(tmp_path, path)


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


def _bounded_num_steps(loader, max_steps=None):
    total = len(loader)
    if max_steps is not None:
        total = min(total, max_steps)
    return total


def _should_log_progress(done, total, log_every_steps):
    if done == total:
        return True
    if log_every_steps <= 0:
        return False
    return done == 1 or done % log_every_steps == 0


def _wandb_log(wb_run, values):
    if wb_run is not None:
        wb_run.log(values)


def _should_log_to_wandb(done, total, log_every_steps):
    if done == total:
        return True
    if log_every_steps <= 0:
        return False
    return done % log_every_steps == 0


def _important_target_metrics(metrics, prefix):
    keys = [
        "target_coverage_weighted_mean",
        "target_frac_eq_1",
        "target_frac_lt_0_9",
        "constant_baseline_nll",
    ]
    return {
        f"{prefix}/{key}": metrics[f"{prefix}/{key}"]
        for key in keys
        if f"{prefix}/{key}" in metrics
    }


def _methylation_balance_kwargs(cfg):
    if not bool(cfg.get("train_methylation_balance", False)):
        return {}
    return {
        "low_methylation_threshold": float(
            cfg.get("train_low_methylation_threshold", 0.9)
        ),
        "low_methylation_weight": float(
            cfg.get("train_low_methylation_weight", 10.0)
        ),
        "very_low_methylation_threshold": float(
            cfg.get("train_very_low_methylation_threshold", 0.5)
        ),
        "very_low_methylation_weight": float(
            cfg.get("train_very_low_methylation_weight", 25.0)
        ),
    }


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


class TargetDistributionStats:
    def __init__(self, sample_size=200000):
        self.sample_size = int(sample_size)
        self.positions = 0
        self.target_sum = 0.0
        self.coverage_sum = 0.0
        self.weighted_target_sum = 0.0
        self.eq_one = 0
        self.lt_09 = 0
        self.k_gt_n = 0
        self.target_chunks = []
        self.coverage_chunks = []
        self.sampled = 0

    @torch.no_grad()
    def update(self, y_true, mask):
        k = y_true[:, 0, :].float()
        coverage = y_true[:, 1, :].float()
        valid = mask.bool() & (coverage > 0)
        if not valid.any():
            return

        k_valid = k[valid]
        coverage_valid = coverage[valid]
        target = k_valid / coverage_valid.clamp_min(1)
        n_positions = int(target.numel())

        self.positions += n_positions
        self.target_sum += target.sum().item()
        self.coverage_sum += coverage_valid.sum().item()
        self.weighted_target_sum += (target * coverage_valid).sum().item()
        self.eq_one += int((target >= 1.0 - 1e-6).sum().item())
        self.lt_09 += int((target < 0.9).sum().item())
        self.k_gt_n += int((k_valid > coverage_valid + 1e-6).sum().item())

        remaining = self.sample_size - self.sampled
        if remaining <= 0:
            return
        take = min(remaining, n_positions)
        self.target_chunks.append(target[:take].detach().cpu())
        self.coverage_chunks.append(coverage_valid[:take].detach().cpu())
        self.sampled += take

    def _quantiles(self, chunks, names):
        if not chunks:
            return {name: float("nan") for name in names}
        vals = torch.cat(chunks).float()
        qs = torch.tensor([0.01, 0.05, 0.50, 0.95, 0.99], dtype=torch.float32)
        qvals = torch.quantile(vals, qs).tolist()
        return dict(zip(names, [float(v) for v in qvals]))

    def metrics(self, prefix, device=None, distributed=False):
        positions = self.positions
        target_sum = self.target_sum
        coverage_sum = self.coverage_sum
        weighted_target_sum = self.weighted_target_sum
        eq_one = self.eq_one
        lt_09 = self.lt_09
        k_gt_n = self.k_gt_n
        sampled = self.sampled

        if distributed:
            (
                positions,
                target_sum,
                coverage_sum,
                weighted_target_sum,
                eq_one,
                lt_09,
                k_gt_n,
                sampled,
            ) = distributed_sum(
                [
                    positions,
                    target_sum,
                    coverage_sum,
                    weighted_target_sum,
                    eq_one,
                    lt_09,
                    k_gt_n,
                    sampled,
                ],
                device,
                distributed,
            )

        positions = int(positions)
        if positions == 0:
            return {
                f"{prefix}/target_positions": 0,
                f"{prefix}/target_sampled_positions": 0,
                f"{prefix}/target_mean": float("nan"),
                f"{prefix}/target_coverage_weighted_mean": float("nan"),
                f"{prefix}/target_frac_eq_1": float("nan"),
                f"{prefix}/target_frac_lt_0_9": float("nan"),
                f"{prefix}/coverage_mean": float("nan"),
                f"{prefix}/constant_baseline_nll": float("nan"),
                f"{prefix}/k_gt_n_frac": float("nan"),
            }

        target_mean = target_sum / positions
        weighted_mean = weighted_target_sum / max(coverage_sum, 1e-8)
        baseline_mean = min(max(weighted_mean, 0.0), 1.0)
        p = min(max(baseline_mean, 1e-8), 1.0 - 1e-8)
        baseline_nll = -(baseline_mean * math.log(p) + (1.0 - baseline_mean) * math.log(1.0 - p))

        metrics = {
            f"{prefix}/target_positions": positions,
            f"{prefix}/target_sampled_positions": int(sampled),
            f"{prefix}/target_mean": target_mean,
            f"{prefix}/target_coverage_weighted_mean": weighted_mean,
            f"{prefix}/target_frac_eq_1": eq_one / positions,
            f"{prefix}/target_frac_lt_0_9": lt_09 / positions,
            f"{prefix}/coverage_mean": coverage_sum / positions,
            f"{prefix}/constant_baseline_nll": baseline_nll,
            f"{prefix}/k_gt_n_frac": k_gt_n / positions,
        }
        target_quantiles = self._quantiles(
            self.target_chunks,
            [
                f"{prefix}/target_q01",
                f"{prefix}/target_q05",
                f"{prefix}/target_q50",
                f"{prefix}/target_q95",
                f"{prefix}/target_q99",
            ],
        )
        coverage_quantiles = self._quantiles(
            self.coverage_chunks,
            [
                f"{prefix}/coverage_q01",
                f"{prefix}/coverage_q05",
                f"{prefix}/coverage_q50",
                f"{prefix}/coverage_q95",
                f"{prefix}/coverage_q99",
            ],
        )
        metrics.update(target_quantiles)
        metrics.update(coverage_quantiles)
        return metrics


def _target_summary_text(metrics, prefix):
    return (
        f"target_wmean={metrics.get(f'{prefix}/target_coverage_weighted_mean', float('nan')):.4f} "
        f"frac_eq1={metrics.get(f'{prefix}/target_frac_eq_1', float('nan')):.3f} "
        f"frac_lt0.9={metrics.get(f'{prefix}/target_frac_lt_0_9', float('nan')):.3f} "
        f"cov_q50={metrics.get(f'{prefix}/coverage_q50', float('nan')):.1f} "
        f"baseline_nll={metrics.get(f'{prefix}/constant_baseline_nll', float('nan')):.5f}"
    )


def train_epoch(
    model,
    loader,
    optimizer,
    device,
    max_steps=None,
    epoch=0,
    log_every_steps=1000,
    wb_run=None,
    global_step=0,
    target_sample_size=200000,
    checkpoint_path=None,
    checkpoint_every_steps=0,
    cfg=None,
    best_val=float("inf"),
    patience=0,
    distributed=False,
    is_main=True,
    loss_kwargs=None,
):
    model.train()
    loss_kwargs = loss_kwargs or {}
    total_steps = _bounded_num_steps(loader, max_steps=max_steps)
    target_stats = TargetDistributionStats(sample_size=target_sample_size)
    total_loss = 0.0
    window_loss = 0.0
    window_batches = 0
    total_examples = 0
    window_examples = 0
    n = 0
    epoch_start = time.time()
    last_log_time = epoch_start
    print_main(
        is_main,
        f"Epoch {epoch} train start: {total_steps:,} batches "
        f"(per_gpu_batch_size={loader.batch_size}, max_steps={max_steps})",
        flush=True,
    )
    for step, (seq, y_true, mask) in enumerate(loader):
        if max_steps is not None and step >= max_steps:
            break
        batch_examples = seq.shape[0]
        target_stats.update(y_true, mask)
        seq = seq.to(device)
        y_true = y_true.to(device)
        mask = mask.to(device)
        optimizer.zero_grad()
        logits = model(seq)
        loss = methylation_binomial_loss(logits, y_true, mask, **loss_kwargs)
        if not torch.isfinite(loss):
            raise RuntimeError(f"Non-finite loss at step {step}")
        loss.backward()
        optimizer.step()
        loss_value = loss.item()
        total_loss += loss_value
        window_loss += loss_value
        window_batches += 1
        total_examples += batch_examples
        window_examples += batch_examples
        n += 1
        global_step += 1

        if _should_log_progress(n, total_steps, log_every_steps):
            now = time.time()
            elapsed = now - epoch_start
            interval_elapsed = max(now - last_log_time, 1e-8)
            (
                reduced_total_loss,
                reduced_n,
                reduced_window_loss,
                reduced_window_batches,
                reduced_total_examples,
                reduced_window_examples,
            ) = distributed_sum(
                [
                    total_loss,
                    n,
                    window_loss,
                    window_batches,
                    total_examples,
                    window_examples,
                ],
                device,
                distributed,
            )
            avg_loss = reduced_total_loss / max(1.0, reduced_n)
            window_avg_loss = reduced_window_loss / max(1.0, reduced_window_batches)
            progress = n / max(total_steps, 1)
            examples_per_sec = reduced_total_examples / max(elapsed, 1e-8)
            interval_examples_per_sec = reduced_window_examples / interval_elapsed
            target_metrics = target_stats.metrics(
                "train", device=device, distributed=distributed
            )
            if is_main:
                print(
                    f"Epoch {epoch} train step {n:,}/{total_steps:,} "
                    f"({100.0 * progress:.2f}%) "
                    f"loss={avg_loss:.5f} window_loss={window_avg_loss:.5f} "
                    f"{_target_summary_text(target_metrics, 'train')} "
                    f"examples/s={examples_per_sec:.1f} "
                    f"window_examples/s={interval_examples_per_sec:.1f} "
                    f"elapsed={elapsed / 60.0:.1f}m",
                    flush=True,
                )
                log_values = {
                    "epoch": epoch,
                    "global_step": global_step,
                    "train/window_loss": window_avg_loss,
                    "train/progress_frac": progress,
                    "train/window_examples_per_second": interval_examples_per_sec,
                    "lr": optimizer.param_groups[0]["lr"],
                }
                if _should_log_to_wandb(n, total_steps, log_every_steps):
                    _wandb_log(wb_run, log_values)
            window_loss = 0.0
            window_batches = 0
            window_examples = 0
            last_log_time = now

        if (
            is_main
            and checkpoint_path
            and checkpoint_every_steps > 0
            and n % checkpoint_every_steps == 0
        ):
            save_training_state(
                checkpoint_path,
                model,
                optimizer,
                cfg or {},
                epoch,
                best_val,
                patience,
                step_in_epoch=n,
                global_step=global_step,
                partial_epoch=True,
            )
            print(
                f"[checkpoint] saved rolling checkpoint: {checkpoint_path} "
                f"(epoch={epoch}, step={n:,}, global_step={global_step:,})",
                flush=True,
            )

    reduced_total_loss, reduced_n = distributed_sum(
        [total_loss, n], device, distributed
    )
    return (
        reduced_total_loss / max(reduced_n, 1.0),
        global_step,
        target_stats.metrics("train", device=device, distributed=distributed),
    )


@torch.no_grad()
def evaluate_loader_logged(
    model,
    loader,
    device,
    epoch=0,
    log_every_steps=1000,
    wb_run=None,
    global_step=0,
    target_sample_size=200000,
    distributed=False,
    is_main=True,
):
    model.eval()
    total_steps = len(loader)
    total_loss = 0.0
    n_batches = 0
    mask_frac_sum = 0.0
    target_stats = TargetDistributionStats(sample_size=target_sample_size)
    eval_start = time.time()
    last_log_time = eval_start
    print_main(is_main, f"Epoch {epoch} valid start: {total_steps:,} batches", flush=True)
    for seq, y_true, mask in loader:
        target_stats.update(y_true, mask)
        seq = seq.to(device)
        y_true = y_true.to(device)
        mask = mask.to(device)
        logits = model(seq)
        loss = methylation_binomial_loss(logits, y_true, mask).item()
        total_loss += loss
        n_batches += 1
        mask_frac_sum += mask.float().mean().item()

        if _should_log_progress(n_batches, total_steps, log_every_steps):
            now = time.time()
            elapsed = now - eval_start
            (
                reduced_total_loss,
                reduced_n_batches,
                reduced_mask_frac_sum,
            ) = distributed_sum(
                [total_loss, n_batches, mask_frac_sum], device, distributed
            )
            avg_loss = reduced_total_loss / max(1.0, reduced_n_batches)
            avg_mask_frac = reduced_mask_frac_sum / max(1.0, reduced_n_batches)
            progress = n_batches / max(total_steps, 1)
            batches_per_sec = reduced_n_batches / max(elapsed, 1e-8)
            target_metrics = target_stats.metrics(
                "val", device=device, distributed=distributed
            )
            if is_main:
                print(
                    f"Epoch {epoch} valid step {n_batches:,}/{total_steps:,} "
                    f"({100.0 * progress:.2f}%) "
                    f"nll={avg_loss:.5f} mask_frac={avg_mask_frac:.4f} "
                    f"{_target_summary_text(target_metrics, 'val')} "
                    f"batches/s={batches_per_sec:.2f} "
                    f"elapsed={elapsed / 60.0:.1f}m",
                    flush=True,
                )
            last_log_time = now

    reduced_total_loss, reduced_n_batches, reduced_mask_frac_sum = distributed_sum(
        [total_loss, n_batches, mask_frac_sum], device, distributed
    )
    if reduced_n_batches == 0:
        return (
            float("nan"),
            0.0,
            target_stats.metrics("val", device=device, distributed=distributed),
        )
    return (
        reduced_total_loss / reduced_n_batches,
        reduced_mask_frac_sum / reduced_n_batches,
        target_stats.metrics("val", device=device, distributed=distributed),
    )


@torch.no_grad()
def evaluate_downstream_methylation(
    model,
    cfg,
    device,
    *,
    chrom="chr8",
    max_anchors=20000,
    batch_size=128,
    num_workers=2,
    sample_seed=42,
    progress_every=20,
):
    if max_anchors is not None and int(max_anchors) <= 0:
        return {}

    eval_model = model.module if isinstance(model, DistributedDataParallel) else model
    was_training = eval_model.training
    eval_model.eval()

    test_path = cfg.get("anchors_test")
    if not test_path or not os.path.isfile(test_path):
        test_path = os.path.join(cfg["data_root"], "anchors", "test_callable_cpg.bed.gz")

    test_df = load_anchors_bed(test_path)
    test_df = test_df[test_df["chrom"] == chrom].reset_index(drop=True)
    full_count = len(test_df)
    if max_anchors is not None and full_count > int(max_anchors):
        test_df = (
            test_df.sample(n=int(max_anchors), random_state=sample_seed)
            .sort_values(["chrom", "start", "end"])
            .reset_index(drop=True)
        )

    print(
        f"Downstream eval {chrom}: {len(test_df):,} / {full_count:,} anchors "
        f"(max_anchors={max_anchors}, seed={sample_seed})",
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
        random_state=sample_seed,
    )
    loader_kwargs = {
        "batch_size": int(batch_size),
        "shuffle": False,
        "num_workers": int(num_workers),
        "pin_memory": device.type == "cuda",
        "collate_fn": collate_methylation,
    }
    if int(num_workers) > 0:
        loader_kwargs.update(
            {
                "worker_init_fn": seed_worker,
                "persistent_workers": False,
                "prefetch_factor": int(cfg.get("prefetch_factor", 2)),
            }
        )
    loader = DataLoader(ds, **loader_kwargs)

    loss_sum = 0.0
    weight_sum = 0.0
    pred_chunks = []
    target_chunks = []
    weight_chunks = []
    seen = 0
    t0 = time.time()

    for batch_idx, (seq, y_true, mask) in enumerate(loader, start=1):
        seq = seq.to(device)
        y_true = y_true.to(device)
        mask = mask.to(device)
        logits = eval_model(seq)
        probs = torch.sigmoid(logits)

        k = y_true[:, 0, :].float()
        coverage = y_true[:, 1, :].float()
        target = torch.where(
            coverage > 0,
            k / coverage.clamp_min(1),
            torch.zeros_like(k),
        )
        weights = coverage * mask.float()
        loss_per_pos = F.binary_cross_entropy_with_logits(
            logits, target, reduction="none"
        )
        loss_sum += (loss_per_pos * weights).sum().item()
        weight_sum += weights.sum().item()

        eval_mask = mask.bool() & (coverage > 0)
        if eval_mask.any():
            pred_chunks.append(probs[eval_mask].detach().cpu().numpy())
            target_chunks.append(target[eval_mask].detach().cpu().numpy())
            weight_chunks.append(coverage[eval_mask].detach().cpu().numpy())

        seen += seq.shape[0]
        if (
            progress_every > 0
            and (
                batch_idx == 1
                or batch_idx % int(progress_every) == 0
                or batch_idx == len(loader)
            )
        ):
            elapsed = max(time.time() - t0, 1e-8)
            print(
                f"Downstream eval {chrom} {batch_idx:,}/{len(loader):,} "
                f"anchors={seen:,}/{len(test_df):,} "
                f"{_progress_text(seen, len(test_df), elapsed)}",
                flush=True,
            )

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
    raw_metrics = compute_prediction_metrics(pred_all, target_all, weights=weight_all)
    raw_metrics["binomial_nll"] = loss_sum / max(weight_sum, 1e-8)

    elapsed = time.time() - t0
    ds.close()
    if was_training:
        eval_model.train()

    prefix = f"downstream/{chrom}"
    metrics = {
        f"{prefix}_anchors": len(test_df),
        f"{prefix}_positions": raw_metrics.get("n_positions", 0),
        f"{prefix}_binomial_nll": raw_metrics.get("binomial_nll", float("nan")),
        f"{prefix}_pearson_r": raw_metrics.get("pearson_r", float("nan")),
        f"{prefix}_spearman_r": raw_metrics.get("spearman_r", float("nan")),
        f"{prefix}_mse": raw_metrics.get("mse", float("nan")),
        f"{prefix}_mae": raw_metrics.get("mae", float("nan")),
        f"{prefix}_brier": raw_metrics.get("brier", float("nan")),
        f"{prefix}_accuracy_at_0_5": raw_metrics.get("accuracy_at_0.5", float("nan")),
        f"{prefix}_count_pearson_r": raw_metrics.get(
            "count_pearson_r", float("nan")
        ),
        f"{prefix}_count_spearman_r": raw_metrics.get(
            "count_spearman_r", float("nan")
        ),
        f"{prefix}_coverage_weighted_pearson_r": raw_metrics.get(
            "coverage_weighted_pearson_r", float("nan")
        ),
        f"{prefix}_coverage_weighted_mse": raw_metrics.get(
            "coverage_weighted_mse", float("nan")
        ),
        f"{prefix}_coverage_weighted_mae": raw_metrics.get(
            "coverage_weighted_mae", float("nan")
        ),
        f"{prefix}_seconds": elapsed,
    }
    print(
        f"Downstream eval {chrom}: "
        f"nll={metrics[f'{prefix}_binomial_nll']:.5f} "
        f"pearson={metrics[f'{prefix}_pearson_r']:.4f} "
        f"spearman={metrics[f'{prefix}_spearman_r']:.4f} "
        f"positions={metrics[f'{prefix}_positions']:,} "
        f"seconds={elapsed:.1f}",
        flush=True,
    )
    return metrics


def main():
    args = parse_args()
    if args.require_smoke_pass:
        check_smoke_gate()

    dist_info = setup_distributed(args.device)
    distributed = dist_info["distributed"]
    rank = dist_info["rank"]
    local_rank = dist_info["local_rank"]
    world_size = dist_info["world_size"]
    is_main = dist_info["is_main"]
    device = dist_info["device"]

    cfg = load_config(args.config)
    results_dir = args.results_dir or cfg["results_dir"]
    os.makedirs(results_dir, exist_ok=True)

    print_main(
        is_main,
        f"Runtime: device={device} distributed={distributed} "
        f"rank={rank} local_rank={local_rank} world_size={world_size}",
        flush=True,
    )

    train_df = load_anchors_bed(cfg["anchors_train"])
    valid_df = load_anchors_bed(cfg["anchors_valid"])
    if args.max_train_anchors and len(train_df) > args.max_train_anchors:
        original_train_anchors = len(train_df)
        train_df = train_df.sample(
            n=args.max_train_anchors, random_state=cfg.get("seed", 42)
        ).reset_index(drop=True)
        print_main(is_main, f"Sampled train anchors: {len(train_df)} / {original_train_anchors}")
    max_valid_anchors = cfg.get("max_valid_anchors")
    if max_valid_anchors is not None:
        max_valid_anchors = int(max_valid_anchors)
        if len(valid_df) > max_valid_anchors:
            original_valid_anchors = len(valid_df)
            valid_df = valid_df.sample(
                n=max_valid_anchors, random_state=cfg.get("seed", 42) + 2
            ).reset_index(drop=True)
            print_main(is_main, f"Sampled valid anchors: {len(valid_df)} / {original_valid_anchors}")
    print_main(is_main, f"Train anchors: {len(train_df)}, valid: {len(valid_df)}")

    train_max_jitter = int(cfg.get("train_max_jitter", cfg.get("max_jitter", 200)))
    valid_max_jitter = int(cfg.get("valid_max_jitter", 0))
    train_reverse_complement = bool(
        cfg.get("train_reverse_complement", cfg.get("reverse_complement", True))
    )
    print_main(
        is_main,
        "Augmentations: "
        f"train_max_jitter={train_max_jitter}, "
        f"train_reverse_complement={train_reverse_complement}, "
        f"valid_max_jitter={valid_max_jitter}"
    )

    train_ds = MethylationDataset(
        train_df,
        cfg["genome"],
        cfg["k_bw"],
        cfg["n_bw"],
        cfg["mask_bw"],
        max_jitter=train_max_jitter,
        reverse_complement=train_reverse_complement,
        random_state=cfg.get("seed", 42),
    )
    valid_ds = MethylationDataset(
        valid_df,
        cfg["genome"],
        cfg["k_bw"],
        cfg["n_bw"],
        cfg["mask_bw"],
        max_jitter=valid_max_jitter,
        reverse_complement=False,
        random_state=cfg.get("seed", 42) + 1,
    )

    batch_size = int(cfg.get("batch_size", 32))
    num_workers = int(cfg.get("num_workers", 0))
    prefetch_factor = int(cfg.get("prefetch_factor", 2))
    pin_memory = device.type == "cuda"
    train_sampler = (
        DistributedSampler(
            train_ds,
            num_replicas=world_size,
            rank=rank,
            shuffle=True,
            seed=int(cfg.get("seed", 42)),
        )
        if distributed
        else None
    )
    valid_sampler = (
        DistributedSampler(
            valid_ds,
            num_replicas=world_size,
            rank=rank,
            shuffle=False,
            seed=int(cfg.get("seed", 42)) + 1,
        )
        if distributed
        else None
    )
    loader_kwargs = {
        "num_workers": num_workers,
        "collate_fn": collate_methylation,
        "pin_memory": pin_memory,
    }
    if num_workers > 0:
        loader_kwargs.update(
            {
                "worker_init_fn": seed_worker,
                "persistent_workers": True,
                "prefetch_factor": prefetch_factor,
            }
        )
    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=train_sampler is None,
        sampler=train_sampler,
        **loader_kwargs,
    )
    valid_loader = DataLoader(
        valid_ds,
        batch_size=batch_size,
        shuffle=False,
        sampler=valid_sampler,
        **loader_kwargs,
    )
    print_main(
        is_main,
        "DataLoader: "
        f"per_gpu_batch_size={batch_size}, "
        f"effective_batch_size={batch_size * world_size}, "
        f"num_workers_per_process={num_workers}, "
        f"total_workers={num_workers * world_size}, "
        f"pin_memory={pin_memory}",
        flush=True,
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
    train_log_every_steps = int(cfg.get("train_log_every_steps", 1000))
    valid_log_every_steps = int(cfg.get("valid_log_every_steps", 1000))
    target_metric_sample_size = int(cfg.get("target_metric_sample_size", 200000))
    checkpoint_every_steps = int(cfg.get("checkpoint_every_steps", 0))
    downstream_eval_chrom = cfg.get("downstream_eval_chrom", "chr8")
    downstream_eval_max_anchors = cfg.get("downstream_eval_max_anchors", 0)
    downstream_eval_every_epochs = int(cfg.get("downstream_eval_every_epochs", 1))
    downstream_eval_batch_size = int(cfg.get("downstream_eval_batch_size", 128))
    downstream_eval_num_workers = int(
        cfg.get("downstream_eval_num_workers", num_workers)
    )
    downstream_eval_sample_seed = int(
        cfg.get("downstream_eval_sample_seed", cfg.get("seed", 42))
    )
    downstream_eval_progress_every = int(cfg.get("downstream_eval_progress_every", 20))
    loss_kwargs = _methylation_balance_kwargs(cfg)
    cfg["num_workers"] = num_workers
    cfg["prefetch_factor"] = prefetch_factor
    cfg["pin_memory"] = pin_memory
    cfg["distributed"] = distributed
    cfg["world_size"] = world_size
    cfg["per_gpu_batch_size"] = batch_size
    cfg["effective_batch_size"] = batch_size * world_size
    print_main(
        is_main,
        "Progress logging: "
        f"train_log_every_steps={train_log_every_steps}, "
        f"valid_log_every_steps={valid_log_every_steps}, "
        f"target_metric_sample_size={target_metric_sample_size}, "
        f"checkpoint_every_steps={checkpoint_every_steps}, "
        f"downstream_eval_max_anchors={downstream_eval_max_anchors}",
        flush=True,
    )
    if loss_kwargs:
        print_main(
            is_main,
            "Training methylation balance: "
            f"target < {loss_kwargs['low_methylation_threshold']} -> "
            f"{loss_kwargs['low_methylation_weight']}x, "
            f"target < {loss_kwargs['very_low_methylation_threshold']} -> "
            f"{loss_kwargs['very_low_methylation_weight']}x",
            flush=True,
        )

    metrics_path = os.path.join(results_dir, "metrics.tsv")
    ckpt_path = os.path.join(results_dir, "model.pt")
    last_path = os.path.join(results_dir, "last.pt")

    start_epoch = 0
    best_val = float("inf")
    patience = 0
    resumed = False
    resume_global_step = None

    if args.resume_from:
        resume_path = args.resume_from
        if resume_path == "auto":
            resume_path = last_path if os.path.isfile(last_path) else ckpt_path
        ckpt = load_checkpoint(resume_path, device)
        load_model_state(model, ckpt["model_state_dict"])
        best_val = float(ckpt.get("best_val", ckpt.get("val_nll", float("inf"))))
        if "optimizer_state_dict" in ckpt:
            optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        if "global_step" in ckpt:
            resume_global_step = int(ckpt["global_step"])
        if "patience" in ckpt:
            patience = int(ckpt["patience"])
        elif os.path.isfile(metrics_path):
            patience = patience_from_metrics(metrics_path, best_val)
        if "epoch" in ckpt and resume_path == last_path:
            start_epoch = int(ckpt["epoch"])
            if not ckpt.get("partial_epoch", False):
                start_epoch += 1
        elif os.path.isfile(metrics_path):
            last_done = last_epoch_from_metrics(metrics_path)
            start_epoch = (last_done + 1) if last_done is not None else int(ckpt.get("epoch", -1)) + 1
        else:
            start_epoch = int(ckpt.get("epoch", -1)) + 1
        resumed = True
        print_main(
            is_main,
            f"Resumed from {resume_path}: start_epoch={start_epoch}, "
            f"best_val={best_val:.6f}, patience={patience}/{early_stop}, "
            f"partial_epoch={ckpt.get('partial_epoch', False)}"
        )

    if distributed:
        if device.type == "cuda":
            model = DistributedDataParallel(
                model,
                device_ids=[local_rank],
                output_device=local_rank,
            )
        else:
            model = DistributedDataParallel(model)

    wb_run = init_wandb(args, cfg, results_dir, resumed=resumed) if is_main else None

    if is_main:
        if resumed and os.path.isfile(metrics_path):
            pass  # keep existing metrics; append new epochs below
        else:
            with open(metrics_path, "w") as mf:
                mf.write("epoch\ttrain_loss\tval_nll\tseconds\n")

    if start_epoch >= max_epochs:
        print_main(
            is_main,
            f"Already completed {start_epoch} epochs (max_epochs={max_epochs}). Nothing to do.",
        )
        if wb_run is not None:
            import wandb

            wandb.finish()
        cleanup_distributed(distributed)
        return

    train_steps_per_epoch = _bounded_num_steps(train_loader, max_steps=max_steps)
    global_step = resume_global_step if resume_global_step is not None else start_epoch * train_steps_per_epoch

    for epoch in range(start_epoch, max_epochs):
        if train_sampler is not None:
            train_sampler.set_epoch(epoch)
        t0 = time.time()
        train_loss, global_step, train_target_metrics = train_epoch(
            model,
            train_loader,
            optimizer,
            device,
            max_steps=max_steps,
            epoch=epoch,
            log_every_steps=train_log_every_steps,
            wb_run=wb_run,
            global_step=global_step,
            target_sample_size=target_metric_sample_size,
            checkpoint_path=last_path,
            checkpoint_every_steps=checkpoint_every_steps,
            cfg=cfg,
            best_val=best_val,
            patience=patience,
            distributed=distributed,
            is_main=is_main,
            loss_kwargs=loss_kwargs,
        )
        val_nll, mask_frac, val_target_metrics = evaluate_loader_logged(
            model,
            valid_loader,
            device,
            epoch=epoch,
            log_every_steps=valid_log_every_steps,
            wb_run=wb_run,
            global_step=global_step,
            target_sample_size=target_metric_sample_size,
            distributed=distributed,
            is_main=is_main,
        )
        elapsed = time.time() - t0
        downstream_metrics = {}
        should_run_downstream = (
            downstream_eval_max_anchors is not None
            and int(downstream_eval_max_anchors) > 0
            and downstream_eval_every_epochs > 0
            and (epoch + 1) % downstream_eval_every_epochs == 0
        )
        if should_run_downstream:
            if is_main:
                downstream_metrics = evaluate_downstream_methylation(
                    model,
                    cfg,
                    device,
                    chrom=downstream_eval_chrom,
                    max_anchors=int(downstream_eval_max_anchors),
                    batch_size=downstream_eval_batch_size,
                    num_workers=downstream_eval_num_workers,
                    sample_seed=downstream_eval_sample_seed,
                    progress_every=downstream_eval_progress_every,
                )
            if distributed:
                dist.barrier()
        line = f"{epoch}\t{train_loss:.6f}\t{val_nll:.6f}\t{elapsed:.1f}\n"
        if is_main:
            print(
                f"Epoch {epoch}: train={train_loss:.4f} "
                f"val_nll={val_nll:.4f} mask_frac={mask_frac:.4f} "
                f"{_target_summary_text(train_target_metrics, 'train')} "
                f"{_target_summary_text(val_target_metrics, 'val')}",
                flush=True,
            )
            with open(metrics_path, "a") as mf:
                mf.write(line)
            if wb_run is not None:
                log_values = {
                    "epoch": epoch,
                    "global_step": global_step,
                    "train/loss": train_loss,
                    "val/nll": val_nll,
                    "val/mask_frac": mask_frac,
                    "epoch_seconds": elapsed,
                    "lr": optimizer.param_groups[0]["lr"],
                }
                log_values.update(_important_target_metrics(train_target_metrics, "train"))
                log_values.update(_important_target_metrics(val_target_metrics, "val"))
                log_values.update(downstream_metrics)
                _wandb_log(wb_run, log_values)

        if val_nll < best_val:
            best_val = val_nll
            patience = 0
            if is_main:
                torch.save(
                    {
                        "model_state_dict": model_state_dict(model),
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

                    _wandb_log(
                        wb_run,
                        {
                            "epoch": epoch,
                            "global_step": global_step,
                            "val/best_nll": best_val,
                        },
                    )
                    wandb.save(ckpt_path)
        else:
            patience += 1
            if early_stop > 0 and patience >= early_stop:
                print_main(is_main, f"Early stop at epoch {epoch}")
                break

        if is_main:
            save_training_state(
                last_path,
                model,
                optimizer,
                cfg,
                epoch,
                best_val,
                patience,
                global_step=global_step,
                partial_epoch=False,
            )

    ckpt_path = os.path.join(results_dir, "model.pt")
    if is_main and not os.path.isfile(ckpt_path):
        torch.save(
            {
                "model_state_dict": model_state_dict(model),
                "config": cfg,
                "epoch": max_epochs - 1,
                "val_nll": best_val,
            },
            ckpt_path,
        )

    if is_main:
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
    if distributed:
        dist.barrier()
    print_main(is_main, f"Done. Best val NLL={best_val:.6f} -> {ckpt_path}")
    cleanup_distributed(distributed)


if __name__ == "__main__":
    main()
